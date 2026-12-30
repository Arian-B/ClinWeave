"""Run bounded train/validation-only GATv2-GRU ablation experiments.

All seven variants are retrained from scratch with the frozen per-horizon
Checkpoint 2.4 settings.  Prepared samples are transformed only in memory;
the source dataset and prior experiment artifacts are never written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from clinweave.ml.ablations import ABLATION_VARIANTS, get_ablation_variant, transform_samples, variant_manifest_entry
from clinweave.ml.evaluation import EvaluationResult, HORIZONS_SECONDS, PreparedDatasetReader, evaluate_predictions, rank_services
from clinweave.ml.gat_gru import GAT_GRU_SCHEMA_VERSION, GATv2GRUConfig, GATv2GRURCA
from clinweave.ml.inventory import SERVICES
from clinweave.ml.training import (
    REFIT_PROTOCOL_VERSION,
    TRAINING_SCHEMA_VERSION,
    FixedHorizonTrainingResult,
    TrainingConfig,
    TrainingContractError,
    configuration_fingerprint,
    model_state_fingerprint,
    predict_with_trained_model,
    save_json,
    train_fixed_horizon,
)
from scripts.experiment_promotion import promote_experiment_staging, resolve_repository_path, validate_ablation_staging


ABLATION_SCHEMA_VERSION = "2.5B-R-1"
LEGACY_ABLATION_SCHEMA_VERSION = "2.5B-1"
SOURCE_TRAINING_DIR = Path("artifacts/gat_gru_results/checkpoint-2-4-full")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingContractError(f"cannot read ablation source metadata: {path}") from exc
    if not isinstance(payload, dict):
        raise TrainingContractError(f"ablation source metadata must be an object: {path}")
    return payload


def frozen_horizon_settings(source_dir: Path | str, horizon: int, *, seed: int) -> tuple[TrainingConfig, int, dict[str, Any]]:
    """Read, validate and return the frozen Checkpoint 2.4 setting."""
    root = Path(source_dir)
    manifest = _json(root / "experiment_manifest.json")
    if (
        manifest.get("schema_version") != TRAINING_SCHEMA_VERSION
        or manifest.get("status") != "complete"
        or manifest.get("test_loaded") is not False
        or manifest.get("splits") != ["train", "validation"]
    ):
        raise TrainingContractError("Checkpoint 2.4 source training run is not complete or claims test access")
    metadata = _json(root / f"horizon-{horizon}s.json")
    selected = metadata.get("selected_config")
    budget = metadata.get("refit_epoch_budget")
    if not isinstance(selected, dict) or not isinstance(budget, int) or budget <= 0:
        raise TrainingContractError(f"frozen settings are incomplete for horizon {horizon}")
    if metadata.get("horizon_seconds") != horizon or metadata.get("refit_epoch_budget") != budget:
        raise TrainingContractError(f"frozen horizon metadata is inconsistent for horizon {horizon}")
    if selected.get("seed") != seed:
        raise TrainingContractError(
            f"requested seed {seed} does not match frozen Checkpoint 2.4 seed {selected.get('seed')} for {horizon}s"
        )
    try:
        config = TrainingConfig(**selected)
    except (TypeError, ValueError) as exc:
        raise TrainingContractError(f"frozen training configuration is invalid for horizon {horizon}") from exc
    return config, budget, metadata


def _limit_incidents(samples: tuple, max_incidents: int | None) -> tuple:
    if max_incidents is None:
        return samples
    if max_incidents < 3:
        raise TrainingContractError("at least three incidents are required for a bounded ablation run")
    selected_ids = sorted({sample.incident_id for sample in samples})[:max_incidents]
    return tuple(sample for sample in samples if sample.incident_id in selected_ids)


def _prediction_records(samples: tuple, predictions: dict[str, Any], horizon: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for sample in sorted(samples, key=lambda item: item.sample_id):
        output = predictions[sample.sample_id]
        ranking = rank_services(output)
        records.append(
            {
                "sample_id": sample.sample_id,
                "incident_id": sample.incident_id,
                "split": sample.split,
                "horizon_seconds": horizon,
                "target_service_index": sample.label.target_service_index,
                "ranked_service_indices": [item.service_index for item in ranking],
                "scores": [item.score for item in ranking],
            }
        )
    return records


def save_ablation_checkpoint(
    result: FixedHorizonTrainingResult,
    path: Path | str,
    *,
    variant: str,
    selected_config: TrainingConfig,
    refit_epoch_budget: int,
) -> Path:
    """Save a CPU state dictionary with the ablation contract attached."""
    try:
        import torch
    except ImportError as exc:
        raise TrainingContractError("PyTorch is required to save ablation checkpoints") from exc
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": ABLATION_SCHEMA_VERSION,
        "model_schema_version": GAT_GRU_SCHEMA_VERSION,
        "variant": variant,
        "horizon_seconds": result.horizon_seconds,
        "services": list(SERVICES),
        "feature_schema": {"node_features": [7, 60], "observed_node_mask": [7], "edge_index": [2, "E_t"], "edge_attributes": ["E_t", 6]},
        "architecture_config": result.model.config.as_dict(),
        "selected_training_config": selected_config.as_dict(),
        "refit_epoch_budget": refit_epoch_budget,
        "actual_training_config": result.training_config.as_dict(),
        "refit_protocol_version": REFIT_PROTOCOL_VERSION,
        "refit_seed": result.training_config.seed,
        "model_state_fingerprint": model_state_fingerprint(result.model),
        "configuration_fingerprint": configuration_fingerprint({
            "architecture_config": result.model.config.as_dict(),
            "selected_training_config": selected_config.as_dict(),
            "refit_epoch_budget": refit_epoch_budget,
        }),
        "state_dict": {key: value.detach().cpu() for key, value in result.model.state_dict().items()},
    }
    torch.save(payload, destination)
    return destination


def load_ablation_checkpoint(path: Path | str, *, expected_variant: str | None = None, expected_horizon: int | None = None) -> tuple[GATv2GRURCA, dict[str, Any]]:
    """Safely reload an ablation state dictionary for train/validation inference."""
    try:
        import torch
    except ImportError as exc:
        raise TrainingContractError("PyTorch is required to load ablation checkpoints") from exc
    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise TrainingContractError("this PyTorch version lacks safe weights_only loading") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") not in {ABLATION_SCHEMA_VERSION, LEGACY_ABLATION_SCHEMA_VERSION}:
        raise TrainingContractError("unsupported ablation checkpoint schema")
    variant = payload.get("variant")
    horizon = payload.get("horizon_seconds")
    if not isinstance(variant, str) or get_ablation_variant(variant).name != variant or horizon not in HORIZONS_SECONDS:
        raise TrainingContractError("ablation checkpoint identity is invalid")
    if expected_variant is not None and variant != expected_variant:
        raise TrainingContractError("ablation checkpoint variant does not match requested variant")
    if expected_horizon is not None and horizon != expected_horizon:
        raise TrainingContractError("ablation checkpoint horizon does not match requested horizon")
    config_payload = payload.get("architecture_config")
    state_dict = payload.get("state_dict")
    if not isinstance(config_payload, dict) or not isinstance(state_dict, dict) or payload.get("services") != list(SERVICES):
        raise TrainingContractError("ablation checkpoint metadata is malformed")
    try:
        config = GATv2GRUConfig(**{key: config_payload[key] for key in GATv2GRUConfig.__dataclass_fields__})
        model = GATv2GRURCA(config)
        model.load_state_dict(state_dict)
    except (KeyError, TypeError, RuntimeError, ValueError) as exc:
        raise TrainingContractError("ablation checkpoint architecture or state dictionary is invalid") from exc
    return model, payload


def verify_ablation_reload_parity(model, checkpoint: Path, samples: tuple, *, split: str, horizon: int, batch_size: int) -> dict[str, Any]:
    """Verify corrected ablation checkpoint scores, rankings and metrics."""
    restored, _ = load_ablation_checkpoint(checkpoint, expected_horizon=horizon)
    first = predict_with_trained_model(model, samples, batch_size=batch_size)
    second = predict_with_trained_model(restored, samples, batch_size=batch_size)
    if first.keys() != second.keys() or any(first[key].scores != second[key].scores for key in first):
        raise TrainingContractError("ablation checkpoint reload changed scores")
    first_rank = {key: [item.service_index for item in rank_services(value)] for key, value in first.items()}
    second_rank = {key: [item.service_index for item in rank_services(value)] for key, value in second.items()}
    metrics_first = evaluate_predictions(samples, first, split=split, horizon_seconds=horizon).to_dict()
    metrics_second = evaluate_predictions(samples, second, split=split, horizon_seconds=horizon).to_dict()
    if first_rank != second_rank or metrics_first != metrics_second:
        raise TrainingContractError("ablation checkpoint reload parity failed")
    return {"split": split, "horizon_seconds": horizon, "sample_count": len(samples), "scores_exact": True,
            "rankings_equal": True, "metrics_equal": True, "in_memory_metrics": metrics_first,
            "reloaded_metrics": metrics_second, "model_state_fingerprint": model_state_fingerprint(restored)}


def run_ablation_experiment(
    dataset: Path | str,
    output: Path | str,
    *,
    seed: int = 20270107,
    source_training: Path | str = SOURCE_TRAINING_DIR,
    max_incidents: int | None = None,
    smoke: bool = False,
    threads: int = 1,
) -> Path:
    """Train all variants with matched frozen settings and promote atomically."""
    destination = Path(output)
    staging = destination.with_name(destination.name + ".tmp")
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite ablation output: {destination}")
    if staging.exists():
        raise FileExistsError(f"incomplete ablation staging output exists; preserve and inspect it first: {staging}")
    if threads <= 0:
        raise TrainingContractError("threads must be positive")
    if smoke and max_incidents is None:
        max_incidents = 6
    started = time.perf_counter()
    staging.mkdir(parents=True, exist_ok=False)
    try:
        reader = PreparedDatasetReader(dataset)
        train = _limit_incidents(reader.load("train"), max_incidents)
        validation = _limit_incidents(reader.load("validation"), max_incidents)
        if any(sample.split not in {"train", "validation"} for sample in train + validation):
            raise TrainingContractError("ablation input contains an unauthorized partition")
        source_root = resolve_repository_path(source_training)
        source_manifest_path = source_root / "experiment_manifest.json"
        source_manifest_hash = _sha256(source_manifest_path)
        settings = {horizon: frozen_horizon_settings(source_root, horizon, seed=seed) for horizon in HORIZONS_SECONDS}
        if any(config.threads != threads for config, _, _ in settings.values()):
            raise TrainingContractError("--threads must match the frozen Checkpoint 2.4 thread setting")
        metadata: dict[str, Any] = {
            "schema_version": ABLATION_SCHEMA_VERSION,
            "training_schema_version": TRAINING_SCHEMA_VERSION,
            "dataset_provenance": reader.provenance(),
            # Keep the repository-relative convention in the manifest for
            # portability; source_root above is the resolved read path.
            "source_training": str(Path(source_training)),
            "source_training_manifest_sha256": source_manifest_hash,
            "seed": seed,
            "splits": ["train", "validation"],
            "test_loaded": False,
            "refit_protocol_version": REFIT_PROTOCOL_VERSION,
            "rng_reset_policy": "reset Python, NumPy and PyTorch immediately before each refit model construction",
            "smoke": smoke,
            "max_incidents": max_incidents,
            "runtime": {"device": "cpu", "threads": next(iter(settings.values()))[0].threads, "deterministic_algorithms": True},
            "matched_configuration_policy": "all variants reuse the selected Checkpoint 2.4 per-horizon configuration and refit epoch budget; no variant-specific tuning",
            "variants": [variant_manifest_entry(variant) for variant in ABLATION_VARIANTS],
            "results": [],
        }
        save_json(staging / "experiment_manifest.incomplete.json", metadata)
        for variant in ABLATION_VARIANTS:
            print(f"[ablation] variant={variant.name}")
            variant_dir = staging / "variants" / variant.name
            (variant_dir / "models").mkdir(parents=True)
            (variant_dir / "results").mkdir()
            (variant_dir / "predictions").mkdir()
            transformed_train = transform_samples(train, variant)
            transformed_validation = transform_samples(validation, variant)
            for horizon in HORIZONS_SECONDS:
                selected_config, epoch_budget, _source_metadata = settings[horizon]
                horizon_train = tuple(sample for sample in transformed_train if sample.horizon_seconds == horizon)
                horizon_validation = tuple(sample for sample in transformed_validation if sample.horizon_seconds == horizon)
                # The original refit used seed + 9000; retain that exact
                # deterministic convention for every matched ablation.
                refit_config = TrainingConfig(**{**selected_config.as_dict(), "seed": seed + 9000})
                print(f"[ablation] {variant.name} horizon={horizon}s training")
                result = train_fixed_horizon(
                    horizon_train,
                    horizon,
                    config=refit_config,
                    epoch_budget=epoch_budget,
                    model_overrides=variant.model_overrides(),
                    progress=lambda message, variant=variant.name, horizon=horizon: print(f"[ablation] {variant} {horizon}s {message}"),
                )
                checkpoint = save_ablation_checkpoint(
                    result,
                    variant_dir / "models" / f"{variant.name}-{horizon}s.pt",
                    variant=variant.name,
                    selected_config=selected_config,
                    refit_epoch_budget=epoch_budget,
                )
                reload_parity: dict[str, Any] = {}
                for split, transformed in (
                    ("train", transformed_train),
                    ("validation", transformed_validation),
                ):
                    horizon_selected = tuple(sample for sample in transformed if sample.horizon_seconds == horizon)
                    predictions = predict_with_trained_model(result.model, horizon_selected, batch_size=selected_config.batch_size)
                    metrics = evaluate_predictions(horizon_selected, predictions, split=split, horizon_seconds=horizon)
                    evaluation = EvaluationResult(
                        model_identity=f"gatv2-gru-ablation-{variant.name}-{horizon}s",
                        split=split,
                        horizon_seconds=horizon,
                        seed=seed,
                        configuration={
                            "ablation_schema_version": ABLATION_SCHEMA_VERSION,
                            "variant": variant_manifest_entry(variant),
                            "selected_config": selected_config.as_dict(),
                            "refit_epoch_budget": epoch_budget,
                            "parameter_count": result.parameter_count,
                            "checkpoint": str(checkpoint.relative_to(staging)),
                            "scores_are_probabilities": False,
                        },
                        dataset_provenance=reader.provenance(),
                        metrics=metrics,
                    )
                    result_path = variant_dir / "results" / f"{variant.name}-{split}-{horizon}s.json"
                    evaluation.save(result_path)
                    save_json(variant_dir / "predictions" / f"{variant.name}-{split}-{horizon}s.json", {"records": _prediction_records(horizon_selected, predictions, horizon)})
                    reload_parity[split] = verify_ablation_reload_parity(
                        result.model,
                        checkpoint,
                        horizon_selected,
                        split=split,
                        horizon=horizon,
                        batch_size=selected_config.batch_size,
                    )
                horizon_metadata = {
                    **result.metadata(),
                    "ablation_schema_version": ABLATION_SCHEMA_VERSION,
                    "variant": variant_manifest_entry(variant),
                    "selected_config": selected_config.as_dict(),
                    "refit_epoch_budget": epoch_budget,
                    "source_horizon_metadata": str((source_root / f"horizon-{horizon}s.json")),
                    "source_horizon_metadata_sha256": _sha256(source_root / f"horizon-{horizon}s.json"),
                    "train_incident_count": len({sample.incident_id for sample in horizon_train}),
                    "validation_incident_count": len({sample.incident_id for sample in horizon_validation}),
                    "checkpoint": str(checkpoint.relative_to(staging)),
                    "refit_protocol_version": REFIT_PROTOCOL_VERSION,
                    "model_state_fingerprint": model_state_fingerprint(result.model),
                    "checkpoint_sha256": _sha256(checkpoint),
                    "configuration_fingerprint": configuration_fingerprint({
                        "architecture_config": result.model.config.as_dict(),
                        "selected_training_config": selected_config.as_dict(),
                        "actual_training_config": result.training_config.as_dict(),
                        "refit_epoch_budget": epoch_budget,
                    }),
                    "reload_parity": reload_parity,
                }
                save_json(variant_dir / f"horizon-{horizon}s.json", horizon_metadata)
                metadata["results"].append({"variant": variant.name, "horizon_seconds": horizon, "metadata": str((variant_dir / f"horizon-{horizon}s.json").relative_to(staging)), "checkpoint": str(checkpoint.relative_to(staging))})
                save_json(staging / "experiment_manifest.incomplete.json", metadata)

        comparative: list[dict[str, Any]] = []
        paired_counts: dict[str, int] = {}
        for variant in ABLATION_VARIANTS:
            for horizon in HORIZONS_SECONDS:
                for split in ("train", "validation"):
                    result_path = staging / "variants" / variant.name / "results" / f"{variant.name}-{split}-{horizon}s.json"
                    evaluation = EvaluationResult.load(result_path)
                    comparative.append({"variant": variant.name, "split": split, "horizon_seconds": horizon, "metrics": evaluation.metrics.to_dict()})
                    prediction_path = staging / "variants" / variant.name / "predictions" / f"{variant.name}-{split}-{horizon}s.json"
                    records = _json(prediction_path).get("records", [])
                    paired_counts[f"{split}-{horizon}s"] = max(paired_counts.get(f"{split}-{horizon}s", 0), len(records))
        save_json(staging / "comparative_report.json", {
            "schema_version": ABLATION_SCHEMA_VERSION,
            "dataset_provenance": reader.provenance(),
            "source_training_manifest_sha256": source_manifest_hash,
            "test_loaded": False,
            "matched_configuration_policy": metadata["matched_configuration_policy"],
            "variants": [variant.name for variant in ABLATION_VARIANTS],
            "metrics": comparative,
            "paired_prediction_record_counts": paired_counts,
        })
        metadata["status"] = "complete"
        metadata["elapsed_seconds"] = time.perf_counter() - started
        save_json(staging / "experiment_manifest.json", metadata)
        (staging / "experiment_manifest.incomplete.json").unlink()
        if destination.exists():
            raise FileExistsError(f"refusing to replace output created during ablation: {destination}")
        promote_experiment_staging(staging, destination, kind="ablations", validator=validate_ablation_staging)
        return destination
    except BaseException as exc:
        try:
            save_json(staging / "incomplete_run.json", {"schema_version": ABLATION_SCHEMA_VERSION, "status": "incomplete", "error_type": type(exc).__name__, "error": str(exc), "elapsed_seconds": time.perf_counter() - started})
        finally:
            print(f"[ablation] incomplete run preserved at {staging}")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/ml_datasets/clinweave-final-001-2-1E"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-training", type=Path, default=SOURCE_TRAINING_DIR)
    parser.add_argument("--seed", type=int, default=20270107)
    parser.add_argument("--max-incidents", type=int)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="bound both partitions to six incidents")
    parser.add_argument("--finalize-staging", action="store_true", help="validate and promote completed staging without retraining")
    parser.add_argument("--staging-dir", type=Path, help="explicit staging directory for --finalize-staging")
    args = parser.parse_args()
    if args.finalize_staging:
        if args.staging_dir is None:
            raise TrainingContractError("--staging-dir is required with --finalize-staging")
        report = promote_experiment_staging(args.staging_dir, args.output, kind="ablations", validator=validate_ablation_staging)
        print(json.dumps({"status": "promoted", "destination": str(args.output), "attempts": report["attempts"]}, indent=2))
        return 0
    if args.staging_dir is not None:
        raise TrainingContractError("--staging-dir requires --finalize-staging")
    run_ablation_experiment(args.dataset, args.output, seed=args.seed, source_training=args.source_training, max_incidents=args.max_incidents, smoke=args.smoke, threads=args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
