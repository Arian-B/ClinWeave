"""Train bounded horizon-specific GATv2-GRU RCA models on train/validation only."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from clinweave.ml.evaluation import EvaluationResult, HORIZONS_SECONDS, PreparedDatasetReader, evaluate_predictions, rank_services
from clinweave.ml.training import (
    TRAINING_SCHEMA_VERSION,
    TrainingContractError,
    REFIT_PROTOCOL_VERSION,
    final_refit_horizon,
    configuration_fingerprint,
    initial_search_configs,
    model_state_fingerprint,
    predict_with_trained_model,
    save_checkpoint,
    save_json,
    train_horizon,
    verify_checkpoint_reload_parity,
)
from scripts.experiment_promotion import (
    promote_experiment_staging,
    resolve_repository_path,
    validate_gat_refit_staging,
)


def run_gat_gru_experiment(
    dataset: Path | str,
    output: Path | str,
    *,
    seed: int = 20270107,
    max_incidents: int | None = None,
    smoke: bool = False,
    batch_size: int = 8,
    max_epochs: int = 100,
    patience: int = 15,
    threads: int = 1,
) -> Path:
    """Run a fresh, immutable experiment and promote it after completion."""
    destination = Path(output)
    staging = destination.with_name(destination.name + ".tmp")
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite GATv2-GRU output: {destination}")
    if staging.exists():
        raise FileExistsError(f"incomplete GATv2-GRU staging output exists; preserve and inspect it first: {staging}")
    if max_incidents is not None and max_incidents < 3:
        raise TrainingContractError("at least three training incidents are required for three-fold CV")
    if threads <= 0:
        raise TrainingContractError("threads must be positive")
    started = time.perf_counter()
    staging.mkdir(parents=True, exist_ok=False)
    try:
        reader = PreparedDatasetReader(dataset)
        train = reader.load("train")
        validation = reader.load("validation")
        if max_incidents is not None:
            train_ids = sorted({sample.incident_id for sample in train})[:max_incidents]
            validation_ids = sorted({sample.incident_id for sample in validation})[:max_incidents]
            train = tuple(sample for sample in train if sample.incident_id in train_ids)
            validation = tuple(sample for sample in validation if sample.incident_id in validation_ids)
        if len({sample.incident_id for sample in train}) < 3:
            raise TrainingContractError("bounded training selection has fewer than three incidents")

        metadata = {
            "schema_version": TRAINING_SCHEMA_VERSION,
            "refit_protocol_version": REFIT_PROTOCOL_VERSION,
            "model_schema_version": "2.3B-1",
            "dataset_provenance": reader.provenance(),
            "seed": seed,
            "splits": ["train", "validation"],
            "test_loaded": False,
            "rng_reset_policy": "reset Python, NumPy and PyTorch immediately before each final refit model construction",
            "max_incidents": max_incidents,
            "smoke": smoke,
            "runtime": {"device": "cpu", "threads": threads, "deterministic_algorithms": True},
            "search_configurations": [config.as_dict() for config in initial_search_configs(seed=seed, batch_size=batch_size, max_epochs=max_epochs, patience=patience, threads=threads)],
            "results": [],
        }
        save_json(staging / "experiment_manifest.incomplete.json", metadata)
        (staging / "models").mkdir()
        (staging / "results").mkdir()
        (staging / "predictions").mkdir()
        for horizon in HORIZONS_SECONDS:
            print(f"[gatv2-gru] horizon={horizon}s training")
            horizon_started = time.perf_counter()
            horizon_train = tuple(sample for sample in train if sample.horizon_seconds == horizon)
            horizon_validation = tuple(sample for sample in validation if sample.horizon_seconds == horizon)
            configs = initial_search_configs(
                seed=seed,
                batch_size=batch_size,
                max_epochs=max_epochs,
                patience=patience,
                threads=threads,
            )
            result = train_horizon(
                horizon_train,
                horizon,
                seed=seed,
                search_configs=configs,
                progress=lambda message, horizon=horizon: print(f"[gatv2-gru] {horizon}s {message}"),
            )
            checkpoint = save_checkpoint(result, staging / "models" / f"gatv2-gru-{horizon}s.pt")
            train_predictions = predict_with_trained_model(result.model, horizon_train, batch_size=batch_size)
            validation_predictions = predict_with_trained_model(result.model, horizon_validation, batch_size=batch_size)
            for split, selected, predictions in (
                ("train", horizon_train, train_predictions),
                ("validation", horizon_validation, validation_predictions),
            ):
                metrics = evaluate_predictions(selected, predictions, split=split, horizon_seconds=horizon)
                evaluation = EvaluationResult(
                    model_identity=f"gatv2-gru-{horizon}s",
                    split=split,
                    horizon_seconds=horizon,
                    seed=seed,
                    configuration={
                        "training_schema_version": TRAINING_SCHEMA_VERSION,
                        "selected_config": result.selected_config.as_dict(),
                        "refit_epoch_budget": result.refit_epoch_budget,
                        "parameter_count": result.parameter_count,
                        "checkpoint": str(checkpoint.relative_to(staging)),
                        "scores_are_probabilities": False,
                    },
                    dataset_provenance=reader.provenance(),
                    metrics=metrics,
                )
                evaluation.save(staging / "results" / f"gatv2-gru-{split}-{horizon}s.json")
                save_json(staging / "predictions" / f"gatv2-gru-{split}-{horizon}s.json", {"records": _prediction_records(selected, predictions, horizon)})
            reload_parity = {
                split: verify_checkpoint_reload_parity(
                    result.model,
                    checkpoint,
                    selected,
                    split=split,
                    horizon_seconds=horizon,
                    batch_size=batch_size,
                )
                for split, selected in (("train", horizon_train), ("validation", horizon_validation))
            }
            horizon_metadata = {
                **result.metadata(),
                "dataset_provenance": reader.provenance(),
                "train_incident_count": len({sample.incident_id for sample in horizon_train}),
                "validation_incident_count": len({sample.incident_id for sample in horizon_validation}),
                "checkpoint": str(checkpoint.relative_to(staging)),
                "elapsed_seconds": time.perf_counter() - horizon_started,
                "refit_protocol_version": REFIT_PROTOCOL_VERSION,
                "model_state_fingerprint": model_state_fingerprint(result.model),
                "checkpoint_sha256": _sha256_file(checkpoint),
                "configuration_fingerprint": configuration_fingerprint({
                    "architecture_config": result.model.config.as_dict(),
                    "selected_training_config": result.selected_config.as_dict(),
                    "refit_epoch_budget": result.refit_epoch_budget,
                }),
                "reload_parity": reload_parity,
            }
            save_json(staging / f"horizon-{horizon}s.json", horizon_metadata)
            metadata["results"].append({"horizon_seconds": horizon, "metadata": f"horizon-{horizon}s.json", "checkpoint": str(checkpoint.relative_to(staging))})
            save_json(staging / "experiment_manifest.incomplete.json", metadata)
            print(f"[gatv2-gru] horizon={horizon}s complete parameters={result.parameter_count}")
        metadata["status"] = "complete"
        metadata["elapsed_seconds"] = time.perf_counter() - started
        save_json(staging / "experiment_manifest.json", metadata)
        (staging / "experiment_manifest.incomplete.json").unlink()
        if destination.exists():
            raise FileExistsError(f"refusing to replace output created during training: {destination}")
        promote_experiment_staging(
            staging,
            destination,
            kind="gatv2-gru",
            validator=lambda path: validate_gat_refit_staging(path, require_source=False, expected_budgets=None),
        )
        return destination
    except BaseException as exc:
        try:
            save_json(
                staging / "incomplete_run.json",
                {
                    "schema_version": TRAINING_SCHEMA_VERSION,
                    "status": "incomplete",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "elapsed_seconds": time.perf_counter() - started,
                },
            )
        finally:
            print(f"[gatv2-gru] incomplete run preserved at {staging}")
        raise


def _prediction_records(samples, predictions, horizon: int) -> list[dict[str, object]]:
    records = []
    for sample in sorted(samples, key=lambda item: item.sample_id):
        output = predictions[sample.sample_id]
        ranking = rank_services(output)
        records.append({
            "sample_id": sample.sample_id,
            "incident_id": sample.incident_id,
            "split": sample.split,
            "horizon_seconds": horizon,
            "target_service_index": sample.label.target_service_index,
            "ranked_service_indices": [item.service_index for item in ranking],
            "scores": [item.score for item in ranking],
        })
    return records


def _load_frozen_settings(source_root: Path, horizon: int, *, seed: int):
    try:
        manifest = json.loads((source_root / "experiment_manifest.json").read_text(encoding="utf-8"))
        metadata = json.loads((source_root / f"horizon-{horizon}s.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingContractError("cannot read frozen Checkpoint 2.4 settings") from exc
    if (manifest.get("schema_version") != TRAINING_SCHEMA_VERSION or manifest.get("status") != "complete"
            or manifest.get("test_loaded") is not False or manifest.get("splits") != ["train", "validation"]):
        raise TrainingContractError("frozen source training run is not train/validation-only and complete")
    selected = metadata.get("selected_config")
    budget = metadata.get("refit_epoch_budget")
    if not isinstance(selected, dict) or not isinstance(budget, int) or budget <= 0 or metadata.get("horizon_seconds") != horizon:
        raise TrainingContractError(f"frozen settings are incomplete for {horizon}s")
    if selected.get("seed") != seed:
        raise TrainingContractError("requested seed does not match the frozen Checkpoint 2.4 seed")
    from clinweave.ml.training import TrainingConfig
    return TrainingConfig(**selected), budget, metadata


def run_refit_only_experiment(
    dataset: Path | str,
    output: Path | str,
    *,
    source_training: Path | str = Path("artifacts/gat_gru_results/checkpoint-2-4-full"),
    seed: int = 20270107,
    max_incidents: int | None = None,
    smoke: bool = False,
    threads: int = 1,
) -> Path:
    """Refit frozen Checkpoint 2.4 settings without repeating CV."""
    destination = Path(output)
    staging = destination.with_name(destination.name + ".tmp")
    if destination.exists() or staging.exists():
        raise FileExistsError("refit-only output or staging directory already exists")
    if smoke and max_incidents is None:
        max_incidents = 6
    started = time.perf_counter()
    staging.mkdir(parents=True, exist_ok=False)
    try:
        reader = PreparedDatasetReader(dataset)
        train = reader.load("train")
        validation = reader.load("validation")
        if max_incidents is not None:
            train_ids = sorted({sample.incident_id for sample in train})[:max_incidents]
            validation_ids = sorted({sample.incident_id for sample in validation})[:max_incidents]
            train = tuple(sample for sample in train if sample.incident_id in train_ids)
            validation = tuple(sample for sample in validation if sample.incident_id in validation_ids)
        if len({sample.incident_id for sample in train}) < 1:
            raise TrainingContractError("refit-only selection has no training incidents")
        source_root = resolve_repository_path(source_training)
        settings = {h: _load_frozen_settings(source_root, h, seed=seed) for h in HORIZONS_SECONDS}
        if any(config.threads != threads for config, _, _ in settings.values()):
            raise TrainingContractError("--threads must match the frozen Checkpoint 2.4 setting")
        metadata = {
            "schema_version": TRAINING_SCHEMA_VERSION,
            "protocol_version": REFIT_PROTOCOL_VERSION,
            "mode": "refit-only",
            "dataset_provenance": reader.provenance(),
            # Keep the repository-relative convention in the manifest for
            # portability; source_root above is the resolved read path.
            "source_training": str(Path(source_training)),
            "source_training_manifest_sha256": _sha256_file(source_root / "experiment_manifest.json"),
            "seed": seed,
            "splits": ["train", "validation"],
            "test_loaded": False,
            "max_incidents": max_incidents,
            "rng_reset_policy": "reset Python, NumPy and PyTorch immediately before each refit model construction",
            "results": [],
        }
        save_json(staging / "experiment_manifest.incomplete.json", metadata)
        (staging / "models").mkdir()
        (staging / "results").mkdir()
        (staging / "predictions").mkdir()
        for horizon in HORIZONS_SECONDS:
            selected_config, epoch_budget, source_metadata = settings[horizon]
            horizon_train = tuple(sample for sample in train if sample.horizon_seconds == horizon)
            horizon_validation = tuple(sample for sample in validation if sample.horizon_seconds == horizon)
            refit_config = type(selected_config)(**{**selected_config.as_dict(), "seed": seed + 9000})
            print(f"[gatv2-gru-refit] horizon={horizon}s training")
            result = final_refit_horizon(horizon_train, horizon, config=refit_config, epoch_budget=epoch_budget,
                                         refit_seed=seed + 9000,
                                         progress=lambda message, horizon=horizon: print(f"[gatv2-gru-refit] {horizon}s {message}"))
            checkpoint = save_checkpoint_from_refit(result, staging / "models" / f"gatv2-gru-{horizon}s.pt", selected_config, reader.provenance())
            split_results = {}
            for split, selected in (("train", horizon_train), ("validation", horizon_validation)):
                predictions = predict_with_trained_model(result.model, selected, batch_size=selected_config.batch_size)
                metrics = evaluate_predictions(selected, predictions, split=split, horizon_seconds=horizon)
                EvaluationResult(
                    model_identity=f"gatv2-gru-refit-{horizon}s", split=split, horizon_seconds=horizon, seed=seed,
                    configuration={"training_schema_version": TRAINING_SCHEMA_VERSION, "protocol_version": REFIT_PROTOCOL_VERSION,
                                   "selected_config": selected_config.as_dict(), "refit_epoch_budget": epoch_budget,
                                   "scores_are_probabilities": False}, dataset_provenance=reader.provenance(), metrics=metrics,
                ).save(staging / "results" / f"gatv2-gru-{split}-{horizon}s.json")
                save_json(staging / "predictions" / f"gatv2-gru-{split}-{horizon}s.json", {"records": _prediction_records(selected, predictions, horizon)})
                split_results[split] = metrics.to_dict()
            parity = {split: verify_checkpoint_reload_parity(result.model, checkpoint, selected, split=split, horizon_seconds=horizon,
                                                              batch_size=selected_config.batch_size)
                      for split, selected in (("train", horizon_train), ("validation", horizon_validation))}
            horizon_meta = {**result.metadata(), "protocol_version": REFIT_PROTOCOL_VERSION, "selected_config": selected_config.as_dict(),
                            "refit_epoch_budget": epoch_budget, "source_horizon_metadata_sha256": _sha256_file(source_root / f"horizon-{horizon}s.json"),
                            "source_refit_epoch_budget": source_metadata.get("refit_epoch_budget"), "model_state_fingerprint": model_state_fingerprint(result.model),
                            "checkpoint_sha256": _sha256_file(checkpoint),
                            "configuration_fingerprint": configuration_fingerprint({
                                "architecture_config": result.model.config.as_dict(),
                                "selected_training_config": selected_config.as_dict(),
                                "actual_training_config": result.training_config.as_dict(),
                                "refit_epoch_budget": epoch_budget,
                            }),
                            "reload_parity": parity, "evaluation_metrics": split_results,
                            "checkpoint": str(checkpoint.relative_to(staging))}
            save_json(staging / f"horizon-{horizon}s.json", horizon_meta)
            metadata["results"].append({"horizon_seconds": horizon, "metadata": f"horizon-{horizon}s.json", "checkpoint": str(checkpoint.relative_to(staging))})
            save_json(staging / "experiment_manifest.incomplete.json", metadata)
        metadata["status"] = "complete"
        metadata["elapsed_seconds"] = time.perf_counter() - started
        save_json(staging / "experiment_manifest.json", metadata)
        (staging / "experiment_manifest.incomplete.json").unlink()
        promote_experiment_staging(staging, destination, kind="gatv2-gru-refit", validator=validate_gat_refit_staging)
        return destination
    except BaseException as exc:
        save_json(staging / "incomplete_run.json", {"schema_version": TRAINING_SCHEMA_VERSION, "protocol_version": REFIT_PROTOCOL_VERSION,
                                                      "status": "incomplete", "error_type": type(exc).__name__, "error": str(exc)})
        print(f"[gatv2-gru-refit] incomplete run preserved at {staging}")
        raise


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint_from_refit(result, path, selected_config, provenance):
    """Use the shared checkpoint schema for a frozen refit result."""
    from clinweave.ml.training import save_refit_checkpoint
    return save_refit_checkpoint(result, path, selected_config=selected_config, refit_epoch_budget=result.epoch_budget, provenance=provenance)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/ml_datasets/clinweave-final-001-2-1E"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20270107)
    parser.add_argument("--max-incidents", type=int, help="bound train and validation incident counts")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--smoke", action="store_true", help="run six incidents per split with a short bounded search")
    parser.add_argument("--refit-only", action="store_true", help="load frozen Checkpoint 2.4 settings and skip cross-validation")
    parser.add_argument("--source-training", type=Path, default=Path("artifacts/gat_gru_results/checkpoint-2-4-full"))
    parser.add_argument("--finalize-staging", action="store_true", help="validate and promote completed staging without retraining")
    parser.add_argument("--staging-dir", type=Path, help="explicit staging directory for --finalize-staging")
    args = parser.parse_args()
    if args.finalize_staging:
        if args.staging_dir is None:
            raise TrainingContractError("--staging-dir is required with --finalize-staging")
        report = promote_experiment_staging(args.staging_dir, args.output, kind="gatv2-gru-refit", validator=validate_gat_refit_staging)
        print(json.dumps({"status": "promoted", "destination": str(args.output), "attempts": report["attempts"]}, indent=2))
        return 0
    if args.staging_dir is not None:
        raise TrainingContractError("--staging-dir requires --finalize-staging")
    max_incidents = args.max_incidents if args.max_incidents is not None else (6 if args.smoke else None)
    max_epochs = min(args.max_epochs, 20) if args.smoke else args.max_epochs
    patience = min(args.patience, 5) if args.smoke else args.patience
    if args.refit_only:
        run_refit_only_experiment(args.dataset, args.output, seed=args.seed, source_training=args.source_training,
                                  max_incidents=args.max_incidents, smoke=args.smoke, threads=args.threads)
    else:
        run_gat_gru_experiment(args.dataset, args.output, seed=args.seed, max_incidents=max_incidents, smoke=args.smoke,
                               batch_size=args.batch_size, max_epochs=max_epochs, patience=patience, threads=args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
