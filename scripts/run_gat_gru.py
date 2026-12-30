"""Train bounded horizon-specific GATv2-GRU RCA models on train/validation only."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from clinweave.ml.evaluation import EvaluationResult, HORIZONS_SECONDS, PreparedDatasetReader, evaluate_predictions
from clinweave.ml.training import (
    TRAINING_SCHEMA_VERSION,
    TrainingContractError,
    initial_search_configs,
    predict_with_trained_model,
    save_checkpoint,
    save_json,
    train_horizon,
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
            "model_schema_version": "2.3B-1",
            "dataset_provenance": reader.provenance(),
            "seed": seed,
            "splits": ["train", "validation"],
            "test_loaded": False,
            "max_incidents": max_incidents,
            "smoke": smoke,
            "runtime": {"device": "cpu", "threads": threads, "deterministic_algorithms": True},
            "search_configurations": [config.as_dict() for config in initial_search_configs(seed=seed, batch_size=batch_size, max_epochs=max_epochs, patience=patience, threads=threads)],
            "results": [],
        }
        save_json(staging / "experiment_manifest.incomplete.json", metadata)
        (staging / "models").mkdir()
        (staging / "results").mkdir()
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
            horizon_metadata = {
                **result.metadata(),
                "dataset_provenance": reader.provenance(),
                "train_incident_count": len({sample.incident_id for sample in horizon_train}),
                "validation_incident_count": len({sample.incident_id for sample in horizon_validation}),
                "checkpoint": str(checkpoint.relative_to(staging)),
                "elapsed_seconds": time.perf_counter() - horizon_started,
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
        staging.rename(destination)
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
    args = parser.parse_args()
    max_incidents = args.max_incidents if args.max_incidents is not None else (6 if args.smoke else None)
    max_epochs = min(args.max_epochs, 20) if args.smoke else args.max_epochs
    patience = min(args.patience, 5) if args.smoke else args.patience
    run_gat_gru_experiment(
        args.dataset,
        args.output,
        seed=args.seed,
        max_incidents=max_incidents,
        smoke=args.smoke,
        batch_size=args.batch_size,
        max_epochs=max_epochs,
        patience=patience,
        threads=args.threads,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
