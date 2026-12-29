"""Bounded XGBoost RCA ranking experiments on train and validation only."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from clinweave.ml.evaluation import HORIZONS_SECONDS, EvaluationResult, PreparedDatasetReader, evaluate_predictions
from clinweave.ml.xgb_baseline import XGB_SCHEMA_VERSION, XGBRankerRCA


def run_xgb_experiment(
    dataset: Path | str,
    output: Path | str,
    *,
    seed: int = 0,
    max_incidents: int | None = None,
) -> Path:
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite XGBoost output: {destination}")
    if max_incidents is not None and max_incidents <= 0:
        raise ValueError("max_incidents must be positive")
    started = time.perf_counter()
    reader = PreparedDatasetReader(dataset)
    train = reader.load("train")
    validation = reader.load("validation")
    if max_incidents is not None:
        train_ids = sorted({sample.incident_id for sample in train})[:max_incidents]
        validation_ids = sorted({sample.incident_id for sample in validation})[:max_incidents]
        train = tuple(sample for sample in train if sample.incident_id in train_ids)
        validation = tuple(sample for sample in validation if sample.incident_id in validation_ids)
    model = XGBRankerRCA(seed=seed)
    model.fit(train, provenance=reader.provenance())
    destination.mkdir(parents=True)
    model_dir = model.save(destination / "model")
    result_records: list[dict[str, object]] = []
    for split, samples in (("train", train), ("validation", validation)):
        for horizon in HORIZONS_SECONDS:
            selected = tuple(sample for sample in samples if sample.horizon_seconds == horizon)
            predictions = {sample.sample_id: model.predict(sample) for sample in selected}
            metrics = evaluate_predictions(selected, predictions, split=split, horizon_seconds=horizon)
            result = EvaluationResult(
                model_identity=model.name,
                split=split,
                horizon_seconds=horizon,
                seed=seed,
                configuration={
                    "xgb_schema_version": XGB_SCHEMA_VERSION,
                    "model_directory": str(model_dir.relative_to(destination)),
                    "selected_config": model.selected_configs[horizon].as_params(),
                    "scores_are_probabilities": False,
                },
                dataset_provenance=reader.provenance(),
                metrics=metrics,
            )
            path = destination / f"{model.name}-{split}-{horizon}s.json"
            result.save(path)
            result_records.append({"split": split, "horizon_seconds": horizon, "path": path.name})
    manifest = {
        "schema_version": XGB_SCHEMA_VERSION,
        "model_identity": model.name,
        "seed": seed,
        "dataset_provenance": reader.provenance(),
        "test_loaded": False,
        "max_incidents": max_incidents,
        "training_seconds": time.perf_counter() - started,
        "fit_seconds": model.fit_seconds,
        "selected_configs": {str(horizon): model.selected_configs[horizon].as_params() for horizon in HORIZONS_SECONDS},
        "cv_scores": model.cv_scores,
        "results": result_records,
    }
    (destination / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/ml_datasets/clinweave-final-001-2-1E"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20270107)
    parser.add_argument("--max-incidents", type=int, help="bound each train and validation split")
    parser.add_argument("--smoke", action="store_true", help="use five incidents per split unless overridden")
    args = parser.parse_args()
    limit = args.max_incidents if args.max_incidents is not None else (5 if args.smoke else None)
    run_xgb_experiment(args.dataset, args.output, seed=args.seed, max_incidents=limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
