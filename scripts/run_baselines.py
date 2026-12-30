"""Run bounded statistical RCA baselines on training and validation only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from clinweave.ml.baselines import (
    BASELINE_SCHEMA_VERSION,
    DependencyAwareBaseline,
    GraphBaseline,
    RandomBaseline,
    StatisticalBaseline,
    baseline_configuration,
)
from clinweave.ml.evaluation import HORIZONS_SECONDS, EvaluationResult, PreparedDatasetReader, evaluate_predictions


def run_baselines(
    dataset: Path | str,
    output: Path | str,
    *,
    seed: int = 0,
    splits: tuple[str, ...] = ("train", "validation"),
    max_incidents: int | None = None,
    include_dependency_aware: bool = False,
) -> Path:
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite baseline output: {destination}")
    if not splits or any(split not in {"train", "validation"} for split in splits):
        raise ValueError("baselines support only train and validation splits")
    if max_incidents is not None and max_incidents <= 0:
        raise ValueError("max_incidents must be positive")

    reader = PreparedDatasetReader(dataset)
    all_samples = {split: reader.load(split) for split in splits}
    baselines = [RandomBaseline(seed), StatisticalBaseline(), GraphBaseline()]
    if include_dependency_aware:
        baselines.append(DependencyAwareBaseline())
    destination.mkdir(parents=True)
    records: list[dict[str, object]] = []
    for split, samples in all_samples.items():
        if max_incidents is not None:
            selected_incidents = sorted({sample.incident_id for sample in samples})[:max_incidents]
            samples = tuple(sample for sample in samples if sample.incident_id in selected_incidents)
        for baseline in baselines:
            for horizon in HORIZONS_SECONDS:
                horizon_samples = tuple(sample for sample in samples if sample.horizon_seconds == horizon)
                predictions = {sample.sample_id: baseline.predict(sample) for sample in horizon_samples}
                metrics = evaluate_predictions(horizon_samples, predictions, split=split, horizon_seconds=horizon)
                result = EvaluationResult(
                    model_identity=baseline.name,
                    split=split,
                    horizon_seconds=horizon,
                    seed=seed,
                    configuration={"baseline_schema_version": BASELINE_SCHEMA_VERSION, **baseline_configuration(baseline)},
                    dataset_provenance=reader.provenance(),
                    metrics=metrics,
                )
                result_path = destination / f"{baseline.name}-{split}-{horizon}s.json"
                result.save(result_path)
                records.append({"model": baseline.name, "split": split, "horizon_seconds": horizon, "path": result_path.name})
    manifest = {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "dataset": reader.provenance(),
        "seed": seed,
        "splits": list(splits),
        "test_loaded": False,
        "max_incidents": max_incidents,
        "include_dependency_aware": include_dependency_aware,
        "results": records,
        "theoretical_chance": RandomBaseline.theoretical_chance(),
    }
    (destination / "baseline_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/ml_datasets/clinweave-final-001-2-1E"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", action="append", choices=("train", "validation"), dest="splits")
    parser.add_argument("--max-incidents", type=int)
    parser.add_argument(
        "--include-dependency-aware",
        action="store_true",
        help="also evaluate the separate dependency-aware comparator",
    )
    args = parser.parse_args()
    run_baselines(
        args.dataset,
        args.output,
        seed=args.seed,
        splits=tuple(args.splits or ("train", "validation")),
        max_incidents=args.max_incidents,
        include_dependency_aware=args.include_dependency_aware,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
