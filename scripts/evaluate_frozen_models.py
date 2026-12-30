"""Explicitly authorized final held-out evaluation for the frozen registry."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

# Support both module and direct script execution from a source checkout.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for _path in (PROJECT_ROOT, SRC_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from clinweave.ml.baselines import (
    DependencyAwareBaseline,
    DependencyAwareBaselineConfig,
    GraphBaseline,
    GraphBaselineConfig,
    RandomBaseline,
    StatisticalBaseline,
    StatisticalBaselineConfig,
)
from clinweave.ml.evaluation import HORIZONS_SECONDS, PreparedDatasetReader, RCAOutput, evaluate_predictions
from clinweave.ml.final_evaluation import markdown_report, metric_confidence_intervals, paired_incident_bootstrap
from clinweave.ml.model_registry import FROZEN_MODEL_IDS, RegistryError, frozen_model_entry, load_and_verify_registry, sha256_file
from clinweave.ml.training import load_trained_model, predict_with_trained_model
from clinweave.ml.xgb_baseline import XGBRankerRCA
from scripts.experiment_promotion import promote_experiment_staging, resolve_repository_path
from scripts.run_ablations import load_ablation_checkpoint


EVALUATION_SCHEMA_VERSION = "2.5C-evaluation-1"


def _json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _repo_path(value: str, root: Path) -> Path:
    return resolve_repository_path(value, base_dir=root)


def _code_revision(root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    return result.stdout.strip() or "unavailable"


def _baseline(entry: dict[str, Any]) -> Any:
    config = entry.get("configuration", {})
    model_id = entry["model_id"]
    if model_id == "uniform-random":
        return RandomBaseline(int(config.get("seed", 0)))
    if model_id == "statistical":
        return StatisticalBaseline(StatisticalBaselineConfig(**config["config"]))
    if model_id == "graph-statistical":
        statistical = config["statistical"]
        return GraphBaseline(
            StatisticalBaselineConfig(**statistical["config"]),
            GraphBaselineConfig(**config["graph"]),
        )
    if model_id == "dependency-aware-statistical":
        statistical = config["statistical"]
        return DependencyAwareBaseline(
            StatisticalBaselineConfig(**statistical["config"]),
            DependencyAwareBaselineConfig(**config["dependency_aware"]),
        )
    raise RegistryError(f"unsupported baseline registry entry: {model_id}")


def _predictor(entry: dict[str, Any], horizon: int, repo_root: Path) -> Callable[[tuple], dict[str, RCAOutput]]:
    kind = entry["kind"]
    if kind == "baseline":
        baseline = _baseline(entry)
        return lambda samples: {sample.sample_id: baseline.predict(sample, authorize_test=True) for sample in samples}
    if kind == "xgboost":
        model = XGBRankerRCA.load(_repo_path(entry["model_directory"], repo_root))
        return lambda samples: {sample.sample_id: model.predict(sample, authorize_test=True) for sample in samples}
    if kind == "gatv2-gru":
        checkpoint = _repo_path(entry["checkpoints"][str(horizon)], repo_root)
        model, _ = load_trained_model(checkpoint, expected_horizon=horizon)
        return lambda samples: predict_with_trained_model(model, samples, authorize_test=True)
    if kind == "ablation":
        checkpoint = _repo_path(entry["checkpoints"][str(horizon)], repo_root)
        model, _ = load_ablation_checkpoint(checkpoint, expected_variant=entry["variant"], expected_horizon=horizon)
        return lambda samples: predict_with_trained_model(model, samples, authorize_test=True)
    raise RegistryError(f"unsupported frozen model kind: {kind}")


def _records(samples, predictions: dict[str, RCAOutput], runtime_seconds: float) -> list[dict[str, Any]]:
    from clinweave.ml.evaluation import rank_services

    return [
        {
            "sample_id": sample.sample_id,
            "incident_id": sample.incident_id,
            "target_service_index": sample.label.target_service_index,
            "ranked_service_indices": [item.service_index for item in rank_services(predictions[sample.sample_id])],
            "scores": list(predictions[sample.sample_id].scores),
            "inference_seconds": runtime_seconds / len(samples),
        }
        for sample in sorted(samples, key=lambda item: item.sample_id)
    ]


def _validate_staging(path: Path) -> dict[str, Any]:
    manifest_path = path / "evaluation_manifest.json"
    if not manifest_path.is_file():
        raise RegistryError("evaluation manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest.get("test_authorized") is not True:
        raise RegistryError("evaluation staging is incomplete or not explicitly authorized")
    if tuple(manifest.get("model_ids", ())) != FROZEN_MODEL_IDS:
        raise RegistryError("evaluation staging does not contain the frozen model list")
    if manifest.get("incident_count_per_horizon") != 21 or manifest.get("test_loaded") is not True:
        raise RegistryError("evaluation staging has an invalid held-out count or access record")
    results = manifest.get("results")
    if not isinstance(results, list) or len(results) != len(FROZEN_MODEL_IDS) * len(HORIZONS_SECONDS):
        raise RegistryError("evaluation staging result count is incomplete")
    for item in results:
        result_path = path / str(item.get("path", ""))
        if not result_path.is_file():
            raise RegistryError(f"evaluation result is missing: {result_path}")
    for report in (path / "comparative_report.json", path / "comparative_report.md"):
        if not report.is_file():
            raise RegistryError(f"evaluation report is missing: {report}")
    return manifest


def evaluate_frozen_models(
    dataset: Path | str,
    registry: Path | str,
    output: Path | str,
    *,
    authorize_test_evaluation: bool = False,
    seed: int = 20270107,
    bootstrap_resamples: int = 2000,
    repo_root: Path | None = None,
) -> Path:
    """Evaluate only frozen models after explicit test authorization."""
    if not authorize_test_evaluation:
        raise PermissionError("final held-out evaluation requires --authorize-test-evaluation")
    root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
    destination = _repo_path(output, root)
    staging = destination.with_name(destination.name + ".tmp")
    if destination.exists() or staging.exists():
        raise FileExistsError("evaluation destination or staging directory already exists")
    frozen = load_and_verify_registry(registry, repo_root=root)
    dataset_root = _repo_path(dataset, root)
    dataset_manifest_path = dataset_root / "dataset_manifest.json"
    if not dataset_manifest_path.is_file() or sha256_file(dataset_manifest_path) != frozen["dataset"].get("manifest_sha256"):
        raise RegistryError("evaluation dataset does not match the frozen dataset manifest")
    split_path = _repo_path(frozen["split_provenance"]["split_manifest"]["path"], root)
    reader = PreparedDatasetReader(dataset_root, split_manifest_path=split_path)
    # This is the sole authorized test boundary in the project runner.
    test_samples = reader.load("test", authorize_test=True)
    if len({sample.incident_id for sample in test_samples}) != 21:
        raise RegistryError("held-out test partition must contain exactly 21 incidents")
    by_horizon = {}
    for horizon in HORIZONS_SECONDS:
        selected = tuple(sample for sample in test_samples if sample.horizon_seconds == horizon)
        if len(selected) != 21 or len({sample.incident_id for sample in selected}) != 21:
            raise RegistryError(f"held-out test partition is not exactly 21 incidents at {horizon}s")
        by_horizon[horizon] = selected

    staging.mkdir(parents=True)
    evaluation_revision = _code_revision(root)
    manifest = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "status": "incomplete",
        "test_authorized": True,
        "test_loaded": True,
        "registry_path": str(registry),
        "dataset_path": str(dataset),
        "registry_manifest_sha256": sha256_file(_repo_path(registry, root) / "freeze_manifest.json" if _repo_path(registry, root).is_dir() else _repo_path(registry, root)),
        "registry_code_revision": frozen.get("code_revision"),
        "evaluation_code_revision": evaluation_revision,
        "model_ids": list(FROZEN_MODEL_IDS),
        "horizons_seconds": list(HORIZONS_SECONDS),
        "primary_horizon_seconds": 60,
        "incident_count_per_horizon": 21,
        "seed": seed,
        "bootstrap_resamples": bootstrap_resamples,
        "results": [],
    }
    _json(staging / "evaluation_manifest.incomplete.json", manifest)
    result_payloads: list[dict[str, Any]] = []
    predictions_by_model_horizon: dict[tuple[str, int], dict[str, RCAOutput]] = {}
    for model_id in FROZEN_MODEL_IDS:
        entry = frozen_model_entry(frozen, model_id)
        for horizon in HORIZONS_SECONDS:
            samples = by_horizon[horizon]
            started = time.perf_counter()
            predictions = _predictor(entry, horizon, root)(samples)
            runtime = time.perf_counter() - started
            predictions_by_model_horizon[(model_id, horizon)] = predictions
            metrics = evaluate_predictions(samples, predictions, split="test", horizon_seconds=horizon).to_dict()
            metrics.update(metric_confidence_intervals(metrics))
            result = {
                "schema_version": EVALUATION_SCHEMA_VERSION,
                "model_id": model_id,
                "split": "test",
                "horizon_seconds": horizon,
                "configuration": entry.get("configuration"),
                "model_provenance": {"registry_model_entry": entry, "registry_code_revision": frozen.get("code_revision")},
                "evaluation_code_revision": evaluation_revision,
                "dataset_provenance": frozen.get("dataset", {}).get("provenance"),
                "runtime_seconds": runtime,
                "metrics": metrics,
                "records": _records(samples, predictions, runtime),
            }
            result_path = staging / "results" / model_id / f"{horizon}s.json"
            _json(result_path, result)
            result_payloads.append({"model_id": model_id, "horizon_seconds": horizon, "path": str(result_path.relative_to(staging))})
            manifest["results"] = result_payloads
            _json(staging / "evaluation_manifest.incomplete.json", manifest)

    comparisons: list[dict[str, Any]] = []
    for horizon in HORIZONS_SECONDS:
        baseline = predictions_by_model_horizon[("xgboost-ranker", horizon)]
        for comparator in ("gatv2-gru", "gru-only", "gatv2-only", "without-edge-attributes", "without-application-logs", "without-traces", "metrics-only"):
            comparisons.append({
                "horizon_seconds": horizon,
                "left_model": comparator,
                "right_model": "xgboost-ranker",
                "comparison": paired_incident_bootstrap(
                    by_horizon[horizon], predictions_by_model_horizon[(comparator, horizon)], baseline,
                    seed=seed + horizon + FROZEN_MODEL_IDS.index(comparator), resamples=bootstrap_resamples,
                ),
            })
    comparative = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "primary_horizon_seconds": 60,
        "secondary_horizons_seconds": [20, 40],
        "test_authorized": True,
        "incident_level_bootstrap": True,
        "results": [json.loads((staging / item["path"]).read_text(encoding="utf-8")) for item in result_payloads],
        "paired_comparisons": comparisons,
        "limitations": [
            "21 synthetic held-out incidents per horizon limit precision.",
            "Results are not evidence of production clinical performance.",
            "The training-baseline normalization was fitted once before internal CV.",
            "No training, tuning, normalization refitting, or threshold adjustment occurred at evaluation.",
        ],
    }
    _json(staging / "comparative_report.json", comparative)
    (staging / "comparative_report.md").write_text(markdown_report(comparative), encoding="utf-8")
    manifest["status"] = "complete"
    manifest["comparative_report"] = "comparative_report.json"
    _json(staging / "evaluation_manifest.json", manifest)
    (staging / "evaluation_manifest.incomplete.json").unlink()
    promote_experiment_staging(staging, destination, kind="final-held-out-evaluation", validator=_validate_staging)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/ml_datasets/clinweave-final-001-2-1E"))
    parser.add_argument("--registry", type=Path, default=Path("artifacts/model_registry/checkpoint-2-5C-frozen"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/final_evaluation/checkpoint-2-5C"))
    parser.add_argument("--seed", type=int, default=20270107)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--authorize-test-evaluation", action="store_true", help="required explicit held-out evaluation authorization")
    args = parser.parse_args()
    evaluate_frozen_models(
        args.dataset,
        args.registry,
        args.output,
        authorize_test_evaluation=args.authorize_test_evaluation,
        seed=args.seed,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
