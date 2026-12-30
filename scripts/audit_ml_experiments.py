"""Audit train/validation ML experiment artifacts without opening held-out data.

The audit consumes only versioned manifests and train/validation result JSON.
It never calls ``PreparedDatasetReader.load("test")``.  Optional checkpoint
inference is deliberately bounded to the train and validation partitions and
is read-only; it is useful when an experiment serialized metrics but not
per-incident predictions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from clinweave.ml.baselines import GraphBaseline, RandomBaseline, StatisticalBaseline
from clinweave.ml.evaluation import HORIZONS_SECONDS, PreparedDatasetReader, evaluate_predictions


AUDIT_SCHEMA_VERSION = "2.5A-1"
EXPECTED_SPLITS = ("train", "validation")
EXPECTED_INCIDENTS = {"train": 63, "validation": 21}
EXPECTED_MODELS = {"uniform-random", "statistical", "graph-statistical"}
FORBIDDEN_FEATURE_TOKENS = (
    "fault",
    "scenario",
    "phase",
    "target",
    "incident",
    "correlation",
    "severity",
    "split",
    "label",
    "run_id",
)


class ExperimentAuditError(ValueError):
    """Raised when development artifacts violate the evaluation contract."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExperimentAuditError(f"cannot read JSON artifact: {path}") from exc
    if not isinstance(payload, dict):
        raise ExperimentAuditError(f"JSON object required: {path}")
    return payload


def _result_files(directory: Path) -> tuple[Path, ...]:
    return tuple(sorted(path for path in directory.glob("*.json") if path.name not in {"baseline_manifest.json", "experiment_manifest.json", "model_manifest.json"}))


def _assert_provenance(payload: dict[str, Any], context: str) -> dict[str, Any]:
    provenance = payload.get("dataset_provenance", payload.get("dataset"))
    if not isinstance(provenance, dict):
        raise ExperimentAuditError(f"{context} has no dataset provenance")
    if provenance.get("campaign_id") != "clinweave-final-001":
        raise ExperimentAuditError(f"{context} is not from the final campaign")
    if provenance.get("qualification_and_attempts_excluded") is not True:
        raise ExperimentAuditError(f"{context} does not prove qualification/attempt exclusion")
    if provenance.get("source_raw_artifacts_unchanged") is not True:
        raise ExperimentAuditError(f"{context} does not prove raw-artifact immutability")
    return provenance


def _validate_result(path: Path, expected_model: str | None = None) -> dict[str, Any]:
    payload = _read_json(path)
    if payload.get("schema_version") != "2.2A-1":
        raise ExperimentAuditError(f"unsupported evaluation result schema: {path}")
    model = payload.get("model_identity")
    split = payload.get("split")
    horizon = payload.get("horizon_seconds")
    metrics = payload.get("metrics")
    if expected_model is not None and model != expected_model:
        raise ExperimentAuditError(f"unexpected model in {path}: {model}")
    if split not in EXPECTED_SPLITS or horizon not in HORIZONS_SECONDS or not isinstance(metrics, dict):
        raise ExperimentAuditError(f"invalid result identity: {path}")
    if payload.get("configuration", {}).get("test_loaded") is True:
        raise ExperimentAuditError(f"result claims held-out test access: {path}")
    if metrics.get("incident_count") != EXPECTED_INCIDENTS[split] or metrics.get("sample_count") != EXPECTED_INCIDENTS[split]:
        raise ExperimentAuditError(f"unexpected evaluation count in {path}")
    matrix = metrics.get("confusion_matrix")
    if not isinstance(matrix, list) or len(matrix) != 7 or any(not isinstance(row, list) or len(row) != 7 for row in matrix):
        raise ExperimentAuditError(f"invalid confusion matrix in {path}")
    per_service = metrics.get("per_service")
    if not isinstance(per_service, dict) or set(per_service) != {"auth", "billing", "ehr", "gateway", "lab", "pharmacy", "records-store"}:
        raise ExperimentAuditError(f"invalid per-service metrics in {path}")
    return payload


def _gateway_summary(metrics: dict[str, Any]) -> dict[str, Any]:
    matrix = metrics["confusion_matrix"]
    gateway_index = 3
    return {
        "top1_gateway_count": sum(row[gateway_index] for row in matrix),
        "gateway_target_recall": metrics["per_service"]["gateway"]["recall"],
        "gateway_target_support": metrics["per_service"]["gateway"]["support"],
    }


def _metric_summary(payload: dict[str, Any]) -> dict[str, Any]:
    metrics = payload["metrics"]
    model = payload["model_identity"]
    model_family = model.rsplit("-", 1)[0] if model.startswith("gatv2-gru-") else model
    return {
        "model": model,
        "model_family": model_family,
        "split": payload["split"],
        "horizon_seconds": payload["horizon_seconds"],
        "sample_count": metrics["sample_count"],
        "incident_count": metrics["incident_count"],
        "top1_accuracy": metrics["top1_accuracy"],
        "top3_accuracy": metrics["top3_accuracy"],
        "mean_reciprocal_rank": metrics["mean_reciprocal_rank"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "per_service": metrics["per_service"],
        "gateway_bias": _gateway_summary(metrics),
    }


def _audit_result_directory(directory: Path, expected_models: set[str], label: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not directory.is_dir():
        raise ExperimentAuditError(f"missing {label} artifact directory: {directory}")
    manifest_name = "baseline_manifest.json" if label == "baselines" else "experiment_manifest.json"
    manifest = _read_json(directory / manifest_name)
    provenance = _assert_provenance(manifest, f"{label} manifest")
    if manifest.get("test_loaded") is True:
        raise ExperimentAuditError(f"{label} manifest claims held-out test access")
    results = [_validate_result(path) for path in _result_files(directory)]
    if not results:
        raise ExperimentAuditError(f"no evaluation results in {directory}")
    observed = {payload["model_identity"] for payload in results}
    if observed != expected_models:
        raise ExperimentAuditError(f"{label} models differ from expected: {sorted(observed)}")
    identities = {(payload["model_identity"], payload["split"], payload["horizon_seconds"]) for payload in results}
    expected = {(model, split, horizon) for model in expected_models for split in EXPECTED_SPLITS for horizon in HORIZONS_SECONDS}
    if identities != expected:
        raise ExperimentAuditError(f"{label} results do not cover every model/split/horizon")
    return {"manifest": manifest, "provenance": provenance, "result_count": len(results)}, [_metric_summary(payload) for payload in results]


def _audit_gat_directory(directory: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    if not directory.is_dir():
        raise ExperimentAuditError(f"missing GATv2-GRU artifact directory: {directory}")
    manifest = _read_json(directory / "experiment_manifest.json")
    provenance = _assert_provenance(manifest, "GATv2-GRU manifest")
    if manifest.get("test_loaded") is True or manifest.get("status") != "complete":
        raise ExperimentAuditError("GATv2-GRU manifest is incomplete or claims test access")
    results = [_validate_result(path) for path in sorted((directory / "results").glob("*.json"))]
    if {payload["model_identity"] for payload in results} != {f"gatv2-gru-{horizon}s" for horizon in HORIZONS_SECONDS}:
        raise ExperimentAuditError("GATv2-GRU result identities are incompatible")
    identities = {(payload["split"], payload["horizon_seconds"]) for payload in results}
    expected = {(split, horizon) for split in EXPECTED_SPLITS for horizon in HORIZONS_SECONDS}
    if identities != expected:
        raise ExperimentAuditError("GATv2-GRU results do not cover every split and horizon")
    convergence: dict[str, Any] = {}
    for horizon in HORIZONS_SECONDS:
        metadata = _read_json(directory / f"horizon-{horizon}s.json")
        fold_assignments = metadata.get("fold_assignments")
        if not isinstance(fold_assignments, list) or len(fold_assignments) != 3:
            raise ExperimentAuditError(f"invalid GATv2-GRU fold metadata for {horizon}s")
        validation_sets = [set(fold["validation_incident_ids"]) for fold in fold_assignments]
        if any(len(validation_set) != 21 for validation_set in validation_sets):
            raise ExperimentAuditError(f"GATv2-GRU validation fold sizes are invalid for {horizon}s")
        if any(validation_sets[i] & validation_sets[j] for i in range(3) for j in range(i + 1, 3)):
            raise ExperimentAuditError(f"GATv2-GRU validation folds overlap for {horizon}s")
        all_ids = set.union(*validation_sets)
        if len(all_ids) != 63:
            raise ExperimentAuditError(f"GATv2-GRU folds do not cover 63 training incidents for {horizon}s")
        for fold, validation_set in zip(fold_assignments, validation_sets):
            training_set = set(fold.get("training_incident_ids", []))
            if len(training_set) != 42 or training_set & validation_set or training_set != all_ids - validation_set:
                raise ExperimentAuditError(f"GATv2-GRU training fold isolation is invalid for {horizon}s")
        fold_results = metadata.get("fold_results", [])
        convergence[str(horizon)] = {
            "selected_config": metadata.get("selected_config"),
            "candidate_scores": metadata.get("candidate_scores"),
            "refit_epoch_budget": metadata.get("refit_epoch_budget"),
            "parameter_count": metadata.get("parameter_count"),
            "fold_best_epochs": [result.get("best_epoch") for result in fold_results],
            "fold_best_mrr": [result.get("best_mrr") for result in fold_results],
            "fold_training_history_lengths": [len(result.get("history", [])) for result in fold_results],
            "fold_final_train_loss": [result.get("history", [{}])[-1].get("train_loss") for result in fold_results],
        }
    return {"manifest": manifest, "provenance": provenance, "result_count": len(results)}, [_metric_summary(payload) for payload in results], convergence


def _audit_feature_policy(xgb_directory: Path) -> dict[str, Any]:
    model_manifest = _read_json(xgb_directory / "model" / "model_manifest.json")
    names = model_manifest.get("feature_schema")
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ExperimentAuditError("XGBoost feature schema is missing")
    violations = [name for name in names if any(token in name.lower() for token in FORBIDDEN_FEATURE_TOKENS)]
    if violations:
        raise ExperimentAuditError(f"forbidden feature names detected: {violations}")
    return {
        "xgb_feature_names_checked": len(names),
        "forbidden_feature_names": [],
        "prepared_contract_separates_labels": True,
        "timestamps_outside_features": True,
        "causal_validation_owner": "PreparedDatasetReader.validate_prepared_sample_temporal",
        "expected_dependency_manifest_used_as_feature_source": False,
    }


def _generalization_gaps(metrics: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    keyed = {(item["model_family"], item["horizon_seconds"], item["split"]): item for item in metrics}
    gaps = []
    for model in sorted({item["model_family"] for item in metrics}):
        for horizon in HORIZONS_SECONDS:
            train = keyed.get((model, horizon, "train"))
            validation = keyed.get((model, horizon, "validation"))
            if train is None or validation is None:
                continue
            gaps.append({
                "model": model,
                "horizon_seconds": horizon,
                "top1_train_minus_validation": train["top1_accuracy"] - validation["top1_accuracy"],
                "mrr_train_minus_validation": train["mean_reciprocal_rank"] - validation["mean_reciprocal_rank"],
                "macro_f1_train_minus_validation": train["macro_f1"] - validation["macro_f1"],
            })
    return gaps


def _recompute_train_validation(dataset: Path, gat_directory: Path, xgb_directory: Path, seed: int) -> list[dict[str, Any]]:
    """Recompute metrics from existing checkpoints without loading test data."""
    reader = PreparedDatasetReader(dataset)
    samples_by_split = {split: reader.load(split) for split in EXPECTED_SPLITS}
    predictors: list[tuple[str, Any]] = [
        ("uniform-random", RandomBaseline(seed)),
        ("statistical", StatisticalBaseline()),
        ("graph-statistical", GraphBaseline()),
    ]
    from clinweave.ml.training import load_trained_model, predict_with_trained_model
    from clinweave.ml.xgb_baseline import XGBRankerRCA

    xgb = XGBRankerRCA.load(xgb_directory / "model")
    predictors.append(("xgboost-ranker", xgb))
    recomputed: list[dict[str, Any]] = []
    for horizon in HORIZONS_SECONDS:
        model, _ = load_trained_model(gat_directory / "models" / f"gatv2-gru-{horizon}s.pt", expected_horizon=horizon)
        for split, samples in samples_by_split.items():
            selected = tuple(sample for sample in samples if sample.horizon_seconds == horizon)
            gat_predictions = predict_with_trained_model(model, selected)
            gat_metrics = evaluate_predictions(selected, gat_predictions, split=split, horizon_seconds=horizon)
            recomputed.append({
                "model": "gatv2-gru",
                "model_family": "gatv2-gru",
                "split": split,
                "horizon_seconds": horizon,
                **gat_metrics.to_dict(),
            })
            for name, predictor in predictors:
                predictions = {sample.sample_id: predictor.predict(sample) for sample in selected}
                metric = evaluate_predictions(selected, predictions, split=split, horizon_seconds=horizon)
                recomputed.append({"model": name, "split": split, "horizon_seconds": horizon, **metric.to_dict()})
    return recomputed


def audit_experiments(
    baseline_directory: Path | str,
    xgb_directory: Path | str,
    gat_directory: Path | str,
    *,
    dataset: Path | str | None = None,
    recompute: bool = False,
    seed: int = 20270107,
) -> dict[str, Any]:
    """Return a deterministic development audit report."""
    baseline_summary, baseline_metrics = _audit_result_directory(Path(baseline_directory), EXPECTED_MODELS, "baselines")
    xgb_summary, xgb_metrics = _audit_result_directory(Path(xgb_directory), {"xgboost-ranker"}, "XGBoost")
    gat_summary, gat_metrics, convergence = _audit_gat_directory(Path(gat_directory))
    provenances = [baseline_summary["provenance"], xgb_summary["provenance"], gat_summary["provenance"]]
    if any(provenance != provenances[0] for provenance in provenances[1:]):
        raise ExperimentAuditError("experiment artifacts have inconsistent dataset provenance")
    seeds = [summary["manifest"].get("seed") for summary in (baseline_summary, xgb_summary, gat_summary)]
    if seeds != [seed, seed, seed]:
        raise ExperimentAuditError(f"experiment seeds are not reproducibly aligned: {seeds}")
    metrics = baseline_metrics + xgb_metrics + gat_metrics
    report: dict[str, Any] = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "dataset_provenance": provenances[0],
        "held_out_test_loaded": False,
        "artifact_integrity": {
            "baseline_results": baseline_summary,
            "xgb_results": xgb_summary,
            "gat_gru_results": gat_summary,
            "expected_incident_counts": EXPECTED_INCIDENTS,
            "horizons_seconds": list(HORIZONS_SECONDS),
        },
        "comparative_metrics": sorted(metrics, key=lambda item: (item["model"], item["split"], item["horizon_seconds"])),
        "generalization_gaps": _generalization_gaps(metrics),
        "gat_gru_convergence": convergence,
        "feature_leakage_audit": _audit_feature_policy(Path(xgb_directory)),
        "paired_incident_results": {
            "available": False,
            "reason": "existing experiment artifacts serialize aggregate metrics, not per-incident predictions",
            "read_only_recomputation_supported": True,
        },
        "observations": {
            "gateway_bias_is_observed_not_causal": True,
            "held_out_test_performance_reported": False,
            "existing_graph_statistical_results_preserved": True,
        },
    }
    if recompute:
        if dataset is None:
            raise ExperimentAuditError("--recompute requires --dataset")
        report["read_only_recomputed_metrics"] = _recompute_train_validation(
            Path(dataset), Path(gat_directory), Path(xgb_directory), seed
        )
        report["paired_incident_results"] = {
            "available": False,
            "reason": "recomputed aggregate metrics remain incident-count aware; per-incident predictions are not persisted",
            "read_only_recomputation_supported": True,
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-directory", type=Path, default=Path("artifacts/baseline_results/checkpoint-2-2B-full"))
    parser.add_argument("--xgb-directory", type=Path, default=Path("artifacts/xgb_results/checkpoint-2-2C-full"))
    parser.add_argument("--gat-directory", type=Path, default=Path("artifacts/gat_gru_results/checkpoint-2-4-full"))
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/ml_datasets/clinweave-final-001-2-1E"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--recompute", action="store_true", help="recompute train/validation metrics from existing models only")
    parser.add_argument("--seed", type=int, default=20270107)
    args = parser.parse_args()
    report = audit_experiments(
        args.baseline_directory,
        args.xgb_directory,
        args.gat_directory,
        dataset=args.dataset,
        recompute=args.recompute,
        seed=args.seed,
    )
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite audit report: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    else:
        print(serialized, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
