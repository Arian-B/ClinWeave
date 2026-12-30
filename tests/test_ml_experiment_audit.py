import json
from pathlib import Path

import pytest

from scripts.audit_ml_experiments import (
    ExperimentAuditError,
    _audit_feature_policy,
    _generalization_gaps,
    audit_experiments,
)


ROOT = Path(__file__).resolve().parents[1]


def test_development_audit_reads_only_existing_train_validation_artifacts():
    report = audit_experiments(
        ROOT / "artifacts/baseline_results/checkpoint-2-2B-full",
        ROOT / "artifacts/xgb_results/checkpoint-2-2C-full",
        ROOT / "artifacts/gat_gru_results/checkpoint-2-4-full",
    )
    assert report["schema_version"] == "2.5A-1"
    assert report["held_out_test_loaded"] is False
    assert len(report["comparative_metrics"]) == 30
    assert report["artifact_integrity"]["expected_incident_counts"] == {"train": 63, "validation": 21}
    assert report["paired_incident_results"]["available"] is False
    assert report["feature_leakage_audit"]["forbidden_feature_names"] == []


def test_generalization_gaps_are_grouped_by_gat_model_family():
    metrics = [
        {"model": "gatv2-gru-20s", "model_family": "gatv2-gru", "horizon_seconds": 20, "split": "train", "top1_accuracy": 1.0, "mean_reciprocal_rank": 1.0, "macro_f1": 1.0},
        {"model": "gatv2-gru-20s", "model_family": "gatv2-gru", "horizon_seconds": 20, "split": "validation", "top1_accuracy": 0.8, "mean_reciprocal_rank": 0.9, "macro_f1": 0.7},
    ]
    gaps = _generalization_gaps(metrics)
    assert gaps == [{
        "model": "gatv2-gru",
        "horizon_seconds": 20,
        "top1_train_minus_validation": pytest.approx(0.2),
        "mrr_train_minus_validation": pytest.approx(0.1),
        "macro_f1_train_minus_validation": pytest.approx(0.3),
    }]


def test_feature_policy_rejects_leaky_xgboost_schema(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model_manifest.json").write_text(
        json.dumps({"feature_schema": ["latest_0", "fault_type_encoded"]}),
        encoding="utf-8",
    )
    with pytest.raises(ExperimentAuditError, match="forbidden feature names"):
        _audit_feature_policy(tmp_path)
