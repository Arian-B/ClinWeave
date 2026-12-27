import json
from datetime import datetime, timedelta, timezone

import pytest

from clinweave.ml.evaluation import (
    EvaluationContractError,
    EvaluationResult,
    PreparedDatasetReader,
    RCAOutput,
    TestDataAccessError as PreparedTestDataAccessError,
    evaluate_predictions,
    rank_services,
)
from clinweave.ml.inventory import SERVICES


UTC = timezone.utc


def _step(start: datetime, *, bad_features: bool = False) -> dict:
    values = [[0.0] * 30 for _ in SERVICES]
    masks = [[False] * 30 for _ in SERVICES]
    features = [[0.0] * 60 for _ in SERVICES]
    if bad_features:
        features[0][0] = 1.0
    end = start + timedelta(seconds=20)
    stamp = lambda value: value.isoformat().replace("+00:00", "Z")
    return {
        "node_values": values,
        "node_masks": masks,
        "node_features": features,
        "observed_node_mask": [True] + [False] * 6,
        "edge_index": [[], []],
        "edge_values": [],
        "edge_masks": [],
        "edge_features": [],
        "timestamps": {
            "window_start_utc": stamp(start),
            "window_end_utc": stamp(end),
            "analysis_cutoff_utc": stamp(end),
        },
    }


def _sample(sample_id: str, incident_id: str, target: str, *, horizon: int = 20):
    from clinweave.ml.evaluation import PreparedGraphStep, PreparedLabel, PreparedSample, _load_step

    start = datetime(2027, 1, 1, tzinfo=UTC)
    step = _load_step(_step(start), sample_id)
    return PreparedSample(
        sample_id=sample_id,
        incident_id=incident_id,
        split="validation",
        horizon_seconds=horizon,
        incident_trigger_utc=start,
        cutoff_utc=start + timedelta(seconds=horizon),
        model_sequence=(step,),
        label=PreparedLabel(
            sample_id=sample_id,
            snapshot_id="snapshot-1",
            target_service=target,
            target_service_index=SERVICES.index(target),
            fault_active=True,
            fault_type="http_503",
            severity=1.0,
        ),
        baseline_snapshot_ids=(),
        incident_snapshot_ids=("snapshot-1",),
    )


def test_ranking_uses_canonical_order_for_ties():
    ranking = rank_services(RCAOutput((1.0,) * 7))
    assert tuple(item.service for item in ranking) == SERVICES
    assert tuple(item.ordinal_rank for item in ranking) == tuple(range(1, 8))


def test_metrics_are_computed_per_horizon_and_include_per_service_results():
    samples = tuple(_sample(f"sample-{i}", f"incident-{i}", service) for i, service in enumerate(SERVICES))
    predictions = {sample.sample_id: RCAOutput(tuple(1.0 if index == sample.label.target_service_index else 0.0 for index in range(7))) for sample in samples}
    metrics = evaluate_predictions(samples, predictions, split="validation", horizon_seconds=20)
    assert metrics.sample_count == metrics.incident_count == 7
    assert metrics.top1_accuracy == 1.0
    assert metrics.top3_accuracy == 1.0
    assert metrics.mean_reciprocal_rank == 1.0
    assert metrics.macro_f1 == 1.0
    assert all(metrics.per_service[service].support == 1 for service in SERVICES)


def test_derived_horizons_cannot_be_evaluated_as_independent_incidents():
    sample = _sample("sample-20", "incident-1", "lab")
    duplicate = _sample("sample-40", "incident-1", "lab", horizon=40)
    predictions = {sample.sample_id: RCAOutput((0.0,) * 7), duplicate.sample_id: RCAOutput((0.0,) * 7)}
    with pytest.raises(EvaluationContractError):
        evaluate_predictions((sample, duplicate), predictions, split="validation", horizon_seconds=20)


def test_nonfinite_and_wrong_length_outputs_are_rejected():
    with pytest.raises(EvaluationContractError):
        RCAOutput.from_scores([float("nan")] * 7)
    with pytest.raises(EvaluationContractError):
        RCAOutput.from_scores([1.0] * 6)


def _manifest(root, *, train=1, validation=0, test=0):
    manifest = {
        "schema_version": "2.1E-1",
        "inventory_version": "1.0",
        "services": list(SERVICES),
        "labels_separate": True,
        "horizons_seconds": [20, 40, 60],
        "feature_contract": {
            "node_features": [7, 60], "node_values": [7, 30], "node_masks": [7, 30],
            "observed_node_mask": [7], "edge_index": [2, "E_t"], "edge_features": ["E_t", 6],
            "edge_values": ["E_t", 3], "edge_masks": ["E_t", 3],
        },
        "sample_counts": {"train": train, "validation": validation, "test": test},
        "total_samples": train + validation + test,
        "provenance": {"campaign_id": "synthetic"},
    }
    (root / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for split in ("train", "validation", "test"):
        for directory in (root / split / "samples", root / split / "metadata", root / "labels" / split):
            directory.mkdir(parents=True, exist_ok=True)


def _write_training_sample(root, *, malformed=False):
    sample_id = "sample-1"
    start = datetime(2027, 1, 1, tzinfo=UTC)
    raw = {"schema_version": "2.1E-1", "steps": [_step(start, bad_features=malformed)]}
    metadata = {
        "sample_id": sample_id, "incident_id": "incident-1", "split": "train", "horizon_seconds": 20,
        "incident_trigger_utc": start.isoformat(), "cutoff_utc": (start + timedelta(seconds=20)).isoformat(),
        "baseline_snapshot_ids": [], "incident_snapshot_ids": ["snapshot-1"],
    }
    label = {"sample_id": sample_id, "snapshot_id": "snapshot-1", "target_service": "lab", "target_service_index": 4}
    (root / "train" / "samples" / f"{sample_id}.json").write_text(json.dumps(raw), encoding="utf-8")
    (root / "train" / "metadata" / f"{sample_id}.json").write_text(json.dumps(metadata), encoding="utf-8")
    (root / "labels" / "train" / f"{sample_id}.json").write_text(json.dumps(label), encoding="utf-8")


def test_reader_rejects_malformed_feature_contract(tmp_path):
    _manifest(tmp_path)
    _write_training_sample(tmp_path, malformed=True)
    with pytest.raises(EvaluationContractError):
        PreparedDatasetReader(tmp_path).load("train")


def test_reader_rejects_missing_label_file(tmp_path):
    _manifest(tmp_path)
    _write_training_sample(tmp_path)
    (tmp_path / "labels" / "train" / "sample-1.json").unlink()
    with pytest.raises(EvaluationContractError):
        PreparedDatasetReader(tmp_path).load("train")


def test_reader_requires_explicit_test_authorization(tmp_path):
    _manifest(tmp_path, train=0, test=1)
    with pytest.raises(PreparedTestDataAccessError):
        PreparedDatasetReader(tmp_path).load("test")


def test_reader_rejects_incident_partition_mismatch(tmp_path):
    _manifest(tmp_path)
    _write_training_sample(tmp_path)
    split_manifest = tmp_path / "splits.json"
    split_manifest.write_text(json.dumps({"splits": {"train": [], "validation": ["incident-1"], "test": []}}), encoding="utf-8")
    with pytest.raises(EvaluationContractError):
        PreparedDatasetReader(tmp_path, split_manifest_path=split_manifest).load("train")


def test_evaluation_result_serialization_round_trip(tmp_path):
    samples = tuple(_sample(f"sample-{i}", f"incident-{i}", service) for i, service in enumerate(SERVICES))
    predictions = {sample.sample_id: RCAOutput((1.0,) * 7) for sample in samples}
    metrics = evaluate_predictions(samples, predictions, split="validation", horizon_seconds=20)
    result = EvaluationResult("statistical-baseline", "validation", 20, 42, {"kind": "test"}, {"campaign": "synthetic"}, metrics)
    path = tmp_path / "result.json"
    result.save(path)
    loaded = EvaluationResult.load(path)
    assert loaded.to_dict() == result.to_dict()
