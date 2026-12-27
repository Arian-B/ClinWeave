from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from clinweave.ml.contracts import (
    ALL_EDGE_FEATURES,
    EDGE_FEATURES,
    NODE_FEATURES,
    EdgeFeatures,
    MLGraphSnapshot,
    NodeFeatures,
    SnapshotTimestamps,
    SupervisedLabel,
)
from clinweave.ml.encoding import encode_sample, encode_snapshot
from clinweave.ml.normalization import NormalizationFitError, NormalizationStats, fit_training_baseline_normalizer
from clinweave.ml.samples import CausalRCASample, SampleMetadata
from clinweave.ml.split_loader import ValidatedSplitManifest


UTC = timezone.utc
START = datetime(2026, 12, 27, tzinfo=UTC)


def _manifest(*, eligible: bool = True, purpose: str = "final", split: str = "train") -> ValidatedSplitManifest:
    return ValidatedSplitManifest(
        campaign_id="final-campaign",
        campaign_purpose=purpose,
        assignments={"incident-001": split},
        counts={"train": 63, "validation": 21, "test": 21},
        training_eligible=eligible,
    )


def _snapshot(snapshot_id: str, start: datetime, value: float, *, edge: bool = True) -> MLGraphSnapshot:
    nodes = tuple(
        NodeFeatures(service, index, tuple(value for _ in NODE_FEATURES), tuple(True for _ in NODE_FEATURES), True)
        for index, service in enumerate(("auth", "billing", "ehr", "gateway", "lab", "pharmacy", "records-store"))
    )
    edges = ()
    if edge:
        edges = (EdgeFeatures(3, 0, tuple(value for _ in ALL_EDGE_FEATURES), tuple(True for _ in ALL_EDGE_FEATURES)),)
    end = start + timedelta(seconds=20)
    return MLGraphSnapshot(snapshot_id, SnapshotTimestamps(start, end, end), nodes, edges)


def _sample(*, split: str = "train", baseline_value: float = 1.0, incident_value: float = 99.0) -> CausalRCASample:
    baseline = _snapshot("baseline-001", START - timedelta(seconds=20), baseline_value)
    incident = _snapshot("incident-001-window", START, incident_value)
    return CausalRCASample(
        (baseline, incident),
        SampleMetadata("incident-001", split, START, START + timedelta(seconds=20), 20, (baseline.snapshot_id,), (incident.snapshot_id,)),
        SupervisedLabel(incident.snapshot_id, "auth", 0, True, "http_503", 1.0),
    )


def test_normalizer_uses_unique_training_baselines_and_excludes_incident_values() -> None:
    sample = _sample()
    # The same baseline is reused by all requested horizons; it must count once.
    repeated = tuple(sample for _ in range(3))
    stats = fit_training_baseline_normalizer(repeated, _manifest())

    assert stats.deduplicated_baseline_snapshot_count == 1
    assert stats.fit_sample_count == 3
    assert stats.node_stats["request_rate"].median == 1.0
    assert stats.node_stats["request_rate"].observed_count == 7
    assert stats.fitting_scope == "training_incident_baseline_only"


def test_normalizer_rejects_validation_test_and_qualification_fitting() -> None:
    with pytest.raises(NormalizationFitError, match="non-training"):
        fit_training_baseline_normalizer([_sample(split="validation")], _manifest(split="validation"))
    with pytest.raises(NormalizationFitError, match="training-eligible"):
        fit_training_baseline_normalizer([_sample()], _manifest(eligible=False, purpose="qualification"))


def test_missing_constant_and_nonfinite_features_have_explicit_fallbacks() -> None:
    sample = _sample()
    nodes = list(sample.model_sequence[0].nodes)
    first = nodes[0]
    values = list(first.values)
    masks = list(first.masks)
    values[1] = None
    masks[1] = True
    nodes[0] = NodeFeatures(first.service, first.index, tuple(values), tuple(masks), True)
    for index, node in enumerate(nodes[1:], start=1):
        node_values = list(node.values)
        node_masks = list(node.masks)
        node_values[1] = None
        node_masks[1] = True
        nodes[index] = NodeFeatures(node.service, node.index, tuple(node_values), tuple(node_masks), node.observed)
    modified = MLGraphSnapshot(sample.model_sequence[0].snapshot_id, sample.model_sequence[0].timestamps, tuple(nodes), ())
    altered = CausalRCASample((modified, sample.model_sequence[1]), sample.metadata, sample.label)
    stats = fit_training_baseline_normalizer([altered], _manifest())

    assert stats.node_stats["request_rate"].fallback == "constant_or_near_zero_scale"
    assert stats.node_stats["error_rate"].fitted is False
    assert stats.node_stats["error_rate"].fallback == "no_valid_training_observations"
    assert stats.node_stats["error_rate"].invalid_count == 7


def test_normalizer_round_trip_and_encoding_shapes(tmp_path) -> None:
    stats = fit_training_baseline_normalizer([_sample()], _manifest())
    path = tmp_path / "normalization.json"
    stats.save(path)
    loaded = NormalizationStats.load(path)
    assert loaded.to_dict() == stats.to_dict()

    encoded = encode_snapshot(_sample().model_sequence[0], loaded)
    assert len(encoded.node_values) == 7
    assert all(len(row) == 30 for row in encoded.node_values)
    assert all(len(row) == 60 for row in encoded.node_features)
    assert encoded.edge_index == ((3,), (0,))
    assert len(encoded.edge_features) == 1 and len(encoded.edge_features[0]) == 6
    assert len(encoded.observed_node_mask) == 7


def test_encoding_supports_empty_dynamic_edges_and_variable_length_label_isolation() -> None:
    sample = _sample()
    empty = _snapshot("empty", START, 1.0, edge=False)
    sample = CausalRCASample((empty,), sample.metadata, sample.label)
    stats = fit_training_baseline_normalizer([_sample()], _manifest())
    encoded = encode_sample(sample, stats)

    assert encoded.length == 1
    assert encoded.steps[0].edge_index == ((), ())
    assert encoded.steps[0].edge_features == ()
    assert encoded.label is not None
    assert all("fault" not in name for name in NODE_FEATURES)


def test_nonfinite_observation_is_zeroed_and_masked_without_mutating_raw_mask() -> None:
    stats = fit_training_baseline_normalizer([_sample()], _manifest())
    node = list(_sample().model_sequence[0].nodes)[0]
    values = list(node.values)
    values[0] = float("inf")
    nonfinite = NodeFeatures(node.service, node.index, tuple(values), node.masks, node.observed)
    result = stats.normalize_node(nonfinite)

    assert result[0][0] == 0.0
    assert result[1][0] is False
    assert result[2][0] is False
