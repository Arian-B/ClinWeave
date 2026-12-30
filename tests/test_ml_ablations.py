from datetime import datetime, timedelta, timezone

import pytest

from clinweave.ml.ablations import (
    ABLATION_VARIANTS,
    AblationContractError,
    FEATURE_MODALITIES,
    feature_indices_for_modalities,
    feature_modality,
    get_ablation_variant,
    transform_sample,
)
from clinweave.ml.contracts import BASE_NODE_FEATURES, NODE_FEATURES
from clinweave.ml.evaluation import PreparedGraphStep, PreparedLabel, PreparedSample, validate_prepared_sample_temporal
from clinweave.ml.inventory import SERVICES


UTC = timezone.utc
TRACE_FEATURE_NAMES = (
    "server_span_request_rate",
    "server_span_error_rate",
    "trace_count",
    "span_count",
)
TRACE_FEATURE_NAMES_WITH_DERIVATIVES = tuple(
    name
    for prefix in ("", "baseline_delta_", "baseline_ratio_")
    for name in (prefix + feature for feature in TRACE_FEATURE_NAMES)
)


def _step(start: datetime, *, trace_only_node: int | None = None) -> PreparedGraphStep:
    values = [[0.0] * 30 for _ in SERVICES]
    masks = [[False] * 30 for _ in SERVICES]
    # Metric, trace and log values are deliberately distinct so modality
    # removal can be tested without relying on positional feature guesses.
    for node in range(len(SERVICES)):
        values[node][0] = float(node + 1)
        values[node][2] = float(node + 11)
        values[node][9] = float(node + 21)
        masks[node][0] = masks[node][2] = masks[node][9] = True
    if trace_only_node is not None:
        values[trace_only_node] = [0.0] * 30
        masks[trace_only_node] = [False] * 30
        values[trace_only_node][2] = 7.0
        masks[trace_only_node][2] = True
    return PreparedGraphStep(
        node_features=tuple(tuple(row + [1.0 if item else 0.0 for item in mask]) for row, mask in zip(values, masks)),
        node_values=tuple(tuple(row) for row in values),
        node_masks=tuple(tuple(row) for row in masks),
        observed_node_mask=tuple(any(row) for row in masks),
        edge_index=((0, 1), (1, 2)),
        edge_features=((1.0, 2.0, 0.3, 1.0, 2.0, 0.3), (2.0, 3.0, 0.1, 2.0, 3.0, 0.1)),
        edge_values=((1.0, 2.0, 0.3), (2.0, 3.0, 0.1)),
        edge_masks=((True, True, True), (True, True, True)),
        window_start_utc=start,
        window_end_utc=start + timedelta(seconds=20),
        analysis_cutoff_utc=start + timedelta(seconds=20),
    )


def _sample() -> PreparedSample:
    start = datetime(2027, 1, 1, tzinfo=UTC)
    steps = (_step(start, trace_only_node=6), _step(start + timedelta(seconds=20), trace_only_node=6))
    return PreparedSample(
        sample_id="sample-1",
        incident_id="incident-1",
        split="validation",
        horizon_seconds=40,
        incident_trigger_utc=start,
        cutoff_utc=start + timedelta(seconds=40),
        model_sequence=steps,
        label=PreparedLabel("sample-1", "snapshot-1", SERVICES[4], 4, True, "http_503", 1.0),
        baseline_snapshot_ids=(),
        incident_snapshot_ids=("snapshot-1", "snapshot-2"),
    )


def test_modality_mapping_is_derived_from_declared_feature_names():
    assert tuple(FEATURE_MODALITIES) == BASE_NODE_FEATURES
    assert all(feature_modality(name) in {"metrics", "logs", "traces"} for name in NODE_FEATURES)
    trace_indices = feature_indices_for_modalities({"traces"})
    trace_names = tuple(NODE_FEATURES[index] for index in trace_indices)
    assert trace_names == TRACE_FEATURE_NAMES_WITH_DERIVATIVES
    assert all(feature_modality(name) == "traces" for name in trace_names)
    assert trace_indices == (2, 3, 7, 8, 12, 13, 17, 18, 22, 23, 27, 28)


def test_without_logs_clears_values_masks_and_recomputes_observed_nodes():
    sample = _sample()
    transformed = transform_sample(sample, "without-application-logs")
    original = sample.model_sequence[0]
    step = transformed.model_sequence[0]
    for index in (9, 19, 29):
        assert all(row[index] == 0.0 for row in step.node_values)
        assert all(not row[index] for row in step.node_masks)
    assert step.node_values[0][0] == original.node_values[0][0]
    assert step.observed_node_mask == original.observed_node_mask
    validate_prepared_sample_temporal(transformed)


def test_without_traces_removes_topology_and_trace_only_observation():
    transformed = transform_sample(_sample(), "without-traces")
    step = transformed.model_sequence[0]
    assert step.edge_index == ((), ())
    assert step.edge_features == ()
    trace_indices = feature_indices_for_modalities({"traces"})
    for index in trace_indices:
        assert all(row[index] == 0.0 for row in step.node_values)
        assert all(not row[index] for row in step.node_masks)
    assert step.observed_node_mask[6] is False
    assert step.observed_node_mask[0] is True


def test_metrics_only_excludes_logs_traces_and_edges_but_keeps_metrics():
    original = _sample().model_sequence[0]
    step = transform_sample(_sample(), "metrics-only").model_sequence[0]
    assert step.edge_index == ((), ())
    assert step.node_values[0][0] == original.node_values[0][0]
    assert step.node_masks[0][0] is True
    assert step.node_values[0][2] == 0.0 and step.node_values[0][9] == 0.0
    assert step.observed_node_mask[6] is False


def test_without_edge_attributes_preserves_observed_direction_and_clears_edge_availability():
    original = _sample().model_sequence[0]
    step = transform_sample(_sample(), "without-edge-attributes").model_sequence[0]
    assert step.edge_index == original.edge_index
    assert step.edge_values == ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert step.edge_masks == ((False, False, False), (False, False, False))
    assert step.edge_features == ((0.0,) * 6, (0.0,) * 6)


def test_architecture_controls_are_explicit_and_labels_metadata_are_unchanged():
    sample = _sample()
    assert get_ablation_variant("gru-only").model_overrides()["use_spatial_encoder"] is False
    assert get_ablation_variant("gatv2-only").model_overrides()["use_temporal_encoder"] is False
    transformed = transform_sample(sample, "gatv2-only")
    assert transformed.label == sample.label
    assert transformed.sample_id == sample.sample_id
    assert tuple(step.analysis_cutoff_utc for step in transformed.model_sequence) == tuple(step.analysis_cutoff_utc for step in sample.model_sequence)


def test_all_seven_variants_are_stable_and_unknown_variants_fail():
    assert len(ABLATION_VARIANTS) == 7
    first = transform_sample(_sample(), ABLATION_VARIANTS[-1])
    second = transform_sample(_sample(), ABLATION_VARIANTS[-1])
    assert first == second
    with pytest.raises(AblationContractError):
        get_ablation_variant("not-a-variant")
