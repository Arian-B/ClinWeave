from datetime import datetime, timedelta, timezone

import pytest

from clinweave.ml.evaluation import PreparedGraphStep, PreparedLabel, PreparedSample, TestDataAccessError as PreparedTestDataAccessError
from clinweave.ml.inventory import SERVICES
from clinweave.ml.tensor_adapter import TensorAdapterError, collate_temporal_samples, tensorize_sample


pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

UTC = timezone.utc


def _step(start, *, duration=20, edge=True, observed=None, value=1.0):
    values = [[0.0] * 30 for _ in SERVICES]
    masks = [[False] * 30 for _ in SERVICES]
    values[4][11] = value
    masks[4][11] = True
    observed = [True] * 7 if observed is None else observed
    edge_index = ((3,), (4,)) if edge else ((), ())
    edge_values = ((1.0, 2.0, 0.5),) if edge else ()
    edge_masks = ((True, True, True),) if edge else ()
    edge_features = ((1.0, 2.0, 0.5, 1.0, 1.0, 1.0),) if edge else ()
    return PreparedGraphStep(
        node_features=tuple(tuple(row + [1.0 if item else 0.0 for item in mask]) for row, mask in zip(values, masks)),
        node_values=tuple(tuple(row) for row in values),
        node_masks=tuple(tuple(row) for row in masks),
        observed_node_mask=tuple(observed),
        edge_index=edge_index,
        edge_features=edge_features,
        edge_values=edge_values,
        edge_masks=edge_masks,
        window_start_utc=start,
        window_end_utc=start + timedelta(seconds=duration),
        analysis_cutoff_utc=start + timedelta(seconds=duration),
    )


def _sample(sample_id, steps, *, horizon=20, split="validation", baseline_ids=()):
    start = steps[0].window_start_utc
    return PreparedSample(
        sample_id=sample_id,
        incident_id=f"incident-{sample_id}",
        split=split,
        horizon_seconds=horizon,
        incident_trigger_utc=start,
        cutoff_utc=steps[-1].window_end_utc,
        model_sequence=tuple(steps),
        label=PreparedLabel(sample_id, "snapshot-1", "lab", 4, True, "http_503", 1.0),
        baseline_snapshot_ids=baseline_ids,
        incident_snapshot_ids=("snapshot-1",),
    )


def test_tensor_shapes_direction_and_missing_masks():
    start = datetime(2027, 1, 1, tzinfo=UTC)
    sample = _sample("one", (_step(start, observed=[False] * 7, edge=False),))
    tensor_sample = tensorize_sample(sample)
    data = tensor_sample.steps[0].data
    assert tuple(data.x.shape) == (7, 60)
    assert tuple(data.observed_node_mask.shape) == (7,)
    assert tuple(data.edge_index.shape) == (2, 0)
    assert tuple(data.edge_attr.shape) == (0, 6)
    assert data.observed_node_mask.tolist() == [False] * 7
    assert data.x[4, 11].item() == 1.0
    assert data.edge_index.numel() == 0


def test_variable_lengths_use_padding_not_fake_graphs():
    start = datetime(2027, 1, 1, tzinfo=UTC)
    short = _sample("short", (_step(start),))
    long = _sample("long", (_step(start), _step(start + timedelta(seconds=20))), horizon=40)
    batch = collate_temporal_samples((short, long))
    assert tuple(batch.time_padding_mask.shape) == (2, 2)
    assert batch.time_padding_mask.tolist() == [[False, True], [False, False]]
    assert batch.sequence_lengths.tolist() == [1, 2]
    assert len(batch.graphs) == 2


def test_pyg_batch_offsets_edges_without_cross_incident_edges():
    start = datetime(2027, 1, 1, tzinfo=UTC)
    batch = collate_temporal_samples((_sample("one", (_step(start),)), _sample("two", (_step(start),))))
    graph = batch.graphs[0]
    edges = set(map(tuple, graph.edge_index.t().tolist()))
    assert edges == {(3, 4), (10, 11)}
    assert graph.batch.tolist() == [0] * 7 + [1] * 7
    assert graph.service_index.tolist() == list(range(7)) * 2
    assert batch.step_sample_indices[0].tolist() == [0, 1]


def test_labels_and_metadata_are_outside_graph_input_data():
    start = datetime(2027, 1, 1, tzinfo=UTC)
    batch = collate_temporal_samples((_sample("one", (_step(start),)),))
    data = batch.graphs[0]
    assert not hasattr(data, "target_service_index")
    assert batch.target_service_index.tolist() == [4]
    assert batch.metadata[0].incident_id == "incident-one"
    assert batch.metadata[0].baseline_snapshot_ids == ()


def test_test_partition_is_rejected():
    start = datetime(2027, 1, 1, tzinfo=UTC)
    test_sample = _sample("test", (_step(start),), split="test")
    with pytest.raises(PreparedTestDataAccessError):
        tensorize_sample(test_sample)


def test_authorized_test_partition_reaches_real_tensorization_and_collation():
    start = datetime(2027, 1, 1, tzinfo=UTC)
    test_sample = _sample("authorized-test", (_step(start),), split="test")

    tensor_sample = tensorize_sample(test_sample, authorize_test=True)
    batch = collate_temporal_samples((test_sample,), authorize_test=True)

    assert tensor_sample.metadata.split == "test"
    assert tuple(batch.graphs[0].x.shape) == (7, 60)
    assert batch.target_service_index.tolist() == [4]


def test_invalid_temporal_sequence_is_rejected_before_tensorization():
    start = datetime(2027, 1, 1, tzinfo=UTC)
    first = _step(start)
    overlap = _step(start + timedelta(seconds=10))
    invalid = _sample("invalid", (first, overlap), horizon=40)
    with pytest.raises(TensorAdapterError):
        tensorize_sample(invalid)
