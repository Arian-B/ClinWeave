from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from clinweave.ml.evaluation import PreparedGraphStep, PreparedLabel, PreparedSample
from clinweave.ml.gat_gru import GATGRUError, GATv2GRUConfig, GATv2GRURCA
from clinweave.ml.inventory import SERVICES
from clinweave.ml.tensor_adapter import collate_temporal_samples
from clinweave.ml.training import predict_with_trained_model


UTC = timezone.utc


def _step(start, *, edge=True, observed=None, value=1.0):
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
        window_end_utc=start + timedelta(seconds=20),
        analysis_cutoff_utc=start + timedelta(seconds=20),
    )


def _sample(sample_id, steps, *, horizon=None, target=4, split="validation"):
    horizon = horizon or len(steps) * 20
    start = steps[0].window_start_utc
    return PreparedSample(
        sample_id=sample_id,
        incident_id=f"incident-{sample_id}",
        split=split,
        horizon_seconds=horizon,
        incident_trigger_utc=start,
        cutoff_utc=steps[-1].window_end_utc,
        model_sequence=tuple(steps),
        label=PreparedLabel(
            sample_id=sample_id,
            snapshot_id="snapshot-1",
            target_service=SERVICES[target],
            target_service_index=target,
            fault_active=True,
            fault_type="http_503",
            severity=1.0,
        ),
        baseline_snapshot_ids=(),
        incident_snapshot_ids=tuple(f"snapshot-{index}" for index in range(len(steps))),
    )


def _batch(*samples):
    return collate_temporal_samples(samples)


def test_forward_returns_finite_seven_service_logits_and_parameter_count():
    start = datetime(2027, 1, 1, tzinfo=UTC)
    model = GATv2GRURCA(GATv2GRUConfig(dropout=0.0, random_seed=7))
    model.eval()
    logits = model(_batch(_sample("one", (_step(start),))))
    assert tuple(logits.shape) == (1, 7)
    assert torch.isfinite(logits).all()
    assert model.parameter_count() > 0
    assert model.architecture()["observed_edge_direction"] == "caller_to_callee"
    outputs = model.predict_outputs(_batch(_sample("one", (_step(start),))))
    assert len(outputs) == 1
    assert len(outputs[0].scores) == 7


def test_forward_backward_has_gradient_flow_through_spatial_temporal_and_head():
    start = datetime(2027, 1, 1, tzinfo=UTC)
    model = GATv2GRURCA(GATv2GRUConfig(dropout=0.0, random_seed=11))
    model.train()
    logits = model(_batch(_sample("one", (_step(start), _step(start + timedelta(seconds=20))), horizon=40)))
    logits.sum().backward()
    names_with_grad = {name for name, parameter in model.named_parameters() if parameter.grad is not None}
    assert "input_projection.weight" in names_with_grad
    assert "spatial.lin_l.weight" in names_with_grad or any(name.startswith("spatial.") for name in names_with_grad)
    assert any(name.startswith("temporal.") for name in names_with_grad)
    assert "scoring_head.weight" in names_with_grad


def test_empty_edges_and_isolated_services_use_residual_path():
    start = datetime(2027, 1, 1, tzinfo=UTC)
    sample = _sample("empty", (_step(start, edge=False, observed=[True, False, False, False, True, False, False]),))
    model = GATv2GRURCA(GATv2GRUConfig(dropout=0.0))
    logits = model(_batch(sample))
    assert tuple(logits.shape) == (1, 7)
    assert torch.isfinite(logits).all()


def test_variable_lengths_and_padding_do_not_change_short_sequence_output():
    start = datetime(2027, 1, 1, tzinfo=UTC)
    short = _sample("short", (_step(start),), horizon=20)
    long = _sample("long", (_step(start), _step(start + timedelta(seconds=20))), horizon=40)
    model = GATv2GRURCA(GATv2GRUConfig(dropout=0.0, random_seed=3))
    model.eval()
    single = model(_batch(short))[0]
    mixed = model(_batch(short, long))[0]
    assert torch.allclose(single, mixed)


def test_batch_graphs_are_isolated_by_pyg_offsets():
    start = datetime(2027, 1, 1, tzinfo=UTC)
    first = _sample("first", (_step(start, value=1.0),))
    second = _sample("second", (_step(start, value=999.0),))
    model = GATv2GRURCA(GATv2GRUConfig(dropout=0.0, random_seed=5))
    model.eval()
    baseline = model(_batch(first))[0]
    batched = model(_batch(first, second))[0]
    assert torch.allclose(baseline, batched)


def test_eval_mode_is_deterministic_and_labels_metadata_are_not_inputs():
    start = datetime(2027, 1, 1, tzinfo=UTC)
    sample = _sample("one", (_step(start),))
    alternate_label = replace(
        sample,
        sample_id="different",
        incident_id="different-incident",
        label=replace(
            sample.label,
            sample_id="different",
            target_service_index=0,
            target_service=SERVICES[0],
            fault_type="latency",
        ),
    )
    model = GATv2GRURCA(GATv2GRUConfig(dropout=0.2, random_seed=13))
    model.eval()
    first = model(_batch(sample))
    second = model(_batch(sample))
    alternate = model(_batch(alternate_label))
    assert torch.equal(first, second)
    assert torch.allclose(first, alternate)


def test_authorized_held_out_inference_runs_real_tensor_batch_and_neural_forward():
    start = datetime(2027, 1, 1, tzinfo=UTC)
    sample = _sample("authorized-test", (_step(start),), split="test")
    model = GATv2GRURCA(GATv2GRUConfig(dropout=0.0, random_seed=17))

    outputs = predict_with_trained_model(model, (sample,), authorize_test=True)

    assert tuple(outputs) == (sample.sample_id,)
    assert len(outputs[sample.sample_id].scores) == len(SERVICES)
    assert all(torch.isfinite(torch.tensor(outputs[sample.sample_id].scores)))


def test_invalid_tensor_batch_is_rejected():
    start = datetime(2027, 1, 1, tzinfo=UTC)
    model = GATv2GRURCA(GATv2GRUConfig(dropout=0.0))
    with pytest.raises(GATGRUError):
        model(object())
