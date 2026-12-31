from datetime import datetime, timedelta, timezone
import json

import pytest

from clinweave.ml.evaluation import PreparedGraphStep, PreparedLabel, PreparedSample
from clinweave.ml.inventory import SERVICES
from clinweave.rca import (
    IncidentInferenceInput,
    InferenceContractError,
    OperationalInputAdapter,
    OperationalRCAEngine,
    ReplayAdapter,
)


UTC = timezone.utc


def _step(start, *, observed=None, edge=False):
    observed = tuple(True for _ in SERVICES) if observed is None else tuple(observed)
    edge_index = ((3,), (4,)) if edge else ((), ())
    edge_values = ((1.0, 2.0, 0.5),) if edge else ()
    edge_masks = ((True, True, True),) if edge else ()
    edge_features = ((1.0, 2.0, 0.5, 1.0, 1.0, 1.0),) if edge else ()
    values = tuple(tuple(0.0 for _ in range(30)) for _ in SERVICES)
    masks = tuple(tuple(False for _ in range(30)) for _ in SERVICES)
    return PreparedGraphStep(
        node_features=tuple(
            tuple(row) + tuple(1.0 if present else 0.0 for present in mask_row)
            for row, mask_row in zip(values, masks)
        ),
        node_values=values,
        node_masks=masks,
        observed_node_mask=observed,
        edge_index=edge_index,
        edge_features=edge_features,
        edge_values=edge_values,
        edge_masks=edge_masks,
        window_start_utc=start,
        window_end_utc=start + timedelta(seconds=20),
        analysis_cutoff_utc=start + timedelta(seconds=20),
    )


def _input(*, horizon=20, steps=None):
    start = datetime(2027, 1, 1, tzinfo=UTC)
    steps = tuple(steps or (_step(start, edge=True),))
    return OperationalInputAdapter.from_prepared_steps(
        incident_id="operational-incident",
        incident_trigger_utc=start,
        horizon_seconds=horizon,
        steps=steps,
        snapshot_ids=tuple(f"snapshot-{index}" for index in range(len(steps))),
    )


def _prepared_sample(split="validation"):
    start = datetime(2027, 1, 1, tzinfo=UTC)
    step = _step(start)
    return PreparedSample(
        sample_id="replay-sample",
        incident_id="replay-incident",
        split=split,
        horizon_seconds=20,
        incident_trigger_utc=start,
        cutoff_utc=start + timedelta(seconds=20),
        model_sequence=(step,),
        label=PreparedLabel("replay-sample", "snapshot", "lab", 4, True, "http_503", 1.0),
        baseline_snapshot_ids=(),
        incident_snapshot_ids=("snapshot",),
    )


def test_operational_contract_is_label_free_and_preserves_cutoff():
    input_data = _input()
    assert not hasattr(input_data, "label")
    assert not hasattr(input_data, "split")
    assert input_data.analytical_cutoff_utc == datetime(2027, 1, 1, 0, 0, 20, tzinfo=UTC)
    assert input_data.incident_windows[0].step.analysis_cutoff_utc <= input_data.analytical_cutoff_utc


def test_future_duplicate_and_malformed_windows_are_rejected():
    start = datetime(2027, 1, 1, tzinfo=UTC)
    with pytest.raises(InferenceContractError, match="future"):
        _input(steps=(_step(start + timedelta(seconds=20)),))
    with pytest.raises(InferenceContractError, match="duplicated"):
        OperationalInputAdapter.from_prepared_steps(
            incident_id="i", incident_trigger_utc=start, horizon_seconds=40,
            steps=(_step(start), _step(start)), snapshot_ids=("a", "b"),
        )
    bad = _step(start)
    bad = PreparedGraphStep(**{**bad.__dict__, "node_features": tuple(tuple(0.0 for _ in range(59)) for _ in SERVICES)})
    with pytest.raises(InferenceContractError, match="node feature shape"):
        _input(steps=(bad,))


def test_partial_observation_is_reported_without_fabricating_data():
    input_data = _input(horizon=40)
    engine = OperationalRCAEngine(
        "gatv2-gru",
        {40: object()},
        {"registry_schema_version": "synthetic", "scores_are_probabilities": False},
    )
    engine._scores = lambda _: __import__("clinweave.ml.evaluation", fromlist=["RCAOutput"]).RCAOutput((1.0,) * 7)
    result = engine.infer(input_data)
    assert result.telemetry_coverage.quality_status == "partial"
    assert result.telemetry_coverage.incomplete_horizon is True
    assert result.telemetry_coverage.missing_node_measurements > 0


def test_replay_rejects_test_and_does_not_expose_label():
    with pytest.raises(InferenceContractError, match="train and validation"):
        ReplayAdapter.from_prepared_sample(_prepared_sample("test"))
    replay = ReplayAdapter.from_prepared_sample(_prepared_sample())
    assert not hasattr(replay, "label")
    assert replay.incident_id == "replay-incident"


def test_xgboost_comparator_receives_label_free_operational_view():
    from clinweave.ml.evaluation import RCAOutput

    class FakeComparator:
        def predict(self, view):
            assert view.label.target_service_index is None
            assert view.split == "operational"
            return RCAOutput((7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0))

    result = OperationalRCAEngine(
        "xgboost-ranker", FakeComparator(), {"model_id": "xgboost-ranker", "scores_are_probabilities": False}
    ).infer(_input())
    assert result.ranked_services[0].service == "auth"
    assert result.ranked_services[-1].rank == 7
    assert all("target" not in candidate.to_dict() for candidate in result.ranked_services)


def test_gatv2_gru_end_to_end_tensorization_ranking_and_serialization(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from clinweave.ml.gat_gru import GATv2GRUConfig, GATv2GRURCA

    model = GATv2GRURCA(GATv2GRUConfig(dropout=0.0, random_seed=31))
    result = OperationalRCAEngine(
        "gatv2-gru", {20: model}, {"model_id": "gatv2-gru", "scores_are_probabilities": False}
    ).infer(_input())
    assert len(result.ranked_services) == 7
    assert [candidate.rank for candidate in result.ranked_services] == list(range(1, 8))
    assert all(torch.isfinite(torch.tensor(candidate.score)) for candidate in result.ranked_services)

    path = tmp_path / "operational-result.json"
    result.save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["scores_are_probabilities"] is False
    assert payload["telemetry_coverage"]["quality_status"] == "complete"
    assert "fault_type" not in json.dumps(payload)
    assert "target_service" not in json.dumps(payload)
