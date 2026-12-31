from datetime import datetime, timedelta, timezone
import json

from clinweave.ml.evaluation import PreparedGraphStep, RCAOutput
from clinweave.ml.inventory import SERVICES
from clinweave.rca import ExplanationConfig, OperationalInputAdapter


UTC = timezone.utc


def _step(start, *, target_value=0.0, observed=True, edges=()):
    values = []
    masks = []
    for index in range(len(SERVICES)):
        row = [0.0] * 30
        row[0] = target_value if index == 2 else 0.0
        values.append(tuple(row))
        masks.append(tuple(observed for _ in range(30)))
    values = tuple(values)
    masks = tuple(masks)
    edge_index = (tuple(source for source, _ in edges), tuple(target for _, target in edges))
    edge_values = tuple((1.0, 2.0, 0.5) for _ in edges)
    edge_masks = tuple((True, True, True) for _ in edges)
    edge_features = tuple(tuple(row) + tuple(1.0 if flag else 0.0 for flag in mask) for row, mask in zip(edge_values, edge_masks))
    return PreparedGraphStep(
        node_features=tuple(tuple(row) + tuple(1.0 if flag else 0.0 for flag in mask) for row, mask in zip(values, masks)),
        node_values=values,
        node_masks=masks,
        observed_node_mask=tuple(observed for _ in SERVICES),
        edge_index=edge_index,
        edge_features=edge_features,
        edge_values=edge_values,
        edge_masks=edge_masks,
        window_start_utc=start,
        window_end_utc=start + timedelta(seconds=20),
        analysis_cutoff_utc=start + timedelta(seconds=20),
    )


def _input():
    trigger = datetime(2027, 1, 1, tzinfo=UTC)
    return OperationalInputAdapter.from_prepared_steps(
        incident_id="explainable-replay",
        incident_trigger_utc=trigger,
        horizon_seconds=40,
        steps=(
            _step(trigger - timedelta(seconds=20), edges=((3, 2),)),
            _step(trigger, target_value=2.0, edges=((3, 2), (2, 6))),
            _step(trigger + timedelta(seconds=20), target_value=3.0, edges=((3, 2), (2, 6))),
        ),
        snapshot_ids=("baseline-0", "incident-0", "incident-1"),
    )


class _FakeXGB:
    def predict(self, view):
        values = view.model_sequence[-1].node_values
        scores = [float(row[0]) for row in values]
        scores[3] += 0.5
        return RCAOutput(tuple(scores))


def _engine():
    from clinweave.rca import OperationalRCAEngine

    return OperationalRCAEngine(
        "xgboost-ranker", _FakeXGB(), {"model_id": "xgboost-ranker", "scores_are_probabilities": False}
    )


def test_explanation_is_deterministic_and_input_immutable():
    input_data = _input()
    engine = _engine()
    result = engine.infer(input_data)
    before = input_data
    first = engine.explain(input_data, result, config=ExplanationConfig(max_edge_perturbations=4))
    second = engine.explain(input_data, result, config=ExplanationConfig(max_edge_perturbations=4))
    assert first.to_dict() == second.to_dict()
    assert input_data == before
    assert first.attributions
    assert all(item.original_rank == 1 for item in first.attributions)


def test_explanation_reports_normalized_evidence_and_actual_dependencies(tmp_path):
    engine = _engine()
    input_data = _input()
    result = engine.infer(input_data)
    explanation = engine.explain(input_data, result)
    assert explanation.dependency_evidence.observed_edges
    assert any(item.feature_name == "request_rate" and item.incident_available for item in explanation.telemetry_evidence)
    assert all(item.value_space == "normalized" and item.unit is None for item in explanation.telemetry_evidence)
    payload = explanation.to_dict()
    assert "fault_type" not in json.dumps(payload)
    assert "severity" not in json.dumps(payload)
    path = tmp_path / "explanation.json"
    explanation.save(path)
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == "3.2-1"


def test_missing_telemetry_is_explicit_and_empty_edges_do_not_fabricate_evidence():
    input_data = OperationalInputAdapter.from_prepared_steps(
        incident_id="partial-replay",
        incident_trigger_utc=datetime(2027, 1, 1, tzinfo=UTC),
        horizon_seconds=20,
        steps=(_step(datetime(2027, 1, 1, tzinfo=UTC), observed=False, edges=()),),
        snapshot_ids=("incident-only",),
    )
    explanation = _engine().explain(input_data)
    assert all(not item.incident_available for item in explanation.telemetry_evidence)
    assert explanation.dependency_evidence.observed_edges == ()
    assert explanation.dependency_evidence.observed_paths == ()


def test_attribution_has_signed_score_and_rank_changes():
    explanation = _engine().explain(_input(), config=ExplanationConfig(max_service_perturbations=7, max_edge_perturbations=0))
    service_target = next(item for item in explanation.attributions if item.evidence_group == "service:ehr")
    assert service_target.signed_score_change < 0
    assert "model sensitivity" in service_target.interpretation
    assert "not proof of causality" in service_target.interpretation
