import json
from pathlib import Path

import pytest

from clinweave.recovery import RecoveryPlanningError, build_recovery_plan


def _inputs(*, quality="complete", actionable=True, candidate="lab", edges=None, measured=None):
    edges = edges if edges is not None else [{"source": "gateway", "target": "lab", "observed_snapshot_count": 2}]
    measured = measured if measured is not None else [{"service": "lab", "status": 503, "evidence_class": "measured_service_log_failure"}]
    live = {
        "inference_result": {"incident_id": "incident-1", "model_id": "gatv2-gru"},
        "observed_dependency_evidence": edges,
    }
    impact = {
        "incident_id": "incident-1",
        "model_id": "gatv2-gru",
        "candidate_service": candidate,
        "quality_status": quality,
        "actionable_rca": actionable,
        "limitations": [],
        "measured_service_failures": measured,
        "blast_radius": {
            "observed_edges": edges,
            "inferred_affected_services": ["gateway"] if candidate == "lab" else [],
        },
        "criticality_weights": {"patient-registration": 1.0, "laboratory-request": 2.0, "pharmacy-request": 1.0, "billing": 1.0},
        "workflows": [{"workflow": "laboratory-request", "criticality_weight": 2.0, "impact_priority_score": 1.0, "status": "measured"}],
    }
    return live, impact


def test_recovery_orders_callee_before_caller_and_requires_approval():
    live, impact = _inputs()
    plan = build_recovery_plan(live, impact)
    ids = [step.step_id for step in plan.steps]
    assert ids.index("investigate-lab") < ids.index("investigate-gateway")
    assert ids.index("remediate-lab") < ids.index("verify-gateway")
    remediation = next(step for step in plan.steps if step.step_id == "remediate-lab")
    assert remediation.state_changing is True
    assert remediation.requires_human_approval is True
    assert "laboratory-request" in remediation.rationale
    assert next(item for item in plan.workflow_priorities if item["workflow"] == "laboratory-request")["criticality_weight"] == 2.0
    assert plan.to_dict()["execution"]["commands"] == []


def test_recovery_plan_is_deterministic_and_serializable(tmp_path: Path):
    live, impact = _inputs()
    first = build_recovery_plan(live, impact).to_dict()
    second = build_recovery_plan(live, impact).to_dict()
    assert first == second
    path = tmp_path / "recovery.json"
    build_recovery_plan(live, impact).save(path)
    assert json.loads(path.read_text(encoding="utf-8")) == first


def test_incomplete_or_uncertain_rca_is_investigation_only():
    live, impact = _inputs(quality="partial", actionable=False)
    plan = build_recovery_plan(live, impact)
    assert plan.plan_status == "investigation-only"
    assert not any(step.state_changing for step in plan.steps)
    assert any("insufficient" in item for item in plan.limitations)


def test_unmeasured_candidate_does_not_trigger_restart():
    live, impact = _inputs(measured=[{"service": "gateway", "status": 502}])
    plan = build_recovery_plan(live, impact)
    assert plan.plan_status == "investigation-only"
    assert not any(step.state_changing for step in plan.steps)
    assert any("no measured service failure" in item for item in plan.limitations)


def test_cycles_are_explicit_and_have_stable_order():
    live, impact = _inputs(edges=[{"source": "gateway", "target": "lab"}, {"source": "lab", "target": "gateway"}], measured=[{"service": "lab", "status": 503}, {"service": "gateway", "status": 502}])
    plan = build_recovery_plan(live, impact)
    assert any("cycle" in item for item in plan.limitations)
    assert [step.service for step in plan.steps if step.phase == "investigation"] == ["gateway", "lab"]


def test_empty_graph_isolated_service_and_malformed_edges():
    live, impact = _inputs(edges=[], measured=[{"service": "lab", "status": 503}])
    plan = build_recovery_plan(live, impact)
    assert plan.observed_dependency_edges == ()
    assert any("no observed dependency" in item for item in plan.limitations)
    with pytest.raises(RecoveryPlanningError):
        build_recovery_plan(live, {**impact, "blast_radius": {"observed_edges": [{"source": "unknown", "target": "lab"}]}})


def test_ground_truth_fields_do_not_change_plan():
    live, impact = _inputs()
    baseline = build_recovery_plan(live, impact).to_dict()
    polluted = {**impact, "fault_type": "http_503", "severity": 1.0, "target_service": "gateway", "phase": "fault-active", "scenario_id": "secret"}
    assert build_recovery_plan(live, polluted).to_dict() == baseline
