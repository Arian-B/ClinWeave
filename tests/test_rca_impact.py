import json
from pathlib import Path

import pytest

from clinweave.rca.impact import ImpactAssessmentError, assess_live_result, assess_live_result_file, parse_criticality_weights


def _entry(correlation_id, workflow, timestamp, *, status=200, service="gateway", duration=10.0):
    return {
        "correlation_id": correlation_id,
        "service_name": service,
        "operation": f"POST /workflows/{workflow}" if service == "gateway" else "POST /internal/{service}",
        "status": status,
        "duration_ms": duration,
        "timestamp": timestamp,
    }


def _payload(*, quality="complete", actionable=True):
    return {
        "inference_result": {
            "incident_id": "live-001",
            "analytical_cutoff_utc": "2027-01-01T00:01:20+00:00",
            "model_id": "gatv2-gru",
            "ranked_services": [
                {"service": "lab", "rank": 1, "score": 2.0},
                {"service": "gateway", "rank": 2, "score": 1.0},
            ],
            "telemetry_coverage": {"quality_status": quality},
        },
        "live_collection": {
            "incident_trigger_utc": "2027-01-01T00:01:00+00:00",
            "query_start_utc": "2027-01-01T00:00:00+00:00",
            "query_end_utc": "2027-01-01T00:01:20+00:00",
            "quality": {"status": quality, "actionable_rca": actionable},
        },
        "observed_workflow_evidence": [
            _entry("baseline-1", "laboratory-request", "2027-01-01T00:00:20+00:00", duration=10.0),
            _entry("incident-1", "laboratory-request", "2027-01-01T00:01:05+00:00", status=503, duration=30.0),
            _entry("incident-1", "laboratory-request", "2027-01-01T00:01:05+00:00", status=503, duration=30.0),
            _entry("incident-2", "billing", "2027-01-01T00:01:10+00:00", duration=20.0),
            _entry("incident-3", "patient-registration", "2027-01-01T00:01:15+00:00", duration=12.0),
            _entry("incident-1", "laboratory-request", "2027-01-01T00:01:06+00:00", status=503, service="lab", duration=25.0),
        ],
        "observed_dependency_evidence": [
            {"source": "gateway", "target": "lab"},
            {"source": "gateway", "target": "lab"},
            {"source": "ehr", "target": "records-store"},
        ],
    }


def test_impact_deduplicates_requests_and_uses_reverse_observed_paths():
    report = assess_live_result(_payload())

    lab = next(item for item in report.workflows if item.workflow == "laboratory-request")
    assert lab.incident_request_count == 1
    assert lab.incident_error_count == 1
    assert lab.incident_error_rate == 1.0
    assert lab.baseline_mean_latency_ms == 10.0
    assert lab.incident_mean_latency_ms == 30.0
    assert lab.incident_p95_latency_ms == 30.0
    assert lab.latency_deviation_ms == 20.0
    assert report.blast_radius.candidate_service == "lab"
    assert report.blast_radius.inferred_affected_services == ("gateway",)
    assert report.blast_radius.supporting_paths[0].path == ("gateway", "lab")
    assert report.actionable_rca is True


def test_impact_reports_all_workflows_and_unknown_missing_data():
    report = assess_live_result(_payload())

    assert [item.workflow for item in report.workflows] == [
        "patient-registration", "laboratory-request", "pharmacy-request", "billing"
    ]
    pharmacy = next(item for item in report.workflows if item.workflow == "pharmacy-request")
    assert pharmacy.status == "unknown"
    assert pharmacy.impact_priority_score is None
    assert pharmacy.limitations


def test_partial_rca_quality_disables_actionable_impact_claims():
    report = assess_live_result(_payload(quality="partial", actionable=False))

    assert report.actionable_rca is False
    assert report.blast_radius.status == "insufficient-evidence"
    assert "not actionable" in " ".join(report.blast_radius.limitations)
    assert "incomplete telemetry quality" in " ".join(report.limitations)


def test_criticality_weights_are_explicit_and_validated():
    weights = parse_criticality_weights("patient-registration=2,laboratory-request=1,pharmacy-request=1,billing=0.5")
    assert weights["patient-registration"] == 2.0
    with pytest.raises(ImpactAssessmentError):
        parse_criticality_weights("laboratory-request=1")


def test_validation_observations_are_separate_from_impact_calculation(tmp_path: Path):
    observations = tmp_path / "workflow_results.json"
    observations.write_text(
        json.dumps({"phases": [{"phase": "fault-active", "results": [
            {"correlation_id": "incident-1", "workflow": "laboratory-request", "success": False,
             "status_code": 503, "started_at_utc": "2027-01-01T00:01:04+00:00", "duration_ms": 30.0},
            {"correlation_id": "not-observed-live", "workflow": "billing", "success": True,
             "status_code": 200, "started_at_utc": "2027-01-01T00:01:04+00:00", "duration_ms": 5.0},
            {"correlation_id": "incident-1", "workflow": "laboratory-request", "success": False,
             "status_code": 503, "started_at_utc": "2027-01-01T00:01:19+00:00", "duration_ms": 2000.0},
        ]}]}),
        encoding="utf-8",
    )
    report = assess_live_result(_payload(), validation_observations=observations)
    assert report.validation_comparison["purpose"] == "validation_only"
    assert report.validation_comparison["workflows"]["laboratory-request"]["scenario_fault_phase_error_count"] == 1
    assert report.validation_comparison["matched_correlation_count"] == 1
    assert report.validation_comparison["excluded_record_counts"]["correlation_id_not_observed_live"] == 1
    assert report.validation_comparison["excluded_record_counts"]["completion_outside_analytical_window"] == 1
    assert report.workflows[1].incident_error_count == 1


def test_missing_duration_is_explicitly_unavailable_not_zero():
    payload = _payload()
    for item in payload["observed_workflow_evidence"]:
        item["duration_ms"] = None
    report = assess_live_result(payload)
    lab = next(item for item in report.workflows if item.workflow == "laboratory-request")
    assert lab.baseline_mean_latency_ms is None
    assert lab.incident_mean_latency_ms is None
    assert "incident request latency was unavailable from correlated telemetry" in lab.limitations


def test_impact_report_serialization_and_safe_file_loading(tmp_path: Path):
    source = tmp_path / "live.json"
    output = tmp_path / "impact.json"
    source.write_text(json.dumps(_payload()), encoding="utf-8")
    report = assess_live_result_file(source)
    report.save(output)
    decoded = json.loads(output.read_text(encoding="utf-8"))
    assert decoded["schema_version"] == "3.4-1"
    assert decoded["blast_radius"]["supporting_paths"][0]["path"] == ["gateway", "lab"]
