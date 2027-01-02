import json
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from clinweave.app import create_app
from clinweave.api.service import IncidentAnalysisService


class _FakeExplanation:
    def to_dict(self):
        return {"summary": "synthetic evidence", "telemetry_evidence": [], "attributions": [], "dependency_evidence": {"observed_edges": []}}


class _FakeInference:
    def to_dict(self):
        services = ("auth", "billing", "ehr", "gateway", "lab", "pharmacy", "records-store")
        scores = {service: 1.0 for service in services}
        scores["lab"] = 7.0
        return {
            "schema_version": "3.1-1",
            "incident_id": "api-live-1",
            "horizon_seconds": 20,
            "analytical_cutoff_utc": "2027-01-01T00:01:20+00:00",
            "model_id": "gatv2-gru",
            "ranked_services": [
                {"service": service, "service_index": services.index(service), "score": scores[service], "rank": rank}
                for rank, service in enumerate(sorted(services, key=lambda item: (-scores[item], services.index(item))), start=1)
            ],
            "telemetry_coverage": {"quality_status": "complete"},
            "inference_runtime_seconds": 0.01,
        }


class _FakeLiveResult:
    inference_result = _FakeInference()
    explanation = _FakeExplanation()
    graph_snapshots = ({"snapshot_id": "s1", "graph": {"nodes": [], "edges": []}},)

    def to_dict(self):
        return {
            "inference_result": self.inference_result.to_dict(),
            "live_collection": {
                "incident_trigger_utc": "2027-01-01T00:01:00+00:00",
                "query_start_utc": "2027-01-01T00:00:00+00:00",
                "query_end_utc": "2027-01-01T00:01:20+00:00",
                "quality": {"status": "complete", "actionable_rca": True},
            },
            "observed_dependency_evidence": [{"source": "gateway", "target": "lab"}],
            "observed_workflow_evidence": [],
        }


class _FakeLiveService:
    def infer(self, **kwargs):
        return _FakeLiveResult()


def _service(tmp_path: Path) -> IncidentAnalysisService:
    return IncidentAnalysisService(
        repo_root=tmp_path,
        report_dir=tmp_path / "incident_reports",
        live_service_factory=lambda model_id: _FakeLiveService(),
        replay_catalog={},
        max_workers=1,
        max_queue=1,
    )


def _wait(client: TestClient, job_id: str) -> dict:
    for _ in range(100):
        response = client.get(f"/api/v1/incidents/{job_id}/status")
        payload = response.json()
        if payload["state"] in {"completed", "partial", "failed"}:
            return payload
        time.sleep(0.01)
    raise AssertionError("analysis did not finish")


def test_api_health_models_readiness_and_cors(tmp_path: Path):
    service = _service(tmp_path)
    client = TestClient(create_app(service))
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/api/v1/readiness").json()["status"] == "ready"
    models = client.get("/api/v1/models").json()
    assert {item["model_id"] for item in models["models"]} == {"gatv2-gru", "xgboost-ranker"}
    assert client.options("/api/v1/health", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"}).status_code == 200
    service.close()


def test_api_submits_orchestrates_and_persists_separate_report(tmp_path: Path):
    service = _service(tmp_path)
    client = TestClient(create_app(service))
    response = client.post("/api/v1/incidents", json={
        "incident_id": "api-live-1",
        "trigger_utc": "2027-01-01T00:01:00Z",
        "horizon_seconds": 20,
        "model_id": "gatv2-gru",
        "mode": "live",
    })
    assert response.status_code == 202
    accepted = response.json()
    status_payload = _wait(client, accepted["job_id"])
    assert status_payload["state"] == "completed"
    result = client.get(f"/api/v1/incidents/{accepted['job_id']}/result")
    assert result.status_code == 200
    payload = result.json()
    assert payload["impact"]["candidate_service"] == "lab"
    assert payload["recovery"]["advisory_only"] is True
    assert payload["recovery"]["execution"]["commands"] == []
    assert payload["graphs"]
    assert list((tmp_path / "incident_reports").glob("*.json"))
    service.close()


def test_api_rejects_paths_labels_and_invalid_horizons(tmp_path: Path):
    service = _service(tmp_path)
    client = TestClient(create_app(service))
    base = {"incident_id": "bad", "trigger_utc": "2027-01-01T00:00:00Z", "horizon_seconds": 20}
    assert client.post("/api/v1/incidents", json={**base, "dataset_path": "../../artifacts"}).status_code == 422
    assert client.post("/api/v1/incidents", json={**base, "target_service": "lab"}).status_code == 422
    assert client.post("/api/v1/incidents", json={**base, "horizon_seconds": 30}).status_code == 422
    assert client.post("/api/v1/incidents", json={**base, "mode": "replay"}).status_code == 422
    service.close()


def test_replay_is_allowlisted_and_distinguished(tmp_path: Path):
    source = tmp_path / "replay.json"
    source.write_text(json.dumps({
        "inference_result": _FakeInference().to_dict(),
        "explanation": None,
        "observed_dependency_evidence": [{"source": "gateway", "target": "lab"}],
        "live_collection": {"incident_trigger_utc": "2027-01-01T00:00:00+00:00", "query_start_utc": "2026-12-31T23:59:00+00:00", "query_end_utc": "2027-01-01T00:01:20+00:00", "quality": {"status": "complete", "actionable_rca": True}},
        "observed_workflow_evidence": [],
    }), encoding="utf-8")
    service = IncidentAnalysisService(repo_root=tmp_path, report_dir=tmp_path / "reports", replay_catalog={"demo": "replay.json"}, max_workers=1, max_queue=0)
    client = TestClient(create_app(service))
    response = client.post("/api/v1/incidents", json={"incident_id": "demo-run", "trigger_utc": "2027-01-01T00:00:00Z", "horizon_seconds": 20, "mode": "replay", "replay_id": "demo"})
    assert response.status_code == 202
    state = _wait(client, response.json()["job_id"])
    assert state["state"] in {"completed", "partial"}
    result = client.get(f"/api/v1/incidents/{response.json()['job_id']}/result").json()
    assert result["mode"] == "replay"
    assert result["provenance"]["analysis_source"]["kind"] == "replay"
    service.close()
