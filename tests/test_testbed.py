from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from services.simulated import gateway
from services.simulated.common.errors import DownstreamServiceError


client = TestClient(gateway.app)


@pytest.mark.parametrize(
    ("path", "payload", "downstream"),
    [
        (
            "/workflows/patient-registration",
            {"patient_id": "PAT-000001", "display_name": "Synthetic Patient 000001"},
            {"auth", "ehr"},
        ),
        (
            "/workflows/laboratory-request",
            {"patient_id": "PAT-000001", "test_code": "LAB-CBC01"},
            {"auth", "lab"},
        ),
        (
            "/workflows/pharmacy-request",
            {"patient_id": "PAT-000001", "medication_code": "RX-ABC01", "quantity": 2},
            {"auth", "pharmacy"},
        ),
        (
            "/workflows/billing",
            {"patient_id": "PAT-000001", "charge_code": "BILL-BASE01", "amount": "25.00"},
            {"auth", "billing"},
        ),
    ],
)
def test_gateway_orchestrates_workflows_and_propagates_correlation(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    payload: dict,
    downstream: set[str],
) -> None:
    calls: list[tuple[str, str]] = []

    async def fake_post(service: str, url: str, body: dict, correlation_id: str) -> dict:
        calls.append((service, correlation_id))
        if service == "auth":
            return {"authorized": True, "subject": payload["patient_id"]}
        return {
            "record_id": f"{service.upper()}-TEST",
            "patient_id": payload["patient_id"],
            "record_type": service,
            "status": "accepted",
        }

    monkeypatch.setattr(gateway.client, "post", fake_post)
    correlation_id = "test-correlation-123"

    response = client.post(path, json=payload, headers={"X-Correlation-ID": correlation_id})

    assert response.status_code == 200
    assert response.json()["correlation_id"] == correlation_id
    assert {service for service, _ in calls} == downstream
    assert {cid for _, cid in calls} == {correlation_id}


def test_identifier_validation_is_standardized() -> None:
    response = client.post(
        "/workflows/laboratory-request",
        json={"patient_id": "not-a-patient-id", "test_code": "LAB-CBC01"},
    )

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert body["error"]["service"] == "gateway"
    assert response.headers["X-Correlation-ID"] == body["error"]["correlation_id"]


def test_downstream_failure_is_standardized(monkeypatch: pytest.MonkeyPatch) -> None:
    async def failing_post(service: str, url: str, body: dict, correlation_id: str) -> dict:
        if service == "ehr":
            raise DownstreamServiceError(service, "synthetic failure")
        return {"authorized": True, "subject": body.get("subject", "PAT-000001")}

    monkeypatch.setattr(gateway.client, "post", failing_post)

    response = client.post(
        "/workflows/patient-registration",
        json={"patient_id": "PAT-000001", "display_name": "Synthetic Patient 000001"},
        headers={"X-Correlation-ID": "failure-correlation"},
    )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "DOWNSTREAM_SERVICE_ERROR"
    assert response.json()["error"]["correlation_id"] == "failure-correlation"
