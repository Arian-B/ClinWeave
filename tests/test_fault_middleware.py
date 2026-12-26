from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from services.simulated.common.runtime import CORRELATION_HEADER, create_service_app


@pytest.fixture
def fault_client(tmp_path, monkeypatch):
    # This is the same CLINWEAVE_FAULT_CONFIG mechanism used by Compose; the
    # temporary path keeps the test container-local configuration isolated.
    monkeypatch.setenv("CLINWEAVE_FAULT_CONFIG", str(tmp_path / "clinweave-fault.json"))
    monkeypatch.setenv("OTEL_ENABLED", "false")
    app = create_service_app("test-service")

    @app.get("/probe")
    async def probe() -> dict[str, str]:
        return {"status": "ok"}

    with TestClient(app) as client:
        yield client, app.state.fault_controller


def test_healthy_request_continues_through_middleware(fault_client) -> None:
    client, controller = fault_client

    response = client.get("/probe", headers={CORRELATION_HEADER: "healthy-request"})

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers[CORRELATION_HEADER] == "healthy-request"
    assert controller.active() is None


def test_request_context_attaches_correlation_to_active_server_span(fault_client, monkeypatch) -> None:
    client, _ = fault_client
    attached: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "services.simulated.common.runtime._set_current_span_attribute",
        lambda name, value: attached.append((name, value)),
    )

    response = client.get("/probe", headers={CORRELATION_HEADER: "span-correlation"})

    assert response.status_code == 200
    assert ("clinweave.correlation_id", "span-correlation") in attached


def test_health_check_continues_during_active_fault(fault_client) -> None:
    client, controller = fault_client
    controller.activate("http_503", severity=1.0, duration_seconds=30)
    try:
        response = client.get("/health")
    finally:
        controller.clear()

    assert response.status_code == 200
    assert response.json() == {"service": "test-service", "status": "ok"}


def test_latency_fault_delays_then_continues_request(fault_client) -> None:
    client, controller = fault_client
    controller.activate("latency", severity=0.02, duration_seconds=30)
    try:
        started = time.perf_counter()
        response = client.get("/probe")
        elapsed = time.perf_counter() - started
    finally:
        controller.clear()

    assert response.status_code == 200
    assert elapsed >= 0.015


def test_http_503_fault_short_circuits_request(fault_client) -> None:
    client, controller = fault_client
    controller.activate("http_503", severity=1.0, duration_seconds=30)
    try:
        response = client.get("/probe", headers={CORRELATION_HEADER: "faulted-request"})
    finally:
        controller.clear()

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "SERVICE_UNAVAILABLE"
    assert response.headers[CORRELATION_HEADER] == "faulted-request"


def test_non_selected_intermittent_fault_continues_request(fault_client, monkeypatch) -> None:
    client, controller = fault_client
    controller.activate("intermittent", severity=0.5, duration_seconds=30)
    monkeypatch.setattr(
        "services.simulated.common.runtime._stable_probability",
        lambda _: 0.5,
    )
    try:
        response = client.get("/probe")
    finally:
        controller.clear()

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_expired_fault_continues_request(fault_client) -> None:
    client, controller = fault_client
    config = controller.activate("http_503", severity=1.0, duration_seconds=1)
    controller.path.write_text(
        '{"fault_type":"http_503","severity":1.0,"expires_at":%s}' % (config.expires_at - 2),
        encoding="utf-8",
    )

    response = client.get("/probe")

    assert response.status_code == 200
    assert controller.active() is None
