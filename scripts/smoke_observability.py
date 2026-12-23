"""Generate workflows and verify telemetry through Prometheus, Tempo, and Loki APIs."""

from __future__ import annotations

import sys
import time
import uuid
import os
from collections.abc import Callable

import httpx


GATEWAY_URL = os.getenv("CLINWEAVE_GATEWAY_URL", "http://127.0.0.1:8100")
PROMETHEUS_URL = os.getenv("CLINWEAVE_PROMETHEUS_URL", "http://127.0.0.1:9090")
TEMPO_URL = os.getenv("CLINWEAVE_TEMPO_URL", "http://127.0.0.1:3200")
LOKI_URL = os.getenv("CLINWEAVE_LOKI_URL", "http://127.0.0.1:3100")
POLL_SECONDS = 30
POLL_INTERVAL_SECONDS = 2

WORKFLOWS = [
    ("patient-registration", {"patient_id": "PAT-000101", "display_name": "Synthetic Observability Patient"}),
    ("laboratory-request", {"patient_id": "PAT-000101", "test_code": "LAB-CBC01"}),
    ("pharmacy-request", {"patient_id": "PAT-000101", "medication_code": "RX-ABC01", "quantity": 2}),
    ("billing", {"patient_id": "PAT-000101", "charge_code": "BILL-BASE01", "amount": "25.00"}),
]


class NonRetryableQueryError(RuntimeError):
    """A telemetry query was rejected and cannot be fixed by waiting."""


def query_prometheus(client: httpx.Client) -> bool:
    response = client.get(
        f"{PROMETHEUS_URL}/api/v1/query",
        params={"query": 'sum({__name__=~"clinweave_http_requests.*"})'},
    )
    response.raise_for_status()
    result = response.json()["data"]["result"]
    return any(float(item["value"][1]) > 0 for item in result)


def query_tempo(client: httpx.Client) -> bool:
    for params in (
        {"q": '{ resource.service.name = "gateway" }', "limit": 20},
        {"tags": "service.name=gateway", "limit": 20},
    ):
        response = client.get(f"{TEMPO_URL}/api/search", params=params)
        response.raise_for_status()
        if response.json().get("traces"):
            return True
    return False


def query_loki(client: httpx.Client, correlation_id: str) -> bool:
    # The application log body is JSON and includes this workflow run's correlation_id.
    # Loki's OTLP resource mapping supplies service_name as a stream label.
    query = f'{{service_name=~".+"}} |= "{correlation_id}"'
    response = client.get(
        f"{LOKI_URL}/loki/api/v1/query_range",
        params={"query": query, "limit": 20, "direction": "backward"},
    )
    if response.status_code == 400:
        raise NonRetryableQueryError(f"Loki rejected LogQL query: {response.text}")
    response.raise_for_status()
    return bool(response.json().get("data", {}).get("result"))


def poll(name: str, query: Callable[[], bool], deadline: float) -> None:
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            if query():
                print(f"{name}: verified")
                return
        except NonRetryableQueryError:
            raise
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            last_error = exc
        time.sleep(POLL_INTERVAL_SECONDS)
    detail = f": {last_error}" if last_error else ""
    raise RuntimeError(f"timed out waiting for {name}{detail}")


def main() -> int:
    correlation_id = str(uuid.uuid4())
    with httpx.Client(timeout=5.0) as client:
        for workflow, payload in WORKFLOWS:
            response = client.post(
                f"{GATEWAY_URL}/workflows/{workflow}",
                json=payload,
                headers={"X-Correlation-ID": correlation_id},
            )
            response.raise_for_status()
        deadline = time.monotonic() + POLL_SECONDS
        poll("Prometheus metrics", lambda: query_prometheus(client), deadline)
        poll("Tempo traces", lambda: query_tempo(client), deadline)
        poll("Loki logs", lambda: query_loki(client, correlation_id), deadline)
    print("observability smoke test: passed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (httpx.HTTPError, RuntimeError) as exc:
        print(f"observability smoke test failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
