"""Generate workflows and verify telemetry through Prometheus, Tempo, and Loki APIs."""

from __future__ import annotations

import sys
import time
import uuid
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
import json

import httpx


GATEWAY_URL = os.getenv("CLINWEAVE_GATEWAY_URL", "http://127.0.0.1:8100")
PROMETHEUS_URL = os.getenv("CLINWEAVE_PROMETHEUS_URL", "http://127.0.0.1:9090")
TEMPO_URL = os.getenv("CLINWEAVE_TEMPO_URL", "http://127.0.0.1:3200")
LOKI_URL = os.getenv("CLINWEAVE_LOKI_URL", "http://127.0.0.1:3100")
POLL_SECONDS = 30
POLL_INTERVAL_SECONDS = 2
MANIFEST_PATH = Path(__file__).parents[1] / "expected_dependency_manifest.json"

TracePayload = dict[str, Any]
TraceInputs = TracePayload | Sequence[TracePayload]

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


def load_expected_dependencies() -> dict[str, list[str]]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return manifest["services"]


def _attribute_map(attributes: list[dict[str, Any]]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for attribute in attributes:
        value = attribute.get("value", {})
        if "stringValue" in value:
            value = value["stringValue"]
        elif "intValue" in value:
            value = value["intValue"]
        values[attribute.get("key", "")] = value
    return values


def _span_kind_is(span: dict[str, Any], expected: str) -> bool:
    kind = str(span.get("kind", "")).upper()
    return kind in {expected, f"SPAN_KIND_{expected}", {"CLIENT": "3", "SERVER": "2"}[expected]}


def extract_trace_spans(payload: dict[str, Any]) -> list[dict[str, str]]:
    batches = payload.get("batches") or payload.get("resourceSpans") or []
    spans: list[dict[str, str]] = []
    for batch in batches:
        resource = batch.get("resource", {})
        resource_attributes = resource.get("attributes", [])
        service_name = _attribute_map(resource_attributes).get("service.name")
        scope_spans = batch.get("scopeSpans") or batch.get("instrumentationLibrarySpans") or []
        for scope in scope_spans:
            for span in scope.get("spans", []):
                spans.append(
                    {
                        "service": str(service_name or span.get("serviceName", "")),
                        "span_id": str(span.get("spanId", span.get("spanID", ""))),
                        "parent_span_id": str(span.get("parentSpanId", span.get("parentSpanID", ""))),
                        "kind": str(span.get("kind", "")),
                    }
                )
    return spans


def _normalize_trace_payloads(trace_payloads: TraceInputs) -> list[TracePayload]:
    """Accept one Tempo trace payload or a collection without flattening traces."""
    if isinstance(trace_payloads, dict):
        return [trace_payloads]
    return list(trace_payloads)


def _observed_edges_for_trace(payload: TracePayload) -> set[tuple[str, str]]:
    """Extract valid CLIENT-to-SERVER edges from one trace only."""
    spans = extract_trace_spans(payload)
    by_span_id = {span["span_id"]: span for span in spans if span["span_id"]}
    edges: set[tuple[str, str]] = set()
    for server in spans:
        client = by_span_id.get(server["parent_span_id"])
        if client and _span_kind_is(client, "CLIENT") and _span_kind_is(server, "SERVER"):
            edges.add((client["service"], server["service"]))
    return edges


def observed_dependency_edges(trace_payloads: TraceInputs) -> set[tuple[str, str]]:
    # Union only after each trace has been independently validated. A span ID
    # from another trace must never satisfy a parent-child relationship.
    edges: set[tuple[str, str]] = set()
    for payload in _normalize_trace_payloads(trace_payloads):
        edges.update(_observed_edges_for_trace(payload))
    return edges


def verify_trace_relationships(trace_payloads: TraceInputs, expected: dict[str, list[str]]) -> bool:
    expected_edges = {(source, target) for source, targets in expected.items() for target in targets}
    return expected_edges.issubset(observed_dependency_edges(trace_payloads))


def query_tempo(client: httpx.Client, expected: dict[str, list[str]]) -> bool:
    trace_ids: list[str] = []
    for params in (
        {"q": '{ resource.service.name = "gateway" }', "limit": 20},
        {"tags": "service.name=gateway", "limit": 20},
    ):
        response = client.get(f"{TEMPO_URL}/api/search", params=params)
        response.raise_for_status()
        for trace in response.json().get("traces", []):
            trace_id = trace.get("traceID") or trace.get("traceId")
            if trace_id and trace_id not in trace_ids:
                trace_ids.append(trace_id)
        if trace_ids:
            break
    trace_payloads = []
    for trace_id in trace_ids[:20]:
        response = client.get(f"{TEMPO_URL}/api/traces/{trace_id}")
        response.raise_for_status()
        trace_payloads.append(response.json())
    return bool(trace_payloads) and verify_trace_relationships(trace_payloads, expected)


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
    expected_dependencies = load_expected_dependencies()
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
        poll("Tempo traces and client/server relationships", lambda: query_tempo(client, expected_dependencies), deadline)
        poll("Loki logs", lambda: query_loki(client, correlation_id), deadline)
    print("observability smoke test: passed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (httpx.HTTPError, RuntimeError) as exc:
        print(f"observability smoke test failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
