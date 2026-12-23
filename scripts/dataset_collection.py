"""Collection helpers for reproducible synthetic incident datasets.

This module deliberately contains no feature extraction. It stores the raw
responses returned by the configured telemetry APIs and records collection
quality separately from workflow observations and ground-truth labels.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx


DEFAULT_PROMETHEUS_URL = "http://127.0.0.1:9090"
DEFAULT_TEMPO_URL = "http://127.0.0.1:3200"
DEFAULT_LOKI_URL = "http://127.0.0.1:3100"
DEFAULT_QUERY_TIMEOUT_SECONDS = 5.0
DEFAULT_INGESTION_WAIT_SECONDS = 30.0
DEFAULT_POLL_INTERVAL_SECONDS = 2.0
DEFAULT_PROMETHEUS_STEP_SECONDS = 5
DEFAULT_MAX_TRACE_IDS = 100
DEFAULT_MAX_CORRELATION_IDS = 200
DEFAULT_LOKI_LIMIT = 500


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp is missing UTC offset: {value}")
    return parsed.astimezone(timezone.utc)


def _unix_seconds(value: str) -> float:
    return parse_utc(value).timestamp()


def _get_json(client: httpx.Client, url: str, params: dict[str, Any]) -> dict[str, Any]:
    response = client.get(url, params=params)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError(f"telemetry API returned a non-object response: {url}")
    return payload


def prometheus_query(
    client: httpx.Client,
    start_at_utc: str,
    end_at_utc: str,
    base_url: str = DEFAULT_PROMETHEUS_URL,
    step_seconds: int = DEFAULT_PROMETHEUS_STEP_SECONDS,
) -> dict[str, Any]:
    """Return the raw Prometheus range-query response for bounded HTTP metrics."""
    if step_seconds < 1:
        raise ValueError("Prometheus step must be positive")
    params = {
        "query": '{__name__=~"clinweave_http_(requests|errors|request_duration_ms).*"}',
        "start": _unix_seconds(start_at_utc),
        "end": _unix_seconds(end_at_utc),
        "step": step_seconds,
    }
    return _get_json(client, f"{base_url.rstrip('/')}/api/v1/query_range", params)


def loki_query(
    client: httpx.Client,
    start_at_utc: str,
    end_at_utc: str,
    correlation_ids: list[str],
    base_url: str = DEFAULT_LOKI_URL,
    limit: int = DEFAULT_LOKI_LIMIT,
) -> dict[str, Any]:
    """Return raw Loki query responses filtered by this phase's correlations."""
    if limit < 1:
        raise ValueError("Loki limit must be positive")
    unique_ids = list(dict.fromkeys(correlation_ids))
    limited_ids = unique_ids[:DEFAULT_MAX_CORRELATION_IDS]
    queries: list[dict[str, Any]] = []
    for correlation_id in limited_ids:
        query = f'{{service_name=~".+"}} |= "{correlation_id}"'
        params = {
            "query": query,
            "start": int(_unix_seconds(start_at_utc) * 1_000_000_000),
            "end": int(_unix_seconds(end_at_utc) * 1_000_000_000),
            "limit": limit,
            "direction": "forward",
        }
        queries.append(
            {
                "correlation_id": correlation_id,
                "response": _get_json(client, f"{base_url.rstrip('/')}/loki/api/v1/query_range", params),
            }
        )
    return {
        "queries": queries,
        "requested_correlation_count": len(unique_ids),
        "collected_correlation_count": len(limited_ids),
        "truncated": len(unique_ids) > len(limited_ids),
    }


def _tempo_trace_id(item: dict[str, Any]) -> str | None:
    value = item.get("traceID") or item.get("traceId")
    return str(value) if value else None


def tempo_query(
    client: httpx.Client,
    start_at_utc: str,
    end_at_utc: str,
    trace_ids: list[str] | None = None,
    base_url: str = DEFAULT_TEMPO_URL,
    limit: int = DEFAULT_MAX_TRACE_IDS,
) -> dict[str, Any]:
    """Retrieve raw Tempo traces, using log-correlated IDs when available."""
    if limit < 1:
        raise ValueError("Tempo limit must be positive")
    requested_ids = list(dict.fromkeys(trace_ids or []))
    search_response: dict[str, Any] | None = None
    if not requested_ids:
        search_params = {
            "q": '{ resource.service.name = "gateway" }',
            "start": int(_unix_seconds(start_at_utc)),
            "end": int(_unix_seconds(end_at_utc)),
            "limit": limit,
        }
        search_response = _get_json(client, f"{base_url.rstrip('/')}/api/search", search_params)
        requested_ids = [
            trace_id
            for item in search_response.get("traces", [])
            if isinstance(item, dict)
            for trace_id in [_tempo_trace_id(item)]
            if trace_id
        ]
    selected_ids = requested_ids[:limit]
    traces: list[dict[str, Any]] = []
    for trace_id in selected_ids:
        traces.append(
            {
                "trace_id": trace_id,
                "response": _get_json(client, f"{base_url.rstrip('/')}/api/traces/{trace_id}", {}),
            }
        )
    return {
        "search_response": search_response,
        "traces": traces,
        "requested_trace_count": len(requested_ids),
        "collected_trace_count": len(selected_ids),
        "truncated": len(requested_ids) > len(selected_ids),
    }


def log_entries(loki_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten Loki values and decode JSON application log bodies when possible."""
    entries: list[dict[str, Any]] = []
    for query in loki_payload.get("queries", []):
        correlation_id = query.get("correlation_id")
        response = query.get("response", {})
        for stream in response.get("data", {}).get("result", []):
            labels = stream.get("stream", {})
            for pair in stream.get("values", []):
                if not isinstance(pair, list) or len(pair) != 2:
                    continue
                timestamp, body = pair
                decoded: Any = body
                if isinstance(body, str):
                    try:
                        decoded = json.loads(body)
                    except json.JSONDecodeError:
                        pass
                entries.append(
                    {
                        "timestamp": timestamp,
                        "stream": labels,
                        "correlation_id": correlation_id,
                        "body": decoded,
                    }
                )
    return entries


def trace_ids_from_logs(entries: list[dict[str, Any]]) -> list[str]:
    trace_ids: list[str] = []
    for entry in entries:
        body = entry.get("body")
        if isinstance(body, dict):
            trace_id = body.get("trace_id") or body.get("traceId")
            if trace_id and str(trace_id) not in trace_ids:
                trace_ids.append(str(trace_id))
    return trace_ids


def _span_count(payload: dict[str, Any]) -> int:
    batches = payload.get("batches") or payload.get("resourceSpans") or []
    count = 0
    for batch in batches:
        scopes = batch.get("scopeSpans") or batch.get("instrumentationLibrarySpans") or []
        count += sum(len(scope.get("spans", [])) for scope in scopes)
    return count


def quality_report(
    phase: dict[str, Any],
    workflow_results: list[dict[str, Any]],
    prometheus_payload: dict[str, Any] | None,
    loki_payload: dict[str, Any] | None,
    tempo_payload: dict[str, Any] | None,
    collection_errors: list[str],
) -> dict[str, Any]:
    issues: list[str] = list(collection_errors)
    correlation_ids = [item.get("correlation_id") for item in workflow_results]
    if not workflow_results:
        issues.append("phase has no workflow observations")
    if any(not item for item in correlation_ids):
        issues.append("workflow observation is missing a correlation_id")
    if len(set(correlation_ids)) != len(correlation_ids):
        issues.append("workflow correlation IDs are not unique")
    for field in ("started_at_utc", "ended_at_utc"):
        try:
            parse_utc(phase[field])
        except (KeyError, TypeError, ValueError) as exc:
            issues.append(f"invalid phase {field}: {exc}")
    if prometheus_payload is None:
        issues.append("Prometheus telemetry is missing")
    elif not prometheus_payload.get("data", {}).get("result"):
        issues.append("Prometheus returned no metric series")
    entries = log_entries(loki_payload or {})
    if not entries:
        issues.append("Loki returned no correlated log entries")
    traces = (tempo_payload or {}).get("traces", [])
    incomplete_traces = [item.get("trace_id") for item in traces if _span_count(item.get("response", {})) == 0]
    if not traces:
        issues.append("Tempo returned no traces")
    if incomplete_traces:
        issues.append(f"Tempo returned incomplete traces: {incomplete_traces}")
    return {
        "status": "complete" if not issues else "partial",
        "issues": issues,
        "workflow_count": len(workflow_results),
        "correlated_log_count": len(entries),
        "trace_count": len(traces),
        "incomplete_trace_ids": incomplete_traces,
    }


def collect_phase(
    client: httpx.Client,
    phase: dict[str, Any],
    workflow_results: list[dict[str, Any]],
    *,
    prometheus_url: str = DEFAULT_PROMETHEUS_URL,
    tempo_url: str = DEFAULT_TEMPO_URL,
    loki_url: str = DEFAULT_LOKI_URL,
    step_seconds: int = DEFAULT_PROMETHEUS_STEP_SECONDS,
    ingestion_wait_seconds: float = DEFAULT_INGESTION_WAIT_SECONDS,
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Poll boundedly for telemetry and return raw payloads plus quality metadata."""
    if ingestion_wait_seconds < 0 or poll_interval_seconds <= 0:
        raise ValueError("ingestion wait must be non-negative and poll interval must be positive")
    correlation_ids = [item["correlation_id"] for item in workflow_results if item.get("correlation_id")]
    deadline = time.monotonic() + ingestion_wait_seconds
    attempts: list[dict[str, Any]] = []
    latest: dict[str, Any] = {"prometheus": None, "loki": None, "tempo": None}
    errors: list[str] = []
    while True:
        attempt_errors: list[str] = []
        try:
            latest["prometheus"] = prometheus_query(
                client, phase["started_at_utc"], phase["ended_at_utc"], prometheus_url, step_seconds
            )
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            attempt_errors.append(f"Prometheus: {exc}")
        try:
            latest["loki"] = loki_query(
                client, phase["started_at_utc"], phase["ended_at_utc"], correlation_ids, loki_url
            )
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            attempt_errors.append(f"Loki: {exc}")
        log_trace_ids = trace_ids_from_logs(log_entries(latest["loki"] or {}))
        try:
            latest["tempo"] = tempo_query(
                client,
                phase["started_at_utc"],
                phase["ended_at_utc"],
                log_trace_ids,
                tempo_url,
            )
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            attempt_errors.append(f"Tempo: {exc}")
        current_quality = quality_report(
            phase,
            workflow_results,
            latest["prometheus"],
            latest["loki"],
            latest["tempo"],
            attempt_errors,
        )
        attempts.append({"collected_at_utc": datetime.now(timezone.utc).isoformat(), **current_quality})
        errors = attempt_errors
        if current_quality["status"] == "complete" or time.monotonic() >= deadline:
            break
        time.sleep(poll_interval_seconds)
    metadata = {
        "phase": phase.get("phase"),
        "phase_window": {"started_at_utc": phase.get("started_at_utc"), "ended_at_utc": phase.get("ended_at_utc")},
        "collection_started_at_utc": attempts[0]["collected_at_utc"],
        "collection_finished_at_utc": attempts[-1]["collected_at_utc"],
        "attempt_count": len(attempts),
        "ingestion_wait_seconds": ingestion_wait_seconds,
        "query_limits": {
            "prometheus_step_seconds": step_seconds,
            "max_correlation_ids": DEFAULT_MAX_CORRELATION_IDS,
            "loki_limit": DEFAULT_LOKI_LIMIT,
            "max_trace_ids": DEFAULT_MAX_TRACE_IDS,
        },
        "quality": quality_report(
            phase,
            workflow_results,
            latest["prometheus"],
            latest["loki"],
            latest["tempo"],
            errors,
        ),
        "attempts": attempts,
    }
    return latest, metadata


def write_phase_collection(
    incident_dir: Path,
    phase: dict[str, Any],
    workflow_results: list[dict[str, Any]],
    raw: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    phase_name = str(phase["phase"])
    raw_dir = incident_dir / "raw_telemetry" / phase_name
    metadata_dir = incident_dir / "metadata"
    raw_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    for name in ("prometheus", "tempo", "loki"):
        (raw_dir / f"{name}.json").write_text(json.dumps(raw[name], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (metadata_dir / f"{phase_name}.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
