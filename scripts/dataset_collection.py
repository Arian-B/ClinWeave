"""Collection helpers for reproducible synthetic incident datasets.

This module deliberately contains no feature extraction. It stores the raw
responses returned by the configured telemetry APIs and records collection
quality separately from workflow observations and ground-truth labels.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta, timezone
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
DEFAULT_MAX_TRACE_IDS = 1000
DEFAULT_TEMPO_BATCH_SIZE = 100
DEFAULT_MAX_CORRELATION_IDS = 200
DEFAULT_LOKI_LIMIT = 500
DEFAULT_MAX_COLLECTION_ATTEMPTS = 3
DEFAULT_MIN_LOG_COVERAGE = 1.0
DEFAULT_MIN_TRACE_COVERAGE = 1.0
DEFAULT_ALLOW_TELEMETRY_TRUNCATION = False
DEFAULT_QUERY_PADDING_SECONDS = 15.0
_TRACE_ID_PATTERN = re.compile(r"^[0-9a-fA-F]{1,32}$")


def canonical_trace_id(value: Any) -> str:
    """Normalize Tempo's fixed-width hexadecimal trace IDs."""

    text = str(value).strip()
    if _TRACE_ID_PATTERN.fullmatch(text):
        return text.lower().zfill(32)
    return text


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp is missing UTC offset: {value}")
    return parsed.astimezone(timezone.utc)


def _unix_seconds(value: str) -> float:
    return parse_utc(value).timestamp()


def _padded_bounds(start_at_utc: str, end_at_utc: str, padding_seconds: float) -> tuple[str, str]:
    if padding_seconds < 0:
        raise ValueError("telemetry query padding must be non-negative")
    start = parse_utc(start_at_utc) - timedelta(seconds=padding_seconds)
    end = parse_utc(end_at_utc) + timedelta(seconds=padding_seconds)
    return start.isoformat(), end.isoformat()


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
    max_correlation_ids: int = DEFAULT_MAX_CORRELATION_IDS,
) -> dict[str, Any]:
    """Return raw Loki query responses filtered by this phase's correlations."""
    if limit < 1 or max_correlation_ids < 1:
        raise ValueError("Loki limits must be positive")
    unique_ids = list(dict.fromkeys(correlation_ids))
    limited_ids = unique_ids[:max_correlation_ids]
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
        "truncated_correlation_ids": unique_ids[max_correlation_ids:],
    }


def loki_window_query(
    client: httpx.Client,
    start_at_utc: str,
    end_at_utc: str,
    base_url: str = DEFAULT_LOKI_URL,
    limit: int = DEFAULT_LOKI_LIMIT,
) -> dict[str, Any]:
    """Return structured application logs for a bounded trigger window.

    Operational inference has no experiment-side list of workflow correlation
    IDs.  The non-empty service selector is therefore used for discovery, and
    the graph adapter later filters records strictly by analytical timestamps.
    """
    if limit < 1:
        raise ValueError("Loki limit must be positive")
    params = {
        "query": '{service_name=~".+"}',
        "start": int(_unix_seconds(start_at_utc) * 1_000_000_000),
        "end": int(_unix_seconds(end_at_utc) * 1_000_000_000),
        "limit": limit,
        "direction": "forward",
    }
    response = _get_json(client, f"{base_url.rstrip('/')}/loki/api/v1/query_range", params)
    value_count = sum(
        len(stream.get("values", []))
        for stream in response.get("data", {}).get("result", [])
        if isinstance(stream, dict)
    )
    return {
        "queries": [{
            "correlation_id": None,
            "response": response,
        }],
        "requested_correlation_count": None,
        "collected_correlation_count": None,
        "truncated": value_count >= limit,
        "truncated_correlation_ids": [],
        "returned_entry_count": value_count,
        "query_limit": limit,
        "query_mode": "bounded_service_stream_discovery",
    }


def _tempo_trace_id(item: dict[str, Any]) -> str | None:
    value = item.get("traceID") or item.get("traceId")
    return canonical_trace_id(value) if value else None


def tempo_query(
    client: httpx.Client,
    start_at_utc: str,
    end_at_utc: str,
    trace_ids: list[str] | None = None,
    base_url: str = DEFAULT_TEMPO_URL,
    limit: int = DEFAULT_MAX_TRACE_IDS,
    batch_size: int = DEFAULT_TEMPO_BATCH_SIZE,
    correlation_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Discover and retrieve bounded Tempo traces independently of Loki.

    Tempo 2.6 supports ``GET /api/search?q=...`` with a TraceQL span
    attribute filter. Each correlation ID is searched independently so a
    partial Loki response cannot suppress trace discovery for another request.
    Explicit trace IDs remain a supplement for older telemetry.
    """
    if limit < 1 or batch_size < 1:
        raise ValueError("Tempo limits must be positive")
    requested_ids = list(dict.fromkeys(canonical_trace_id(value) for value in (trace_ids or [])))
    search_response: dict[str, Any] | None = None
    search_responses: list[dict[str, Any]] = []
    failed_correlation_ids: list[dict[str, str]] = []
    unique_correlation_ids = list(dict.fromkeys(correlation_ids or []))
    if unique_correlation_ids:
        discovered: list[str] = []
        for correlation_id in unique_correlation_ids:
            search_params = {
                "q": f'{{ span.clinweave.correlation_id = "{correlation_id}" }}',
                "start": int(_unix_seconds(start_at_utc)),
                "end": int(_unix_seconds(end_at_utc)),
                "limit": 1,
            }
            try:
                response = _get_json(client, f"{base_url.rstrip('/')}/api/search", search_params)
                search_responses.append({"correlation_id": correlation_id, "response": response})
                if search_response is None:
                    search_response = response
                for item in response.get("traces", []):
                    if isinstance(item, dict):
                        trace_id = _tempo_trace_id(item)
                        if trace_id and trace_id not in discovered:
                            discovered.append(trace_id)
            except (httpx.HTTPError, KeyError, TypeError, ValueError, RuntimeError) as exc:
                failed_correlation_ids.append({"correlation_id": correlation_id, "error": str(exc)})
        requested_ids.extend(discovered)
        requested_ids = list(dict.fromkeys(requested_ids))
    elif not requested_ids:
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
        search_responses.append({"correlation_id": None, "response": search_response})
    selected_ids = requested_ids[:limit]
    traces: list[dict[str, Any]] = []
    failed_trace_ids: list[dict[str, str]] = []
    batches = [selected_ids[index : index + batch_size] for index in range(0, len(selected_ids), batch_size)]
    for batch in batches:
        for trace_id in batch:
            try:
                response = _get_json(client, f"{base_url.rstrip('/')}/api/traces/{trace_id}", {})
            except (httpx.HTTPError, KeyError, TypeError, ValueError, RuntimeError) as exc:
                failed_trace_ids.append({"trace_id": trace_id, "error": str(exc)})
                continue
            traces.append({"trace_id": trace_id, "response": response})
    return {
        "search_response": search_response,
        "search_responses": search_responses,
        "requested_correlation_ids": unique_correlation_ids,
        "failed_correlation_ids": failed_correlation_ids,
        "traces": traces,
        "requested_trace_count": len(requested_ids),
        "selected_trace_count": len(selected_ids),
        "collected_trace_count": len(traces),
        "truncated": len(requested_ids) > len(selected_ids),
        "truncated_trace_ids": requested_ids[limit:],
        "failed_trace_ids": failed_trace_ids,
        "tempo_batch_size": batch_size,
        "tempo_batch_count": len(batches),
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
            normalized = canonical_trace_id(trace_id) if trace_id else None
            if normalized and normalized not in trace_ids:
                trace_ids.append(normalized)
    return trace_ids


def correlation_coverage(
    workflow_results: list[dict[str, Any]],
    loki_payload: dict[str, Any] | None,
    tempo_payload: dict[str, Any] | None,
) -> dict[str, Any]:
    """Audit log and trace coverage for this phase only.

    Coverage is keyed by the workflow correlation IDs, never by aggregate
    telemetry counts. A trace is covered only when the correlation ID is found
    in a structured Loki body and its referenced Tempo trace has spans.
    """
    requested_ids = sorted({str(item["correlation_id"]) for item in workflow_results if item.get("correlation_id")})
    logged_ids: set[str] = set()
    trace_ids_by_request: dict[str, set[str]] = {}
    for entry in log_entries(loki_payload or {}):
        body = entry.get("body")
        if not isinstance(body, dict):
            continue
        correlation_id = body.get("correlation_id")
        if correlation_id is None or str(correlation_id) not in requested_ids:
            continue
        correlation_id = str(correlation_id)
        logged_ids.add(correlation_id)
        trace_id = body.get("trace_id") or body.get("traceId") or entry.get("stream", {}).get("trace_id")
        if trace_id:
            trace_ids_by_request.setdefault(correlation_id, set()).add(canonical_trace_id(trace_id))

    traces = (tempo_payload or {}).get("traces", [])
    tempo_ids = {
        canonical_trace_id(item.get("trace_id"))
        for item in traces
        if item.get("trace_id") and _span_count(item.get("response", {})) > 0
    }
    tempo_correlations = tempo_correlation_ids(tempo_payload)
    trace_covered = {
        correlation_id
        for correlation_id, trace_ids in trace_ids_by_request.items()
        if trace_ids & tempo_ids
    }
    trace_covered.update(
        correlation_id
        for correlation_id, trace_ids in tempo_correlations.items()
        if trace_ids & tempo_ids
    )
    return {
        "requested_correlation_count": len(requested_ids),
        "log_correlation_count": len(logged_ids),
        "trace_correlation_count": len(trace_covered),
        "missing_log_correlation_ids": sorted(set(requested_ids) - logged_ids),
        "missing_trace_correlation_ids": sorted(set(requested_ids) - trace_covered),
        "tempo_attribute_correlation_count": len(tempo_correlations),
    }


def _span_count(payload: dict[str, Any]) -> int:
    batches = payload.get("batches") or payload.get("resourceSpans") or []
    count = 0
    for batch in batches:
        scopes = batch.get("scopeSpans") or batch.get("instrumentationLibrarySpans") or []
        count += sum(len(scope.get("spans", [])) for scope in scopes)
    return count


def deduplicate_tempo_traces(traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return one retrieved payload per canonical Tempo trace ID."""

    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in traces:
        trace_id = item.get("trace_id")
        key = canonical_trace_id(trace_id) if trace_id else f"missing:{len(unique)}"
        if key in seen:
            continue
        seen.add(key)
        normalized = dict(item)
        if trace_id:
            normalized["trace_id"] = key
        unique.append(normalized)
    return unique


def _span_attribute_value(attributes: list[dict[str, Any]], key: str) -> str | None:
    for attribute in attributes:
        if attribute.get("key") != key:
            continue
        value = attribute.get("value", {})
        if isinstance(value, dict):
            value = value.get("stringValue", value.get("string_value"))
        if value is not None:
            return str(value)
    return None


def tempo_correlation_ids(tempo_payload: dict[str, Any] | None) -> dict[str, set[str]]:
    """Map retrieved trace IDs to correlation IDs carried on their spans."""
    mapping: dict[str, set[str]] = {}
    for item in (tempo_payload or {}).get("traces", []):
        trace_id = item.get("trace_id")
        if not trace_id:
            continue
        payload = item.get("response", {})
        for batch in payload.get("batches", payload.get("resourceSpans", [])):
            for scope in batch.get("scopeSpans", batch.get("instrumentationLibrarySpans", [])):
                for span in scope.get("spans", []):
                    correlation_id = _span_attribute_value(
                        span.get("attributes", []), "clinweave.correlation_id"
                    )
                    if correlation_id:
                        mapping.setdefault(correlation_id, set()).add(canonical_trace_id(trace_id))
    return mapping


def quality_report(
    phase: dict[str, Any],
    workflow_results: list[dict[str, Any]],
    prometheus_payload: dict[str, Any] | None,
    loki_payload: dict[str, Any] | None,
    tempo_payload: dict[str, Any] | None,
    collection_errors: list[str],
    *,
    min_log_coverage: float = DEFAULT_MIN_LOG_COVERAGE,
    min_trace_coverage: float = DEFAULT_MIN_TRACE_COVERAGE,
    allow_truncation: bool = DEFAULT_ALLOW_TELEMETRY_TRUNCATION,
) -> dict[str, Any]:
    if not 0 <= min_log_coverage <= 1 or not 0 <= min_trace_coverage <= 1:
        raise ValueError("coverage acceptance thresholds must be between 0 and 1")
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
    else:
        metric_series = prometheus_payload.get("data", {}).get("result", [])
        if not metric_series:
            issues.append("Prometheus returned no metric series")
        elif not any(series.get("values") for series in metric_series if isinstance(series, dict)):
            issues.append("Prometheus returned no metric samples")
    entries = log_entries(loki_payload or {})
    if not entries:
        issues.append("Loki returned no correlated log entries")
    raw_traces = (tempo_payload or {}).get("traces", [])
    traces = deduplicate_tempo_traces(raw_traces)
    duplicate_trace_count = len(raw_traces) - len(traces)
    incomplete_traces = [item.get("trace_id") for item in traces if _span_count(item.get("response", {})) == 0]
    if not traces:
        issues.append("Tempo returned no traces")
    if incomplete_traces:
        issues.append(f"Tempo returned incomplete traces: {incomplete_traces}")
    coverage = correlation_coverage(workflow_results, loki_payload, tempo_payload)
    requested_count = coverage["requested_correlation_count"]
    log_ratio = coverage["log_correlation_count"] / requested_count if requested_count else 0.0
    trace_ratio = coverage["trace_correlation_count"] / requested_count if requested_count else 0.0
    if coverage["missing_log_correlation_ids"]:
        issues.append(f"missing Loki correlations: {coverage['missing_log_correlation_ids']}")
    if coverage["missing_trace_correlation_ids"]:
        issues.append(f"missing Tempo correlations: {coverage['missing_trace_correlation_ids']}")
    if log_ratio < min_log_coverage:
        issues.append(f"Loki coverage {log_ratio:.3f} is below {min_log_coverage:.3f}")
    if trace_ratio < min_trace_coverage:
        issues.append(f"Tempo coverage {trace_ratio:.3f} is below {min_trace_coverage:.3f}")
    loki_truncated = bool((loki_payload or {}).get("truncated"))
    tempo_truncated = bool((tempo_payload or {}).get("truncated"))
    failed_trace_ids = (tempo_payload or {}).get("failed_trace_ids", [])
    failed_correlation_ids = (tempo_payload or {}).get("failed_correlation_ids", [])
    if loki_truncated and not allow_truncation:
        issues.append("Loki correlation-ID query was truncated")
    if tempo_truncated and not allow_truncation:
        issues.append("Tempo trace-ID retrieval was truncated")
    if failed_trace_ids:
        issues.append(f"Tempo trace retrieval failed for {len(failed_trace_ids)} trace IDs")
    if failed_correlation_ids:
        issues.append(f"Tempo correlation discovery failed for {len(failed_correlation_ids)} IDs")
    return {
        "status": "complete" if not issues else "partial",
        "issues": issues,
        "workflow_count": len(workflow_results),
        "correlated_log_count": len(entries),
        "trace_count": len(traces),
        "raw_trace_count": len(raw_traces),
        "duplicate_trace_count": duplicate_trace_count,
        "incomplete_trace_ids": incomplete_traces,
        "coverage": coverage,
        "log_coverage_ratio": log_ratio,
        "trace_coverage_ratio": trace_ratio,
        "loki_truncated": loki_truncated,
        "tempo_truncated": tempo_truncated,
        "tempo_failed_trace_ids": failed_trace_ids,
        "tempo_failed_correlation_ids": failed_correlation_ids,
        "modality_coverage": {
            "logs": {
                "requested": coverage["requested_correlation_count"],
                "observed": coverage["log_correlation_count"],
                "missing_ids": coverage["missing_log_correlation_ids"],
            },
            "traces": {
                "requested": coverage["requested_correlation_count"],
                "observed": coverage["trace_correlation_count"],
                "missing_ids": coverage["missing_trace_correlation_ids"],
            },
        },
        "acceptance_policy": {
            "min_log_coverage": min_log_coverage,
            "min_trace_coverage": min_trace_coverage,
            "allow_truncation": allow_truncation,
        },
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
    max_attempts: int = DEFAULT_MAX_COLLECTION_ATTEMPTS,
    max_trace_ids: int = DEFAULT_MAX_TRACE_IDS,
    tempo_batch_size: int = DEFAULT_TEMPO_BATCH_SIZE,
    max_correlation_ids: int = DEFAULT_MAX_CORRELATION_IDS,
    min_log_coverage: float = DEFAULT_MIN_LOG_COVERAGE,
    min_trace_coverage: float = DEFAULT_MIN_TRACE_COVERAGE,
    allow_truncation: bool = DEFAULT_ALLOW_TELEMETRY_TRUNCATION,
    query_padding_seconds: float = DEFAULT_QUERY_PADDING_SECONDS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Poll boundedly for telemetry and return raw payloads plus quality metadata."""
    if ingestion_wait_seconds < 0 or poll_interval_seconds <= 0 or max_attempts < 1:
        raise ValueError("ingestion wait and poll interval must be valid; max_attempts must be positive")
    correlation_ids = [item["correlation_id"] for item in workflow_results if item.get("correlation_id")]
    query_start_at_utc, query_end_at_utc = _padded_bounds(
        phase["started_at_utc"], phase["ended_at_utc"], query_padding_seconds
    )
    deadline = time.monotonic() + ingestion_wait_seconds
    attempts: list[dict[str, Any]] = []
    latest: dict[str, Any] = {"prometheus": None, "loki": None, "tempo": None}
    errors: list[str] = []
    while len(attempts) < max_attempts:
        attempt_errors: list[str] = []
        try:
            latest["prometheus"] = prometheus_query(
                client, query_start_at_utc, query_end_at_utc, prometheus_url, step_seconds
            )
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            attempt_errors.append(f"Prometheus: {exc}")
        try:
            latest["loki"] = loki_query(
                client,
                query_start_at_utc,
                query_end_at_utc,
                correlation_ids,
                loki_url,
                max_correlation_ids=max_correlation_ids,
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
                limit=max_trace_ids,
                batch_size=tempo_batch_size,
                correlation_ids=correlation_ids,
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
            min_log_coverage=min_log_coverage,
            min_trace_coverage=min_trace_coverage,
            allow_truncation=allow_truncation,
        )
        attempts.append({"collected_at_utc": datetime.now(timezone.utc).isoformat(), **current_quality})
        errors = attempt_errors
        if current_quality["status"] == "complete" or time.monotonic() >= deadline or len(attempts) >= max_attempts:
            break
        time.sleep(poll_interval_seconds)
    metadata = {
        "phase": phase.get("phase"),
        "phase_window": {"started_at_utc": phase.get("started_at_utc"), "ended_at_utc": phase.get("ended_at_utc")},
        "telemetry_query_window": {
            "started_at_utc": query_start_at_utc,
            "ended_at_utc": query_end_at_utc,
            "padding_before_seconds": query_padding_seconds,
            "padding_after_seconds": query_padding_seconds,
            "analytical_phase_window_unchanged": True,
            "phase_assigned_correlation_ids_only": True,
        },
        "collection_started_at_utc": attempts[0]["collected_at_utc"],
        "collection_finished_at_utc": attempts[-1]["collected_at_utc"],
        "attempt_count": len(attempts),
        "ingestion_wait_seconds": ingestion_wait_seconds,
        "query_limits": {
            "prometheus_step_seconds": step_seconds,
            "loki_limit": DEFAULT_LOKI_LIMIT,
            "max_trace_ids": max_trace_ids,
            "tempo_batch_size": tempo_batch_size,
            "max_correlation_ids": max_correlation_ids,
            "max_collection_attempts": max_attempts,
            "query_padding_seconds": query_padding_seconds,
        },
        "acceptance_policy": {
            "min_log_coverage": min_log_coverage,
            "min_trace_coverage": min_trace_coverage,
            "allow_truncation": allow_truncation,
        },
        "quality": quality_report(
            phase,
            workflow_results,
            latest["prometheus"],
            latest["loki"],
            latest["tempo"],
            errors,
            min_log_coverage=min_log_coverage,
            min_trace_coverage=min_trace_coverage,
            allow_truncation=allow_truncation,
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
    destination_dir: Path | None = None,
) -> None:
    phase_name = str(phase["phase"])
    destination_dir = destination_dir or incident_dir
    raw_dir = destination_dir / "raw_telemetry" / phase_name
    metadata_dir = destination_dir / "metadata"
    raw_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    for name in ("prometheus", "tempo", "loki"):
        path = raw_dir / f"{name}.json"
        if path.exists():
            raise FileExistsError(f"raw telemetry is immutable; refusing to overwrite {path}")
        path.write_text(json.dumps(raw[name], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (metadata_dir / f"{phase_name}.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
