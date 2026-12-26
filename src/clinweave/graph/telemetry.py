"""Parsing and quality auditing for Checkpoint 1.5 telemetry artifacts."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


_TRACE_ID_PATTERN = re.compile(r"^[0-9a-fA-F]{1,32}$")


def canonical_trace_id(value: Any) -> str:
    """Normalize fixed-width hexadecimal trace IDs before graph extraction."""

    text = str(value).strip()
    if _TRACE_ID_PATTERN.fullmatch(text):
        return text.lower().zfill(32)
    return text


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp is missing a timezone: {value}")
    return parsed.astimezone(timezone.utc)


def timestamp_seconds(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and ("T" in value or value.endswith("Z")):
        try:
            return parse_utc(value).timestamp()
        except ValueError:
            return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number > 1e15:
        return number / 1e9
    if number > 1e12:
        return number / 1e3
    return number


def attribute_map(attributes: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for attribute in attributes:
        value = attribute.get("value", {})
        if isinstance(value, dict):
            value = value.get("stringValue", value.get("intValue", value.get("doubleValue", value.get("boolValue"))))
        result[str(attribute.get("key", ""))] = value
    return result


def span_kind(value: Any) -> str:
    value = str(value).upper()
    return {"2": "SERVER", "3": "CLIENT", "SPAN_KIND_SERVER": "SERVER", "SPAN_KIND_CLIENT": "CLIENT"}.get(value, value)


def _span_times(span: dict[str, Any]) -> tuple[float | None, float | None]:
    raw_start = span.get("startTimeUnixNano")
    raw_end = span.get("endTimeUnixNano")
    try:
        start = float(raw_start) / 1e9 if raw_start is not None else timestamp_seconds(span.get("startTime"))
    except (TypeError, ValueError):
        start = None
    try:
        end = float(raw_end) / 1e9 if raw_end is not None else timestamp_seconds(span.get("endTime"))
    except (TypeError, ValueError):
        end = None
    if start is not None and end is None and span.get("durationUnixNano") is not None:
        end = start + float(span["durationUnixNano"]) / 1e9
    return start, end


def iter_trace_spans(trace_item: dict[str, Any]) -> Iterable[dict[str, Any]]:
    payload = trace_item.get("response", trace_item)
    trace_id = canonical_trace_id(trace_item["trace_id"]) if trace_item.get("trace_id") else None
    for batch in payload.get("batches", payload.get("resourceSpans", [])):
        resource = attribute_map(batch.get("resource", {}).get("attributes", []))
        service = resource.get("service.name")
        for scope in batch.get("scopeSpans", batch.get("instrumentationLibrarySpans", [])):
            for raw_span in scope.get("spans", []):
                attrs = attribute_map(raw_span.get("attributes", []))
                start, end = _span_times(raw_span)
                status = raw_span.get("status", {})
                status_attrs = attribute_map(status.get("attributes", [])) if isinstance(status, dict) else {}
                status_code = attrs.get("http.status_code", attrs.get("http.response.status_code", status_attrs.get("http.status_code")))
                try:
                    status_code = int(status_code) if status_code is not None else None
                except (TypeError, ValueError):
                    status_code = None
                yield {
                    "trace_id": str(trace_id) if trace_id else None,
                    "service": str(service or raw_span.get("serviceName", "")),
                    "span_id": str(raw_span.get("spanId", raw_span.get("spanID", ""))),
                    "parent_span_id": str(raw_span.get("parentSpanId", raw_span.get("parentSpanID", ""))),
                    "kind": span_kind(raw_span.get("kind", "")),
                    "start_seconds": start,
                    "end_seconds": end,
                    "duration_ms": ((end - start) * 1000 if start is not None and end is not None and end >= start else None),
                    "status_code": status_code,
                    "attributes": attrs,
                }


def trace_items_from_raw(raw: dict[str, Any] | None) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in (raw or {}).get("traces", []):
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


def extract_trace_edges(
    trace_items: list[dict[str, Any]],
    start_seconds: float | None = None,
    end_seconds: float | None = None,
) -> tuple[set[str], list[dict[str, Any]]]:
    """Extract only actual CLIENT-parent/SERVER-child relationships.

    Span indexes are rebuilt for every trace item. This prevents a parent span
    ID from one trace from matching a child in another trace.
    """
    nodes: set[str] = set()
    edges: list[dict[str, Any]] = []
    for trace_item in trace_items:
        spans = list(iter_trace_spans(trace_item))
        nodes.update(span["service"] for span in spans if span["service"])
        by_id = {span["span_id"]: span for span in spans if span["span_id"]}
        for server in spans:
            if server["kind"] != "SERVER":
                continue
            client = by_id.get(server["parent_span_id"])
            if not client or client["kind"] != "CLIENT":
                continue
            span_start = client["start_seconds"]
            if start_seconds is not None and (span_start is None or span_start < start_seconds):
                continue
            if end_seconds is not None and (span_start is None or span_start >= end_seconds):
                continue
            edges.append(
                {
                    "source": client["service"],
                    "target": server["service"],
                    "trace_id": client["trace_id"],
                    "client_span_id": client["span_id"],
                    "server_span_id": server["span_id"],
                    "start_seconds": span_start,
                    "duration_ms": client["duration_ms"],
                    "status_code": client["status_code"] or server["status_code"],
                }
            )
    return nodes, edges


def counter_delta(samples: list[tuple[float, float]]) -> dict[str, Any]:
    """Calculate a counter difference and identify resets without inventing data."""
    ordered = sorted(samples, key=lambda item: item[0])
    if len(ordered) < 2:
        return {"value": None, "observed": False, "reset": False, "reason": "insufficient_samples"}
    first = ordered[0][1]
    last = ordered[-1][1]
    if last < first:
        return {"value": last, "observed": True, "reset": True, "reason": "counter_reset"}
    return {"value": last - first, "observed": True, "reset": False, "reason": None}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_incident(incident_dir: Path) -> dict[str, Any]:
    observations = load_json(incident_dir / "observations" / "workflow_observations.json")
    phases: list[dict[str, Any]] = []
    for phase in observations.get("phases", []):
        name = str(phase["phase"])
        raw_dir = incident_dir / "raw_telemetry" / name
        phases.append(
            {
                "name": name,
                "start": parse_utc(phase["started_at_utc"]).timestamp(),
                "end": parse_utc(phase["ended_at_utc"]).timestamp(),
                "observations": phase.get("results", []),
                "prometheus": load_json(raw_dir / "prometheus.json"),
                "tempo": load_json(raw_dir / "tempo.json"),
                "loki": load_json(raw_dir / "loki.json"),
            }
        )
    manifest_path = incident_dir / "ground_truth" / "incident_manifest.json"
    manifest = load_json(manifest_path) if manifest_path.exists() else {}
    return {"incident_dir": incident_dir, "manifest": manifest, "phases": phases}


def _log_entries(loki_payload: dict[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for query in loki_payload.get("queries", []):
        for stream in query.get("response", {}).get("data", {}).get("result", []):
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
                if not isinstance(decoded, dict):
                    decoded = {}
                log_time = timestamp_seconds(decoded.get("timestamp_utc"))
                if log_time is None:
                    log_time = timestamp_seconds(timestamp)
                entries.append({"time": log_time, "body": decoded, "stream": labels})
    return entries


def audit_phase(phase: dict[str, Any]) -> dict[str, Any]:
    request_ids = {str(item["correlation_id"]) for item in phase["observations"] if item.get("correlation_id")}
    logged_ids: set[str] = set()
    log_trace_by_request: dict[str, set[str]] = {}
    for entry in _log_entries(phase["loki"]):
        body = entry["body"]
        correlation_id = body.get("correlation_id")
        if correlation_id in request_ids:
            logged_ids.add(correlation_id)
            trace_id = body.get("trace_id") or entry["stream"].get("trace_id")
            if trace_id:
                log_trace_by_request.setdefault(correlation_id, set()).add(str(trace_id))
    trace_items = trace_items_from_raw(phase["tempo"])
    tempo_ids = {
        str(item.get("trace_id"))
        for item in trace_items
        if item.get("trace_id") and list(iter_trace_spans(item))
    }
    incomplete_trace_ids = [
        str(item.get("trace_id"))
        for item in trace_items
        if item.get("trace_id") and not list(iter_trace_spans(item))
    ]
    trace_covered = {
        correlation_id
        for correlation_id, trace_ids in log_trace_by_request.items()
        if trace_ids & tempo_ids
    }
    missing_logs = sorted(request_ids - logged_ids)
    missing_traces = sorted(request_ids - trace_covered)
    complete = not missing_logs and not missing_traces and bool(request_ids)
    return {
        "phase": phase["name"],
        "status": "complete" if complete else "partial",
        "request_count": len(request_ids),
        "log_covered_count": len(logged_ids),
        "trace_covered_count": len(trace_covered),
        "missing_log_correlation_ids": missing_logs,
        "missing_trace_correlation_ids": missing_traces,
        "incomplete_trace_ids": incomplete_trace_ids,
        "unmapped_log_entries": sum(1 for entry in _log_entries(phase["loki"]) if entry["body"].get("correlation_id") not in request_ids),
    }


def audit_incident(incident: dict[str, Any]) -> dict[str, Any]:
    phases = [audit_phase(phase) for phase in incident["phases"]]
    return {
        "schema_version": "1.7.2",
        "scenario_id": incident["manifest"].get("scenario_id", incident["incident_dir"].name),
        "status": "complete" if phases and all(item["status"] == "complete" for item in phases) else "partial",
        "phases": phases,
    }
