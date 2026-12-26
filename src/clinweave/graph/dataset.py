"""Temporal graph snapshots and leakage-safe feature extraction."""

from __future__ import annotations

import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import networkx as nx

from .telemetry import (
    audit_incident,
    extract_trace_edges,
    iter_trace_spans,
    load_incident,
    parse_utc,
    timestamp_seconds,
    trace_items_from_raw,
)


NODE_FEATURES = (
    "request_rate",
    "error_rate",
    "server_span_request_rate",
    "server_span_error_rate",
    "latency_mean_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "trace_count",
    "span_count",
    "log_error_frequency",
)
EDGE_FEATURES = ("call_count", "latency_mean_ms", "failure_rate")
GRAPH_DATASET_SCHEMA_VERSION = "1.7.3"


def _window_contains(value: float | None, start: float, end: float) -> bool:
    return value is not None and start <= value < end


def _value_with_mask(value: float | None, observed: bool = True) -> tuple[float | None, bool]:
    if value is None or not observed or not math.isfinite(value):
        return None, False
    return float(value), True


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _all_spans(incident: dict[str, Any]) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    for phase in incident["phases"]:
        for item in trace_items_from_raw(phase["tempo"]):
            spans.extend(iter_trace_spans(item))
    return spans


def _all_nodes(incident: dict[str, Any], spans: list[dict[str, Any]]) -> set[str]:
    nodes = {span["service"] for span in spans if span["service"]}
    for phase in incident["phases"]:
        for query in phase["loki"].get("queries", []):
            for result in query.get("response", {}).get("data", {}).get("result", []):
                service = result.get("stream", {}).get("service_name")
                if service:
                    nodes.add(str(service))
    return nodes


def _logs_for_window(
    incident: dict[str, Any], start: float, end: float, phase_name: str | None = None
) -> list[dict[str, Any]]:
    from .telemetry import _log_entries

    entries: list[dict[str, Any]] = []
    for phase in incident["phases"]:
        if phase_name is not None and phase["name"] != phase_name:
            continue
        for entry in _log_entries(phase["loki"]):
            if _window_contains(entry["time"], start, end):
                entries.append(entry)
    return entries


def _spans_for_window(spans: list[dict[str, Any]], start: float, end: float) -> list[dict[str, Any]]:
    return [span for span in spans if _window_contains(span["start_seconds"], start, end)]


def _aligned_counter_delta(samples: list[tuple[float, float]], start: float, end: float) -> dict[str, Any]:
    """Calculate a counter delta using samples bracketing a graph window.

    Prometheus scrapes and OTLP exports are independent clocks. A sample a
    small amount after a boundary is therefore a valid measurement of that
    boundary, but only when it is the nearest available sample. The one-second
    tolerance is deliberately smaller than both the configured 5-second scrape
    and 10-second export intervals.
    """
    ordered = sorted(samples, key=lambda item: item[0])
    if not ordered:
        return {"value": None, "observed": False, "reset": False, "reason": "no_samples"}

    before_start = [sample for sample in ordered if sample[0] <= start]
    after_start = [sample for sample in ordered if sample[0] >= start]
    start_sample = before_start[-1] if before_start else (after_start[0] if after_start else None)

    before_end = [sample for sample in ordered if sample[0] <= end]
    after_end = [sample for sample in ordered if sample[0] > end]
    end_sample = before_end[-1] if before_end else None
    if after_end and (end_sample is None or after_end[0][0] - end <= 1.0):
        end_sample = after_end[0]

    if start_sample is None or end_sample is None or end_sample[0] <= start_sample[0]:
        return {"value": None, "observed": False, "reset": False, "reason": "insufficient_boundary_samples"}
    first, last = start_sample[1], end_sample[1]
    if last < first:
        return {"value": last, "observed": True, "reset": True, "reason": "counter_reset"}
    return {"value": last - first, "observed": True, "reset": False, "reason": None}


def _metric_deltas_with_metadata(
    incident: dict[str, Any],
    start: float,
    end: float,
    *,
    phase_name: str | None = None,
    analysis_cutoff: float | None = None,
) -> tuple[dict[str, dict[str, float | None]], list[str], dict[str, dict[str, bool]]]:
    if phase_name is None:
        containing = [phase for phase in incident["phases"] if phase["start"] <= start < phase["end"]]
        if containing:
            phase_name = containing[0]["name"]
        else:
            prior = [phase for phase in incident["phases"] if phase["start"] <= start]
            if prior:
                phase_name = max(prior, key=lambda phase: phase["start"])["name"]
    values: dict[str, list[tuple[float, float]]] = {}
    resets: list[str] = []
    for phase in incident["phases"]:
        # A snapshot may use a nearby sample after its end boundary to align
        # an asynchronous export, but it must never borrow from a later phase.
        if phase_name is not None and phase["name"] != phase_name:
            continue
        phase_cutoff = phase["end"]
        if analysis_cutoff is not None:
            phase_cutoff = min(phase_cutoff, analysis_cutoff)
        for result in phase["prometheus"].get("data", {}).get("result", []):
            metric = result.get("metric", {})
            name = str(metric.get("__name__", ""))
            if "_total" not in name or not ("requests" in name or "errors" in name):
                continue
            service = str(metric.get("service", ""))
            if not service:
                continue
            samples: list[tuple[float, float]] = []
            for raw_sample in result.get("values", []):
                if not isinstance(raw_sample, list) or len(raw_sample) != 2:
                    continue
                sample_time = timestamp_seconds(raw_sample[0])
                try:
                    sample_value = float(raw_sample[1])
                except (TypeError, ValueError):
                    continue
                if sample_time is None or sample_time > phase_cutoff:
                    continue
                samples.append((sample_time, sample_value))
            key = json.dumps(metric, sort_keys=True)
            values.setdefault(key, []).extend(samples)
    output: dict[str, dict[str, float | None]] = {}
    metadata: dict[str, dict[str, bool]] = {}
    for key, samples in values.items():
        metric = json.loads(key)
        service = str(metric.get("service", ""))
        kind = "errors" if "errors" in str(metric.get("__name__", "")) else "requests"
        descriptor = metadata.setdefault(service, {"request_series_present": False, "error_series_present": False, "request_observed": False, "error_observed": False})
        descriptor[f"{kind[:-1]}_series_present"] = True
        delta_result = _aligned_counter_delta(samples, start, end)
        if not delta_result["observed"]:
            continue
        delta = float(delta_result["value"])
        if delta_result["reset"]:
            resets.append(key)
        output.setdefault(service, {})[kind] = (output.setdefault(service, {}).get(kind) or 0.0) + delta
        descriptor[f"{kind[:-1]}_observed"] = True
    return output, resets, metadata


def _metric_deltas(
    incident: dict[str, Any],
    start: float,
    end: float,
    *,
    phase_name: str | None = None,
    analysis_cutoff: float | None = None,
) -> tuple[dict[str, dict[str, float | None]], list[str]]:
    metrics, resets, _ = _metric_deltas_with_metadata(
        incident, start, end, phase_name=phase_name, analysis_cutoff=analysis_cutoff
    )
    return metrics, resets


def _phase_for_window(incident: dict[str, Any], start: float, end: float) -> str | None:
    matching = [phase["name"] for phase in incident["phases"] if phase["start"] <= start and end <= phase["end"]]
    return matching[0] if matching else None


def _baseline_values(snapshots: list[dict[str, Any]]) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    node_values: dict[str, dict[str, list[float]]] = {}
    edge_values: dict[str, dict[str, list[float]]] = {}
    for snapshot in snapshots:
        if snapshot["metadata"].get("phase") != "baseline":
            continue
        for node in snapshot["graph"]["nodes"]:
            for name, value in node["features"].items():
                if node["feature_mask"].get(name) and value is not None:
                    node_values.setdefault(node["id"], {}).setdefault(name, []).append(float(value))
        for edge in snapshot["graph"]["edges"]:
            key = f"{edge['source']}->{edge['target']}"
            for name, value in edge["features"].items():
                if edge["feature_mask"].get(name) and value is not None:
                    edge_values.setdefault(key, {}).setdefault(name, []).append(float(value))
    return (
        {key: {name: statistics.median(values) for name, values in fields.items()} for key, fields in node_values.items()},
        {key: {name: statistics.median(values) for name, values in fields.items()} for key, fields in edge_values.items()},
    )


def _add_baseline_relative(features: dict[str, float | None], masks: dict[str, bool], baseline: dict[str, float]) -> None:
    for name in tuple(name for name in features if not name.startswith("baseline_")):
        base = baseline.get(name)
        value = features[name]
        delta_name = f"baseline_delta_{name}"
        ratio_name = f"baseline_ratio_{name}"
        if base is None or value is None or not masks.get(name, False):
            features[delta_name] = None
            features[ratio_name] = None
            masks[delta_name] = False
            masks[ratio_name] = False
            continue
        features[delta_name] = value - base
        masks[delta_name] = True
        if base == 0:
            features[ratio_name] = None
            masks[ratio_name] = False
        else:
            features[ratio_name] = value / base
            masks[ratio_name] = True


def _node_features(
    node: str,
    spans: list[dict[str, Any]],
    logs: list[dict[str, Any]],
    metrics: dict[str, dict[str, float | None]],
    window_seconds: float,
    metric_metadata: dict[str, dict[str, bool]] | None = None,
) -> tuple[dict[str, float | None], dict[str, bool], dict[str, str]]:
    node_spans = [span for span in spans if span["service"] == node]
    node_logs = [entry for entry in logs if entry["body"].get("service_name") == node or entry["stream"].get("service_name") == node]
    request_delta = metrics.get(node, {}).get("requests")
    error_delta = metrics.get(node, {}).get("errors")
    metric_info = (metric_metadata or {}).get(node, {})
    server_spans = [span for span in node_spans if span["kind"] == "SERVER"]
    server_statuses = [span["status_code"] for span in server_spans if span["status_code"] is not None]
    durations = [
        float(span["duration_ms"])
        for span in node_spans
        if span["kind"] == "SERVER" and span["duration_ms"] is not None
    ]
    if not durations:
        durations.extend(float(entry["body"]["duration_ms"]) for entry in node_logs if entry["body"].get("duration_ms") is not None)
    log_statuses = [entry["body"].get("status") for entry in node_logs if isinstance(entry["body"].get("status"), int)]
    log_errors = [status for status in log_statuses if status >= 400]
    trace_ids = {span["trace_id"] for span in node_spans if span["trace_id"]}
    if request_delta is not None and request_delta > 0:
        metric_error_rate = (error_delta / request_delta) if error_delta is not None else None
        if metric_error_rate is None and metric_info.get("request_observed") and not metric_info.get("error_series_present"):
            metric_error_rate = 0.0
    else:
        metric_error_rate = None
    provenance = {
        "request_rate": "prometheus_counter_delta" if request_delta is not None else "unavailable",
        "error_rate": "prometheus_error_counter_delta" if error_delta is not None else (
            "prometheus_error_counter_absence_with_observed_requests"
            if metric_error_rate is not None and metric_info.get("request_observed") and not metric_info.get("error_series_present")
            else "unavailable"
        ),
        "server_span_request_rate": "tempo_server_spans" if server_spans else "unavailable",
        "server_span_error_rate": "tempo_server_span_status_codes" if server_statuses else "unavailable",
        "latency_mean_ms": "tempo_server_spans" if durations else ("loki_application_logs" if node_logs else "unavailable"),
        "latency_p50_ms": "tempo_server_spans" if durations else "unavailable",
        "latency_p95_ms": "tempo_server_spans" if durations else "unavailable",
        "trace_count": "tempo_spans" if trace_ids else "unavailable",
        "span_count": "tempo_spans" if node_spans else "unavailable",
        "log_error_frequency": "loki_status_fields" if log_statuses else "unavailable",
    }
    features: dict[str, float | None] = {
        "request_rate": request_delta / window_seconds if request_delta is not None else None,
        "error_rate": metric_error_rate,
        "server_span_request_rate": len(server_spans) / window_seconds if server_spans else None,
        "server_span_error_rate": (sum(status >= 400 for status in server_statuses) / len(server_statuses)) if server_statuses else None,
        "latency_mean_ms": statistics.mean(durations) if durations else None,
        "latency_p50_ms": _percentile(durations, 0.50),
        "latency_p95_ms": _percentile(durations, 0.95),
        "trace_count": float(len(trace_ids)) if trace_ids else None,
        "span_count": float(len(node_spans)) if node_spans else None,
        "log_error_frequency": len(log_errors) / window_seconds if log_statuses else None,
    }
    masks = {name: value is not None for name, value in features.items()}
    return features, masks, provenance


def _edge_features(edge_records: list[dict[str, Any]], window_seconds: float) -> tuple[dict[str, float | None], dict[str, bool]]:
    durations = [record["duration_ms"] for record in edge_records if record["duration_ms"] is not None]
    statuses = [record["status_code"] for record in edge_records if record["status_code"] is not None]
    features: dict[str, float | None] = {
        "call_count": float(len(edge_records)) if edge_records else None,
        "latency_mean_ms": statistics.mean(durations) if durations else None,
        "failure_rate": (sum(status >= 400 for status in statuses) / len(statuses)) if statuses else None,
    }
    masks = {name: value is not None for name, value in features.items()}
    return features, masks


def build_snapshot(
    incident: dict[str, Any],
    spans: list[dict[str, Any]],
    all_nodes: set[str],
    start: float,
    end: float,
    baseline_nodes: dict[str, dict[str, float]] | None = None,
    baseline_edges: dict[str, dict[str, float]] | None = None,
    analysis_cutoff: float | None = None,
    phase_name: str | None = None,
) -> dict[str, Any]:
    phase_name = phase_name or _phase_for_window(incident, start, end)
    if phase_name is None:
        raise ValueError("graph windows must be fully contained within one phase")
    phase = next((item for item in incident["phases"] if item["name"] == phase_name), None)
    if phase is None or start < phase["start"] or end > phase["end"] or end <= start:
        raise ValueError(f"window is outside phase boundary: {phase_name}")
    phase_trace_items = [item for item in trace_items_from_raw(phase["tempo"])]
    phase_spans: list[dict[str, Any]] = []
    for trace_item in phase_trace_items:
        phase_spans.extend(iter_trace_spans(trace_item))
    # ``spans`` remains a supported low-level caller input. Restrict it to the
    # selected phase before applying the window so padded/raw data cannot leak
    # into the feature calculation when callers provide a scenario-wide list.
    if spans:
        phase_spans = [
            span
            for span in spans
            if span.get("start_seconds") is not None
            and phase["start"] <= span["start_seconds"] < phase["end"]
        ]
    window_spans = _spans_for_window(phase_spans, start, end)
    logs = _logs_for_window(incident, start, end, phase_name)
    # The causal boundary belongs to this snapshot, not merely to its
    # enclosing phase.  Callers may provide an earlier explicit cutoff, but a
    # later cutoff is always clamped to the half-open window end.
    if analysis_cutoff is None:
        analysis_cutoff = end
    else:
        analysis_cutoff = min(analysis_cutoff, end)
    analysis_cutoff = min(analysis_cutoff, phase["end"])
    metrics, resets, metric_metadata = _metric_deltas_with_metadata(
        incident,
        start,
        end,
        phase_name=phase_name,
        analysis_cutoff=analysis_cutoff,
    )
    _, edge_records = extract_trace_edges(phase_trace_items, start, end)
    grouped_edges: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in edge_records:
        grouped_edges.setdefault((record["source"], record["target"]), []).append(record)
    graph = nx.DiGraph()
    graph.add_nodes_from(sorted(all_nodes))
    graph.add_edges_from(grouped_edges)
    nodes = []
    for index, node in enumerate(sorted(graph.nodes)):
        features, masks, provenance = _node_features(node, window_spans, logs, metrics, end - start, metric_metadata)
        if baseline_nodes is not None:
            _add_baseline_relative(features, masks, baseline_nodes.get(node, {}))
        nodes.append({"id": node, "index": index, "features": features, "feature_mask": masks, "feature_provenance": provenance})
    node_index = {item["id"]: item["index"] for item in nodes}
    edges = []
    edge_index: list[list[int]] = []
    for source, target in sorted(graph.edges):
        features, masks = _edge_features(grouped_edges[(source, target)], end - start)
        if baseline_edges is not None:
            _add_baseline_relative(features, masks, baseline_edges.get(f"{source}->{target}", {}))
        edges.append({"source": source, "target": target, "source_index": node_index[source], "target_index": node_index[target], "features": features, "feature_mask": masks})
        edge_index.append([node_index[source], node_index[target]])
    return {
        "snapshot_id": f"{int(start * 1000)}-{int(end * 1000)}",
        "window_start_utc": datetime.fromtimestamp(start, timezone.utc).isoformat(),
        "window_end_utc": datetime.fromtimestamp(end, timezone.utc).isoformat(),
        "graph": {"nodes": nodes, "edges": edges, "edge_index": edge_index},
        "metadata": {
            "phase": phase_name,
            "analysis_cutoff_utc": datetime.fromtimestamp(analysis_cutoff, timezone.utc).isoformat(),
            "boundary_provenance": "offline_workflow_observation_artifacts",
            "phase_labels_are_ground_truth_only": True,
            "live_rca_phase_information": "not available; analysis_cutoff is the causal information boundary",
            "counter_resets": resets,
        },
    }


def _phase_windows(
    incident: dict[str, Any], window_seconds: float
) -> tuple[list[tuple[str, float, float]], dict[str, Any]]:
    phases = sorted(incident["phases"], key=lambda phase: phase["start"])
    windows: list[tuple[str, float, float]] = []
    phase_audit: list[dict[str, Any]] = []
    transition_audit: list[dict[str, Any]] = []
    previous_end: float | None = None
    previous_name: str | None = None
    for phase in phases:
        name = str(phase["name"])
        start = float(phase["start"])
        end = float(phase["end"])
        if end <= start:
            raise ValueError(f"phase has non-positive duration: {name}")
        if previous_end is not None:
            if start < previous_end:
                raise ValueError(f"phases overlap: {name}")
            if start > previous_end:
                transition_audit.append(
                    {
                        "from_phase": previous_name,
                        "to_phase": name,
                        "start_utc": datetime.fromtimestamp(previous_end, timezone.utc).isoformat(),
                        "end_utc": datetime.fromtimestamp(start, timezone.utc).isoformat(),
                        "duration_seconds": start - previous_end,
                        "status": "skipped_transition_interval",
                    }
                )
        duration = end - start
        full_count = int(math.floor((duration + 1e-9) / window_seconds))
        full_end = start + full_count * window_seconds
        for index in range(full_count):
            window_start = start + index * window_seconds
            windows.append((name, window_start, window_start + window_seconds))
        residual = max(0.0, end - full_end)
        phase_audit.append(
            {
                "phase": name,
                "start_utc": datetime.fromtimestamp(start, timezone.utc).isoformat(),
                "end_utc": datetime.fromtimestamp(end, timezone.utc).isoformat(),
                "duration_seconds": duration,
                "full_window_count": full_count,
                "residual_seconds": residual,
                "residual_interval": (
                    {
                        "start_utc": datetime.fromtimestamp(full_end, timezone.utc).isoformat(),
                        "end_utc": datetime.fromtimestamp(end, timezone.utc).isoformat(),
                    }
                    if residual > 0
                    else None
                ),
                "residual_status": "skipped_incomplete_window" if residual > 0 else "none",
            }
        )
        previous_end = end
        previous_name = name
    audit = {
        "window_policy": "full_windows_contained_independently_within_each_phase",
        "window_seconds": window_seconds,
        "phases": phase_audit,
        "transition_intervals": transition_audit,
        "snapshot_count": len(windows),
        "phase_none_snapshot_count": 0,
        "incomplete_windows_skipped": sum(item["residual_status"] != "none" for item in phase_audit),
    }
    return windows, audit


def _build_snapshots_with_audit(
    incident: dict[str, Any], window_seconds: float = 10.0
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    phase_windows, window_audit = _phase_windows(incident, window_seconds)
    spans = _all_spans(incident)
    all_nodes = _all_nodes(incident, spans)
    windows = [
        build_snapshot(incident, spans, all_nodes, start, end, phase_name=phase_name)
        for phase_name, start, end in phase_windows
    ]
    # Baseline summaries are updated only after a snapshot is emitted. This
    # prevents a baseline snapshot from observing later baseline windows.
    baseline_node_values: dict[str, dict[str, list[float]]] = {}
    baseline_edge_values: dict[str, dict[str, list[float]]] = {}
    for snapshot in windows:
        baseline_nodes = {
            node: {name: statistics.median(values) for name, values in fields.items()}
            for node, fields in baseline_node_values.items()
        }
        baseline_edges = {
            edge: {name: statistics.median(values) for name, values in fields.items()}
            for edge, fields in baseline_edge_values.items()
        }
        for node in snapshot["graph"]["nodes"]:
            _add_baseline_relative(node["features"], node["feature_mask"], baseline_nodes.get(node["id"], {}))
        for edge in snapshot["graph"]["edges"]:
            _add_baseline_relative(edge["features"], edge["feature_mask"], baseline_edges.get(f"{edge['source']}->{edge['target']}", {}))
        if snapshot["metadata"].get("phase") == "baseline":
            for node in snapshot["graph"]["nodes"]:
                for name, value in node["features"].items():
                    if not name.startswith("baseline_") and node["feature_mask"].get(name) and value is not None:
                        baseline_node_values.setdefault(node["id"], {}).setdefault(name, []).append(float(value))
            for edge in snapshot["graph"]["edges"]:
                key = f"{edge['source']}->{edge['target']}"
                for name, value in edge["features"].items():
                    if not name.startswith("baseline_") and edge["feature_mask"].get(name) and value is not None:
                        baseline_edge_values.setdefault(key, {}).setdefault(name, []).append(float(value))
    return windows, window_audit


def build_snapshots(incident: dict[str, Any], window_seconds: float = 10.0) -> list[dict[str, Any]]:
    """Build only full, phase-contained windows; residuals are audited and skipped."""
    snapshots, _ = _build_snapshots_with_audit(incident, window_seconds)
    return snapshots


def feature_schema() -> dict[str, Any]:
    return {
        "schema_version": GRAPH_DATASET_SCHEMA_VERSION,
        "compatible_campaign_schema_versions": ["1.7", "1.7.2", "1.7.3"],
        "node_features": list(NODE_FEATURES),
        "edge_features": list(EDGE_FEATURES),
        "derived_baseline_features": "baseline_delta_<feature> and baseline_ratio_<feature>",
        "feature_provenance_field": "graph.nodes[].feature_provenance",
        "provenance_values": {
            "prometheus_counter_delta": "aligned Prometheus counter difference",
            "prometheus_error_counter_absence_with_observed_requests": "explicit zero only when request counter is observed and no error series exists",
            "tempo_server_spans": "derived from observed SERVER spans, separate from Prometheus features",
            "tempo_server_span_status_codes": "SERVER-span status-based error rate",
            "loki_status_fields": "derived from observed structured log status fields",
            "unavailable": "not measured; feature value is null and mask is false",
        },
        "mask_field": "feature_mask",
        "categorical_or_label_fields_excluded": ["phase", "target_service", "fault_type", "severity", "run_id", "scenario_id", "ground_truth_metadata"],
        "graph_window_policy": "full 20-second windows are constructed independently inside actual phase boundaries; residuals and transition gaps are audited and skipped",
    }


def labels_for_incident(incident: dict[str, Any], snapshots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    manifest = incident["manifest"]
    ground_truth = manifest.get("ground_truth", {})
    activation = manifest.get("execution", {}).get("fault_activated_at_utc")
    cleared = manifest.get("execution", {}).get("fault_cleared_at_utc")
    activation_seconds = parse_utc(activation).timestamp() if activation else None
    cleared_seconds = parse_utc(cleared).timestamp() if cleared else None
    labels = []
    for snapshot in snapshots:
        start = parse_utc(snapshot["window_start_utc"]).timestamp()
        end = parse_utc(snapshot["window_end_utc"]).timestamp()
        active = activation_seconds is not None and cleared_seconds is not None and start < cleared_seconds and end > activation_seconds
        labels.append(
            {
                "snapshot_id": snapshot["snapshot_id"],
                "fault_active": active,
                "target_service": ground_truth.get("target_service"),
                "fault_type": ground_truth.get("fault_type"),
                "severity": ground_truth.get("severity"),
            }
        )
    return labels


def build_incident_dataset(incident_dir: Path, output_dir: Path, window_seconds: float = 10.0) -> dict[str, Any]:
    incident = load_incident(incident_dir)
    audit = audit_incident(incident)
    snapshots, window_audit = _build_snapshots_with_audit(incident, window_seconds)
    labels = labels_for_incident(incident, snapshots)
    snapshot_dir = output_dir / "snapshots"
    label_dir = output_dir / "labels"
    quality_dir = output_dir / "quality"
    for directory in (snapshot_dir, label_dir, quality_dir):
        directory.mkdir(parents=True, exist_ok=True)
    for snapshot in snapshots:
        (snapshot_dir / f"{snapshot['snapshot_id']}.json").write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (label_dir / "supervised_labels.json").write_text(json.dumps({"schema_version": GRAPH_DATASET_SCHEMA_VERSION, "labels": labels}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    audit["graph_window_audit"] = window_audit
    (quality_dir / "data_quality.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "feature_schema.json").write_text(json.dumps(feature_schema(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {"schema_version": GRAPH_DATASET_SCHEMA_VERSION, "scenario_id": incident_dir.name, "snapshot_count": len(snapshots), "window_seconds": window_seconds, "quality_status": audit["status"], "phase_boundary_provenance": "offline_workflow_observation_artifacts", "ground_truth_separate_from_features": True, "graph_window_audit": window_audit}
    (output_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"manifest": manifest, "quality": audit, "snapshots": snapshots, "labels": labels}
