"""Bounded live telemetry collection and operational RCA orchestration.

The collector uses the repository's existing Prometheus, Loki and Tempo query
helpers, then passes only causally bounded in-memory graph windows to the
label-free RCA engine. It never reads ground-truth scenario metadata.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from ..ml.contracts import MLGraphSnapshot, NodeFeatures
from ..ml.evaluation import HORIZONS_SECONDS
from ..ml.graph_loader import load_graph_snapshot
from ..ml.inventory import SERVICES
from ..ml.normalization import NormalizationStats
from .adapters import OperationalInputAdapter
from .contracts import IncidentInferenceInput, InferenceContractError, InferenceResult
from .engine import OperationalRCAEngine
from .explainability import ExplanationConfig, InferenceExplanation


class LiveRCAError(InferenceContractError):
    """Raised when live telemetry cannot satisfy the operational contract."""


def _default_client_factory(**kwargs: Any) -> Any:
    try:
        import httpx
    except ImportError as exc:
        raise LiveRCAError("HTTPX is required only when live telemetry collection is invoked") from exc
    return httpx.Client(**kwargs)


@dataclass(frozen=True)
class LiveRCAConfig:
    prometheus_url: str = "http://127.0.0.1:9090"
    tempo_url: str = "http://127.0.0.1:3200"
    loki_url: str = "http://127.0.0.1:3100"
    request_timeout_seconds: float = 5.0
    ingestion_wait_seconds: float = 30.0
    poll_interval_seconds: float = 2.0
    max_collection_attempts: int = 3
    prometheus_step_seconds: int = 5
    query_padding_seconds: float = 15.0
    baseline_window_count: int = 3
    loki_limit: int = 500
    loki_page_seconds: float = 20.0
    max_loki_pages: int = 32
    max_trace_ids: int = 1000
    max_correlation_ids: int = 200
    tempo_batch_size: int = 100

    def __post_init__(self) -> None:
        if self.request_timeout_seconds <= 0:
            raise LiveRCAError("request timeout must be positive")
        if self.ingestion_wait_seconds < 0 or self.poll_interval_seconds <= 0:
            raise LiveRCAError("ingestion wait and poll interval are invalid")
        if self.max_collection_attempts < 1 or self.prometheus_step_seconds < 1:
            raise LiveRCAError("collection attempts and Prometheus step must be positive")
        if self.query_padding_seconds < 0 or not 0 <= self.baseline_window_count <= 3:
            raise LiveRCAError("query padding or baseline window count is invalid")
        if self.loki_limit < 1 or self.loki_page_seconds <= 0 or self.max_loki_pages < 1:
            raise LiveRCAError("Loki pagination limits must be positive")
        if self.max_trace_ids < 1 or self.max_correlation_ids < 1 or self.tempo_batch_size < 1:
            raise LiveRCAError("telemetry query limits must be positive")


@dataclass(frozen=True)
class LiveTelemetryCollection:
    incident_trigger_utc: datetime
    horizon_seconds: int
    query_start_utc: datetime
    query_end_utc: datetime
    raw: dict[str, Any]
    quality: dict[str, Any]
    attempts: tuple[dict[str, Any], ...]
    modality_latency_seconds: dict[str, float]
    collection_latency_seconds: float
    observed_correlation_ids: tuple[str, ...]
    observed_trace_ids: tuple[str, ...]

    def to_dict(self, *, include_raw: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": "3.3-1",
            "incident_trigger_utc": self.incident_trigger_utc.isoformat(),
            "horizon_seconds": self.horizon_seconds,
            "query_start_utc": self.query_start_utc.isoformat(),
            "query_end_utc": self.query_end_utc.isoformat(),
            "query_padding_is_collection_only": True,
            "quality": self.quality,
            "attempts": list(self.attempts),
            "modality_latency_seconds": self.modality_latency_seconds,
            "collection_latency_seconds": self.collection_latency_seconds,
            "observed_correlation_ids": list(self.observed_correlation_ids),
            "observed_trace_ids": list(self.observed_trace_ids),
        }
        if include_raw:
            payload["raw"] = self.raw
        return payload


def _utc(value: datetime | str) -> datetime:
    if isinstance(value, str):
        # Keep the collector's HTTP/query dependencies lazy, while using the
        # repository's canonical UTC parser for operational string inputs.
        from ..graph.telemetry import parse_utc

        value = parse_utc(value)
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise LiveRCAError("incident trigger must be timezone-aware UTC")
    return value.astimezone(timezone.utc)


def _span_count(raw: dict[str, Any]) -> int:
    from ..graph.telemetry import iter_trace_spans

    return sum(1 for item in raw.get("traces", []) for _ in iter_trace_spans(item))


def _loki_entries(raw: dict[str, Any]) -> list[dict[str, Any]]:
    from scripts.dataset_collection import log_entries

    entries = log_entries(raw)
    unique: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for entry in entries:
        body = entry.get("body")
        key = (
            str(entry.get("timestamp")),
            json.dumps(body, sort_keys=True, separators=(",", ":"), default=str),
            json.dumps(entry.get("stream", {}), sort_keys=True, separators=(",", ":"), default=str),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(entry)
    return unique


def _correlations(raw: dict[str, Any]) -> tuple[str, ...]:
    values: set[str] = set()
    for entry in _loki_entries(raw):
        body = entry.get("body")
        if isinstance(body, dict) and body.get("correlation_id"):
            values.add(str(body["correlation_id"]))
    return tuple(sorted(values))


def _trace_ids_from_logs(raw: dict[str, Any]) -> tuple[str, ...]:
    from scripts.dataset_collection import trace_ids_from_logs

    return tuple(trace_ids_from_logs(_loki_entries(raw)))


def _merge_tempo(*payloads: dict[str, Any], max_trace_ids: int) -> dict[str, Any]:
    from scripts.dataset_collection import deduplicate_tempo_traces

    all_traces = deduplicate_tempo_traces([
        item for payload in payloads for item in payload.get("traces", [])
    ])
    selected = all_traces[:max_trace_ids]
    return {
        "search_response": next((payload.get("search_response") for payload in payloads if payload.get("search_response")), None),
        "search_responses": [item for payload in payloads for item in payload.get("search_responses", [])],
        "requested_correlation_ids": [item for payload in payloads for item in payload.get("requested_correlation_ids", [])],
        "failed_correlation_ids": [item for payload in payloads for item in payload.get("failed_correlation_ids", [])],
        "traces": selected,
        "requested_trace_count": len(all_traces),
        "selected_trace_count": len(selected),
        "collected_trace_count": len(selected),
        "truncated": (
            len(all_traces) > len(selected)
            or any(payload.get("truncated") for payload in payloads)
            or any(payload.get("correlation_query_truncated") for payload in payloads)
        ),
        "truncated_trace_ids": [item.get("trace_id") for item in all_traces[max_trace_ids:]],
        "failed_trace_ids": [item for payload in payloads for item in payload.get("failed_trace_ids", [])],
        "tempo_batch_size": max((payload.get("tempo_batch_size", 0) for payload in payloads), default=0),
        "tempo_batch_count": sum(payload.get("tempo_batch_count", 0) for payload in payloads),
        "correlation_query_truncated": any(payload.get("correlation_query_truncated", False) for payload in payloads),
        "truncated_correlation_ids": [
            item for payload in payloads for item in payload.get("truncated_correlation_ids", [])
        ],
        "independent_discovery": True,
    }


def _quality(prometheus: dict[str, Any] | None, loki: dict[str, Any] | None, tempo: dict[str, Any] | None, errors: list[str]) -> dict[str, Any]:
    metric_series = (prometheus or {}).get("data", {}).get("result", [])
    metric_samples = sum(len(series.get("values", [])) for series in metric_series if isinstance(series, dict))
    log_count = len(_loki_entries(loki or {}))
    span_count = _span_count(tempo or {})
    missing = [name for name, present in (("prometheus", metric_samples > 0), ("loki", log_count > 0), ("tempo", span_count > 0)) if not present]
    truncated = [
        name for name, payload in (("loki", loki or {}), ("tempo", tempo or {}))
        if bool(payload.get("truncated"))
    ]
    return {
        "status": "complete" if not errors and not missing and not truncated else "partial",
        "errors": list(errors),
        "missing_modalities": missing,
        "truncated_modalities": truncated,
        "prometheus_sample_count": metric_samples,
        "loki_log_count": log_count,
        "tempo_span_count": span_count,
        "tempo_trace_count": len((tempo or {}).get("traces", [])),
        "tempo_truncated": bool((tempo or {}).get("truncated")),
        "tempo_correlation_query_truncated": bool((tempo or {}).get("correlation_query_truncated")),
        "tempo_truncated_correlation_ids": list((tempo or {}).get("truncated_correlation_ids", [])),
        "actionable_rca": not errors and not missing and not truncated,
        "bounded": True,
    }


class LiveTelemetryCollector:
    """Query the three local telemetry APIs with bounded polling."""

    def __init__(self, config: LiveRCAConfig | None = None, *, client_factory: Callable[..., Any] | None = None) -> None:
        self.config = config or LiveRCAConfig()
        self.client_factory = client_factory or _default_client_factory

    def collect(self, incident_trigger_utc: datetime | str, horizon_seconds: int) -> LiveTelemetryCollection:
        trigger = _utc(incident_trigger_utc)
        if horizon_seconds not in HORIZONS_SECONDS:
            raise LiveRCAError(f"unsupported observation horizon: {horizon_seconds}")
        analytical_end = trigger + timedelta(seconds=horizon_seconds)
        query_start = trigger - timedelta(seconds=20 * self.config.baseline_window_count)
        query_end = analytical_end
        query_start_padded = query_start - timedelta(seconds=self.config.query_padding_seconds)
        query_end_padded = query_end + timedelta(seconds=self.config.query_padding_seconds)
        query_start_text = query_start_padded.isoformat()
        query_end_text = query_end_padded.isoformat()
        started = time.perf_counter()
        deadline = started + self.config.ingestion_wait_seconds
        raw: dict[str, Any] = {"prometheus": None, "loki": None, "tempo": None}
        attempts: list[dict[str, Any]] = []
        modality_latency = {"prometheus": 0.0, "loki": 0.0, "tempo": 0.0}
        errors: list[str] = []
        with self.client_factory(timeout=self.config.request_timeout_seconds) as client:
            for attempt_number in range(1, self.config.max_collection_attempts + 1):
                attempt_errors: list[str] = []
                for name, query in (
                    ("prometheus", lambda: self._prometheus(client, query_start_text, query_end_text)),
                    ("loki", lambda: self._loki(client, query_start_text, query_end_text)),
                ):
                    item_started = time.perf_counter()
                    try:
                        raw[name] = query()
                    except Exception as exc:
                        attempt_errors.append(f"{name}: {type(exc).__name__}: {exc}")
                    modality_latency[name] += time.perf_counter() - item_started
                tempo_started = time.perf_counter()
                try:
                    correlation_ids = list(_correlations(raw["loki"] or {}))
                    log_trace_ids = _trace_ids_from_logs(raw["loki"] or {})
                    from scripts.dataset_collection import tempo_query

                    tempo_payload = tempo_query(
                        client,
                        query_start_text,
                        query_end_text,
                        list(log_trace_ids),
                        self.config.tempo_url,
                        limit=self.config.max_trace_ids,
                        batch_size=self.config.tempo_batch_size,
                        correlation_ids=correlation_ids[: self.config.max_correlation_ids],
                    )
                    tempo_payload["correlation_query_truncated"] = len(correlation_ids) > self.config.max_correlation_ids
                    tempo_payload["truncated_correlation_ids"] = correlation_ids[self.config.max_correlation_ids :]
                    raw["tempo"] = _merge_tempo(tempo_payload, max_trace_ids=self.config.max_trace_ids)
                except Exception as exc:
                    attempt_errors.append(f"tempo: {type(exc).__name__}: {exc}")
                modality_latency["tempo"] += time.perf_counter() - tempo_started
                current_quality = _quality(raw["prometheus"], raw["loki"], raw["tempo"], attempt_errors)
                attempts.append({"attempt": attempt_number, "collected_at_utc": datetime.now(timezone.utc).isoformat(), **current_quality})
                errors = attempt_errors
                if current_quality["status"] == "complete" or time.monotonic() >= deadline or attempt_number >= self.config.max_collection_attempts:
                    break
                time.sleep(min(self.config.poll_interval_seconds, max(0.0, deadline - time.monotonic())))
        quality = _quality(raw["prometheus"], raw["loki"], raw["tempo"], errors)
        quality.update({
            "query_window_start_utc": query_start.isoformat(),
            "query_window_end_utc": query_end.isoformat(),
            "query_padding_before_seconds": self.config.query_padding_seconds,
            "query_padding_after_seconds": self.config.query_padding_seconds,
            "analytical_window_start_utc": trigger.isoformat(),
            "analytical_window_end_utc": analytical_end.isoformat(),
            "attempt_count": len(attempts),
            "max_collection_attempts": self.config.max_collection_attempts,
            "ingestion_deadline_seconds": self.config.ingestion_wait_seconds,
            "baseline_window_count": self.config.baseline_window_count,
            "query_limits": {
                "prometheus_step_seconds": self.config.prometheus_step_seconds,
                "loki_limit": self.config.loki_limit,
                "loki_page_seconds": self.config.loki_page_seconds,
                "max_loki_pages": self.config.max_loki_pages,
                "max_trace_ids": self.config.max_trace_ids,
                "max_correlation_ids": self.config.max_correlation_ids,
                "tempo_batch_size": self.config.tempo_batch_size,
            },
        })
        return LiveTelemetryCollection(
            trigger, horizon_seconds, query_start, query_end,
            raw, quality, tuple(attempts), modality_latency,
            time.perf_counter() - started, _correlations(raw["loki"] or {}), _trace_ids_from_logs(raw["loki"] or {}),
        )

    def _prometheus(self, client: Any, start: str, end: str) -> dict[str, Any]:
        from scripts.dataset_collection import prometheus_query

        return prometheus_query(client, start, end, self.config.prometheus_url, self.config.prometheus_step_seconds)

    def _loki(self, client: Any, start: str, end: str) -> dict[str, Any]:
        from scripts.dataset_collection import loki_window_query

        current = _utc(start)
        finish = _utc(end)
        pages: list[dict[str, Any]] = []
        while current < finish and len(pages) < self.config.max_loki_pages:
            page_end = min(current + timedelta(seconds=self.config.loki_page_seconds), finish)
            pages.append(
                loki_window_query(
                    client,
                    current.isoformat(),
                    page_end.isoformat(),
                    self.config.loki_url,
                    self.config.loki_limit,
                )
            )
            current = page_end
        payload = {
            "queries": [query for page in pages for query in page.get("queries", [])],
            "truncated": any(bool(page.get("truncated")) for page in pages) or current < finish,
            "truncated_correlation_ids": [],
            "returned_entry_count": sum(int(page.get("returned_entry_count", 0)) for page in pages),
            "query_limit": self.config.loki_limit,
            "query_mode": "bounded_paged_service_stream_discovery",
            "page_count": len(pages),
            "page_seconds": self.config.loki_page_seconds,
        }
        return payload


def _observed_graph_snapshot(snapshot: dict[str, Any]) -> MLGraphSnapshot:
    # ``feature_schema`` lives with graph construction, not in the ML
    # contracts.  Import it here so live RCA uses the canonical schema without
    # making the RCA package import the optional graph dependencies eagerly.
    from ..graph.dataset import feature_schema

    graph = load_graph_snapshot(snapshot, feature_schema=feature_schema())
    edge_nodes = {index for edge in graph.edges for index in (edge.source_index, edge.target_index)}
    nodes = tuple(
        NodeFeatures(node.service, node.index, node.values, node.masks, bool(any(node.masks) or node.index in edge_nodes))
        for node in graph.nodes
    )
    return MLGraphSnapshot(graph.snapshot_id, graph.timestamps, nodes, graph.edges)


def build_live_input(
    collection: LiveTelemetryCollection,
    normalizer: NormalizationStats,
    *,
    incident_id: str,
) -> tuple[IncidentInferenceInput, dict[str, Any], tuple[dict[str, Any], ...]]:
    """Build seven-node causal windows from raw telemetry without labels."""
    trigger = collection.incident_trigger_utc
    analytical_end = trigger + timedelta(seconds=collection.horizon_seconds)
    from ..graph.dataset import _add_baseline_relative, build_snapshot
    from ..graph.telemetry import iter_trace_spans, trace_items_from_raw

    telemetry = {
        "tempo": collection.raw.get("tempo") or {},
        "loki": collection.raw.get("loki") or {},
        "prometheus": collection.raw.get("prometheus") or {},
    }
    phases: list[dict[str, Any]] = []
    if collection.query_start_utc < trigger:
        phases.append({
            "name": "baseline",
            "start": collection.query_start_utc.timestamp(),
            "end": trigger.timestamp(),
            **telemetry,
        })
    phases.append({
        "name": "incident",
        "start": trigger.timestamp(),
        "end": analytical_end.timestamp(),
        **telemetry,
    })
    incident = {"phases": phases, "manifest": {}}
    from ..graph.dataset import _phase_windows

    spans = [span for item in trace_items_from_raw(collection.raw.get("tempo") or {}) for span in iter_trace_spans(item)]
    snapshots: list[dict[str, Any]] = []
    baseline_nodes: dict[str, dict[str, list[float]]] = {}
    baseline_edges: dict[str, dict[str, list[float]]] = {}
    phase_windows, audit = _phase_windows(incident, 20.0)
    for phase_name, start, end in phase_windows:
        snapshot = build_snapshot(incident, spans, set(SERVICES), start, end, phase_name=phase_name)
        current_nodes = {service: {name: sorted(values)[len(values) // 2] for name, values in fields.items()} for service, fields in baseline_nodes.items()}
        current_edges = {edge: {name: sorted(values)[len(values) // 2] for name, values in fields.items()} for edge, fields in baseline_edges.items()}
        for node in snapshot["graph"]["nodes"]:
            _add_baseline_relative(node["features"], node["feature_mask"], current_nodes.get(node["id"], {}))
        for edge in snapshot["graph"]["edges"]:
            _add_baseline_relative(edge["features"], edge["feature_mask"], current_edges.get(f"{edge['source']}->{edge['target']}", {}))
        if phase_name == "baseline":
            for node in snapshot["graph"]["nodes"]:
                for name, value in node["features"].items():
                    if not name.startswith("baseline_") and node["feature_mask"].get(name) and value is not None:
                        baseline_nodes.setdefault(node["id"], {}).setdefault(name, []).append(float(value))
            for edge in snapshot["graph"]["edges"]:
                key = f"{edge['source']}->{edge['target']}"
                for name, value in edge["features"].items():
                    if not name.startswith("baseline_") and edge["feature_mask"].get(name) and value is not None:
                        baseline_edges.setdefault(key, {}).setdefault(name, []).append(float(value))
        snapshots.append(snapshot)
    if not snapshots:
        raise LiveRCAError("live telemetry did not produce any complete 20-second graph windows")
    graph_snapshots = tuple(_observed_graph_snapshot(snapshot) for snapshot in snapshots)
    input_data = OperationalInputAdapter.from_snapshots(
        incident_id=incident_id,
        incident_trigger_utc=trigger,
        horizon_seconds=collection.horizon_seconds,
        snapshots=graph_snapshots,
        normalizer=normalizer,
    )
    audit["collection_query_padding_excluded_from_features"] = True
    audit["analytical_cutoff_utc"] = collection.query_end_utc.isoformat()
    return input_data, audit, tuple(snapshots)


@dataclass(frozen=True)
class LiveRCAResult:
    inference_result: InferenceResult
    explanation: InferenceExplanation | None
    collection: LiveTelemetryCollection
    graph_window_audit: dict[str, Any]
    observed_workflow_evidence: tuple[dict[str, Any], ...]
    observed_dependency_evidence: tuple[dict[str, Any], ...]
    inference_latency_seconds: float
    graph_snapshots: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "3.3-1",
            "inference_result": self.inference_result.to_dict(),
            "explanation": self.explanation.to_dict() if self.explanation else None,
            "live_collection": self.collection.to_dict(),
            "graph_window_audit": self.graph_window_audit,
            "observed_workflow_evidence": list(self.observed_workflow_evidence),
            "observed_dependency_evidence": list(self.observed_dependency_evidence),
            "inference_latency_seconds": self.inference_latency_seconds,
        }

    def save(self, path: Path | str, *, graph_snapshots: tuple[dict[str, Any], ...] | None = None) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        graph_snapshots = self.graph_snapshots if graph_snapshots is None else graph_snapshots
        if graph_snapshots:
            graph_dir = destination.parent / f"{destination.stem}-graph-snapshots"
            graph_dir.mkdir(parents=True, exist_ok=True)
            for snapshot in graph_snapshots:
                (graph_dir / f"{snapshot['snapshot_id']}.json").write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class LiveRCAService:
    """Connect bounded live collection to one explicitly selected frozen model."""

    def __init__(
        self,
        inference_engine: OperationalRCAEngine,
        normalizer: NormalizationStats,
        collector: LiveTelemetryCollector | None = None,
    ) -> None:
        self.inference_engine = inference_engine
        self.normalizer = normalizer
        self.collector = collector or LiveTelemetryCollector()

    def infer(
        self,
        *,
        incident_id: str,
        incident_trigger_utc: datetime | str,
        horizon_seconds: int,
        explain: bool = True,
        explanation_config: ExplanationConfig | None = None,
    ) -> LiveRCAResult:
        collection = self.collector.collect(incident_trigger_utc, horizon_seconds)
        input_data, graph_audit, graph_snapshots = build_live_input(collection, self.normalizer, incident_id=incident_id)
        started = time.perf_counter()
        inference = self.inference_engine.infer(input_data)
        collection_quality = collection.quality
        telemetry_status = collection_quality.get("status", "partial")
        if telemetry_status != "complete":
            coverage = inference.telemetry_coverage
            inference = replace(
                inference,
                telemetry_coverage=replace(
                    coverage,
                    telemetry_quality_status="partial",
                    telemetry_missing_modalities=tuple(collection_quality.get("missing_modalities", ())),
                    telemetry_errors=tuple(collection_quality.get("errors", ())),
                ),
            )
        inference_latency = time.perf_counter() - started
        explanation = self.inference_engine.explain(input_data, inference, config=explanation_config) if explain else None
        workflow_evidence = tuple(
            {
                "correlation_id": entry.get("body", {}).get("correlation_id"),
                "service_name": entry.get("body", {}).get("service_name") or entry.get("stream", {}).get("service_name"),
                "operation": entry.get("body", {}).get("operation"),
                "status": entry.get("body", {}).get("status"),
                # Preserve the measured gateway request duration from the
                # structured application log.  Impact assessment must not
                # reconstruct this from collection timing or scenario labels.
                "duration_ms": entry.get("body", {}).get("duration_ms"),
                "trace_id": entry.get("body", {}).get("trace_id"),
                "timestamp": entry.get("body", {}).get("timestamp_utc") or entry.get("timestamp"),
            }
            for entry in _loki_entries(collection.raw.get("loki") or {})
            if isinstance(entry.get("body"), dict) and entry.get("body", {}).get("correlation_id")
        )
        dependency_evidence = tuple(
            edge for snapshot in graph_snapshots for edge in snapshot["graph"]["edges"]
        )
        return LiveRCAResult(
            inference, explanation, collection, graph_audit, workflow_evidence,
            dependency_evidence, inference_latency, graph_snapshots,
        )
