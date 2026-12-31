"""Workflow-aware impact and blast-radius assessment for live RCA results.

This module consumes saved, label-free live RCA evidence.  Dependency paths are
derived only from observed caller-to-callee edges.  Scenario observations are
accepted separately for validation reporting and never participate in the
impact calculation.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..ml.inventory import SERVICES


WORKFLOWS = (
    "patient-registration",
    "laboratory-request",
    "pharmacy-request",
    "billing",
)
DEFAULT_CRITICALITY_WEIGHTS = {workflow: 1.0 for workflow in WORKFLOWS}
_ERROR_STATUS = 400


class ImpactAssessmentError(ValueError):
    """Raised when live RCA evidence cannot satisfy the impact contract."""


def _timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _status(value: Any) -> int | None:
    number = _number(value)
    return int(number) if number is not None and number.is_integer() else None


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return ordered[index]


def _workflow_from_operation(operation: Any) -> str | None:
    text = str(operation or "")
    for workflow in WORKFLOWS:
        if f"/workflows/{workflow}" in text:
            return workflow
    return None


def _bounded_ratio(value: float) -> float:
    return min(1.0, max(0.0, value))


def parse_criticality_weights(value: str | Mapping[str, float] | None) -> dict[str, float]:
    """Parse equal-by-default synthetic workflow weights."""

    if value is None:
        return dict(DEFAULT_CRITICALITY_WEIGHTS)
    if isinstance(value, str):
        weights: dict[str, float] = {}
        for item in value.split(","):
            name, separator, raw_weight = item.partition("=")
            if not separator or name not in WORKFLOWS:
                raise ImpactAssessmentError(f"invalid workflow criticality item: {item}")
            weights[name] = float(raw_weight)
    else:
        weights = {str(name): float(weight) for name, weight in value.items()}
    if set(weights) != set(WORKFLOWS) or any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ImpactAssessmentError("criticality weights must contain exactly the four workflows and be non-negative")
    if sum(weights.values()) <= 0:
        raise ImpactAssessmentError("at least one criticality weight must be positive")
    return weights


@dataclass(frozen=True)
class WorkflowImpact:
    workflow: str
    criticality_weight: float
    status: str
    baseline_request_count: int
    incident_request_count: int
    incident_success_count: int
    incident_error_count: int
    incident_unknown_status_count: int
    baseline_error_rate: float | None
    incident_error_rate: float | None
    error_rate_deviation: float | None
    baseline_mean_latency_ms: float | None
    incident_mean_latency_ms: float | None
    incident_p95_latency_ms: float | None
    latency_deviation_ms: float | None
    latency_relative_deviation: float | None
    impact_priority_score: float | None
    score_interpretation: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "workflow": self.workflow,
            "criticality_weight": self.criticality_weight,
            "status": self.status,
            "baseline_request_count": self.baseline_request_count,
            "incident_request_count": self.incident_request_count,
            "incident_success_count": self.incident_success_count,
            "incident_error_count": self.incident_error_count,
            "incident_unknown_status_count": self.incident_unknown_status_count,
            "baseline_error_rate": self.baseline_error_rate,
            "incident_error_rate": self.incident_error_rate,
            "error_rate_deviation": self.error_rate_deviation,
            "baseline_mean_latency_ms": self.baseline_mean_latency_ms,
            "incident_mean_latency_ms": self.incident_mean_latency_ms,
            "incident_p95_latency_ms": self.incident_p95_latency_ms,
            "latency_deviation_ms": self.latency_deviation_ms,
            "latency_relative_deviation": self.latency_relative_deviation,
            "impact_priority_score": self.impact_priority_score,
            "score_interpretation": self.score_interpretation,
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class DependencyPath:
    dependent_service: str
    candidate_service: str
    path: tuple[str, ...]
    observed_edge_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "dependent_service": self.dependent_service,
            "candidate_service": self.candidate_service,
            "path": list(self.path),
            "observed_edge_count": self.observed_edge_count,
            "interpretation": "observed caller-to-callee path; downstream impact is inferred, not measured",
        }


@dataclass(frozen=True)
class BlastRadiusAssessment:
    candidate_service: str
    candidate_rank: int
    candidate_score: float
    measured_failed_services: tuple[str, ...]
    inferred_affected_services: tuple[str, ...]
    observed_edges: tuple[dict[str, Any], ...]
    supporting_paths: tuple[DependencyPath, ...]
    status: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_service": self.candidate_service,
            "candidate_rank": self.candidate_rank,
            "candidate_score": self.candidate_score,
            "measured_failed_services": list(self.measured_failed_services),
            "inferred_affected_services": list(self.inferred_affected_services),
            "observed_edges": list(self.observed_edges),
            "supporting_paths": [path.to_dict() for path in self.supporting_paths],
            "status": self.status,
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class ImpactReport:
    schema_version: str
    incident_id: str
    analytical_cutoff_utc: str
    model_id: str
    candidate_service: str
    quality_status: str
    actionable_rca: bool
    criticality_weights: dict[str, float]
    workflows: tuple[WorkflowImpact, ...]
    blast_radius: BlastRadiusAssessment
    measured_service_failures: tuple[dict[str, Any], ...]
    limitations: tuple[str, ...]
    validation_comparison: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "incident_id": self.incident_id,
            "analytical_cutoff_utc": self.analytical_cutoff_utc,
            "model_id": self.model_id,
            "candidate_service": self.candidate_service,
            "quality_status": self.quality_status,
            "actionable_rca": self.actionable_rca,
            "criticality_weights": dict(self.criticality_weights),
            "workflows": [workflow.to_dict() for workflow in self.workflows],
            "blast_radius": self.blast_radius.to_dict(),
            "measured_service_failures": list(self.measured_service_failures),
            "limitations": list(self.limitations),
            "validation_comparison": self.validation_comparison,
            "score_method": {
                "formula": "weight * (0.7 * incident_error_rate + 0.3 * positive_relative_latency_deviation)",
                "missing_components": "omit unavailable components and renormalize available component weights",
                "rationale": "request failures dominate priority; positive latency degradation contributes secondary evidence",
                "weights_are_synthetic": True,
            },
        }

    def save(self, path: Path | str) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _evidence_entries(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for item in payload.get("observed_workflow_evidence", []):
        if not isinstance(item, dict) or not item.get("correlation_id"):
            continue
        timestamp = _timestamp(item.get("timestamp"))
        if timestamp is None:
            continue
        result.append({**item, "timestamp": timestamp, "status": _status(item.get("status")), "duration_ms": _number(item.get("duration_ms"))})
    return result


def _request_records(payload: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    collection = payload.get("live_collection", {})
    trigger = _timestamp(collection.get("incident_trigger_utc"))
    cutoff = _timestamp(collection.get("query_end_utc"))
    query_start = _timestamp(collection.get("query_start_utc"))
    if not trigger or not cutoff or not query_start:
        raise ImpactAssessmentError("live result lacks valid collection boundaries")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in _evidence_entries(payload):
        if query_start <= entry["timestamp"] < cutoff:
            grouped[str(entry["correlation_id"])].append(entry)
    requests: list[dict[str, Any]] = []
    service_failures: list[dict[str, Any]] = []
    seen_service_events: set[tuple[str, str, str, str]] = set()
    for correlation_id, entries in grouped.items():
        for entry in entries:
            status = entry["status"]
            service = str(entry.get("service_name") or "unknown")
            if status is not None and status >= _ERROR_STATUS:
                key = (correlation_id, service, str(entry.get("operation") or ""), entry["timestamp"].isoformat())
                if key not in seen_service_events:
                    seen_service_events.add(key)
                    service_failures.append({
                        "correlation_id": correlation_id,
                        "service": service,
                        "status": status,
                        "operation": entry.get("operation"),
                        "timestamp": entry["timestamp"].isoformat(),
                        "evidence_class": "measured_service_log_failure",
                    })
        candidates = [entry for entry in entries if _workflow_from_operation(entry.get("operation"))]
        candidates.sort(key=lambda entry: (str(entry.get("service_name")) != "gateway", entry["timestamp"]))
        if not candidates:
            continue
        selected = candidates[0]
        requests.append({
            "correlation_id": correlation_id,
            "workflow": _workflow_from_operation(selected.get("operation")),
            "timestamp": selected["timestamp"],
            "status": selected["status"],
            "duration_ms": selected["duration_ms"],
        })
    return requests, service_failures


def _aggregate(records: Iterable[dict[str, Any]], workflow: str, weight: float, phase: str) -> dict[str, Any]:
    items = [item for item in records if item["workflow"] == workflow]
    statuses = [item["status"] for item in items]
    known = [status for status in statuses if status is not None]
    durations = [item["duration_ms"] for item in items if item["duration_ms"] is not None]
    error_count = sum(status >= _ERROR_STATUS for status in known)
    return {
        "workflow": workflow,
        "phase": phase,
        "count": len(items),
        "success_count": sum(200 <= status < _ERROR_STATUS for status in known),
        "error_count": error_count,
        "unknown_status_count": len(statuses) - len(known),
        "error_rate": error_count / len(items) if items else None,
        "mean_latency_ms": sum(durations) / len(durations) if durations else None,
        "p95_latency_ms": _p95(durations),
        "unknown_duration_count": len(items) - len(durations),
    }


def _workflow_impacts(
    payload: Mapping[str, Any],
    weights: Mapping[str, float],
) -> tuple[WorkflowImpact, ...]:
    requests, _ = _request_records(payload)
    trigger = _timestamp(payload["live_collection"].get("incident_trigger_utc"))
    if trigger is None:
        raise ImpactAssessmentError("live result trigger is invalid")
    baseline = [item for item in requests if item["timestamp"] < trigger]
    incident = [item for item in requests if item["timestamp"] >= trigger]
    result: list[WorkflowImpact] = []
    for workflow in WORKFLOWS:
        weight = weights[workflow]
        before = _aggregate(baseline, workflow, weights[workflow], "baseline")
        after = _aggregate(incident, workflow, weights[workflow], "incident")
        limitations: list[str] = []
        if after["count"] == 0:
            limitations.append("no correlated incident request outcome was observed")
        if after["unknown_status_count"]:
            limitations.append("some incident request statuses were unavailable")
        if before["unknown_duration_count"]:
            limitations.append("some baseline request durations were unavailable")
        if after["unknown_duration_count"]:
            limitations.append("some incident request durations were unavailable")
        if before["count"] and before["mean_latency_ms"] is None:
            limitations.append("baseline request latency was unavailable from correlated telemetry")
        if after["count"] and after["mean_latency_ms"] is None:
            limitations.append("incident request latency was unavailable from correlated telemetry")
        error_deviation = None
        if before["error_rate"] is not None and after["error_rate"] is not None:
            error_deviation = after["error_rate"] - before["error_rate"]
        latency_deviation = None
        latency_relative = None
        if before["mean_latency_ms"] is not None and after["mean_latency_ms"] is not None:
            latency_deviation = after["mean_latency_ms"] - before["mean_latency_ms"]
            if before["mean_latency_ms"] > 0:
                latency_relative = latency_deviation / before["mean_latency_ms"]
        components: list[tuple[float, float]] = []
        if after["error_rate"] is not None:
            components.append((0.7, _bounded_ratio(after["error_rate"])))
        if latency_relative is not None:
            components.append((0.3, _bounded_ratio(latency_relative)))
        score = weight * sum(component_weight * value for component_weight, value in components) / sum(component_weight for component_weight, _ in components) if components else None
        if score is None:
            status = "unknown"
            score_interpretation = "insufficient correlated request evidence for a score"
        elif limitations:
            status = "partial"
            score_interpretation = "provisional measured score; incomplete evidence prevents a confident impact claim"
        else:
            status = "measured"
            score_interpretation = "measured request outcome score, not a clinical priority or causal certainty"
        result.append(WorkflowImpact(
            workflow=workflow,
            criticality_weight=weight,
            status=status,
            baseline_request_count=before["count"],
            incident_request_count=after["count"],
            incident_success_count=after["success_count"],
            incident_error_count=after["error_count"],
            incident_unknown_status_count=after["unknown_status_count"],
            baseline_error_rate=before["error_rate"],
            incident_error_rate=after["error_rate"],
            error_rate_deviation=error_deviation,
            baseline_mean_latency_ms=before["mean_latency_ms"],
            incident_mean_latency_ms=after["mean_latency_ms"],
            incident_p95_latency_ms=after["p95_latency_ms"],
            latency_deviation_ms=latency_deviation,
            latency_relative_deviation=latency_relative,
            impact_priority_score=score,
            score_interpretation=score_interpretation,
            limitations=tuple(limitations),
        ))
    return tuple(result)


def _blast_radius(payload: Mapping[str, Any], quality_actionable: bool) -> BlastRadiusAssessment:
    ranked = payload.get("inference_result", {}).get("ranked_services", [])
    if not ranked or not isinstance(ranked[0], dict):
        raise ImpactAssessmentError("live result has no ranked RCA candidate")
    candidate = str(ranked[0].get("service"))
    if candidate not in SERVICES:
        raise ImpactAssessmentError(f"RCA candidate is outside the service inventory: {candidate}")
    edges: dict[tuple[str, str], dict[str, Any]] = {}
    for raw in payload.get("observed_dependency_evidence", []):
        if not isinstance(raw, dict):
            continue
        source, target = str(raw.get("source", "")), str(raw.get("target", ""))
        if source not in SERVICES or target not in SERVICES or source == target:
            continue
        key = (source, target)
        if key not in edges:
            edges[key] = {"source": source, "target": target, "observed_snapshot_count": 0}
        edges[key]["observed_snapshot_count"] += 1
    reverse: dict[str, list[str]] = defaultdict(list)
    for source, target in edges:
        reverse[target].append(source)
    for callers in reverse.values():
        callers.sort(key=SERVICES.index)
    paths: list[DependencyPath] = []
    reachable: list[str] = []
    queue: deque[tuple[str, tuple[str, ...]]] = deque([(candidate, (candidate,))])
    visited = {candidate}
    while queue:
        current, path_from_candidate = queue.popleft()
        for caller in reverse.get(current, []):
            if caller in visited:
                continue
            visited.add(caller)
            path = (caller,) + path_from_candidate
            reachable.append(caller)
            paths.append(DependencyPath(caller, candidate, path, len(path) - 1))
            queue.append((caller, path))
    _, service_failures = _request_records(payload)
    measured_failed_services = tuple(sorted({item["service"] for item in service_failures if item["service"] in SERVICES}, key=SERVICES.index))
    limitations: list[str] = []
    if not quality_actionable:
        limitations.append("RCA telemetry quality is incomplete; blast-radius statements are not actionable")
    if not edges:
        limitations.append("no observed caller-to-callee dependency edges were available")
    return BlastRadiusAssessment(
        candidate_service=candidate,
        candidate_rank=int(ranked[0].get("rank", 1)),
        candidate_score=float(ranked[0].get("score", 0.0)),
        measured_failed_services=measured_failed_services,
        inferred_affected_services=tuple(sorted(reachable, key=SERVICES.index)),
        observed_edges=tuple(edges.values()),
        supporting_paths=tuple(paths),
        status="measured-and-inferred" if quality_actionable else "insufficient-evidence",
        limitations=tuple(limitations),
    )


def _validation_comparison(
    source_payload: Mapping[str, Any],
    report_workflows: tuple[WorkflowImpact, ...],
    path: Path,
) -> dict[str, Any]:
    """Compare preserved scenario observations without changing impact results.

    This is deliberately a validation-only path.  A scenario record is usable
    only when its correlation ID was observed by the live result and its
    completion timestamp falls inside the same half-open analytical interval as
    the live request records.  Phase names are not used to widen that interval.
    """

    payload = json.loads(path.read_text(encoding="utf-8"))
    collection = source_payload.get("live_collection", {})
    trigger = _timestamp(collection.get("incident_trigger_utc"))
    cutoff = _timestamp(collection.get("query_end_utc"))
    if trigger is None or cutoff is None or cutoff <= trigger:
        raise ImpactAssessmentError("live result lacks a valid analytical observation window")
    live_requests, _ = _request_records(source_payload)
    live_by_id = {
        str(item["correlation_id"]): item
        for item in live_requests
        if trigger <= item["timestamp"] < cutoff
    }
    candidate_records: list[dict[str, Any]] = []
    for phase in payload.get("phases", []):
        if not isinstance(phase, dict):
            continue
        for item in phase.get("results", []):
            if isinstance(item, dict):
                candidate_records.append(item)

    accepted: list[dict[str, Any]] = []
    excluded = defaultdict(int)
    for item in candidate_records:
        correlation_id = str(item.get("correlation_id") or "")
        if not correlation_id:
            excluded["missing_correlation_id"] += 1
            continue
        live = live_by_id.get(correlation_id)
        if live is None:
            excluded["correlation_id_not_observed_live"] += 1
            continue
        workflow = str(item.get("workflow") or "")
        if workflow != live.get("workflow"):
            excluded["workflow_mismatch"] += 1
            continue
        started = _timestamp(item.get("started_at_utc"))
        duration = _number(item.get("duration_ms"))
        if started is None:
            excluded["invalid_start_timestamp"] += 1
            continue
        if duration is None or duration < 0:
            excluded["missing_or_invalid_duration"] += 1
            continue
        completed = started.timestamp() + duration / 1000.0
        completion = datetime.fromtimestamp(completed, timezone.utc)
        if not trigger <= completion < cutoff:
            excluded["completion_outside_analytical_window"] += 1
            continue
        accepted.append({**item, "correlation_id": correlation_id, "completion": completion})

    # A correlation ID represents one workflow request.  Refuse to count a
    # duplicate scenario row twice, while retaining an explicit audit count.
    by_id: dict[str, dict[str, Any]] = {}
    for item in accepted:
        correlation_id = item["correlation_id"]
        if correlation_id in by_id:
            excluded["duplicate_correlation_id"] += 1
            continue
        by_id[correlation_id] = item

    comparisons: dict[str, Any] = {}
    for workflow in WORKFLOWS:
        observed = [item for item in by_id.values() if item.get("workflow") == workflow]
        result = next(item for item in report_workflows if item.workflow == workflow)
        successes = sum(bool(item.get("success")) for item in observed)
        comparisons[workflow] = {
            "validation_only": True,
            "scenario_fault_phase_request_count": len(observed),
            "scenario_fault_phase_success_count": successes,
            "scenario_fault_phase_error_count": len(observed) - successes,
            "matched_correlation_ids": sorted(item["correlation_id"] for item in observed),
            "live_incident_request_count": result.incident_request_count,
            "live_incident_error_count": result.incident_error_count,
            "request_count_difference": result.incident_request_count - len(observed),
            "error_count_difference": result.incident_error_count - (len(observed) - successes),
        }
    return {
        "source": str(path),
        "purpose": "validation_only",
        "analytical_window": {
            "start_utc": trigger.isoformat(),
            "end_utc": cutoff.isoformat(),
            "interval": "[start_utc, end_utc)",
            "boundary": "scenario started_at_utc + duration_ms must complete inside this interval",
        },
        "live_observed_correlation_count": len(live_by_id),
        "matched_correlation_count": len(by_id),
        "excluded_record_counts": dict(sorted(excluded.items())),
        "workflows": comparisons,
    }


def assess_live_result(
    payload: Mapping[str, Any],
    *,
    criticality_weights: Mapping[str, float] | None = None,
    candidate_service: str | None = None,
    validation_observations: Path | None = None,
) -> ImpactReport:
    weights = parse_criticality_weights(criticality_weights)
    inference = payload.get("inference_result", {})
    coverage = inference.get("telemetry_coverage", {})
    collection_quality = payload.get("live_collection", {}).get("quality", {})
    quality_status = str(coverage.get("quality_status") or collection_quality.get("status") or "partial")
    actionable = bool(collection_quality.get("actionable_rca", quality_status == "complete")) and quality_status == "complete"
    if candidate_service is not None:
        ranked = inference.get("ranked_services", [])
        match = next((item for item in ranked if item.get("service") == candidate_service), None)
        if match is None:
            raise ImpactAssessmentError(f"requested candidate is not in the RCA ranking: {candidate_service}")
        payload = {**payload, "inference_result": {**inference, "ranked_services": [match]}}
        inference = payload["inference_result"]
    workflows = _workflow_impacts(payload, weights)
    _, service_failures = _request_records(payload)
    limitations: list[str] = []
    if not actionable:
        limitations.append("incomplete telemetry quality prevents a confident actionable impact conclusion")
    if not payload.get("observed_workflow_evidence"):
        limitations.append("no observed correlated workflow evidence was supplied")
    validation_comparison = _validation_comparison(payload, workflows, validation_observations) if validation_observations else None
    return ImpactReport(
        schema_version="3.4-1",
        incident_id=str(inference.get("incident_id", "unknown")),
        analytical_cutoff_utc=str(inference.get("analytical_cutoff_utc") or payload.get("live_collection", {}).get("query_end_utc")),
        model_id=str(inference.get("model_id", "unknown")),
        candidate_service=str(inference.get("ranked_services", [{}])[0].get("service")),
        quality_status=quality_status,
        actionable_rca=actionable,
        criticality_weights=dict(weights),
        workflows=workflows,
        blast_radius=_blast_radius(payload, actionable),
        measured_service_failures=tuple(service_failures),
        limitations=tuple(limitations),
        validation_comparison=validation_comparison,
    )


def assess_live_result_file(
    path: Path | str,
    *,
    criticality_weights: Mapping[str, float] | None = None,
    candidate_service: str | None = None,
    validation_observations: Path | None = None,
) -> ImpactReport:
    source = Path(path)
    return assess_live_result(
        json.loads(source.read_text(encoding="utf-8")),
        criticality_weights=criticality_weights,
        candidate_service=candidate_service,
        validation_observations=validation_observations,
    )
