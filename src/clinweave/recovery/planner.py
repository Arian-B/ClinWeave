"""Deterministic advisory recovery planning from label-free RCA evidence."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping

from ..ml.inventory import SERVICES
from .contracts import RecoveryPlan, RecoveryPlanningError, RecoveryStep


def _service(value: Any, *, field: str) -> str:
    name = str(value or "")
    if name not in SERVICES:
        raise RecoveryPlanningError(f"{field} contains an unknown service: {name}")
    return name


def _edge_list(impact: Mapping[str, Any], live: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    blast = impact.get("blast_radius") or {}
    raw_edges = blast.get("observed_edges", []) if isinstance(blast, Mapping) else []
    if not raw_edges:
        raw_edges = live.get("observed_dependency_evidence", [])
    edges: dict[tuple[str, str], dict[str, Any]] = {}
    for raw in raw_edges:
        if not isinstance(raw, Mapping):
            continue
        source = _service(raw.get("source"), field="dependency edge source")
        target = _service(raw.get("target"), field="dependency edge target")
        if source == target:
            continue
        key = (source, target)
        normalized = {"source": source, "target": target}
        for field in ("observed_snapshot_count", "observed_edge_count"):
            if raw.get(field) is not None:
                normalized[field] = raw[field]
        edges[key] = normalized
    return tuple(edges[key] for key in sorted(edges, key=lambda item: (SERVICES.index(item[0]), SERVICES.index(item[1]))) )


def _measured_failures(impact: Mapping[str, Any]) -> tuple[str, ...]:
    services = {
        _service(item.get("service"), field="measured service failure")
        for item in impact.get("measured_service_failures", [])
        if isinstance(item, Mapping) and item.get("service")
    }
    return tuple(sorted(services, key=SERVICES.index))


def _workflow_priorities(impact: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    result: list[dict[str, Any]] = []
    for item in impact.get("workflows", []):
        if not isinstance(item, Mapping):
            continue
        result.append({
            "workflow": str(item.get("workflow", "unknown")),
            "criticality_weight": item.get("criticality_weight"),
            "impact_priority_score": item.get("impact_priority_score"),
            "status": str(item.get("status", "unknown")),
        })
    return tuple(sorted(result, key=lambda item: item["workflow"]))


def _recovery_order(nodes: set[str], edges: tuple[dict[str, Any], ...]) -> tuple[tuple[str, ...], bool]:
    """Order callee prerequisites before callers for caller->callee edges."""

    outgoing: dict[str, set[str]] = {node: set() for node in nodes}
    indegree = {node: 0 for node in nodes}
    for edge in edges:
        source, target = edge["source"], edge["target"]
        if source not in nodes or target not in nodes:
            continue
        # An observed caller->callee edge means the callee is recovered first.
        if source not in outgoing[target]:
            outgoing[target].add(source)
            indegree[source] += 1
    order: list[str] = []
    ready = sorted((node for node, count in indegree.items() if count == 0), key=SERVICES.index)
    while ready:
        current = ready.pop(0)
        order.append(current)
        for dependent in sorted(outgoing[current], key=SERVICES.index):
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                ready.append(dependent)
                ready.sort(key=SERVICES.index)
    cycle = len(order) != len(nodes)
    if cycle:
        order.extend(sorted(nodes.difference(order), key=SERVICES.index))
    return tuple(order), cycle


def _direct_prerequisites(service: str, nodes: set[str], edges: tuple[dict[str, Any], ...], order: tuple[str, ...]) -> tuple[str, ...]:
    index = {name: position for position, name in enumerate(order)}
    prerequisites = {
        edge["target"]
        for edge in edges
        if edge["source"] == service and edge["target"] in nodes and index[edge["target"]] < index[service]
    }
    return tuple(sorted(prerequisites, key=SERVICES.index))


def _evidence_for_service(service: str, impact: Mapping[str, Any], edges: tuple[dict[str, Any], ...]) -> tuple[dict[str, Any], ...]:
    evidence: list[dict[str, Any]] = []
    failures = [
        {"service": item.get("service"), "status": item.get("status"), "timestamp": item.get("timestamp"), "evidence_class": item.get("evidence_class")}
        for item in impact.get("measured_service_failures", [])
        if isinstance(item, Mapping) and item.get("service") == service
    ]
    if failures:
        evidence.append({"kind": "measured_failures", "records": failures})
    related_edges = [edge for edge in edges if edge["source"] == service or edge["target"] == service]
    if related_edges:
        evidence.append({"kind": "observed_dependencies", "edges": related_edges})
    return tuple(evidence)


def build_recovery_plan(live_result: Mapping[str, Any], impact_report: Mapping[str, Any]) -> RecoveryPlan:
    """Build an advisory plan without using labels, faults or expected topology."""

    inference = live_result.get("inference_result", {})
    incident_id = str(impact_report.get("incident_id") or inference.get("incident_id") or "")
    if not incident_id:
        raise RecoveryPlanningError("incident identifier is missing")
    candidate_raw = impact_report.get("candidate_service")
    candidate = _service(candidate_raw, field="candidate service") if candidate_raw else None
    quality_status = str(impact_report.get("quality_status") or "partial")
    actionable = bool(impact_report.get("actionable_rca", False))
    model_id = str(impact_report.get("model_id") or inference.get("model_id") or "unknown")
    edges = _edge_list(impact_report, live_result)
    measured = _measured_failures(impact_report)
    blast = impact_report.get("blast_radius") or {}
    if not isinstance(blast, Mapping):
        blast = {}
    inferred = {
        _service(item, field="inferred affected service")
        for item in blast.get("inferred_affected_services", [])
        if item
    }
    limitations = [str(item) for item in impact_report.get("limitations", [])]
    if quality_status != "complete" or not actionable:
        limitations.append("RCA or telemetry quality is insufficient for a state-changing recommendation")
    if candidate and candidate not in measured:
        limitations.append("top-ranked RCA candidate has no measured service failure evidence")
    if not edges:
        limitations.append("no observed dependency edges are available; ordering is limited to the service inventory")
    order_nodes = set(measured) | inferred | ({candidate} if candidate else set())
    if candidate:
        order_nodes.update(edge["target"] for edge in edges if edge["source"] == candidate)
    order, cycle = _recovery_order(order_nodes, edges)
    if cycle:
        limitations.append("observed dependency graph contains a cycle; cyclic services use deterministic inventory order")
    prerequisites = {
        service: _direct_prerequisites(service, order_nodes, edges, order)
        for service in order
    }
    workflow_priorities = _workflow_priorities(impact_report)
    ranked_workflows = [
        item for item in workflow_priorities
        if item.get("impact_priority_score") is not None or item.get("criticality_weight") is not None
    ]
    top_workflow = max(
        ranked_workflows,
        key=lambda item: (
            float(item.get("impact_priority_score") or 0.0),
            float(item.get("criticality_weight") or 0.0),
            str(item.get("workflow")),
        ),
        default=None,
    )
    steps: list[RecoveryStep] = []
    investigation_ids: dict[str, str] = {}
    for position, service in enumerate(order, start=1):
        step_id = f"investigate-{service}"
        investigation_ids[service] = step_id
        prereq_ids = tuple(investigation_ids[item] for item in prerequisites[service] if item in investigation_ids)
        measured_text = "measured failure evidence is present" if service in measured else "no measured failure is present; verify before any action"
        steps.append(RecoveryStep(
            step_id=step_id,
            phase="investigation",
            priority=position,
            service=service,
            action="inspect_service_health_and_recent_observed_evidence",
            rationale=f"Investigate {service} before dependent recovery; {measured_text}.",
            supporting_evidence=_evidence_for_service(service, impact_report, edges),
            prerequisites=prereq_ids,
            verification_criteria=("service health is measured", "recent error and latency evidence is reviewed"),
            rollback_guidance="No state is changed by this investigation step.",
        ))

    can_remediate = bool(candidate and candidate in measured and quality_status == "complete" and actionable)
    remediation_id: str | None = None
    if can_remediate and candidate is not None:
        remediation_id = f"remediate-{candidate}"
        remediation_prereqs = tuple(investigation_ids[item] for item in prerequisites[candidate] if item in investigation_ids)
        remediation_prereqs += (investigation_ids[candidate],)
        remediation_prereqs = tuple(dict.fromkeys(remediation_prereqs))
        steps.append(RecoveryStep(
            step_id=remediation_id,
            phase="remediation",
            priority=1,
            service=candidate,
            action="apply_minimal_approved_service_recovery",
            rationale=(
                "The candidate is actionable and has measured failure evidence; remediate it before revalidating observed dependents."
                + (f" The highest available synthetic workflow-impact priority is {top_workflow['workflow']}." if top_workflow else "")
            ),
            supporting_evidence=_evidence_for_service(candidate, impact_report, edges),
            prerequisites=remediation_prereqs,
            verification_criteria=("operator approves the specific change", "service health returns to the measured acceptance criteria", "no broader service restart is performed without new evidence"),
            rollback_guidance="Stop the change and restore the prior service configuration or deployment state if verification fails; do not cascade changes to other services.",
            state_changing=True,
            requires_human_approval=True,
        ))

    verification_ids: dict[str, str] = {}
    for position, service in enumerate(order, start=1):
        step_id = f"verify-{service}"
        verification_ids[service] = step_id
        prereq_ids: list[str] = []
        if service == candidate and remediation_id:
            prereq_ids.append(remediation_id)
        for prerequisite in prerequisites[service]:
            if prerequisite in verification_ids:
                prereq_ids.append(verification_ids[prerequisite])
        steps.append(RecoveryStep(
            step_id=step_id,
            phase="recovery_verification",
            priority=position,
            service=service,
            action="verify_service_and_dependent_workflow_recovery",
            rationale="Confirm recovery using fresh measured health, workflow outcomes and observed dependency evidence; impact remains measured versus inferred.",
            supporting_evidence=_evidence_for_service(service, impact_report, edges),
            prerequisites=tuple(dict.fromkeys(prereq_ids)),
            verification_criteria=("health response is successful", "relevant workflow error rate is rechecked", "observed dependency calls remain within the measured boundary"),
            rollback_guidance="If verification fails, retain the evidence and return to human investigation; do not automatically restart healthy dependents.",
        ))

    plan_status = "advisory-ready" if can_remediate else "investigation-only"
    return RecoveryPlan(
        incident_id=incident_id,
        candidate_service=candidate,
        quality_status=quality_status,
        actionable_rca=actionable,
        plan_status=plan_status,
        model_id=model_id,
        workflow_priorities=workflow_priorities,
        observed_dependency_edges=edges,
        steps=tuple(steps),
        limitations=tuple(dict.fromkeys(limitations)),
        human_approval_required=any(step.state_changing for step in steps),
    )
