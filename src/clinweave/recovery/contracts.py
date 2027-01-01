"""Typed, JSON-serializable contracts for advisory recovery plans."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


RECOVERY_PHASES = ("investigation", "remediation", "recovery_verification")


class RecoveryPlanningError(ValueError):
    """Raised when operational RCA evidence cannot produce a valid plan."""


@dataclass(frozen=True)
class RecoveryStep:
    """One advisory step; no executable infrastructure command is included."""

    step_id: str
    phase: str
    priority: int
    service: str | None
    action: str
    rationale: str
    supporting_evidence: tuple[dict[str, Any], ...]
    prerequisites: tuple[str, ...]
    verification_criteria: tuple[str, ...]
    rollback_guidance: str
    state_changing: bool = False
    requires_human_approval: bool = False

    def __post_init__(self) -> None:
        if not self.step_id or not self.action or self.phase not in RECOVERY_PHASES:
            raise RecoveryPlanningError("recovery steps require a valid ID, action and phase")
        if self.priority < 1:
            raise RecoveryPlanningError("recovery step priority must be positive")
        if self.state_changing and not self.requires_human_approval:
            raise RecoveryPlanningError("state-changing recovery steps require human approval")

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "phase": self.phase,
            "priority": self.priority,
            "service": self.service,
            "action": self.action,
            "rationale": self.rationale,
            "supporting_evidence": [dict(item) for item in self.supporting_evidence],
            "prerequisites": list(self.prerequisites),
            "verification_criteria": list(self.verification_criteria),
            "rollback_guidance": self.rollback_guidance,
            "state_changing": self.state_changing,
            "requires_human_approval": self.requires_human_approval,
        }


@dataclass(frozen=True)
class RecoveryPlan:
    """Deterministic advisory output for one operational incident."""

    incident_id: str
    candidate_service: str | None
    quality_status: str
    actionable_rca: bool
    plan_status: str
    model_id: str
    workflow_priorities: tuple[dict[str, Any], ...]
    observed_dependency_edges: tuple[dict[str, Any], ...]
    steps: tuple[RecoveryStep, ...]
    limitations: tuple[str, ...]
    human_approval_required: bool
    schema_version: str = "4.1-1"

    def __post_init__(self) -> None:
        if not self.incident_id or self.plan_status not in {"advisory-ready", "investigation-only"}:
            raise RecoveryPlanningError("recovery plan identity or status is invalid")
        if any(not math.isfinite(float(item.get("impact_priority_score"))) for item in self.workflow_priorities if item.get("impact_priority_score") is not None):
            raise RecoveryPlanningError("workflow priority scores must be finite")
        if self.human_approval_required != any(step.state_changing for step in self.steps):
            raise RecoveryPlanningError("human approval flag does not match the plan steps")
        if any(step.state_changing and not step.requires_human_approval for step in self.steps):
            raise RecoveryPlanningError("state-changing steps must require approval")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "incident_id": self.incident_id,
            "candidate_service": self.candidate_service,
            "quality_status": self.quality_status,
            "actionable_rca": self.actionable_rca,
            "plan_status": self.plan_status,
            "model_id": self.model_id,
            "workflow_priorities": [dict(item) for item in self.workflow_priorities],
            "observed_dependency_edges": [dict(item) for item in self.observed_dependency_edges],
            "steps": [step.to_dict() for step in self.steps],
            "limitations": list(self.limitations),
            "human_approval_required": self.human_approval_required,
            "advisory_only": True,
            "execution": {
                "commands": [],
                "state_changes_executed": False,
                "human_approval_boundary": "all state-changing actions require explicit operator approval",
            },
        }

    def save(self, path: Path | str) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
