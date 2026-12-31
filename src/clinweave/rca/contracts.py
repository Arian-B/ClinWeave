"""Label-free contracts for operational incident RCA inference."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..ml.evaluation import HORIZONS_SECONDS, PreparedGraphStep
from ..ml.inventory import SERVICES


class InferenceContractError(ValueError):
    """Raised when an operational RCA input or result violates its contract."""


def _utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise InferenceContractError(f"{field} must be timezone-aware")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class OperationalGraphWindow:
    """One causally bounded graph window with no labels or fault metadata."""

    snapshot_id: str
    step: PreparedGraphStep

    def __post_init__(self) -> None:
        if not isinstance(self.snapshot_id, str) or not self.snapshot_id:
            raise InferenceContractError("snapshot_id must be a non-empty string")


@dataclass(frozen=True)
class IncidentInferenceInput:
    """Externally triggered, label-free input to operational RCA.

    Windows may contain up to three historical baseline records followed by
    incident records. The trigger and requested horizon are operational inputs;
    phase names, target services, fault types, severity and split membership are
    deliberately absent.
    """

    incident_id: str
    incident_trigger_utc: datetime
    horizon_seconds: int
    windows: tuple[OperationalGraphWindow, ...]
    input_schema_version: str = "3.1-1"

    def __post_init__(self) -> None:
        trigger = _utc(self.incident_trigger_utc, "incident_trigger_utc")
        object.__setattr__(self, "incident_trigger_utc", trigger)
        if not isinstance(self.incident_id, str) or not self.incident_id:
            raise InferenceContractError("incident_id must be a non-empty operational identifier")
        if self.horizon_seconds not in HORIZONS_SECONDS:
            raise InferenceContractError(f"unsupported observation horizon: {self.horizon_seconds}")
        if not self.windows:
            raise InferenceContractError("at least one graph window is required")
        ids = [window.snapshot_id for window in self.windows]
        if len(ids) != len(set(ids)):
            raise InferenceContractError("graph window IDs must be unique")
        cutoff = self.analytical_cutoff_utc
        previous: OperationalGraphWindow | None = None
        incident_count = 0
        for window in self.windows:
            step = window.step
            if len(step.node_features) != len(SERVICES) or any(len(row) != 60 for row in step.node_features):
                raise InferenceContractError(f"malformed node feature shape: {window.snapshot_id}")
            if len(step.node_values) != len(SERVICES) or any(len(row) != 30 for row in step.node_values):
                raise InferenceContractError(f"malformed node value shape: {window.snapshot_id}")
            if len(step.node_masks) != len(SERVICES) or any(len(row) != 30 for row in step.node_masks):
                raise InferenceContractError(f"malformed node mask shape: {window.snapshot_id}")
            if len(step.observed_node_mask) != len(SERVICES):
                raise InferenceContractError(f"malformed observed-node mask: {window.snapshot_id}")
            if any(
                tuple(step.node_features[index])
                != tuple(step.node_values[index]) + tuple(1.0 if value else 0.0 for value in step.node_masks[index])
                for index in range(len(SERVICES))
            ):
                raise InferenceContractError(f"node values, masks and features disagree: {window.snapshot_id}")
            if any(
                not math.isfinite(float(value))
                for row in (*step.node_values, *step.node_features)
                for value in row
            ):
                raise InferenceContractError(f"node features contain non-finite values: {window.snapshot_id}")
            if len(step.edge_index) != 2 or len(step.edge_index[0]) != len(step.edge_index[1]):
                raise InferenceContractError(f"malformed edge index: {window.snapshot_id}")
            edge_count = len(step.edge_index[0])
            if len(step.edge_features) != edge_count or len(step.edge_values) != edge_count or len(step.edge_masks) != edge_count:
                raise InferenceContractError(f"edge arrays do not share a count: {window.snapshot_id}")
            for source, target, values, masks, features in zip(
                step.edge_index[0], step.edge_index[1], step.edge_values, step.edge_masks, step.edge_features
            ):
                if source < 0 or source >= len(SERVICES) or target < 0 or target >= len(SERVICES):
                    raise InferenceContractError(f"edge index is outside the service inventory: {window.snapshot_id}")
                if len(values) != 3 or len(masks) != 3 or len(features) != 6:
                    raise InferenceContractError(f"malformed edge feature shape: {window.snapshot_id}")
                if any(not math.isfinite(float(value)) for value in (*values, *features)):
                    raise InferenceContractError(f"edge features contain non-finite values: {window.snapshot_id}")
                if tuple(features) != tuple(values) + tuple(1.0 if value else 0.0 for value in masks):
                    raise InferenceContractError(f"edge values, masks and features disagree: {window.snapshot_id}")
            if not step.window_start_utc < step.window_end_utc:
                raise InferenceContractError(f"invalid graph window bounds: {window.snapshot_id}")
            if not step.window_start_utc <= step.analysis_cutoff_utc <= step.window_end_utc:
                raise InferenceContractError(f"analysis cutoff is outside graph window: {window.snapshot_id}")
            if step.window_end_utc > cutoff or step.analysis_cutoff_utc > cutoff:
                raise InferenceContractError(f"future graph observation exceeds analytical cutoff: {window.snapshot_id}")
            if step.window_end_utc > trigger and step.window_start_utc < trigger:
                raise InferenceContractError(f"graph window crosses the incident trigger: {window.snapshot_id}")
            if step.window_start_utc >= trigger:
                incident_count += 1
            if previous is not None:
                if step.window_start_utc <= previous.step.window_start_utc:
                    raise InferenceContractError("graph windows are duplicated or out of order")
                if step.window_start_utc < previous.step.window_end_utc:
                    raise InferenceContractError("graph windows overlap")
            previous = window
        if incident_count == 0:
            raise InferenceContractError("no incident graph window is available after the supplied trigger")
        if len(self.baseline_windows) > 3:
            raise InferenceContractError("at most three historical baseline windows are supported")

    @property
    def analytical_cutoff_utc(self) -> datetime:
        return self.incident_trigger_utc + timedelta(seconds=self.horizon_seconds)

    @property
    def baseline_windows(self) -> tuple[OperationalGraphWindow, ...]:
        return tuple(window for window in self.windows if window.step.window_end_utc <= self.incident_trigger_utc)

    @property
    def incident_windows(self) -> tuple[OperationalGraphWindow, ...]:
        return tuple(window for window in self.windows if window.step.window_start_utc >= self.incident_trigger_utc)

    @property
    def observation_end_utc(self) -> datetime:
        return max(window.step.window_end_utc for window in self.windows)


@dataclass(frozen=True)
class TelemetryCoverage:
    """Observed and missing-data summary derived only from input masks."""

    graph_window_count: int
    baseline_window_count: int
    incident_window_count: int
    observed_node_count: int
    total_node_count: int
    observed_node_measurements: int
    total_node_measurements: int
    observed_edge_count: int
    total_edge_count: int
    observed_edge_measurements: int
    total_edge_measurements: int
    missing_node_measurements: int
    missing_edge_measurements: int
    observation_end_utc: datetime
    requested_cutoff_utc: datetime
    incomplete_horizon: bool
    baseline_history_sufficient: bool
    # Live collection quality is intentionally separate from graph-window
    # completeness.  Replay and ordinary inference retain the default
    # complete value; live collection can downgrade it without changing the
    # causal window measurements or masks.
    telemetry_quality_status: str = "complete"
    telemetry_missing_modalities: tuple[str, ...] = ()
    telemetry_errors: tuple[str, ...] = ()

    @property
    def quality_status(self) -> str:
        return "complete" if not self.incomplete_horizon and self.telemetry_quality_status == "complete" else "partial"

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "graph_window_count": self.graph_window_count,
            "baseline_window_count": self.baseline_window_count,
            "incident_window_count": self.incident_window_count,
            "observed_node_count": self.observed_node_count,
            "total_node_count": self.total_node_count,
            "observed_node_measurements": self.observed_node_measurements,
            "total_node_measurements": self.total_node_measurements,
            "observed_edge_count": self.observed_edge_count,
            "total_edge_count": self.total_edge_count,
            "observed_edge_measurements": self.observed_edge_measurements,
            "total_edge_measurements": self.total_edge_measurements,
            "missing_node_measurements": self.missing_node_measurements,
            "missing_edge_measurements": self.missing_edge_measurements,
            "observation_end_utc": self.observation_end_utc.isoformat(),
            "requested_cutoff_utc": self.requested_cutoff_utc.isoformat(),
            "incomplete_horizon": self.incomplete_horizon,
            "baseline_history_sufficient": self.baseline_history_sufficient,
            "telemetry_quality_status": self.telemetry_quality_status,
            "telemetry_missing_modalities": list(self.telemetry_missing_modalities),
            "telemetry_errors": list(self.telemetry_errors),
            "history_warning": None if self.baseline_history_sufficient else "fewer than three historical baseline windows were supplied",
            "quality_status": self.quality_status,
        }
        return payload


@dataclass(frozen=True)
class RankedServiceCandidate:
    service: str
    service_index: int
    score: float
    rank: int

    def __post_init__(self) -> None:
        if self.service_index < 0 or self.service_index >= len(SERVICES):
            raise InferenceContractError("service index is outside the canonical inventory")
        if not math.isfinite(float(self.score)):
            raise InferenceContractError("service score must be finite")

    def to_dict(self) -> dict[str, Any]:
        return {
            "service": self.service,
            "service_index": self.service_index,
            "score": self.score,
            "rank": self.rank,
        }


@dataclass(frozen=True)
class InferenceResult:
    """Serializable operational RCA result; scores are not probabilities."""

    incident_id: str
    horizon_seconds: int
    analytical_cutoff_utc: datetime
    ranked_services: tuple[RankedServiceCandidate, ...]
    model_id: str
    model_provenance: dict[str, Any]
    telemetry_coverage: TelemetryCoverage
    inference_runtime_seconds: float
    scores_are_probabilities: bool = False

    def __post_init__(self) -> None:
        if len(self.ranked_services) != len(SERVICES):
            raise InferenceContractError("inference results must rank all seven services")
        if {candidate.service_index for candidate in self.ranked_services} != set(range(len(SERVICES))):
            raise InferenceContractError("ranked service candidates are not a complete canonical ranking")
        if {candidate.service for candidate in self.ranked_services} != set(SERVICES):
            raise InferenceContractError("ranked service candidates do not match the service inventory")
        if {candidate.rank for candidate in self.ranked_services} != set(range(1, len(SERVICES) + 1)):
            raise InferenceContractError("ranked service candidates have invalid ranks")
        if any(candidate.service != SERVICES[candidate.service_index] for candidate in self.ranked_services):
            raise InferenceContractError("ranked service candidates have inconsistent service indices")
        if not math.isfinite(self.inference_runtime_seconds) or self.inference_runtime_seconds < 0:
            raise InferenceContractError("inference runtime must be finite and non-negative")
        if self.scores_are_probabilities:
            raise InferenceContractError("RCA scores are uncalibrated and cannot be marked as probabilities")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "3.1-1",
            "incident_id": self.incident_id,
            "horizon_seconds": self.horizon_seconds,
            "analytical_cutoff_utc": self.analytical_cutoff_utc.isoformat(),
            "ranked_services": [candidate.to_dict() for candidate in self.ranked_services],
            "model_id": self.model_id,
            "model_provenance": self.model_provenance,
            "telemetry_coverage": self.telemetry_coverage.to_dict(),
            "inference_runtime_seconds": self.inference_runtime_seconds,
            "scores_are_probabilities": False,
            "score_interpretation": "uncalibrated model ranking score; not a probability or certainty",
        }

    def save(self, path: Path | str) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
