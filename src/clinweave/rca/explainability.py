"""Deterministic, evidence-backed explanations for operational RCA results.

This module explains one already-computed ranking.  It does not infer a fault
label, assign causality, or compare score magnitudes across models.  All
perturbations are made on immutable in-memory copies of the label-free
operational input and remain within its analytical cutoff.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Iterable

from ..ml.ablations import FEATURE_MODALITIES, feature_indices_for_modalities
from ..ml.contracts import NODE_FEATURES
from ..ml.evaluation import RCAOutput, rank_services
from ..ml.inventory import SERVICES
from .contracts import IncidentInferenceInput, InferenceContractError, InferenceResult, OperationalGraphWindow


EXPLANATION_SCHEMA_VERSION = "3.2-1"
_VALUE_SPACE = "normalized"
_RELATIVE_EPSILON = 1e-12


class ExplainabilityError(InferenceContractError):
    """Raised when an explanation cannot be constructed safely."""


@dataclass(frozen=True)
class ExplanationConfig:
    """Bounded deterministic explanation work limits."""

    top_k_candidates: int = 3
    max_service_perturbations: int = 7
    max_modality_perturbations: int = 3
    max_window_perturbations: int = 6
    max_edge_perturbations: int = 12

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, int) or value < 0
            for value in (
                self.top_k_candidates,
                self.max_service_perturbations,
                self.max_modality_perturbations,
                self.max_window_perturbations,
                self.max_edge_perturbations,
            )
        ):
            raise ExplainabilityError("explanation budgets must be non-negative integers")
        if self.top_k_candidates > len(SERVICES):
            raise ExplainabilityError("top_k_candidates exceeds the service inventory")


@dataclass(frozen=True)
class TelemetryEvidence:
    candidate_service: str
    service: str
    feature_name: str
    modality: str
    window_id: str
    window_start_utc: datetime
    window_end_utc: datetime
    analytical_cutoff_utc: datetime
    baseline_value: float | None
    incident_value: float | None
    absolute_deviation: float | None
    relative_deviation: float | None
    baseline_available: bool
    incident_available: bool
    value_space: str = _VALUE_SPACE
    unit: str | None = None
    source: str = "prepared_graph.node_values"

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_service": self.candidate_service,
            "service": self.service,
            "feature_name": self.feature_name,
            "modality": self.modality,
            "window_id": self.window_id,
            "window_start_utc": self.window_start_utc.isoformat(),
            "window_end_utc": self.window_end_utc.isoformat(),
            "analytical_cutoff_utc": self.analytical_cutoff_utc.isoformat(),
            "baseline_value": self.baseline_value,
            "incident_value": self.incident_value,
            "absolute_deviation": self.absolute_deviation,
            "relative_deviation": self.relative_deviation,
            "baseline_available": self.baseline_available,
            "incident_available": self.incident_available,
            "value_space": self.value_space,
            "unit": self.unit,
            "source": self.source,
        }


@dataclass(frozen=True)
class AttributionRecord:
    candidate_service: str
    candidate_service_index: int
    original_score: float
    original_rank: int
    perturbed_score: float
    perturbed_rank: int
    signed_score_change: float
    rank_change: int
    evidence_group: str
    interpretation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_service": self.candidate_service,
            "candidate_service_index": self.candidate_service_index,
            "original_score": self.original_score,
            "original_rank": self.original_rank,
            "perturbed_score": self.perturbed_score,
            "perturbed_rank": self.perturbed_rank,
            "signed_score_change": self.signed_score_change,
            "rank_change": self.rank_change,
            "evidence_group": self.evidence_group,
            "interpretation": self.interpretation,
        }


@dataclass(frozen=True)
class DependencyEvidence:
    candidate_service: str
    observed_edges: tuple[dict[str, Any], ...]
    observed_paths: tuple[dict[str, Any], ...]
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_service": self.candidate_service,
            "observed_edges": list(self.observed_edges),
            "observed_paths": list(self.observed_paths),
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class InferenceExplanation:
    """JSON-serializable explanation associated with one RCA result."""

    incident_id: str
    horizon_seconds: int
    analytical_cutoff_utc: datetime
    model_id: str
    result_reference: dict[str, Any]
    telemetry_evidence: tuple[TelemetryEvidence, ...]
    attributions: tuple[AttributionRecord, ...]
    dependency_evidence: DependencyEvidence
    summary: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": EXPLANATION_SCHEMA_VERSION,
            "incident_id": self.incident_id,
            "horizon_seconds": self.horizon_seconds,
            "analytical_cutoff_utc": self.analytical_cutoff_utc.isoformat(),
            "model_id": self.model_id,
            "result_reference": self.result_reference,
            "telemetry_evidence": [item.to_dict() for item in self.telemetry_evidence],
            "attributions": [item.to_dict() for item in self.attributions],
            "dependency_evidence": self.dependency_evidence.to_dict(),
            "summary": self.summary,
            "limitations": list(self.limitations),
        }

    def save(self, path: str | Any) -> None:
        import json
        from pathlib import Path

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _feature_modality(name: str) -> str:
    if name in FEATURE_MODALITIES:
        return FEATURE_MODALITIES[name]
    for modality in sorted(set(FEATURE_MODALITIES.values())):
        if name.startswith("baseline_delta_") or name.startswith("baseline_ratio_"):
            base = name.split("_", 2)[2]
            if base in FEATURE_MODALITIES:
                return FEATURE_MODALITIES[base]
    raise ExplainabilityError(f"unknown declared feature modality: {name}")


def _masked_value(step: Any, service_index: int, feature_index: int) -> float | None:
    if not step.node_masks[service_index][feature_index]:
        return None
    value = float(step.node_values[service_index][feature_index])
    return value if math.isfinite(value) else None


def _mean_available(values: Iterable[float | None]) -> float | None:
    selected = [value for value in values if value is not None and math.isfinite(value)]
    return sum(selected) / len(selected) if selected else None


def _telemetry_evidence(
    input_data: IncidentInferenceInput,
    candidates: tuple[str, ...],
) -> tuple[TelemetryEvidence, ...]:
    baseline = input_data.baseline_windows
    records: list[TelemetryEvidence] = []
    for candidate in candidates:
        service_index = SERVICES.index(candidate)
        for window in input_data.incident_windows:
            step = window.step
            for feature_index, feature_name in enumerate(NODE_FEATURES):
                baseline_value = _mean_available(
                    _masked_value(item.step, service_index, feature_index) for item in baseline
                )
                incident_value = _masked_value(step, service_index, feature_index)
                deviation = (
                    incident_value - baseline_value
                    if incident_value is not None and baseline_value is not None
                    else None
                )
                relative = (
                    deviation / abs(baseline_value)
                    if deviation is not None and abs(baseline_value) > _RELATIVE_EPSILON
                    else None
                )
                records.append(
                    TelemetryEvidence(
                        candidate_service=candidate,
                        service=candidate,
                        feature_name=feature_name,
                        modality=_feature_modality(feature_name),
                        window_id=next(
                            item.snapshot_id for item in input_data.windows if item.step is step
                        ),
                        window_start_utc=step.window_start_utc,
                        window_end_utc=step.window_end_utc,
                        analytical_cutoff_utc=step.analysis_cutoff_utc,
                        baseline_value=baseline_value,
                        incident_value=incident_value,
                        absolute_deviation=deviation,
                        relative_deviation=relative,
                        baseline_available=baseline_value is not None,
                        incident_available=incident_value is not None,
                    )
                )
    return tuple(records)


def _step_with_node_mask(
    step: Any,
    service_indices: set[int],
    feature_indices: set[int] | None = None,
    *,
    recompute_observed: bool = False,
) -> Any:
    values = [list(row) for row in step.node_values]
    masks = [list(row) for row in step.node_masks]
    selected_features = feature_indices if feature_indices is not None else set(range(len(NODE_FEATURES)))
    for service_index in service_indices:
        for feature_index in selected_features:
            values[service_index][feature_index] = 0.0
            masks[service_index][feature_index] = False
    value_tuple = tuple(tuple(row) for row in values)
    mask_tuple = tuple(tuple(row) for row in masks)
    observed = (
        tuple(any(row) for row in mask_tuple)
        if recompute_observed
        else tuple(False if index in service_indices else step.observed_node_mask[index] for index in range(len(SERVICES)))
    )
    features = tuple(
        tuple(row) + tuple(1.0 if present else 0.0 for present in mask_row)
        for row, mask_row in zip(value_tuple, mask_tuple)
    )
    return replace(step, node_features=features, node_values=value_tuple, node_masks=mask_tuple, observed_node_mask=observed)


def _step_without_edges(step: Any, edge_number: int | None = None) -> Any:
    if edge_number is None:
        return replace(step, edge_index=((), ()), edge_values=(), edge_masks=(), edge_features=())
    keep = [index for index in range(len(step.edge_values)) if index != edge_number]
    return replace(
        step,
        edge_index=(tuple(step.edge_index[0][index] for index in keep), tuple(step.edge_index[1][index] for index in keep)),
        edge_values=tuple(step.edge_values[index] for index in keep),
        edge_masks=tuple(step.edge_masks[index] for index in keep),
        edge_features=tuple(step.edge_features[index] for index in keep),
    )


def _replace_windows(input_data: IncidentInferenceInput, replacements: dict[int, Any]) -> IncidentInferenceInput:
    windows = tuple(
        replace(window, step=replacements[index]) if index in replacements else window
        for index, window in enumerate(input_data.windows)
    )
    return replace(input_data, windows=windows)


def _score(engine: Any, input_data: IncidentInferenceInput) -> RCAOutput:
    output = engine._scores(input_data)
    if not isinstance(output, RCAOutput) or len(output.scores) != len(SERVICES):
        raise ExplainabilityError("RCA engine did not return seven finite scores")
    if not all(math.isfinite(float(score)) for score in output.scores):
        raise ExplainabilityError("RCA engine returned non-finite scores during attribution")
    return output


def _rank_for(scores: RCAOutput, candidate_index: int) -> tuple[float, int]:
    ranked = rank_services(scores)
    item = next(item for item in ranked if item.service_index == candidate_index)
    return float(item.score), int(item.ordinal_rank)


def _interpretation(score_change: float, rank_change: int, evidence_group: str) -> str:
    if score_change < 0:
        direction = "decreased"
    elif score_change > 0:
        direction = "increased"
    else:
        direction = "did not change"
    rank_text = f"rank changed by {rank_change:+d}" if rank_change else "rank did not change"
    return (
        f"Removing {evidence_group} {direction} the fixed candidate score; {rank_text}. "
        "This is model sensitivity, not proof of causality or a calibrated probability."
    )


def _attributions(engine: Any, input_data: IncidentInferenceInput, result: InferenceResult, config: ExplanationConfig) -> tuple[AttributionRecord, ...]:
    if not result.ranked_services:
        return ()
    candidate = result.ranked_services[0]
    original = _score(engine, input_data)
    original_score, original_rank = _rank_for(original, candidate.service_index)
    perturbations: list[tuple[str, IncidentInferenceInput]] = []
    incident_indices = [index for index, window in enumerate(input_data.windows) if window in input_data.incident_windows]

    for service_index in range(min(len(SERVICES), config.max_service_perturbations)):
        perturbations.append(
            (f"service:{SERVICES[service_index]}", _replace_windows(
                input_data,
                {index: _step_with_node_mask(input_data.windows[index].step, {service_index}) for index in incident_indices},
            ))
        )
    for modality in sorted(FEATURE_MODALITIES.values())[: config.max_modality_perturbations]:
        feature_indices = set(feature_indices_for_modalities({modality}))
        perturbations.append(
            (f"modality:{modality}", _replace_windows(
                input_data,
                {
                    index: _step_with_node_mask(
                        input_data.windows[index].step,
                        set(range(len(SERVICES))),
                        feature_indices,
                        recompute_observed=True,
                    )
                    for index in incident_indices
                },
            ))
        )
    for index in incident_indices[: config.max_window_perturbations]:
        perturbations.append(
            (f"window:{next(item.snapshot_id for item in input_data.windows if item is input_data.windows[index])}", _replace_windows(
                input_data, {index: _step_without_edges(input_data.windows[index].step)},
            ))
        )
    edge_count = 0
    for index in incident_indices:
        step = input_data.windows[index].step
        for edge_number in range(len(step.edge_values)):
            if edge_count >= config.max_edge_perturbations:
                break
            perturbations.append(
                (
                    f"edge:{SERVICES[step.edge_index[0][edge_number]]}->{SERVICES[step.edge_index[1][edge_number]]}:{next(item.snapshot_id for item in input_data.windows if item is input_data.windows[index])}",
                    _replace_windows(input_data, {index: _step_without_edges(step, edge_number)}),
                )
            )
            edge_count += 1
        if edge_count >= config.max_edge_perturbations:
            break

    records: list[AttributionRecord] = []
    for group, perturbed_input in perturbations:
        perturbed = _score(engine, perturbed_input)
        perturbed_score, perturbed_rank = _rank_for(perturbed, candidate.service_index)
        score_change = perturbed_score - original_score
        rank_change = perturbed_rank - original_rank
        records.append(
            AttributionRecord(
                candidate.service,
                candidate.service_index,
                original_score,
                original_rank,
                perturbed_score,
                perturbed_rank,
                score_change,
                rank_change,
                group,
                _interpretation(score_change, rank_change, group),
            )
        )
    return tuple(records)


def _dependency_evidence(input_data: IncidentInferenceInput, candidate: str) -> DependencyEvidence:
    candidate_index = SERVICES.index(candidate)
    edges: list[dict[str, Any]] = []
    paths: list[dict[str, Any]] = []
    for window in input_data.incident_windows:
        step = window.step
        edge_pairs = list(zip(step.edge_index[0], step.edge_index[1]))
        for edge_number, (source, target) in enumerate(edge_pairs):
            if source != candidate_index and target != candidate_index:
                continue
            measurements = []
            for channel, available in enumerate(step.edge_masks[edge_number]):
                measurements.append({
                    "channel_index": channel,
                    "available": bool(available),
                    "value": float(step.edge_values[edge_number][channel]) if available else None,
                    "value_space": _VALUE_SPACE,
                })
            edges.append({
                "window_id": window.snapshot_id,
                "source": SERVICES[source],
                "target": SERVICES[target],
                "direction": "caller_to_callee",
                "relationship": "observed_trace_dependency",
                "measurements": measurements,
                "analytical_cutoff_utc": step.analysis_cutoff_utc.isoformat(),
            })
        for left_number, (left_source, left_target) in enumerate(edge_pairs):
            for right_source, right_target in edge_pairs:
                if left_target == right_source and (left_target == candidate_index or left_source == candidate_index or right_target == candidate_index):
                    paths.append({
                        "window_id": window.snapshot_id,
                        "path": [SERVICES[left_source], SERVICES[left_target], SERVICES[right_target]],
                        "relationship": "observed_call_path",
                        "interpretation": "possible propagation path; not a causal proof",
                    })
    limitations = [
        "Only actual directed edges present in causal graph windows are reported.",
        "Propagation language describes observed call structure and risk, not causality.",
    ]
    if not edges:
        limitations.append("No observed dependency involving the top-ranked candidate was available.")
    return DependencyEvidence(candidate, tuple(edges), tuple(paths), tuple(limitations))


def _summary(result: InferenceResult, evidence: tuple[TelemetryEvidence, ...], attributions: tuple[AttributionRecord, ...], dependencies: DependencyEvidence) -> str:
    candidate = result.ranked_services[0].service
    available = sum(1 for item in evidence if item.incident_available and item.baseline_available)
    changed = sum(1 for item in attributions if item.signed_score_change != 0.0 or item.rank_change != 0)
    if available:
        evidence_text = f"{available} baseline-to-incident normalized telemetry comparisons are available for {candidate}."
    else:
        evidence_text = f"No complete baseline-to-incident telemetry comparison is available for {candidate}."
    sensitivity = f"{changed} bounded perturbations changed the fixed candidate score or rank." if changed else "No bounded perturbation changed the fixed candidate score or rank."
    dependency_text = (
        f"{len(dependencies.observed_edges)} observed dependency records involve the candidate."
        if dependencies.observed_edges
        else "No observed dependency record involves the candidate."
    )
    return f"Top-ranked candidate is {candidate}. {evidence_text} {sensitivity} {dependency_text} Results are model evidence, not causal proof or calibrated certainty."


def explain_inference(
    engine: Any,
    input_data: IncidentInferenceInput,
    result: InferenceResult | None = None,
    *,
    config: ExplanationConfig | None = None,
) -> InferenceExplanation:
    """Explain one operational result without labels or future observations."""
    selected = config or ExplanationConfig()
    result = result or engine.infer(input_data)
    if result.incident_id != input_data.incident_id or result.horizon_seconds != input_data.horizon_seconds:
        raise ExplainabilityError("RCA result does not match the operational input")
    candidates = tuple(item.service for item in result.ranked_services[: selected.top_k_candidates])
    evidence = _telemetry_evidence(input_data, candidates)
    attributions = _attributions(engine, input_data, result, selected)
    dependencies = _dependency_evidence(input_data, result.ranked_services[0].service)
    limitations = (
        "Values are normalized because this input does not carry verified raw units or inverse-transform metadata.",
        "Occlusion results measure frozen-model sensitivity and do not establish causation or calibrated probability.",
        "Ground-truth labels, fault configuration, phase labels and scenario metadata are not used.",
    )
    return InferenceExplanation(
        incident_id=input_data.incident_id,
        horizon_seconds=input_data.horizon_seconds,
        analytical_cutoff_utc=input_data.analytical_cutoff_utc,
        model_id=result.model_id,
        result_reference={
            "incident_id": result.incident_id,
            "horizon_seconds": result.horizon_seconds,
            "analytical_cutoff_utc": result.analytical_cutoff_utc.isoformat(),
            "model_id": result.model_id,
            "ranked_services": [item.to_dict() for item in result.ranked_services],
        },
        telemetry_evidence=evidence,
        attributions=attributions,
        dependency_evidence=dependencies,
        summary=_summary(result, evidence, attributions, dependencies),
        limitations=limitations,
    )
