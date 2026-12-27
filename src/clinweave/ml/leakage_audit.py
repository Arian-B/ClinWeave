"""Leakage and partition audits for causal RCA samples."""

from __future__ import annotations

from dataclasses import dataclass

from .samples import CausalRCASample
from .split_loader import ValidatedSplitManifest


@dataclass(frozen=True)
class LeakageIssue:
    code: str
    message: str


@dataclass(frozen=True)
class LeakageAudit:
    passed: bool
    issues: tuple[LeakageIssue, ...]


FORBIDDEN_MODEL_FIELDS = {
    "phase",
    "target_service",
    "fault_type",
    "severity",
    "correlation_id",
    "run_id",
    "scenario_id",
    "ground_truth_metadata",
}


def audit_sample(sample: CausalRCASample, split_manifest: ValidatedSplitManifest) -> LeakageAudit:
    issues: list[LeakageIssue] = []
    metadata = sample.metadata
    assigned = split_manifest.assignments.get(metadata.incident_id)
    if assigned != metadata.split:
        issues.append(LeakageIssue("partition_mismatch", "sample partition differs from incident split assignment"))
    if not sample.model_sequence:
        issues.append(LeakageIssue("empty_sequence", "model sequence is empty"))
    ids = [snapshot.snapshot_id for snapshot in sample.model_sequence]
    if len(ids) != len(set(ids)):
        issues.append(LeakageIssue("duplicate_snapshot", "model sequence contains duplicate snapshot IDs"))
    expected_ids = list(metadata.baseline_snapshot_ids) + list(metadata.incident_snapshot_ids)
    if ids != expected_ids:
        issues.append(LeakageIssue("sequence_metadata_mismatch", "sequence IDs do not match sample metadata"))
    model_fields = set(vars(sample.model_sequence[0])) if sample.model_sequence else set()
    leaked_fields = sorted(model_fields.intersection(FORBIDDEN_MODEL_FIELDS))
    if leaked_fields:
        issues.append(LeakageIssue("forbidden_feature_field", f"forbidden fields present: {leaked_fields}"))
    previous_start = None
    for snapshot in sample.model_sequence:
        timestamps = snapshot.timestamps
        if previous_start is not None and timestamps.window_start_utc < previous_start:
            issues.append(LeakageIssue("out_of_order_snapshot", "model sequence is not chronological"))
        previous_start = timestamps.window_start_utc
        if timestamps.window_end_utc > metadata.cutoff_utc:
            issues.append(LeakageIssue("future_window", "snapshot window ends after the RCA cutoff"))
        if timestamps.analysis_cutoff_utc > metadata.cutoff_utc:
            issues.append(LeakageIssue("future_analysis_cutoff", "analysis cutoff is after the RCA cutoff"))
        if snapshot.snapshot_id in metadata.baseline_snapshot_ids and timestamps.window_end_utc > metadata.incident_trigger_utc:
            issues.append(LeakageIssue("baseline_after_trigger", "baseline snapshot extends beyond the incident trigger"))
        if snapshot.snapshot_id in metadata.incident_snapshot_ids and timestamps.window_start_utc < metadata.incident_trigger_utc:
            issues.append(LeakageIssue("incident_before_trigger", "incident snapshot begins before the supplied trigger"))
    if metadata.cutoff_utc < metadata.incident_trigger_utc:
        issues.append(LeakageIssue("invalid_cutoff", "RCA cutoff precedes incident trigger"))
    if sample.label is not None and sample.label.target_service not in {node.service for node in sample.model_sequence[0].nodes}:
        issues.append(LeakageIssue("invalid_label", "label target is not in the canonical node inventory"))
    return LeakageAudit(not issues, tuple(issues))


def audit_samples(samples: tuple[CausalRCASample, ...], split_manifest: ValidatedSplitManifest) -> LeakageAudit:
    issues: list[LeakageIssue] = []
    seen: set[tuple[str, int]] = set()
    for sample in samples:
        key = (sample.metadata.incident_id, sample.metadata.horizon_seconds)
        if key in seen:
            issues.append(LeakageIssue("duplicate_sample", f"duplicate sample: {key}"))
        seen.add(key)
        issues.extend(audit_sample(sample, split_manifest).issues)
    return LeakageAudit(not issues, tuple(issues))
