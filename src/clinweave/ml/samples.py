"""Causal temporal RCA sample construction without tensor dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable

from .contracts import MLGraphSnapshot, SupervisedLabel
from .inventory import SERVICE_INDEX
from .split_loader import ValidatedSplitManifest


DEFAULT_HORIZONS_SECONDS: tuple[int, ...] = (20, 40, 60)


@dataclass(frozen=True)
class SampleQualityFailure:
    """A non-silent reason a requested RCA sample was not produced."""

    code: str
    message: str
    horizon_seconds: int | None = None


@dataclass(frozen=True)
class SampleMetadata:
    """Bookkeeping kept outside model input features."""

    incident_id: str
    split: str
    incident_trigger_utc: datetime
    cutoff_utc: datetime
    horizon_seconds: int
    baseline_snapshot_ids: tuple[str, ...]
    incident_snapshot_ids: tuple[str, ...]


@dataclass(frozen=True)
class CausalRCASample:
    """A sequence of graph records plus separate metadata and optional label."""

    model_sequence: tuple[MLGraphSnapshot, ...]
    metadata: SampleMetadata
    label: SupervisedLabel | None = None


@dataclass(frozen=True)
class SampleBuildReport:
    samples: tuple[CausalRCASample, ...]
    failures: tuple[SampleQualityFailure, ...]
    warnings: tuple[SampleQualityFailure, ...]


def _utc(value: datetime, field: str) -> datetime:
    if value.tzinfo is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _input_failures(snapshots: tuple[MLGraphSnapshot, ...]) -> tuple[SampleQualityFailure, ...]:
    failures: list[SampleQualityFailure] = []
    ids = [snapshot.snapshot_id for snapshot in snapshots]
    duplicates = sorted({snapshot_id for snapshot_id in ids if ids.count(snapshot_id) > 1})
    if duplicates:
        failures.append(SampleQualityFailure("duplicate_snapshot", f"duplicate snapshot IDs: {duplicates}"))
    for previous, current in zip(snapshots, snapshots[1:]):
        if current.timestamps.window_start_utc < previous.timestamps.window_start_utc:
            failures.append(SampleQualityFailure("out_of_order_snapshot", "snapshots are not chronologically ordered"))
            break
    return tuple(failures)


def _contiguous_incident_windows(
    candidates: list[MLGraphSnapshot],
    trigger: datetime,
    cutoff: datetime,
    horizon_seconds: int,
) -> tuple[list[MLGraphSnapshot], SampleQualityFailure | None]:
    selected = [
        snapshot
        for snapshot in candidates
        if snapshot.timestamps.window_start_utc >= trigger
        and snapshot.timestamps.window_end_utc <= cutoff
        and snapshot.timestamps.analysis_cutoff_utc <= cutoff
    ]
    if not selected:
        return [], SampleQualityFailure(
            "missing_incident_windows",
            "no complete incident snapshot is available through the requested cutoff",
            horizon_seconds,
        )
    selected.sort(key=lambda snapshot: snapshot.timestamps.window_start_utc)
    if selected[0].timestamps.window_start_utc != trigger:
        return [], SampleQualityFailure(
            "incident_window_gap",
            "incident snapshots do not begin at the supplied trigger",
            horizon_seconds,
        )
    for previous, current in zip(selected, selected[1:]):
        if current.timestamps.window_start_utc != previous.timestamps.window_end_utc:
            return [], SampleQualityFailure(
                "incident_window_gap",
                "incident snapshots contain a gap or overlap before the requested cutoff",
                horizon_seconds,
            )
    if selected[-1].timestamps.window_end_utc != cutoff:
        return [], SampleQualityFailure(
            "incomplete_incident_window",
            "incident snapshots do not cover the complete requested horizon",
            horizon_seconds,
        )
    return selected, None


def build_causal_samples(
    snapshots: Iterable[MLGraphSnapshot],
    *,
    incident_id: str,
    incident_trigger_utc: datetime,
    split_manifest: ValidatedSplitManifest,
    horizons_seconds: Iterable[int] = DEFAULT_HORIZONS_SECONDS,
    labels_by_horizon: dict[int, SupervisedLabel] | None = None,
    max_baseline_snapshots: int = 3,
) -> SampleBuildReport:
    """Build causal sequences for the requested post-trigger horizons.

    The trigger is an externally supplied operational event. In controlled
    offline experiments it may be the recorded incident-start timestamp, but
    this function never reads or requires phase labels.
    """

    trigger = _utc(incident_trigger_utc, "incident_trigger_utc")
    if max_baseline_snapshots < 0:
        raise ValueError("max_baseline_snapshots cannot be negative")
    horizons = tuple(horizons_seconds)
    if not horizons or any(horizon <= 0 for horizon in horizons) or tuple(sorted(set(horizons))) != horizons:
        raise ValueError("horizons must be positive, unique and sorted")
    partition = split_manifest.assignments.get(incident_id)
    if partition is None:
        return SampleBuildReport(
            (),
            (SampleQualityFailure("unknown_incident", f"incident is absent from the split manifest: {incident_id}"),),
            (),
        )
    if not split_manifest.training_eligible:
        return SampleBuildReport(
            (),
            (SampleQualityFailure("ineligible_campaign", "campaign is not eligible for final ML samples"),),
            (),
        )

    ordered = tuple(snapshots)
    failures = list(_input_failures(ordered))
    if failures:
        return SampleBuildReport((), tuple(failures), ())
    baseline = [snapshot for snapshot in ordered if snapshot.timestamps.window_end_utc <= trigger]
    baseline = baseline[-max_baseline_snapshots:] if max_baseline_snapshots else []
    warnings: list[SampleQualityFailure] = []
    if len(baseline) < max_baseline_snapshots:
        warnings.append(
            SampleQualityFailure(
                "short_baseline_history",
                f"only {len(baseline)} of {max_baseline_snapshots} baseline snapshots are available",
            )
        )

    samples: list[CausalRCASample] = []
    incident_candidates = list(ordered)
    for horizon in horizons:
        cutoff = trigger + timedelta(seconds=horizon)
        incident_windows, failure = _contiguous_incident_windows(
            incident_candidates, trigger, cutoff, horizon
        )
        if failure is not None:
            failures.append(failure)
            continue
        label = (labels_by_horizon or {}).get(horizon)
        if label is not None and label.target_service not in SERVICE_INDEX:
            failures.append(
                SampleQualityFailure("invalid_label", f"unknown label target service: {label.target_service}", horizon)
            )
            continue
        sequence = tuple(baseline) + tuple(incident_windows)
        samples.append(
            CausalRCASample(
                model_sequence=sequence,
                metadata=SampleMetadata(
                    incident_id=incident_id,
                    split=partition,
                    incident_trigger_utc=trigger,
                    cutoff_utc=cutoff,
                    horizon_seconds=horizon,
                    baseline_snapshot_ids=tuple(snapshot.snapshot_id for snapshot in baseline),
                    incident_snapshot_ids=tuple(snapshot.snapshot_id for snapshot in incident_windows),
                ),
                label=label,
            )
        )
    return SampleBuildReport(tuple(samples), tuple(failures), tuple(warnings))
