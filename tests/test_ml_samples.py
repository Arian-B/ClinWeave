from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

from clinweave.ml.contracts import MLGraphSnapshot, SnapshotTimestamps, empty_node
from clinweave.ml.leakage_audit import audit_sample, audit_samples
from clinweave.ml.samples import build_causal_samples
from clinweave.ml.split_loader import ValidatedSplitManifest


START = datetime(2026, 12, 27, tzinfo=timezone.utc)


def _split() -> ValidatedSplitManifest:
    assignments = {f"incident-{index:03d}": "train" for index in range(105)}
    return ValidatedSplitManifest(
        campaign_id="final-campaign",
        campaign_purpose="final",
        assignments=assignments,
        counts={"train": 63, "validation": 21, "test": 21},
        training_eligible=True,
    )


def _snapshot(number: int, start: datetime, end: datetime, *, cutoff: datetime | None = None) -> MLGraphSnapshot:
    return MLGraphSnapshot(
        snapshot_id=f"snapshot-{number}",
        timestamps=SnapshotTimestamps(start, end, cutoff or end),
        nodes=tuple(empty_node(service, index) for service, index in (
            ("auth", 0), ("billing", 1), ("ehr", 2), ("gateway", 3),
            ("lab", 4), ("pharmacy", 5), ("records-store", 6),
        )),
        edges=(),
    )


def _timeline(*, baseline_count: int = 3, include_recovery: bool = True) -> list[MLGraphSnapshot]:
    snapshots = []
    for index in range(baseline_count):
        end = START - timedelta(seconds=(baseline_count - index - 1) * 20)
        snapshots.append(_snapshot(index, end - timedelta(seconds=20), end))
    for index in range(3):
        start = START + timedelta(seconds=index * 20)
        snapshots.append(_snapshot(baseline_count + index, start, start + timedelta(seconds=20)))
    if include_recovery:
        snapshots.append(_snapshot(baseline_count + 3, START + timedelta(seconds=60), START + timedelta(seconds=80)))
    return snapshots


def test_builds_20_40_60_sequences_with_three_baseline_snapshots() -> None:
    report = build_causal_samples(
        _timeline(),
        incident_id="incident-000",
        incident_trigger_utc=START,
        split_manifest=_split(),
    )

    assert not report.failures
    assert [sample.metadata.horizon_seconds for sample in report.samples] == [20, 40, 60]
    assert [len(sample.model_sequence) for sample in report.samples] == [4, 5, 6]
    assert all(sample.metadata.split == "train" for sample in report.samples)


def test_future_and_recovery_snapshots_are_not_selected() -> None:
    report = build_causal_samples(
        _timeline(include_recovery=True),
        incident_id="incident-000",
        incident_trigger_utc=START,
        split_manifest=_split(),
        horizons_seconds=(60,),
    )

    sample = report.samples[0]
    assert sample.metadata.incident_snapshot_ids == ("snapshot-3", "snapshot-4", "snapshot-5")
    assert "snapshot-6" not in sample.metadata.incident_snapshot_ids


def test_missing_required_window_is_reported_not_dropped() -> None:
    timeline = _timeline(include_recovery=False)
    timeline.pop(4)  # remove the 20-40 second window

    report = build_causal_samples(
        timeline,
        incident_id="incident-000",
        incident_trigger_utc=START,
        split_manifest=_split(),
    )

    assert [sample.metadata.horizon_seconds for sample in report.samples] == [20]
    assert {failure.horizon_seconds for failure in report.failures} == {40, 60}
    assert all(failure.code in {"incident_window_gap", "incomplete_incident_window"} for failure in report.failures)


def test_invalid_future_analysis_cutoff_is_reported() -> None:
    timeline = _timeline(include_recovery=False)
    invalid = timeline[3]
    timeline[3] = _snapshot(
        3,
        invalid.timestamps.window_start_utc,
        invalid.timestamps.window_end_utc,
        cutoff=START + timedelta(seconds=21),
    )

    report = build_causal_samples(
        timeline,
        incident_id="incident-000",
        incident_trigger_utc=START,
        split_manifest=_split(),
        horizons_seconds=(20,),
    )

    assert not report.samples
    assert report.failures[0].code == "missing_incident_windows"


def test_duplicate_and_out_of_order_snapshots_are_quality_failures() -> None:
    timeline = _timeline(include_recovery=False)
    duplicate = timeline[3]
    report = build_causal_samples(
        [timeline[0], timeline[1], timeline[2], duplicate, duplicate, *timeline[4:]],
        incident_id="incident-000",
        incident_trigger_utc=START,
        split_manifest=_split(),
    )
    assert not report.samples
    assert any(failure.code == "duplicate_snapshot" for failure in report.failures)

    out_of_order = [timeline[0], timeline[1], timeline[2], timeline[4], timeline[3], timeline[5]]
    report = build_causal_samples(
        out_of_order,
        incident_id="incident-000",
        incident_trigger_utc=START,
        split_manifest=_split(),
    )
    assert not report.samples
    assert any(failure.code == "out_of_order_snapshot" for failure in report.failures)


def test_variable_length_baseline_history_is_supported() -> None:
    report = build_causal_samples(
        _timeline(baseline_count=1, include_recovery=False),
        incident_id="incident-000",
        incident_trigger_utc=START,
        split_manifest=_split(),
        horizons_seconds=(20,),
    )

    assert not report.failures
    assert len(report.samples[0].model_sequence) == 2
    assert any(warning.code == "short_baseline_history" for warning in report.warnings)


def test_live_trigger_api_does_not_require_phase_labels() -> None:
    report = build_causal_samples(
        _timeline(include_recovery=False),
        incident_id="incident-000",
        incident_trigger_utc=START,
        split_manifest=_split(),
        horizons_seconds=(20,),
    )

    assert not report.failures
    assert all(not hasattr(snapshot, "phase") for snapshot in report.samples[0].model_sequence)


def test_partition_and_ground_truth_are_outside_model_features() -> None:
    report = build_causal_samples(
        _timeline(include_recovery=False),
        incident_id="incident-000",
        incident_trigger_utc=START,
        split_manifest=_split(),
        horizons_seconds=(20,),
    )
    sample = report.samples[0]
    audited = audit_sample(sample, _split())
    assert audited.passed
    assert sample.metadata.split == "train"
    assert "target_service" not in vars(sample.model_sequence[0])

    tampered = replace(sample, metadata=replace(sample.metadata, split="test"))
    assert not audit_sample(tampered, _split()).passed


def test_audit_samples_rejects_duplicate_sample_keys() -> None:
    report = build_causal_samples(
        _timeline(include_recovery=False),
        incident_id="incident-000",
        incident_trigger_utc=START,
        split_manifest=_split(),
        horizons_seconds=(20,),
    )
    audit = audit_samples((report.samples[0], report.samples[0]), _split())
    assert not audit.passed
    assert any(issue.code == "duplicate_sample" for issue in audit.issues)


def test_ineligible_campaign_is_reported() -> None:
    split = replace(_split(), campaign_purpose="qualification", training_eligible=False)
    report = build_causal_samples(
        _timeline(include_recovery=False),
        incident_id="incident-000",
        incident_trigger_utc=START,
        split_manifest=split,
        horizons_seconds=(20,),
    )
    assert not report.samples
    assert report.failures[0].code == "ineligible_campaign"
