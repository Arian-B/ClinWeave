from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts.audit_ml_dataset import audit_campaign
from scripts.balanced_campaign import build_balanced_plan, build_split_manifest
from scripts.prepare_ml_dataset import (
    PreparationError,
    finalize_staging,
    prepare_ml_dataset,
    promote_staging,
)
from clinweave.ml.contracts import BASE_NODE_FEATURES, EDGE_FEATURES, NODE_FEATURES


UTC = timezone.utc
SERVICES = ("auth", "billing", "ehr", "gateway", "lab", "pharmacy", "records-store")


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _feature_schema() -> dict[str, object]:
    return {
        "schema_version": "1.7.3",
        "node_features": list(BASE_NODE_FEATURES),
        "edge_features": list(EDGE_FEATURES),
        "derived_baseline_features": "baseline_delta_<feature> and baseline_ratio_<feature>",
    }


def _snapshot(snapshot_id: str, start: datetime, value: float) -> dict[str, object]:
    end = start + timedelta(seconds=20)
    features = {name: value for name in NODE_FEATURES}
    masks = {name: True for name in NODE_FEATURES}
    nodes = [
        {"id": service, "index": index, "features": features, "feature_mask": masks}
        for index, service in enumerate(SERVICES)
    ]
    return {
        "snapshot_id": snapshot_id,
        "window_start_utc": start.isoformat(),
        "window_end_utc": end.isoformat(),
        "metadata": {"analysis_cutoff_utc": end.isoformat()},
        "graph": {"nodes": nodes, "edges": [], "edge_index": []},
    }


def _scenario_fixture(root: Path, item: dict[str, object], index: int) -> None:
    scenario_id = str(item["scenario_id"])
    scenario = root / "scenarios" / scenario_id
    start = datetime(2027, 1, 1, tzinfo=UTC) + timedelta(days=index)
    snapshot_ids: list[str] = []
    for number in range(9):
        snapshot_start = start + timedelta(seconds=(number - 3) * 20)
        snapshot_id = f"{scenario_id}-snapshot-{number:02d}"
        snapshot_ids.append(snapshot_id)
        _write(
            root / "graph_dataset_1_7_3" / "scenarios" / scenario_id / "snapshots" / f"{snapshot_id}.json",
            _snapshot(snapshot_id, snapshot_start, 1.0 if number < 3 else 2.0),
        )
    labels = [
        {
            "snapshot_id": snapshot_id,
            "target_service": str(item["target_service"]),
            "fault_active": 3 <= number < 6,
            "fault_type": item["fault_type"],
            "severity": item["severity"],
        }
        for number, snapshot_id in enumerate(snapshot_ids)
    ]
    graph_scenario = root / "graph_dataset_1_7_3" / "scenarios" / scenario_id
    _write(graph_scenario / "labels" / "supervised_labels.json", {"labels": labels})
    _write(
        graph_scenario / "dataset_manifest.json",
        {
            "schema_version": "1.7.3",
            "scenario_id": scenario_id,
            "snapshot_count": 9,
            "window_seconds": 20.0,
            "quality_status": "complete",
            "ground_truth_separate_from_features": True,
            "graph_window_audit": {
                "phase_none_snapshot_count": 0,
                "snapshot_count": 9,
                "phases": [
                    {
                        "phase": phase,
                        "start_utc": (start + timedelta(seconds=phase_index * 60)).isoformat(),
                        "end_utc": (start + timedelta(seconds=(phase_index + 1) * 60)).isoformat(),
                        "full_window_count": 3,
                        "residual_seconds": 0.0,
                    }
                    for phase_index, phase in enumerate(("baseline", "fault-active", "recovery"))
                ],
            },
        },
    )

    phases = []
    for phase_index, phase in enumerate(("baseline", "fault-active", "recovery")):
        correlation_id = f"{scenario_id}-correlation-{phase_index}"
        phase_start = start + timedelta(seconds=phase_index * 60)
        phases.append(
            {
                "phase": phase,
                "status": "complete",
                "started_at_utc": phase_start.isoformat(),
                "ended_at_utc": (phase_start + timedelta(seconds=60)).isoformat(),
                "results": [
                    {
                        "correlation_id": correlation_id,
                        "status_code": 200,
                        "success": True,
                        "started_at_utc": phase_start.isoformat(),
                        "duration_ms": 1.0,
                    }
                ],
            }
        )
        for modality in ("prometheus", "tempo", "loki"):
            _write(scenario / "raw_telemetry" / phase / f"{modality}.json", {"traces": [], "results": []})
    _write(scenario / "observations" / "workflow_results.json", {"phases": phases})
    _write(
        scenario / "ground_truth" / "incident_manifest.json",
        {
            "scenario_id": scenario_id,
            "run_id": f"{scenario_id}-run",
            "execution": {
                "fault_activated_at_utc": (start + timedelta(seconds=60)).isoformat(),
                "fault_cleared_at_utc": (start + timedelta(seconds=120)).isoformat(),
            },
        },
    )
    _write(
        scenario / "metadata" / "collection_metadata.json",
        {
            "execution_status": "complete",
            "telemetry_quality_status": "complete",
            "dataset_eligible": True,
            "phases": [{"phase": phase, "status": "complete"} for phase in ("baseline", "fault-active", "recovery")],
        },
    )
    hashes = {}
    for path in sorted((scenario / "raw_telemetry").rglob("*.json")):
        hashes[str(path.relative_to(scenario)).replace("\\", "/")] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write(scenario / "metadata" / "raw_artifact_hashes.json", hashes)


@pytest.fixture()
def synthetic_campaign(tmp_path: Path) -> Path:
    campaign_id = "synthetic-final"
    plan = build_balanced_plan(campaign_id, 20270107)
    split = build_split_manifest(campaign_id, plan, 20270107)
    root = tmp_path / "campaign"
    _write(root / "graph_dataset_1_7_3" / "feature_schema.json", _feature_schema())
    for index, item in enumerate(plan):
        _scenario_fixture(root, item, index)
    progress = [
        {
            "scenario_id": item["scenario_id"],
            "execution_status": "complete",
            "dataset_eligible": True,
            "collection_status": "complete",
            "telemetry_quality_status": "complete",
            "audit": {"fault_activation_verified": True, "fault_cleanup_verified": True},
        }
        for item in plan
    ]
    _write(
        root / "campaign_manifest.json",
        {
            "campaign_id": campaign_id,
            "campaign_purpose": "final",
            "plan": plan,
            "progress": progress,
        },
    )
    _write(root / "experiment_split_manifest.json", split)
    return root


def test_end_to_end_preparation_preserves_contracts_and_counts(synthetic_campaign: Path, tmp_path: Path) -> None:
    output = tmp_path / "ml-dataset"
    manifest = prepare_ml_dataset(synthetic_campaign, output)

    assert manifest["sample_counts"] == {"train": 189, "validation": 63, "test": 63}
    assert (output / "normalization" / "training_baseline_stats.json").exists()
    assert len(list((output / "train" / "samples").glob("*.json"))) == 189
    assert len(list((output / "labels" / "test").glob("*.json"))) == 63
    sample = json.loads(next((output / "train" / "samples").glob("*.json")).read_text())
    assert "target_service" not in sample and "fault_type" not in sample
    assert "node_masks" in sample["steps"][0]
    assert len(sample["steps"][0]["node_features"]) == 7
    assert len(sample["steps"][0]["node_features"][0]) == 60


def test_incomplete_campaign_is_rejected(synthetic_campaign: Path, tmp_path: Path) -> None:
    manifest_path = synthetic_campaign / "campaign_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["progress"][0]["dataset_eligible"] = False
    _write(manifest_path, manifest)

    with pytest.raises(PreparationError, match="integrity audit failed"):
        prepare_ml_dataset(synthetic_campaign, tmp_path / "out")


def test_hash_mismatch_is_rejected(synthetic_campaign: Path, tmp_path: Path) -> None:
    raw = next((synthetic_campaign / "scenarios").glob("*/raw_telemetry/baseline/loki.json"))
    raw.write_text('{"tampered": true}\n', encoding="utf-8")

    with pytest.raises(PreparationError, match="integrity audit failed"):
        prepare_ml_dataset(synthetic_campaign, tmp_path / "out")


def test_train_only_normalization_and_qualification_attempt_exclusion(synthetic_campaign: Path, tmp_path: Path) -> None:
    _write(synthetic_campaign / "attempts" / "failed-attempt" / "evidence.json", {"failed": True})
    output = tmp_path / "out"
    prepare_ml_dataset(synthetic_campaign, output)
    stats = json.loads((output / "normalization" / "training_baseline_stats.json").read_text())
    assert stats["fitting_scope"] == "training_incident_baseline_only"
    assert all("qualification" not in incident for incident in stats["source_incident_ids"])
    assert not (output / "attempts").exists()


def test_invalid_temporal_graph_is_rejected(synthetic_campaign: Path, tmp_path: Path) -> None:
    snapshot = next((synthetic_campaign / "graph_dataset_1_7_3" / "scenarios").glob("*/snapshots/*.json"))
    payload = json.loads(snapshot.read_text())
    payload["metadata"]["analysis_cutoff_utc"] = (datetime(2030, 1, 1, tzinfo=UTC)).isoformat()
    _write(snapshot, payload)

    report = audit_campaign(synthetic_campaign)
    assert not report["passed"]
    assert any(issue["code"] == "invalid_snapshot" for issue in report["issues"])
    with pytest.raises(PreparationError, match="integrity audit failed"):
        prepare_ml_dataset(synthetic_campaign, tmp_path / "out")


def test_qualification_and_partition_overlap_are_rejected(synthetic_campaign: Path, tmp_path: Path) -> None:
    campaign_path = synthetic_campaign / "campaign_manifest.json"
    campaign = json.loads(campaign_path.read_text())
    campaign["campaign_purpose"] = "qualification"
    _write(campaign_path, campaign)
    with pytest.raises(PreparationError, match="integrity audit failed"):
        prepare_ml_dataset(synthetic_campaign, tmp_path / "qualification-out")

    campaign["campaign_purpose"] = "final"
    _write(campaign_path, campaign)
    split_path = synthetic_campaign / "experiment_split_manifest.json"
    split = json.loads(split_path.read_text())
    split["splits"]["validation"][0] = split["splits"]["train"][0]
    _write(split_path, split)
    with pytest.raises(PreparationError, match="integrity audit failed"):
        prepare_ml_dataset(synthetic_campaign, tmp_path / "overlap-out")


def test_preparation_is_deterministic(synthetic_campaign: Path, tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    prepare_ml_dataset(synthetic_campaign, first)
    prepare_ml_dataset(synthetic_campaign, second)
    first_files = sorted(path.relative_to(first) for path in first.rglob("*.json"))
    second_files = sorted(path.relative_to(second) for path in second.rglob("*.json"))
    assert first_files == second_files
    assert all((first / path).read_bytes() == (second / path).read_bytes() for path in first_files)


def test_existing_output_is_never_overwritten(synthetic_campaign: Path, tmp_path: Path) -> None:
    output = tmp_path / "out"
    output.mkdir()
    marker = output / "marker.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(PreparationError, match="refusing to overwrite"):
        prepare_ml_dataset(synthetic_campaign, output)
    assert marker.read_text(encoding="utf-8") == "keep"


def _completed_staging(synthetic_campaign: Path, tmp_path: Path) -> Path:
    generated = tmp_path / "generated"
    prepare_ml_dataset(synthetic_campaign, generated)
    staging = tmp_path / "completed.tmp"
    generated.rename(staging)
    return staging


def test_promotion_retries_transient_windows_lock_without_overwrite(
    synthetic_campaign: Path, tmp_path: Path, monkeypatch
) -> None:
    staging = _completed_staging(synthetic_campaign, tmp_path)
    destination = tmp_path / "final"
    original_rename = Path.rename
    attempts = {"count": 0}

    def flaky_rename(source: Path, target: Path) -> Path:
        if source == staging and attempts["count"] < 2:
            attempts["count"] += 1
            raise PermissionError(5, "simulated Windows sharing violation")
        return original_rename(source, target)

    monkeypatch.setattr(Path, "rename", flaky_rename)
    report = promote_staging(staging, destination, retry_delay_seconds=0, sleep=lambda _: None)

    assert report["sample_counts"] == {"train": 189, "validation": 63, "test": 63}
    assert attempts["count"] == 2
    assert destination.is_dir()
    assert not staging.exists()


def test_promotion_preserves_existing_destination_and_staging(
    synthetic_campaign: Path, tmp_path: Path
) -> None:
    staging = _completed_staging(synthetic_campaign, tmp_path)
    destination = tmp_path / "final"
    destination.mkdir()
    marker = destination / "do-not-overwrite.txt"
    marker.write_text("preserve", encoding="utf-8")

    with pytest.raises(PreparationError, match="refusing to overwrite"):
        promote_staging(staging, destination, retry_delay_seconds=0, sleep=lambda _: None)
    assert staging.is_dir()
    assert marker.read_text(encoding="utf-8") == "preserve"


def test_incomplete_staging_is_rejected_without_promotion(tmp_path: Path) -> None:
    staging = tmp_path / "incomplete.tmp"
    staging.mkdir()
    (staging / "quality_report.json").write_text(
        json.dumps({"passed": False, "integrity_audit_passed": False, "counts": {}}), encoding="utf-8"
    )
    destination = tmp_path / "final"

    with pytest.raises(PreparationError, match="staging"):
        promote_staging(staging, destination, retry_delay_seconds=0, sleep=lambda _: None)
    assert staging.is_dir()
    assert not destination.exists()


def test_finalize_completed_staging_skips_recomputation(
    synthetic_campaign: Path, tmp_path: Path
) -> None:
    staging = _completed_staging(synthetic_campaign, tmp_path)
    destination = tmp_path / "finalized"
    report = finalize_staging(synthetic_campaign, destination, staging, retry_delay_seconds=0, sleep=lambda _: None)

    assert report["campaign_id"] == "synthetic-final"
    assert destination.is_dir()
    assert not staging.exists()
