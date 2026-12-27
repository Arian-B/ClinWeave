from __future__ import annotations

import json
from pathlib import Path

import pytest

from clinweave.ml.contracts import ALL_EDGE_FEATURES, NODE_FEATURES
from clinweave.ml.graph_loader import GraphSnapshotError, load_graph_snapshot
from clinweave.ml.inventory import SERVICE_INDEX, SERVICES
from clinweave.ml.split_loader import SplitManifestError, load_split_manifest


ROOT = Path(__file__).resolve().parents[1]
QUALIFICATION = ROOT / "artifacts" / "datasets" / "checkpoint-1-7-3-qualification"


def _feature_record(names: tuple[str, ...], value: float | None = 1.0, observed: bool = True) -> dict:
    return {
        "features": {name: value for name in names},
        "feature_mask": {name: observed for name in names},
    }


def _snapshot(*, node_ids: tuple[str, ...] = ("auth",), edge: bool = False) -> dict:
    nodes = []
    for service in node_ids:
        record = {"id": service, "index": SERVICE_INDEX[service]}
        record.update(_feature_record(NODE_FEATURES))
        nodes.append(record)
    edges = []
    edge_index = []
    if edge:
        record = {
            "source": "gateway",
            "target": "auth",
            "source_index": SERVICE_INDEX["gateway"],
            "target_index": SERVICE_INDEX["auth"],
        }
        record.update(_feature_record(ALL_EDGE_FEATURES, value=2.0))
        edges.append(record)
        edge_index.append([SERVICE_INDEX["gateway"], SERVICE_INDEX["auth"]])
    return {
        "snapshot_id": "snapshot-1",
        "window_start_utc": "2026-12-27T00:00:00+00:00",
        "window_end_utc": "2026-12-27T00:00:20+00:00",
        "metadata": {"analysis_cutoff_utc": "2026-12-27T00:00:20+00:00", "phase": "fault-active"},
        "graph": {"nodes": nodes, "edges": edges, "edge_index": edge_index},
    }


def _write_json(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_inventory_is_explicit_and_contains_no_topology() -> None:
    assert SERVICES == ("auth", "billing", "ehr", "gateway", "lab", "pharmacy", "records-store")
    assert SERVICE_INDEX == {service: index for index, service in enumerate(SERVICES)}


def test_loader_reads_qualification_schema_and_materializes_all_nodes() -> None:
    snapshots = sorted((QUALIFICATION / "graph_dataset_1_7_3" / "scenarios").glob("*/snapshots/*.json"))
    schema_path = QUALIFICATION / "graph_dataset_1_7_3" / "feature_schema.json"
    assert snapshots and schema_path.exists()

    snapshot = load_graph_snapshot(snapshots[0], feature_schema=json.loads(schema_path.read_text(encoding="utf-8")))

    assert tuple(node.service for node in snapshot.nodes) == SERVICES
    assert snapshot.node_count == 7
    assert all(node.observed for node in snapshot.nodes)
    assert snapshot.timestamps.analysis_cutoff_utc <= snapshot.timestamps.window_end_utc
    assert snapshot.edge_index


def test_loader_materializes_missing_services_without_inventing_edges() -> None:
    snapshot = load_graph_snapshot(_snapshot())

    assert snapshot.node_count == 7
    missing = next(node for node in snapshot.nodes if node.service == "gateway")
    assert missing.observed is False
    assert all(value is None for value in missing.values)
    assert all(mask is False for mask in missing.masks)
    assert snapshot.observed_node_mask[SERVICE_INDEX["gateway"]] is False
    assert len(snapshot.node_values) == 7
    assert len(snapshot.node_masks) == 7
    assert snapshot.edges == ()


def test_loader_preserves_observed_edge_direction() -> None:
    snapshot = load_graph_snapshot(_snapshot(node_ids=("auth", "gateway"), edge=True))

    assert snapshot.edge_index == ((SERVICE_INDEX["gateway"], SERVICE_INDEX["auth"]),)
    assert len(snapshot.edge_values) == 1
    assert len(snapshot.edge_masks) == 1


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda payload: payload["graph"]["nodes"].append({"id": "unknown", "index": 99}), "unknown service"),
        (lambda payload: payload["graph"]["nodes"][0].update(index=99), "index mismatch"),
        (lambda payload: payload["graph"]["nodes"][0]["features"].update(request_rate=None), "cannot be observed"),
    ],
)
def test_loader_rejects_malformed_records(mutate, message) -> None:
    payload = _snapshot()
    mutate(payload)

    with pytest.raises(GraphSnapshotError, match=message):
        load_graph_snapshot(payload)


def _split_payload(campaign_id: str = "final-campaign") -> dict:
    ids = [f"incident-{index:03d}" for index in range(105)]
    return {
        "schema_version": "1.7.2",
        "campaign_id": campaign_id,
        "unit_of_split": "incident",
        "all_windows_from_an_incident_share_one_split": True,
        "counts": {"train": 63, "validation": 21, "test": 21},
        "splits": {"train": ids[:63], "validation": ids[63:84], "test": ids[84:]},
        "pilot_exclusion": {"excluded_campaign_ids": ["pilot-001"]},
    }


def test_split_loader_accepts_final_campaign_and_returns_assignments(tmp_path: Path) -> None:
    split_path = _write_json(tmp_path / "split.json", _split_payload())
    campaign_path = _write_json(
        tmp_path / "campaign.json", {"campaign_id": "final-campaign", "campaign_purpose": "final"}
    )

    manifest = load_split_manifest(split_path, campaign_path)

    assert manifest.training_eligible is True
    assert manifest.counts == {"train": 63, "validation": 21, "test": 21}
    assert manifest.assignments["incident-000"] == "train"
    assert manifest.assignments["incident-104"] == "test"


def test_qualification_manifest_can_be_schema_checked_but_not_training_eligible(tmp_path: Path) -> None:
    split_path = _write_json(tmp_path / "split.json", _split_payload("qualification-campaign"))
    campaign_path = _write_json(
        tmp_path / "campaign.json", {"campaign_id": "qualification-campaign", "campaign_purpose": "qualification"}
    )

    with pytest.raises(SplitManifestError, match="not eligible"):
        load_split_manifest(split_path, campaign_path)
    manifest = load_split_manifest(split_path, campaign_path, allow_qualification_schema=True)
    assert manifest.training_eligible is False


def test_split_loader_rejects_duplicate_incident_membership(tmp_path: Path) -> None:
    payload = _split_payload()
    payload["splits"]["validation"][0] = payload["splits"]["train"][0]
    split_path = _write_json(tmp_path / "split.json", payload)
    campaign_path = _write_json(tmp_path / "campaign.json", {"campaign_id": "final-campaign", "campaign_purpose": "final"})

    with pytest.raises(SplitManifestError, match="multiple partitions"):
        load_split_manifest(split_path, campaign_path)


def test_existing_qualification_split_is_not_training_eligible() -> None:
    manifest = load_split_manifest(
        QUALIFICATION / "experiment_split_manifest.json",
        QUALIFICATION / "campaign_manifest.json",
        allow_qualification_schema=True,
    )

    assert manifest.campaign_purpose == "qualification"
    assert manifest.training_eligible is False
