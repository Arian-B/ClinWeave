"""Load existing graph snapshot JSON without numerical/ML dependencies."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .contracts import (
    NODE_FEATURES,
    EdgeFeatures,
    MLGraphSnapshot,
    NodeFeatures,
    SnapshotTimestamps,
    empty_node,
    expected_edge_feature_names,
    expected_node_feature_names,
    validate_inventory_shape,
)
from .inventory import SERVICE_INDEX


class GraphSnapshotError(ValueError):
    """Raised when a graph snapshot cannot satisfy the ML data contract."""


def _utc_timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, str):
        raise GraphSnapshotError(f"{field} must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise GraphSnapshotError(f"{field} is not a valid timestamp") from exc
    if parsed.tzinfo is None:
        raise GraphSnapshotError(f"{field} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _feature_vector(record: dict[str, Any], names: tuple[str, ...], context: str) -> tuple[tuple[float | None, ...], tuple[bool, ...]]:
    values = record.get("features")
    masks = record.get("feature_mask")
    if not isinstance(values, dict) or not isinstance(masks, dict):
        raise GraphSnapshotError(f"{context} requires features and feature_mask objects")
    if set(values) != set(names) or set(masks) != set(names):
        raise GraphSnapshotError(f"{context} feature names do not match the declared schema")
    output: list[float | None] = []
    output_masks: list[bool] = []
    for name in names:
        value = values[name]
        mask = masks[name]
        if not isinstance(mask, bool):
            raise GraphSnapshotError(f"{context}.{name} mask must be boolean")
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise GraphSnapshotError(f"{context}.{name} value must be numeric or null")
        if mask and value is None:
            raise GraphSnapshotError(f"{context}.{name} cannot be observed while null")
        if not mask and value is not None:
            raise GraphSnapshotError(f"{context}.{name} cannot contain a value with a false mask")
        output.append(float(value) if value is not None else None)
        output_masks.append(mask)
    return tuple(output), tuple(output_masks)


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GraphSnapshotError(f"cannot read graph snapshot: {path}") from exc
    if not isinstance(payload, dict):
        raise GraphSnapshotError("graph snapshot root must be an object")
    return payload


def load_graph_snapshot(
    source: Path | str | dict[str, Any],
    *,
    feature_schema: dict[str, object] | None = None,
) -> MLGraphSnapshot:
    """Convert one existing snapshot into a validated dependency-free record.

    Missing services are materialized as masked nodes. Edges are copied only
    from the snapshot's observed records; no static topology is consulted.
    """

    payload = _load_json(Path(source)) if isinstance(source, (str, Path)) else source
    if not isinstance(payload, dict):
        raise GraphSnapshotError("graph snapshot root must be an object")
    try:
        node_names = expected_node_feature_names(feature_schema)
        edge_names = expected_edge_feature_names(feature_schema)
    except ValueError as exc:
        raise GraphSnapshotError(str(exc)) from exc
    graph = payload.get("graph")
    required_graph_fields = {"nodes", "edges", "edge_index"}
    if not isinstance(graph, dict) or not required_graph_fields.issubset(graph):
        raise GraphSnapshotError("graph must contain nodes, edges and edge_index")
    raw_nodes = graph["nodes"]
    raw_edges = graph["edges"]
    raw_edge_index = graph["edge_index"]
    if not isinstance(raw_nodes, list) or not isinstance(raw_edges, list) or not isinstance(raw_edge_index, list):
        raise GraphSnapshotError("graph nodes, edges and edge_index must be arrays")
    if len(raw_edges) != len(raw_edge_index):
        raise GraphSnapshotError("edge records and edge_index must have equal length")

    nodes_by_service: dict[str, NodeFeatures] = {}
    for raw in raw_nodes:
        if not isinstance(raw, dict):
            raise GraphSnapshotError("node record must be an object")
        service = raw.get("id")
        if service not in SERVICE_INDEX:
            raise GraphSnapshotError(f"unknown service in node record: {service}")
        index = raw.get("index")
        if index != SERVICE_INDEX[service]:
            raise GraphSnapshotError(f"node index mismatch for {service}")
        if service in nodes_by_service:
            raise GraphSnapshotError(f"duplicate node record: {service}")
        values, masks = _feature_vector(raw, node_names, f"node {service}")
        nodes_by_service[service] = NodeFeatures(service, index, values, masks, True)
    nodes = tuple(nodes_by_service.get(service, empty_node(service, index)) for service, index in SERVICE_INDEX.items())
    validate_inventory_shape(nodes)

    edges: list[EdgeFeatures] = []
    seen_edges: set[tuple[int, int]] = set()
    for position, (raw, raw_index) in enumerate(zip(raw_edges, raw_edge_index, strict=True)):
        if not isinstance(raw, dict) or not isinstance(raw_index, list) or len(raw_index) != 2:
            raise GraphSnapshotError(f"malformed edge at position {position}")
        source = raw.get("source")
        target = raw.get("target")
        if source not in SERVICE_INDEX or target not in SERVICE_INDEX:
            raise GraphSnapshotError(f"unknown service in edge at position {position}")
        expected = (SERVICE_INDEX[source], SERVICE_INDEX[target])
        if tuple(raw_index) != expected:
            raise GraphSnapshotError(f"edge_index mismatch at position {position}")
        if raw.get("source_index") != expected[0] or raw.get("target_index") != expected[1]:
            raise GraphSnapshotError(f"edge service index mismatch at position {position}")
        if expected in seen_edges:
            raise GraphSnapshotError(f"duplicate directed edge at position {position}")
        seen_edges.add(expected)
        values, masks = _feature_vector(raw, edge_names, f"edge {source}->{target}")
        edges.append(EdgeFeatures(expected[0], expected[1], values, masks))

    snapshot_id = payload.get("snapshot_id")
    if not isinstance(snapshot_id, str) or not snapshot_id:
        raise GraphSnapshotError("snapshot_id must be a non-empty string")
    timestamps = SnapshotTimestamps(
        window_start_utc=_utc_timestamp(payload.get("window_start_utc"), "window_start_utc"),
        window_end_utc=_utc_timestamp(payload.get("window_end_utc"), "window_end_utc"),
        analysis_cutoff_utc=_utc_timestamp(payload.get("metadata", {}).get("analysis_cutoff_utc"), "analysis_cutoff_utc"),
    )
    if timestamps.window_end_utc <= timestamps.window_start_utc:
        raise GraphSnapshotError("window end must be after window start")
    if not timestamps.window_start_utc <= timestamps.analysis_cutoff_utc <= timestamps.window_end_utc:
        raise GraphSnapshotError("analysis cutoff must be within the snapshot window")
    return MLGraphSnapshot(snapshot_id, timestamps, nodes, tuple(edges))
