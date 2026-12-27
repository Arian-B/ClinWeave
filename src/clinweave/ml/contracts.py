"""Typed, framework-independent contracts for temporal graph ML data."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TypeAlias

from .inventory import SERVICES

BASE_NODE_FEATURES: tuple[str, ...] = (
    "request_rate",
    "error_rate",
    "server_span_request_rate",
    "server_span_error_rate",
    "latency_mean_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "trace_count",
    "span_count",
    "log_error_frequency",
)
DERIVED_NODE_PREFIXES: tuple[str, ...] = ("baseline_delta_", "baseline_ratio_")
NODE_FEATURES: tuple[str, ...] = BASE_NODE_FEATURES + tuple(
    prefix + name for prefix in DERIVED_NODE_PREFIXES for name in BASE_NODE_FEATURES
)
EDGE_FEATURES: tuple[str, ...] = ("call_count", "latency_mean_ms", "failure_rate")
DERIVED_EDGE_FEATURES: tuple[str, ...] = tuple(
    prefix + name for prefix in DERIVED_NODE_PREFIXES for name in EDGE_FEATURES
)
ALL_EDGE_FEATURES: tuple[str, ...] = EDGE_FEATURES + DERIVED_EDGE_FEATURES

NumericValue: TypeAlias = float | None
FeatureValues: TypeAlias = tuple[NumericValue, ...]
FeatureMasks: TypeAlias = tuple[bool, ...]
EdgeIndex: TypeAlias = tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class NodeFeatures:
    """One fixed-inventory node's values and explicit measurement mask."""

    service: str
    index: int
    values: FeatureValues
    masks: FeatureMasks
    observed: bool


@dataclass(frozen=True)
class EdgeFeatures:
    """One observed directed edge and its value/mask vectors."""

    source_index: int
    target_index: int
    values: FeatureValues
    masks: FeatureMasks


@dataclass(frozen=True)
class SnapshotTimestamps:
    window_start_utc: datetime
    window_end_utc: datetime
    analysis_cutoff_utc: datetime


@dataclass(frozen=True)
class MLGraphSnapshot:
    """Dependency-free graph record ready for a future tensor adapter.

    ``phase`` and other ground-truth metadata are intentionally absent.  The
    loader reads those fields only to validate the source schema, never to
    expose them through this model-input contract.
    """

    snapshot_id: str
    timestamps: SnapshotTimestamps
    nodes: tuple[NodeFeatures, ...]
    edges: tuple[EdgeFeatures, ...]

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def node_values(self) -> tuple[FeatureValues, ...]:
        return tuple(node.values for node in self.nodes)

    @property
    def node_masks(self) -> tuple[FeatureMasks, ...]:
        return tuple(node.masks for node in self.nodes)

    @property
    def observed_node_mask(self) -> tuple[bool, ...]:
        return tuple(node.observed for node in self.nodes)

    @property
    def edge_index(self) -> EdgeIndex:
        return tuple((edge.source_index, edge.target_index) for edge in self.edges)

    @property
    def edge_values(self) -> tuple[FeatureValues, ...]:
        return tuple(edge.values for edge in self.edges)

    @property
    def edge_masks(self) -> tuple[FeatureMasks, ...]:
        return tuple(edge.masks for edge in self.edges)


@dataclass(frozen=True)
class SupervisedLabel:
    """Ground-truth label kept separate from :class:`MLGraphSnapshot`."""

    snapshot_id: str
    target_service: str
    target_service_index: int
    fault_active: bool | None = None
    fault_type: str | None = None
    severity: float | None = None


def expected_node_feature_names(schema: dict[str, object] | None = None) -> tuple[str, ...]:
    """Expand and validate the existing graph feature-schema declaration."""

    if schema is None:
        return NODE_FEATURES
    declared = schema.get("node_features")
    if declared != list(BASE_NODE_FEATURES):
        raise ValueError("graph schema node_features do not match the ML contract")
    derived = schema.get("derived_baseline_features")
    if derived != "baseline_delta_<feature> and baseline_ratio_<feature>":
        raise ValueError("graph schema derived baseline declaration is unsupported")
    return NODE_FEATURES


def expected_edge_feature_names(schema: dict[str, object] | None = None) -> tuple[str, ...]:
    """Expand the graph schema's edge feature declaration."""

    if schema is None:
        return ALL_EDGE_FEATURES
    declared = schema.get("edge_features")
    if declared != list(EDGE_FEATURES):
        raise ValueError("graph schema edge_features do not match the ML contract")
    return ALL_EDGE_FEATURES


def empty_node(service: str, index: int) -> NodeFeatures:
    """Create a masked, unobserved node for a missing service record."""

    return NodeFeatures(
        service=service,
        index=index,
        values=(None,) * len(NODE_FEATURES),
        masks=(False,) * len(NODE_FEATURES),
        observed=False,
    )


def validate_inventory_shape(nodes: tuple[NodeFeatures, ...]) -> None:
    if tuple(node.service for node in nodes) != SERVICES:
        raise ValueError("nodes are not in canonical service-inventory order")
