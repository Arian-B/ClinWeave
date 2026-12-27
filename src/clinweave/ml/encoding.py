"""Deterministic numeric Python-array encoding for future model adapters."""

from __future__ import annotations

from dataclasses import dataclass

from .contracts import EDGE_FEATURES, MLGraphSnapshot, SnapshotTimestamps, SupervisedLabel
from .normalization import NormalizationStats
from .samples import SampleMetadata, CausalRCASample


@dataclass(frozen=True)
class EncodedGraph:
    """One graph step; metadata is deliberately outside numeric feature arrays."""

    node_values: tuple[tuple[float, ...], ...]
    node_masks: tuple[tuple[bool, ...], ...]
    raw_node_masks: tuple[tuple[bool, ...], ...]
    node_statistics_available: tuple[tuple[bool, ...], ...]
    observed_node_mask: tuple[bool, ...]
    edge_index: tuple[tuple[int, ...], tuple[int, ...]]
    edge_values: tuple[tuple[float, ...], ...]
    edge_masks: tuple[tuple[bool, ...], ...]
    raw_edge_masks: tuple[tuple[bool, ...], ...]
    edge_statistics_available: tuple[tuple[bool, ...], ...]
    timestamps: SnapshotTimestamps

    @property
    def node_features(self) -> tuple[tuple[float, ...], ...]:
        return tuple(
            values + tuple(1.0 if mask else 0.0 for mask in masks)
            for values, masks in zip(self.node_values, self.node_masks)
        )

    @property
    def edge_features(self) -> tuple[tuple[float, ...], ...]:
        return tuple(
            values + tuple(1.0 if mask else 0.0 for mask in masks)
            for values, masks in zip(self.edge_values, self.edge_masks)
        )


@dataclass(frozen=True)
class EncodedTemporalSequence:
    """Variable-length sequence plus non-feature bookkeeping and label."""

    steps: tuple[EncodedGraph, ...]
    metadata: SampleMetadata
    label: SupervisedLabel | None

    @property
    def length(self) -> int:
        return len(self.steps)


def encode_snapshot(snapshot: MLGraphSnapshot, normalizer: NormalizationStats) -> EncodedGraph:
    node_values: list[tuple[float, ...]] = []
    node_masks: list[tuple[bool, ...]] = []
    raw_node_masks: list[tuple[bool, ...]] = []
    for node in snapshot.nodes:
        values, masks, raw_masks, available = normalizer.normalize_node(node)
        node_values.append(values)
        node_masks.append(masks)
        raw_node_masks.append(raw_masks)
    # Availability is a feature-column property, retained outside model arrays.
    node_available = tuple(
        tuple(normalizer.node_stats[name].fitted for name in normalizer.node_feature_names)
        for _ in snapshot.nodes
    )

    sources: list[int] = []
    targets: list[int] = []
    edge_values: list[tuple[float, ...]] = []
    edge_masks: list[tuple[bool, ...]] = []
    raw_edge_masks: list[tuple[bool, ...]] = []
    for edge in snapshot.edges:
        values, masks, raw_masks, _ = normalizer.normalize_edge(edge, EDGE_FEATURES)
        sources.append(edge.source_index)
        targets.append(edge.target_index)
        edge_values.append(values)
        edge_masks.append(masks)
        raw_edge_masks.append(raw_masks)
    edge_available = tuple(
        tuple(normalizer.edge_stats[name].fitted for name in EDGE_FEATURES)
        for _ in snapshot.edges
    )
    return EncodedGraph(
        node_values=tuple(node_values),
        node_masks=tuple(node_masks),
        raw_node_masks=tuple(raw_node_masks),
        node_statistics_available=node_available,
        observed_node_mask=snapshot.observed_node_mask,
        edge_index=(tuple(sources), tuple(targets)),
        edge_values=tuple(edge_values),
        edge_masks=tuple(edge_masks),
        raw_edge_masks=tuple(raw_edge_masks),
        edge_statistics_available=edge_available,
        timestamps=snapshot.timestamps,
    )


def encode_sample(sample: CausalRCASample, normalizer: NormalizationStats) -> EncodedTemporalSequence:
    return EncodedTemporalSequence(
        steps=tuple(encode_snapshot(snapshot, normalizer) for snapshot in sample.model_sequence),
        metadata=sample.metadata,
        label=sample.label,
    )
