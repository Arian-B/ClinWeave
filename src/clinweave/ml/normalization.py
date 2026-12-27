"""Leakage-safe, dependency-free robust feature normalization."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from .contracts import ALL_EDGE_FEATURES, NODE_FEATURES, EdgeFeatures, NodeFeatures, MLGraphSnapshot
from .inventory import INVENTORY_VERSION
from .samples import CausalRCASample
from .split_loader import ValidatedSplitManifest


NORMALIZATION_SCHEMA_VERSION = "2.1D-1"
ROBUST_MAD_CONSISTENCY = 1.4826
DEFAULT_EPSILON = 1e-8


class NormalizationFitError(ValueError):
    """Raised when normalization would violate the training-only contract."""


@dataclass(frozen=True)
class FeatureStatistic:
    median: float
    scale: float
    fitted: bool
    fallback: str | None
    observed_count: int
    invalid_count: int


@dataclass(frozen=True)
class NormalizationStats:
    """Serializable statistics fitted only from training baseline snapshots."""

    schema_version: str
    inventory_version: str
    node_feature_names: tuple[str, ...]
    edge_feature_names: tuple[str, ...]
    node_stats: dict[str, FeatureStatistic]
    edge_stats: dict[str, FeatureStatistic]
    fitting_scope: str
    training_split: str
    method: str
    epsilon: float
    source_incident_ids: tuple[str, ...]
    deduplicated_baseline_snapshot_count: int
    fit_sample_count: int

    def _normalize(
        self,
        values: tuple[float | None, ...],
        masks: tuple[bool, ...],
        names: tuple[str, ...],
        statistics: dict[str, FeatureStatistic],
    ) -> tuple[tuple[float, ...], tuple[bool, ...], tuple[bool, ...], tuple[bool, ...]]:
        if len(values) != len(names) or len(masks) != len(names):
            raise ValueError("feature values and masks do not match the fitted ordering")
        encoded: list[float] = []
        effective_masks: list[bool] = []
        raw_masks: list[bool] = []
        available: list[bool] = []
        for value, mask, name in zip(values, masks, names):
            statistic = statistics[name]
            finite = isinstance(value, (int, float)) and math.isfinite(float(value))
            raw_available = bool(mask) and finite
            usable = raw_available and statistic.fitted
            raw_masks.append(raw_available)
            available.append(statistic.fitted)
            effective_masks.append(usable)
            encoded.append((float(value) - statistic.median) / statistic.scale if usable else 0.0)
        return tuple(encoded), tuple(effective_masks), tuple(raw_masks), tuple(available)

    def normalize_node(self, node: NodeFeatures):
        return self._normalize(node.values, node.masks, self.node_feature_names, self.node_stats)

    def normalize_edge(self, edge: EdgeFeatures, names: tuple[str, ...] = ALL_EDGE_FEATURES):
        if len(edge.values) != len(names):
            positions = {name: index for index, name in enumerate(ALL_EDGE_FEATURES)}
            try:
                values = tuple(edge.values[positions[name]] for name in names)
                masks = tuple(edge.masks[positions[name]] for name in names)
            except (IndexError, KeyError) as exc:
                raise ValueError("edge feature ordering is incompatible") from exc
        else:
            values, masks = edge.values, edge.masks
        return self._normalize(values, masks, names, self.edge_stats)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "inventory_version": self.inventory_version,
            "node_feature_names": list(self.node_feature_names),
            "edge_feature_names": list(self.edge_feature_names),
            "node_stats": {name: asdict(self.node_stats[name]) for name in self.node_feature_names},
            "edge_stats": {name: asdict(self.edge_stats[name]) for name in self.edge_feature_names},
            "fitting_scope": self.fitting_scope,
            "training_split": self.training_split,
            "method": self.method,
            "epsilon": self.epsilon,
            "source_incident_ids": list(self.source_incident_ids),
            "deduplicated_baseline_snapshot_count": self.deduplicated_baseline_snapshot_count,
            "fit_sample_count": self.fit_sample_count,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "NormalizationStats":
        if tuple(payload.get("node_feature_names", ())) != NODE_FEATURES:
            raise NormalizationFitError("normalization node feature ordering is incompatible")
        if tuple(payload.get("edge_feature_names", ())) != ALL_EDGE_FEATURES:
            raise NormalizationFitError("normalization edge feature ordering is incompatible")

        def parse_stats(key: str, names: tuple[str, ...]) -> dict[str, FeatureStatistic]:
            raw = payload.get(key)
            if not isinstance(raw, dict):
                raise NormalizationFitError(f"{key} must be an object")
            try:
                return {name: FeatureStatistic(**raw[name]) for name in names}
            except (KeyError, TypeError) as exc:
                raise NormalizationFitError(f"invalid {key} record") from exc

        return cls(
            schema_version=str(payload.get("schema_version", "")),
            inventory_version=str(payload.get("inventory_version", "")),
            node_feature_names=NODE_FEATURES,
            edge_feature_names=ALL_EDGE_FEATURES,
            node_stats=parse_stats("node_stats", NODE_FEATURES),
            edge_stats=parse_stats("edge_stats", ALL_EDGE_FEATURES),
            fitting_scope=str(payload.get("fitting_scope", "")),
            training_split=str(payload.get("training_split", "")),
            method=str(payload.get("method", "")),
            epsilon=float(payload.get("epsilon", DEFAULT_EPSILON)),
            source_incident_ids=tuple(str(item) for item in payload.get("source_incident_ids", [])),
            deduplicated_baseline_snapshot_count=int(payload.get("deduplicated_baseline_snapshot_count", 0)),
            fit_sample_count=int(payload.get("fit_sample_count", 0)),
        )

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "NormalizationStats":
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise NormalizationFitError(f"cannot read normalization statistics: {path}") from exc
        if not isinstance(payload, dict):
            raise NormalizationFitError("normalization statistics must be an object")
        return cls.from_dict(payload)


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _statistic(values: list[float], invalid_count: int, epsilon: float) -> FeatureStatistic:
    if not values:
        return FeatureStatistic(0.0, 1.0, False, "no_valid_training_observations", 0, invalid_count)
    median = _median(values)
    mad = _median([abs(value - median) for value in values]) * ROBUST_MAD_CONSISTENCY
    if mad > epsilon:
        return FeatureStatistic(median, mad, True, None, len(values), invalid_count)
    ordered = sorted(values)
    q1 = _median(ordered[: (len(ordered) + 1) // 2])
    q3 = _median(ordered[len(ordered) // 2 :])
    iqr_scale = (q3 - q1) / 1.349
    if iqr_scale > epsilon:
        return FeatureStatistic(median, iqr_scale, True, "iqr_fallback", len(values), invalid_count)
    return FeatureStatistic(median, 1.0, True, "constant_or_near_zero_scale", len(values), invalid_count)


def fit_training_baseline_normalizer(
    samples: Iterable[CausalRCASample],
    split_manifest: ValidatedSplitManifest,
    *,
    epsilon: float = DEFAULT_EPSILON,
    schema_version: str = NORMALIZATION_SCHEMA_VERSION,
) -> NormalizationStats:
    """Fit on each distinct pre-trigger baseline snapshot from training incidents.

    Incident/recovery snapshots are never inspected for fitting. A validation,
    test, or qualification sample causes an explicit failure rather than being
    silently ignored.
    """
    if not split_manifest.training_eligible or split_manifest.campaign_purpose != "final":
        raise NormalizationFitError("normalization requires a training-eligible final campaign")
    if epsilon <= 0 or not math.isfinite(epsilon):
        raise NormalizationFitError("epsilon must be a finite positive number")

    sample_list = tuple(samples)
    baseline_by_key: dict[tuple[str, str], MLGraphSnapshot] = {}
    source_incidents: set[str] = set()
    for sample in sample_list:
        incident_id = sample.metadata.incident_id
        if sample.metadata.split != "train" or split_manifest.assignments.get(incident_id) != "train":
            raise NormalizationFitError(f"non-training sample cannot fit normalization: {incident_id}")
        source_incidents.add(incident_id)
        by_id = {snapshot.snapshot_id: snapshot for snapshot in sample.model_sequence}
        for snapshot_id in sample.metadata.baseline_snapshot_ids:
            snapshot = by_id.get(snapshot_id)
            if snapshot is None:
                raise NormalizationFitError(f"baseline snapshot is absent from sample: {snapshot_id}")
            if snapshot.timestamps.window_end_utc > sample.metadata.incident_trigger_utc:
                raise NormalizationFitError(f"baseline snapshot is after incident trigger: {snapshot_id}")
            key = (incident_id, snapshot_id)
            previous = baseline_by_key.get(key)
            if previous is not None and previous != snapshot:
                raise NormalizationFitError(f"baseline snapshot changed across reused samples: {snapshot_id}")
            baseline_by_key[key] = snapshot

    node_values = {name: [] for name in NODE_FEATURES}
    node_invalid = {name: 0 for name in NODE_FEATURES}
    edge_values = {name: [] for name in ALL_EDGE_FEATURES}
    edge_invalid = {name: 0 for name in ALL_EDGE_FEATURES}
    for snapshot in baseline_by_key.values():
        for node in snapshot.nodes:
            for name, value, mask in zip(NODE_FEATURES, node.values, node.masks):
                if not mask:
                    continue
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    node_values[name].append(float(value))
                else:
                    node_invalid[name] += 1
        for edge in snapshot.edges:
            for name, value, mask in zip(ALL_EDGE_FEATURES, edge.values, edge.masks):
                if not mask:
                    continue
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    edge_values[name].append(float(value))
                else:
                    edge_invalid[name] += 1

    return NormalizationStats(
        schema_version=schema_version,
        inventory_version=INVENTORY_VERSION,
        node_feature_names=NODE_FEATURES,
        edge_feature_names=ALL_EDGE_FEATURES,
        node_stats={name: _statistic(node_values[name], node_invalid[name], epsilon) for name in NODE_FEATURES},
        edge_stats={name: _statistic(edge_values[name], edge_invalid[name], epsilon) for name in ALL_EDGE_FEATURES},
        fitting_scope="training_incident_baseline_only",
        training_split="train",
        method="median_mad_with_iqr_fallback",
        epsilon=epsilon,
        source_incident_ids=tuple(sorted(source_incidents)),
        deduplicated_baseline_snapshot_count=len(baseline_by_key),
        fit_sample_count=len(sample_list),
    )
