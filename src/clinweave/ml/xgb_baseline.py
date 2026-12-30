"""XGBoost pairwise ranking baseline for incident-driven RCA.

This module keeps feature construction dependency-free and imports XGBoost
only when a model is fitted or loaded. Candidate rows are grouped as seven
services per incident and horizon; group identity and relevance labels never
enter the model feature vector.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from .evaluation import (
    HORIZONS_SECONDS,
    EvaluationContractError,
    PreparedGraphStep,
    PreparedSample,
    RCAOutput,
    rank_services,
    validate_inference_access,
    validate_prepared_sample_temporal,
)
from .inventory import SERVICES


XGB_SCHEMA_VERSION = "2.2C-1"
_NODE_CHANNELS = 30
_EDGE_CHANNELS = 3


class XGBContractError(ValueError):
    """Raised when XGBoost candidate data or model artifacts are invalid."""


@dataclass(frozen=True)
class CandidateRow:
    """One service candidate row with labels and identity kept outside features."""

    service_index: int
    service: str
    values: tuple[float, ...]
    feature_names: tuple[str, ...]
    incident_id: str
    sample_id: str
    horizon_seconds: int
    relevance: int | None


@dataclass(frozen=True)
class RankedGroup:
    incident_id: str
    sample_id: str
    horizon_seconds: int
    rows: tuple[CandidateRow, ...]


def _masked_mean(values: Iterable[float], masks: Iterable[bool]) -> tuple[float, bool]:
    selected = [float(value) for value, mask in zip(values, masks) if mask and math.isfinite(float(value))]
    return (sum(selected) / len(selected), True) if selected else (0.0, False)


def _masked_extreme(values: Iterable[float], masks: Iterable[bool], *, maximum: bool) -> tuple[float, bool]:
    selected = [float(value) for value, mask in zip(values, masks) if mask and math.isfinite(float(value))]
    if not selected:
        return 0.0, False
    return (max(selected) if maximum else min(selected), True)


def _append_masked_summary(
    output: list[float], names: list[str], prefix: str, values: list[float], masks: list[bool]
) -> None:
    for index, (value, mask) in enumerate(zip(values, masks)):
        output.append(float(value) if mask and math.isfinite(float(value)) else 0.0)
        names.append(f"{prefix}{index}")
    for index, mask in enumerate(masks):
        output.append(1.0 if mask else 0.0)
        names.append(f"{prefix}{index}_mask")


class CandidateFeatureExtractor:
    """Create fixed-dimensional masked candidate features from one causal sample."""

    @staticmethod
    def feature_names() -> tuple[str, ...]:
        names: list[str] = []
        for prefix in ("latest_", "sequence_mean_", "sequence_max_", "sequence_min_", "temporal_delta_", "baseline_mean_"):
            names.extend(f"{prefix}{index}" for index in range(_NODE_CHANNELS))
        names.extend(f"latest_mask_{index}" for index in range(_NODE_CHANNELS))
        names.extend(f"sequence_mean_mask_{index}" for index in range(_NODE_CHANNELS))
        names.extend(f"temporal_delta_mask_{index}" for index in range(_NODE_CHANNELS))
        names.extend(f"baseline_mean_mask_{index}" for index in range(_NODE_CHANNELS))
        names.extend(("latest_observed", "sequence_observed_fraction"))
        for direction in ("incoming", "outgoing"):
            names.extend((f"{direction}_edge_count", f"{direction}_call_count", f"{direction}_latency_mean", f"{direction}_failure_rate"))
            names.extend(f"{direction}_{metric}_mask" for metric in ("call_count", "latency_mean", "failure_rate"))
        return tuple(names)

    @classmethod
    def extract_group(cls, sample: PreparedSample) -> RankedGroup:
        if sample.horizon_seconds not in HORIZONS_SECONDS:
            raise XGBContractError(f"unsupported sample horizon: {sample.horizon_seconds}")
        if not sample.model_sequence:
            raise XGBContractError(f"sample has no causal steps: {sample.sample_id}")
        try:
            validate_prepared_sample_temporal(sample)
        except EvaluationContractError as exc:
            raise XGBContractError(str(exc)) from exc
        steps = sample.model_sequence
        baseline_count = len(sample.baseline_snapshot_ids)
        if baseline_count > len(steps):
            raise XGBContractError(f"baseline metadata exceeds sequence length: {sample.sample_id}")
        baseline_steps = steps[:baseline_count]
        latest = steps[-1]
        names = cls.feature_names()
        rows: list[CandidateRow] = []
        for service_index, service in enumerate(SERVICES):
            values: list[float] = []
            row_names: list[str] = []
            node_values = [step.node_values[service_index] for step in steps]
            node_masks = [step.node_masks[service_index] for step in steps]
            latest_values = list(latest.node_values[service_index])
            latest_masks = list(latest.node_masks[service_index])
            _append_masked_summary(values, row_names, "latest_", latest_values, latest_masks)
            # The latest masks are explicitly retained; only the values portion
            # is appended here because feature_names defines the fixed order.
            values = values[:_NODE_CHANNELS]
            row_names = row_names[:_NODE_CHANNELS]

            sequence_mean: list[float] = []
            sequence_mean_mask: list[bool] = []
            sequence_max: list[float] = []
            sequence_max_mask: list[bool] = []
            sequence_min: list[float] = []
            sequence_min_mask: list[bool] = []
            temporal_delta: list[float] = []
            temporal_delta_mask: list[bool] = []
            baseline_mean: list[float] = []
            baseline_mean_mask: list[bool] = []
            for channel in range(_NODE_CHANNELS):
                channel_values = [row[channel] for row in node_values]
                channel_masks = [row[channel] for row in node_masks]
                mean, mean_mask = _masked_mean(channel_values, channel_masks)
                maximum, maximum_mask = _masked_extreme(channel_values, channel_masks, maximum=True)
                minimum, minimum_mask = _masked_extreme(channel_values, channel_masks, maximum=False)
                sequence_mean.append(mean); sequence_mean_mask.append(mean_mask)
                sequence_max.append(maximum); sequence_max_mask.append(maximum_mask)
                sequence_min.append(minimum); sequence_min_mask.append(minimum_mask)
                first = next(((value, mask) for value, mask in zip(channel_values, channel_masks) if mask), (0.0, False))
                last = next(((value, mask) for value, mask in reversed(list(zip(channel_values, channel_masks))) if mask), (0.0, False))
                delta_mask = first[1] and last[1]
                temporal_delta.append(last[0] - first[0] if delta_mask else 0.0); temporal_delta_mask.append(delta_mask)
                baseline_values = [step.node_values[service_index][channel] for step in baseline_steps]
                baseline_masks = [step.node_masks[service_index][channel] for step in baseline_steps]
                baseline_value, baseline_mask = _masked_mean(baseline_values, baseline_masks)
                baseline_mean.append(baseline_value); baseline_mean_mask.append(baseline_mask)
            for prefix, data in (
                ("sequence_mean_", sequence_mean), ("sequence_max_", sequence_max),
                ("sequence_min_", sequence_min), ("temporal_delta_", temporal_delta),
                ("baseline_mean_", baseline_mean),
            ):
                values.extend(data)
            for masks, prefix in (
                (latest_masks, "latest_mask_"), (sequence_mean_mask, "sequence_mean_mask_"),
                (temporal_delta_mask, "temporal_delta_mask_"), (baseline_mean_mask, "baseline_mean_mask_"),
            ):
                values.extend(1.0 if mask else 0.0 for mask in masks)
            values.extend((1.0 if latest.observed_node_mask[service_index] else 0.0, sum(1.0 if step.observed_node_mask[service_index] else 0.0 for step in steps) / len(steps)))

            for direction in ("incoming", "outgoing"):
                matching: list[tuple[PreparedGraphStep, int]] = []
                for step in steps:
                    for edge_number, (source, target) in enumerate(zip(*step.edge_index)):
                        if (direction == "incoming" and target == service_index) or (direction == "outgoing" and source == service_index):
                            matching.append((step, edge_number))
                values.append(float(len(matching)))
                metric_values: list[float] = []
                metric_masks: list[bool] = []
                for channel in range(_EDGE_CHANNELS):
                    channel_values = [step.edge_values[edge_number][channel] for step, edge_number in matching]
                    channel_masks = [step.edge_masks[edge_number][channel] for step, edge_number in matching]
                    value, mask = _masked_mean(channel_values, channel_masks)
                    metric_values.append(value)
                    metric_masks.append(mask)
                values.extend(metric_values)
                values.extend(1.0 if mask else 0.0 for mask in metric_masks)
            if len(values) != len(names):
                raise XGBContractError(f"candidate feature dimension mismatch: {len(values)} != {len(names)}")
            if not all(math.isfinite(value) for value in values):
                raise XGBContractError(f"candidate contains non-finite features: {sample.sample_id}")
            rows.append(CandidateRow(service_index, service, tuple(values), names, sample.incident_id, sample.sample_id, sample.horizon_seconds, 1 if sample.label.target_service_index == service_index else 0))
        return RankedGroup(sample.incident_id, sample.sample_id, sample.horizon_seconds, tuple(rows))


def build_ranker_groups(samples: Iterable[PreparedSample], horizon_seconds: int) -> tuple[RankedGroup, ...]:
    selected = [sample for sample in samples if sample.horizon_seconds == horizon_seconds]
    if not selected:
        raise XGBContractError(f"no samples for horizon: {horizon_seconds}")
    if len({sample.incident_id for sample in selected}) != len(selected):
        raise XGBContractError("multiple candidate groups for one incident and horizon")
    groups = tuple(CandidateFeatureExtractor.extract_group(sample) for sample in selected)
    if any(len(group.rows) != len(SERVICES) for group in groups):
        raise XGBContractError("each incident group must contain seven services")
    return groups


@dataclass(frozen=True)
class XGBRankerConfig:
    n_estimators: int = 60
    max_depth: int = 2
    learning_rate: float = 0.05
    min_child_weight: float = 1.0
    reg_lambda: float = 2.0
    subsample: float = 1.0
    colsample_bytree: float = 1.0
    random_state: int = 0
    n_jobs: int = 1
    tree_method: str = "hist"
    objective: str = "rank:pairwise"
    eval_metric: str = "ndcg@3"

    def as_params(self) -> dict[str, object]:
        return asdict(self)


def _xgb_classes():
    try:
        import numpy as np
        from xgboost import XGBRanker
    except ImportError as exc:
        raise XGBContractError("XGBoost and NumPy are required for model fitting") from exc
    return np, XGBRanker


def _folds(groups: tuple[RankedGroup, ...], fold_count: int, seed: int) -> tuple[tuple[tuple[RankedGroup, ...], tuple[RankedGroup, ...]], ...]:
    ordered = sorted(groups, key=lambda group: group.incident_id)
    if len(ordered) < 2:
        raise XGBContractError("at least two incidents are required for grouped cross-validation")
    fold_count = max(2, min(fold_count, len(ordered)))
    buckets = [[] for _ in range(fold_count)]
    offset = seed % fold_count
    for index, group in enumerate(ordered):
        buckets[(index + offset) % fold_count].append(group)
    result = []
    for bucket in buckets:
        validation = tuple(bucket)
        training = tuple(group for other in buckets if other is not bucket for group in other)
        if training and validation:
            result.append((training, validation))
    return tuple(result)


def _matrix(groups: tuple[RankedGroup, ...]):
    np, _ = _xgb_classes()
    rows = [row for group in groups for row in group.rows]
    return np.asarray([row.values for row in rows], dtype=float), np.asarray([row.relevance for row in rows], dtype=float), [len(group.rows) for group in groups]


def _predictions(model: Any, groups: tuple[RankedGroup, ...]) -> dict[str, RCAOutput]:
    np, _ = _xgb_classes()
    rows = [row for group in groups for row in group.rows]
    scores = model.predict(np.asarray([row.values for row in rows], dtype=float))
    result: dict[str, RCAOutput] = {}
    offset = 0
    for group in groups:
        result[group.sample_id] = RCAOutput(tuple(float(value) for value in scores[offset : offset + len(group.rows)]))
        offset += len(group.rows)
    return result


class XGBRankerRCA:
    """Horizon-specific XGBRanker models with grouped training and safe reload."""

    name = "xgboost-ranker"

    def __init__(self, *, seed: int = 0, configs: tuple[XGBRankerConfig, ...] | None = None, cv_folds: int = 3) -> None:
        self.seed = seed
        self.configs = configs or (
            XGBRankerConfig(random_state=seed, max_depth=2, n_estimators=40),
            XGBRankerConfig(random_state=seed, max_depth=2, n_estimators=60, learning_rate=0.03),
            XGBRankerConfig(random_state=seed, max_depth=3, n_estimators=40),
        )
        self.cv_folds = cv_folds
        self.models: dict[int, Any] = {}
        self.selected_configs: dict[int, XGBRankerConfig] = {}
        self.cv_scores: dict[int, dict[str, float]] = {}
        self.fit_seconds: dict[int, float] = {}
        self.feature_schema = CandidateFeatureExtractor.feature_names()
        self.provenance: dict[str, object] = {}

    def _new_model(self, config: XGBRankerConfig):
        _, XGBRanker = _xgb_classes()
        return XGBRanker(**config.as_params())

    def _select(self, groups: tuple[RankedGroup, ...], horizon: int) -> XGBRankerConfig:
        best_config = None
        best_score = float("-inf")
        scores: dict[str, float] = {}
        for config in self.configs:
            fold_scores: list[float] = []
            for training, validation in _folds(groups, self.cv_folds, self.seed):
                x_train, y_train, group_sizes = _matrix(training)
                model = self._new_model(config)
                model.fit(x_train, y_train, group=group_sizes, verbose=False)
                predictions = _predictions(model, validation)
                # This is a training-only grouped CV score. Labels are never
                # included in candidate feature vectors.
                top3 = 0
                for group in validation:
                    target = next(row.service_index for row in group.rows if row.relevance == 1)
                    target_rank = next(item.ordinal_rank for item in rank_services(predictions[group.sample_id]) if item.service_index == target)
                    top3 += target_rank <= 3
                fold_scores.append(top3 / len(validation))
            score = sum(fold_scores) / len(fold_scores)
            key = json.dumps(config.as_params(), sort_keys=True)
            scores[key] = score
            if score > best_score:
                best_score = score
                best_config = config
        if best_config is None:
            raise XGBContractError("no XGBoost configuration was selected")
        self.cv_scores[horizon] = {**scores, "selected_top3": best_score}
        return best_config

    def fit(self, training_samples: Iterable[PreparedSample], *, provenance: dict[str, object] | None = None) -> "XGBRankerRCA":
        train = tuple(training_samples)
        if any(sample.split != "train" for sample in train):
            raise XGBContractError("XGBRanker fitting requires training-partition samples")
        self.provenance = dict(provenance or {})
        for horizon in HORIZONS_SECONDS:
            started = time.perf_counter()
            groups = build_ranker_groups(train, horizon)
            config = self._select(groups, horizon)
            x_train, y_train, group_sizes = _matrix(groups)
            model = self._new_model(config)
            model.fit(x_train, y_train, group=group_sizes, verbose=False)
            self.models[horizon] = model
            self.selected_configs[horizon] = config
            self.fit_seconds[horizon] = time.perf_counter() - started
        return self

    def predict(self, sample: PreparedSample, *, authorize_test: bool = False) -> RCAOutput:
        validate_inference_access(sample, authorize_test=authorize_test)
        model = self.models.get(sample.horizon_seconds)
        if model is None:
            raise XGBContractError(f"model is not fitted for horizon {sample.horizon_seconds}")
        group = CandidateFeatureExtractor.extract_group(sample)
        np, _ = _xgb_classes()
        scores = model.predict(np.asarray([row.values for row in group.rows], dtype=float))
        return RCAOutput(tuple(float(value) for value in scores))

    def save(self, directory: Path | str) -> Path:
        destination = Path(directory)
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite XGBoost model directory: {destination}")
        if set(self.models) != set(HORIZONS_SECONDS):
            raise XGBContractError("all three horizon models must be fitted before saving")
        destination.mkdir(parents=True)
        for horizon, model in self.models.items():
            model.save_model(destination / f"model-{horizon}s.json")
        manifest = {
            "schema_version": XGB_SCHEMA_VERSION,
            "model_identity": self.name,
            "seed": self.seed,
            "feature_schema": list(self.feature_schema),
            "horizons_seconds": list(HORIZONS_SECONDS),
            "selected_configs": {str(horizon): asdict(config) for horizon, config in self.selected_configs.items()},
            "cv_scores": self.cv_scores,
            "fit_seconds": self.fit_seconds,
            "dataset_provenance": self.provenance,
            "scores_are_probabilities": False,
        }
        (destination / "model_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return destination

    @classmethod
    def load(cls, directory: Path | str) -> "XGBRankerRCA":
        source = Path(directory)
        try:
            manifest = json.loads((source / "model_manifest.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise XGBContractError(f"cannot read XGBoost model manifest: {source}") from exc
        if manifest.get("schema_version") != XGB_SCHEMA_VERSION or tuple(manifest.get("feature_schema", ())) != CandidateFeatureExtractor.feature_names():
            raise XGBContractError("incompatible XGBoost model manifest")
        instance = cls(seed=int(manifest.get("seed", 0)), cv_folds=3)
        _, XGBRanker = _xgb_classes()
        for horizon in HORIZONS_SECONDS:
            raw_config = manifest.get("selected_configs", {}).get(str(horizon))
            if not isinstance(raw_config, dict):
                raise XGBContractError(f"missing configuration for horizon {horizon}")
            config = XGBRankerConfig(**{key: raw_config[key] for key in asdict(XGBRankerConfig()).keys()})
            model = XGBRanker(**config.as_params())
            model.load_model(source / f"model-{horizon}s.json")
            instance.models[horizon] = model
            instance.selected_configs[horizon] = config
        instance.cv_scores = manifest.get("cv_scores", {})
        instance.fit_seconds = manifest.get("fit_seconds", {})
        instance.provenance = manifest.get("dataset_provenance", {})
        return instance
