"""Prepared-dataset reading, RCA output contracts, and shared evaluation.

The module is deliberately dependency-free. Numerical ML frameworks can feed
the same :class:`RCAOutput` contract later, while dataset validation and metric
calculation remain reproducible and independent of a model implementation.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from .inventory import INVENTORY_VERSION, SERVICE_INDEX, SERVICES


EVALUATION_SCHEMA_VERSION = "2.2A-1"
PREPARED_SCHEMA_VERSION = "2.1E-1"
HORIZONS_SECONDS = (20, 40, 60)
NODE_VALUES_SHAPE = (7, 30)
NODE_FEATURES_SHAPE = (7, 60)
EDGE_VALUES_WIDTH = 3
EDGE_FEATURES_WIDTH = 6


class EvaluationContractError(ValueError):
    """Raised when prepared data, predictions, or evaluation inputs are invalid."""


class TestDataAccessError(EvaluationContractError):
    """Raised when test data is requested without explicit authorization."""


def validate_inference_access(sample: "PreparedSample", *, authorize_test: bool = False) -> None:
    """Default-deny held-out inference outside the final evaluation boundary."""
    if sample.split == "test" and not authorize_test:
        raise TestDataAccessError("inference cannot consume the held-out test split")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationContractError(f"cannot read JSON object: {path}") from exc
    if not isinstance(payload, dict):
        raise EvaluationContractError(f"JSON object required: {path}")
    return payload


def _finite(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise EvaluationContractError(f"{context} must be finite numeric data")
    return float(value)


def _matrix(payload: object, rows: int, columns: int, context: str) -> tuple[tuple[float, ...], ...]:
    if not isinstance(payload, list) or len(payload) != rows:
        raise EvaluationContractError(f"{context} must have {rows} rows")
    result: list[tuple[float, ...]] = []
    for row_index, row in enumerate(payload):
        if not isinstance(row, list) or len(row) != columns:
            raise EvaluationContractError(f"{context}[{row_index}] must have {columns} columns")
        result.append(tuple(_finite(value, f"{context}[{row_index}]") for value in row))
    return tuple(result)


def _boolean_matrix(payload: object, rows: int, columns: int, context: str) -> tuple[tuple[bool, ...], ...]:
    if not isinstance(payload, list) or len(payload) != rows:
        raise EvaluationContractError(f"{context} must have {rows} rows")
    result: list[tuple[bool, ...]] = []
    for row_index, row in enumerate(payload):
        if not isinstance(row, list) or len(row) != columns or not all(isinstance(value, bool) for value in row):
            raise EvaluationContractError(f"{context}[{row_index}] must contain {columns} booleans")
        result.append(tuple(row))
    return tuple(result)


def _timestamp(value: object, context: str) -> datetime:
    if not isinstance(value, str):
        raise EvaluationContractError(f"{context} must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise EvaluationContractError(f"{context} is not a valid timestamp") from exc
    if parsed.tzinfo is None:
        raise EvaluationContractError(f"{context} must include a timezone")
    return parsed.astimezone(timezone.utc)


@dataclass(frozen=True)
class PreparedGraphStep:
    """One serialized graph step; all model arrays exclude labels and metadata."""

    node_features: tuple[tuple[float, ...], ...]
    node_values: tuple[tuple[float, ...], ...]
    node_masks: tuple[tuple[bool, ...], ...]
    observed_node_mask: tuple[bool, ...]
    edge_index: tuple[tuple[int, ...], tuple[int, ...]]
    edge_features: tuple[tuple[float, ...], ...]
    edge_values: tuple[tuple[float, ...], ...]
    edge_masks: tuple[tuple[bool, ...], ...]
    window_start_utc: datetime
    window_end_utc: datetime
    analysis_cutoff_utc: datetime


@dataclass(frozen=True)
class PreparedLabel:
    """Supervision kept outside :class:`PreparedGraphStep` model inputs."""

    sample_id: str
    snapshot_id: str
    target_service: str
    target_service_index: int
    fault_active: bool | None
    fault_type: str | None
    severity: float | None


@dataclass(frozen=True)
class PreparedSample:
    sample_id: str
    incident_id: str
    split: str
    horizon_seconds: int
    incident_trigger_utc: datetime
    cutoff_utc: datetime
    model_sequence: tuple[PreparedGraphStep, ...]
    label: PreparedLabel
    baseline_snapshot_ids: tuple[str, ...]
    incident_snapshot_ids: tuple[str, ...]


def validate_prepared_sample_temporal(sample: PreparedSample) -> None:
    """Validate strict causal ordering for a prepared variable-length sequence.

    Windows may have gaps, which supports short baseline histories, but they
    may not duplicate or overlap. The incident trigger separates historical
    baseline windows from incident windows; every step remains within the
    sample's analytical cutoff.
    """
    if sample.cutoff_utc < sample.incident_trigger_utc:
        raise EvaluationContractError(f"sample cutoff precedes incident trigger: {sample.sample_id}")
    if not sample.model_sequence:
        raise EvaluationContractError(f"sample sequence is empty: {sample.sample_id}")
    baseline_count = len(sample.baseline_snapshot_ids)
    if baseline_count > len(sample.model_sequence):
        raise EvaluationContractError(f"baseline metadata exceeds sequence length: {sample.sample_id}")
    previous: PreparedGraphStep | None = None
    for index, step in enumerate(sample.model_sequence):
        if not step.window_start_utc < step.window_end_utc:
            raise EvaluationContractError(f"invalid window bounds at step {index}: {sample.sample_id}")
        if not step.window_start_utc <= step.analysis_cutoff_utc <= step.window_end_utc:
            raise EvaluationContractError(f"analysis cutoff is outside its window at step {index}: {sample.sample_id}")
        if step.window_end_utc > sample.cutoff_utc or step.analysis_cutoff_utc > sample.cutoff_utc:
            raise EvaluationContractError(f"sample includes observations after its cutoff: {sample.sample_id}")
        if index < baseline_count and step.window_end_utc > sample.incident_trigger_utc:
            raise EvaluationContractError(f"baseline window crosses incident trigger: {sample.sample_id}")
        if index >= baseline_count and step.window_start_utc < sample.incident_trigger_utc:
            raise EvaluationContractError(f"incident window begins before incident trigger: {sample.sample_id}")
        if previous is not None:
            if step.window_start_utc <= previous.window_start_utc:
                raise EvaluationContractError(f"duplicate or out-of-order windows: {sample.sample_id}")
            if step.window_start_utc < previous.window_end_utc:
                raise EvaluationContractError(f"overlapping windows: {sample.sample_id}")
        previous = step


def _parse_edge_index(payload: object, edge_count: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if not isinstance(payload, list) or len(payload) != 2:
        raise EvaluationContractError("edge_index must contain source and target rows")
    rows: list[tuple[int, ...]] = []
    for row in payload:
        if not isinstance(row, list) or len(row) != edge_count or not all(isinstance(value, int) and not isinstance(value, bool) for value in row):
            raise EvaluationContractError("edge_index rows do not match the edge count")
        if any(value < 0 or value >= len(SERVICES) for value in row):
            raise EvaluationContractError("edge_index contains an invalid service index")
        rows.append(tuple(row))
    return rows[0], rows[1]


def _load_step(payload: object, context: str) -> PreparedGraphStep:
    if not isinstance(payload, dict):
        raise EvaluationContractError(f"{context} must be an object")
    node_values = _matrix(payload.get("node_values"), *NODE_VALUES_SHAPE, f"{context}.node_values")
    node_features = _matrix(payload.get("node_features"), *NODE_FEATURES_SHAPE, f"{context}.node_features")
    node_masks = _boolean_matrix(payload.get("node_masks"), 7, 30, f"{context}.node_masks")
    observed = payload.get("observed_node_mask")
    if not isinstance(observed, list) or len(observed) != 7 or not all(isinstance(value, bool) for value in observed):
        raise EvaluationContractError(f"{context}.observed_node_mask must contain seven booleans")
    for index in range(7):
        expected = node_values[index] + tuple(1.0 if value else 0.0 for value in node_masks[index])
        if node_features[index] != expected:
            raise EvaluationContractError(f"{context}.node_features is inconsistent with values and masks")
    edge_features_raw = payload.get("edge_features")
    edge_values_raw = payload.get("edge_values")
    edge_masks_raw = payload.get("edge_masks")
    if not isinstance(edge_features_raw, list) or not isinstance(edge_values_raw, list) or not isinstance(edge_masks_raw, list):
        raise EvaluationContractError(f"{context} edge arrays must be arrays")
    edge_count = len(edge_features_raw)
    edge_features = _matrix(edge_features_raw, edge_count, EDGE_FEATURES_WIDTH, f"{context}.edge_features")
    edge_values = _matrix(edge_values_raw, edge_count, EDGE_VALUES_WIDTH, f"{context}.edge_values")
    edge_masks = _boolean_matrix(edge_masks_raw, edge_count, EDGE_VALUES_WIDTH, f"{context}.edge_masks")
    for index in range(edge_count):
        expected = edge_values[index] + tuple(1.0 if value else 0.0 for value in edge_masks[index])
        if edge_features[index] != expected:
            raise EvaluationContractError(f"{context}.edge_features is inconsistent with values and masks")
    edge_index = _parse_edge_index(payload.get("edge_index"), edge_count)
    timestamps = payload.get("timestamps")
    if not isinstance(timestamps, dict):
        raise EvaluationContractError(f"{context}.timestamps must be an object")
    start = _timestamp(timestamps.get("window_start_utc"), f"{context}.window_start_utc")
    end = _timestamp(timestamps.get("window_end_utc"), f"{context}.window_end_utc")
    cutoff = _timestamp(timestamps.get("analysis_cutoff_utc"), f"{context}.analysis_cutoff_utc")
    if not start < end or not start <= cutoff <= end:
        raise EvaluationContractError(f"{context} has invalid causal timestamps")
    return PreparedGraphStep(
        node_features=node_features,
        node_values=node_values,
        node_masks=node_masks,
        observed_node_mask=tuple(observed),
        edge_index=edge_index,
        edge_features=edge_features,
        edge_values=edge_values,
        edge_masks=edge_masks,
        window_start_utc=start,
        window_end_utc=end,
        analysis_cutoff_utc=cutoff,
    )


class PreparedDatasetReader:
    """Read and validate prepared samples without exposing test data by default."""

    def __init__(self, root: Path | str, *, split_manifest_path: Path | str | None = None) -> None:
        self.root = Path(root)
        self.manifest = _read_json(self.root / "dataset_manifest.json")
        self._validate_manifest()
        self._assignments = self._load_assignments(split_manifest_path)

    def _validate_manifest(self) -> None:
        manifest = self.manifest
        if manifest.get("schema_version") != PREPARED_SCHEMA_VERSION:
            raise EvaluationContractError("unsupported prepared dataset schema")
        if manifest.get("inventory_version") != INVENTORY_VERSION or tuple(manifest.get("services", ())) != SERVICES:
            raise EvaluationContractError("prepared dataset inventory is incompatible")
        if manifest.get("labels_separate") is not True or tuple(manifest.get("horizons_seconds", ())) != HORIZONS_SECONDS:
            raise EvaluationContractError("prepared dataset label or horizon contract is invalid")
        contract = manifest.get("feature_contract")
        expected = {
            "node_features": [7, 60],
            "node_values": [7, 30],
            "node_masks": [7, 30],
            "observed_node_mask": [7],
            "edge_index": [2, "E_t"],
            "edge_features": ["E_t", 6],
            "edge_values": ["E_t", 3],
            "edge_masks": ["E_t", 3],
        }
        if not isinstance(contract, dict) or any(contract.get(key) != value for key, value in expected.items()):
            raise EvaluationContractError("prepared dataset feature contract is incompatible")
        counts = manifest.get("sample_counts")
        if not isinstance(counts, dict) or any(not isinstance(counts.get(split), int) or counts[split] < 0 for split in ("train", "validation", "test")):
            raise EvaluationContractError("prepared dataset sample counts are invalid")
        if sum(counts[split] for split in ("train", "validation", "test")) != manifest.get("total_samples"):
            raise EvaluationContractError("prepared dataset total sample count is inconsistent")

    def _load_assignments(self, split_manifest_path: Path | str | None) -> dict[str, str] | None:
        if split_manifest_path is None:
            return None
        payload = _read_json(Path(split_manifest_path))
        splits = payload.get("splits")
        if not isinstance(splits, dict):
            raise EvaluationContractError("split manifest has no splits object")
        assignments: dict[str, str] = {}
        for split in ("train", "validation", "test"):
            values = splits.get(split)
            if not isinstance(values, list):
                raise EvaluationContractError(f"split manifest has no {split} list")
            for incident_id in values:
                if not isinstance(incident_id, str) or incident_id in assignments:
                    raise EvaluationContractError("split manifest contains invalid or overlapping incidents")
                assignments[incident_id] = split
        return assignments

    def load(self, split: str, *, authorize_test: bool = False) -> tuple[PreparedSample, ...]:
        if split not in {"train", "validation", "test"}:
            raise EvaluationContractError(f"unsupported split: {split}")
        if split == "test" and not authorize_test:
            raise TestDataAccessError("test loading requires explicit authorize_test=True")
        sample_dir = self.root / split / "samples"
        metadata_dir = self.root / split / "metadata"
        label_dir = self.root / "labels" / split
        paths = sorted(sample_dir.glob("*.json"))
        expected_count = self.manifest["sample_counts"][split]
        if len(paths) != expected_count:
            raise EvaluationContractError(f"{split} sample count does not match manifest")
        samples: list[PreparedSample] = []
        for path in paths:
            sample_id = path.stem
            metadata = _read_json(metadata_dir / path.name)
            label = _read_json(label_dir / path.name)
            if metadata.get("sample_id") != sample_id or label.get("sample_id") != sample_id:
                raise EvaluationContractError(f"sample identity mismatch: {sample_id}")
            if metadata.get("split") != split:
                raise EvaluationContractError(f"sample partition mismatch: {sample_id}")
            incident_id = metadata.get("incident_id")
            horizon = metadata.get("horizon_seconds")
            if not isinstance(incident_id, str) or horizon not in HORIZONS_SECONDS:
                raise EvaluationContractError(f"sample metadata is invalid: {sample_id}")
            if self._assignments is not None and self._assignments.get(incident_id) != split:
                raise EvaluationContractError(f"incident partition mismatch: {incident_id}")
            raw_sample = _read_json(path)
            raw_steps = raw_sample.get("steps")
            if not isinstance(raw_steps, list) or not raw_steps:
                raise EvaluationContractError(f"sample sequence is empty: {sample_id}")
            steps = tuple(_load_step(step, f"{sample_id}.steps[{index}]") for index, step in enumerate(raw_steps))
            target_service = label.get("target_service")
            target_index = label.get("target_service_index")
            if not isinstance(target_service, str) or target_service not in SERVICE_INDEX or not isinstance(target_index, int) or isinstance(target_index, bool) or target_index != SERVICE_INDEX[target_service]:
                raise EvaluationContractError(f"sample label is invalid: {sample_id}")
            trigger = _timestamp(metadata.get("incident_trigger_utc"), f"{sample_id}.trigger")
            cutoff = _timestamp(metadata.get("cutoff_utc"), f"{sample_id}.cutoff")
            if cutoff < trigger or any(step.window_end_utc > cutoff or step.analysis_cutoff_utc > cutoff for step in steps):
                raise EvaluationContractError(f"sample contains observations after its analytical cutoff: {sample_id}")
            prepared_sample = PreparedSample(
                    sample_id=sample_id,
                    incident_id=incident_id,
                    split=split,
                    horizon_seconds=horizon,
                    incident_trigger_utc=trigger,
                    cutoff_utc=cutoff,
                    model_sequence=steps,
                    label=PreparedLabel(
                        sample_id=sample_id,
                        snapshot_id=str(label.get("snapshot_id")),
                        target_service=str(target_service),
                        target_service_index=target_index,
                        fault_active=label.get("fault_active"),
                        fault_type=label.get("fault_type"),
                        severity=label.get("severity"),
                    ),
                    baseline_snapshot_ids=tuple(str(value) for value in metadata.get("baseline_snapshot_ids", [])),
                    incident_snapshot_ids=tuple(str(value) for value in metadata.get("incident_snapshot_ids", [])),
                )
            validate_prepared_sample_temporal(prepared_sample)
            samples.append(prepared_sample)
        incidents: dict[str, str] = {}
        for sample in samples:
            previous = incidents.setdefault(sample.incident_id, sample.split)
            if previous != sample.split:
                raise EvaluationContractError(f"incident appears in multiple partitions: {sample.incident_id}")
        return tuple(samples)

    def provenance(self) -> dict[str, Any]:
        provenance = self.manifest.get("provenance")
        if not isinstance(provenance, dict):
            raise EvaluationContractError("dataset provenance is missing")
        return {
            "campaign_id": self.manifest.get("campaign_id"),
            "prepared_schema_version": self.manifest.get("schema_version"),
            "graph_schema_version": self.manifest.get("graph_schema_version"),
            "inventory_version": self.manifest.get("inventory_version"),
            **provenance,
        }


@dataclass(frozen=True)
class RCAOutput:
    """Exactly seven finite service scores in canonical inventory order."""

    scores: tuple[float, ...]

    def __post_init__(self) -> None:
        try:
            valid = all(math.isfinite(float(value)) for value in self.scores)
        except (TypeError, ValueError):
            valid = False
        if len(self.scores) != len(SERVICES) or not valid:
            raise EvaluationContractError("RCA output must contain seven finite scores")

    @classmethod
    def from_scores(cls, scores: Iterable[float]) -> "RCAOutput":
        try:
            values = tuple(float(value) for value in scores)
        except (TypeError, ValueError) as exc:
            raise EvaluationContractError("RCA output must contain numeric scores") from exc
        return cls(values)


@dataclass(frozen=True)
class ServiceRanking:
    service: str
    service_index: int
    score: float
    ordinal_rank: int


def rank_services(output: RCAOutput | Iterable[float]) -> tuple[ServiceRanking, ...]:
    result = output if isinstance(output, RCAOutput) else RCAOutput.from_scores(output)
    ordered = sorted(enumerate(result.scores), key=lambda item: (-item[1], item[0]))
    return tuple(ServiceRanking(SERVICES[index], index, score, rank) for rank, (index, score) in enumerate(ordered, 1))


@dataclass(frozen=True)
class ServiceMetrics:
    support: int
    true_positive: int
    false_positive: int
    false_negative: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class EvaluationMetrics:
    sample_count: int
    incident_count: int
    top1_accuracy: float
    top3_accuracy: float
    mean_reciprocal_rank: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    confusion_matrix: tuple[tuple[int, ...], ...]
    per_service: dict[str, ServiceMetrics]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "incident_count": self.incident_count,
            "top1_accuracy": self.top1_accuracy,
            "top3_accuracy": self.top3_accuracy,
            "mean_reciprocal_rank": self.mean_reciprocal_rank,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "confusion_matrix": [list(row) for row in self.confusion_matrix],
            "per_service": {service: vars(metrics) for service, metrics in self.per_service.items()},
        }


def evaluate_predictions(
    samples: Iterable[PreparedSample],
    predictions: Mapping[str, RCAOutput],
    *,
    split: str,
    horizon_seconds: int,
) -> EvaluationMetrics:
    """Evaluate one sample per incident at one horizon.

    The incident uniqueness check prevents the three derived horizons or any
    repeated sample from being treated as independent incidents.
    """

    selected = [sample for sample in samples if sample.split == split and sample.horizon_seconds == horizon_seconds]
    if not selected:
        raise EvaluationContractError("no samples selected for evaluation")
    if len({sample.sample_id for sample in selected}) != len(selected):
        raise EvaluationContractError("duplicate sample IDs in evaluation input")
    if len({sample.incident_id for sample in selected}) != len(selected):
        raise EvaluationContractError("multiple derived samples from one incident were supplied at one horizon")
    if set(predictions) != {sample.sample_id for sample in selected}:
        raise EvaluationContractError("predictions do not align exactly with selected samples")
    confusion = [[0 for _ in SERVICES] for _ in SERVICES]
    top1 = 0
    top3 = 0
    reciprocal_sum = 0.0
    for sample in selected:
        output = predictions[sample.sample_id]
        ranking = rank_services(output)
        target = sample.label.target_service_index
        predicted = ranking[0].service_index
        confusion[target][predicted] += 1
        if predicted == target:
            top1 += 1
        target_rank = next(item.ordinal_rank for item in ranking if item.service_index == target)
        top3 += target_rank <= 3
        reciprocal_sum += 1.0 / target_rank
    service_metrics: dict[str, ServiceMetrics] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    for index, service in enumerate(SERVICES):
        tp = confusion[index][index]
        fp = sum(confusion[row][index] for row in range(len(SERVICES)) if row != index)
        fn = sum(confusion[index][column] for column in range(len(SERVICES)) if column != index)
        support = sum(confusion[index])
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        service_metrics[service] = ServiceMetrics(support, tp, fp, fn, precision, recall, f1)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    count = len(selected)
    return EvaluationMetrics(
        sample_count=count,
        incident_count=len({sample.incident_id for sample in selected}),
        top1_accuracy=top1 / count,
        top3_accuracy=top3 / count,
        mean_reciprocal_rank=reciprocal_sum / count,
        macro_precision=sum(precisions) / len(precisions),
        macro_recall=sum(recalls) / len(recalls),
        macro_f1=sum(f1s) / len(f1s),
        confusion_matrix=tuple(tuple(row) for row in confusion),
        per_service=service_metrics,
    )


def evaluate_horizons(
    samples: Iterable[PreparedSample],
    predictions: Mapping[str, RCAOutput],
    *,
    split: str,
    horizons_seconds: Iterable[int] = HORIZONS_SECONDS,
) -> dict[int, EvaluationMetrics]:
    sample_tuple = tuple(samples)
    return {
        horizon: evaluate_predictions(sample_tuple, predictions, split=split, horizon_seconds=horizon)
        for horizon in horizons_seconds
    }


@dataclass(frozen=True)
class EvaluationResult:
    model_identity: str
    split: str
    horizon_seconds: int
    seed: int | None
    configuration: dict[str, Any]
    dataset_provenance: dict[str, Any]
    metrics: EvaluationMetrics
    schema_version: str = EVALUATION_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_identity": self.model_identity,
            "split": self.split,
            "horizon_seconds": self.horizon_seconds,
            "seed": self.seed,
            "configuration": self.configuration,
            "dataset_provenance": self.dataset_provenance,
            "metrics": self.metrics.to_dict(),
        }

    def save(self, path: Path | str) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "EvaluationResult":
        payload = _read_json(Path(path))
        if payload.get("schema_version") != EVALUATION_SCHEMA_VERSION:
            raise EvaluationContractError("unsupported evaluation result schema")
        metrics_payload = payload.get("metrics")
        if not isinstance(metrics_payload, dict):
            raise EvaluationContractError("evaluation result metrics are missing")
        matrix = metrics_payload.get("confusion_matrix")
        if not isinstance(matrix, list) or len(matrix) != len(SERVICES) or any(not isinstance(row, list) or len(row) != len(SERVICES) for row in matrix):
            raise EvaluationContractError("evaluation confusion matrix is invalid")
        per_service_raw = metrics_payload.get("per_service")
        if not isinstance(per_service_raw, dict) or set(per_service_raw) != set(SERVICES):
            raise EvaluationContractError("evaluation per-service metrics are invalid")
        per_service = {
            service: ServiceMetrics(**per_service_raw[service])
            for service in SERVICES
        }
        metrics = EvaluationMetrics(
            sample_count=int(metrics_payload["sample_count"]),
            incident_count=int(metrics_payload["incident_count"]),
            top1_accuracy=float(metrics_payload["top1_accuracy"]),
            top3_accuracy=float(metrics_payload["top3_accuracy"]),
            mean_reciprocal_rank=float(metrics_payload["mean_reciprocal_rank"]),
            macro_precision=float(metrics_payload["macro_precision"]),
            macro_recall=float(metrics_payload["macro_recall"]),
            macro_f1=float(metrics_payload["macro_f1"]),
            confusion_matrix=tuple(tuple(int(value) for value in row) for row in matrix),
            per_service=per_service,
        )
        return cls(
            model_identity=str(payload["model_identity"]),
            split=str(payload["split"]),
            horizon_seconds=int(payload["horizon_seconds"]),
            seed=payload.get("seed"),
            configuration=dict(payload.get("configuration", {})),
            dataset_provenance=dict(payload.get("dataset_provenance", {})),
            metrics=metrics,
        )
