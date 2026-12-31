"""Optional PyTorch/PyG preparation for causal temporal graph sequences.

This module is a data adapter only. It does not implement GATv2, GRU,
self-loops, reverse message-passing edges or model training. PyTorch and
PyTorch Geometric are imported lazily so healthcare-service imports remain
independent of the optional ML environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable

from .evaluation import (
    PreparedGraphStep,
    PreparedSample,
    validate_inference_access,
    validate_prepared_sample_temporal,
)


TENSOR_SCHEMA_VERSION = "2.3A-1"
SERVICE_COUNT = 7
NODE_FEATURE_WIDTH = 60
EDGE_FEATURE_WIDTH = 6


class TensorAdapterError(ValueError):
    """Raised when tensor runtime or temporal tensor contracts are invalid."""


def _runtime():
    try:
        import torch
        from torch_geometric.data import Batch, Data
    except ImportError as exc:
        raise TensorAdapterError("PyTorch and PyTorch Geometric are required for tensor preparation") from exc
    class StableServiceData(Data):
        def __inc__(self, key, value, *args, **kwargs):
            if key == "service_index":
                return 0
            return super().__inc__(key, value, *args, **kwargs)

    return torch, Batch, StableServiceData


@dataclass(frozen=True)
class TensorGraphStep:
    """A PyG graph plus timestamps kept outside model input tensors."""

    data: Any
    window_start_utc: datetime
    window_end_utc: datetime
    analysis_cutoff_utc: datetime


@dataclass(frozen=True)
class TensorSampleMetadata:
    """Non-feature identity, timing, partition and supervision metadata."""

    sample_id: str
    incident_id: str
    split: str
    horizon_seconds: int
    incident_trigger_utc: datetime
    cutoff_utc: datetime
    target_service_index: int | None
    baseline_snapshot_ids: tuple[str, ...]
    incident_snapshot_ids: tuple[str, ...]


@dataclass(frozen=True)
class TensorTemporalSample:
    """Variable-length graph sequence with labels separate from graph data."""

    steps: tuple[TensorGraphStep, ...]
    metadata: TensorSampleMetadata

    @property
    def length(self) -> int:
        return len(self.steps)


@dataclass(frozen=True)
class TensorTemporalBatch:
    """Padded temporal batch with one PyG batch per real time index.

    ``time_padding_mask[b, t]`` is true when sample ``b`` has no graph at time
    index ``t``. ``step_sample_indices[t]`` maps each graph in ``graphs[t]``
    back to its original sample row. Padded graphs are absent rather than
    represented as synthetic service observations.
    """

    graphs: tuple[Any, ...]
    time_padding_mask: Any
    step_sample_indices: tuple[Any, ...]
    sequence_lengths: Any
    metadata: tuple[TensorSampleMetadata, ...]
    target_service_index: Any | None

    @property
    def batch_size(self) -> int:
        return len(self.metadata)

    @property
    def max_time(self) -> int:
        return len(self.graphs)


def _validate_step_shape(step: PreparedGraphStep) -> None:
    if len(step.node_features) != SERVICE_COUNT or any(len(row) != NODE_FEATURE_WIDTH for row in step.node_features):
        raise TensorAdapterError("node features must have shape [7,60]")
    if len(step.observed_node_mask) != SERVICE_COUNT:
        raise TensorAdapterError("observed node mask must have shape [7]")
    if len(step.edge_index) != 2 or len(step.edge_index[0]) != len(step.edge_index[1]):
        raise TensorAdapterError("edge index must have shape [2,E]")
    edge_count = len(step.edge_index[0])
    if len(step.edge_features) != edge_count or any(len(row) != EDGE_FEATURE_WIDTH for row in step.edge_features):
        raise TensorAdapterError("edge features must have shape [E,6]")
    if len(step.edge_masks) != edge_count or any(len(row) != 3 for row in step.edge_masks):
        raise TensorAdapterError("edge masks must have shape [E,3]")
    if any(index < 0 or index >= SERVICE_COUNT for row in step.edge_index for index in row):
        raise TensorAdapterError("edge index contains an invalid service index")


def tensorize_step(step: PreparedGraphStep) -> TensorGraphStep:
    """Convert one validated graph step into a PyG ``Data`` object."""
    _validate_step_shape(step)
    torch, _, Data = _runtime()
    edge_count = len(step.edge_index[0])
    data = Data(
        x=torch.tensor(step.node_features, dtype=torch.float32),
        node_values=torch.tensor(step.node_values, dtype=torch.float32),
        node_masks=torch.tensor(step.node_masks, dtype=torch.bool),
        observed_node_mask=torch.tensor(step.observed_node_mask, dtype=torch.bool),
        edge_index=torch.tensor(step.edge_index, dtype=torch.long).reshape(2, edge_count),
        edge_attr=torch.tensor(step.edge_features, dtype=torch.float32).reshape(edge_count, EDGE_FEATURE_WIDTH),
        edge_masks=torch.tensor(step.edge_masks, dtype=torch.bool).reshape(edge_count, 3),
        service_index=torch.arange(SERVICE_COUNT, dtype=torch.long),
    )
    data.num_nodes = SERVICE_COUNT
    return TensorGraphStep(data, step.window_start_utc, step.window_end_utc, step.analysis_cutoff_utc)


def tensorize_sample(
    sample: PreparedSample,
    *,
    authorize_test: bool = False,
) -> TensorTemporalSample:
    """Convert a prepared sample after shared causal and access checks.

    Test samples remain denied by default.  The final held-out evaluator is the
    only caller that may explicitly pass ``authorize_test=True``; the flag is
    propagated here so authorization cannot be lost at the tensor boundary.
    """
    validate_inference_access(sample, authorize_test=authorize_test)
    if sample.split not in {"train", "validation", "test"}:
        raise TensorAdapterError(f"unsupported tensor sample partition: {sample.split}")
    try:
        validate_prepared_sample_temporal(sample)
    except ValueError as exc:
        raise TensorAdapterError(str(exc)) from exc
    metadata = TensorSampleMetadata(
        sample_id=sample.sample_id,
        incident_id=sample.incident_id,
        split=sample.split,
        horizon_seconds=sample.horizon_seconds,
        incident_trigger_utc=sample.incident_trigger_utc,
        cutoff_utc=sample.cutoff_utc,
        target_service_index=sample.label.target_service_index,
        baseline_snapshot_ids=sample.baseline_snapshot_ids,
        incident_snapshot_ids=sample.incident_snapshot_ids,
    )
    return TensorTemporalSample(tuple(tensorize_step(step) for step in sample.model_sequence), metadata)


def collate_temporal_samples(
    samples: Iterable[PreparedSample],
    *,
    authorize_test: bool = False,
) -> TensorTemporalBatch:
    """Collate variable-length samples with PyG edge offsets per time index.

    ``authorize_test`` is intentionally keyword-only and defaults to deny, so
    ordinary training, validation and tensor smoke paths retain their existing
    access policy.
    """
    tensor_samples = tuple(tensorize_sample(sample, authorize_test=authorize_test) for sample in samples)
    return collate_tensor_sequences(tensor_samples)


def collate_tensor_sequences(tensor_samples: Iterable[TensorTemporalSample]) -> TensorTemporalBatch:
    """Collate already-tensorized sequences without requiring supervision.

    Training samples retain integer targets. Operational sequences carry
    ``None`` targets and use the same temporal/PyG batching contract.
    """
    tensor_samples = tuple(tensor_samples)
    if not tensor_samples:
        raise TensorAdapterError("cannot collate an empty temporal batch")
    target_values = [sample.metadata.target_service_index for sample in tensor_samples]
    if any(value is None for value in target_values) and any(value is not None for value in target_values):
        raise TensorAdapterError("tensor batch cannot mix supervised and label-free sequences")
    torch, Batch, _ = _runtime()
    max_time = max(sample.length for sample in tensor_samples)
    padding = torch.ones((len(tensor_samples), max_time), dtype=torch.bool)
    graphs: list[Any] = []
    step_indices: list[Any] = []
    for time_index in range(max_time):
        valid_indices = [index for index, sample in enumerate(tensor_samples) if time_index < sample.length]
        valid_graphs = [tensor_samples[index].steps[time_index].data for index in valid_indices]
        batch = Batch.from_data_list(valid_graphs)
        graphs.append(batch)
        step_indices.append(torch.tensor(valid_indices, dtype=torch.long))
        padding[valid_indices, time_index] = False
    return TensorTemporalBatch(
        graphs=tuple(graphs),
        time_padding_mask=padding,
        step_sample_indices=tuple(step_indices),
        sequence_lengths=torch.tensor([sample.length for sample in tensor_samples], dtype=torch.long),
        metadata=tuple(sample.metadata for sample in tensor_samples),
        target_service_index=(
            None
            if target_values[0] is None
            else torch.tensor(target_values, dtype=torch.long)
        ),
    )
