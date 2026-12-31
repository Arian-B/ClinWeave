"""Replay and operational adapters for label-free causal graph windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ..ml.contracts import MLGraphSnapshot
from ..ml.encoding import EncodedGraph, encode_snapshot
from ..ml.evaluation import PreparedDatasetReader, PreparedSample
from ..ml.normalization import NormalizationStats
from ..ml.evaluation import PreparedGraphStep
from .contracts import IncidentInferenceInput, InferenceContractError, OperationalGraphWindow


def _encoded_to_step(graph: EncodedGraph) -> PreparedGraphStep:
    return PreparedGraphStep(
        node_features=graph.node_features,
        node_values=graph.node_values,
        node_masks=graph.node_masks,
        observed_node_mask=graph.observed_node_mask,
        edge_index=graph.edge_index,
        edge_features=graph.edge_features,
        edge_values=graph.edge_values,
        edge_masks=graph.edge_masks,
        window_start_utc=graph.timestamps.window_start_utc,
        window_end_utc=graph.timestamps.window_end_utc,
        analysis_cutoff_utc=graph.timestamps.analysis_cutoff_utc,
    )


class OperationalInputAdapter:
    """Create operational inputs from already-built causal graph windows."""

    @staticmethod
    def from_prepared_steps(
        *,
        incident_id: str,
        incident_trigger_utc,
        horizon_seconds: int,
        steps: Iterable[PreparedGraphStep],
        snapshot_ids: Iterable[str] | None = None,
    ) -> IncidentInferenceInput:
        step_tuple = tuple(steps)
        ids = tuple(snapshot_ids) if snapshot_ids is not None else tuple(f"window-{index}" for index in range(len(step_tuple)))
        if len(ids) != len(step_tuple):
            raise InferenceContractError("snapshot ID count does not match graph window count")
        return IncidentInferenceInput(
            incident_id=incident_id,
            incident_trigger_utc=incident_trigger_utc,
            horizon_seconds=horizon_seconds,
            windows=tuple(OperationalGraphWindow(snapshot_id, step) for snapshot_id, step in zip(ids, step_tuple)),
        )

    @staticmethod
    def from_snapshots(
        *,
        incident_id: str,
        incident_trigger_utc,
        horizon_seconds: int,
        snapshots: Iterable[MLGraphSnapshot],
        normalizer: NormalizationStats,
    ) -> IncidentInferenceInput:
        snapshots_tuple = tuple(snapshots)
        windows = tuple(
            OperationalGraphWindow(snapshot.snapshot_id, _encoded_to_step(encode_snapshot(snapshot, normalizer)))
            for snapshot in snapshots_tuple
        )
        return IncidentInferenceInput(
            incident_id=incident_id,
            incident_trigger_utc=incident_trigger_utc,
            horizon_seconds=horizon_seconds,
            windows=windows,
        )


@dataclass(frozen=True)
class ReplayAdapter:
    """Replay an existing train/validation sample without using its label."""

    @staticmethod
    def from_prepared_sample(sample: PreparedSample) -> IncidentInferenceInput:
        if sample.split not in {"train", "validation"}:
            raise InferenceContractError("replay is restricted to train and validation samples")
        snapshot_ids = sample.baseline_snapshot_ids + sample.incident_snapshot_ids
        if len(snapshot_ids) != len(sample.model_sequence):
            raise InferenceContractError("prepared sample snapshot metadata is incomplete")
        return OperationalInputAdapter.from_prepared_steps(
            incident_id=sample.incident_id,
            incident_trigger_utc=sample.incident_trigger_utc,
            horizon_seconds=sample.horizon_seconds,
            steps=sample.model_sequence,
            snapshot_ids=snapshot_ids,
        )

    @staticmethod
    def from_samples(samples: Iterable[PreparedSample], *, incident_id: str, horizon_seconds: int) -> IncidentInferenceInput:
        candidates = tuple(
            sample for sample in samples
            if sample.incident_id == incident_id and sample.horizon_seconds == horizon_seconds
        )
        if len(candidates) != 1:
            raise InferenceContractError("replay requires exactly one train/validation sample for the incident and horizon")
        return ReplayAdapter.from_prepared_sample(candidates[0])

    @staticmethod
    def from_dataset(
        dataset: str,
        *,
        split: str,
        incident_id: str,
        horizon_seconds: int,
        split_manifest_path: str | None = None,
    ) -> IncidentInferenceInput:
        if split not in {"train", "validation"}:
            raise InferenceContractError("replay dataset access is restricted to train and validation")
        reader = PreparedDatasetReader(dataset, split_manifest_path=split_manifest_path)
        return ReplayAdapter.from_samples(
            reader.load(split), incident_id=incident_id, horizon_seconds=horizon_seconds
        )
