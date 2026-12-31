"""Frozen-model operational RCA inference."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..ml.evaluation import RCAOutput, rank_services
from ..ml.inventory import SERVICES
from ..ml.model_registry import (
    frozen_model_entry,
    load_and_verify_registry,
    repository_root,
    resolve_repository_path,
    sha256_file,
)
from ..ml.tensor_adapter import (
    TensorSampleMetadata,
    TensorTemporalSample,
    collate_tensor_sequences,
    tensorize_step,
)
from ..ml.training import load_trained_model
from ..ml.xgb_baseline import XGBRankerRCA
from .contracts import (
    IncidentInferenceInput,
    InferenceContractError,
    InferenceResult,
    RankedServiceCandidate,
    TelemetryCoverage,
)


SUPPORTED_MODEL_IDS = ("gatv2-gru", "xgboost-ranker")


def _coverage(input_data: IncidentInferenceInput) -> TelemetryCoverage:
    nodes = tuple(window.step for window in input_data.windows)
    observed_nodes = sum(sum(1 for value in step.observed_node_mask if value) for step in nodes)
    total_nodes = len(nodes) * len(SERVICES)
    observed_node_measurements = sum(sum(1 for row in step.node_masks for value in row if value) for step in nodes)
    total_node_measurements = len(nodes) * len(SERVICES) * 30
    total_edges = sum(len(step.edge_index[0]) for step in nodes)
    observed_edge_measurements = sum(sum(1 for row in step.edge_masks for value in row if value) for step in nodes)
    total_edge_measurements = total_edges * 3
    return TelemetryCoverage(
        graph_window_count=len(nodes),
        baseline_window_count=len(input_data.baseline_windows),
        incident_window_count=len(input_data.incident_windows),
        observed_node_count=observed_nodes,
        total_node_count=total_nodes,
        observed_node_measurements=observed_node_measurements,
        total_node_measurements=total_node_measurements,
        observed_edge_count=total_edges,
        total_edge_count=total_edges,
        observed_edge_measurements=observed_edge_measurements,
        total_edge_measurements=total_edge_measurements,
        missing_node_measurements=total_node_measurements - observed_node_measurements,
        missing_edge_measurements=total_edge_measurements - observed_edge_measurements,
        observation_end_utc=input_data.observation_end_utc,
        requested_cutoff_utc=input_data.analytical_cutoff_utc,
        incomplete_horizon=input_data.observation_end_utc < input_data.analytical_cutoff_utc,
        baseline_history_sufficient=len(input_data.baseline_windows) >= 3,
    )


def _tensor_batch(input_data: IncidentInferenceInput):
    tensor_steps = tuple(tensorize_step(window.step) for window in input_data.windows)
    metadata = TensorSampleMetadata(
        sample_id=input_data.incident_id,
        incident_id=input_data.incident_id,
        split="operational",
        horizon_seconds=input_data.horizon_seconds,
        incident_trigger_utc=input_data.incident_trigger_utc,
        cutoff_utc=input_data.analytical_cutoff_utc,
        target_service_index=None,
        baseline_snapshot_ids=tuple(window.snapshot_id for window in input_data.baseline_windows),
        incident_snapshot_ids=tuple(window.snapshot_id for window in input_data.incident_windows),
    )
    return collate_tensor_sequences((TensorTemporalSample(tensor_steps, metadata),))


class _NoSupervision:
    """Compatibility sentinel for the frozen XGBoost feature extractor.

    The legacy extractor exposes a relevance field on candidate rows, but its
    feature values do not depend on relevance. Operational inference supplies
    no target; this null sentinel is discarded and never serialized or scored.
    """

    target_service_index = None


@dataclass(frozen=True)
class _XGBOperationalView:
    sample_id: str
    incident_id: str
    split: str
    horizon_seconds: int
    incident_trigger_utc: Any
    cutoff_utc: Any
    model_sequence: tuple[Any, ...]
    baseline_snapshot_ids: tuple[str, ...]
    incident_snapshot_ids: tuple[str, ...]
    label: _NoSupervision = _NoSupervision()


@dataclass
class OperationalRCAEngine:
    """One explicitly selected frozen comparator for operational inference."""

    model_id: str
    model: Any
    model_provenance: dict[str, Any]

    @classmethod
    def from_registry(
        cls,
        registry: Path | str,
        *,
        model_id: str = "gatv2-gru",
        repo_root: Path | None = None,
    ) -> "OperationalRCAEngine":
        if model_id not in SUPPORTED_MODEL_IDS:
            raise InferenceContractError(f"operational model selection must be one of {SUPPORTED_MODEL_IDS}")
        root = (repo_root or repository_root()).resolve()
        manifest = load_and_verify_registry(registry, repo_root=root)
        entry = frozen_model_entry(manifest, model_id)
        registry_manifest = resolve_repository_path(registry, repo_root=root)
        if registry_manifest.is_dir():
            registry_manifest = registry_manifest / "freeze_manifest.json"
        if model_id == "gatv2-gru":
            checkpoints = entry.get("checkpoints")
            if not isinstance(checkpoints, dict) or set(checkpoints) != {"20", "40", "60"}:
                raise InferenceContractError("frozen GATv2-GRU registry entry lacks all horizons")
            model = {
                int(horizon): load_trained_model(
                    resolve_repository_path(path, repo_root=root), expected_horizon=int(horizon)
                )[0]
                for horizon, path in checkpoints.items()
            }
        else:
            directory = entry.get("model_directory")
            if not isinstance(directory, str):
                raise InferenceContractError("frozen XGBoost registry entry lacks a model directory")
            model = XGBRankerRCA.load(resolve_repository_path(directory, repo_root=root))
        provenance = {
            "registry_schema_version": manifest.get("schema_version"),
            "registry_id": manifest.get("registry_id"),
            "registry_manifest_sha256": sha256_file(registry_manifest),
            "registry_code_revision": manifest.get("code_revision"),
            "model_id": model_id,
            "kind": entry.get("kind"),
            "source_directory": entry.get("source_directory"),
            "configuration": entry.get("configuration"),
            "scores_are_probabilities": False,
        }
        return cls(model_id, model, provenance)

    def _scores(self, input_data: IncidentInferenceInput) -> RCAOutput:
        if self.model_id == "gatv2-gru":
            model = self.model.get(input_data.horizon_seconds)
            if model is None:
                raise InferenceContractError(f"no frozen GATv2-GRU checkpoint for {input_data.horizon_seconds}s")
            return model.predict_outputs(_tensor_batch(input_data))[0]
        if self.model_id == "xgboost-ranker":
            view = _XGBOperationalView(
                sample_id=input_data.incident_id,
                incident_id=input_data.incident_id,
                split="operational",
                horizon_seconds=input_data.horizon_seconds,
                incident_trigger_utc=input_data.incident_trigger_utc,
                cutoff_utc=input_data.analytical_cutoff_utc,
                model_sequence=tuple(window.step for window in input_data.windows),
                baseline_snapshot_ids=tuple(window.snapshot_id for window in input_data.baseline_windows),
                incident_snapshot_ids=tuple(window.snapshot_id for window in input_data.incident_windows),
            )
            return self.model.predict(view)
        raise InferenceContractError(f"unsupported operational model: {self.model_id}")

    def infer(self, input_data: IncidentInferenceInput) -> InferenceResult:
        started = time.perf_counter()
        output = self._scores(input_data)
        rankings = rank_services(output)
        elapsed = time.perf_counter() - started
        candidates = tuple(
            RankedServiceCandidate(item.service, item.service_index, item.score, item.ordinal_rank)
            for item in rankings
        )
        return InferenceResult(
            incident_id=input_data.incident_id,
            horizon_seconds=input_data.horizon_seconds,
            analytical_cutoff_utc=input_data.analytical_cutoff_utc,
            ranked_services=candidates,
            model_id=self.model_id,
            model_provenance=dict(self.model_provenance),
            telemetry_coverage=_coverage(input_data),
            inference_runtime_seconds=elapsed,
        )

    def explain(self, input_data: IncidentInferenceInput, result: InferenceResult | None = None, *, config: Any = None):
        """Return a bounded explanation for this engine's operational result."""
        from .explainability import explain_inference

        return explain_inference(self, input_data, result, config=config)
