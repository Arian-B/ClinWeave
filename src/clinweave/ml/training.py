"""Reproducible, train/validation-only GATv2-GRU training utilities.

This module imports PyTorch lazily and never opens the held-out test partition.
It trains one model per analysis horizon, groups cross-validation by incident,
and serializes only model state dictionaries plus JSON-compatible metadata.
"""

from __future__ import annotations

import json
import hashlib
import random
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from .evaluation import (
    HORIZONS_SECONDS,
    PreparedSample,
    RCAOutput,
    TestDataAccessError,
    evaluate_predictions,
)
from .gat_gru import GAT_GRU_SCHEMA_VERSION, GATGRUError, GATv2GRUConfig, GATv2GRURCA
from .inventory import SERVICES
from .tensor_adapter import EDGE_FEATURE_WIDTH, NODE_FEATURE_WIDTH, SERVICE_COUNT, collate_temporal_samples


TRAINING_SCHEMA_VERSION = "2.4-1"
REFIT_PROTOCOL_VERSION = "2.5B-R-1"
DEFAULT_MAX_EPOCHS = 100
DEFAULT_PATIENCE = 15
DEFAULT_GRADIENT_CLIP_NORM = 1.0


class TrainingContractError(ValueError):
    """Raised for invalid training data, configuration or model artifacts."""


@dataclass(frozen=True)
class TrainingConfig:
    """One deliberately small candidate configuration."""

    hidden_dim: int
    learning_rate: float
    dropout: float
    batch_size: int = 8
    max_epochs: int = DEFAULT_MAX_EPOCHS
    patience: int = DEFAULT_PATIENCE
    gradient_clip_norm: float = DEFAULT_GRADIENT_CLIP_NORM
    weight_decay: float = 1.0e-4
    threads: int = 1
    seed: int = 0

    def __post_init__(self) -> None:
        if self.hidden_dim <= 0 or self.batch_size <= 0 or self.max_epochs <= 0 or self.patience < 0 or self.threads <= 0:
            raise TrainingContractError("training dimensions and limits must be positive")
        if self.learning_rate <= 0.0 or self.gradient_clip_norm <= 0.0 or self.weight_decay < 0.0:
            raise TrainingContractError("training rates and clipping values are invalid")
        if not 0.0 <= self.dropout < 1.0:
            raise TrainingContractError("dropout must be in [0,1)")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class FoldAssignment:
    fold_index: int
    validation_incident_ids: tuple[str, ...]
    training_incident_ids: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "fold_index": self.fold_index,
            "validation_incident_ids": list(self.validation_incident_ids),
            "training_incident_ids": list(self.training_incident_ids),
        }


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    train_loss: float
    validation_mrr: float | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class FoldTrainingResult:
    fold_index: int
    best_epoch: int
    best_mrr: float
    history: tuple[EpochRecord, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "fold_index": self.fold_index,
            "best_epoch": self.best_epoch,
            "best_mrr": self.best_mrr,
            "history": [record.as_dict() for record in self.history],
        }


@dataclass(frozen=True)
class HorizonTrainingResult:
    horizon_seconds: int
    model: GATv2GRURCA
    selected_config: TrainingConfig
    folds: tuple[FoldAssignment, ...]
    candidate_scores: tuple[dict[str, object], ...]
    fold_results: tuple[FoldTrainingResult, ...]
    refit_history: tuple[EpochRecord, ...]
    refit_epoch_budget: int
    parameter_count: int
    runtime_seconds: float

    def metadata(self) -> dict[str, object]:
        refit_metadata = getattr(self.model, "_refit_metadata", {})
        return {
            "schema_version": TRAINING_SCHEMA_VERSION,
            "model_schema_version": GAT_GRU_SCHEMA_VERSION,
            "horizon_seconds": self.horizon_seconds,
            "selected_config": self.selected_config.as_dict(),
            "candidate_scores": list(self.candidate_scores),
            "fold_assignments": [fold.as_dict() for fold in self.folds],
            "fold_results": [result.as_dict() for result in self.fold_results],
            "refit_history": [record.as_dict() for record in self.refit_history],
            "refit_epoch_budget": self.refit_epoch_budget,
            "parameter_count": self.parameter_count,
            "runtime_seconds": self.runtime_seconds,
            "services": list(SERVICES),
            "feature_schema": {
                "node_features": [SERVICE_COUNT, NODE_FEATURE_WIDTH],
                "observed_node_mask": [SERVICE_COUNT],
                "edge_index": [2, "E_t"],
                "edge_attributes": ["E_t", EDGE_FEATURE_WIDTH],
            },
            "selection_metric": "mean_cross_validation_mrr",
            "cv_preprocessing_note": "normalization was fitted once on all training baselines; CV scores are comparative, not unbiased fold-preprocessed estimates",
            "refit_protocol_version": refit_metadata.get("protocol_version", REFIT_PROTOCOL_VERSION),
            "refit_seed": refit_metadata.get("refit_seed", self.model.config.random_seed),
            "rng_reset": refit_metadata.get("rng_reset", {}),
            "model_state_fingerprint": refit_metadata.get("model_state_fingerprint"),
        }


@dataclass(frozen=True)
class FixedHorizonTrainingResult:
    """One deterministic refit used by matched architecture ablations.

    Unlike :class:`HorizonTrainingResult`, this deliberately does not perform
    a new search or cross-validation.  The caller supplies the already
    selected Checkpoint 2.4 configuration and epoch budget so every ablation
    is compared under the same training policy.
    """

    horizon_seconds: int
    model: GATv2GRURCA
    training_config: TrainingConfig
    history: tuple[EpochRecord, ...]
    epoch_budget: int
    parameter_count: int
    runtime_seconds: float

    def metadata(self) -> dict[str, object]:
        refit_metadata = getattr(self.model, "_refit_metadata", {})
        return {
            "schema_version": TRAINING_SCHEMA_VERSION,
            "model_schema_version": GAT_GRU_SCHEMA_VERSION,
            "horizon_seconds": self.horizon_seconds,
            "training_config": self.training_config.as_dict(),
            "epoch_budget": self.epoch_budget,
            "history": [record.as_dict() for record in self.history],
            "parameter_count": self.parameter_count,
            "runtime_seconds": self.runtime_seconds,
            "services": list(SERVICES),
            "refit_protocol_version": refit_metadata.get("protocol_version", REFIT_PROTOCOL_VERSION),
            "refit_seed": refit_metadata.get("refit_seed", self.training_config.seed),
            "rng_reset": refit_metadata.get("rng_reset", {}),
            "model_state_fingerprint": refit_metadata.get("model_state_fingerprint"),
        }


def initial_search_configs(
    *,
    seed: int = 0,
    batch_size: int = 8,
    max_epochs: int = DEFAULT_MAX_EPOCHS,
    patience: int = DEFAULT_PATIENCE,
    threads: int = 1,
) -> tuple[TrainingConfig, ...]:
    """Return the documented non-Cartesian three-configuration search."""
    return (
        TrainingConfig(16, 0.001, 0.1, batch_size, max_epochs, patience, threads=threads, seed=seed),
        TrainingConfig(32, 0.001, 0.2, batch_size, max_epochs, patience, threads=threads, seed=seed),
        TrainingConfig(32, 0.003, 0.1, batch_size, max_epochs, patience, threads=threads, seed=seed),
    )


def configure_cpu_runtime(seed: int, threads: int = 1) -> dict[str, object]:
    """Reset all supported RNGs and bound CPU threads.

    This is deliberately called immediately before a refit as well as before
    cross-validation.  In particular, model construction and dropout must not
    inherit an incidental RNG state left by an earlier fold.
    """
    if threads <= 0:
        raise TrainingContractError("threads must be positive")
    try:
        import torch
    except ImportError as exc:
        raise TrainingContractError("PyTorch is required for GATv2-GRU training") from exc
    random.seed(seed)
    try:
        import numpy as np
    except ImportError as exc:
        raise TrainingContractError("NumPy is required for deterministic ML training") from exc
    np.random.seed(seed)
    try:
        torch.set_num_threads(threads)
    except RuntimeError as exc:
        if torch.get_num_threads() != threads:
            raise TrainingContractError("PyTorch thread configuration must be set before parallel work starts") from exc
    try:
        torch.set_num_interop_threads(threads)
    except RuntimeError as exc:
        if torch.get_num_interop_threads() != threads:
            raise TrainingContractError("PyTorch interop thread configuration is already fixed to another value") from exc
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    return {
        "device": "cpu",
        "threads": threads,
        "deterministic_algorithms": True,
        "seed": seed,
        "python_random_reset": True,
        "numpy_random_reset": True,
        "torch_random_reset": True,
        "policy": "python_numpy_torch_reset_immediately_before_model_construction",
    }


def model_state_fingerprint(model: GATv2GRURCA) -> str:
    """Hash model state tensors in stable key order for refit parity checks."""
    digest = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def configuration_fingerprint(payload: Mapping[str, object]) -> str:
    """Return a stable fingerprint for serialized training configuration."""
    encoded = json.dumps(dict(payload), sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_incident_folds(samples: Iterable[PreparedSample], *, n_splits: int = 3, seed: int = 0) -> tuple[FoldAssignment, ...]:
    """Create deterministic incident-level, approximately stratified folds.

    A single global cursor is carried between strata.  Restarting at fold zero
    for every sparse stratum concentrates singleton validation incidents in
    the first fold and can leave later training folds empty.
    """
    sample_tuple = tuple(samples)
    if not isinstance(n_splits, int) or isinstance(n_splits, bool) or n_splits < 2:
        raise TrainingContractError("n_splits must be an integer of at least two")
    by_incident: dict[str, tuple[int, str]] = {}
    for sample in sample_tuple:
        if sample.split == "test":
            raise TestDataAccessError("training folds cannot include the held-out test split")
        stratum = (sample.label.target_service_index, sample.label.fault_type or "<unknown>")
        previous = by_incident.setdefault(sample.incident_id, stratum)
        if previous != stratum:
            raise TrainingContractError("one incident has inconsistent service/fault strata")
    if len(by_incident) < n_splits:
        raise TrainingContractError("n_splits cannot exceed the number of incidents")
    buckets: list[list[str]] = [[] for _ in range(n_splits)]
    strata: dict[tuple[int, str], list[str]] = {}
    for incident_id, stratum in by_incident.items():
        strata.setdefault(stratum, []).append(incident_id)
    fold_cursor = 0
    for stratum_index, stratum in enumerate(sorted(strata)):
        incident_ids = sorted(strata[stratum])
        random.Random(seed + stratum_index).shuffle(incident_ids)
        for position, incident_id in enumerate(incident_ids):
            buckets[(fold_cursor + position) % n_splits].append(incident_id)
        fold_cursor = (fold_cursor + len(incident_ids)) % n_splits
    if any(not bucket for bucket in buckets):
        raise TrainingContractError("incident allocation produced an empty validation fold")
    all_ids = set(by_incident)
    return tuple(
        FoldAssignment(
            fold_index=fold_index,
            validation_incident_ids=tuple(sorted(bucket)),
            training_incident_ids=tuple(sorted(all_ids - set(bucket))),
        )
        for fold_index, bucket in enumerate(buckets)
    )


def _select_samples(samples: Iterable[PreparedSample], incident_ids: set[str], horizon_seconds: int) -> tuple[PreparedSample, ...]:
    selected = tuple(sorted((sample for sample in samples if sample.incident_id in incident_ids and sample.horizon_seconds == horizon_seconds), key=lambda item: item.sample_id))
    if len({sample.incident_id for sample in selected}) != len(selected):
        raise TrainingContractError("derived samples from one incident were duplicated in a fold")
    if any(sample.split == "test" for sample in selected):
        raise TestDataAccessError("training cannot consume the held-out test split")
    return selected


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise TrainingContractError("PyTorch is required for GATv2-GRU training") from exc
    return torch


def _batches(samples: tuple[PreparedSample, ...], batch_size: int):
    for offset in range(0, len(samples), batch_size):
        yield samples[offset : offset + batch_size]


def _finite_loss(torch: Any, loss: Any, context: str) -> None:
    if not bool(torch.isfinite(loss).all()):
        raise TrainingContractError(f"non-finite loss encountered during {context}")


def _train_epoch(model: GATv2GRURCA, samples: tuple[PreparedSample, ...], config: TrainingConfig, torch: Any) -> float:
    model.train()
    optimizer = getattr(model, "_active_optimizer", None)
    if optimizer is None:
        raise TrainingContractError("internal optimizer is not initialized")
    losses: list[float] = []
    for batch_samples in _batches(samples, config.batch_size):
        batch = collate_temporal_samples(batch_samples)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch)
        loss = torch.nn.functional.cross_entropy(logits, batch.target_service_index)
        _finite_loss(torch, loss, "training")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
        _finite_loss(torch, gradient_norm, "gradient clipping")
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    if not losses:
        raise TrainingContractError("training fold is empty")
    return sum(losses) / len(losses)


def _predict(
    model: GATv2GRURCA,
    samples: tuple[PreparedSample, ...],
    batch_size: int,
    *,
    authorize_test: bool = False,
) -> dict[str, RCAOutput]:
    if not authorize_test and any(sample.split == "test" for sample in samples):
        raise TestDataAccessError("prediction cannot consume the held-out test split")
    torch = _torch()
    outputs: dict[str, RCAOutput] = {}
    model.eval()
    with torch.no_grad():
        for batch_samples in _batches(samples, batch_size):
            batch = collate_temporal_samples(batch_samples, authorize_test=authorize_test)
            for sample, output in zip(batch_samples, model.predict_outputs(batch)):
                outputs[sample.sample_id] = output
    return outputs


def _start_model(config: TrainingConfig, model_overrides: Mapping[str, object] | None = None) -> GATv2GRURCA:
    architecture = {
        "hidden_dim": config.hidden_dim,
        "dropout": config.dropout,
        "random_seed": config.seed,
    }
    if model_overrides:
        allowed = {
            "reverse_message_direction",
            "use_spatial_encoder",
            "use_temporal_encoder",
            "use_edge_attributes",
            "use_feature_masks",
            "use_observed_node_mask",
        }
        unknown = set(model_overrides) - allowed
        if unknown:
            raise TrainingContractError(f"unsupported model override(s): {sorted(unknown)}")
        architecture.update(model_overrides)
    model = GATv2GRURCA(
        GATv2GRUConfig(**architecture)
    )
    torch = _torch()
    model._active_optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    return model


def _fit_with_validation(
    train_samples: tuple[PreparedSample, ...],
    validation_samples: tuple[PreparedSample, ...] | None,
    horizon_seconds: int,
    config: TrainingConfig,
    *,
    progress: Callable[[str], None] | None = None,
    model_overrides: Mapping[str, object] | None = None,
) -> tuple[GATv2GRURCA, tuple[EpochRecord, ...], int, float]:
    if not train_samples or any(sample.horizon_seconds != horizon_seconds for sample in train_samples):
        raise TrainingContractError("training samples do not match the requested horizon")
    if validation_samples is not None and not validation_samples:
        raise TrainingContractError("validation fold is empty")
    torch = _torch()
    model = _start_model(config, model_overrides)
    best_state: dict[str, Any] | None = None
    best_mrr = float("-inf")
    best_epoch = 0
    stale_epochs = 0
    history: list[EpochRecord] = []
    for epoch in range(1, config.max_epochs + 1):
        train_loss = _train_epoch(model, train_samples, config, torch)
        validation_mrr: float | None = None
        if validation_samples is not None:
            predictions = _predict(model, validation_samples, config.batch_size)
            metrics = evaluate_predictions(validation_samples, predictions, split=validation_samples[0].split, horizon_seconds=horizon_seconds)
            validation_mrr = metrics.mean_reciprocal_rank
            if validation_mrr > best_mrr + 1.0e-12:
                best_mrr = validation_mrr
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
        else:
            best_epoch = epoch
        history.append(EpochRecord(epoch, train_loss, validation_mrr))
        if progress:
            progress(f"epoch={epoch} train_loss={train_loss:.6f}" + (f" val_mrr={validation_mrr:.6f}" if validation_mrr is not None else ""))
        if validation_samples is not None and stale_epochs >= config.patience:
            break
    if validation_samples is not None:
        if best_state is None or best_epoch <= 0:
            raise TrainingContractError("no finite validation checkpoint was produced")
        model.load_state_dict(best_state)
    return model, tuple(history), best_epoch, best_mrr if validation_samples is not None else float("nan")


def train_horizon(
    samples: Iterable[PreparedSample],
    horizon_seconds: int,
    *,
    seed: int = 0,
    search_configs: tuple[TrainingConfig, ...] | None = None,
    n_splits: int = 3,
    progress: Callable[[str], None] | None = None,
) -> HorizonTrainingResult:
    """Cross-validate and refit one horizon without reading validation/test data."""
    if horizon_seconds not in HORIZONS_SECONDS:
        raise TrainingContractError(f"unsupported horizon: {horizon_seconds}")
    sample_tuple = tuple(sorted(samples, key=lambda item: item.sample_id))
    if not sample_tuple or any(sample.split != "train" for sample in sample_tuple):
        raise TrainingContractError("horizon training requires training-partition samples only")
    if any(sample.horizon_seconds != horizon_seconds for sample in sample_tuple):
        raise TrainingContractError("mixed horizons passed to train_horizon")
    configs = search_configs or initial_search_configs(seed=seed)
    if any(config.threads != configs[0].threads for config in configs):
        raise TrainingContractError("all search configurations must use the same thread bound")
    configure_cpu_runtime(seed, configs[0].threads)
    folds = build_incident_folds(sample_tuple, n_splits=n_splits, seed=seed)
    started = time.perf_counter()
    candidate_scores: list[dict[str, object]] = []
    all_fold_results_by_config: list[tuple[FoldTrainingResult, ...]] = []
    for config_index, config in enumerate(configs):
        fold_results: list[FoldTrainingResult] = []
        for fold in folds:
            fold_seed = seed + (config_index + 1) * 1000 + fold.fold_index
            fold_config = TrainingConfig(**{**config.as_dict(), "seed": fold_seed})
            train_fold = _select_samples(sample_tuple, set(fold.training_incident_ids), horizon_seconds)
            validation_fold = _select_samples(sample_tuple, set(fold.validation_incident_ids), horizon_seconds)
            _, history, best_epoch, best_mrr = _fit_with_validation(train_fold, validation_fold, horizon_seconds, fold_config, progress=progress)
            fold_results.append(FoldTrainingResult(fold.fold_index, best_epoch, best_mrr, history))
        mean_mrr = sum(result.best_mrr for result in fold_results) / len(fold_results)
        candidate_scores.append({"configuration_index": config_index, "configuration": config.as_dict(), "fold_mrr": [result.best_mrr for result in fold_results], "mean_mrr": mean_mrr})
        all_fold_results_by_config.append(tuple(fold_results))
    if not candidate_scores:
        raise TrainingContractError("no model configurations were supplied")
    selected_index = max(range(len(candidate_scores)), key=lambda index: (float(candidate_scores[index]["mean_mrr"]), -index))
    selected_config = configs[selected_index]
    selected_fold_results = all_fold_results_by_config[selected_index]
    refit_epochs = max(1, min(selected_config.max_epochs, int(round(statistics.median(result.best_epoch for result in selected_fold_results)))))
    refit_config = TrainingConfig(**{**selected_config.as_dict(), "max_epochs": refit_epochs, "patience": 0, "seed": seed + 9000})
    refit_result = final_refit_horizon(
        sample_tuple,
        horizon_seconds,
        config=selected_config,
        epoch_budget=refit_epochs,
        refit_seed=refit_config.seed,
        progress=progress,
    )
    model = refit_result.model
    return HorizonTrainingResult(
        horizon_seconds=horizon_seconds,
        model=model,
        selected_config=selected_config,
        folds=folds,
        candidate_scores=tuple(candidate_scores),
        fold_results=selected_fold_results,
        refit_history=refit_result.history,
        refit_epoch_budget=refit_epochs,
        parameter_count=model.parameter_count(),
        runtime_seconds=time.perf_counter() - started,
    )


def train_fixed_horizon(
    samples: Iterable[PreparedSample],
    horizon_seconds: int,
    *,
    config: TrainingConfig,
    epoch_budget: int,
    model_overrides: Mapping[str, object] | None = None,
    progress: Callable[[str], None] | None = None,
) -> FixedHorizonTrainingResult:
    """Compatibility wrapper for the shared deterministic final refit.

    This is intentionally separate from :func:`train_horizon`: ablation
    variants must not select different settings or use validation for tuning.
    Only training-partition samples are accepted and the sample order remains
    the stable sample-id order used by the original trainer.
    """
    return final_refit_horizon(
        samples,
        horizon_seconds,
        config=config,
        epoch_budget=epoch_budget,
        refit_seed=config.seed,
        model_overrides=model_overrides,
        progress=progress,
    )


def final_refit_horizon(
    samples: Iterable[PreparedSample],
    horizon_seconds: int,
    *,
    config: TrainingConfig,
    epoch_budget: int,
    refit_seed: int | None = None,
    model_overrides: Mapping[str, object] | None = None,
    progress: Callable[[str], None] | None = None,
) -> FixedHorizonTrainingResult:
    """Train one frozen final model under the shared Checkpoint 2.5B-R policy.

    RNG reset occurs immediately before model construction.  Both standalone
    refits and matched ablations use this entry point; the only permitted
    differences are their explicitly supplied architecture overrides and
    transformed in-memory inputs.
    """
    if horizon_seconds not in HORIZONS_SECONDS:
        raise TrainingContractError(f"unsupported horizon: {horizon_seconds}")
    if not isinstance(epoch_budget, int) or isinstance(epoch_budget, bool) or epoch_budget <= 0:
        raise TrainingContractError("epoch_budget must be a positive integer")
    sample_tuple = tuple(sorted(samples, key=lambda item: item.sample_id))
    if not sample_tuple or any(sample.split != "train" for sample in sample_tuple):
        raise TrainingContractError("final refit requires training-partition samples only")
    if any(sample.horizon_seconds != horizon_seconds for sample in sample_tuple):
        raise TrainingContractError("mixed horizons passed to final_refit_horizon")
    if len({sample.incident_id for sample in sample_tuple}) != len(sample_tuple):
        raise TrainingContractError("final refit requires one sample per incident")
    seed = config.seed if refit_seed is None else refit_seed
    fixed_config = TrainingConfig(**{**config.as_dict(), "max_epochs": epoch_budget, "patience": 0, "seed": seed})
    rng_metadata = configure_cpu_runtime(seed, fixed_config.threads)
    started = time.perf_counter()
    model, history, _, _ = _fit_with_validation(
        sample_tuple,
        None,
        horizon_seconds,
        fixed_config,
        progress=progress,
        model_overrides=model_overrides,
    )
    if hasattr(model, "_active_optimizer"):
        delattr(model, "_active_optimizer")
    result = FixedHorizonTrainingResult(
        horizon_seconds=horizon_seconds,
        model=model,
        training_config=fixed_config,
        history=history,
        epoch_budget=epoch_budget,
        parameter_count=model.parameter_count(),
        runtime_seconds=time.perf_counter() - started,
    )
    # Kept as an attribute for runner metadata without changing the typed
    # result contract consumed by existing callers.
    result.model._refit_metadata = {
        "protocol_version": REFIT_PROTOCOL_VERSION,
        "rng_reset": rng_metadata,
        "refit_seed": seed,
        "model_state_fingerprint": model_state_fingerprint(model),
    }
    return result


def save_checkpoint(result: HorizonTrainingResult, path: Path | str) -> Path:
    """Save a state dictionary with primitive metadata only."""
    torch = _torch()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": TRAINING_SCHEMA_VERSION,
        "model_schema_version": GAT_GRU_SCHEMA_VERSION,
        "horizon_seconds": result.horizon_seconds,
        "services": list(SERVICES),
        "feature_schema": {
            "node_features": [SERVICE_COUNT, NODE_FEATURE_WIDTH],
            "observed_node_mask": [SERVICE_COUNT],
            "edge_index": [2, "E_t"],
            "edge_attributes": ["E_t", EDGE_FEATURE_WIDTH],
        },
        "architecture_config": result.model.config.as_dict(),
        "selected_training_config": result.selected_config.as_dict(),
        "refit_protocol_version": REFIT_PROTOCOL_VERSION,
        "refit_seed": result.model.config.random_seed,
        "model_state_fingerprint": model_state_fingerprint(result.model),
        "configuration_fingerprint": configuration_fingerprint({
            "architecture_config": result.model.config.as_dict(),
            "selected_training_config": result.selected_config.as_dict(),
            "refit_epoch_budget": result.refit_epoch_budget,
        }),
        "state_dict": {key: value.detach().cpu() for key, value in result.model.state_dict().items()},
    }
    torch.save(payload, destination)
    return destination


def save_refit_checkpoint(
    result: FixedHorizonTrainingResult,
    path: Path | str,
    *,
    selected_config: TrainingConfig,
    refit_epoch_budget: int,
    provenance: Mapping[str, object] | None = None,
) -> Path:
    """Serialize a standalone or ablation final refit without overwriting."""
    torch = _torch()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "schema_version": TRAINING_SCHEMA_VERSION,
        "model_schema_version": GAT_GRU_SCHEMA_VERSION,
        "horizon_seconds": result.horizon_seconds,
        "services": list(SERVICES),
        "feature_schema": {
            "node_features": [SERVICE_COUNT, NODE_FEATURE_WIDTH],
            "observed_node_mask": [SERVICE_COUNT],
            "edge_index": [2, "E_t"],
            "edge_attributes": ["E_t", EDGE_FEATURE_WIDTH],
        },
        "architecture_config": result.model.config.as_dict(),
        "selected_training_config": selected_config.as_dict(),
        "actual_training_config": result.training_config.as_dict(),
        "refit_epoch_budget": refit_epoch_budget,
        "refit_protocol_version": REFIT_PROTOCOL_VERSION,
        "refit_seed": result.training_config.seed,
        "model_state_fingerprint": model_state_fingerprint(result.model),
        "configuration_fingerprint": configuration_fingerprint({
            "architecture_config": result.model.config.as_dict(),
            "selected_training_config": selected_config.as_dict(),
            "actual_training_config": result.training_config.as_dict(),
            "refit_epoch_budget": refit_epoch_budget,
        }),
        "dataset_provenance": dict(provenance or {}),
        "state_dict": {key: value.detach().cpu() for key, value in result.model.state_dict().items()},
    }
    torch.save(payload, destination)
    return destination


def verify_checkpoint_reload_parity(
    model: GATv2GRURCA,
    checkpoint: Path | str,
    samples: Iterable[PreparedSample],
    *,
    split: str,
    horizon_seconds: int,
    batch_size: int = 8,
) -> dict[str, object]:
    """Compare in-memory and safely reloaded train/validation predictions."""
    sample_tuple = tuple(sorted(samples, key=lambda item: item.sample_id))
    if split not in {"train", "validation"} or any(sample.split != split for sample in sample_tuple):
        raise TrainingContractError("reload parity accepts one train or validation partition only")
    restored, _ = load_trained_model(checkpoint, expected_horizon=horizon_seconds)
    first = predict_with_trained_model(model, sample_tuple, batch_size=batch_size)
    second = predict_with_trained_model(restored, sample_tuple, batch_size=batch_size)
    if first.keys() != second.keys():
        raise TrainingContractError("checkpoint reload changed prediction identities")
    score_equal = all(first[key].scores == second[key].scores for key in first)
    from .evaluation import rank_services
    ranking_equal = all(
        tuple(item.service_index for item in rank_services(first[key]))
        == tuple(item.service_index for item in rank_services(second[key]))
        for key in first
    )
    metrics_first = evaluate_predictions(sample_tuple, first, split=split, horizon_seconds=horizon_seconds).to_dict()
    metrics_second = evaluate_predictions(sample_tuple, second, split=split, horizon_seconds=horizon_seconds).to_dict()
    metrics_equal = metrics_first == metrics_second
    if not (score_equal and ranking_equal and metrics_equal):
        raise TrainingContractError("checkpoint reload parity failed")
    return {
        "split": split,
        "horizon_seconds": horizon_seconds,
        "sample_count": len(sample_tuple),
        "scores_exact": score_equal,
        "rankings_equal": ranking_equal,
        "metrics_equal": metrics_equal,
        "in_memory_metrics": metrics_first,
        "reloaded_metrics": metrics_second,
        "model_state_fingerprint": model_state_fingerprint(restored),
    }


def load_trained_model(path: Path | str, *, expected_horizon: int | None = None) -> tuple[GATv2GRURCA, dict[str, object]]:
    """Safely reload a CPU state dictionary and validate its horizon metadata."""
    torch = _torch()
    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise TrainingContractError("this PyTorch version lacks safe weights_only loading") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != TRAINING_SCHEMA_VERSION:
        raise TrainingContractError("unsupported GATv2-GRU checkpoint schema")
    horizon = payload.get("horizon_seconds")
    config_payload = payload.get("architecture_config")
    state_dict = payload.get("state_dict")
    expected_schema = {
        "node_features": [SERVICE_COUNT, NODE_FEATURE_WIDTH],
        "observed_node_mask": [SERVICE_COUNT],
        "edge_index": [2, "E_t"],
        "edge_attributes": ["E_t", EDGE_FEATURE_WIDTH],
    }
    if (
        not isinstance(horizon, int)
        or horizon not in HORIZONS_SECONDS
        or payload.get("services") != list(SERVICES)
        or payload.get("feature_schema") != expected_schema
        or not isinstance(config_payload, dict)
        or not isinstance(state_dict, dict)
    ):
        raise TrainingContractError("checkpoint metadata is malformed")
    if expected_horizon is not None and horizon != expected_horizon:
        raise TrainingContractError("checkpoint horizon does not match requested horizon")
    try:
        config = GATv2GRUConfig(**{key: config_payload[key] for key in GATv2GRUConfig.__dataclass_fields__})
        model = GATv2GRURCA(config)
        model.load_state_dict(state_dict)
    except (KeyError, TypeError, GATGRUError, RuntimeError) as exc:
        raise TrainingContractError("checkpoint architecture or state dictionary is invalid") from exc
    return model, {"horizon_seconds": horizon, "architecture_config": dict(config_payload), "schema_version": payload["schema_version"]}


def predict_with_trained_model(
    model: GATv2GRURCA,
    samples: Iterable[PreparedSample],
    *,
    batch_size: int = 8,
    authorize_test: bool = False,
) -> dict[str, RCAOutput]:
    """Run inference, defaulting to train/validation samples only."""
    sample_tuple = tuple(sorted(samples, key=lambda item: item.sample_id))
    if not authorize_test and any(sample.split == "test" for sample in sample_tuple):
        raise TestDataAccessError("inference cannot consume the held-out test split")
    return _predict(model, sample_tuple, batch_size, authorize_test=authorize_test)


def save_json(path: Path | str, payload: Mapping[str, object]) -> None:
    Path(path).write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
