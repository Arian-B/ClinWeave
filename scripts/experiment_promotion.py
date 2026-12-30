"""Windows-safe validation and promotion for completed ML experiments.

This module validates serialized evidence only. It never trains, reads prepared
test samples, deletes staging trees, or replaces an existing destination.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

from clinweave.ml.ablations import ABLATION_VARIANTS
from clinweave.ml.training import REFIT_PROTOCOL_VERSION


RETRY_ATTEMPTS = 5
RETRY_DELAY_SECONDS = 0.25
HORIZONS = (20, 40, 60)
EXPECTED_REFIT_BUDGETS = {20: 22, 40: 13, 60: 10}
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class PromotionValidationError(ValueError):
    """Raised when a staging tree is not safe to promote."""


def resolve_repository_path(value: Path | str, *, base_dir: Path | None = None) -> Path:
    """Resolve a manifest path independent of caller cwd and host separators.

    Experiment manifests historically stored repository-relative paths using
    ``str(Path(...))``.  That produces backslashes on Windows.  Treat those
    separators as equivalent when reading manifests, then anchor relative
    paths to the repository rather than to the caller's working directory.
    This does not alter the bytes used for hash verification.
    """
    text = os.fspath(value)
    if os.name != "nt" and "\\" in text:
        text = text.replace("\\", "/")
    candidate = Path(text)
    if not candidate.is_absolute():
        candidate = (base_dir or REPOSITORY_ROOT) / candidate
    return candidate.resolve()


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PromotionValidationError(f"cannot read experiment metadata: {path}") from exc
    if not isinstance(value, dict):
        raise PromotionValidationError(f"experiment metadata must be an object: {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise PromotionValidationError(f"cannot hash experiment artifact: {path}") from exc
    return digest.hexdigest()


def _state_dict_fingerprint(state_dict: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for key, tensor in sorted(state_dict.items()):
        try:
            value = tensor.detach().cpu().contiguous()
            raw = value.numpy().tobytes()
            shape = tuple(value.shape)
            dtype = str(value.dtype)
        except (AttributeError, TypeError, ValueError) as exc:
            raise PromotionValidationError("checkpoint state dictionary contains an invalid tensor") from exc
        digest.update(key.encode("utf-8"))
        digest.update(str(shape).encode("ascii"))
        digest.update(dtype.encode("ascii"))
        digest.update(raw)
    return digest.hexdigest()


def _checkpoint_details(path: Path) -> dict[str, str]:
    """Safely inspect a CPU checkpoint and verify its recorded fingerprint."""
    try:
        import torch
    except ImportError as exc:
        raise PromotionValidationError("PyTorch is required to validate experiment checkpoints") from exc
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, TypeError) as exc:
        raise PromotionValidationError(f"cannot safely read checkpoint: {path}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("state_dict"), dict):
        raise PromotionValidationError(f"checkpoint state dictionary is missing: {path}")
    recorded = payload.get("model_state_fingerprint")
    if not isinstance(recorded, str):
        raise PromotionValidationError(f"checkpoint model fingerprint is missing: {path}")
    computed = _state_dict_fingerprint(payload["state_dict"])
    if computed != recorded:
        raise PromotionValidationError(f"checkpoint model fingerprint mismatch: {path}")
    return {"sha256": sha256_file(path), "model_state_fingerprint": computed}


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise PromotionValidationError(f"required experiment artifact is missing: {path}")


def _validate_root_manifest(root: Path, *, expected_schema: str) -> dict[str, Any]:
    manifest_path = root / "experiment_manifest.json"
    _require_file(manifest_path)
    if (root / "experiment_manifest.incomplete.json").exists():
        raise PromotionValidationError(f"incomplete experiment manifest remains: {root}")
    manifest = _read(manifest_path)
    if manifest.get("status") != "complete" or manifest.get("schema_version") not in {"2.4-1", "2.5B-R-1"}:
        raise PromotionValidationError(f"experiment manifest is not complete: {root}")
    if manifest.get("test_loaded") is not False or manifest.get("splits") != ["train", "validation"]:
        raise PromotionValidationError(f"experiment claims unauthorized test access: {root}")
    protocol = manifest.get("protocol_version", manifest.get("refit_protocol_version"))
    if protocol != REFIT_PROTOCOL_VERSION:
        raise PromotionValidationError(f"wrong refit protocol in experiment manifest: {root}")
    if not isinstance(manifest.get("dataset_provenance"), dict):
        raise PromotionValidationError(f"dataset provenance is missing: {root}")
    return manifest


def _validate_common_horizon(
    root: Path,
    metadata: dict[str, Any],
    checkpoint: Path,
    result_paths: tuple[Path, Path],
    prediction_paths: tuple[Path, Path],
    *,
    horizon: int,
    provenance: dict[str, Any],
    checkpoint_details: Callable[[Path], dict[str, str]],
    expected_budgets: dict[int, int] | None = None,
) -> dict[str, Any]:
    if metadata.get("horizon_seconds") != horizon:
        raise PromotionValidationError(f"horizon metadata mismatch: {metadata}")
    if metadata.get("refit_protocol_version") != REFIT_PROTOCOL_VERSION and metadata.get("protocol_version") != REFIT_PROTOCOL_VERSION:
        raise PromotionValidationError(f"horizon uses the wrong refit protocol: {horizon}s")
    if expected_budgets is not None and metadata.get("refit_epoch_budget") != expected_budgets[horizon]:
        raise PromotionValidationError(f"unexpected frozen refit budget at {horizon}s")
    if metadata.get("dataset_provenance") not in (None, provenance):
        raise PromotionValidationError(f"dataset provenance mismatch at {horizon}s")
    for path in result_paths + prediction_paths:
        _require_file(path)
    details = checkpoint_details(checkpoint)
    if metadata.get("checkpoint_sha256") != details["sha256"]:
        raise PromotionValidationError(f"checkpoint hash mismatch at {horizon}s")
    if metadata.get("model_state_fingerprint") != details["model_state_fingerprint"]:
        raise PromotionValidationError(f"model fingerprint mismatch at {horizon}s")
    if not isinstance(metadata.get("configuration_fingerprint"), str):
        raise PromotionValidationError(f"configuration fingerprint missing at {horizon}s")
    parity = metadata.get("reload_parity")
    if not isinstance(parity, dict):
        raise PromotionValidationError(f"reload parity metadata missing at {horizon}s")
    for split, result_path, prediction_path in zip(("train", "validation"), result_paths, prediction_paths):
        result = _read(result_path)
        if result.get("split") != split or result.get("horizon_seconds") != horizon:
            raise PromotionValidationError(f"result identity mismatch: {result_path}")
        if result.get("dataset_provenance") != provenance:
            raise PromotionValidationError(f"result provenance mismatch: {result_path}")
        result_config = result.get("configuration")
        if not isinstance(result_config, dict) or result_config.get("refit_epoch_budget") != metadata.get("refit_epoch_budget"):
            raise PromotionValidationError(f"result frozen configuration mismatch: {result_path}")
        if isinstance(metadata.get("selected_config"), dict) and result_config.get("selected_config") != metadata.get("selected_config"):
            raise PromotionValidationError(f"result selected configuration mismatch: {result_path}")
        prediction = _read(prediction_path)
        records = prediction.get("records")
        if not isinstance(records, list) or not records:
            raise PromotionValidationError(f"prediction records are missing: {prediction_path}")
        metrics = result.get("metrics")
        if not isinstance(metrics, dict) or metrics.get("sample_count") != len(records):
            raise PromotionValidationError(f"result/prediction count mismatch: {result_path}")
        split_parity = parity.get(split)
        if not isinstance(split_parity, dict) or any(split_parity.get(key) is not True for key in ("scores_exact", "rankings_equal", "metrics_equal")):
            raise PromotionValidationError(f"reload parity is incomplete at {horizon}s {split}")
        if split_parity.get("sample_count") != len(records):
            raise PromotionValidationError(f"reload parity count mismatch at {horizon}s {split}")
    return details


def validate_gat_refit_staging(staging: Path | str, *, checkpoint_details: Callable[[Path], dict[str, str]] = _checkpoint_details, require_source: bool = True, expected_budgets: dict[int, int] | None = EXPECTED_REFIT_BUDGETS) -> dict[str, Any]:
    root = Path(staging)
    if not root.is_dir():
        raise PromotionValidationError(f"staging directory does not exist: {root}")
    manifest = _validate_root_manifest(root, expected_schema="2.4-1")
    provenance = manifest["dataset_provenance"]
    source = resolve_repository_path(str(manifest.get("source_training", ""))) / "experiment_manifest.json"
    source_hash = manifest.get("source_training_manifest_sha256")
    if require_source and (not source.is_file() or not isinstance(source_hash, str) or sha256_file(source) != source_hash):
        raise PromotionValidationError("frozen source training manifest is missing or changed")
    details: dict[str, Any] = {"kind": "gatv2-gru", "horizons": []}
    for horizon in HORIZONS:
        metadata_path = root / f"horizon-{horizon}s.json"
        checkpoint = root / "models" / f"gatv2-gru-{horizon}s.pt"
        _require_file(metadata_path)
        metadata = _read(metadata_path)
        part = _validate_common_horizon(
            root, metadata, checkpoint,
            (root / "results" / f"gatv2-gru-train-{horizon}s.json", root / "results" / f"gatv2-gru-validation-{horizon}s.json"),
            (root / "predictions" / f"gatv2-gru-train-{horizon}s.json", root / "predictions" / f"gatv2-gru-validation-{horizon}s.json"),
            horizon=horizon, provenance=provenance, checkpoint_details=checkpoint_details, expected_budgets=expected_budgets,
        )
        details["horizons"].append({"horizon_seconds": horizon, **part})
    if len(details["horizons"]) != len(HORIZONS):
        raise PromotionValidationError("not all expected GATv2-GRU horizons are present")
    return details


def validate_ablation_staging(staging: Path | str, *, checkpoint_details: Callable[[Path], dict[str, str]] = _checkpoint_details) -> dict[str, Any]:
    root = Path(staging)
    if not root.is_dir():
        raise PromotionValidationError(f"staging directory does not exist: {root}")
    manifest = _validate_root_manifest(root, expected_schema="2.5B-R-1")
    provenance = manifest["dataset_provenance"]
    source = resolve_repository_path(str(manifest.get("source_training", ""))) / "experiment_manifest.json"
    source_hash = manifest.get("source_training_manifest_sha256")
    if not source.is_file() or not isinstance(source_hash, str) or sha256_file(source) != source_hash:
        raise PromotionValidationError("frozen source training manifest is missing or changed")
    details: dict[str, Any] = {"kind": "ablations", "variants": []}
    for variant in ABLATION_VARIANTS:
        variant_root = root / "variants" / variant.name
        variant_detail = {"variant": variant.name, "horizons": []}
        for horizon in HORIZONS:
            metadata_path = variant_root / f"horizon-{horizon}s.json"
            checkpoint = variant_root / "models" / f"{variant.name}-{horizon}s.pt"
            _require_file(metadata_path)
            metadata = _read(metadata_path)
            part = _validate_common_horizon(
                root, metadata, checkpoint,
                (variant_root / "results" / f"{variant.name}-train-{horizon}s.json", variant_root / "results" / f"{variant.name}-validation-{horizon}s.json"),
                (variant_root / "predictions" / f"{variant.name}-train-{horizon}s.json", variant_root / "predictions" / f"{variant.name}-validation-{horizon}s.json"),
                horizon=horizon, provenance=provenance, checkpoint_details=checkpoint_details, expected_budgets=EXPECTED_REFIT_BUDGETS,
            )
            variant_detail["horizons"].append({"horizon_seconds": horizon, **part})
        details["variants"].append(variant_detail)
    if len(details["variants"]) != len(ABLATION_VARIANTS):
        raise PromotionValidationError("not all seven ablation variants are present")
    return details


def _transient(exc: OSError) -> bool:
    return exc.errno in {errno.EACCES, errno.EBUSY, errno.EPERM} or getattr(exc, "winerror", None) in {5, 32}


def promote_experiment_staging(
    staging: Path | str,
    destination: Path | str,
    *,
    kind: str,
    validator: Callable[[Path], dict[str, Any]],
    retry_attempts: int = RETRY_ATTEMPTS,
    retry_delay_seconds: float = RETRY_DELAY_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Validate and promote complete staging with bounded lock retries."""
    source = Path(staging)
    target = Path(destination)
    if target.exists():
        raise PromotionValidationError(f"refusing to overwrite existing destination: {target}")
    if retry_attempts < 1 or retry_delay_seconds < 0:
        raise ValueError("invalid promotion retry settings")
    report = validator(source)
    last_error: OSError | None = None
    for attempt in range(retry_attempts):
        if target.exists():
            raise PromotionValidationError(f"destination appeared during promotion; staging preserved: {target}")
        try:
            source.rename(target)
            return {"kind": kind, "attempts": attempt + 1, "validated": report, "destination": str(target)}
        except OSError as exc:
            last_error = exc
            if not _transient(exc) or attempt == retry_attempts - 1:
                raise PromotionValidationError(f"promotion failed; staging preserved: {source}") from exc
            sleep(retry_delay_seconds * (attempt + 1))
    raise PromotionValidationError(f"promotion failed; staging preserved: {source}") from last_error
