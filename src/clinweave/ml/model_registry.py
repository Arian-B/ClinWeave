"""Hash-verified frozen model registry for the final held-out evaluation.

The registry contains references to canonical research artifacts; it does not
copy, retrain, or select models.  Registry verification hashes the referenced
files before every evaluation so a changed checkpoint cannot silently enter the
final comparison.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Callable, Iterable

from .ablations import ABLATION_VARIANTS
from .evaluation import HORIZONS_SECONDS
from .inventory import INVENTORY_VERSION, SERVICES


REGISTRY_SCHEMA_VERSION = "2.5C-1"
REGISTRY_FILENAME = "freeze_manifest.json"
FROZEN_MODEL_IDS = (
    "uniform-random",
    "statistical",
    "graph-statistical",
    "dependency-aware-statistical",
    "xgboost-ranker",
    "gatv2-gru",
    "gru-only",
    "gatv2-only",
    "without-edge-attributes",
    "without-application-logs",
    "without-traces",
    "metrics-only",
)
ABLATION_MODEL_IDS = frozenset(FROZEN_MODEL_IDS[6:])


class RegistryError(ValueError):
    """Raised when a freeze manifest or canonical model artifact is unsafe."""


def repository_root() -> Path:
    """Return the repository root for an installed-from-source checkout.

    ``model_registry.py`` is four levels below the repository root:
    ``<repo>/src/clinweave/ml/model_registry.py``.  Keeping this resolution
    here makes registry paths independent of the caller's working directory.
    """
    return Path(__file__).resolve().parents[3]


def resolve_repository_path(value: Path | str, *, repo_root: Path | None = None) -> Path:
    """Resolve repository-relative paths using host-independent separators."""
    text = os.fspath(value)
    if os.name != "nt" and "\\" in text:
        text = text.replace("\\", "/")
    candidate = Path(text)
    root = (repo_root or repository_root()).resolve()
    if not candidate.is_absolute():
        candidate = root / candidate
    return candidate.resolve()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise RegistryError(f"cannot hash registry artifact: {path}") from exc
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RegistryError(f"cannot read registry JSON: {path}") from exc
    if not isinstance(value, dict):
        raise RegistryError(f"registry JSON must be an object: {path}")
    return value


def _repo_path(value: Path | str, repo_root: Path) -> Path:
    return resolve_repository_path(value, repo_root=repo_root)


def _relative(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError as exc:
        raise RegistryError(f"registry artifact must be inside repository: {path}") from exc


def _artifact(path: Path, repo_root: Path) -> dict[str, str]:
    if not path.is_file():
        raise RegistryError(f"required registry artifact is missing: {path}")
    return {"path": _relative(path, repo_root), "sha256": sha256_file(path)}


def _artifact_list(paths: Iterable[Path], repo_root: Path) -> list[dict[str, str]]:
    unique = {path.resolve(): path for path in paths}
    return [_artifact(path, repo_root) for path in sorted(unique.values(), key=lambda item: item.as_posix())]


def _code_revision(repo_root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    revision = result.stdout.strip()
    return revision or "unavailable"


def _validate_dataset_manifest(dataset: Path, repo_root: Path) -> dict[str, Any]:
    manifest_path = dataset / "dataset_manifest.json"
    manifest = _read_json(manifest_path)
    if manifest.get("schema_version") != "2.1E-1":
        raise RegistryError("unsupported prepared dataset schema")
    if manifest.get("campaign_id") != "clinweave-final-001" or manifest.get("campaign_purpose") != "final":
        raise RegistryError("only the final campaign may be frozen")
    if manifest.get("inventory_version") != INVENTORY_VERSION or tuple(manifest.get("services", ())) != SERVICES:
        raise RegistryError("prepared dataset inventory is incompatible")
    if manifest.get("sample_counts") != {"train": 189, "validation": 63, "test": 63}:
        raise RegistryError("prepared dataset sample counts are not the final 189/63/63 contract")
    if manifest.get("incident_counts") != {"train": 63, "validation": 21, "test": 21}:
        raise RegistryError("prepared dataset incident counts are not the final 63/21/21 contract")
    if manifest.get("labels_separate") is not True or tuple(manifest.get("horizons_seconds", ())) != HORIZONS_SECONDS:
        raise RegistryError("prepared dataset label or horizon contract is invalid")
    raw_provenance = manifest.get("provenance")
    if not isinstance(raw_provenance, dict) or raw_provenance.get("qualification_and_attempts_excluded") is not True:
        raise RegistryError("prepared dataset provenance does not exclude qualification and failed attempts")
    normalization = manifest.get("normalization")
    if not isinstance(normalization, dict) or normalization.get("fitting_scope") != "training_incident_baseline_only":
        raise RegistryError("normalization provenance is not training-baseline-only")
    return {
        "manifest": manifest,
        "path": _relative(manifest_path, repo_root),
        "sha256": sha256_file(manifest_path),
        # Match PreparedDatasetReader.provenance(), which is the provenance
        # contract serialized by the prior experiment runners.
        "provenance": {
            "campaign_id": manifest["campaign_id"],
            "prepared_schema_version": manifest["schema_version"],
            "graph_schema_version": manifest["graph_schema_version"],
            "inventory_version": manifest["inventory_version"],
            **raw_provenance,
        },
    }


def _validate_split_provenance(campaign: Path, dataset_manifest: dict[str, Any]) -> dict[str, Any]:
    split_path = campaign / "experiment_split_manifest.json"
    campaign_path = campaign / "campaign_manifest.json"
    split = _read_json(split_path)
    campaign_manifest = _read_json(campaign_path)
    if split.get("campaign_id") != "clinweave-final-001" or campaign_manifest.get("campaign_id") != "clinweave-final-001":
        raise RegistryError("campaign and split manifests do not identify the final campaign")
    if split.get("counts") != {"train": 63, "validation": 21, "test": 21} or split.get("unit_of_split") != "incident":
        raise RegistryError("final incident-level split manifest is invalid")
    if split.get("all_windows_from_an_incident_share_one_split") is not True:
        raise RegistryError("split manifest does not preserve incident isolation")
    expected_hash = dataset_manifest.get("provenance", {}).get("split_manifest_sha256")
    actual_hash = sha256_file(split_path)
    if expected_hash != actual_hash:
        raise RegistryError("prepared dataset split provenance does not match the campaign split manifest")
    if split.get("pilot_exclusion", {}).get("excluded_campaign_ids", []).count("pilot-001") != 1:
        raise RegistryError("pilot exclusion is missing from the split manifest")
    return {
        "campaign_manifest": {"path": str(campaign_path), "sha256": sha256_file(campaign_path)},
        "split_manifest": {"path": str(split_path), "sha256": actual_hash},
        "counts": split["counts"],
    }


def _baseline_entry(
    model_id: str,
    directory: Path,
    repo_root: Path,
    expected_results: set[str],
    expected_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest_path = directory / "baseline_manifest.json"
    manifest = _read_json(manifest_path)
    if manifest.get("schema_version") != "2.2B-1" or manifest.get("test_loaded") is not False:
        raise RegistryError(f"baseline source is incomplete or claims test access: {directory}")
    if expected_provenance is not None and manifest.get("dataset") != expected_provenance:
        raise RegistryError(f"baseline provenance differs from the prepared dataset: {model_id}")
    result_paths = sorted(directory.glob(f"{model_id}-*.json"))
    observed = {path.stem for path in result_paths}
    required = {f"{model_id}-{split}-{horizon}s" for split in ("train", "validation") for horizon in HORIZONS_SECONDS}
    if observed != required:
        raise RegistryError(f"baseline artifacts are incomplete for {model_id}")
    configurations: list[dict[str, Any]] = []
    for path in result_paths:
        result = _read_json(path)
        if result.get("model_identity") != model_id or result.get("test_loaded") is True:
            raise RegistryError(f"baseline result identity is invalid: {path}")
        if result.get("configuration") not in configurations:
            configurations.append(result["configuration"])
    if len(configurations) != 1:
        raise RegistryError(f"baseline configuration drift detected for {model_id}")
    return {
        "model_id": model_id,
        "kind": "baseline",
        "source_directory": _relative(directory, repo_root),
        "files": _artifact_list([manifest_path, *result_paths, repo_root / "src/clinweave/ml/baselines.py"], repo_root),
        "configuration": configurations[0],
        "horizons_seconds": list(HORIZONS_SECONDS),
    }


def _xgb_entry(directory: Path, repo_root: Path, expected_provenance: dict[str, Any] | None = None) -> dict[str, Any]:
    manifest_path = directory / "experiment_manifest.json"
    model_manifest_path = directory / "model" / "model_manifest.json"
    manifest = _read_json(manifest_path)
    model_manifest = _read_json(model_manifest_path)
    if manifest.get("schema_version") != "2.2C-1" or manifest.get("test_loaded") is not False:
        raise RegistryError("XGBoost experiment source is incomplete or claims test access")
    if expected_provenance is not None and manifest.get("dataset_provenance") != expected_provenance:
        raise RegistryError("XGBoost provenance differs from the prepared dataset")
    if model_manifest.get("horizons_seconds") != list(HORIZONS_SECONDS) or model_manifest.get("scores_are_probabilities") is not False:
        raise RegistryError("XGBoost model manifest is incompatible")
    model_files = [directory / "model" / f"model-{horizon}s.json" for horizon in HORIZONS_SECONDS]
    if any(not path.is_file() for path in model_files):
        raise RegistryError("XGBoost model files are incomplete")
    return {
        "model_id": "xgboost-ranker",
        "kind": "xgboost",
        "source_directory": _relative(directory, repo_root),
        "model_directory": _relative(directory / "model", repo_root),
        "files": _artifact_list([manifest_path, model_manifest_path, *model_files, repo_root / "src/clinweave/ml/xgb_baseline.py"], repo_root),
        "configuration": {"selected_configs": model_manifest.get("selected_configs"), "feature_schema": model_manifest.get("feature_schema")},
        "horizons_seconds": list(HORIZONS_SECONDS),
    }


def _neural_entry(
    model_id: str,
    directory: Path,
    repo_root: Path,
    *,
    variant: str | None = None,
    checkpoint_details: Callable[[Path], dict[str, str]] | None = None,
    expected_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest_path = directory / "experiment_manifest.json"
    manifest = _read_json(manifest_path)
    if manifest.get("status") != "complete" or manifest.get("test_loaded") is not False:
        raise RegistryError(f"neural source is incomplete or claims test access: {directory}")
    if expected_provenance is not None and manifest.get("dataset_provenance") != expected_provenance:
        raise RegistryError(f"neural provenance differs from the prepared dataset: {model_id}")
    checkpoints: dict[str, str] = {}
    configurations: dict[str, Any] = {}
    paths: list[Path] = [manifest_path]
    for horizon in HORIZONS_SECONDS:
        if variant is None:
            metadata_path = directory / f"horizon-{horizon}s.json"
            checkpoint = directory / "models" / f"gatv2-gru-{horizon}s.pt"
        else:
            metadata_path = directory / "variants" / variant / f"horizon-{horizon}s.json"
            checkpoint = directory / "variants" / variant / "models" / f"{variant}-{horizon}s.pt"
        metadata = _read_json(metadata_path)
        if metadata.get("horizon_seconds") != horizon or not checkpoint.is_file():
            raise RegistryError(f"neural horizon artifact is incomplete: {model_id} {horizon}s")
        recorded_hash = metadata.get("checkpoint_sha256")
        actual_hash = sha256_file(checkpoint)
        if recorded_hash != actual_hash:
            raise RegistryError(f"neural checkpoint hash mismatch: {checkpoint}")
        if checkpoint_details is not None:
            checkpoint_details(checkpoint)
        checkpoints[str(horizon)] = _relative(checkpoint, repo_root)
        configurations[str(horizon)] = metadata.get("selected_config") or metadata.get("training_config")
        paths.extend((metadata_path, checkpoint))
    paths.append(repo_root / "src/clinweave/ml/gat_gru.py")
    if variant is not None:
        paths.append(repo_root / "scripts/run_ablations.py")
    return {
        "model_id": model_id,
        "kind": "gatv2-gru" if variant is None else "ablation",
        "variant": variant,
        "source_directory": _relative(directory, repo_root),
        "checkpoints": checkpoints,
        "files": _artifact_list(paths, repo_root),
        "configuration": configurations,
        "horizons_seconds": list(HORIZONS_SECONDS),
    }


def _parity_evidence(path: Path, repo_root: Path) -> dict[str, Any]:
    payload = _read_json(path)
    if payload.get("status") != "parity-confirmed" or payload.get("test_loaded") is not False:
        raise RegistryError("refit parity evidence is not confirmed or claims test access")
    return {"path": _relative(path, repo_root), "sha256": sha256_file(path), "status": payload["status"]}


def freeze_model_registry(
    dataset: Path | str,
    output: Path | str,
    *,
    campaign: Path | str,
    baseline_original: Path | str,
    baseline_dependency: Path | str,
    xgb: Path | str,
    gat: Path | str,
    ablations: Path | str,
    parity: Path | str,
    repo_root: Path | None = None,
    checkpoint_details: Callable[[Path], dict[str, str]] | None = None,
) -> Path:
    """Freeze the twelve canonical models without loading prepared test data."""
    root = (repo_root or repository_root()).resolve()
    destination = _repo_path(output, root)
    staging = destination.with_name(destination.name + ".tmp")
    if destination.exists() or staging.exists():
        raise RegistryError("registry output or staging directory already exists")
    dataset_root = _repo_path(dataset, root)
    dataset_info = _validate_dataset_manifest(dataset_root, root)
    split_info = _validate_split_provenance(_repo_path(campaign, root), dataset_info["manifest"])
    models = [
        _baseline_entry("uniform-random", _repo_path(baseline_original, root), root, set(), dataset_info["provenance"]),
        _baseline_entry("statistical", _repo_path(baseline_original, root), root, set(), dataset_info["provenance"]),
        _baseline_entry("graph-statistical", _repo_path(baseline_original, root), root, set(), dataset_info["provenance"]),
        _baseline_entry("dependency-aware-statistical", _repo_path(baseline_dependency, root), root, set(), dataset_info["provenance"]),
        _xgb_entry(_repo_path(xgb, root), root, dataset_info["provenance"]),
        _neural_entry("gatv2-gru", _repo_path(gat, root), root, checkpoint_details=checkpoint_details, expected_provenance=dataset_info["provenance"]),
    ]
    for variant in ABLATION_VARIANTS:
        if variant.name == "full-gatv2-gru":
            continue
        models.append(_neural_entry(variant.name, _repo_path(ablations, root), root, variant=variant.name, checkpoint_details=checkpoint_details, expected_provenance=dataset_info["provenance"]))
    if tuple(model["model_id"] for model in models) != FROZEN_MODEL_IDS:
        raise RegistryError("frozen model registry does not contain exactly the twelve required models")
    parity_info = _parity_evidence(_repo_path(parity, root), root)
    manifest = {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "status": "frozen",
        "registry_id": "clinweave-final-001-2-5C",
        "test_loaded": False,
        "primary_horizon_seconds": 60,
        "secondary_horizons_seconds": [20, 40],
        "services": list(SERVICES),
        "inventory_version": INVENTORY_VERSION,
        "dataset": {
            "path": dataset_info["path"],
            "manifest_sha256": dataset_info["sha256"],
            "provenance": dataset_info["provenance"],
        },
        "split_provenance": split_info,
        "normalization_provenance": dataset_info["manifest"]["normalization"],
        "refit_parity_evidence": parity_info,
        "code_revision": _code_revision(root),
        "models": models,
        "full_ablation_reference": {
            "excluded_from_model_count": True,
            "source_directory": _relative(_repo_path(ablations, root), root),
            "variant": "full-gatv2-gru",
            "parity_evidence": parity_info,
        },
    }
    staging.mkdir(parents=True)
    try:
        (staging / REGISTRY_FILENAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging.rename(destination)
    except Exception:
        raise
    return destination


def load_and_verify_registry(path: Path | str, *, repo_root: Path | None = None) -> dict[str, Any]:
    """Verify the freeze manifest and every referenced artifact hash."""
    root = (repo_root or repository_root()).resolve()
    manifest_path = _repo_path(path, root)
    if manifest_path.is_dir():
        manifest_path /= REGISTRY_FILENAME
    manifest = _read_json(manifest_path)
    if manifest.get("schema_version") != REGISTRY_SCHEMA_VERSION or manifest.get("status") != "frozen":
        raise RegistryError("freeze manifest is incomplete or unsupported")
    if manifest.get("test_loaded") is not False or tuple(manifest.get("services", ())) != SERVICES:
        raise RegistryError("freeze manifest has unauthorized test access or incompatible inventory")
    models = manifest.get("models")
    if not isinstance(models, list) or tuple(item.get("model_id") for item in models if isinstance(item, dict)) != FROZEN_MODEL_IDS:
        raise RegistryError("freeze manifest does not contain exactly the required twelve models")
    seen: set[str] = set()
    for model in models:
        if not isinstance(model, dict) or model.get("model_id") in seen:
            raise RegistryError("freeze manifest contains duplicate or malformed model entries")
        seen.add(model["model_id"])
        files = model.get("files")
        if not isinstance(files, list) or not files:
            raise RegistryError(f"model files are missing from registry: {model.get('model_id')}")
        for item in files:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str) or not isinstance(item.get("sha256"), str):
                raise RegistryError("malformed registry artifact hash record")
            artifact = _repo_path(item["path"], root)
            if not artifact.is_file() or sha256_file(artifact) != item["sha256"]:
                raise RegistryError(f"frozen model artifact is missing or changed: {artifact}")
    dataset = manifest.get("dataset")
    if not isinstance(dataset, dict) or not isinstance(dataset.get("path"), str):
        raise RegistryError("frozen dataset provenance is missing")
    dataset_manifest = _repo_path(dataset["path"], root)
    if not dataset_manifest.is_file() or sha256_file(dataset_manifest) != dataset.get("manifest_sha256"):
        raise RegistryError("frozen dataset manifest is missing or changed")
    return manifest


def frozen_model_entry(manifest: dict[str, Any], model_id: str) -> dict[str, Any]:
    for model in manifest.get("models", []):
        if model.get("model_id") == model_id:
            return model
    raise RegistryError(f"model is not present in frozen registry: {model_id}")
