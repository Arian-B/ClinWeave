import hashlib
import json
from pathlib import Path

import pytest

from clinweave.ml.model_registry import (
    FROZEN_MODEL_IDS,
    RegistryError,
    load_and_verify_registry,
    repository_root,
    resolve_repository_path,
)


def _write(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def _minimal_registry(tmp_path: Path) -> Path:
    artifact = tmp_path / "models" / "shared.json"
    _write(artifact, {"weights": "synthetic-fixture"})
    dataset_manifest = tmp_path / "dataset" / "dataset_manifest.json"
    _write(dataset_manifest, {"schema_version": "2.1E-1", "campaign_id": "clinweave-final-001"})
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    models = [
        {"model_id": model_id, "kind": "synthetic", "files": [{"path": "models/shared.json", "sha256": digest}]}
        for model_id in FROZEN_MODEL_IDS
    ]
    manifest = {
        "schema_version": "2.5C-1",
        "status": "frozen",
        "test_loaded": False,
        "services": ["auth", "billing", "ehr", "gateway", "lab", "pharmacy", "records-store"],
        "models": models,
        "dataset": {"path": "dataset/dataset_manifest.json", "manifest_sha256": hashlib.sha256(dataset_manifest.read_bytes()).hexdigest()},
    }
    registry = tmp_path / "registry" / "freeze_manifest.json"
    _write(registry, manifest)
    return registry


def test_registry_verification_accepts_exact_twelve_model_entries(tmp_path):
    manifest = load_and_verify_registry(_minimal_registry(tmp_path), repo_root=tmp_path)
    assert tuple(model["model_id"] for model in manifest["models"]) == FROZEN_MODEL_IDS


def test_registry_verification_rejects_checkpoint_tampering(tmp_path):
    registry = _minimal_registry(tmp_path)
    artifact = tmp_path / "models" / "shared.json"
    artifact.write_text("changed\n", encoding="utf-8")
    with pytest.raises(RegistryError, match="missing or changed"):
        load_and_verify_registry(registry, repo_root=tmp_path)


def test_registry_verification_rejects_duplicate_or_missing_model(tmp_path):
    registry = _minimal_registry(tmp_path)
    manifest = json.loads(registry.read_text(encoding="utf-8"))
    manifest["models"][-1]["model_id"] = FROZEN_MODEL_IDS[0]
    _write(registry, manifest)
    with pytest.raises(RegistryError, match="exactly the required twelve"):
        load_and_verify_registry(registry, repo_root=tmp_path)


def test_registry_repository_root_is_not_the_src_directory():
    assert repository_root() == Path(__file__).resolve().parents[1]
    assert repository_root().name != "src"


def test_registry_paths_accept_windows_separators_and_are_cwd_independent(tmp_path, monkeypatch):
    registry = _minimal_registry(tmp_path)
    other = tmp_path / "different-working-directory"
    other.mkdir()
    monkeypatch.chdir(other)

    resolved = resolve_repository_path(r"registry\freeze_manifest.json", repo_root=tmp_path)
    assert resolved == registry
    loaded = load_and_verify_registry(r"registry\freeze_manifest.json", repo_root=tmp_path)
    assert tuple(model["model_id"] for model in loaded["models"]) == FROZEN_MODEL_IDS


def test_registry_accepts_directory_or_manifest_path(tmp_path):
    registry = _minimal_registry(tmp_path)
    assert load_and_verify_registry(registry.parent, repo_root=tmp_path)["status"] == "frozen"
    assert load_and_verify_registry(registry, repo_root=tmp_path)["status"] == "frozen"
