import hashlib
import json
from pathlib import Path

import pytest

from clinweave.ml.model_registry import (
    FROZEN_MODEL_IDS,
    RegistryError,
    SUCCESSOR_REGISTRY_SCHEMA_VERSION,
    audit_registry_artifacts,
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


def _successor_fixture(tmp_path: Path) -> tuple[Path, Path]:
    original = _minimal_registry(tmp_path)
    manifest = json.loads(original.read_text(encoding="utf-8"))
    manifest["code_revision"] = "original-revision"
    source = tmp_path / "src" / "clinweave" / "ml" / "baselines.py"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("original\n", encoding="utf-8")
    old_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    for model in manifest["models"]:
        model["files"] = [{"path": "src/clinweave/ml/baselines.py", "sha256": old_hash}]
    _write(original, manifest)
    original_hash = hashlib.sha256(original.read_bytes()).hexdigest()
    source.write_text("corrected\n", encoding="utf-8")
    new_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    successor = json.loads(json.dumps(manifest))
    successor["schema_version"] = SUCCESSOR_REGISTRY_SCHEMA_VERSION
    successor["registry_id"] = "synthetic-successor"
    successor["code_revision"] = "corrected-revision"
    successor["original_code_revision"] = "original-revision"
    for model in successor["models"]:
        model["files"][0]["sha256"] = new_hash
    successor["successor_of"] = {
        "path": "registry/freeze_manifest.json",
        "sha256": original_hash,
        "registry_id": "synthetic",
        "code_revision": "original-revision",
    }
    successor["provenance_correction"] = {
        "reason": "synthetic authorization correction",
        "original_registry_sha256": original_hash,
        "original_code_revision": "original-revision",
        "corrected_code_revision": "corrected-revision",
        "changed_source_artifacts": [{
            "path": "src/clinweave/ml/baselines.py",
            "old_sha256": old_hash,
            "new_sha256": new_hash,
            "referenced_by": list(FROZEN_MODEL_IDS),
        }],
    }
    successor_path = tmp_path / "successor" / "freeze_manifest.json"
    _write(successor_path, successor)
    return original, successor_path


def test_successor_registry_preserves_original_and_verifies_new_source_hashes(tmp_path):
    original, successor = _successor_fixture(tmp_path)
    payload = json.loads(successor.read_text(encoding="utf-8"))
    assert payload["code_revision"] == payload["provenance_correction"]["corrected_code_revision"]
    assert load_and_verify_registry(successor, repo_root=tmp_path)["schema_version"] == SUCCESSOR_REGISTRY_SCHEMA_VERSION
    assert json.loads(original.read_text(encoding="utf-8"))["schema_version"] == "2.5C-1"


def test_successor_registry_rejects_unauthorized_artifact_change(tmp_path):
    _, successor = _successor_fixture(tmp_path)
    source = tmp_path / "src" / "clinweave" / "ml" / "baselines.py"
    source.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(RegistryError, match="source artifact hash"):
        load_and_verify_registry(successor, repo_root=tmp_path)


def test_registry_audit_reports_mismatch_without_mutating_registry(tmp_path):
    registry = _minimal_registry(tmp_path)
    before = registry.read_bytes()
    (tmp_path / "models" / "shared.json").write_text("changed\n", encoding="utf-8")
    audit = audit_registry_artifacts(registry, repo_root=tmp_path)
    assert audit["mismatches"]
    assert registry.read_bytes() == before
