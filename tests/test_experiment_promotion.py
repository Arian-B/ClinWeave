import json
import hashlib
from pathlib import Path

import pytest

from scripts.experiment_promotion import (
    PromotionValidationError,
    REFIT_PROTOCOL_VERSION,
    EXPECTED_REFIT_BUDGETS,
    promote_experiment_staging,
    resolve_repository_path,
    sha256_file,
    validate_gat_refit_staging,
)


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def _completed_gat_staging(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    staging = tmp_path / "checkpoint.tmp"
    staging.mkdir()
    source = tmp_path / "source-training"
    source_manifest = source / "experiment_manifest.json"
    _write(source_manifest, {"status": "complete", "test_loaded": False})
    provenance = {"dataset_id": "synthetic-fixture", "schema": "2.1E-1"}
    _write(
        staging / "experiment_manifest.json",
        {
            "schema_version": "2.4-1",
            "protocol_version": REFIT_PROTOCOL_VERSION,
            "status": "complete",
            "splits": ["train", "validation"],
            "test_loaded": False,
            "dataset_provenance": provenance,
            "source_training": str(source),
            "source_training_manifest_sha256": sha256_file(source_manifest),
        },
    )
    fingerprints = {}
    for horizon, budget in EXPECTED_REFIT_BUDGETS.items():
        checkpoint = staging / "models" / f"gatv2-gru-{horizon}s.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_bytes(f"checkpoint-{horizon}".encode())
        checkpoint_hash = sha256_file(checkpoint)
        fingerprints[str(checkpoint)] = {"sha256": checkpoint_hash, "model_state_fingerprint": f"fp-{horizon}"}
        _write(
            staging / f"horizon-{horizon}s.json",
            {
                "horizon_seconds": horizon,
                "refit_protocol_version": REFIT_PROTOCOL_VERSION,
                "refit_epoch_budget": budget,
                "dataset_provenance": provenance,
                "checkpoint_sha256": checkpoint_hash,
                "model_state_fingerprint": f"fp-{horizon}",
                "configuration_fingerprint": f"config-{horizon}",
                "reload_parity": {
                    split: {"scores_exact": True, "rankings_equal": True, "metrics_equal": True, "sample_count": 1}
                    for split in ("train", "validation")
                },
            },
        )
        for split in ("train", "validation"):
            _write(
                staging / "results" / f"gatv2-gru-{split}-{horizon}s.json",
                {"split": split, "horizon_seconds": horizon, "dataset_provenance": provenance,
                 "configuration": {"refit_epoch_budget": budget}, "metrics": {"sample_count": 1}},
            )
            _write(staging / "predictions" / f"gatv2-gru-{split}-{horizon}s.json", {"records": [{"sample_id": f"s-{horizon}-{split}"}]})
    return staging, fingerprints


def test_transient_windows_lock_is_retried_without_recomputation(tmp_path, monkeypatch):
    staging, _ = _completed_gat_staging(tmp_path)
    destination = tmp_path / "final"
    attempts = {"count": 0}
    original = Path.rename

    def locked_once(source, target):
        attempts["count"] += 1
        if attempts["count"] == 1:
            error = PermissionError(13, "sharing violation")
            error.winerror = 5
            raise error
        return original(source, target)

    monkeypatch.setattr(Path, "rename", locked_once)
    report = promote_experiment_staging(
        staging,
        destination,
        kind="gatv2-gru-refit",
        validator=lambda path: validate_gat_refit_staging(path, checkpoint_details=lambda p: {"sha256": sha256_file(p), "model_state_fingerprint": f"fp-{p.stem.split('-')[-1][:-1]}"}),
        retry_delay_seconds=0,
        sleep=lambda _: None,
    )
    assert report["attempts"] == 2
    assert attempts["count"] == 2
    assert destination.is_dir()
    assert not staging.exists()


def test_incomplete_staging_is_rejected_and_preserved(tmp_path):
    staging = tmp_path / "incomplete.tmp"
    staging.mkdir()
    _write(staging / "experiment_manifest.incomplete.json", {"status": "incomplete"})
    with pytest.raises(PromotionValidationError, match="required experiment artifact|incomplete"):
        promote_experiment_staging(staging, tmp_path / "final", kind="gatv2-gru-refit", validator=validate_gat_refit_staging)
    assert staging.is_dir()
    assert not (tmp_path / "final").exists()


def test_successful_finalization_promotes_only_validated_staging(tmp_path):
    staging, _ = _completed_gat_staging(tmp_path)
    destination = tmp_path / "finalized"
    report = promote_experiment_staging(
        staging,
        destination,
        kind="gatv2-gru-refit",
        validator=lambda path: validate_gat_refit_staging(path, checkpoint_details=lambda p: {"sha256": sha256_file(p), "model_state_fingerprint": f"fp-{p.stem.split('-')[-1][:-1]}"}),
        retry_delay_seconds=0,
        sleep=lambda _: None,
    )
    assert report["kind"] == "gatv2-gru-refit"
    assert (destination / "experiment_manifest.json").is_file()


def test_existing_destination_is_never_overwritten_or_staging_deleted(tmp_path):
    staging, _ = _completed_gat_staging(tmp_path)
    destination = tmp_path / "final"
    destination.mkdir()
    marker = destination / "do-not-overwrite.txt"
    marker.write_text("original", encoding="utf-8")
    with pytest.raises(PromotionValidationError, match="overwrite"):
        promote_experiment_staging(staging, destination, kind="gatv2-gru-refit", validator=validate_gat_refit_staging)
    assert marker.read_text(encoding="utf-8") == "original"
    assert staging.is_dir()


def test_windows_relative_source_manifest_path_is_resolved_from_repository_root(tmp_path, monkeypatch):
    staging, _ = _completed_gat_staging(tmp_path)
    source = tmp_path / "artifacts" / "gat_gru_results" / "checkpoint-2-4-full"
    source_manifest = source / "experiment_manifest.json"
    _write(source_manifest, {"status": "complete", "test_loaded": False})
    manifest_path = staging / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["source_training"] = r"artifacts\gat_gru_results\checkpoint-2-4-full"
    manifest["source_training_manifest_sha256"] = sha256_file(source_manifest)
    _write(manifest_path, manifest)
    monkeypatch.setattr("scripts.experiment_promotion.REPOSITORY_ROOT", tmp_path)

    resolved = resolve_repository_path(manifest["source_training"])
    assert resolved == source.resolve()
    validate_gat_refit_staging(
        staging,
        checkpoint_details=lambda p: {
            "sha256": sha256_file(p),
            "model_state_fingerprint": f"fp-{p.stem.split('-')[-1][:-1]}",
        },
    )


def test_source_manifest_hash_is_raw_bytes_not_canonical_json(tmp_path):
    source = tmp_path / "manifest.json"
    source.write_bytes(b'{"b": 2, "a": 1}\r\n')
    canonical = json.dumps(json.loads(source.read_bytes()), sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert sha256_file(source) != hashlib.sha256(canonical).hexdigest()
