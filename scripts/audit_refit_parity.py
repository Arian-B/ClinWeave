"""Read-only parity audit for corrected standalone and full-reference refits.

This script compares only train/validation artifacts from two fresh 2.5B-R
protocol outputs. It never opens the prepared test partition and never changes
either experiment directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from clinweave.ml.evaluation import HORIZONS_SECONDS
from clinweave.ml.training import REFIT_PROTOCOL_VERSION, TrainingContractError, save_json


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingContractError(f"cannot read parity artifact: {path}") from exc
    if not isinstance(value, dict):
        raise TrainingContractError(f"parity artifact is not an object: {path}")
    return value


def _records(path: Path) -> list[dict[str, Any]]:
    payload = _json(path)
    records = payload.get("records")
    if not isinstance(records, list):
        raise TrainingContractError(f"prediction records missing: {path}")
    return records


def _compare_records(standalone: list[dict[str, Any]], ablation: list[dict[str, Any]]) -> bool:
    if len(standalone) != len(ablation):
        return False
    left = {record.get("sample_id"): record for record in standalone}
    right = {record.get("sample_id"): record for record in ablation}
    return left == right and len(left) == len(standalone)


def audit_refit_parity(standalone: Path | str, ablation: Path | str, output: Path | str) -> Path:
    standalone_root = Path(standalone)
    ablation_root = Path(ablation) / "variants" / "full-gatv2-gru"
    standalone_manifest = _json(standalone_root / "experiment_manifest.json")
    ablation_manifest = _json(Path(ablation) / "experiment_manifest.json")
    if standalone_manifest.get("status") != "complete" or ablation_manifest.get("status") != "complete":
        raise TrainingContractError("parity audit requires completed refit outputs")
    if standalone_manifest.get("test_loaded") is not False or ablation_manifest.get("test_loaded") is not False:
        raise TrainingContractError("parity audit refuses artifacts claiming held-out test access")
    report: dict[str, Any] = {
        "schema_version": "2.5B-R-parity-1",
        "protocol_version": REFIT_PROTOCOL_VERSION,
        "standalone": str(standalone_root),
        "full_reference_ablation": str(ablation_root),
        "test_loaded": False,
        "source_manifests": {
            "standalone": str(standalone_root / "experiment_manifest.json"),
            "ablation": str(Path(ablation) / "experiment_manifest.json"),
        },
        "horizons": [],
    }
    for horizon in HORIZONS_SECONDS:
        left = _json(standalone_root / f"horizon-{horizon}s.json")
        right = _json(ablation_root / f"horizon-{horizon}s.json")
        if left.get("protocol_version") != REFIT_PROTOCOL_VERSION or right.get("refit_protocol_version") != REFIT_PROTOCOL_VERSION:
            raise TrainingContractError(f"missing corrected refit protocol metadata for {horizon}s")
        if left.get("test_loaded") is True or right.get("test_loaded") is True:
            raise TrainingContractError("parity audit refuses artifacts claiming held-out test access")
        if left.get("model_state_fingerprint") != right.get("model_state_fingerprint"):
            raise TrainingContractError(f"model state fingerprint mismatch at {horizon}s")
        if left.get("configuration_fingerprint") != right.get("configuration_fingerprint"):
            raise TrainingContractError(f"configuration fingerprint mismatch at {horizon}s")
        comparisons: dict[str, Any] = {}
        for split in ("train", "validation"):
            standalone_records = _records(standalone_root / "predictions" / f"gatv2-gru-{split}-{horizon}s.json")
            ablation_records = _records(ablation_root / "predictions" / f"full-gatv2-gru-{split}-{horizon}s.json")
            if not _compare_records(standalone_records, ablation_records):
                raise TrainingContractError(f"prediction/ranking mismatch at {horizon}s {split}")
            comparisons[split] = {"sample_count": len(standalone_records), "scores_and_rankings_equal": True}
        report["horizons"].append({
            "horizon_seconds": horizon,
            "model_state_fingerprint": left.get("model_state_fingerprint"),
            "selected_config_equal": left.get("selected_config") == right.get("selected_config"),
            "refit_epoch_budget_equal": left.get("refit_epoch_budget") == right.get("refit_epoch_budget"),
            "configuration_fingerprint": left.get("configuration_fingerprint"),
            "comparisons": comparisons,
        })
    report["status"] = "parity-confirmed"
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite parity report: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_json(destination, report)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standalone", type=Path, required=True)
    parser.add_argument("--ablation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit_refit_parity(args.standalone, args.ablation, args.output)
    print(f"[refit-parity] report written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
