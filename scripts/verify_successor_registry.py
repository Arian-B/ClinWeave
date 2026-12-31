"""Verify successor-registry inference parity on train/validation only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for _path in (PROJECT_ROOT, SRC_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from clinweave.ml.evaluation import PreparedDatasetReader
from clinweave.ml.model_registry import (
    RegistryError,
    SUCCESSOR_REGISTRY_SCHEMA_VERSION,
    frozen_model_entry,
    load_and_verify_registry,
    resolve_repository_path,
)
from clinweave.ml.xgb_baseline import XGBRankerRCA
from scripts.evaluate_frozen_models import _baseline


def verify_successor(dataset: Path | str, registry: Path | str) -> dict[str, object]:
    manifest = load_and_verify_registry(registry)
    if manifest.get("schema_version") != SUCCESSOR_REGISTRY_SCHEMA_VERSION:
        raise RegistryError("prediction parity requires a successor registry")
    root = PROJECT_ROOT.resolve()
    dataset_root = resolve_repository_path(dataset, repo_root=root)
    split_path = resolve_repository_path(manifest["split_provenance"]["split_manifest"]["path"], repo_root=root)
    reader = PreparedDatasetReader(dataset_root, split_manifest_path=split_path)
    samples = reader.load("train") + reader.load("validation")
    checked: list[dict[str, object]] = []
    for model_id in ("uniform-random", "statistical", "graph-statistical", "dependency-aware-statistical"):
        model = _baseline(frozen_model_entry(manifest, model_id))
        for sample in samples:
            ordinary = model.predict(sample).scores
            authorized = model.predict(sample, authorize_test=True).scores
            if ordinary != authorized:
                raise RegistryError(f"prediction parity failed for {model_id}: {sample.sample_id}")
        checked.append({"model_id": model_id, "sample_count": len(samples), "scores_equal": True})

    xgb_entry = frozen_model_entry(manifest, "xgboost-ranker")
    xgb = XGBRankerRCA.load(resolve_repository_path(xgb_entry["model_directory"], repo_root=root))
    for sample in samples:
        ordinary = xgb.predict(sample).scores
        authorized = xgb.predict(sample, authorize_test=True).scores
        if ordinary != authorized:
            raise RegistryError(f"prediction parity failed for xgboost-ranker: {sample.sample_id}")
    checked.append({"model_id": "xgboost-ranker", "sample_count": len(samples), "scores_equal": True})
    return {
        "registry_schema_version": manifest["schema_version"],
        "held_out_test_loaded": False,
        "partitions": ["train", "validation"],
        "sample_count": len(samples),
        "models": checked,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/ml_datasets/clinweave-final-001-2-1E"))
    parser.add_argument("--registry", type=Path, default=Path("artifacts/model_registry/checkpoint-2-5C-successor"))
    args = parser.parse_args()
    print(json.dumps(verify_successor(args.dataset, args.registry), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
