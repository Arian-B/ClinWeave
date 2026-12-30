"""Freeze the canonical twelve ClinWeave model configurations and hashes.

This command only reads manifests and model files.  It never loads prepared
test samples or trains a model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Support both ``python -m scripts.freeze_models`` and direct execution from a
# source checkout without requiring an editable installation first.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for _path in (PROJECT_ROOT, SRC_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from clinweave.ml.model_registry import freeze_model_registry
from scripts.experiment_promotion import _checkpoint_details


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/ml_datasets/clinweave-final-001-2-1E"))
    parser.add_argument("--campaign", type=Path, default=Path("artifacts/datasets/clinweave-final-001"))
    parser.add_argument("--baseline-original", type=Path, default=Path("artifacts/baseline_results/checkpoint-2-2B-full"))
    parser.add_argument("--baseline-dependency", type=Path, default=Path("artifacts/baseline_results/checkpoint-2-5A-full"))
    parser.add_argument("--xgb", type=Path, default=Path("artifacts/xgb_results/checkpoint-2-2C-full"))
    parser.add_argument("--gat", type=Path, default=Path("artifacts/gat_gru_results/checkpoint-2-5B-R-standalone"))
    parser.add_argument("--ablations", type=Path, default=Path("artifacts/ablation_results/checkpoint-2-5B-R-full"))
    parser.add_argument("--parity", type=Path, default=Path("artifacts/audits/checkpoint-2-5B-R-parity.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/model_registry/checkpoint-2-5C-frozen"))
    args = parser.parse_args()
    destination = freeze_model_registry(
        args.dataset,
        args.output,
        campaign=args.campaign,
        baseline_original=args.baseline_original,
        baseline_dependency=args.baseline_dependency,
        xgb=args.xgb,
        gat=args.gat,
        ablations=args.ablations,
        parity=args.parity,
        checkpoint_details=_checkpoint_details,
    )
    print(f"frozen model registry: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
