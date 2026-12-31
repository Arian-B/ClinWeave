"""Run one bounded train/validation replay through the frozen RCA engine."""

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

from clinweave.ml.evaluation import HORIZONS_SECONDS, PreparedDatasetReader
from clinweave.rca import OperationalRCAEngine, ReplayAdapter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/ml_datasets/clinweave-final-001-2-1E"))
    parser.add_argument("--registry", type=Path, default=Path("artifacts/model_registry/checkpoint-2-5C-successor"))
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--incident-id", help="optional incident; defaults to the first bounded replay incident")
    parser.add_argument("--horizon", type=int, choices=HORIZONS_SECONDS, default=20)
    parser.add_argument("--model", choices=("gatv2-gru", "xgboost-ranker"), default="gatv2-gru")
    parser.add_argument("--output", type=Path, help="optional JSON result path")
    parser.add_argument("--explain", action="store_true", help="also produce bounded telemetry, attribution and dependency evidence")
    parser.add_argument("--explanation-output", type=Path, help="optional JSON explanation path")
    args = parser.parse_args()

    reader = PreparedDatasetReader(args.dataset)
    samples = reader.load(args.split)
    selected = [sample for sample in samples if sample.horizon_seconds == args.horizon]
    if args.incident_id is None:
        if not selected:
            raise SystemExit("no replay sample is available for the requested horizon")
        incident_id = sorted(sample.incident_id for sample in selected)[0]
    else:
        incident_id = args.incident_id
    replay = ReplayAdapter.from_samples(samples, incident_id=incident_id, horizon_seconds=args.horizon)
    engine = OperationalRCAEngine.from_registry(args.registry, model_id=args.model, repo_root=PROJECT_ROOT)
    result = engine.infer(replay)
    explanation = engine.explain(replay, result) if args.explain else None
    payload = result.to_dict()
    if args.output:
        result.save(args.output)
    if explanation is not None:
        if args.explanation_output:
            explanation.save(args.explanation_output)
        payload = {"result": payload, "explanation": explanation.to_dict()}
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
