"""Assess workflow impact and observed dependency blast radius from a live RCA result."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from clinweave.rca.impact import assess_live_result_file, parse_criticality_weights


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--criticality",
        default=",".join(f"{name}=1.0" for name in ("patient-registration", "laboratory-request", "pharmacy-request", "billing")),
        help="synthetic weights: patient-registration=1.0,laboratory-request=1.0,pharmacy-request=1.0,billing=1.0",
    )
    parser.add_argument("--candidate-service", choices=("auth", "billing", "ehr", "gateway", "lab", "pharmacy", "records-store"))
    parser.add_argument("--observations", type=Path, help="optional scenario workflow_results.json for validation only")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    weights = parse_criticality_weights(args.criticality)
    report = assess_live_result_file(
        args.live_result,
        criticality_weights=weights,
        candidate_service=args.candidate_service,
        validation_observations=args.observations,
    )
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite existing impact report: {args.output}")
    report.save(args.output)
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
