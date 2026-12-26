"""Build offline temporal dependency graphs and leakage-safe features."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinweave.graph.dataset import GRAPH_DATASET_SCHEMA_VERSION, build_incident_dataset, feature_schema


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("artifacts/datasets/pilot-001"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--window-seconds", type=float, default=20.0)
    parser.add_argument("--fail-on-partial", action="store_true")
    return parser


def incident_dirs(input_dir: Path) -> list[Path]:
    scenarios_dir = input_dir / "scenarios"
    if not scenarios_dir.exists():
        return []
    return sorted(path for path in scenarios_dir.iterdir() if path.is_dir())


def main() -> int:
    args = build_parser().parse_args()
    if args.window_seconds <= 0:
        raise ValueError("--window-seconds must be positive")
    input_dir = args.input
    output_dir = args.output or input_dir / "graph_dataset_1_7_3"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "feature_schema.json").write_text(json.dumps(feature_schema(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    reports: list[dict[str, Any]] = []
    for incident_dir in incident_dirs(input_dir):
        incident_output = output_dir / "scenarios" / incident_dir.name
        try:
            result = build_incident_dataset(incident_dir, incident_output, args.window_seconds)
            report = {
                "scenario_id": incident_dir.name,
                "quality_status": result["quality"]["status"],
                "snapshot_count": result["manifest"]["snapshot_count"],
                "output": str(incident_output),
            }
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            report = {
                "scenario_id": incident_dir.name,
                "quality_status": "incomplete_input",
                "snapshot_count": 0,
                "output": str(incident_output),
                "error": str(exc),
            }
            if args.fail_on_partial:
                raise
        reports.append(report)
        print(f"{incident_dir.name}: {report['quality_status']} ({report['snapshot_count']} snapshots)")
    summary = {
        "schema_version": GRAPH_DATASET_SCHEMA_VERSION,
        "input": str(input_dir),
        "output": str(output_dir),
        "window_seconds": args.window_seconds,
        "scenarios": reports,
        "status": "complete" if reports and all(item["quality_status"] == "complete" for item in reports) else "partial",
    }
    (output_dir / "quality_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.fail_on_partial and summary["status"] != "complete":
        raise RuntimeError("one or more incidents have partial telemetry quality")
    print(f"graph dataset: {output_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"graph dataset build failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
