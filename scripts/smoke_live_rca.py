"""Run a controlled synthetic incident, then invoke the live RCA CLI.

Without ``--execute`` this prints the exact bounded commands and performs no
Docker or fault-control operation. The existing scenario runner owns fault
activation, TTL safety and ``finally`` cleanup.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-service", choices=("gateway", "auth", "ehr", "lab", "pharmacy", "billing", "records-store"), required=True)
    parser.add_argument("--fault-type", choices=("latency", "http_503", "intermittent"), required=True)
    parser.add_argument("--severity", type=float, required=True)
    parser.add_argument("--fault-seconds", type=float, default=60.0)
    parser.add_argument("--baseline-seconds", type=float, default=60.0)
    parser.add_argument("--recovery-seconds", type=float, default=60.0)
    parser.add_argument("--request-rate", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20270107)
    parser.add_argument("--compose-file", default="compose.yaml")
    parser.add_argument("--base-url", default="http://127.0.0.1:8100")
    parser.add_argument("--scenario-id", help="scenario identifier; generated uniquely when omitted")
    parser.add_argument("--run-id", help="run/correlation scope; generated uniquely when omitted")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/live_rca_smoke"))
    parser.add_argument("--registry", type=Path, default=Path("artifacts/model_registry/checkpoint-2-5C-successor"))
    parser.add_argument("--normalization", type=Path, default=Path("artifacts/ml_datasets/clinweave-final-001-2-1E/normalization/training_baseline_stats.json"))
    parser.add_argument("--model", choices=("gatv2-gru", "xgboost-ranker"), default="gatv2-gru")
    parser.add_argument("--horizon", type=int, choices=(20, 40, 60), default=20)
    parser.add_argument("--execute", action="store_true", help="execute the existing scenario runner and live RCA command")
    parser.add_argument(
        "--analyze-existing",
        action="store_true",
        help="skip workload/fault execution and analyze an existing scenario's recorded observations",
    )
    return parser


def _commands(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    python = sys.executable
    scenario = [
        python, str(PROJECT_ROOT / "scripts" / "run_scenario.py"),
        "--target-service", args.target_service, "--fault-type", args.fault_type,
        "--severity", str(args.severity), "--fault-seconds", str(args.fault_seconds),
        "--baseline-seconds", str(args.baseline_seconds), "--recovery-seconds", str(args.recovery_seconds),
        "--request-rate", str(args.request_rate), "--seed", str(args.seed),
        "--compose-file", args.compose_file, "--base-url", args.base_url,
        "--scenario-id", args.scenario_id, "--run-id", args.run_id,
        "--artifacts-dir", str(args.artifacts_dir),
    ]
    result_path = args.artifacts_dir / "results" / f"{args.run_id}.json"
    live = [
        python, str(PROJECT_ROOT / "scripts" / "live_rca.py"),
        "--registry", str(args.registry), "--normalization", str(args.normalization),
        "--model", args.model, "--incident-id", args.run_id, "--horizon", str(args.horizon),
        "--output", str(result_path),
    ]
    return scenario, live


def _unique_scope(prefix: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{prefix}-{timestamp}-{uuid.uuid4().hex[:8]}"


def _resolve_ids(args: argparse.Namespace) -> None:
    if args.analyze_existing and not args.scenario_id:
        raise ValueError("--scenario-id is required with --analyze-existing")
    args.scenario_id = args.scenario_id or _unique_scope("live-rca-smoke")
    args.run_id = args.run_id or _unique_scope(f"{args.scenario_id}-run")


def observation_path(artifacts_dir: Path, scenario_id: str) -> Path:
    """Return the canonical complete execution observation artifact."""

    return artifacts_dir / "scenarios" / scenario_id / "observations" / "workflow_results.json"


def recorded_trigger_utc(path: Path) -> str:
    """Read the fault-active boundary recorded by ``run_scenario.py``."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    phases = payload.get("phases")
    if not isinstance(phases, list):
        raise ValueError(f"observation artifact has no phase list: {path}")
    phase = next((item for item in phases if item.get("phase") == "fault-active"), None)
    if not isinstance(phase, dict) or not phase.get("started_at_utc"):
        raise ValueError(f"fault-active trigger is missing from observation artifact: {path}")
    return str(phase["started_at_utc"])


def _assert_new_path(path: Path, description: str) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing {description}: {path}")


def main() -> int:
    args = build_parser().parse_args()
    if args.execute and args.analyze_existing:
        raise ValueError("--execute and --analyze-existing are mutually exclusive")
    _resolve_ids(args)
    scenario_command, live_command = _commands(args)
    print("Scenario command:", subprocess.list2cmdline(scenario_command))
    print("Live RCA command:", subprocess.list2cmdline(live_command))
    if args.analyze_existing:
        existing_observation = observation_path(args.artifacts_dir, args.scenario_id)
        trigger_utc = recorded_trigger_utc(existing_observation)
        result_path = args.artifacts_dir / "results" / f"{args.run_id}.json"
        _assert_new_path(result_path, "live RCA result")
        live_command.extend(["--trigger-utc", trigger_utc])
        print("Analyzing existing scenario; no workload or fault command will be executed")
        subprocess.run(live_command, cwd=PROJECT_ROOT, check=True)
        print(f"Completed existing-incident analysis: {result_path}")
        return 0
    if not args.execute:
        print("DRY-RUN: no containers, fault controls or telemetry queries were started")
        return 0
    scenario_path = args.artifacts_dir / "scenarios" / args.scenario_id
    _assert_new_path(scenario_path, "scenario artifact directory")
    subprocess.run(scenario_command, cwd=PROJECT_ROOT, check=True)
    result_path = args.artifacts_dir / "results" / f"{args.run_id}.json"
    _assert_new_path(result_path, "live RCA result")
    trigger_utc = recorded_trigger_utc(observation_path(args.artifacts_dir, args.scenario_id))
    live_command.extend(["--trigger-utc", trigger_utc])
    subprocess.run(live_command, cwd=PROJECT_ROOT, check=True)
    print(f"Completed controlled smoke output: {args.artifacts_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
