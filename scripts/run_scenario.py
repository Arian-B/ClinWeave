"""Run a reproducible baseline/fault/recovery experiment against the testbed."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# Make `python scripts/run_scenario.py ...` work without requiring package installation.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.workload_generator import WorkloadConfig, parse_distribution, run_workload
from services.simulated.common.faults import validate_fault

SUPPORTED_SERVICES = ("gateway", "auth", "ehr", "lab", "pharmacy", "billing", "records-store")
SUPPORTED_FAULTS = ("latency", "http_503", "intermittent")


def timestamp_id(now: datetime | None = None) -> str:
    value = now or datetime.now(timezone.utc)
    return value.strftime("%Y%m%dT%H%M%SZ")


def build_incident_manifest(
    args: argparse.Namespace,
    scenario_id: str,
    created_at_utc: str,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Build ground-truth metadata kept separate from telemetry and observations."""

    return {
        "schema_version": "1.0",
        "scenario_id": scenario_id,
        "run_id": run_id or getattr(args, "run_id", scenario_id),
        "created_at_utc": created_at_utc,
        "ground_truth": {
            "target_service": args.target_service,
            "fault_type": args.fault_type,
            "severity": args.severity,
            "fault_duration_seconds": args.fault_seconds,
        },
        "workload": {
            "base_url": args.base_url,
            "request_rate": args.request_rate,
            "seed": args.seed,
            "workflow_distribution": parse_distribution(args.workflow_distribution),
            "max_concurrency": args.max_concurrency,
        },
        "phases": {
            "baseline_seconds": args.baseline_seconds,
            "fault_active_seconds": args.fault_seconds,
            "recovery_seconds": args.recovery_seconds,
        },
        "execution": {
            "dry_run": args.dry_run,
            "compose_file": args.compose_file,
            "fault_control": "docker compose exec; no public fault-control endpoint",
        },
    }


def compose_fault_command(compose_file: str, target_service: str, action: str, args: argparse.Namespace) -> list[str]:
    command = [
        "docker",
        "compose",
        "-f",
        compose_file,
        "exec",
        "-T",
        target_service,
        "python",
        "-m",
        "services.simulated.common.fault_control",
        action,
    ]
    if action == "activate":
        command.extend(
            [
                "--fault-type",
                args.fault_type,
                "--severity",
                str(args.severity),
                "--duration-seconds",
                str(args.fault_seconds),
            ]
        )
    return command


def execute_command(command: list[str], dry_run: bool, runner: Callable[..., Any] = subprocess.run) -> None:
    rendered = " ".join(command)
    if dry_run:
        print(f"DRY-RUN: {rendered}")
        return
    runner(command, check=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-service", choices=SUPPORTED_SERVICES, required=True)
    parser.add_argument("--fault-type", choices=SUPPORTED_FAULTS, required=True)
    parser.add_argument("--severity", type=float, required=True, help="latency seconds or failure probability")
    parser.add_argument("--baseline-seconds", type=float, default=15.0)
    parser.add_argument("--fault-seconds", type=float, default=15.0)
    parser.add_argument("--recovery-seconds", type=float, default=15.0)
    parser.add_argument("--request-rate", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workflow-distribution")
    parser.add_argument("--base-url", default="http://127.0.0.1:8100")
    parser.add_argument("--max-concurrency", type=int, default=20)
    parser.add_argument("--compose-file", default="compose.yaml")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--scenario-id", help="stable scenario identifier, useful for campaign resumption")
    parser.add_argument("--run-id", help="stable run scope for unique correlation IDs")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    validate_fault(args.fault_type, args.severity, args.fault_seconds)
    for name in ("baseline_seconds", "fault_seconds", "recovery_seconds"):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be greater than zero")
    WorkloadConfig(
        base_url=args.base_url,
        request_rate=args.request_rate,
        duration_seconds=args.baseline_seconds,
        workflow_distribution=parse_distribution(args.workflow_distribution),
        seed=args.seed,
        max_concurrency=args.max_concurrency,
    ).validate()


def write_artifacts(
    root: Path,
    scenario_id: str,
    manifest: dict[str, Any],
    observations: list[dict[str, Any]],
) -> Path:
    scenario_dir = root / "scenarios" / scenario_id
    ground_truth_dir = scenario_dir / "ground_truth"
    observations_dir = scenario_dir / "observations"
    ground_truth_dir.mkdir(parents=True, exist_ok=True)
    observations_dir.mkdir(parents=True, exist_ok=True)
    (ground_truth_dir / "incident_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (observations_dir / "workflow_results.json").write_text(
        json.dumps({"schema_version": "1.0", "scenario_id": scenario_id, "phases": observations}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return scenario_dir


async def run_phase(config: WorkloadConfig, name: str, duration_seconds: float) -> dict[str, Any]:
    started_at_utc = datetime.now(timezone.utc).isoformat()
    phase_config = WorkloadConfig(
        base_url=config.base_url,
        request_rate=config.request_rate,
        duration_seconds=duration_seconds,
        workflow_distribution=config.workflow_distribution,
        seed=config.seed + sum((index + 1) * ord(character) for index, character in enumerate(name)),
        max_concurrency=config.max_concurrency,
        timeout_seconds=config.timeout_seconds,
        run_id=config.run_id,
    )
    results = await run_workload(phase_config)
    ended_at_utc = datetime.now(timezone.utc).isoformat()
    return {
        "phase": name,
        "started_at_utc": started_at_utc,
        "ended_at_utc": ended_at_utc,
        "seed": phase_config.seed,
        "execution_count": len(results),
        "results": [asdict(result) for result in results],
    }


def main() -> int:
    args = build_parser().parse_args()
    validate_args(args)
    run_id = args.run_id or uuid.uuid4().hex
    scenario_id = args.scenario_id or timestamp_id() + "-" + uuid.uuid4().hex[:8]
    created_at_utc = datetime.now(timezone.utc).isoformat()
    manifest = build_incident_manifest(args, scenario_id, created_at_utc, run_id)
    observations: list[dict[str, Any]] = []
    base_config = WorkloadConfig(
        base_url=args.base_url,
        request_rate=args.request_rate,
        duration_seconds=args.baseline_seconds,
        workflow_distribution=parse_distribution(args.workflow_distribution),
        seed=args.seed,
        max_concurrency=args.max_concurrency,
        run_id=run_id,
    )
    fault_command = compose_fault_command(args.compose_file, args.target_service, "activate", args)
    clear_command = compose_fault_command(args.compose_file, args.target_service, "clear", args)

    if args.dry_run:
        for name, duration in (("baseline", args.baseline_seconds), ("fault-active", args.fault_seconds), ("recovery", args.recovery_seconds)):
            observations.append(
                {
                    "phase": name,
                    "duration_seconds": duration,
                    "status": "not-run-dry-run",
                    "started_at_utc": None,
                    "ended_at_utc": None,
                }
            )
        execute_command(fault_command, True)
        execute_command(clear_command, True)
    else:
        fault_cleanup_required = True
        try:
            observations.append(asyncio.run(run_phase(base_config, "baseline", args.baseline_seconds)))
            execute_command(fault_command, False)
            manifest["execution"]["fault_activated_at_utc"] = datetime.now(timezone.utc).isoformat()
            observations.append(asyncio.run(run_phase(base_config, "fault-active", args.fault_seconds)))
        finally:
            if fault_cleanup_required:
                execute_command(clear_command, False)
                manifest["execution"]["fault_cleared_at_utc"] = datetime.now(timezone.utc).isoformat()
        observations.append(asyncio.run(run_phase(base_config, "recovery", args.recovery_seconds)))

    scenario_dir = write_artifacts(args.artifacts_dir, scenario_id, manifest, observations)
    print(f"scenario artifacts: {scenario_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"scenario failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
