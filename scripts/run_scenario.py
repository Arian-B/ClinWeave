"""Run a reproducible baseline/fault/recovery experiment against the testbed."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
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
DEFAULT_MAX_PHASE_OVERRUN_SECONDS = 5.0
DEFAULT_FAULT_EXPIRATION_SAFETY_MARGIN_SECONDS = 2.0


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
            "max_phase_overrun_seconds": getattr(args, "max_phase_overrun_seconds", DEFAULT_MAX_PHASE_OVERRUN_SECONDS),
            "fault_expiration_safety_margin_seconds": getattr(
                args, "fault_expiration_safety_margin_seconds", DEFAULT_FAULT_EXPIRATION_SAFETY_MARGIN_SECONDS
            ),
            "fault_control_ttl_seconds": args.fault_seconds
            + getattr(args, "fault_expiration_safety_margin_seconds", DEFAULT_FAULT_EXPIRATION_SAFETY_MARGIN_SECONDS),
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
        safety_margin = float(
            getattr(args, "fault_expiration_safety_margin_seconds", DEFAULT_FAULT_EXPIRATION_SAFETY_MARGIN_SECONDS)
        )
        command.extend(
            [
                "--fault-type",
                args.fault_type,
                "--severity",
                str(args.severity),
                "--duration-seconds",
                str(args.fault_seconds + safety_margin),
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
    parser.add_argument(
        "--max-phase-overrun-seconds",
        type=float,
        default=DEFAULT_MAX_PHASE_OVERRUN_SECONDS,
        help="maximum tolerated wall-clock phase overrun before execution is invalid",
    )
    parser.add_argument(
        "--fault-expiration-safety-margin-seconds",
        type=float,
        default=DEFAULT_FAULT_EXPIRATION_SAFETY_MARGIN_SECONDS,
        help="bounded TTL margin keeping the fault active through the intended phase",
    )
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
    if args.max_phase_overrun_seconds < 0 or args.max_phase_overrun_seconds > 60:
        raise ValueError("max_phase_overrun_seconds must be between 0 and 60")
    if args.fault_expiration_safety_margin_seconds < 0 or args.fault_expiration_safety_margin_seconds > 60:
        raise ValueError("fault_expiration_safety_margin_seconds must be between 0 and 60")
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


def _request_activity_bounds(results: list[Any]) -> tuple[str | None, str | None]:
    if not results:
        return None, None
    ordered = sorted(results, key=lambda item: item.started_at_utc)
    first = ordered[0]
    last = ordered[-1]
    last_started = datetime.fromisoformat(last.started_at_utc)
    last_completed = last_started.timestamp() + (float(last.duration_ms) / 1000.0)
    return first.started_at_utc, datetime.fromtimestamp(last_completed, timezone.utc).isoformat()


async def run_phase(
    config: WorkloadConfig,
    name: str,
    duration_seconds: float,
    *,
    max_phase_overrun_seconds: float = DEFAULT_MAX_PHASE_OVERRUN_SECONDS,
) -> dict[str, Any]:
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be greater than zero")
    if max_phase_overrun_seconds < 0:
        raise ValueError("max_phase_overrun_seconds cannot be negative")

    started_monotonic = time.monotonic()
    started_utc_datetime = datetime.now(timezone.utc)
    started_at_utc = started_utc_datetime.isoformat()
    deadline_monotonic = started_monotonic + duration_seconds
    utc_deadline = started_utc_datetime.timestamp() + duration_seconds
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
    phase_error: str | None = None
    try:
        results = await run_workload(phase_config)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        results = []
        phase_error = f"{type(exc).__name__}: {exc}"

    workload_completed_monotonic = time.monotonic()
    deadline_wait_seconds = max(0.0, deadline_monotonic - workload_completed_monotonic)
    if phase_error is None and deadline_wait_seconds:
        await asyncio.sleep(deadline_wait_seconds)
    ended_monotonic = time.monotonic()
    utc_guard_started_monotonic = ended_monotonic
    if phase_error is None:
        # The monotonic clock governs the experiment deadline. A second,
        # bounded guard makes the recorded UTC interval meet the same contract
        # when the two clocks differ by a small amount. It never waits beyond
        # the configured overrun allowance.
        while True:
            monotonic_remaining = deadline_monotonic - time.monotonic()
            utc_remaining = utc_deadline - datetime.now(timezone.utc).timestamp()
            if monotonic_remaining <= 0 and utc_remaining <= 0:
                break
            allowed_remaining = deadline_monotonic + max_phase_overrun_seconds - time.monotonic()
            if allowed_remaining <= 0:
                break
            wait_seconds = min(max(monotonic_remaining, utc_remaining, 0.0), allowed_remaining)
            if wait_seconds <= 0:
                break
            await asyncio.sleep(wait_seconds)
        ended_monotonic = time.monotonic()
    ended_utc_datetime = datetime.now(timezone.utc)
    ended_at_utc = ended_utc_datetime.isoformat()
    actual_elapsed_seconds = ended_monotonic - started_monotonic
    actual_elapsed_utc_seconds = (ended_utc_datetime - started_utc_datetime).total_seconds()
    phase_overrun_seconds = max(0.0, actual_elapsed_seconds - duration_seconds)
    activity_start, activity_end = _request_activity_bounds(results)
    status = (
        "invalid"
        if phase_error
        or actual_elapsed_seconds + 1e-6 < duration_seconds
        or actual_elapsed_utc_seconds + 1e-6 < duration_seconds
        else "complete"
    )
    if status == "invalid" and phase_error is None and actual_elapsed_utc_seconds + 1e-6 < duration_seconds:
        phase_error = (
            f"UTC phase duration {actual_elapsed_utc_seconds:.6f}s is shorter than "
            f"configured duration {duration_seconds:.6f}s after bounded waiting"
        )
    if phase_overrun_seconds > max_phase_overrun_seconds:
        status = "invalid"
        phase_error = phase_error or (
            f"phase overrun {phase_overrun_seconds:.3f}s exceeds "
            f"limit {max_phase_overrun_seconds:.3f}s"
        )
    return {
        "phase": name,
        "started_at_utc": started_at_utc,
        "ended_at_utc": ended_at_utc,
        "configured_duration_seconds": duration_seconds,
        "actual_elapsed_monotonic_seconds": round(actual_elapsed_seconds, 6),
        "actual_elapsed_utc_seconds": round(actual_elapsed_utc_seconds, 6),
        "duration_deviation_seconds": round(actual_elapsed_seconds - duration_seconds, 6),
        "utc_duration_deviation_seconds": round(actual_elapsed_utc_seconds - duration_seconds, 6),
        "phase_overrun_seconds": round(phase_overrun_seconds, 6),
        "deadline_wait_seconds": round(deadline_wait_seconds, 6),
        "utc_guard_wait_seconds": round(max(0.0, ended_monotonic - utc_guard_started_monotonic), 6),
        "workload_activity_started_at_utc": activity_start,
        "workload_activity_ended_at_utc": activity_end,
        "status": status,
        "phase_error": phase_error,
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
        fault_cleanup_required = False
        execution_failure: str | None = None
        try:
            baseline = asyncio.run(
                run_phase(
                    base_config,
                    "baseline",
                    args.baseline_seconds,
                    max_phase_overrun_seconds=args.max_phase_overrun_seconds,
                )
            )
            observations.append(baseline)
            if baseline["status"] != "complete":
                raise RuntimeError(f"baseline phase invalid: {baseline.get('phase_error') or 'unknown error'}")

            fault_cleanup_required = True
            execute_command(fault_command, False)
            manifest["execution"]["fault_activated_at_utc"] = datetime.now(timezone.utc).isoformat()
            try:
                fault_active = asyncio.run(
                    run_phase(
                        base_config,
                        "fault-active",
                        args.fault_seconds,
                        max_phase_overrun_seconds=args.max_phase_overrun_seconds,
                    )
                )
                observations.append(fault_active)
                if fault_active["status"] != "complete":
                    raise RuntimeError(
                        f"fault-active phase invalid: {fault_active.get('phase_error') or 'unknown error'}"
                    )
            finally:
                if fault_cleanup_required:
                    execute_command(clear_command, False)
                    manifest["execution"]["fault_cleared_at_utc"] = datetime.now(timezone.utc).isoformat()
                    fault_cleanup_required = False

            recovery = asyncio.run(
                run_phase(
                    base_config,
                    "recovery",
                    args.recovery_seconds,
                    max_phase_overrun_seconds=args.max_phase_overrun_seconds,
                )
            )
            observations.append(recovery)
            if recovery["status"] != "complete":
                raise RuntimeError(f"recovery phase invalid: {recovery.get('phase_error') or 'unknown error'}")
        except KeyboardInterrupt as exc:
            execution_failure = f"KeyboardInterrupt: {exc}"
        except Exception as exc:
            execution_failure = f"{type(exc).__name__}: {exc}"
        finally:
            if fault_cleanup_required:
                try:
                    execute_command(clear_command, False)
                    manifest["execution"]["fault_cleared_at_utc"] = datetime.now(timezone.utc).isoformat()
                    fault_cleanup_required = False
                except Exception as exc:
                    execution_failure = execution_failure or f"fault cleanup failed: {type(exc).__name__}: {exc}"
                finally:
                    fault_cleanup_required = False
        if execution_failure:
            manifest["execution"]["scenario_execution_failure"] = execution_failure

    scenario_dir = write_artifacts(args.artifacts_dir, scenario_id, manifest, observations)
    print(f"scenario artifacts: {scenario_dir}")
    if manifest.get("execution", {}).get("scenario_execution_failure"):
        print(f"scenario failed: {manifest['execution']['scenario_execution_failure']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"scenario failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
