"""Run sequential synthetic incident scenarios and collect raw telemetry."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

# Make `python scripts/collect_dataset.py ...` work from a source checkout.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.dataset_collection import (
    DEFAULT_INGESTION_WAIT_SECONDS,
    DEFAULT_LOKI_URL,
    DEFAULT_MAX_COLLECTION_ATTEMPTS,
    DEFAULT_MAX_CORRELATION_IDS,
    DEFAULT_MAX_TRACE_IDS,
    DEFAULT_MIN_LOG_COVERAGE,
    DEFAULT_MIN_TRACE_COVERAGE,
    DEFAULT_POLL_INTERVAL_SECONDS,
    DEFAULT_PROMETHEUS_URL,
    DEFAULT_QUERY_PADDING_SECONDS,
    DEFAULT_TEMPO_BATCH_SIZE,
    DEFAULT_TEMPO_URL,
    collect_phase,
    write_phase_collection,
)
from scripts.balanced_campaign import artifact_execution_complete, execute_campaign
from services.simulated.common.faults import validate_fault


PILOT_SCENARIOS = (
    {"target_service": "lab", "fault_type": "http_503", "severity": 1.0},
    {"target_service": "ehr", "fault_type": "latency", "severity": 0.25},
    {"target_service": "pharmacy", "fault_type": "intermittent", "severity": 0.5},
)


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-id", default=None, help="stable campaign ID used for resume")
    parser.add_argument(
        "--campaign-purpose",
        choices=("qualification", "final"),
        default="final",
        help="qualification keeps outputs out of final evaluation; final requires a fresh campaign ID",
    )
    parser.add_argument("--pilot", action="store_true", help="run the three-scenario pilot campaign")
    parser.add_argument("--full-campaign", action="store_true", help="run or plan the Checkpoint 1.7 balanced 105-incident matrix")
    parser.add_argument("--batch-size", type=int, default=105, help="maximum number of pending balanced incidents to execute in this invocation")
    parser.add_argument(
        "--max-consecutive-failures",
        type=int,
        default=3,
        help="halt a resumable campaign after this many consecutive failed attempts",
    )
    parser.add_argument("--runs", type=int, default=1, help="number of repeated scenarios when --pilot is not used")
    parser.add_argument("--target-service", default="lab", choices=("gateway", "auth", "ehr", "lab", "pharmacy", "billing", "records-store"))
    parser.add_argument("--fault-type", default="http_503", choices=("latency", "http_503", "intermittent"))
    parser.add_argument("--severity", type=float, default=1.0)
    parser.add_argument("--baseline-seconds", type=float, default=60.0)
    parser.add_argument("--fault-seconds", type=float, default=60.0)
    parser.add_argument("--recovery-seconds", type=float, default=60.0)
    parser.add_argument("--request-rate", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workflow-distribution")
    parser.add_argument("--base-url", default="http://127.0.0.1:8100")
    parser.add_argument("--max-concurrency", type=int, default=20)
    parser.add_argument("--compose-file", default="compose.yaml")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/datasets"))
    parser.add_argument("--prometheus-url", default=DEFAULT_PROMETHEUS_URL)
    parser.add_argument("--tempo-url", default=DEFAULT_TEMPO_URL)
    parser.add_argument("--loki-url", default=DEFAULT_LOKI_URL)
    parser.add_argument("--query-timeout-seconds", type=float, default=5.0)
    parser.add_argument("--ingestion-wait-seconds", type=float, default=DEFAULT_INGESTION_WAIT_SECONDS)
    parser.add_argument("--poll-interval-seconds", type=float, default=DEFAULT_POLL_INTERVAL_SECONDS)
    parser.add_argument("--max-collection-attempts", type=int, default=DEFAULT_MAX_COLLECTION_ATTEMPTS)
    parser.add_argument("--max-trace-ids", type=int, default=DEFAULT_MAX_TRACE_IDS)
    parser.add_argument("--tempo-batch-size", type=int, default=DEFAULT_TEMPO_BATCH_SIZE)
    parser.add_argument("--max-correlation-ids", type=int, default=DEFAULT_MAX_CORRELATION_IDS)
    parser.add_argument(
        "--query-padding-seconds",
        type=float,
        default=DEFAULT_QUERY_PADDING_SECONDS,
        help="bounded telemetry-only padding before and after each recorded phase",
    )
    parser.add_argument("--min-log-coverage", type=float, default=DEFAULT_MIN_LOG_COVERAGE)
    parser.add_argument("--min-trace-coverage", type=float, default=DEFAULT_MIN_TRACE_COVERAGE)
    parser.add_argument("--allow-telemetry-truncation", action="store_true")
    parser.add_argument("--resume", action="store_true", help="resume incomplete scenarios and skip completed ones")
    parser.add_argument(
        "--recollect-partial",
        action="store_true",
        help="collect telemetry again for completed executions with ineligible telemetry; never reruns the scenario",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the planned sequential campaign without executing it")
    return parser


def scenario_plan(args: argparse.Namespace, campaign_id: str) -> list[dict[str, Any]]:
    templates = list(PILOT_SCENARIOS) if args.pilot else [
        {"target_service": args.target_service, "fault_type": args.fault_type, "severity": args.severity}
        for _ in range(args.runs)
    ]
    plan: list[dict[str, Any]] = []
    for index, template in enumerate(templates, start=1):
        scenario_id = f"{campaign_id}-{index:03d}"
        run_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"clinweave-dataset:{campaign_id}:{index}"))
        plan.append({"index": index, "scenario_id": scenario_id, "run_id": run_id, **template})
    return plan


def scenario_command(args: argparse.Namespace, item: dict[str, Any], campaign_dir: Path) -> list[str]:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "run_scenario.py"),
        "--target-service", item["target_service"],
        "--fault-type", item["fault_type"],
        "--severity", str(item["severity"]),
        "--baseline-seconds", str(args.baseline_seconds),
        "--fault-seconds", str(args.fault_seconds),
        "--recovery-seconds", str(args.recovery_seconds),
        "--request-rate", str(args.request_rate),
        "--seed", str(args.seed + item["index"] - 1),
        "--base-url", args.base_url,
        "--max-concurrency", str(args.max_concurrency),
        "--compose-file", args.compose_file,
        "--artifacts-dir", str(campaign_dir),
        "--scenario-id", item["scenario_id"],
        "--run-id", item["run_id"],
    ]
    if args.workflow_distribution:
        command.extend(["--workflow-distribution", args.workflow_distribution])
    return command


def load_observations(incident_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads((incident_dir / "observations" / "workflow_results.json").read_text(encoding="utf-8"))
    phases = payload.get("phases", [])
    results: list[dict[str, Any]] = []
    for phase in phases:
        results.extend(phase.get("results", []))
    return payload, results


def write_sanitized_observations(incident_dir: Path, payload: dict[str, Any]) -> None:
    """Write observations without scenario/fault configuration fields."""
    observations = []
    for phase in payload.get("phases", []):
        observations.append(
            {
                "phase": phase.get("phase"),
                "started_at_utc": phase.get("started_at_utc"),
                "ended_at_utc": phase.get("ended_at_utc"),
                "results": phase.get("results", []),
            }
        )
    output = {
        "schema_version": "1.0",
        "scenario_id": payload.get("scenario_id"),
        "phases": observations,
    }
    directory = incident_dir / "observations"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "workflow_observations.json").write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _execution_status(payload: dict[str, Any]) -> str:
    phases = payload.get("phases", [])
    names = {phase.get("phase") for phase in phases}
    required = {"baseline", "fault-active", "recovery"}
    complete_boundaries = all(phase.get("started_at_utc") and phase.get("ended_at_utc") for phase in phases)
    return "complete" if required.issubset(names) and complete_boundaries else "incomplete"


def collect_incident(
    args: argparse.Namespace,
    incident_dir: Path,
    *,
    recollect: bool = False,
) -> dict[str, Any]:
    payload, _ = load_observations(incident_dir)
    write_sanitized_observations(incident_dir, payload)
    destination_dir = incident_dir
    attempt_id = None
    if recollect:
        attempt_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}-{uuid.uuid4().hex[:8]}"
        destination_dir = incident_dir / "recollections" / attempt_id
    overall_quality: list[dict[str, Any]] = []
    with httpx.Client(timeout=args.query_timeout_seconds) as client:
        for phase in payload.get("phases", []):
            if not phase.get("started_at_utc") or not phase.get("ended_at_utc"):
                overall_quality.append({"phase": phase.get("phase"), "status": "not-collected", "issues": ["phase has no actual UTC boundaries"]})
                continue
            raw, metadata = collect_phase(
                client,
                phase,
                phase.get("results", []),
                prometheus_url=args.prometheus_url,
                tempo_url=args.tempo_url,
                loki_url=args.loki_url,
                ingestion_wait_seconds=args.ingestion_wait_seconds,
                poll_interval_seconds=args.poll_interval_seconds,
                max_attempts=args.max_collection_attempts,
                max_trace_ids=args.max_trace_ids,
                tempo_batch_size=args.tempo_batch_size,
                max_correlation_ids=args.max_correlation_ids,
                query_padding_seconds=args.query_padding_seconds,
                min_log_coverage=args.min_log_coverage,
                min_trace_coverage=args.min_trace_coverage,
                allow_truncation=args.allow_telemetry_truncation,
            )
            write_phase_collection(incident_dir, phase, phase.get("results", []), raw, metadata, destination_dir=destination_dir)
            overall_quality.append({"phase": phase.get("phase"), **metadata["quality"]})
    execution_status = _execution_status(payload)
    telemetry_quality_status = "complete" if overall_quality and all(item["status"] == "complete" for item in overall_quality) else "partial"
    dataset_eligible = execution_status == "complete" and telemetry_quality_status == "complete"
    eligibility_reasons = []
    if execution_status != "complete":
        eligibility_reasons.append("scenario execution is incomplete")
    if telemetry_quality_status != "complete":
        eligibility_reasons.append("telemetry quality acceptance criteria were not met")
    metadata = {
        "schema_version": "1.7.2",
        "scenario_id": incident_dir.name,
        "collected_at_utc": utc_timestamp(),
        # ``status`` remains a compatibility alias. New callers must use the
        # separate execution, telemetry, and dataset fields below.
        "status": "complete" if dataset_eligible else "partial",
        "execution_status": execution_status,
        "telemetry_quality_status": telemetry_quality_status,
        "dataset_eligible": dataset_eligible,
        "dataset_eligibility_reasons": eligibility_reasons,
        "recollection": recollect,
        "recollection_id": attempt_id,
        "telemetry_endpoints": {
            "prometheus": args.prometheus_url,
            "tempo": args.tempo_url,
            "loki": args.loki_url,
        },
        "phases": overall_quality,
        "ground_truth_location": "../ground_truth/incident_manifest.json",
        "feature_extraction": "not implemented; raw telemetry must not be treated as analytical features",
        "acceptance_policy": {
            "min_log_coverage": args.min_log_coverage,
            "min_trace_coverage": args.min_trace_coverage,
            "allow_telemetry_truncation": args.allow_telemetry_truncation,
            "max_collection_attempts": args.max_collection_attempts,
        },
    }
    metadata_dir = destination_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    (metadata_dir / "collection_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (metadata_dir / "data_quality.json").write_text(
        json.dumps(
            {
                "schema_version": "1.7.2",
                "status": telemetry_quality_status,
                "execution_status": execution_status,
                "dataset_eligible": dataset_eligible,
                "phases": overall_quality,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    if recollect:
        root_metadata_dir = incident_dir / "metadata" / "recollections"
        root_metadata_dir.mkdir(parents=True, exist_ok=True)
        (root_metadata_dir / f"{attempt_id}.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def main() -> int:
    args = build_parser().parse_args()
    if args.full_campaign:
        if args.pilot:
            raise ValueError("--pilot and --full-campaign cannot be combined")
        if args.batch_size < 1:
            raise ValueError("--batch-size must be positive")
        args.campaign_id = args.campaign_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return execute_campaign(args, collect_incident)
    if args.runs < 1:
        raise ValueError("--runs must be positive")
    if args.ingestion_wait_seconds < 0 or args.poll_interval_seconds <= 0:
        raise ValueError("ingestion wait must be non-negative and poll interval must be positive")
    for name in ("baseline_seconds", "fault_seconds", "recovery_seconds"):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if args.request_rate <= 0:
        raise ValueError("request rate must be positive")
    campaign_id = args.campaign_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    campaign_dir = args.artifacts_dir / campaign_id
    campaign_manifest_path = campaign_dir / "campaign_manifest.json"
    if campaign_manifest_path.exists() and not args.resume and not args.dry_run:
        raise ValueError(f"campaign already exists; use --resume: {campaign_dir}")
    plan = scenario_plan(args, campaign_id)
    if args.resume and campaign_manifest_path.exists():
        existing_manifest = json.loads(campaign_manifest_path.read_text(encoding="utf-8"))
        if existing_manifest.get("plan"):
            plan = existing_manifest["plan"]
    for item in plan:
        validate_fault(item["fault_type"], float(item["severity"]), args.fault_seconds)
    if args.dry_run:
        for item in plan:
            print("DRY-RUN: " + " ".join(scenario_command(args, item, campaign_dir)))
        return 0

    campaign_dir.mkdir(parents=True, exist_ok=True)
    campaign_manifest = {
        "schema_version": "1.0",
        "campaign_id": campaign_id,
        "created_at_utc": utc_timestamp(),
        "execution_order": [item["scenario_id"] for item in plan],
        "plan": plan,
        "scenarios": [],
    }
    if args.resume and campaign_manifest_path.exists():
        campaign_manifest = json.loads(campaign_manifest_path.read_text(encoding="utf-8"))
    for item in plan:
        incident_dir = campaign_dir / "scenarios" / item["scenario_id"]
        existing_metadata = incident_dir / "metadata" / "collection_metadata.json"
        if existing_metadata.exists() and json.loads(existing_metadata.read_text(encoding="utf-8")).get("status") == "complete":
            print(f"SKIP completed scenario: {item['scenario_id']}")
            continue
        if args.resume and artifact_execution_complete(incident_dir):
            print(f"RECOLLECT telemetry for completed execution: {item['scenario_id']}")
            collect_incident(args, incident_dir, recollect=True)
            continue
        print(f"RUN scenario sequentially: {item['scenario_id']}")
        subprocess.run(scenario_command(args, item, campaign_dir), check=True)
        metadata = collect_incident(args, incident_dir)
        campaign_manifest["scenarios"] = [
            entry for entry in campaign_manifest.get("scenarios", []) if entry.get("scenario_id") != item["scenario_id"]
        ]
        campaign_manifest["scenarios"].append({"scenario_id": item["scenario_id"], "status": metadata["status"]})
        campaign_manifest_path.write_text(json.dumps(campaign_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"dataset campaign artifacts: {campaign_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError, httpx.HTTPError) as exc:
        print(f"dataset collection failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
