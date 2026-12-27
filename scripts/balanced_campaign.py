"""Planning and execution support for the Checkpoint 1.7 campaign.

The planning functions are side-effect free and are intentionally separate
from live Docker execution. They define the 7 x 3 x 5 design, stable split
assignments, and deterministic execution order used by ``collect_dataset.py``.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import subprocess
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from services.simulated.common.faults import validate_fault


TARGET_SERVICES = ("gateway", "auth", "ehr", "lab", "pharmacy", "billing", "records-store")
FAULT_TYPES = ("latency", "http_503", "intermittent")
REPETITIONS = 5
TRAIN_REPETITIONS = 3
SPLITS = ("train", "validation", "test")
WORKLOAD_RATES = (0.5, 1.0, 1.5, 2.0)
FAULT_SEVERITIES = {"latency": 0.5, "http_503": 1.0, "intermittent": 0.5}


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_seed(seed: int, key: str) -> int:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % 2_000_000_000


def split_for_repetition(repetition: int) -> str:
    if repetition < 1 or repetition > REPETITIONS:
        raise ValueError(f"repetition must be between 1 and {REPETITIONS}")
    return "train" if repetition <= TRAIN_REPETITIONS else ("validation" if repetition == 4 else "test")


def build_balanced_plan(campaign_id: str, seed: int) -> list[dict[str, Any]]:
    """Return the complete reproducible matrix in seeded execution order."""
    planned: list[dict[str, Any]] = []
    for target_service in TARGET_SERVICES:
        for fault_type in FAULT_TYPES:
            for repetition in range(1, REPETITIONS + 1):
                key = f"{target_service}:{fault_type}:rep-{repetition}"
                local_seed = stable_seed(seed, key)
                planned.append(
                    {
                        "target_service": target_service,
                        "fault_type": fault_type,
                        "repetition": repetition,
                        "split": split_for_repetition(repetition),
                        "severity": FAULT_SEVERITIES[fault_type],
                        "request_rate": None,
                        "seed": local_seed,
                        "scenario_id": f"{campaign_id}-{target_service}-{fault_type}-r{repetition:02d}",
                        "run_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"clinweave:{campaign_id}:{key}")),
                    }
                )
    # Assign one cyclic permutation of the four rates to repetitions 1--4 in
    # every service/fault stratum. Repetition 5 repeats repetition 1, so every
    # stratum contains all four rates exactly once plus one deterministic,
    # explicitly-audited duplicate. Stratum offsets are assigned in seeded
    # order, which balances the validation/test singletons and the 3-repetition
    # training split without making rate a repetition proxy.
    strata = [(service, fault) for service in TARGET_SERVICES for fault in FAULT_TYPES]
    strata.sort(key=lambda pair: stable_seed(seed, f"rate-stratum:{pair[0]}:{pair[1]}"))
    offset_counts = [0] * len(WORKLOAD_RATES)
    for service, fault in strata:
        offset = min(
            range(len(WORKLOAD_RATES)),
            key=lambda value: (offset_counts[value], stable_seed(seed, f"rate-tie:{service}:{fault}:{value}")),
        )
        offset_counts[offset] += 1
        assignments = [WORKLOAD_RATES[(offset + index) % len(WORKLOAD_RATES)] for index in range(4)]
        assignments.append(assignments[0])
        for item in planned:
            if item["target_service"] == service and item["fault_type"] == fault:
                item["request_rate"] = assignments[item["repetition"] - 1]
    random.Random(seed).shuffle(planned)
    for execution_index, item in enumerate(planned, start=1):
        item["execution_index"] = execution_index
    return planned


def rate_allocation_audit(plan: list[dict[str, Any]]) -> dict[str, Any]:
    """Return measured rate counts for split/confounding review."""
    by_split = {
        split: dict(sorted(Counter(item["request_rate"] for item in plan if item["split"] == split).items()))
        for split in SPLITS
    }
    by_service = {
        service: dict(sorted(Counter(item["request_rate"] for item in plan if item["target_service"] == service).items()))
        for service in TARGET_SERVICES
    }
    by_fault = {
        fault: dict(sorted(Counter(item["request_rate"] for item in plan if item["fault_type"] == fault).items()))
        for fault in FAULT_TYPES
    }
    by_stratum = {
        f"{service}/{fault}": dict(
            sorted(
                Counter(
                    item["request_rate"]
                    for item in plan
                    if item["target_service"] == service and item["fault_type"] == fault
                ).items()
            )
        )
        for service in TARGET_SERVICES
        for fault in FAULT_TYPES
    }
    return {
        "rates": list(WORKLOAD_RATES),
        "by_split": by_split,
        "by_target_service": by_service,
        "by_fault_type": by_fault,
        "by_stratum": by_stratum,
        "allocation_rule": "seeded balanced cyclic permutation per service/fault stratum; repetition 5 duplicates repetition 1",
        "all_rates_present_per_stratum": all(
            set(counts) == set(WORKLOAD_RATES) for counts in by_stratum.values()
        ),
    }


def build_split_manifest(
    campaign_id: str,
    plan: list[dict[str, Any]],
    seed: int,
    *,
    require_balanced_rates: bool = True,
) -> dict[str, Any]:
    splits = {name: [item["scenario_id"] for item in plan if item["split"] == name] for name in SPLITS}
    strata: dict[str, dict[str, list[str]]] = {}
    for service in TARGET_SERVICES:
        strata[service] = {}
        for fault_type in FAULT_TYPES:
            strata[service][fault_type] = [
                item["scenario_id"]
                for item in plan
                if item["target_service"] == service and item["fault_type"] == fault_type
            ]
    manifest = {
        "schema_version": "1.7.2",
        "campaign_id": campaign_id,
        "seed": seed,
        "unit_of_split": "incident",
        "all_windows_from_an_incident_share_one_split": True,
        "splits": splits,
        "strata": strata,
        "counts": {name: len(items) for name, items in splits.items()},
        "stratum_split_counts": {
            service: {
                fault: {
                    split: sum(
                        item["target_service"] == service and item["fault_type"] == fault and item["split"] == split
                        for item in plan
                    )
                    for split in SPLITS
                }
                for fault in FAULT_TYPES
            }
            for service in TARGET_SERVICES
        },
        "workload_rate_allocation": rate_allocation_audit(plan),
        "pilot_exclusion": {
            "excluded_campaign_ids": ["pilot-001"],
            "rule": "pilot artifacts are not members of any final train, validation, or test split",
        },
    }
    validate_split_manifest(manifest, plan, require_balanced_rates=require_balanced_rates)
    return manifest


def validate_split_manifest(
    manifest: dict[str, Any], plan: list[dict[str, Any]], *, require_balanced_rates: bool = True
) -> None:
    if len(plan) != len(TARGET_SERVICES) * len(FAULT_TYPES) * REPETITIONS:
        raise ValueError("balanced plan does not contain exactly 105 incidents")
    counts = manifest.get("counts", {})
    if counts != {"train": 63, "validation": 21, "test": 21}:
        raise ValueError(f"unexpected split counts: {counts}")
    for service in TARGET_SERVICES:
        for fault_type in FAULT_TYPES:
            values = manifest["stratum_split_counts"][service][fault_type]
            if values != {"train": 3, "validation": 1, "test": 1}:
                raise ValueError(f"invalid stratum split for {service}/{fault_type}: {values}")
    if require_balanced_rates:
        allocation = rate_allocation_audit(plan)
        if not allocation["all_rates_present_per_stratum"]:
            raise ValueError("each service/fault stratum must contain all workload rates")
        for split, counts in allocation["by_split"].items():
            if max(counts.values()) - min(counts.values()) > 1:
                raise ValueError(f"workload rates are imbalanced in {split}: {counts}")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def new_attempt_id() -> str:
    return f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}-{uuid.uuid4().hex[:8]}"


def attempt_run_id(logical_run_id: str, attempt_id: str) -> str:
    """Create a fresh correlation namespace without changing the plan seed."""

    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"clinweave-attempt:{logical_run_id}:{attempt_id}"))


def attempt_root(campaign_dir: Path, scenario_id: str, attempt_id: str) -> Path:
    return campaign_dir / "attempts" / scenario_id / attempt_id


def preserve_temporary_manifest(campaign_dir: Path) -> Path | None:
    """Copy a stale atomic-write temporary file before any new manifest write."""

    source = campaign_dir / "campaign_manifest.json.tmp"
    if not source.exists():
        return None
    destination = campaign_dir / "recovery_evidence" / f"campaign_manifest-{new_attempt_id()}.json.tmp"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return destination


def scenario_command(
    args: Any,
    item: dict[str, Any],
    campaign_dir: Path,
    *,
    scenario_id: str | None = None,
    run_id: str | None = None,
    artifact_root: Path | None = None,
) -> list[str]:
    return [
        sys.executable,
        str(Path(__file__).resolve().with_name("run_scenario.py")),
        "--target-service", item["target_service"],
        "--fault-type", item["fault_type"],
        "--severity", str(item["severity"]),
        "--baseline-seconds", str(args.baseline_seconds),
        "--fault-seconds", str(args.fault_seconds),
        "--recovery-seconds", str(args.recovery_seconds),
        "--request-rate", str(item["request_rate"]),
        "--seed", str(item["seed"]),
        "--base-url", args.base_url,
        "--max-concurrency", str(args.max_concurrency),
        "--compose-file", args.compose_file,
        "--artifacts-dir", str(artifact_root or campaign_dir),
        "--scenario-id", scenario_id or item["scenario_id"],
        "--run-id", run_id or item["run_id"],
    ]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def incident_collection_complete(incident_dir: Path) -> bool:
    metadata_path = incident_dir / "metadata" / "collection_metadata.json"
    if not metadata_path.exists():
        return False
    try:
        return _read_json(metadata_path).get("status") == "complete"
    except (OSError, ValueError, TypeError):
        return False


def artifact_execution_complete(incident_dir: Path) -> bool:
    """Return whether a scenario completed, independent of telemetry quality."""
    observations_path = incident_dir / "observations" / "workflow_results.json"
    if not observations_path.exists():
        return False
    try:
        payload = _read_json(observations_path)
    except (OSError, ValueError, TypeError):
        return False
    phases = payload.get("phases", [])
    names = {phase.get("phase") for phase in phases}
    return {"baseline", "fault-active", "recovery"}.issubset(names) and all(
        phase.get("started_at_utc")
        and phase.get("ended_at_utc")
        and phase.get("status", "complete") == "complete"
        for phase in phases
    )


def raw_artifact_hashes(incident_dir: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    raw_root = incident_dir / "raw_telemetry"
    if not raw_root.exists():
        return hashes
    for path in sorted(raw_root.rglob("*.json")):
        hashes[str(path.relative_to(incident_dir)).replace("\\", "/")] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def verify_raw_artifact_integrity(incident_dir: Path) -> bool:
    hash_path = incident_dir / "metadata" / "raw_artifact_hashes.json"
    if not hash_path.exists():
        return True
    try:
        return _read_json(hash_path) == raw_artifact_hashes(incident_dir)
    except (OSError, ValueError, TypeError):
        return False


def completed_artifacts_verified(incident_dir: Path) -> bool:
    """Require an explicit hash manifest for an eligible completed attempt."""

    return (
        artifact_execution_complete(incident_dir)
        and (incident_dir / "metadata" / "raw_artifact_hashes.json").exists()
        and verify_raw_artifact_integrity(incident_dir)
    )


def archive_existing_scenario(campaign_dir: Path, scenario_id: str) -> Path | None:
    """Move a non-eligible canonical directory into immutable attempt history."""

    source = campaign_dir / "scenarios" / scenario_id
    if not source.exists():
        return None
    if completed_artifacts_verified(source) and audit_incident_artifacts(source).get("dataset_eligible", False):
        return None
    archive_id = f"legacy-{new_attempt_id()}"
    destination = attempt_root(campaign_dir, scenario_id, archive_id) / "scenarios" / scenario_id
    destination.parent.mkdir(parents=True, exist_ok=False)
    source.replace(destination)
    hashes = raw_artifact_hashes(destination)
    metadata_dir = destination / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(metadata_dir / "raw_artifact_hashes.json", hashes)
    atomic_write_json(
        destination.parent.parent / "attempt_metadata.json",
        {
            "attempt_id": archive_id,
            "scenario_id": scenario_id,
            "attempt_kind": "archived-pre-recovery-canonical",
            "archived_at_utc": utc_timestamp(),
            "raw_artifact_sha256": hashes,
        },
    )
    return destination


def promote_attempt(campaign_dir: Path, scenario_id: str, attempt_incident_dir: Path, attempt_id: str) -> bool:
    """Atomically promote one verified attempt without replacing canonical data."""

    if not completed_artifacts_verified(attempt_incident_dir):
        return False
    canonical = campaign_dir / "scenarios" / scenario_id
    if canonical.exists():
        if completed_artifacts_verified(canonical) and audit_incident_artifacts(canonical).get("dataset_eligible", False):
            return False
        raise ValueError(f"canonical scenario exists but is not eligible: {canonical}")
    promotion = canonical.parent / f".{scenario_id}.promotion-{attempt_id}"
    if promotion.exists():
        if completed_artifacts_verified(promotion):
            if canonical.exists():
                return False
            promotion.replace(canonical)
            return True
        raise ValueError(f"incomplete promotion staging directory exists: {promotion}")
    promotion.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(attempt_incident_dir, promotion)
    if canonical.exists():
        # Do not overwrite a concurrent or recovered canonical attempt. The
        # staging directory is retained as recovery evidence.
        return False
    promotion.replace(canonical)
    return True


def recover_staged_promotions(campaign_dir: Path, plan: list[dict[str, Any]]) -> list[str]:
    """Finish verified directory renames left by a crash during promotion."""

    recovered: list[str] = []
    scenarios = campaign_dir / "scenarios"
    if not scenarios.exists():
        return recovered
    by_name = {item["scenario_id"]: item for item in plan}
    for staging in sorted(scenarios.glob(".*.promotion-*")):
        name = staging.name
        if not name.startswith(".") or ".promotion-" not in name:
            continue
        scenario_id = name[1:].split(".promotion-", 1)[0]
        if scenario_id not in by_name:
            continue
        canonical = scenarios / scenario_id
        if canonical.exists():
            continue
        if not completed_artifacts_verified(staging):
            continue
        staging.replace(canonical)
        recovered.append(scenario_id)
    # A crash can happen after collection completed but before the temporary
    # promotion directory was created. Promote only a fully eligible staged
    # attempt; incomplete attempts remain immutable evidence for a fresh retry.
    attempts_root = campaign_dir / "attempts"
    if attempts_root.exists():
        planned_ids = {item["scenario_id"] for item in plan}
        for candidate in sorted(attempts_root.glob("*/*/scenarios/*")):
            if not candidate.is_dir():
                continue
            scenario_id = candidate.name
            if scenario_id not in planned_ids or scenario_id in recovered:
                continue
            canonical = scenarios / scenario_id
            if canonical.exists() or not completed_artifacts_verified(candidate):
                continue
            if not audit_incident_artifacts(candidate).get("dataset_eligible", False):
                continue
            attempt_id = candidate.parent.parent.name
            if promote_attempt(campaign_dir, scenario_id, candidate, attempt_id):
                recovered.append(scenario_id)
    return recovered


def audit_incident_artifacts(incident_dir: Path) -> dict[str, Any]:
    """Summarize verifiable execution and collection evidence separately."""
    manifest_path = incident_dir / "ground_truth" / "incident_manifest.json"
    observations_path = incident_dir / "observations" / "workflow_results.json"
    collection_path = incident_dir / "metadata" / "collection_metadata.json"
    result: dict[str, Any] = {
        "scenario_id": incident_dir.name,
        "fault_activation_verified": False,
        "fault_cleanup_verified": False,
        "workload_counts": {},
        "telemetry_coverage": {},
        "scenario_execution_failure": None,
        "execution_status": "incomplete",
        "telemetry_quality_status": "partial",
        "dataset_eligible": False,
    }
    activation_command_succeeded = False
    cleanup_command_succeeded = False
    if manifest_path.exists():
        execution = _read_json(manifest_path).get("execution", {})
        activated = execution.get("fault_activated_at_utc")
        cleared = execution.get("fault_cleared_at_utc")
        activation_command_succeeded = bool(activated)
        cleanup_command_succeeded = bool(cleared and (not activated or cleared >= activated))
        result["fault_timestamps_utc"] = {"activated": activated, "cleared": cleared}
    if observations_path.exists():
        payload = _read_json(observations_path)
        for phase in payload.get("phases", []):
            values = phase.get("results", [])
            result["workload_counts"][phase.get("phase", "unknown")] = {
                "requested": phase.get("execution_count", len(values)),
                "observed": len(values),
                "successful": sum(bool(item.get("success")) for item in values),
                "failed": sum(not bool(item.get("success")) for item in values),
            }
        phase_names = set(result["workload_counts"])
        result["execution_status"] = "complete" if {"baseline", "fault-active", "recovery"}.issubset(phase_names) and all(
            phase.get("started_at_utc")
            and phase.get("ended_at_utc")
            and phase.get("status", "complete") == "complete"
            for phase in payload.get("phases", [])
        ) else "incomplete"
        result["fault_activation_verified"] = activation_command_succeeded and "fault-active" in phase_names
        result["fault_cleanup_verified"] = cleanup_command_succeeded and "recovery" in phase_names
    if collection_path.exists():
        collection = _read_json(collection_path)
        result["telemetry_quality_status"] = collection.get("telemetry_quality_status", collection.get("status", "partial"))
        result["dataset_eligible"] = bool(collection.get("dataset_eligible", result["telemetry_quality_status"] == "complete"))
        result["telemetry_coverage"] = {
            phase.get("phase", "unknown"): {
                "status": phase.get("status"),
                "workflow_count": phase.get("workflow_count", 0),
                "correlated_log_count": phase.get("correlated_log_count", 0),
                "trace_count": phase.get("trace_count", 0),
                "incomplete_trace_ids": phase.get("incomplete_trace_ids", []),
                "issues": phase.get("issues", []),
            }
            for phase in collection.get("phases", [])
        }
    # Re-audit old campaign artifacts using the actual correlation IDs. This
    # prevents pre-1.7.2 metadata that only checked non-empty payloads from
    # being promoted to an eligible final-data record during resume.
    try:
        from scripts.dataset_collection import correlation_coverage

        workflow_payload = _read_json(observations_path) if observations_path.exists() else {}
        phase_reports = []
        missing_raw_phases = []
        for phase in workflow_payload.get("phases", []):
            phase_name = phase.get("phase")
            raw_dir = incident_dir / "raw_telemetry" / str(phase_name)
            if not phase_name or not raw_dir.exists():
                missing_raw_phases.append(phase_name or "unknown")
                continue
            raw = {
                name: _read_json(raw_dir / f"{name}.json")
                for name in ("prometheus", "tempo", "loki")
                if (raw_dir / f"{name}.json").exists()
            }
            if set(raw) != {"prometheus", "tempo", "loki"}:
                missing_raw_phases.append(phase_name)
            coverage = correlation_coverage(phase.get("results", []), raw.get("loki"), raw.get("tempo"))
            phase_reports.append(coverage)
        if missing_raw_phases or len(phase_reports) != len(workflow_payload.get("phases", [])):
            result["telemetry_quality_status"] = "partial"
            result["dataset_eligible"] = False
            result["telemetry_coverage"]["missing_raw_phases"] = missing_raw_phases
        if phase_reports and any(report["missing_log_correlation_ids"] or report["missing_trace_correlation_ids"] for report in phase_reports):
            result["telemetry_quality_status"] = "partial"
            result["dataset_eligible"] = False
    except (OSError, TypeError, ValueError, KeyError):
        result["telemetry_quality_status"] = "partial"
        result["dataset_eligible"] = False
    result["dataset_eligible"] = result["execution_status"] == "complete" and result["telemetry_quality_status"] == "complete" and result["dataset_eligible"]
    result["raw_artifact_sha256"] = raw_artifact_hashes(incident_dir)
    return result


def campaign_summary(campaign_id: str, plan: list[dict[str, Any]], records: list[dict[str, Any]], interrupted: bool = False) -> dict[str, Any]:
    statuses = {status: sum(item.get("status") == status for item in records) for status in ("complete", "failed", "interrupted", "running")}
    return {
        "schema_version": "1.7.2",
        "campaign_id": campaign_id,
        "design": {"target_services": len(TARGET_SERVICES), "fault_types": len(FAULT_TYPES), "repetitions_per_stratum": REPETITIONS, "incident_count": len(plan)},
        "status": "interrupted" if interrupted else ("complete" if len(records) == len(plan) and statuses["failed"] == 0 else "in_progress"),
        "telemetry_quality_status_counts": {
            value: sum(item.get("telemetry_quality_status") == value for item in records)
            for value in ("complete", "partial")
        },
        "dataset_eligible_incidents": sum(bool(item.get("dataset_eligible")) for item in records),
        "dataset_status": "eligible" if len(records) == len(plan) and all(item.get("dataset_eligible") for item in records) else "ineligible",
        "workload_rate_allocation": rate_allocation_audit(plan),
        "incident_status_counts": statuses,
        "verified_fault_activations": sum(bool(item.get("audit", {}).get("fault_activation_verified")) for item in records),
        "verified_fault_cleanups": sum(bool(item.get("audit", {}).get("fault_cleanup_verified")) for item in records),
        "records": records,
        "pilot_excluded": True,
    }


def execute_campaign(args: Any, collect_incident: Callable[[Any, Path], dict[str, Any]]) -> int:
    campaign_id = args.campaign_id
    campaign_purpose = getattr(args, "campaign_purpose", "final")
    if campaign_id == "checkpoint-1-7" and campaign_purpose != "qualification" and not args.dry_run:
        raise ValueError("checkpoint-1-7 is qualification-only; use a fresh campaign ID for final data")
    campaign_dir = args.artifacts_dir / campaign_id
    manifest_path = campaign_dir / "campaign_manifest.json"
    split_path = campaign_dir / "experiment_split_manifest.json"
    if manifest_path.exists():
        if not args.resume and not args.dry_run:
            raise ValueError(f"campaign already exists; use --resume: {campaign_dir}")
        manifest = _read_json(manifest_path)
        plan = manifest["plan"]
        split_manifest = _read_json(split_path) if split_path.exists() else build_split_manifest(
            campaign_id, plan, args.seed, require_balanced_rates=False
        )
    else:
        plan = build_balanced_plan(campaign_id, args.seed)
        split_manifest = build_split_manifest(campaign_id, plan, args.seed)
        manifest = {
            "schema_version": "1.7.2",
            "campaign_id": campaign_id,
            "campaign_purpose": campaign_purpose,
            "created_at_utc": utc_timestamp(),
            "seed": args.seed,
            "execution_order": [item["scenario_id"] for item in plan],
            "plan": plan,
            "workload_rate_allocation": rate_allocation_audit(plan),
            "progress": [],
        }
    for name in ("baseline_seconds", "fault_seconds", "recovery_seconds"):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be greater than zero")
    for item in plan:
        validate_fault(item["fault_type"], float(item["severity"]), float(args.fault_seconds))
    records = list(manifest.get("progress", []))
    by_id = {record["scenario_id"]: record for record in records}
    complete_ids = {
        scenario_id for scenario_id, record in by_id.items()
        if record.get("execution_status", record.get("status")) == "complete"
        and record.get("dataset_eligible", False)
    }
    pending = [item for item in plan if item["scenario_id"] not in complete_ids]
    selected = pending[: max(0, args.batch_size)]
    if args.dry_run:
        actions = [
            {
                "scenario_id": item["scenario_id"],
                "action": "retry-failed-or-interrupted" if item["scenario_id"] in by_id else "execute-unexecuted",
                "attempt_scope": "new-attempt-directory-and-run-id",
                "split": item["split"],
                "request_rate": item["request_rate"],
                "seed": item["seed"],
            }
            for item in selected
        ]
        print(json.dumps({"campaign_id": campaign_id, "pending_count": len(pending), "selected_count": len(selected), "actions": actions}, indent=2))
        for item in selected:
            print("DRY-RUN: " + " ".join(scenario_command(args, item, campaign_dir, scenario_id=item["scenario_id"], run_id="<fresh-attempt-run-id>", artifact_root=campaign_dir / "attempts" / item["scenario_id"] / "<attempt-id>")))
        return 0

    campaign_dir.mkdir(parents=True, exist_ok=True)
    recovered_promotions = recover_staged_promotions(campaign_dir, plan)
    if recovered_promotions:
        manifest["recovered_promotions"] = recovered_promotions
    preserved_temporary = preserve_temporary_manifest(campaign_dir)
    if preserved_temporary is not None:
        manifest["temporary_manifest_evidence"] = str(preserved_temporary.relative_to(campaign_dir)).replace("\\", "/")
    atomic_write_json(manifest_path, manifest)
    atomic_write_json(split_path, split_manifest)

    # Discover canonical artifacts created before progress was flushed, while
    # requiring the stricter completed-artifact hash contract.
    for item in plan:
        scenario_id = item["scenario_id"]
        incident_dir = campaign_dir / "scenarios" / scenario_id
        if scenario_id not in by_id and incident_dir.exists():
            if not completed_artifacts_verified(incident_dir):
                continue
            existing_audit = audit_incident_artifacts(incident_dir)
            by_id[scenario_id] = {
                "scenario_id": scenario_id,
                "execution_index": item["execution_index"],
                "status": "complete",
                "execution_status": "complete",
                "collection_status": existing_audit["telemetry_quality_status"],
                "telemetry_quality_status": existing_audit["telemetry_quality_status"],
                "dataset_eligible": existing_audit["dataset_eligible"],
                "audit": existing_audit,
                "resumed_from_existing_artifacts": True,
            }
    for record in by_id.values():
        if record.get("execution_status", record.get("status")) == "complete":
            incident_dir = campaign_dir / "scenarios" / record["scenario_id"]
            if not completed_artifacts_verified(incident_dir):
                raise ValueError(f"completed raw artifacts failed strict integrity verification: {incident_dir}")
    manifest["progress"] = sorted(by_id.values(), key=lambda value: next(p["execution_index"] for p in plan if p["scenario_id"] == value["scenario_id"]))
    atomic_write_json(manifest_path, manifest)

    complete_ids = {
        scenario_id for scenario_id, record in by_id.items()
        if record.get("execution_status", record.get("status")) == "complete"
        and record.get("dataset_eligible", False)
    }
    pending = [item for item in plan if item["scenario_id"] not in complete_ids]
    selected = pending[: max(0, args.batch_size)]
    consecutive_failures = 0
    max_consecutive_failures = max(1, int(getattr(args, "max_consecutive_failures", 3)))
    halted = False
    try:
        for item in selected:
            scenario_id = item["scenario_id"]
            attempt_id = new_attempt_id()
            run_id = attempt_run_id(item["run_id"], attempt_id)
            root = attempt_root(campaign_dir, scenario_id, attempt_id)
            incident_dir = root / "scenarios" / scenario_id
            old_attempt = by_id.get(scenario_id, {})
            archive_existing_scenario(campaign_dir, scenario_id)
            attempt = {
                "attempt_id": attempt_id,
                "attempt_run_id": run_id,
                "attempt_root": str(root.relative_to(campaign_dir)).replace("\\", "/"),
                "started_at_utc": utc_timestamp(),
                "status": "running",
            }
            record = dict(old_attempt)
            record.update({
                "scenario_id": scenario_id,
                "execution_index": item["execution_index"],
                "status": "running",
                "execution_status": "running",
                "attempts": list(old_attempt.get("attempts", [])) + [attempt],
                "active_attempt_id": attempt_id,
            })
            by_id[scenario_id] = record
            manifest["progress"] = sorted(by_id.values(), key=lambda value: next(p["execution_index"] for p in plan if p["scenario_id"] == value["scenario_id"]))
            atomic_write_json(manifest_path, manifest)
            try:
                subprocess.run(
                    scenario_command(args, item, campaign_dir, scenario_id=scenario_id, run_id=run_id, artifact_root=root),
                    check=True,
                )
                collection = collect_incident(args, incident_dir)
                execution_status = collection.get("execution_status", "incomplete")
                telemetry_quality_status = collection.get("telemetry_quality_status", collection.get("status", "partial"))
                audit = audit_incident_artifacts(incident_dir)
                hashes = raw_artifact_hashes(incident_dir)
                hash_path = incident_dir / "metadata" / "raw_artifact_hashes.json"
                if not hash_path.exists():
                    atomic_write_json(hash_path, hashes)
                eligible = execution_status == "complete" and telemetry_quality_status == "complete" and bool(collection.get("dataset_eligible")) and verify_raw_artifact_integrity(incident_dir)
                promoted = promote_attempt(campaign_dir, scenario_id, incident_dir, attempt_id) if eligible else False
                if eligible and not promoted and not completed_artifacts_verified(campaign_dir / "scenarios" / scenario_id):
                    raise ValueError(f"eligible attempt was not promoted: {scenario_id}")
                record.update({
                    "status": "complete" if execution_status == "complete" else "failed",
                    "execution_status": execution_status,
                    "collection_status": telemetry_quality_status,
                    "telemetry_quality_status": telemetry_quality_status,
                    "dataset_eligible": bool(eligible),
                    "audit": audit,
                })
                attempt.update({"status": "complete" if eligible else "ineligible", "ended_at_utc": utc_timestamp(), "promoted": promoted, "raw_artifact_sha256": hashes})
                if telemetry_quality_status != "complete":
                    record["collection_failure"] = "telemetry quality acceptance criteria were not met"
                consecutive_failures = 0 if eligible else consecutive_failures + 1
            except KeyboardInterrupt:
                attempt.update({"status": "interrupted", "ended_at_utc": utc_timestamp()})
                record.update({"status": "interrupted", "execution_status": "interrupted", "ended_at_utc": utc_timestamp(), "scenario_execution_failure": "keyboard interruption"})
                raise
            except Exception as exc:
                attempt.update({"status": "failed", "ended_at_utc": utc_timestamp(), "error": str(exc)})
                record.update({"status": "failed", "execution_status": "failed", "ended_at_utc": utc_timestamp(), "scenario_execution_failure": str(exc), "dataset_eligible": False})
                consecutive_failures += 1
            finally:
                if incident_dir.exists():
                    hash_path = incident_dir / "metadata" / "raw_artifact_hashes.json"
                    if not hash_path.exists():
                        atomic_write_json(hash_path, raw_artifact_hashes(incident_dir))
                atomic_write_json(root / "attempt_metadata.json", {"scenario_id": scenario_id, "attempt": attempt, "plan_seed": item["seed"], "request_rate": item["request_rate"], "split": item["split"]})
                record["attempts"] = list(record.get("attempts", []))[:-1] + [attempt]
                by_id[scenario_id] = record
                manifest["progress"] = sorted(by_id.values(), key=lambda value: next(p["execution_index"] for p in plan if p["scenario_id"] == value["scenario_id"]))
                atomic_write_json(manifest_path, manifest)
                atomic_write_json(campaign_dir / "campaign_summary.json", campaign_summary(campaign_id, plan, manifest["progress"]))
            if consecutive_failures >= max_consecutive_failures:
                manifest["recovery_halted"] = f"{consecutive_failures} consecutive attempt failures"
                atomic_write_json(manifest_path, manifest)
                halted = True
                break
    except KeyboardInterrupt:
        manifest["progress"] = sorted(by_id.values(), key=lambda value: next(p["execution_index"] for p in plan if p["scenario_id"] == value["scenario_id"]))
        atomic_write_json(manifest_path, manifest)
        atomic_write_json(campaign_dir / "campaign_summary.json", campaign_summary(campaign_id, plan, manifest["progress"], interrupted=True))
        print("Campaign interrupted safely; attempt artifacts were preserved.", file=sys.stderr)
        return 130
    atomic_write_json(campaign_dir / "campaign_summary.json", campaign_summary(campaign_id, plan, manifest["progress"]))
    print(f"balanced campaign progress: {campaign_dir}")
    return 2 if halted else 0
