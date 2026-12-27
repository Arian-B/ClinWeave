"""Read-only integrity audit for the final ClinWeave graph campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinweave.ml.graph_loader import GraphSnapshotError, load_graph_snapshot
from clinweave.ml.inventory import INVENTORY_VERSION, SERVICES
from clinweave.ml.split_loader import SplitManifestError, load_split_manifest


EXPECTED_GRAPH_SCHEMA = "1.7.3"
EXPECTED_INCIDENTS = 105
EXPECTED_SNAPSHOTS_PER_INCIDENT = 9
EXPECTED_PHASES = ("baseline", "fault-active", "recovery")
_TRACE_ID_PATTERN = re.compile(r"^[0-9a-fA-F]{1,32}$")


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_trace_id(value: object) -> str:
    text = str(value).strip()
    return text.lower().zfill(32) if _TRACE_ID_PATTERN.fullmatch(text) else text


def _raw_artifact_hashes(incident_dir: Path) -> dict[str, str]:
    raw_root = incident_dir / "raw_telemetry"
    if not raw_root.exists():
        return {}
    return {
        str(path.relative_to(incident_dir)).replace("\\", "/"): _sha256(path)
        for path in sorted(raw_root.rglob("*.json"))
    }


def _verify_raw_artifact_integrity(incident_dir: Path) -> bool:
    hash_path = incident_dir / "metadata" / "raw_artifact_hashes.json"
    if not hash_path.exists():
        return False
    try:
        expected = _read(hash_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return expected == _raw_artifact_hashes(incident_dir)


def _issue(issues: list[dict[str, str]], code: str, location: str, message: str) -> None:
    issues.append({"code": code, "location": location, "message": message})


def _timestamps_are_ordered(snapshot_paths: list[Path], schema: dict[str, object], issues: list[dict[str, str]], scenario_id: str) -> int:
    previous_start: datetime | None = None
    previous_end: datetime | None = None
    valid = 0
    for path in snapshot_paths:
        try:
            snapshot = load_graph_snapshot(path, feature_schema=schema)
        except (GraphSnapshotError, OSError, ValueError) as exc:
            _issue(issues, "invalid_snapshot", str(path), str(exc))
            continue
        valid += 1
        timestamps = snapshot.timestamps
        if previous_start is not None and timestamps.window_start_utc < previous_start:
            _issue(issues, "snapshot_out_of_order", scenario_id, "snapshot windows are not chronological")
        if previous_end is not None and timestamps.window_start_utc < previous_end:
            _issue(issues, "snapshot_overlap", scenario_id, "snapshot windows overlap")
        if timestamps.analysis_cutoff_utc > timestamps.window_end_utc:
            _issue(issues, "future_analysis_cutoff", str(path), "analysis cutoff exceeds its snapshot window end")
        previous_start = timestamps.window_start_utc
        previous_end = timestamps.window_end_utc
    return valid


def audit_campaign(campaign_dir: Path | str, graph_dir: Path | str | None = None) -> dict[str, Any]:
    """Return aggregate integrity results without exposing feature or label values."""

    campaign = Path(campaign_dir)
    graph_root = Path(graph_dir) if graph_dir is not None else campaign / "graph_dataset_1_7_3"
    issues: list[dict[str, str]] = []
    counts: dict[str, int] = {
        "planned_incidents": 0,
        "canonical_incidents": 0,
        "eligible_incidents": 0,
        "hash_verified_incidents": 0,
        "valid_graph_snapshots": 0,
        "canonical_trace_ids": 0,
        "workflow_correlations": 0,
        "run_scopes": 0,
    }
    manifest_path = campaign / "campaign_manifest.json"
    split_path = campaign / "experiment_split_manifest.json"
    graph_schema_path = graph_root / "feature_schema.json"
    try:
        campaign_manifest = _read(manifest_path)
        plan = campaign_manifest.get("plan", [])
        campaign_id = campaign_manifest.get("campaign_id")
        if campaign_manifest.get("campaign_purpose") != "final":
            _issue(issues, "campaign_not_final", str(manifest_path), "campaign purpose is not final")
        if not isinstance(plan, list):
            raise ValueError("campaign plan must be an array")
        invalid_plan_records = [
            item for item in plan if not isinstance(item, dict) or not isinstance(item.get("scenario_id"), str) or not item.get("scenario_id")
        ]
        if invalid_plan_records:
            _issue(issues, "invalid_plan_record", str(manifest_path), "campaign plan contains an invalid scenario ID")
        plan_by_id = {
            item["scenario_id"]: item
            for item in plan
            if isinstance(item, dict) and isinstance(item.get("scenario_id"), str) and item.get("scenario_id")
        }
        counts["planned_incidents"] = len(plan_by_id)
        plan_ids = [item.get("scenario_id") for item in plan if isinstance(item, dict)]
        if len(plan_ids) != len(set(plan_ids)):
            _issue(issues, "duplicate_plan_incident", str(manifest_path), "campaign plan contains duplicate incident IDs")
        if len(plan_by_id) != EXPECTED_INCIDENTS:
            _issue(issues, "planned_incident_count", str(manifest_path), f"expected {EXPECTED_INCIDENTS} planned incidents")
        if not graph_schema_path.exists():
            _issue(issues, "missing_feature_schema", str(graph_schema_path), "graph feature schema is missing")
            graph_schema: dict[str, object] = {}
        else:
            graph_schema = _read(graph_schema_path)
            if graph_schema.get("schema_version") != EXPECTED_GRAPH_SCHEMA:
                _issue(issues, "graph_schema_version", str(graph_schema_path), "unexpected graph schema version")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        _issue(issues, "campaign_manifest_error", str(manifest_path), str(exc))
        return {"passed": False, "campaign_id": None, "counts": counts, "split_counts": {}, "issues": issues}

    try:
        split = load_split_manifest(split_path, manifest_path)
        split_counts = dict(split.counts)
    except (SplitManifestError, OSError, ValueError, json.JSONDecodeError) as exc:
        split_counts = {}
        _issue(issues, "split_manifest_error", str(split_path), str(exc))
        split = None
    if split is not None and split_counts != {"train": 63, "validation": 21, "test": 21}:
        _issue(issues, "split_counts", str(split_path), "incident split is not 63/21/21")

    raw_progress = campaign_manifest.get("progress", [])
    if not isinstance(raw_progress, list):
        _issue(issues, "progress_manifest_error", str(manifest_path), "progress must be an array")
        raw_progress = []
    progress_ids = [item.get("scenario_id") for item in raw_progress if isinstance(item, dict)]
    if len(progress_ids) != len(set(progress_ids)):
        _issue(issues, "duplicate_progress_incident", str(manifest_path), "campaign progress contains duplicate incident IDs")
    progress = {item.get("scenario_id"): item for item in raw_progress if isinstance(item, dict)}
    expected_ids = set(plan_by_id)
    canonical_root = campaign / "scenarios"
    graph_scenarios_root = graph_root / "scenarios"
    canonical_ids = {path.name for path in canonical_root.iterdir()} if canonical_root.exists() else set()
    graph_ids = {path.name for path in graph_scenarios_root.iterdir()} if graph_scenarios_root.exists() else set()
    counts["canonical_incidents"] = len(canonical_ids & expected_ids)
    unexpected_canonical = sorted(canonical_ids - expected_ids)
    if unexpected_canonical:
        _issue(issues, "unexpected_canonical_artifacts", str(canonical_root), "non-plan scenario directories are present")
    if expected_ids - canonical_ids:
        _issue(issues, "missing_canonical_incidents", str(canonical_root), "planned incident is missing from canonical scenarios")
    if graph_ids != expected_ids:
        _issue(issues, "graph_incident_set", str(graph_scenarios_root), "graph scenarios do not exactly match the final plan")

    correlation_ids: set[str] = set()
    run_scopes: set[str] = set()
    trace_ids: set[str] = set()
    for scenario_id in sorted(expected_ids):
        scenario_dir = canonical_root / scenario_id
        graph_scenario = graph_scenarios_root / scenario_id
        item = plan_by_id[scenario_id]
        record = progress.get(scenario_id, {})
        if record.get("execution_status") != "complete" or not record.get("dataset_eligible"):
            _issue(issues, "incident_not_eligible", scenario_id, "campaign progress does not mark the incident eligible")
        else:
            counts["eligible_incidents"] += 1
        if not scenario_dir.exists():
            continue
        if not _verify_raw_artifact_integrity(scenario_dir):
            _issue(issues, "raw_hash_mismatch", scenario_id, "canonical raw telemetry hash manifest does not match")
        else:
            counts["hash_verified_incidents"] += 1
        collection_metadata_path = scenario_dir / "metadata" / "collection_metadata.json"
        try:
            collection_metadata = _read(collection_metadata_path)
            if collection_metadata.get("execution_status") != "complete":
                _issue(issues, "collection_incomplete", scenario_id, "collection metadata is not complete")
            if collection_metadata.get("telemetry_quality_status") != "complete":
                _issue(issues, "telemetry_incomplete", scenario_id, "telemetry quality is not complete")
            if collection_metadata.get("dataset_eligible") is not True:
                _issue(issues, "collection_ineligible", scenario_id, "collection metadata is not dataset eligible")
            collection_phases = collection_metadata.get("phases", [])
            if not isinstance(collection_phases, list):
                collection_phases = []
                _issue(issues, "collection_phase_coverage", scenario_id, "collection phases must be an array")
            collection_phase_names = {
                phase_record.get("phase")
                for phase_record in collection_phases
                if isinstance(phase_record, dict)
            }
            if len(collection_phases) != len(EXPECTED_PHASES) or collection_phase_names != set(EXPECTED_PHASES):
                _issue(issues, "collection_phase_coverage", scenario_id, "collection metadata does not cover all phases")
            for phase_record in collection_phases:
                if not isinstance(phase_record, dict):
                    _issue(issues, "collection_phase_record", scenario_id, "collection phase record is malformed")
                    continue
                if phase_record.get("status") != "complete":
                    _issue(issues, "collection_phase_incomplete", scenario_id, "a telemetry collection phase is incomplete")
                if phase_record.get("loki_truncated") or phase_record.get("tempo_truncated"):
                    _issue(issues, "telemetry_truncated", scenario_id, "telemetry collection reports truncation")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            _issue(issues, "collection_metadata_error", scenario_id, str(exc))
        try:
            ground_truth = _read(scenario_dir / "ground_truth" / "incident_manifest.json")
            run_id = ground_truth.get("run_id")
            if not isinstance(run_id, str) or not run_id:
                _issue(issues, "missing_run_scope", scenario_id, "run scope is missing")
            elif run_id in run_scopes:
                _issue(issues, "duplicate_run_scope", scenario_id, "run scope is reused across incidents")
            else:
                run_scopes.add(run_id)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            _issue(issues, "ground_truth_error", scenario_id, str(exc))
        try:
            observations = _read(scenario_dir / "observations" / "workflow_results.json")
            phases = observations.get("phases", [])
            if not isinstance(phases, list):
                _issue(issues, "phase_coverage", scenario_id, "workflow phases must be an array")
                phases = []
            phase_names = {phase.get("phase") for phase in phases if isinstance(phase, dict)}
            if len(phases) != len(EXPECTED_PHASES) or phase_names != set(EXPECTED_PHASES) or any(
                not isinstance(phase, dict) or phase.get("status") != "complete" for phase in phases
            ):
                _issue(issues, "phase_coverage", scenario_id, "not all three phases are complete")
            for phase in phases:
                if not isinstance(phase, dict):
                    continue
                results = phase.get("results", [])
                if not isinstance(results, list):
                    _issue(issues, "workflow_observation_error", scenario_id, "phase results must be an array")
                    continue
                for result in results:
                    if not isinstance(result, dict):
                        _issue(issues, "workflow_observation_error", scenario_id, "workflow result must be an object")
                        continue
                    correlation_id = result.get("correlation_id")
                    if not correlation_id:
                        _issue(issues, "missing_correlation_id", scenario_id, "workflow result lacks a correlation ID")
                    elif correlation_id in correlation_ids:
                        _issue(issues, "duplicate_correlation_id", scenario_id, "correlation ID is reused")
                    else:
                        correlation_ids.add(str(correlation_id))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            _issue(issues, "workflow_observation_error", scenario_id, str(exc))
        try:
            ground_truth = _read(scenario_dir / "ground_truth" / "incident_manifest.json")
            execution = ground_truth.get("execution", {})
            if not isinstance(execution, dict):
                execution = {}
            activated = execution.get("fault_activated_at_utc")
            cleared = execution.get("fault_cleared_at_utc")
            if not activated or not cleared:
                _issue(issues, "fault_cleanup", scenario_id, "fault activation or cleanup timestamp is missing")
            else:
                try:
                    activated_at = datetime.fromisoformat(str(activated).replace("Z", "+00:00"))
                    cleared_at = datetime.fromisoformat(str(cleared).replace("Z", "+00:00"))
                    if activated_at.tzinfo is None or cleared_at.tzinfo is None or cleared_at <= activated_at:
                        _issue(issues, "fault_cleanup", scenario_id, "fault cleanup timestamp is not after activation")
                except ValueError:
                    _issue(issues, "fault_cleanup", scenario_id, "fault timestamps are invalid")
            progress_audit = record.get("audit", {})
            if isinstance(progress_audit, dict):
                if progress_audit.get("fault_activation_verified") is not True:
                    _issue(issues, "fault_activation", scenario_id, "fault activation was not verified")
                if progress_audit.get("fault_cleanup_verified") is not True:
                    _issue(issues, "fault_cleanup", scenario_id, "fault cleanup was not verified")
        except (OSError, ValueError, json.JSONDecodeError):
            pass
        for phase in EXPECTED_PHASES:
            for modality in ("prometheus", "tempo", "loki"):
                if not (scenario_dir / "raw_telemetry" / phase / f"{modality}.json").exists():
                    _issue(issues, "missing_raw_phase", scenario_id, f"missing {modality} telemetry for {phase}")
        snapshot_paths = sorted((graph_scenario / "snapshots").glob("*.json")) if graph_scenario.exists() else []
        if len(snapshot_paths) != EXPECTED_SNAPSHOTS_PER_INCIDENT:
            _issue(issues, "snapshot_count", scenario_id, f"expected {EXPECTED_SNAPSHOTS_PER_INCIDENT} graph snapshots")
        counts["valid_graph_snapshots"] += _timestamps_are_ordered(snapshot_paths, graph_schema, issues, scenario_id)
        dataset_manifest_path = graph_scenario / "dataset_manifest.json"
        try:
            dataset_manifest = _read(dataset_manifest_path)
            if dataset_manifest.get("schema_version") != EXPECTED_GRAPH_SCHEMA or dataset_manifest.get("snapshot_count") != EXPECTED_SNAPSHOTS_PER_INCIDENT:
                _issue(issues, "graph_manifest_quality", scenario_id, "graph dataset manifest is not complete 1.7.3 data")
            audit = dataset_manifest.get("graph_window_audit", {})
            audit_phases = audit.get("phases", []) if isinstance(audit, dict) else []
            if not isinstance(audit_phases, list):
                audit_phases = []
            full_window_count = sum(
                item.get("full_window_count", 0) for item in audit_phases if isinstance(item, dict)
            )
            phase_none_count = audit.get("phase_none_snapshot_count", 0) if isinstance(audit, dict) else None
            if phase_none_count != 0 or full_window_count != EXPECTED_SNAPSHOTS_PER_INCIDENT:
                _issue(issues, "graph_window_integrity", scenario_id, "phase-contained graph windows are invalid")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            _issue(issues, "graph_manifest_error", scenario_id, str(exc))
        for phase in EXPECTED_PHASES:
            raw_path = scenario_dir / "raw_telemetry" / phase / "tempo.json"
            if not raw_path.exists():
                continue
            try:
                payload = _read(raw_path)
                traces = payload.get("traces", [])
                if not isinstance(traces, list):
                    _issue(issues, "tempo_artifact_error", str(raw_path), "traces must be an array")
                    continue
                for trace in traces:
                    if not isinstance(trace, dict):
                        _issue(issues, "tempo_artifact_error", str(raw_path), "trace record must be an object")
                        continue
                    trace_id = trace.get("trace_id")
                    if trace_id:
                        canonical = canonical_trace_id(trace_id)
                        if canonical in trace_ids:
                            _issue(issues, "duplicate_canonical_trace_id", scenario_id, "canonical trace ID appears more than once")
                        trace_ids.add(canonical)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                _issue(issues, "tempo_artifact_error", str(raw_path), str(exc))

    counts["workflow_correlations"] = len(correlation_ids)
    counts["run_scopes"] = len(run_scopes)
    counts["canonical_trace_ids"] = len(trace_ids)
    return {
        "passed": not issues,
        "campaign_id": campaign_id,
        "graph_schema_version": EXPECTED_GRAPH_SCHEMA,
        "inventory_version": INVENTORY_VERSION,
        "service_count": len(SERVICES),
        "counts": counts,
        "split_counts": split_counts,
        "issues": issues,
        "excluded_artifact_roots": ["attempts", "pilot-001", "qualification"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", type=Path, default=Path("artifacts/datasets/clinweave-final-001"))
    parser.add_argument("--graph-dir", type=Path)
    parser.add_argument("--report", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = audit_campaign(args.campaign_dir, args.graph_dir)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
