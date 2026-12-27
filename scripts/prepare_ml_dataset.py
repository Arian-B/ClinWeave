"""Prepare the final causal ML dataset without changing source artifacts.

This command is intentionally dependency-free.  It performs the final campaign
integrity gate, builds causal samples from graph snapshots, fits normalization
once on training baselines, and writes model arrays and labels to separate
files.  It refuses to replace an existing output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import errno
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from clinweave.ml.contracts import SupervisedLabel
from clinweave.ml.encoding import EncodedGraph, EncodedTemporalSequence, encode_sample
from clinweave.ml.graph_loader import load_graph_snapshot
from clinweave.ml.inventory import INVENTORY_VERSION, SERVICE_INDEX, SERVICES
from clinweave.ml.leakage_audit import audit_samples
from clinweave.ml.normalization import NormalizationStats, fit_training_baseline_normalizer
from clinweave.ml.samples import CausalRCASample, SampleBuildReport, build_causal_samples
from clinweave.ml.split_loader import load_split_manifest
from scripts.audit_ml_dataset import audit_campaign


PREPARATION_SCHEMA_VERSION = "2.1E-1"
GRAPH_SCHEMA_VERSION = "1.7.3"
HORIZONS_SECONDS = (20, 40, 60)
EXPECTED_SAMPLE_COUNTS = {"train": 189, "validation": 63, "test": 63}
PROMOTION_RETRY_ATTEMPTS = 5
PROMOTION_RETRY_DELAY_SECONDS = 0.25


class PreparationError(ValueError):
    """Raised when the source campaign cannot safely produce ML data."""


class PromotionError(PreparationError):
    """Raised when a completed staging tree cannot be promoted safely."""


def _read(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreparationError(f"cannot read JSON object: {path}") from exc
    if not isinstance(payload, dict):
        raise PreparationError(f"JSON object required: {path}")
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _iso(value: datetime) -> str:
    return value.isoformat()


def _load_snapshot_set(graph_scenario: Path, feature_schema: dict[str, object]) -> list[Any]:
    snapshot_dir = graph_scenario / "snapshots"
    paths = sorted(snapshot_dir.glob("*.json"))
    if not paths:
        raise PreparationError(f"no graph snapshots found: {snapshot_dir}")
    snapshots = [load_graph_snapshot(path, feature_schema=feature_schema) for path in paths]
    snapshots.sort(key=lambda item: (item.timestamps.window_start_utc, item.snapshot_id))
    return snapshots


def _load_labels(graph_scenario: Path) -> dict[str, SupervisedLabel]:
    payload = _read(graph_scenario / "labels" / "supervised_labels.json")
    records = payload.get("labels")
    if not isinstance(records, list):
        raise PreparationError(f"labels must be an array: {graph_scenario}")
    labels: dict[str, SupervisedLabel] = {}
    for record in records:
        if not isinstance(record, dict):
            raise PreparationError(f"malformed supervised label: {graph_scenario}")
        snapshot_id = record.get("snapshot_id")
        target_service = record.get("target_service")
        if not isinstance(snapshot_id, str) or target_service not in SERVICE_INDEX:
            raise PreparationError(f"invalid supervised label: {graph_scenario}")
        if snapshot_id in labels:
            raise PreparationError(f"duplicate supervised label: {snapshot_id}")
        labels[snapshot_id] = SupervisedLabel(
            snapshot_id=snapshot_id,
            target_service=str(target_service),
            target_service_index=SERVICE_INDEX[str(target_service)],
            fault_active=record.get("fault_active"),
            fault_type=record.get("fault_type"),
            severity=record.get("severity"),
        )
    return labels


def _incident_trigger(graph_scenario: Path) -> datetime:
    manifest = _read(graph_scenario / "dataset_manifest.json")
    phases = manifest.get("graph_window_audit", {}).get("phases", [])
    for phase in phases:
        if isinstance(phase, dict) and phase.get("phase") == "fault-active":
            value = phase.get("start_utc")
            if not isinstance(value, str):
                break
            try:
                trigger = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError as exc:
                raise PreparationError(f"invalid fault-active boundary: {graph_scenario}") from exc
            if trigger.tzinfo is None:
                raise PreparationError(f"fault-active boundary must be timezone-aware: {graph_scenario}")
            return trigger
    raise PreparationError(f"fault-active analytical trigger is missing: {graph_scenario}")


def _build_incident_samples(
    graph_scenario: Path,
    incident_id: str,
    split_manifest: Any,
    feature_schema: dict[str, object],
) -> SampleBuildReport:
    snapshots = _load_snapshot_set(graph_scenario, feature_schema)
    trigger = _incident_trigger(graph_scenario)
    labels = _load_labels(graph_scenario)
    labels_by_horizon: dict[int, SupervisedLabel] = {}
    for horizon in HORIZONS_SECONDS:
        cutoff = trigger + timedelta(seconds=horizon)
        eligible = [
            snapshot
            for snapshot in snapshots
            if snapshot.timestamps.window_start_utc >= trigger
            and snapshot.timestamps.window_end_utc <= cutoff
        ]
        if eligible:
            label = labels.get(eligible[-1].snapshot_id)
            if label is None:
                raise PreparationError(f"missing label for {incident_id} horizon {horizon}")
            labels_by_horizon[horizon] = label
    report = build_causal_samples(
        snapshots,
        incident_id=incident_id,
        incident_trigger_utc=trigger,
        split_manifest=split_manifest,
        horizons_seconds=HORIZONS_SECONDS,
        labels_by_horizon=labels_by_horizon,
    )
    if report.samples:
        for sample in report.samples:
            if sample.label is None:
                raise PreparationError(f"missing label for {incident_id} horizon {sample.metadata.horizon_seconds}")
    return report


def _encoded_graph_payload(graph: EncodedGraph) -> dict[str, object]:
    return {
        "node_values": [list(row) for row in graph.node_values],
        "node_masks": [list(row) for row in graph.node_masks],
        "node_features": [list(row) for row in graph.node_features],
        "observed_node_mask": list(graph.observed_node_mask),
        "edge_index": [list(graph.edge_index[0]), list(graph.edge_index[1])],
        "edge_values": [list(row) for row in graph.edge_values],
        "edge_masks": [list(row) for row in graph.edge_masks],
        "edge_features": [list(row) for row in graph.edge_features],
        "timestamps": {
            "window_start_utc": _iso(graph.timestamps.window_start_utc),
            "window_end_utc": _iso(graph.timestamps.window_end_utc),
            "analysis_cutoff_utc": _iso(graph.timestamps.analysis_cutoff_utc),
        },
    }


def _encoded_sequence_payload(sequence: EncodedTemporalSequence) -> dict[str, object]:
    return {
        "schema_version": PREPARATION_SCHEMA_VERSION,
        "steps": [_encoded_graph_payload(step) for step in sequence.steps],
        "feature_contract": {
            "node_values": [7, 30],
            "node_masks": [7, 30],
            "node_features": [7, 60],
            "observed_node_mask": [7],
            "edge_index": [2, "E_t"],
            "edge_values": ["E_t", 3],
            "edge_masks": ["E_t", 3],
            "edge_features": ["E_t", 6],
        },
    }


def _sample_id(sample: CausalRCASample) -> str:
    return f"{sample.metadata.incident_id}-h{sample.metadata.horizon_seconds:02d}s"


def _metadata_payload(sample: CausalRCASample) -> dict[str, object]:
    return {
        "sample_id": _sample_id(sample),
        "incident_id": sample.metadata.incident_id,
        "split": sample.metadata.split,
        "incident_trigger_utc": _iso(sample.metadata.incident_trigger_utc),
        "cutoff_utc": _iso(sample.metadata.cutoff_utc),
        "horizon_seconds": sample.metadata.horizon_seconds,
        "baseline_snapshot_ids": list(sample.metadata.baseline_snapshot_ids),
        "incident_snapshot_ids": list(sample.metadata.incident_snapshot_ids),
    }


def _label_payload(sample: CausalRCASample) -> dict[str, object]:
    if sample.label is None:
        raise PreparationError(f"sample has no supervised label: {_sample_id(sample)}")
    return {
        "sample_id": _sample_id(sample),
        "snapshot_id": sample.label.snapshot_id,
        "target_service": sample.label.target_service,
        "target_service_index": sample.label.target_service_index,
        "fault_active": sample.label.fault_active,
        "fault_type": sample.label.fault_type,
        "severity": sample.label.severity,
    }


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _validate_completed_staging(
    staging: Path,
    *,
    expected_counts: dict[str, int] = EXPECTED_SAMPLE_COUNTS,
) -> dict[str, Any]:
    """Validate only the serialized staging tree; never inspect feature values."""

    if not staging.is_dir():
        raise PromotionError(f"staging directory does not exist: {staging}")
    manifest_path = staging / "dataset_manifest.json"
    quality_path = staging / "quality_report.json"
    normalization_path = staging / "normalization" / "training_baseline_stats.json"
    try:
        manifest = _read(manifest_path)
        quality = _read(quality_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise PromotionError(f"staging metadata is incomplete: {staging}") from exc
    if quality.get("passed") is not True or quality.get("integrity_audit_passed") is not True:
        raise PromotionError(f"staging quality report is not complete: {staging}")
    if manifest.get("sample_counts") != expected_counts or quality.get("counts") != expected_counts:
        raise PromotionError(f"staging sample counts are incomplete: {staging}")
    if not normalization_path.is_file():
        raise PromotionError(f"staging normalization statistics are missing: {staging}")
    for split, count in expected_counts.items():
        sample_count = len(list((staging / split / "samples").glob("*.json")))
        metadata_count = len(list((staging / split / "metadata").glob("*.json")))
        label_count = len(list((staging / "labels" / split).glob("*.json")))
        if (sample_count, metadata_count, label_count) != (count, count, count):
            raise PromotionError(f"staging {split} files are incomplete: {staging}")
    return manifest


def _transient_promotion_error(exc: OSError) -> bool:
    """Recognize Windows sharing/access locks and equivalent POSIX lock errors."""

    winerror = getattr(exc, "winerror", None)
    return winerror in {5, 32, 33} or exc.errno in {5, errno.EACCES, errno.EBUSY, errno.EPERM}


def promote_staging(
    staging: Path | str,
    output: Path | str,
    *,
    retry_attempts: int = PROMOTION_RETRY_ATTEMPTS,
    retry_delay_seconds: float = PROMOTION_RETRY_DELAY_SECONDS,
    sleep: Any = time.sleep,
) -> dict[str, Any]:
    """Promote a complete staging tree without replacing an existing output.

    ``Path.rename`` is deliberately used instead of ``Path.replace``. On
    Windows this makes an existing destination an explicit failure rather than
    an overwrite attempt. Transient antivirus/indexer or briefly open-handle
    locks receive bounded retries; a failed promotion leaves staging intact.
    """

    staging_path = Path(staging)
    output_path = Path(output)
    if retry_attempts < 1 or retry_delay_seconds < 0:
        raise ValueError("promotion retry settings must be non-negative and attempts must be positive")
    manifest = _validate_completed_staging(staging_path)
    if output_path.exists():
        raise PromotionError(f"refusing to overwrite existing ML dataset: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    delay = retry_delay_seconds
    last_error: OSError | None = None
    for attempt in range(retry_attempts):
        if output_path.exists():
            raise PromotionError(f"destination appeared during promotion; staging preserved: {output_path}")
        try:
            staging_path.rename(output_path)
            return manifest
        except OSError as exc:
            last_error = exc
            if not _transient_promotion_error(exc) or attempt == retry_attempts - 1:
                raise PromotionError(
                    f"could not promote completed staging after {attempt + 1} attempt(s); "
                    f"staging preserved: {staging_path}"
                ) from exc
            sleep(delay)
            delay *= 2
    raise PromotionError(f"could not promote staging: {staging_path}") from last_error


def finalize_staging(
    campaign_dir: Path | str,
    output_dir: Path | str,
    staging_dir: Path | str | None = None,
    *,
    graph_dir: Path | str | None = None,
    retry_attempts: int = PROMOTION_RETRY_ATTEMPTS,
    retry_delay_seconds: float = PROMOTION_RETRY_DELAY_SECONDS,
    sleep: Any = time.sleep,
) -> dict[str, Any]:
    """Verify and promote an already complete staging tree without recomputing.

    Source manifest hashes recorded in the staging provenance must still match;
    this protects against finalizing a tree against a changed campaign plan.
    """

    campaign = Path(campaign_dir)
    output = Path(output_dir)
    staging = Path(staging_dir) if staging_dir is not None else output.with_name(output.name + ".tmp")
    manifest = _validate_completed_staging(staging)
    provenance = manifest.get("provenance", {})
    if not isinstance(provenance, dict):
        raise PromotionError("staging provenance is missing")
    graph_root = Path(graph_dir) if graph_dir is not None else campaign / "graph_dataset_1_7_3"
    source_checks = (
        (campaign / "campaign_manifest.json", "campaign_manifest_sha256"),
        (campaign / "experiment_split_manifest.json", "split_manifest_sha256"),
        (graph_root / "feature_schema.json", "graph_feature_schema_sha256"),
    )
    for source, provenance_key in source_checks:
        if not source.is_file() or provenance.get(provenance_key) != _sha256(source):
            raise PromotionError(f"staging provenance no longer matches source: {source}")
    return promote_staging(
        staging,
        output,
        retry_attempts=retry_attempts,
        retry_delay_seconds=retry_delay_seconds,
        sleep=sleep,
    )


def _quality_failure_report(
    audit: dict[str, Any], failures: list[dict[str, object]], counts: dict[str, int]
) -> dict[str, object]:
    return {
        "schema_version": PREPARATION_SCHEMA_VERSION,
        "passed": False,
        "integrity_audit_passed": bool(audit.get("passed")),
        "counts": counts,
        "failures": failures,
    }


def prepare_ml_dataset(
    campaign_dir: Path | str,
    output_dir: Path | str,
    graph_dir: Path | str | None = None,
    *,
    expected_counts: dict[str, int] = EXPECTED_SAMPLE_COUNTS,
) -> dict[str, object]:
    """Prepare one immutable ML dataset output, or raise without touching source data."""

    campaign = Path(campaign_dir)
    graph_root = Path(graph_dir) if graph_dir is not None else campaign / "graph_dataset_1_7_3"
    output = Path(output_dir)
    if output.exists():
        raise PreparationError(f"refusing to overwrite existing ML dataset: {output}")
    staging = output.with_name(output.name + ".tmp")
    if staging.exists():
        raise PreparationError(f"staging output already exists; recover or remove it explicitly: {staging}")

    audit = audit_campaign(campaign, graph_root)
    if not audit.get("passed"):
        raise PreparationError("final campaign integrity audit failed; no ML dataset was written")
    manifest_path = campaign / "campaign_manifest.json"
    split_path = campaign / "experiment_split_manifest.json"
    split_manifest = load_split_manifest(split_path, manifest_path)
    feature_schema = _read(graph_root / "feature_schema.json")
    plan = _read(manifest_path).get("plan", [])
    if not isinstance(plan, list) or len(plan) != 105:
        raise PreparationError("final campaign plan does not contain exactly 105 incidents")

    all_samples: list[CausalRCASample] = []
    failures: list[dict[str, object]] = []
    for item in sorted(plan, key=lambda record: (int(record.get("execution_index", 0)), str(record.get("scenario_id")))):
        incident_id = item.get("scenario_id") if isinstance(item, dict) else None
        if not isinstance(incident_id, str):
            failures.append({"code": "invalid_plan_record", "incident_id": str(incident_id)})
            continue
        try:
            report = _build_incident_samples(
                graph_root / "scenarios" / incident_id,
                incident_id,
                split_manifest,
                feature_schema,
            )
            failures.extend(
                {"code": failure.code, "incident_id": incident_id, "horizon_seconds": failure.horizon_seconds, "message": failure.message}
                for failure in report.failures
            )
            all_samples.extend(report.samples)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failures.append({"code": "incident_preparation_error", "incident_id": incident_id, "message": str(exc)})

    counts = {split: sum(sample.metadata.split == split for sample in all_samples) for split in ("train", "validation", "test")}
    if failures or counts != expected_counts:
        quality = _quality_failure_report(audit, failures, counts)
        raise PreparationError(json.dumps(quality, sort_keys=True))
    leakage = audit_samples(tuple(all_samples), split_manifest)
    if not leakage.passed:
        quality = _quality_failure_report(
            audit,
            [{"code": issue.code, "message": issue.message} for issue in leakage.issues],
            counts,
        )
        raise PreparationError(json.dumps(quality, sort_keys=True))

    by_split = {
        split: tuple(sample for sample in all_samples if sample.metadata.split == split)
        for split in ("train", "validation", "test")
    }
    normalizer = fit_training_baseline_normalizer(by_split["train"], split_manifest)
    staging.mkdir(parents=True)
    try:
        normalization_path = staging / "normalization" / "training_baseline_stats.json"
        normalization_path.parent.mkdir(parents=True, exist_ok=True)
        normalizer.save(normalization_path)
        frozen_normalizer = NormalizationStats.load(normalization_path)
        for split in ("train", "validation", "test"):
            for sample in sorted(by_split[split], key=_sample_id):
                encoded = encode_sample(sample, frozen_normalizer)
                sample_id = _sample_id(sample)
                _write_json(staging / split / "samples" / f"{sample_id}.json", _encoded_sequence_payload(encoded))
                _write_json(staging / split / "metadata" / f"{sample_id}.json", _metadata_payload(sample))
                _write_json(staging / "labels" / split / f"{sample_id}.json", _label_payload(sample))

        manifest_payload = {
            "schema_version": PREPARATION_SCHEMA_VERSION,
            "campaign_id": split_manifest.campaign_id,
            "campaign_purpose": split_manifest.campaign_purpose,
            "graph_schema_version": GRAPH_SCHEMA_VERSION,
            "inventory_version": INVENTORY_VERSION,
            "services": list(SERVICES),
            "horizons_seconds": list(HORIZONS_SECONDS),
            "sample_counts": counts,
            "total_samples": sum(counts.values()),
            "incident_counts": split_manifest.counts,
            "feature_contract": {
                "node_values": [7, 30],
                "node_masks": [7, 30],
                "node_features": [7, 60],
                "observed_node_mask": [7],
                "edge_index": [2, "E_t"],
                "edge_values": ["E_t", 3],
                "edge_masks": ["E_t", 3],
                "edge_features": ["E_t", 6],
                "timestamps_outside_features": True,
            },
            "labels_separate": True,
            "normalization": {
                "path": "normalization/training_baseline_stats.json",
                "fitting_scope": frozen_normalizer.fitting_scope,
                "source_incident_count": len(frozen_normalizer.source_incident_ids),
                "deduplicated_baseline_snapshot_count": frozen_normalizer.deduplicated_baseline_snapshot_count,
            },
            "provenance": {
                "campaign_manifest_sha256": _sha256(manifest_path),
                "split_manifest_sha256": _sha256(split_path),
                "graph_feature_schema_sha256": _sha256(graph_root / "feature_schema.json"),
                "source_raw_artifacts_unchanged": True,
                "qualification_and_attempts_excluded": True,
            },
        }
        _write_json(staging / "dataset_manifest.json", manifest_payload)
        _write_json(
            staging / "quality_report.json",
            {
                "schema_version": PREPARATION_SCHEMA_VERSION,
                "passed": True,
                "integrity_audit_passed": True,
                "counts": counts,
                "leakage_audit_passed": True,
                "failures": [],
            },
        )
        promote_staging(staging, output)
    except Exception:
        # Keep a failed staging tree as recoverable evidence; never touch a
        # pre-existing source or destination directory.
        raise
    return manifest_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", type=Path, default=Path("artifacts/datasets/clinweave-final-001"))
    parser.add_argument("--graph-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/ml_datasets/clinweave-final-001-2-1E"))
    parser.add_argument(
        "--finalize-staging",
        action="store_true",
        help="verify and promote an already complete .tmp tree without recomputing samples",
    )
    parser.add_argument("--staging-dir", type=Path, help="explicit completed staging directory for --finalize-staging")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.finalize_staging:
            report = finalize_staging(args.campaign_dir, args.output, args.staging_dir, graph_dir=args.graph_dir)
        else:
            if args.staging_dir is not None:
                raise PreparationError("--staging-dir requires --finalize-staging")
            report = prepare_ml_dataset(args.campaign_dir, args.output, args.graph_dir)
    except (PreparationError, OSError) as exc:
        print(f"ML preparation rejected: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
