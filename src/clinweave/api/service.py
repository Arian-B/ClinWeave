"""Bounded incident-analysis orchestration for the ClinWeave API."""

from __future__ import annotations

import json
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from ..ml.evaluation import HORIZONS_SECONDS
from ..ml.model_registry import repository_root
from ..ml.normalization import NormalizationStats
from ..rca import LiveRCAConfig, LiveRCAService, LiveTelemetryCollector, OperationalRCAEngine, SUPPORTED_MODEL_IDS
from ..rca.impact import assess_live_result
from ..recovery import build_recovery_plan
from .schemas import IncidentSubmission


class IncidentAnalysisError(ValueError):
    """Raised when an analysis job cannot satisfy the API contract."""


@dataclass
class _Job:
    job_id: str
    request: dict[str, Any]
    state: str = "queued"
    submitted_at_utc: str = ""
    started_at_utc: str | None = None
    completed_at_utc: str | None = None
    report_path: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None


class IncidentAnalysisService:
    """Run telemetry-to-recovery analysis without executing remediation."""

    REPORT_SCHEMA_VERSION = "5.1-1"
    REPLAY_CATALOG = {
        "live-rca-87ed5e84": "artifacts/live_rca_smoke/results/live-rca-87ed5e84.json",
    }

    def __init__(
        self,
        *,
        repo_root: Path | None = None,
        report_dir: Path | None = None,
        live_service_factory: Callable[[str], LiveRCAService] | None = None,
        replay_catalog: Mapping[str, str] | None = None,
        max_workers: int = 2,
        max_queue: int = 8,
    ) -> None:
        if max_workers < 1 or max_queue < 0:
            raise IncidentAnalysisError("background worker and queue limits are invalid")
        self.repo_root = (repo_root or repository_root()).resolve()
        configured_report_dir = report_dir or Path(os.environ.get("CLINWEAVE_REPORT_DIR", "artifacts/incident_reports"))
        self.report_dir = (configured_report_dir if configured_report_dir.is_absolute() else self.repo_root / configured_report_dir).resolve()
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self._live_service_factory = live_service_factory
        self._replay_catalog = dict(replay_catalog or self.REPLAY_CATALOG)
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="clinweave-analysis")
        self._capacity = threading.BoundedSemaphore(max_workers + max_queue)
        self._lock = threading.RLock()
        self._jobs: dict[str, _Job] = {}
        self._live_services: dict[str, LiveRCAService] = {}

    @property
    def supported_models(self) -> tuple[str, ...]:
        return tuple(SUPPORTED_MODEL_IDS)

    @property
    def replay_ids(self) -> tuple[str, ...]:
        """Return catalog keys, never filesystem paths, exposed by the API."""

        return tuple(sorted(self._replay_catalog))

    def readiness(self) -> dict[str, Any]:
        replay_available = {
            key: self._resolve_replay(key).is_file()
            for key in self._replay_catalog
        }
        with self._lock:
            active = sum(job.state in {"queued", "running"} for job in self._jobs.values())
        return {
            "status": "ready" if self.report_dir.is_dir() else "not_ready",
            "report_directory": "incident_reports",
            "active_jobs": active,
            "supported_models": list(self.supported_models),
            "supported_horizons": list(HORIZONS_SECONDS),
            "replays": replay_available,
            "recovery_execution_enabled": False,
        }

    def submit(self, request: IncidentSubmission) -> _Job:
        if not self._capacity.acquire(blocking=False):
            raise IncidentAnalysisError("analysis queue is full")
        now = datetime.now(timezone.utc).isoformat()
        job_id = f"{request.incident_id}-{uuid.uuid4().hex[:12]}"
        job = _Job(job_id=job_id, request=request.model_dump(mode="json"), submitted_at_utc=now)
        job.report_path = str(self.report_dir / f"{job_id}.json")
        with self._lock:
            self._jobs[job_id] = job
        try:
            self._executor.submit(self._run, job_id)
        except Exception:
            with self._lock:
                self._jobs.pop(job_id, None)
            self._capacity.release()
            raise
        return self._snapshot(job)

    def get_status(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return self._status_payload(job) if job else None

    def get_result(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.state not in {"completed", "partial"}:
                return None
            return job.result

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _snapshot(self, job: _Job) -> _Job:
        return _Job(**job.__dict__)

    def _status_payload(self, job: _Job | None) -> dict[str, Any]:
        if job is None:
            raise KeyError("unknown job")
        return {
            "schema_version": self.REPORT_SCHEMA_VERSION,
            "job_id": job.job_id,
            "incident_id": job.request["incident_id"],
            "state": job.state,
            "mode": job.request["mode"],
            "model_id": job.request["model_id"],
            "horizon_seconds": job.request["horizon_seconds"],
            "submitted_at_utc": job.submitted_at_utc,
            "started_at_utc": job.started_at_utc,
            "completed_at_utc": job.completed_at_utc,
            "report_available": job.state in {"completed", "partial"},
            "report_path": "incident_reports/" + Path(job.report_path).name if job.report_path else None,
            "error": job.error,
        }

    def _run(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.state = "running"
            job.started_at_utc = datetime.now(timezone.utc).isoformat()
            request = dict(job.request)
        try:
            result = self._analyze(request)
            state = "partial" if result["rca"]["telemetry_coverage"]["quality_status"] != "complete" else "completed"
            result["status"] = state
            result["job_id"] = job_id
            self._write_report(job_id, result)
            with self._lock:
                job.state = state
                job.result = result
                job.completed_at_utc = datetime.now(timezone.utc).isoformat()
        except Exception as exc:
            failure = {
                "schema_version": self.REPORT_SCHEMA_VERSION,
                "job_id": job_id,
                "incident_id": request.get("incident_id"),
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "input": request,
            }
            self._write_report(job_id, failure)
            with self._lock:
                job.state = "failed"
                job.error = failure["error"]
                job.completed_at_utc = datetime.now(timezone.utc).isoformat()
        finally:
            self._capacity.release()

    def _analyze(self, request: Mapping[str, Any]) -> dict[str, Any]:
        if request["mode"] == "replay":
            rca_payload, explanation, graphs, source, rca_source = self._replay(request)
        else:
            live_service = self._get_live_service(str(request["model_id"]))
            live_result = live_service.infer(
                incident_id=str(request["incident_id"]),
                incident_trigger_utc=str(request["trigger_utc"]),
                horizon_seconds=int(request["horizon_seconds"]),
                explain=bool(request.get("explain", True)),
            )
            rca_payload = live_result.inference_result.to_dict()
            explanation = live_result.explanation.to_dict() if live_result.explanation else None
            graphs = list(live_result.graph_snapshots)
            rca_source = live_result.to_dict()
            source = {"kind": "live", "collection": rca_source.get("live_collection", {}).get("quality", {})}
        # Impact and recovery need the complete saved/live evidence envelope:
        # collection boundaries, correlated workflow outcomes and observed
        # dependency edges.  The nested inference result remains the only RCA
        # model output consumed for ranking.
        impact_input = dict(rca_source)
        if request["mode"] == "replay":
            impact_input["inference_result"] = rca_payload
        impact = assess_live_result(impact_input)
        plan = build_recovery_plan(impact_input, impact.to_dict())
        return {
            "schema_version": self.REPORT_SCHEMA_VERSION,
            "job_id": None,
            "incident_id": request["incident_id"],
            "mode": request["mode"],
            "input": dict(request),
            "rca": rca_payload,
            "graphs": graphs,
            "graph_window_audit": rca_source.get("graph_window_audit", {}),
            "explanation": explanation,
            "impact": impact.to_dict(),
            "recovery": plan.to_dict(),
            "provenance": {
                "analysis_source": source,
                "research_artifacts_modified": False,
                "held_out_data_accessed": False,
                "recovery_actions_executed": False,
            },
        }

    def _write_report(self, job_id: str, payload: dict[str, Any]) -> None:
        payload = dict(payload)
        payload["job_id"] = job_id
        path = self.report_dir / f"{job_id}.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(path)
        with self._lock:
            self._jobs[job_id].report_path = str(path)

    def _get_live_service(self, model_id: str) -> LiveRCAService:
        if model_id not in self.supported_models:
            raise IncidentAnalysisError("unsupported model")
        with self._lock:
            existing = self._live_services.get(model_id)
            if existing is not None:
                return existing
        if self._live_service_factory is not None:
            service = self._live_service_factory(model_id)
        else:
            normalizer = NormalizationStats.load(self.repo_root / "artifacts/ml_datasets/clinweave-final-001-2-1E/normalization/training_baseline_stats.json")
            engine = OperationalRCAEngine.from_registry(
                self.repo_root / "artifacts/model_registry/checkpoint-2-5C-successor",
                model_id=model_id,
                repo_root=self.repo_root,
            )
            service = LiveRCAService(engine, normalizer, LiveTelemetryCollector(LiveRCAConfig()))
        with self._lock:
            self._live_services[model_id] = service
        return service

    def _resolve_replay(self, replay_id: str) -> Path:
        relative = self._replay_catalog.get(replay_id)
        if relative is None:
            raise IncidentAnalysisError("unknown replay incident")
        relative_path = Path(relative)
        if relative_path.is_absolute():
            raise IncidentAnalysisError("replay source must be repository-relative")
        path = (self.repo_root / relative_path).resolve()
        if self.repo_root not in path.parents:
            raise IncidentAnalysisError("replay source is outside the repository")
        return path

    def _replay(
        self,
        request: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any] | None, list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        source = self._resolve_replay(str(request["replay_id"]))
        if not source.is_file():
            raise IncidentAnalysisError("allowlisted replay artifact is unavailable")
        payload = json.loads(source.read_text(encoding="utf-8"))
        rca = payload.get("inference_result")
        if not isinstance(rca, dict):
            raise IncidentAnalysisError("replay artifact lacks an RCA result")
        if rca.get("model_id") != request["model_id"]:
            raise IncidentAnalysisError("replay model does not match the requested model")
        return (
            rca,
            payload.get("explanation"),
            list(payload.get("graph_snapshots", [])),
            {
                "kind": "replay",
                "replay_id": request["replay_id"],
                "source": str(source.relative_to(self.repo_root)).replace("\\", "/"),
            },
            payload,
        )
