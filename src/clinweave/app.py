"""Integrated ClinWeave FastAPI backend boundary."""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from .api.schemas import IncidentSubmission
from .api.service import IncidentAnalysisError, IncidentAnalysisService


def _cors_origins() -> list[str]:
    configured = os.environ.get("CLINWEAVE_CORS_ORIGINS", "http://127.0.0.1:3000,http://localhost:3000")
    return [item.strip() for item in configured.split(",") if item.strip()]


def create_app(analysis_service: IncidentAnalysisService | None = None) -> FastAPI:
    service = analysis_service or IncidentAnalysisService()
    application = FastAPI(
        title="ClinWeave",
        version="5.1.0",
        description="Incident-driven RCA, workflow impact and advisory recovery API for synthetic healthcare environments.",
    )
    application.state.analysis_service = service
    application.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @application.get("/health", tags=["system"])
    @application.get("/api/v1/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/api/v1/readiness", tags=["system"])
    def readiness() -> dict[str, Any]:
        return service.readiness()

    @application.get("/api/v1/models", tags=["analysis"])
    def models() -> dict[str, Any]:
        return {
            "schema_version": "5.1-1",
            "models": [
                {"model_id": model, "scores_are_probabilities": False, "operational": True}
                for model in service.supported_models
            ],
            "horizons_seconds": [20, 40, 60],
            "modes": ["live", "replay"],
            "replay_ids": list(service.replay_ids),
            "recovery_execution_enabled": False,
        }

    @application.post("/api/v1/incidents", status_code=status.HTTP_202_ACCEPTED, tags=["analysis"])
    def submit_incident(request: IncidentSubmission) -> dict[str, Any]:
        try:
            job = service.submit(request)
        except IncidentAnalysisError as exc:
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
        return service._status_payload(job)

    @application.get("/api/v1/incidents/{job_id}/status", tags=["analysis"])
    def incident_status(job_id: str) -> dict[str, Any]:
        payload = service.get_status(job_id)
        if payload is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="analysis job not found")
        return payload

    @application.get("/api/v1/incidents/{job_id}/result", tags=["analysis"])
    def incident_result(job_id: str) -> dict[str, Any]:
        payload = service.get_result(job_id)
        if payload is not None:
            return payload
        current = service.get_status(job_id)
        if current is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="analysis job not found")
        if current["state"] == "failed":
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=current["error"])
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="analysis result is not complete")

    return application


app = create_app()
