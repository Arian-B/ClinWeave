"""Synthetic records store service; intentionally stateless and deterministic."""

from fastapi import Request

from .common.contracts import ServiceRecordResponse
from .common.helpers import correlation_id, deterministic_id
from .common.runtime import create_service_app

app = create_service_app("records-store")


async def _store(record_type: str, request: Request, payload: dict) -> ServiceRecordResponse:
    patient_id = payload["patient_id"]
    record_id = deterministic_id(record_type.upper(), patient_id, *[str(payload[key]) for key in sorted(payload) if key != "patient_id"])
    return ServiceRecordResponse(record_id=record_id, patient_id=patient_id, record_type=record_type)


@app.post("/internal/records/patients", response_model=ServiceRecordResponse)
async def store_patient(request: Request, payload: dict) -> ServiceRecordResponse:
    return await _store("patient", request, payload)


@app.post("/internal/records/laboratory", response_model=ServiceRecordResponse)
async def store_laboratory(request: Request, payload: dict) -> ServiceRecordResponse:
    return await _store("laboratory", request, payload)


@app.post("/internal/records/pharmacy", response_model=ServiceRecordResponse)
async def store_pharmacy(request: Request, payload: dict) -> ServiceRecordResponse:
    return await _store("pharmacy", request, payload)


@app.post("/internal/records/billing", response_model=ServiceRecordResponse)
async def store_billing(request: Request, payload: dict) -> ServiceRecordResponse:
    return await _store("billing", request, payload)
