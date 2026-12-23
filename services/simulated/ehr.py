"""Synthetic electronic health record service."""

from fastapi import Request

from .common.contracts import PatientRecord, ServiceRecordResponse
from .common.helpers import correlation_id, service_url
from .common.runtime import ServiceClient, create_service_app

app = create_service_app("ehr")
records_client = ServiceClient("ehr")


@app.post("/internal/ehr/patients", response_model=ServiceRecordResponse)
async def register_patient(request: Request, payload: PatientRecord) -> ServiceRecordResponse:
    result = await records_client.post(
        "records-store",
        f"{service_url('records_store', 'records-store')}/internal/records/patients",
        payload.model_dump(),
        correlation_id(request),
    )
    return ServiceRecordResponse.model_validate(result)


@app.post("/internal/ehr/lab-context")
async def lab_context(request: Request, payload: dict) -> dict[str, str]:
    return {"patient_id": payload["patient_id"], "context": "synthetic-lab-context"}


@app.post("/internal/ehr/pharmacy-context")
async def pharmacy_context(request: Request, payload: dict) -> dict[str, str]:
    return {"patient_id": payload["patient_id"], "context": "synthetic-pharmacy-context"}
