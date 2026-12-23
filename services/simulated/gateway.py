"""Gateway orchestration for the four synthetic workflows."""

from fastapi import Request

from .common.contracts import (
    AuthResponse,
    BillingRequest,
    LaboratoryRequest,
    PatientRecord,
    PatientRegistrationRequest,
    PharmacyRequest,
    WorkflowResponse,
)
from .common.helpers import correlation_id, service_url
from .common.runtime import ServiceClient, create_service_app

app = create_service_app("gateway")
client = ServiceClient("gateway")


async def authorize(request: Request, patient_id: str) -> AuthResponse:
    result = await client.post(
        "auth",
        f"{service_url('auth', 'auth')}/internal/auth/authorize",
        {"subject": patient_id},
        correlation_id(request),
    )
    return AuthResponse.model_validate(result)


def workflow_response(
    workflow: str,
    patient_id: str,
    record_ids: list[str],
    request: Request,
) -> WorkflowResponse:
    return WorkflowResponse(
        workflow=workflow,
        patient_id=patient_id,
        status="accepted",
        record_ids=record_ids,
        correlation_id=correlation_id(request),
    )


@app.post("/workflows/patient-registration", response_model=WorkflowResponse)
async def patient_registration(request: Request, payload: PatientRegistrationRequest) -> WorkflowResponse:
    await authorize(request, payload.patient_id)
    result = await client.post(
        "ehr",
        f"{service_url('ehr', 'ehr')}/internal/ehr/patients",
        PatientRecord(patient_id=payload.patient_id, display_name=payload.display_name).model_dump(),
        correlation_id(request),
    )
    return workflow_response("patient-registration", payload.patient_id, [result["record_id"]], request)


@app.post("/workflows/laboratory-request", response_model=WorkflowResponse)
async def laboratory_request(request: Request, payload: LaboratoryRequest) -> WorkflowResponse:
    await authorize(request, payload.patient_id)
    result = await client.post(
        "lab",
        f"{service_url('lab', 'lab')}/internal/lab/requests",
        payload.model_dump(),
        correlation_id(request),
    )
    return workflow_response("laboratory-request", payload.patient_id, [result["record_id"]], request)


@app.post("/workflows/pharmacy-request", response_model=WorkflowResponse)
async def pharmacy_request(request: Request, payload: PharmacyRequest) -> WorkflowResponse:
    await authorize(request, payload.patient_id)
    result = await client.post(
        "pharmacy",
        f"{service_url('pharmacy', 'pharmacy')}/internal/pharmacy/requests",
        payload.model_dump(),
        correlation_id(request),
    )
    return workflow_response("pharmacy-request", payload.patient_id, [result["record_id"]], request)


@app.post("/workflows/billing", response_model=WorkflowResponse)
async def billing(request: Request, payload: BillingRequest) -> WorkflowResponse:
    await authorize(request, payload.patient_id)
    result = await client.post(
        "billing",
        f"{service_url('billing', 'billing')}/internal/billing/requests",
        payload.model_dump(mode="json"),
        correlation_id(request),
    )
    return workflow_response("billing", payload.patient_id, [result["record_id"]], request)
