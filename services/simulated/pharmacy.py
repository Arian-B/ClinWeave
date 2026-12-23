"""Synthetic pharmacy service."""

from fastapi import Request

from .common.contracts import PharmacyRequest, ServiceRecordResponse
from .common.helpers import correlation_id, service_url
from .common.runtime import ServiceClient, create_service_app

app = create_service_app("pharmacy")
client = ServiceClient("pharmacy")


@app.post("/internal/pharmacy/requests", response_model=ServiceRecordResponse)
async def request_pharmacy_work(request: Request, payload: PharmacyRequest) -> ServiceRecordResponse:
    cid = correlation_id(request)
    await client.post("ehr", f"{service_url('ehr', 'ehr')}/internal/ehr/pharmacy-context", payload.model_dump(), cid)
    result = await client.post(
        "records-store",
        f"{service_url('records_store', 'records-store')}/internal/records/pharmacy",
        payload.model_dump(),
        cid,
    )
    return ServiceRecordResponse.model_validate(result)
