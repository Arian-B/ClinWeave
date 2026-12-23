"""Synthetic laboratory service."""

from fastapi import Request

from .common.contracts import LaboratoryRequest, ServiceRecordResponse
from .common.helpers import correlation_id, service_url
from .common.runtime import ServiceClient, create_service_app

app = create_service_app("lab")
client = ServiceClient("lab")


@app.post("/internal/lab/requests", response_model=ServiceRecordResponse)
async def request_laboratory_work(request: Request, payload: LaboratoryRequest) -> ServiceRecordResponse:
    cid = correlation_id(request)
    await client.post("ehr", f"{service_url('ehr', 'ehr')}/internal/ehr/lab-context", payload.model_dump(), cid)
    result = await client.post(
        "records-store",
        f"{service_url('records_store', 'records-store')}/internal/records/laboratory",
        payload.model_dump(),
        cid,
    )
    return ServiceRecordResponse.model_validate(result)
