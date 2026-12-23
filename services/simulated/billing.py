"""Synthetic billing service."""

from fastapi import Request

from .common.contracts import BillingRequest, ServiceRecordResponse
from .common.helpers import correlation_id, service_url
from .common.runtime import ServiceClient, create_service_app

app = create_service_app("billing")
client = ServiceClient("billing")


@app.post("/internal/billing/requests", response_model=ServiceRecordResponse)
async def request_billing_work(request: Request, payload: BillingRequest) -> ServiceRecordResponse:
    result = await client.post(
        "records-store",
        f"{service_url('records_store', 'records-store')}/internal/records/billing",
        payload.model_dump(mode="json"),
        correlation_id(request),
    )
    return ServiceRecordResponse.model_validate(result)
