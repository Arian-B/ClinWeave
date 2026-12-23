"""Pydantic contracts shared by the synthetic service testbed."""

from decimal import Decimal

from pydantic import BaseModel, Field, field_validator


class ErrorDetail(BaseModel):
    code: str
    message: str
    service: str
    correlation_id: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


class PatientRegistrationRequest(BaseModel):
    patient_id: str = Field(pattern=r"^PAT-\d{6}$")
    display_name: str = Field(min_length=1, max_length=80)


class LaboratoryRequest(BaseModel):
    patient_id: str = Field(pattern=r"^PAT-\d{6}$")
    test_code: str = Field(pattern=r"^LAB-[A-Z0-9]{3,12}$")


class PharmacyRequest(BaseModel):
    patient_id: str = Field(pattern=r"^PAT-\d{6}$")
    medication_code: str = Field(pattern=r"^RX-[A-Z0-9]{3,12}$")
    quantity: int = Field(ge=1, le=30)


class BillingRequest(BaseModel):
    patient_id: str = Field(pattern=r"^PAT-\d{6}$")
    charge_code: str = Field(pattern=r"^BILL-[A-Z0-9]{3,12}$")
    amount: Decimal = Field(gt=Decimal("0"), le=Decimal("100000"))

    @field_validator("amount")
    @classmethod
    def amount_has_two_decimal_places(cls, value: Decimal) -> Decimal:
        if value.as_tuple().exponent < -2:
            raise ValueError("amount must have at most two decimal places")
        return value


class AuthResponse(BaseModel):
    authorized: bool
    subject: str


class PatientRecord(BaseModel):
    patient_id: str = Field(pattern=r"^PAT-\d{6}$")
    display_name: str
    record_type: str = "patient"


class ServiceRecordResponse(BaseModel):
    record_id: str
    patient_id: str
    record_type: str
    status: str = "accepted"


class WorkflowResponse(BaseModel):
    workflow: str
    patient_id: str
    status: str
    record_ids: list[str]
    correlation_id: str
