"""Synthetic authorization service."""

from fastapi import Request
from pydantic import BaseModel, Field

from .common.contracts import AuthResponse
from .common.runtime import create_service_app

app = create_service_app("auth")


class AuthorizationRequest(BaseModel):
    subject: str = Field(pattern=r"^PAT-\d{6}$")


@app.post("/internal/auth/authorize", response_model=AuthResponse)
async def authorize(request: Request, payload: AuthorizationRequest) -> AuthResponse:
    return AuthResponse(authorized=True, subject=payload.subject)
