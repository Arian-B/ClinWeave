"""Shared FastAPI runtime, HTTPX client, logging, and error handling."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .errors import DownstreamServiceError, DownstreamTimeoutError, ServiceError

CORRELATION_HEADER = "X-Correlation-ID"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = getattr(record, "structured", {})
        return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)


def create_service_app(service_name: str) -> FastAPI:
    configure_logging()
    app = FastAPI(title=f"ClinWeave {service_name}", version="0.1.0")
    app.state.service_name = service_name

    @app.middleware("http")
    async def request_context(request: Request, call_next: Callable[..., Awaitable[Any]]) -> Any:
        correlation_id = request.headers.get(CORRELATION_HEADER) or str(uuid.uuid4())
        request.state.correlation_id = correlation_id
        started = time.perf_counter()
        status = 500
        response = None
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            operation = f"{request.method} {request.url.path}"
            logging.getLogger(service_name).info(
                "request_complete",
                extra={
                    "structured": {
                        "correlation_id": correlation_id,
                        "duration_ms": duration_ms,
                        "operation": operation,
                        "service_name": service_name,
                        "status": status,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }
                },
            )
        if response is not None:
            response.headers[CORRELATION_HEADER] = correlation_id
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response(
            request,
            "VALIDATION_ERROR",
            "Request validation failed",
            422,
            details=exc.errors(),
        )

    @app.exception_handler(ServiceError)
    async def service_error(request: Request, exc: ServiceError) -> JSONResponse:
        return error_response(request, exc.code, exc.message, exc.status_code)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        return error_response(request, "HTTP_ERROR", str(exc.detail), exc.status_code)

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logging.getLogger(service_name).exception("request_failed", exc_info=exc)
        return error_response(request, "INTERNAL_ERROR", "Internal service error", 500)

    @app.get("/health", tags=["system"])
    async def health() -> dict[str, str]:
        return {"service": service_name, "status": "ok"}

    return app


def error_response(
    request: Request,
    code: str,
    message: str,
    status_code: int,
    details: Any | None = None,
) -> JSONResponse:
    correlation_id = getattr(request.state, "correlation_id", "unknown")
    payload: dict[str, Any] = {
        "error": {
            "code": code,
            "message": message,
            "service": request.app.state.service_name,
            "correlation_id": correlation_id,
        }
    }
    if details is not None:
        payload["error"]["details"] = jsonable_encoder(details)
    return JSONResponse(status_code=status_code, content=payload, headers={CORRELATION_HEADER: correlation_id})


class ServiceClient:
    def __init__(self, caller: str, timeout_seconds: float | None = None) -> None:
        self.caller = caller
        self.timeout_seconds = timeout_seconds or float(os.getenv("HTTP_TIMEOUT_SECONDS", "3.0"))

    async def post(self, service: str, url: str, payload: dict[str, Any], correlation_id: str) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(
                    url,
                    json=payload,
                    headers={CORRELATION_HEADER: correlation_id},
                )
        except httpx.TimeoutException as exc:
            raise DownstreamTimeoutError(service) from exc
        except httpx.HTTPError as exc:
            raise DownstreamServiceError(service, str(exc)) from exc
        if response.status_code >= 400:
            try:
                detail = response.json().get("error", {}).get("message", response.text)
            except ValueError:
                detail = response.text
            raise DownstreamServiceError(service, detail)
        return response.json()
