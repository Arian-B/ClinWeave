"""Shared FastAPI runtime, HTTPX client, logging, and error handling."""

from __future__ import annotations

import json
import hashlib
import logging
import os
import time
import uuid
import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .errors import DownstreamServiceError, DownstreamTimeoutError, ServiceError
from .faults import FaultController

CORRELATION_HEADER = "X-Correlation-ID"
CORRELATION_SPAN_ATTRIBUTE = "clinweave.correlation_id"
HEALTH_PATH = "/health"


class Telemetry:
    """Optional OpenTelemetry instruments for one service process."""

    def __init__(self, service_name: str) -> None:
        self.enabled = False
        self.requests = None
        self.errors = None
        self.duration = None
        if os.getenv("OTEL_ENABLED", "false").lower() not in {"1", "true", "yes", "on"}:
            return
        endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
        if not endpoint:
            logging.getLogger(service_name).warning(
                "OpenTelemetry enabled without OTEL_EXPORTER_OTLP_ENDPOINT; telemetry disabled"
            )
            return
        try:
            from opentelemetry import metrics, trace
            from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter
            from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
            from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
            from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
            from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
            from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
            from opentelemetry.sdk.metrics import MeterProvider
            from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            resource = Resource.create(
                {
                    "service.name": service_name,
                    "service.version": "0.1.0",
                    "deployment.environment": "synthetic-testbed",
                }
            )
            insecure = endpoint.startswith("http://")
            trace_provider = TracerProvider(resource=resource)
            trace_provider.add_span_processor(
                BatchSpanProcessor(
                    OTLPSpanExporter(endpoint=endpoint, insecure=insecure),
                    schedule_delay_millis=int(os.getenv("OTEL_BSP_SCHEDULE_DELAY_MS", "500")),
                    max_queue_size=int(os.getenv("OTEL_BSP_MAX_QUEUE_SIZE", "2048")),
                    max_export_batch_size=int(os.getenv("OTEL_BSP_MAX_EXPORT_BATCH_SIZE", "256")),
                    export_timeout_millis=int(os.getenv("OTEL_BSP_EXPORT_TIMEOUT_MS", "10000")),
                )
            )
            trace.set_tracer_provider(trace_provider)

            metric_reader = PeriodicExportingMetricReader(
                OTLPMetricExporter(endpoint=endpoint, insecure=insecure),
                export_interval_millis=int(os.getenv("OTEL_METRIC_EXPORT_INTERVAL_MS", "10000")),
            )
            meter_provider = MeterProvider(resource=resource, metric_readers=[metric_reader])
            metrics.set_meter_provider(meter_provider)

            logger_provider = LoggerProvider(resource=resource)
            logger_provider.add_log_record_processor(
                BatchLogRecordProcessor(
                    OTLPLogExporter(endpoint=endpoint, insecure=insecure),
                    schedule_delay_millis=int(os.getenv("OTEL_BLRP_SCHEDULE_DELAY_MS", "500")),
                    max_queue_size=int(os.getenv("OTEL_BLRP_MAX_QUEUE_SIZE", "2048")),
                    max_export_batch_size=int(os.getenv("OTEL_BLRP_MAX_EXPORT_BATCH_SIZE", "256")),
                    export_timeout_millis=int(os.getenv("OTEL_BLRP_EXPORT_TIMEOUT_MS", "10000")),
                )
            )
            logging.getLogger().addHandler(LoggingHandler(level=logging.INFO, logger_provider=logger_provider))

            meter = metrics.get_meter("clinweave.testbed", "0.1.0")
            self.requests = meter.create_counter(
                "clinweave_http_requests_total",
                description="Completed non-health HTTP requests",
                unit="1",
            )
            self.errors = meter.create_counter(
                "clinweave_http_errors_total",
                description="Completed non-health HTTP requests with error status",
                unit="1",
            )
            self.duration = meter.create_histogram(
                "clinweave_http_request_duration_ms",
                description="HTTP request duration excluding routine health checks",
                unit="ms",
            )

            HTTPXClientInstrumentor().instrument()
            self.FastAPIInstrumentor = FastAPIInstrumentor
            self.enabled = True
        except Exception:
            logging.getLogger(service_name).exception("OpenTelemetry initialization failed; telemetry disabled")

    def instrument_app(self, app: FastAPI) -> None:
        if self.enabled:
            self.FastAPIInstrumentor.instrument_app(app, excluded_urls="health")

    def record(self, service_name: str, route: str, status: int, duration_ms: float) -> None:
        if not self.enabled:
            return
        attributes = {"service": service_name, "route": route, "status": str(status)}
        self.requests.add(1, attributes)
        if status >= 400:
            self.errors.add(1, attributes)
        self.duration.record(duration_ms, attributes)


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
    telemetry = Telemetry(service_name)
    app.state.telemetry = telemetry
    fault_controller = FaultController()
    app.state.fault_controller = fault_controller

    @app.middleware("http")
    async def request_context(request: Request, call_next: Callable[..., Awaitable[Any]]) -> Any:
        correlation_id = request.headers.get(CORRELATION_HEADER) or str(uuid.uuid4())
        request.state.correlation_id = correlation_id
        _set_current_span_attribute(CORRELATION_SPAN_ATTRIBUTE, correlation_id)
        started = time.perf_counter()
        status = 500
        response = None
        try:
            if request.url.path != HEALTH_PATH:
                fault = fault_controller.active()
                if fault is not None:
                    if fault.fault_type == "latency":
                        await asyncio.sleep(fault.severity)
                    elif fault_controller.should_fail(fault, _stable_probability(correlation_id)):
                        response = error_response(request, "SERVICE_UNAVAILABLE", "Synthetic service unavailable", 503)
            # No fault, health request, latency-only fault, and an intermittent
            # request that was not selected all continue through the service.
            if response is None:
                response = await call_next(request)
            status = response.status_code
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            if request.url.path != HEALTH_PATH:
                route_object = request.scope.get("route")
                route = getattr(route_object, "path", None) or "unmatched"
                telemetry.record(service_name, route, status, duration_ms)
                span_context = _current_span_context()
                structured = {
                    "correlation_id": correlation_id,
                    "duration_ms": duration_ms,
                    "operation": f"{request.method} {route}",
                    "service_name": service_name,
                    "span_id": span_context[1],
                    "status": status,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "trace_id": span_context[0],
                }
                logging.getLogger(service_name).info(
                    json.dumps(structured, separators=(",", ":")),
                    extra={"structured": structured},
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

    telemetry.instrument_app(app)
    return app


def _current_span_context() -> tuple[str | None, str | None]:
    try:
        from opentelemetry import trace

        context = trace.get_current_span().get_span_context()
        if context.is_valid:
            return f"{context.trace_id:032x}", f"{context.span_id:016x}"
    except Exception:
        pass
    return None, None


def _set_current_span_attribute(name: str, value: str) -> None:
    """Attach request identity to the active FastAPI server span when present."""
    try:
        from opentelemetry import trace

        span = trace.get_current_span()
        if span is not None and span.is_recording():
            span.set_attribute(name, value)
    except Exception:
        # Telemetry is optional and must never change request behavior.
        pass


def _stable_probability(value: str) -> float:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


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
