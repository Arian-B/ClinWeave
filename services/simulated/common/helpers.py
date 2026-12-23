"""Small helpers shared by service modules."""

import hashlib
import os

from fastapi import Request

from .runtime import CORRELATION_HEADER


def correlation_id(request: Request) -> str:
    return request.state.correlation_id or request.headers.get(CORRELATION_HEADER, "unknown")


def service_url(name: str, default_host: str) -> str:
    return os.getenv(f"{name.upper()}_URL", f"http://{default_host}:8000")


def deterministic_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12].upper()
    return f"{prefix}-{digest}"
