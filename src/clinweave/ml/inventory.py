"""Stable service identity for ML records.

This module deliberately contains no dependency topology.  Edges remain
snapshot-local observations extracted from telemetry.
"""

from __future__ import annotations

INVENTORY_VERSION = "1.0"
SERVICES: tuple[str, ...] = (
    "auth",
    "billing",
    "ehr",
    "gateway",
    "lab",
    "pharmacy",
    "records-store",
)
SERVICE_INDEX: dict[str, int] = {service: index for index, service in enumerate(SERVICES)}


def service_index(service: str) -> int:
    """Return the canonical index or raise for an unknown service."""

    try:
        return SERVICE_INDEX[service]
    except KeyError as exc:
        raise ValueError(f"unknown service: {service}") from exc
