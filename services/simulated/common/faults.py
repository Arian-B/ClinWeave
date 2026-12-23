"""Container-local, bounded fault configuration for controlled experiments."""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile


FAULT_CONFIG_ENV = "CLINWEAVE_FAULT_CONFIG"
DEFAULT_FAULT_CONFIG = "/tmp/clinweave-fault.json"
ALLOWED_FAULT_TYPES = frozenset({"latency", "http_503", "intermittent"})
MAX_LATENCY_SECONDS = 5.0
MAX_FAILURE_PROBABILITY = 1.0
MAX_DURATION_SECONDS = 3600.0


@dataclass(frozen=True)
class FaultConfig:
    fault_type: str
    severity: float
    expires_at: float

    @classmethod
    def from_mapping(cls, value: dict[str, object]) -> "FaultConfig":
        fault_type = str(value["fault_type"])
        severity = float(value["severity"])
        expires_at = float(value["expires_at"])
        validate_fault(fault_type, severity, max(0.0, expires_at - time.time()))
        return cls(fault_type=fault_type, severity=severity, expires_at=expires_at)


def validate_fault(fault_type: str, severity: float, duration_seconds: float) -> None:
    if fault_type not in ALLOWED_FAULT_TYPES:
        raise ValueError(f"unsupported fault type: {fault_type}")
    if duration_seconds <= 0 or duration_seconds > MAX_DURATION_SECONDS:
        raise ValueError(f"duration_seconds must be between 0 and {MAX_DURATION_SECONDS}")
    if fault_type == "latency":
        if severity < 0 or severity > MAX_LATENCY_SECONDS:
            raise ValueError(f"latency severity must be between 0 and {MAX_LATENCY_SECONDS} seconds")
    elif severity < 0 or severity > MAX_FAILURE_PROBABILITY:
        raise ValueError(f"failure severity must be between 0 and {MAX_FAILURE_PROBABILITY}")


class FaultController:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path or os.getenv(FAULT_CONFIG_ENV, DEFAULT_FAULT_CONFIG))

    def activate(self, fault_type: str, severity: float, duration_seconds: float) -> FaultConfig:
        validate_fault(fault_type, severity, duration_seconds)
        config = FaultConfig(fault_type, severity, time.time() + duration_seconds)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", encoding="utf-8", dir=self.path.parent, delete=False) as temporary:
            json.dump(
                {
                    "fault_type": config.fault_type,
                    "severity": config.severity,
                    "expires_at": config.expires_at,
                },
                temporary,
            )
            temporary_path = Path(temporary.name)
        temporary_path.replace(self.path)
        return config

    def clear(self) -> None:
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass

    def active(self, now: float | None = None) -> FaultConfig | None:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError, TypeError, ValueError):
            return None
        try:
            config = FaultConfig.from_mapping(value)
        except (KeyError, TypeError, ValueError):
            self.clear()
            return None
        if config.expires_at <= (time.time() if now is None else now):
            self.clear()
            return None
        return config

    @staticmethod
    def should_fail(config: FaultConfig, random_value: float | None = None) -> bool:
        if config.fault_type == "http_503":
            return True
        if config.fault_type == "intermittent":
            return (random_value if random_value is not None else random.random()) < config.severity
        return False
