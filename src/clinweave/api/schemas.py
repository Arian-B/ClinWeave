"""Pydantic contracts for the operational ClinWeave API."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


SUPPORTED_API_MODELS = ("gatv2-gru", "xgboost-ranker")
HORIZONS = (20, 40, 60)


class IncidentSubmission(BaseModel):
    """Label-free operational incident submission.

    Replay IDs are catalog keys, not arbitrary filesystem paths. Ground-truth
    target services, fault settings and experiment partitions are intentionally
    not part of this contract.
    """

    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    trigger_utc: datetime
    horizon_seconds: Literal[20, 40, 60]
    model_id: Literal["gatv2-gru", "xgboost-ranker"] = "gatv2-gru"
    mode: Literal["live", "replay"] = "live"
    replay_id: str | None = Field(default=None, min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    explain: bool = True

    @field_validator("trigger_utc")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("trigger_utc must include a timezone")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_mode(self) -> "IncidentSubmission":
        if self.mode == "replay" and not self.replay_id:
            raise ValueError("replay_id is required for replay mode")
        if self.mode == "live" and self.replay_id is not None:
            raise ValueError("replay_id is only valid for replay mode")
        return self
