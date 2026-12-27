"""Strict incident-level split validation for ML dataset preparation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXPECTED_SPLITS = ("train", "validation", "test")
EXPECTED_SPLIT_COUNTS = {"train": 63, "validation": 21, "test": 21}


class SplitManifestError(ValueError):
    """Raised when campaign split metadata is unsafe for ML preparation."""


@dataclass(frozen=True)
class ValidatedSplitManifest:
    campaign_id: str
    campaign_purpose: str
    assignments: dict[str, str]
    counts: dict[str, int]
    training_eligible: bool


def _read(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SplitManifestError(f"cannot read manifest: {path}") from exc
    if not isinstance(payload, dict):
        raise SplitManifestError("manifest root must be an object")
    return payload


def load_split_manifest(
    split_manifest: Path | str,
    campaign_manifest: Path | str | None = None,
    *,
    allow_qualification_schema: bool = False,
) -> ValidatedSplitManifest:
    """Validate a split manifest and reject qualification data for training.

    ``allow_qualification_schema`` permits a qualification campaign to be
    inspected for structural tests, but the returned record remains marked
    ``training_eligible=False``.
    """

    split = _read(Path(split_manifest))
    campaign = _read(Path(campaign_manifest)) if campaign_manifest is not None else {}
    campaign_id = split.get("campaign_id")
    if not isinstance(campaign_id, str) or not campaign_id:
        raise SplitManifestError("campaign_id is required")
    if campaign and campaign.get("campaign_id") != campaign_id:
        raise SplitManifestError("split and campaign manifests have different campaign IDs")
    purpose = campaign.get("campaign_purpose", split.get("campaign_purpose"))
    if purpose not in {"final", "qualification"}:
        raise SplitManifestError("campaign purpose must be final or qualification")
    if purpose == "qualification" and not allow_qualification_schema:
        raise SplitManifestError("qualification campaign is not eligible for final training")
    if split.get("unit_of_split") != "incident":
        raise SplitManifestError("split unit must be incident")
    if split.get("all_windows_from_an_incident_share_one_split") is not True:
        raise SplitManifestError("incident windows must share one partition")
    counts = split.get("counts")
    if counts != EXPECTED_SPLIT_COUNTS:
        raise SplitManifestError(f"expected split counts {EXPECTED_SPLIT_COUNTS}, got {counts}")
    split_lists = split.get("splits")
    if not isinstance(split_lists, dict) or set(split_lists) != set(EXPECTED_SPLITS):
        raise SplitManifestError("splits must contain train, validation and test")
    assignments: dict[str, str] = {}
    for partition in EXPECTED_SPLITS:
        values = split_lists[partition]
        if not isinstance(values, list) or len(values) != EXPECTED_SPLIT_COUNTS[partition]:
            raise SplitManifestError(f"invalid {partition} incident list")
        for incident_id in values:
            if not isinstance(incident_id, str) or not incident_id:
                raise SplitManifestError("incident IDs must be non-empty strings")
            if incident_id in assignments:
                raise SplitManifestError(f"incident appears in multiple partitions: {incident_id}")
            assignments[incident_id] = partition
    if len(assignments) != 105:
        raise SplitManifestError("expected 105 unique incident assignments")
    exclusion = split.get("pilot_exclusion", {})
    if "pilot-001" not in exclusion.get("excluded_campaign_ids", []):
        raise SplitManifestError("pilot-001 exclusion is missing")
    training_eligible = purpose == "final"
    return ValidatedSplitManifest(campaign_id, purpose, assignments, dict(counts), training_eligible)
