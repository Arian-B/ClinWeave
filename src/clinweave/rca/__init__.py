"""Operational, incident-driven root-cause inference."""

from .contracts import (
    HORIZONS_SECONDS,
    InferenceContractError,
    IncidentInferenceInput,
    InferenceResult,
    OperationalGraphWindow,
    TelemetryCoverage,
)
from .adapters import OperationalInputAdapter, ReplayAdapter
from .engine import OperationalRCAEngine, SUPPORTED_MODEL_IDS
from .explainability import (
    AttributionRecord,
    DependencyEvidence,
    ExplainabilityError,
    ExplanationConfig,
    InferenceExplanation,
    TelemetryEvidence,
    explain_inference,
)

__all__ = [
    "HORIZONS_SECONDS",
    "InferenceContractError",
    "IncidentInferenceInput",
    "InferenceResult",
    "OperationalGraphWindow",
    "TelemetryCoverage",
    "OperationalInputAdapter",
    "ReplayAdapter",
    "OperationalRCAEngine",
    "SUPPORTED_MODEL_IDS",
    "AttributionRecord",
    "DependencyEvidence",
    "ExplainabilityError",
    "ExplanationConfig",
    "InferenceExplanation",
    "TelemetryEvidence",
    "explain_inference",
]
