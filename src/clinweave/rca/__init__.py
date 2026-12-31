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
from .live import (
    LiveRCAConfig,
    LiveRCAError,
    LiveRCAResult,
    LiveRCAService,
    LiveTelemetryCollection,
    LiveTelemetryCollector,
    build_live_input,
)
from .impact import (
    BlastRadiusAssessment,
    DependencyPath,
    ImpactAssessmentError,
    ImpactReport,
    WorkflowImpact,
    assess_live_result,
    assess_live_result_file,
    parse_criticality_weights,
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
    "LiveRCAConfig",
    "LiveRCAError",
    "LiveRCAResult",
    "LiveRCAService",
    "LiveTelemetryCollection",
    "LiveTelemetryCollector",
    "build_live_input",
    "BlastRadiusAssessment",
    "DependencyPath",
    "ImpactAssessmentError",
    "ImpactReport",
    "WorkflowImpact",
    "assess_live_result",
    "assess_live_result_file",
    "parse_criticality_weights",
]
