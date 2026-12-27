"""Dependency-free ML dataset contracts and graph snapshot adapters."""

from .contracts import (
    BASE_NODE_FEATURES,
    EDGE_FEATURES,
    MLGraphSnapshot,
    SupervisedLabel,
)
from .graph_loader import GraphSnapshotError, load_graph_snapshot
from .inventory import INVENTORY_VERSION, SERVICE_INDEX, SERVICES
from .encoding import EncodedGraph, EncodedTemporalSequence, encode_sample, encode_snapshot
from .leakage_audit import LeakageAudit, LeakageIssue, audit_sample, audit_samples
from .normalization import FeatureStatistic, NormalizationFitError, NormalizationStats, fit_training_baseline_normalizer
from .samples import CausalRCASample, SampleBuildReport, SampleMetadata, SampleQualityFailure, build_causal_samples
from .split_loader import SplitManifestError, ValidatedSplitManifest, load_split_manifest
from .evaluation import (
    EVALUATION_SCHEMA_VERSION,
    EvaluationContractError,
    EvaluationMetrics,
    EvaluationResult,
    HORIZONS_SECONDS,
    PreparedDatasetReader,
    PreparedGraphStep,
    PreparedLabel,
    PreparedSample,
    RCAOutput,
    ServiceMetrics,
    ServiceRanking,
    TestDataAccessError,
    evaluate_horizons,
    evaluate_predictions,
    rank_services,
)

__all__ = [
    "BASE_NODE_FEATURES",
    "EDGE_FEATURES",
    "GraphSnapshotError",
    "INVENTORY_VERSION",
    "LeakageAudit",
    "LeakageIssue",
    "MLGraphSnapshot",
    "SERVICE_INDEX",
    "SERVICES",
    "SplitManifestError",
    "CausalRCASample",
    "SampleBuildReport",
    "SampleMetadata",
    "SampleQualityFailure",
    "SupervisedLabel",
    "ValidatedSplitManifest",
    "load_graph_snapshot",
    "load_split_manifest",
    "audit_sample",
    "audit_samples",
    "build_causal_samples",
    "EncodedGraph",
    "EncodedTemporalSequence",
    "encode_sample",
    "encode_snapshot",
    "FeatureStatistic",
    "NormalizationFitError",
    "NormalizationStats",
    "fit_training_baseline_normalizer",
    "EVALUATION_SCHEMA_VERSION",
    "EvaluationContractError",
    "EvaluationMetrics",
    "EvaluationResult",
    "HORIZONS_SECONDS",
    "PreparedDatasetReader",
    "PreparedGraphStep",
    "PreparedLabel",
    "PreparedSample",
    "RCAOutput",
    "ServiceMetrics",
    "ServiceRanking",
    "TestDataAccessError",
    "evaluate_horizons",
    "evaluate_predictions",
    "rank_services",
]
