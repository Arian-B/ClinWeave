"""In-memory modality and architecture controls for Checkpoint 2.5B.

The transformations in this module preserve the prepared dataset on disk.
They use the declared feature names from :mod:`clinweave.ml.contracts`, never
positional guesses, and clear both values and availability masks for excluded
modalities.  Ground-truth labels and sample metadata are copied unchanged and
remain outside model inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .contracts import BASE_NODE_FEATURES, DERIVED_NODE_PREFIXES, NODE_FEATURES
from .evaluation import PreparedGraphStep, PreparedSample


class AblationContractError(ValueError):
    """Raised when an ablation name or feature contract is invalid."""


FEATURE_MODALITIES: Mapping[str, str] = {
    "request_rate": "metrics",
    "error_rate": "metrics",
    "server_span_request_rate": "traces",
    "server_span_error_rate": "traces",
    "latency_mean_ms": "metrics",
    "latency_p50_ms": "metrics",
    "latency_p95_ms": "metrics",
    "trace_count": "traces",
    "span_count": "traces",
    "log_error_frequency": "logs",
}


def _validate_feature_contract() -> None:
    if tuple(FEATURE_MODALITIES) != BASE_NODE_FEATURES:
        raise AblationContractError("feature modality mapping does not match the declared base schema")
    expected = BASE_NODE_FEATURES + tuple(
        prefix + feature for prefix in DERIVED_NODE_PREFIXES for feature in BASE_NODE_FEATURES
    )
    if NODE_FEATURES != expected:
        raise AblationContractError("declared node feature expansion is inconsistent")


def feature_modality(feature_name: str) -> str:
    """Return the modality for a declared base or baseline-derived feature."""
    _validate_feature_contract()
    if feature_name in FEATURE_MODALITIES:
        return FEATURE_MODALITIES[feature_name]
    for prefix in DERIVED_NODE_PREFIXES:
        if feature_name.startswith(prefix):
            base_name = feature_name[len(prefix) :]
            if base_name in FEATURE_MODALITIES:
                return FEATURE_MODALITIES[base_name]
    raise AblationContractError(f"unknown node feature: {feature_name}")


def feature_indices_for_modalities(excluded_modalities: frozenset[str] | set[str]) -> tuple[int, ...]:
    """Return indices selected from the actual schema declaration."""
    _validate_feature_contract()
    excluded = frozenset(excluded_modalities)
    unknown = excluded - frozenset(FEATURE_MODALITIES.values())
    if unknown:
        raise AblationContractError(f"unknown feature modality: {sorted(unknown)}")
    return tuple(index for index, name in enumerate(NODE_FEATURES) if feature_modality(name) in excluded)


@dataclass(frozen=True)
class AblationVariant:
    name: str
    description: str
    excluded_modalities: frozenset[str] = frozenset()
    remove_observed_topology: bool = False
    use_spatial_encoder: bool = True
    use_temporal_encoder: bool = True
    use_edge_attributes: bool = True

    def model_overrides(self) -> dict[str, object]:
        return {
            "use_spatial_encoder": self.use_spatial_encoder,
            "use_temporal_encoder": self.use_temporal_encoder,
            "use_edge_attributes": self.use_edge_attributes,
        }


ABLATION_VARIANTS: tuple[AblationVariant, ...] = (
    AblationVariant("full-gatv2-gru", "Reference GATv2 spatial encoder plus GRU temporal encoder"),
    AblationVariant(
        "gru-only",
        "GRU temporal encoder over residual per-step representations; graph message passing disabled",
        use_spatial_encoder=False,
    ),
    AblationVariant(
        "gatv2-only",
        "GATv2 spatial encoder using the final causal snapshot; recurrent processing disabled",
        use_temporal_encoder=False,
    ),
    AblationVariant(
        "without-edge-attributes",
        "Observed directed topology retained while measured edge attributes are disabled",
        use_edge_attributes=False,
    ),
    AblationVariant(
        "without-application-logs",
        "Log-derived node features and baseline derivatives removed in memory",
        excluded_modalities=frozenset({"logs"}),
    ),
    AblationVariant(
        "without-traces",
        "Trace-derived node features and observed dependency topology removed in memory",
        excluded_modalities=frozenset({"traces"}),
        remove_observed_topology=True,
    ),
    AblationVariant(
        "metrics-only",
        "Prometheus-derived metrics retained; logs, traces and observed topology removed",
        excluded_modalities=frozenset({"logs", "traces"}),
        remove_observed_topology=True,
    ),
)

_VARIANTS = {variant.name: variant for variant in ABLATION_VARIANTS}


def get_ablation_variant(value: str | AblationVariant) -> AblationVariant:
    if isinstance(value, AblationVariant):
        return value
    try:
        return _VARIANTS[value]
    except KeyError as exc:
        raise AblationContractError(f"unknown ablation variant: {value}") from exc


def _masked_node_features(
    node_values: tuple[tuple[float, ...], ...],
    node_masks: tuple[tuple[bool, ...], ...],
) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(values) + tuple(1.0 if present else 0.0 for present in masks)
        for values, masks in zip(node_values, node_masks)
    )


def transform_step(step: PreparedGraphStep, variant: str | AblationVariant) -> PreparedGraphStep:
    """Apply one modality/topology control without changing timestamps."""
    selected = get_ablation_variant(variant)
    excluded = selected.excluded_modalities
    if not excluded and not selected.remove_observed_topology and selected.use_edge_attributes:
        return step

    node_values = [list(row) for row in step.node_values]
    node_masks = [list(row) for row in step.node_masks]
    excluded_indices = set(feature_indices_for_modalities(excluded))
    if excluded_indices:
        for node_index in range(len(node_values)):
            for feature_index in excluded_indices:
                node_values[node_index][feature_index] = 0.0
                node_masks[node_index][feature_index] = False
    values_tuple = tuple(tuple(row) for row in node_values)
    masks_tuple = tuple(tuple(row) for row in node_masks)
    if excluded_indices:
        # The original observed mask may contain only an excluded signal.  It
        # is therefore recomputed from retained availability, not copied.
        observed = tuple(any(mask) for mask in masks_tuple)
    else:
        observed = step.observed_node_mask

    if selected.remove_observed_topology:
        edge_index = ((), ())
        edge_features: tuple[tuple[float, ...], ...] = ()
        edge_values: tuple[tuple[float, ...], ...] = ()
        edge_masks: tuple[tuple[bool, ...], ...] = ()
    elif not selected.use_edge_attributes:
        edge_index = step.edge_index
        edge_values = tuple((0.0, 0.0, 0.0) for _ in step.edge_values)
        edge_masks = tuple((False, False, False) for _ in step.edge_masks)
        edge_features = tuple((0.0,) * 6 for _ in step.edge_features)
    else:
        edge_index = step.edge_index
        edge_features = step.edge_features
        edge_values = step.edge_values
        edge_masks = step.edge_masks

    return PreparedGraphStep(
        node_features=_masked_node_features(values_tuple, masks_tuple),
        node_values=values_tuple,
        node_masks=masks_tuple,
        observed_node_mask=observed,
        edge_index=edge_index,
        edge_features=edge_features,
        edge_values=edge_values,
        edge_masks=edge_masks,
        window_start_utc=step.window_start_utc,
        window_end_utc=step.window_end_utc,
        analysis_cutoff_utc=step.analysis_cutoff_utc,
    )


def transform_sample(sample: PreparedSample, variant: str | AblationVariant) -> PreparedSample:
    """Transform model inputs while preserving labels, IDs and chronology."""
    selected = get_ablation_variant(variant)
    transformed = tuple(transform_step(step, selected) for step in sample.model_sequence)
    return PreparedSample(
        sample_id=sample.sample_id,
        incident_id=sample.incident_id,
        split=sample.split,
        horizon_seconds=sample.horizon_seconds,
        incident_trigger_utc=sample.incident_trigger_utc,
        cutoff_utc=sample.cutoff_utc,
        model_sequence=transformed,
        label=sample.label,
        baseline_snapshot_ids=sample.baseline_snapshot_ids,
        incident_snapshot_ids=sample.incident_snapshot_ids,
    )


def transform_samples(samples: tuple[PreparedSample, ...] | list[PreparedSample], variant: str | AblationVariant) -> tuple[PreparedSample, ...]:
    return tuple(transform_sample(sample, variant) for sample in samples)


def variant_manifest_entry(variant: str | AblationVariant) -> dict[str, object]:
    selected = get_ablation_variant(variant)
    return {
        "name": selected.name,
        "description": selected.description,
        "excluded_modalities": sorted(selected.excluded_modalities),
        "remove_observed_topology": selected.remove_observed_topology,
        "model_overrides": selected.model_overrides(),
        "feature_schema": list(NODE_FEATURES),
        "feature_modality_mapping": dict(FEATURE_MODALITIES),
        "scores_are_probabilities": False,
    }
