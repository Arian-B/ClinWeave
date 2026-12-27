"""Dependency-free statistical RCA baselines for the prepared graph contract.

The baselines consume only a causal :class:`PreparedSample`. They do not read
fault labels, phase metadata, scenario identifiers, or the expected topology
manifest. Every score is returned through the shared seven-service
``RCAOutput`` contract.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Protocol

from .evaluation import PreparedGraphStep, PreparedSample, RCAOutput
from .inventory import SERVICES


BASELINE_SCHEMA_VERSION = "2.2B-1"


class RCABaseline(Protocol):
    name: str

    def predict(self, sample: PreparedSample) -> RCAOutput:
        """Return seven finite scores in canonical inventory order."""


@dataclass(frozen=True)
class RandomBaseline:
    """Seeded uniform random ranking, used only as a chance reference."""

    seed: int = 0
    name: str = "uniform-random"

    def predict(self, sample: PreparedSample) -> RCAOutput:
        # A stable digest avoids Python's process-randomized hash and makes the
        # result independent of filesystem ordering or execution parallelism.
        digest = hashlib.sha256(f"{self.seed}:{sample.sample_id}".encode("utf-8")).digest()
        generator = random.Random(int.from_bytes(digest[:8], "big"))
        order = list(range(len(SERVICES)))
        generator.shuffle(order)
        scores = [0.0] * len(SERVICES)
        for rank, index in enumerate(order):
            scores[index] = float(len(SERVICES) - rank)
        return RCAOutput(tuple(scores))

    @staticmethod
    def theoretical_chance() -> dict[str, float]:
        # Expected reciprocal rank for a uniformly random permutation of seven
        # services is H_7 / 7. These are theoretical references, not results.
        harmonic = sum(1.0 / rank for rank in range(1, len(SERVICES) + 1)) / len(SERVICES)
        return {
            "top1_accuracy": 1.0 / len(SERVICES),
            "top3_accuracy": 3.0 / len(SERVICES),
            "mean_reciprocal_rank": harmonic,
        }


@dataclass(frozen=True)
class StatisticalBaselineConfig:
    """Explicit feature policy for statistical RCA.

    Indices refer to the prepared ``node_values`` contract. The first ten
    channels are raw features and channels 10..19 are baseline deltas. Only
    baseline deltas are used by default so raw values and ratio-derived
    variants are not counted again as correlated evidence.
    """

    request_delta_weight: float = 1.0
    error_delta_weight: float = 2.0
    latency_p95_delta_weight: float = 1.0
    log_error_delta_weight: float = 2.0
    server_error_fallback_weight: float = 2.0
    name: str = "statistical"


class StatisticalBaseline:
    """Rank services by masked absolute baseline-relative telemetry deviation."""

    def __init__(self, config: StatisticalBaselineConfig | None = None) -> None:
        self.config = config or StatisticalBaselineConfig()
        weights = (
            self.config.request_delta_weight,
            self.config.error_delta_weight,
            self.config.latency_p95_delta_weight,
            self.config.log_error_delta_weight,
            self.config.server_error_fallback_weight,
        )
        if any(weight < 0 for weight in weights):
            raise ValueError("statistical feature weights cannot be negative")
        if sum(weights) == 0:
            raise ValueError("at least one statistical feature weight is required")
        self.name = self.config.name

    def _node_score(self, step: PreparedGraphStep, node_index: int) -> float:
        values = step.node_values[node_index]
        masks = step.node_masks[node_index]
        # One evidence channel per metric group. Server-span error is a
        # fallback for an unavailable aggregate error-rate measurement.
        selected = (
            (10, self.config.request_delta_weight),
            (11, self.config.error_delta_weight),
            (16, self.config.latency_p95_delta_weight),
            (19, self.config.log_error_delta_weight),
        )
        weighted_sum = 0.0
        weight_sum = 0.0
        for channel, weight in selected:
            if weight and masks[channel]:
                weighted_sum += weight * abs(values[channel])
                weight_sum += weight
        if not masks[11] and self.config.server_error_fallback_weight and masks[13]:
            weighted_sum += self.config.server_error_fallback_weight * abs(values[13])
            weight_sum += self.config.server_error_fallback_weight
        # No mask means no evidence, not a healthy zero.
        return weighted_sum / weight_sum if weight_sum else 0.0

    def scores(self, step: PreparedGraphStep) -> tuple[float, ...]:
        return tuple(
            self._node_score(step, node_index) if step.observed_node_mask[node_index] else 0.0
            for node_index in range(len(SERVICES))
        )

    def predict(self, sample: PreparedSample) -> RCAOutput:
        if not sample.model_sequence:
            raise ValueError("RCA sample has no causal graph steps")
        return RCAOutput(self.scores(sample.model_sequence[-1]))


@dataclass(frozen=True)
class GraphBaselineConfig:
    propagation_decay: float = 0.5
    propagation_steps: int = 1
    name: str = "graph-statistical"

    def __post_init__(self) -> None:
        if not 0.0 <= self.propagation_decay <= 1.0:
            raise ValueError("propagation_decay must be between zero and one")
        if self.propagation_steps < 0 or self.propagation_steps > 4:
            raise ValueError("propagation_steps must be between zero and four")


class GraphBaseline:
    """Add upstream evidence from actual directed caller-to-callee edges."""

    def __init__(
        self,
        statistical_config: StatisticalBaselineConfig | None = None,
        config: GraphBaselineConfig | None = None,
    ) -> None:
        self.statistical = StatisticalBaseline(statistical_config)
        self.config = config or GraphBaselineConfig()
        self.name = self.config.name

    @staticmethod
    def _edge_factor(step: PreparedGraphStep, edge_index: int) -> float:
        # The edge itself is observed from trace relationships. A measured
        # failure rate strengthens propagation; missing edge metrics do not
        # remove the observed relationship or fabricate a measured value.
        if edge_index < len(step.edge_masks) and step.edge_masks[edge_index][2]:
            failure = abs(step.edge_values[edge_index][2])
            return 1.0 + min(failure, 1.0)
        return 1.0

    def scores(self, step: PreparedGraphStep) -> tuple[float, ...]:
        local = list(self.statistical.scores(step))
        propagated = list(local)
        current = list(local)
        for _ in range(self.config.propagation_steps):
            next_scores = list(local)
            for edge_number, (source, target) in enumerate(zip(*step.edge_index)):
                if source < 0 or target < 0 or source >= len(SERVICES) or target >= len(SERVICES):
                    continue
                # edge source -> target means target is the downstream callee;
                # its evidence propagates upstream to the caller/source.
                next_scores[source] += self.config.propagation_decay * current[target] * self._edge_factor(step, edge_number)
            current = next_scores
            propagated = current
        return tuple(propagated)

    def predict(self, sample: PreparedSample) -> RCAOutput:
        if not sample.model_sequence:
            raise ValueError("RCA sample has no causal graph steps")
        return RCAOutput(self.scores(sample.model_sequence[-1]))


def baseline_configuration(baseline: RCABaseline) -> dict[str, object]:
    """Return reproducible, label-free configuration metadata for a baseline."""
    if isinstance(baseline, RandomBaseline):
        return {"name": baseline.name, "seed": baseline.seed, "theoretical_chance": baseline.theoretical_chance()}
    if isinstance(baseline, StatisticalBaseline):
        return {"name": baseline.name, "feature_policy": "masked_absolute_baseline_delta", "config": vars(baseline.config)}
    if isinstance(baseline, GraphBaseline):
        return {
            "name": baseline.name,
            "statistical": baseline_configuration(baseline.statistical),
            "graph": vars(baseline.config),
            "edge_direction": "source_caller_to_target_callee; downstream evidence propagates upstream",
        }
    raise TypeError(f"unsupported baseline: {type(baseline).__name__}")
