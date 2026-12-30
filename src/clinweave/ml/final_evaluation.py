"""Held-out evaluation statistics shared by the authorized final runner.

All comparison helpers operate on one horizon at a time.  Consequently, the
three derived horizons from one incident never become independent bootstrap
observations.
"""

from __future__ import annotations

import math
import random
from typing import Any, Mapping, Sequence

from .evaluation import HORIZONS_SECONDS, PreparedSample, RCAOutput, rank_services
from .inventory import SERVICES


def wilson_interval(successes: int, total: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return a deterministic two-sided Wilson interval for a binomial rate."""
    if total <= 0 or successes < 0 or successes > total or not math.isfinite(z) or z <= 0:
        raise ValueError("invalid Wilson interval inputs")
    rate = successes / total
    denominator = 1.0 + z * z / total
    centre = (rate + z * z / (2.0 * total)) / denominator
    margin = z * math.sqrt((rate * (1.0 - rate) + z * z / (4.0 * total)) / total) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def _outcome(sample: PreparedSample, output: RCAOutput) -> tuple[int, int, float]:
    ranking = rank_services(output)
    rank = next(item.ordinal_rank for item in ranking if item.service_index == sample.label.target_service_index)
    return int(rank == 1), int(rank <= 3), 1.0 / rank


def metric_confidence_intervals(metrics: Mapping[str, Any]) -> dict[str, list[float]]:
    total = int(metrics["incident_count"])
    top1_successes = round(float(metrics["top1_accuracy"]) * total)
    top3_successes = round(float(metrics["top3_accuracy"]) * total)
    return {
        "top1_accuracy_95_wilson": list(wilson_interval(top1_successes, total)),
        "top3_accuracy_95_wilson": list(wilson_interval(top3_successes, total)),
    }


def paired_incident_bootstrap(
    samples: Sequence[PreparedSample],
    left_predictions: Mapping[str, RCAOutput],
    right_predictions: Mapping[str, RCAOutput],
    *,
    seed: int,
    resamples: int = 2000,
) -> dict[str, Any]:
    """Compare two rankings using deterministic incident-level paired bootstrap."""
    if resamples <= 0 or not samples:
        raise ValueError("bootstrap requires positive resamples and samples")
    if len({sample.incident_id for sample in samples}) != len(samples):
        raise ValueError("paired bootstrap requires one sample per incident and horizon")
    if set(left_predictions) != {sample.sample_id for sample in samples} or set(right_predictions) != {sample.sample_id for sample in samples}:
        raise ValueError("paired bootstrap predictions do not align with incidents")
    paired = [(_outcome(sample, left_predictions[sample.sample_id]), _outcome(sample, right_predictions[sample.sample_id])) for sample in samples]
    point = {
        "top1_delta": sum(left[0] - right[0] for left, right in paired) / len(paired),
        "top3_delta": sum(left[1] - right[1] for left, right in paired) / len(paired),
        "mrr_delta": sum(left[2] - right[2] for left, right in paired) / len(paired),
    }
    rng = random.Random(seed)
    distributions = {key: [] for key in point}
    for _ in range(resamples):
        selected = [paired[rng.randrange(len(paired))] for _ in paired]
        distributions["top1_delta"].append(sum(left[0] - right[0] for left, right in selected) / len(selected))
        distributions["top3_delta"].append(sum(left[1] - right[1] for left, right in selected) / len(selected))
        distributions["mrr_delta"].append(sum(left[2] - right[2] for left, right in selected) / len(selected))
    intervals: dict[str, list[float]] = {}
    for key, values in distributions.items():
        values.sort()
        intervals[key + "_95_ci"] = [values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]]
    return {"incident_count": len(samples), "resamples": resamples, "seed": seed, "point_estimate": point, "confidence_intervals": intervals}


def markdown_report(payload: Mapping[str, Any]) -> str:
    """Render a compact human-readable report without hiding raw JSON."""
    lines = [
        "# ClinWeave Checkpoint 2.5C Final Evaluation",
        "",
        f"Primary horizon: **{payload.get('primary_horizon_seconds', 60)} seconds**.",
        "Held-out results are incident-level; 20s and 40s are secondary horizons.",
        "",
        "| Model | Horizon | Top-1 | Top-3 | MRR | Incidents |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for result in payload.get("results", []):
        metrics = result.get("metrics", {})
        lines.append(
            f"| {result.get('model_id')} | {result.get('horizon_seconds')} | "
            f"{metrics.get('top1_accuracy', 'n/a')} | {metrics.get('top3_accuracy', 'n/a')} | "
            f"{metrics.get('mean_reciprocal_rank', 'n/a')} | {metrics.get('incident_count', 'n/a')} |"
        )
    lines.extend([
        "",
        "## Interpretation limits",
        "",
        "The test partition contains 21 synthetic incidents per horizon. Results are "
        "not evidence of production clinical performance. The prepared normalization "
        "was fitted once on all training baselines, so internal CV and final results "
        "inherit that documented preprocessing caveat. Model selection and threshold "
        "adjustment are prohibited at this boundary.",
        "",
    ])
    return "\n".join(lines)


__all__ = ["metric_confidence_intervals", "paired_incident_bootstrap", "wilson_interval", "markdown_report"]
