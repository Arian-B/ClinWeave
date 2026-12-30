"""Synthetic CPU smoke test for the optional GATv2-GRU model.

This script intentionally does not open the prepared dataset or train on real
incidents.  It verifies tensor shapes, variable-length padding and gradients.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from clinweave.ml.evaluation import PreparedGraphStep, PreparedLabel, PreparedSample
from clinweave.ml.gat_gru import GATv2GRUConfig, GATv2GRURCA
from clinweave.ml.inventory import SERVICES
from clinweave.ml.tensor_adapter import collate_temporal_samples


UTC = timezone.utc


def _step(start: datetime, value: float, *, edge: bool) -> PreparedGraphStep:
    values = [[0.0] * 30 for _ in SERVICES]
    masks = [[False] * 30 for _ in SERVICES]
    values[4][11] = value
    masks[4][11] = True
    edge_index = ((3,), (4,)) if edge else ((), ())
    edge_values = ((1.0, 2.0, 0.5),) if edge else ()
    edge_masks = ((True, True, True),) if edge else ()
    edge_features = ((1.0, 2.0, 0.5, 1.0, 1.0, 1.0),) if edge else ()
    return PreparedGraphStep(
        node_features=tuple(tuple(row + [1.0 if item else 0.0 for item in mask]) for row, mask in zip(values, masks)),
        node_values=tuple(tuple(row) for row in values),
        node_masks=tuple(tuple(row) for row in masks),
        observed_node_mask=(True, True, True, True, True, True, True),
        edge_index=edge_index,
        edge_features=edge_features,
        edge_values=edge_values,
        edge_masks=edge_masks,
        window_start_utc=start,
        window_end_utc=start + timedelta(seconds=20),
        analysis_cutoff_utc=start + timedelta(seconds=20),
    )


def _sample(sample_id: str, steps: tuple[PreparedGraphStep, ...], horizon: int) -> PreparedSample:
    return PreparedSample(
        sample_id=sample_id,
        incident_id=f"incident-{sample_id}",
        split="validation",
        horizon_seconds=horizon,
        incident_trigger_utc=steps[0].window_start_utc,
        cutoff_utc=steps[-1].window_end_utc,
        model_sequence=steps,
        label=PreparedLabel(sample_id, "snapshot-1", "lab", 4, True, "http_503", 1.0),
        baseline_snapshot_ids=(),
        incident_snapshot_ids=tuple(f"snapshot-{index}" for index in range(len(steps))),
    )


def main() -> int:
    start = datetime(2027, 1, 1, tzinfo=UTC)
    samples = (
        _sample("short", (_step(start, 1.0, edge=True),), 20),
        _sample("long", (_step(start, 2.0, edge=True), _step(start + timedelta(seconds=20), 3.0, edge=False)), 40),
    )
    batch = collate_temporal_samples(samples)
    model = GATv2GRURCA(GATv2GRUConfig(dropout=0.0, random_seed=20270107))
    model.train()
    logits = model(batch)
    loss = logits.square().mean()
    loss.backward()
    print({
        "logits_shape": list(logits.shape),
        "sequence_lengths": batch.sequence_lengths.tolist(),
        "time_padding_mask": batch.time_padding_mask.tolist(),
        "dynamic_edge_counts": [int(graph.edge_index.shape[1]) for graph in batch.graphs],
        "parameter_count": model.parameter_count(),
        "backward": True,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
