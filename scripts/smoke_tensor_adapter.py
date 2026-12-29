"""Report optional PyTorch/PyG tensor shapes without training a model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from clinweave.ml.evaluation import PreparedDatasetReader
from clinweave.ml.tensor_adapter import collate_temporal_samples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/ml_datasets/clinweave-final-001-2-1E"))
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--max-incidents", type=int, default=2)
    args = parser.parse_args()
    if args.max_incidents <= 0:
        raise ValueError("--max-incidents must be positive")
    reader = PreparedDatasetReader(args.dataset)
    samples = reader.load(args.split)
    incident_ids = sorted({sample.incident_id for sample in samples})[:args.max_incidents]
    selected = tuple(sample for sample in samples if sample.incident_id in incident_ids)
    batch = collate_temporal_samples(selected)
    report = {
        "split": args.split,
        "sample_count": len(selected),
        "batch_size": batch.batch_size,
        "max_time": batch.max_time,
        "time_padding_mask_shape": list(batch.time_padding_mask.shape),
        "time_padding_mask": batch.time_padding_mask.tolist(),
        "sequence_lengths": batch.sequence_lengths.tolist(),
        "step_graphs": [
            {
                "sample_indices": indices.tolist(),
                "x_shape": list(graph.x.shape),
                "edge_index_shape": list(graph.edge_index.shape),
                "edge_attr_shape": list(graph.edge_attr.shape),
                "edge_count": int(graph.edge_index.shape[1]),
            }
            for graph, indices in zip(batch.graphs, batch.step_sample_indices)
        ],
        "test_loaded": False,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
