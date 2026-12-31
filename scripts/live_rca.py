"""Run bounded label-free RCA against the local live telemetry APIs."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from clinweave.ml.evaluation import HORIZONS_SECONDS
from clinweave.ml.normalization import NormalizationStats
from clinweave.rca import LiveRCAConfig, LiveRCAService, LiveTelemetryCollector, OperationalRCAEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=Path("artifacts/model_registry/checkpoint-2-5C-successor"))
    parser.add_argument("--normalization", type=Path, default=Path("artifacts/ml_datasets/clinweave-final-001-2-1E/normalization/training_baseline_stats.json"))
    parser.add_argument("--model", choices=("gatv2-gru", "xgboost-ranker"), default="gatv2-gru")
    parser.add_argument("--incident-id", required=True, help="operational identifier; not a ground-truth scenario label")
    parser.add_argument("--trigger-utc", help="timezone-aware external trigger; defaults to current UTC")
    parser.add_argument("--horizon", type=int, choices=HORIZONS_SECONDS, default=20)
    parser.add_argument("--baseline-windows", type=int, choices=(0, 1, 2, 3), default=3)
    parser.add_argument("--prometheus-url", default="http://127.0.0.1:9090")
    parser.add_argument("--tempo-url", default="http://127.0.0.1:3200")
    parser.add_argument("--loki-url", default="http://127.0.0.1:3100")
    parser.add_argument("--timeout-seconds", type=float, default=5.0)
    parser.add_argument("--ingestion-wait-seconds", type=float, default=30.0)
    parser.add_argument("--poll-interval-seconds", type=float, default=2.0)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--query-padding-seconds", type=float, default=15.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-explain", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    trigger = args.trigger_utc or datetime.now(timezone.utc).isoformat()
    normalizer = NormalizationStats.load(args.normalization)
    engine = OperationalRCAEngine.from_registry(args.registry, model_id=args.model, repo_root=PROJECT_ROOT)
    collector = LiveTelemetryCollector(
        LiveRCAConfig(
            prometheus_url=args.prometheus_url,
            tempo_url=args.tempo_url,
            loki_url=args.loki_url,
            request_timeout_seconds=args.timeout_seconds,
            ingestion_wait_seconds=args.ingestion_wait_seconds,
            poll_interval_seconds=args.poll_interval_seconds,
            max_collection_attempts=args.max_attempts,
            query_padding_seconds=args.query_padding_seconds,
            baseline_window_count=args.baseline_windows,
        )
    )
    service = LiveRCAService(engine, normalizer, collector)
    result = service.infer(
        incident_id=args.incident_id,
        incident_trigger_utc=trigger,
        horizon_seconds=args.horizon,
        explain=not args.no_explain,
    )
    result.save(args.output)
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
