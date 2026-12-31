from datetime import datetime, timedelta, timezone
import json

from clinweave.ml.contracts import ALL_EDGE_FEATURES, NODE_FEATURES
from clinweave.ml.evaluation import RCAOutput
from clinweave.ml.inventory import SERVICES
from clinweave.ml.normalization import FeatureStatistic, NormalizationStats
from clinweave.rca import (
    LiveRCAConfig,
    LiveRCAService,
    LiveTelemetryCollector,
    OperationalRCAEngine,
)


UTC = timezone.utc
TRIGGER = datetime(2027, 1, 1, tzinfo=UTC)
TRACE_ID = "0123456789abcdef0123456789abcdef"


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeClient:
    def __init__(self, *args, **kwargs):
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def get(self, url, params):
        self.calls.append((url, params))
        if "9090" in url:
            start = float(params["start"])
            values = [[start + index * 5, str(index)] for index in range(50)]
            return FakeResponse({"status": "success", "data": {"result": [{"metric": {"__name__": "clinweave_http_requests_total", "service": "lab"}, "values": values}]}})
        if "loki" in url:
            body = json.dumps({
                "timestamp_utc": (TRIGGER + timedelta(seconds=1)).isoformat(),
                "correlation_id": "live-correlation",
                "trace_id": TRACE_ID,
                "service_name": "lab",
                "operation": "workflow_complete",
                "status": 200,
                "duration_ms": 4.0,
            })
            return FakeResponse({"status": "success", "data": {"result": [{"stream": {"service_name": "lab"}, "values": [[str(int((TRIGGER + timedelta(seconds=1)).timestamp() * 1e9)), body]]}]}})
        if "/api/search" in url:
            return FakeResponse({"traces": [{"traceID": TRACE_ID}]})
        if "/api/traces/" in url:
            def span(span_id, service, kind, parent="", start=1):
                return {
                    "spanId": span_id,
                    "parentSpanId": parent,
                    "kind": kind,
                    "startTimeUnixNano": int((TRIGGER + timedelta(seconds=start)).timestamp() * 1e9),
                    "endTimeUnixNano": int((TRIGGER + timedelta(seconds=start + 0.01)).timestamp() * 1e9),
                    "attributes": [{"key": "clinweave.correlation_id", "value": {"stringValue": "live-correlation"}}, {"key": "http.status_code", "value": {"intValue": 200}}],
                }
            return FakeResponse({"batches": [
                {"resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "gateway"}}]}, "scopeSpans": [{"spans": [span("client", "gateway", 3)]}]},
                {"resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "lab"}}]}, "scopeSpans": [{"spans": [span("server", "lab", 2, "client")] }]},
            ]})
        raise AssertionError(url)


class EmptyClient(FakeClient):
    def get(self, url, params):
        self.calls.append((url, params))
        if "9090" in url:
            return FakeResponse({"status": "success", "data": {"result": []}})
        if "loki" in url:
            return FakeResponse({"status": "success", "data": {"result": []}})
        if "/api/search" in url:
            return FakeResponse({"traces": []})
        return FakeResponse({"batches": []})


def _normalizer():
    node = {name: FeatureStatistic(0.0, 1.0, True, None, 1, 0) for name in NODE_FEATURES}
    edge = {name: FeatureStatistic(0.0, 1.0, True, None, 1, 0) for name in ALL_EDGE_FEATURES}
    return NormalizationStats(
        schema_version="test", inventory_version="1.0", node_feature_names=NODE_FEATURES,
        edge_feature_names=ALL_EDGE_FEATURES, node_stats=node, edge_stats=edge,
        fitting_scope="training_incident_baseline_only", training_split="train", method="test",
        epsilon=1e-8, source_incident_ids=("train-1",), deduplicated_baseline_snapshot_count=3, fit_sample_count=1,
    )


class FakeXGB:
    def predict(self, view):
        scores = []
        for service_index in range(len(SERVICES)):
            scores.append(sum(step.node_values[service_index][0] for step in view.model_sequence if step.node_masks[service_index][0]))
        return RCAOutput(tuple(scores))


def _collector(client_type=FakeClient):
    return LiveTelemetryCollector(
        LiveRCAConfig(ingestion_wait_seconds=0, max_collection_attempts=1, poll_interval_seconds=1),
        client_factory=client_type,
    )


def _service(client_type=FakeClient):
    engine = OperationalRCAEngine("xgboost-ranker", FakeXGB(), {"model_id": "xgboost-ranker", "scores_are_probabilities": False})
    return LiveRCAService(engine, _normalizer(), _collector(client_type))


def test_live_collection_uses_all_three_telemetry_apis_and_independent_tempo_discovery():
    collection = _collector().collect(TRIGGER, 20)
    assert collection.quality["status"] == "complete"
    assert collection.observed_correlation_ids == ("live-correlation",)
    assert collection.observed_trace_ids == (TRACE_ID,)
    assert collection.quality["missing_modalities"] == []
    assert collection.collection_latency_seconds >= 0
    assert collection.modality_latency_seconds["tempo"] >= 0


def test_live_tempo_discovery_uses_correlation_attributes_and_loki_paging():
    client = FakeClient()
    collector = LiveTelemetryCollector(
        LiveRCAConfig(
            ingestion_wait_seconds=0,
            max_collection_attempts=1,
            poll_interval_seconds=1,
            loki_page_seconds=20,
        ),
        client_factory=lambda **kwargs: client,
    )

    collection = collector.collect(TRIGGER, 20)

    tempo_searches = [params for url, params in client.calls if "/api/search" in url]
    assert any("span.clinweave.correlation_id" in params["q"] for params in tempo_searches)
    assert collection.quality["query_limits"]["loki_page_seconds"] == 20
    assert collection.quality["loki_log_count"] == 1


def test_live_service_builds_stable_causal_windows_and_separates_latencies(tmp_path):
    result = _service().infer(incident_id="live-input", incident_trigger_utc=TRIGGER, horizon_seconds=20)
    assert len(result.graph_snapshots) == 4
    assert result.graph_window_audit["phase_none_snapshot_count"] == 0
    assert len(result.inference_result.ranked_services) == 7
    assert result.collection.query_end_utc == TRIGGER + timedelta(seconds=20)
    assert result.collection.quality["query_padding_before_seconds"] == 15.0
    assert result.inference_latency_seconds >= 0
    path = tmp_path / "live.json"
    result.save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["live_collection"]["query_padding_is_collection_only"] is True
    assert payload["observed_workflow_evidence"]
    assert payload["observed_dependency_evidence"]
    assert payload["observed_workflow_evidence"][0]["duration_ms"] == 4.0
    assert payload["observed_workflow_evidence"][0]["trace_id"] == TRACE_ID


def test_live_missing_telemetry_is_bounded_and_explicit():
    result = _service(EmptyClient).infer(incident_id="partial-live", incident_trigger_utc=TRIGGER, horizon_seconds=20, explain=False)
    assert result.collection.quality["status"] == "partial"
    assert set(result.collection.quality["missing_modalities"]) == {"prometheus", "loki", "tempo"}
    assert result.collection.quality["actionable_rca"] is False
    assert result.inference_result.telemetry_coverage.quality_status == "partial"
    assert all(not item for item in result.observed_dependency_evidence)
