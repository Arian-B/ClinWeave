from __future__ import annotations

import json

from clinweave.graph.dataset import _build_snapshots_with_audit, build_snapshot, build_snapshots, feature_schema
from clinweave.graph.telemetry import audit_phase, counter_delta, extract_trace_edges, iter_trace_spans, parse_utc


def _span(span_id: str, kind: str, parent: str = "", start: int = 10, status: int = 200) -> dict:
    return {
        "spanId": span_id,
        "parentSpanId": parent,
        "kind": kind,
        "startTimeUnixNano": str(start * 1_000_000_000),
        "endTimeUnixNano": str((start + 1) * 1_000_000_000),
        "attributes": [{"key": "http.status_code", "value": {"intValue": str(status)}}],
    }


def _trace(trace_id: str, spans: list[dict]) -> dict:
    return {
        "trace_id": trace_id,
        "response": {
            "batches": [
                {
                    "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "gateway"}}]},
                    "scopeSpans": [{"spans": [span for span in spans if span.get("service", "gateway") == "gateway"]}],
                },
                {
                    "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "auth"}}]},
                    "scopeSpans": [{"spans": [span for span in spans if span.get("service") == "auth"]}],
                },
            ]
        },
    }


def test_edge_direction_comes_from_client_parent_to_server_child() -> None:
    client = _span("client", "SPAN_KIND_CLIENT")
    client["service"] = "gateway"
    server = _span("server", "SPAN_KIND_SERVER", parent="client")
    server["service"] = "auth"

    nodes, edges = extract_trace_edges([_trace("trace-1", [client, server])])

    assert nodes == {"gateway", "auth"}
    assert [(edge["source"], edge["target"]) for edge in edges] == [("gateway", "auth")]


def test_cross_trace_parent_ids_do_not_create_edges() -> None:
    client = _span("shared", "SPAN_KIND_CLIENT")
    client["service"] = "gateway"
    server = _span("server", "SPAN_KIND_SERVER", parent="shared")
    server["service"] = "auth"

    client_trace = _trace("trace-1", [client])
    server_trace = _trace("trace-2", [server])

    _, edges = extract_trace_edges([client_trace, server_trace])

    assert edges == []


def test_graph_loading_deduplicates_trace_ids_with_missing_leading_zero() -> None:
    short_id = "1234567890abcdef1234567890abcde"
    full_id = "0" + short_id
    client = _span("client", "SPAN_KIND_CLIENT", start=1)
    client["service"] = "gateway"
    server = _span("server", "SPAN_KIND_SERVER", parent="client", start=1)
    server["service"] = "auth"
    incident = {
        "phases": [{
            "name": "baseline",
            "start": 0.0,
            "end": 20.0,
            "observations": [],
            "prometheus": {"data": {"result": []}},
            "tempo": {
                "traces": [
                    _trace(short_id, [client, server]),
                    _trace(full_id, [client, server]),
                ]
            },
            "loki": {"queries": []},
        }]
    }

    snapshot = build_snapshot(incident, [], {"gateway", "auth"}, 0.0, 10.0)
    auth = next(node for node in snapshot["graph"]["nodes"] if node["id"] == "auth")

    assert auth["features"]["trace_count"] == 1.0
    assert auth["features"]["span_count"] == 1.0


def test_timestamp_window_is_half_open() -> None:
    at_start = _span("client-start", "SPAN_KIND_CLIENT", start=10)
    at_start["service"] = "gateway"
    child_start = _span("server-start", "SPAN_KIND_SERVER", parent="client-start", start=10)
    child_start["service"] = "auth"
    at_end = _span("client-end", "SPAN_KIND_CLIENT", start=20)
    at_end["service"] = "gateway"
    child_end = _span("server-end", "SPAN_KIND_SERVER", parent="client-end", start=20)
    child_end["service"] = "auth"

    _, edges = extract_trace_edges([_trace("trace-1", [at_start, child_start, at_end, child_end])], 10, 20)

    assert len(edges) == 1
    assert edges[0]["client_span_id"] == "client-start"


def test_counter_reset_is_explicit() -> None:
    reset = counter_delta([(1.0, 12.0), (2.0, 3.0)])
    normal = counter_delta([(1.0, 3.0), (2.0, 12.0)])

    assert reset == {"value": 3.0, "observed": True, "reset": True, "reason": "counter_reset"}
    assert normal["value"] == 9.0
    assert not normal["reset"]


def test_missing_node_measurements_have_false_masks() -> None:
    client = _span("client", "SPAN_KIND_CLIENT")
    client["service"] = "gateway"
    server = _span("server", "SPAN_KIND_SERVER", parent="client")
    server["service"] = "auth"
    incident = {
        "phases": [{
            "name": "baseline",
            "start": 0.0,
            "end": 30.0,
            "observations": [],
            "prometheus": {"data": {"result": []}},
            "tempo": {"traces": [_trace("trace-1", [client, server])]},
            "loki": {"queries": []},
        }]
    }

    snapshot = build_snapshot(
        incident,
        list(iter_trace_spans(_trace("trace-1", [client, server]))),
        {"gateway", "auth"},
        0.0,
        10.0,
    )

    gateway = next(node for node in snapshot["graph"]["nodes"] if node["id"] == "gateway")
    assert gateway["features"]["request_rate"] is None
    assert gateway["feature_mask"]["request_rate"] is False
    assert {node["id"] for node in snapshot["graph"]["nodes"]} == {"gateway", "auth"}


def test_audit_uses_actual_log_correlation_ids_and_trace_ids() -> None:
    correlation_id = "corr-1"
    body = json.dumps({"correlation_id": correlation_id, "trace_id": "trace-1", "service_name": "gateway"})
    phase = {
        "name": "fault-active",
        "observations": [{"correlation_id": correlation_id}, {"correlation_id": "corr-missing"}],
        "loki": {"queries": [{"response": {"data": {"result": [{"stream": {}, "values": [["1", body]]}]}}}]},
        "tempo": {"traces": [{"trace_id": "trace-1", "response": {"batches": []}}]},
    }

    report = audit_phase(phase)

    assert report["status"] == "partial"
    assert report["missing_log_correlation_ids"] == ["corr-missing"]
    assert report["missing_trace_correlation_ids"] == ["corr-1", "corr-missing"]
    assert report["incomplete_trace_ids"] == ["trace-1"]


def test_feature_schema_excludes_labels_and_run_identifiers() -> None:
    schema = feature_schema()
    rendered = json.dumps(schema).lower()

    assert "target_service" in rendered
    assert "fault_type" in rendered
    assert "run_id" in rendered
    assert "target_service" not in schema["node_features"]
    assert "fault_type" not in schema["edge_features"]


def _metric_incident(request_values, error_values=None, end=20.0):
    results = [{
        "metric": {"__name__": "clinweave_http_requests_total", "service": "auth", "route": "/x", "status": "200"},
        "values": [[str(timestamp), str(value)] for timestamp, value in request_values],
    }]
    if error_values is not None:
        results.append({
            "metric": {"__name__": "clinweave_http_errors_total", "service": "auth", "route": "/x", "status": "503"},
            "values": [[str(timestamp), str(value)] for timestamp, value in error_values],
        })
    return {
        "phases": [{
            "name": "baseline", "start": 0.0, "end": end, "observations": [],
            "prometheus": {"data": {"result": results}},
            "tempo": {"traces": []}, "loki": {"queries": []},
        }]
    }


def test_healthy_observed_requests_have_explicit_zero_error_rate() -> None:
    snapshot = build_snapshot(_metric_incident([(0, 10), (10, 15)]), [], {"auth"}, 0.0, 10.0)
    node = snapshot["graph"]["nodes"][0]
    assert node["features"]["request_rate"] == 0.5
    assert node["features"]["error_rate"] == 0.0
    assert node["feature_mask"]["error_rate"] is True
    assert node["feature_provenance"]["error_rate"] == "prometheus_error_counter_absence_with_observed_requests"


def test_injected_error_counter_produces_status_supported_error_rate() -> None:
    incident = _metric_incident([(0, 10), (10, 15)], [(0, 0), (10, 2)])
    node = build_snapshot(incident, [], {"auth"}, 0.0, 10.0)["graph"]["nodes"][0]
    assert node["features"]["request_rate"] == 0.5
    assert node["features"]["error_rate"] == 0.4
    assert node["feature_provenance"]["error_rate"] == "prometheus_error_counter_delta"


def test_sparse_counter_sample_after_window_boundary_is_excluded() -> None:
    incident = _metric_incident([(0, 10), (10.001, 14)])
    node = build_snapshot(incident, [], {"auth"}, 0.0, 10.0)["graph"]["nodes"][0]
    assert node["features"]["request_rate"] is None
    assert node["feature_mask"]["request_rate"] is False


def test_counter_alignment_uses_samples_at_or_before_snapshot_cutoff() -> None:
    incident = _metric_incident([(0, 10), (10.0, 14)])
    node = build_snapshot(incident, [], {"auth"}, 0.0, 10.0)["graph"]["nodes"][0]

    assert node["features"]["request_rate"] == 0.4
    assert node["feature_mask"]["request_rate"] is True


def test_server_span_rates_are_separate_and_provenanced() -> None:
    server = _span("server", "SPAN_KIND_SERVER", start=1, status=503)
    server["service"] = "auth"
    snapshot = build_snapshot(_metric_incident([], None), list(iter_trace_spans(_trace("trace-1", [server]))), {"auth"}, 0.0, 10.0)
    node = snapshot["graph"]["nodes"][0]
    assert node["features"]["request_rate"] is None
    assert node["features"]["server_span_request_rate"] == 0.1
    assert node["features"]["server_span_error_rate"] == 1.0
    assert node["feature_provenance"]["server_span_error_rate"] == "tempo_server_span_status_codes"


def test_baseline_relative_features_are_causal() -> None:
    server = _span("server", "SPAN_KIND_SERVER", start=1, status=200)
    server["service"] = "auth"
    incident = _metric_incident([(0, 0), (10, 10), (20, 30), (30, 60), (40, 100)], end=40.0)
    incident["phases"][0]["tempo"] = {"traces": [_trace("trace-1", [server])]}
    incident["phases"][0]["name"] = "baseline"
    snapshots = build_snapshots(incident, window_seconds=10.0)
    assert snapshots[0]["graph"]["nodes"][0]["features"]["baseline_delta_request_rate"] is None
    assert snapshots[1]["graph"]["nodes"][0]["features"]["baseline_delta_request_rate"] is not None


def test_counter_alignment_respects_explicit_analysis_cutoff() -> None:
    incident = _metric_incident([(0, 10), (10.001, 14)], end=20.0)
    snapshot = build_snapshot(incident, [], {"auth"}, 0.0, 10.0, analysis_cutoff=10.0)
    node = snapshot["graph"]["nodes"][0]

    assert node["features"]["request_rate"] is None
    assert node["feature_mask"]["request_rate"] is False


def test_snapshot_default_cutoff_is_its_window_end() -> None:
    incident = _metric_incident([(0, 10), (10.001, 14), (20, 30)], end=30.0)
    snapshot = build_snapshot(incident, [], {"auth"}, 0.0, 10.0, analysis_cutoff=30.0)
    node = snapshot["graph"]["nodes"][0]

    assert node["features"]["request_rate"] is None
    assert node["feature_mask"]["request_rate"] is False
    assert snapshot["metadata"]["analysis_cutoff_utc"].startswith("1970-01-01T00:00:10")


def test_counter_alignment_does_not_consume_a_later_phase() -> None:
    result = {
        "metric": {"__name__": "clinweave_http_requests_total", "service": "auth", "route": "/x", "status": "200"},
        "values": [["0", "10"], ["10.001", "100"]],
    }
    incident = {
        "phases": [
            {"name": "baseline", "start": 0.0, "end": 10.0, "observations": [], "prometheus": {"data": {"result": [result]}}, "tempo": {"traces": []}, "loki": {"queries": []}},
            {"name": "fault-active", "start": 10.001, "end": 20.0, "observations": [], "prometheus": {"data": {"result": [result]}}, "tempo": {"traces": []}, "loki": {"queries": []}},
        ]
    }
    snapshot = build_snapshot(incident, [], {"auth"}, 0.0, 10.0)
    node = snapshot["graph"]["nodes"][0]

    assert node["features"]["request_rate"] is None
    assert node["feature_mask"]["request_rate"] is False


def test_graph_windows_are_phase_contained_and_residuals_are_audited() -> None:
    incident = {
        "phases": [
            {"name": "baseline", "start": 0.0, "end": 59.5, "observations": [], "prometheus": {"data": {"result": []}}, "tempo": {"traces": []}, "loki": {"queries": []}},
            {"name": "fault-active", "start": 60.25, "end": 119.75, "observations": [], "prometheus": {"data": {"result": []}}, "tempo": {"traces": []}, "loki": {"queries": []}},
            {"name": "recovery", "start": 120.0, "end": 180.0, "observations": [], "prometheus": {"data": {"result": []}}, "tempo": {"traces": []}, "loki": {"queries": []}},
        ]
    }

    snapshots, audit = _build_snapshots_with_audit(incident, window_seconds=20.0)

    assert len(snapshots) == 7
    assert all(snapshot["metadata"]["phase"] in {"baseline", "fault-active", "recovery"} for snapshot in snapshots)
    assert all(snapshot["metadata"]["phase"] is not None for snapshot in snapshots)
    assert all(
        parse_utc(snapshot["window_end_utc"]).timestamp() <= next(
            phase["end"] for phase in incident["phases"] if phase["name"] == snapshot["metadata"]["phase"]
        )
        for snapshot in snapshots
    )
    assert audit["phase_none_snapshot_count"] == 0
    assert audit["incomplete_windows_skipped"] == 2
    assert len(audit["transition_intervals"]) == 2
    assert audit["phases"][0]["residual_seconds"] == 19.5


def test_valid_sixty_second_phase_produces_three_complete_windows() -> None:
    incident = {
        "phases": [{
            "name": "baseline",
            "start": 0.0,
            "end": 60.0,
            "observations": [],
            "prometheus": {"data": {"result": []}},
            "tempo": {"traces": []},
            "loki": {"queries": []},
        }]
    }

    snapshots, audit = _build_snapshots_with_audit(incident, window_seconds=20.0)

    assert len(snapshots) == 3
    assert audit["phases"][0]["full_window_count"] == 3
    assert audit["phases"][0]["residual_seconds"] == 0.0


def test_graph_snapshot_features_do_not_contain_ground_truth_fields() -> None:
    snapshot = build_snapshot(_metric_incident([(0, 10), (10, 15)]), [], {"auth"}, 0.0, 10.0)
    forbidden = {"target_service", "fault_type", "severity", "phase", "scenario_id", "run_id"}
    for node in snapshot["graph"]["nodes"]:
        assert forbidden.isdisjoint(node["features"])
        assert forbidden.isdisjoint(node["feature_mask"])
        assert forbidden.isdisjoint(node["feature_provenance"])
