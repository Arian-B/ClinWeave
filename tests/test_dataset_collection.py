from __future__ import annotations

import asyncio
import json

from scripts.dataset_collection import (
    correlation_coverage,
    collect_phase,
    deduplicate_tempo_traces,
    log_entries,
    loki_query,
    prometheus_query,
    quality_report,
    tempo_query,
    trace_ids_from_logs,
    write_phase_collection,
)
from scripts.workload_generator import WorkloadConfig, run_workload


class FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200) -> None:
        self.payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self.payload


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def get(self, url: str, params: dict) -> FakeResponse:
        self.calls.append((url, params))
        if "/query_range" in url and "loki" not in url:
            return FakeResponse({"status": "success", "data": {"result": [{"metric": {"service": "lab"}, "values": []}]}})
        if "loki" in url:
            correlation_id = params["query"].split('"')[-2]
            body = json.dumps({"correlation_id": correlation_id, "trace_id": "trace-1"})
            return FakeResponse({"status": "success", "data": {"result": [{"stream": {"service_name": "lab"}, "values": [["1", body]]}]}})
        if "/api/traces/" in url:
            return FakeResponse({"batches": [{"scopeSpans": [{"spans": [{"spanId": "span-1"}]}]}]})
        return FakeResponse({"traces": []})


def test_run_scoped_correlation_ids_are_unique_and_seeded(monkeypatch) -> None:
    class FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args) -> None:
            return None

        async def post(self, path, json, headers):
            return type("Response", (), {"status_code": 200, "text": ""})()

    monkeypatch.setattr("scripts.workload_generator.httpx.AsyncClient", FakeAsyncClient)
    config = WorkloadConfig(
        "http://test",
        2,
        1,
        {"patient-registration": 1, "laboratory-request": 0, "pharmacy-request": 0, "billing": 0},
        7,
        run_id="run-a",
    )
    first = asyncio.run(run_workload(config))
    second = asyncio.run(run_workload(config))
    assert [item.correlation_id for item in first] == [item.correlation_id for item in second]
    assert len({item.correlation_id for item in first}) == len(first)
    other = asyncio.run(run_workload(WorkloadConfig(**{**config.__dict__, "run_id": "run-b"})))
    assert {item.correlation_id for item in first}.isdisjoint(item.correlation_id for item in other)


def test_telemetry_queries_use_phase_windows_and_workflow_correlations() -> None:
    client = FakeClient()
    start = "2026-12-24T10:00:00+00:00"
    end = "2026-12-24T10:01:00+00:00"
    prometheus_query(client, start, end)
    raw_loki = loki_query(client, start, end, ["corr-1"])
    entries = log_entries(raw_loki)
    assert trace_ids_from_logs(entries) == ["trace-1"]
    tempo_query(client, start, end, ["trace-1"])
    assert any("query_range" in url for url, _ in client.calls)
    assert any(params.get("query") == '{service_name=~".+"} |= "corr-1"' for url, params in client.calls if "loki" in url)


def test_quality_report_marks_missing_and_incomplete_telemetry() -> None:
    report = quality_report(
        {"phase": "fault-active", "started_at_utc": "2026-12-24T10:00:00+00:00", "ended_at_utc": "2026-12-24T10:01:00+00:00"},
        [{"correlation_id": "corr-1"}],
        {"data": {"result": []}},
        {"queries": []},
        {"traces": [{"trace_id": "trace-1", "response": {"batches": []}}]},
        [],
    )
    assert report["status"] == "partial"
    assert any("missing" in issue or "no" in issue or "incomplete" in issue for issue in report["issues"])


def test_collect_phase_records_bounded_attempt_metadata() -> None:
    client = FakeClient()
    phase = {"phase": "baseline", "started_at_utc": "2026-12-24T10:00:00+00:00", "ended_at_utc": "2026-12-24T10:01:00+00:00"}
    raw, metadata = collect_phase(
        client,
        phase,
        [{"correlation_id": "corr-1"}],
        ingestion_wait_seconds=0,
        poll_interval_seconds=1,
    )
    assert raw["loki"]["queries"]
    assert metadata["attempt_count"] == 1
    assert metadata["quality"]["status"] in {"complete", "partial"}


def test_tempo_retrieval_batches_and_deduplicates_more_than_one_hundred_ids() -> None:
    client = FakeClient()
    trace_ids = [f"trace-{index}" for index in range(150)] + ["trace-1", "trace-149"]

    payload = tempo_query(
        client,
        "2026-12-24T10:00:00+00:00",
        "2026-12-24T10:01:00+00:00",
        trace_ids,
        limit=200,
        batch_size=40,
    )

    assert payload["requested_trace_count"] == 150
    assert payload["collected_trace_count"] == 150
    assert payload["tempo_batch_count"] == 4
    assert payload["truncated"] is False
    assert sum("/api/traces/" in url for url, _ in client.calls) == 150


def test_tempo_retrieval_reports_explicit_truncation() -> None:
    client = FakeClient()
    payload = tempo_query(
        client,
        "2026-12-24T10:00:00+00:00",
        "2026-12-24T10:01:00+00:00",
        [f"trace-{index}" for index in range(105)],
        limit=100,
        batch_size=100,
    )

    assert payload["truncated"] is True
    assert payload["selected_trace_count"] == 100
    assert payload["truncated_trace_ids"] == [f"trace-{index}" for index in range(100, 105)]


def test_tempo_trace_ids_with_missing_leading_zero_are_deduplicated() -> None:
    short_id = "1234567890abcdef1234567890abcde"
    full_id = "0" + short_id
    client = FakeClient()

    payload = tempo_query(
        client,
        "2026-12-24T10:00:00+00:00",
        "2026-12-24T10:01:00+00:00",
        [short_id, full_id],
    )

    assert payload["requested_trace_count"] == 1
    assert payload["collected_trace_count"] == 1
    assert sum("/api/traces/" in url for url, _ in client.calls) == 1
    assert len(deduplicate_tempo_traces([
        {"trace_id": short_id, "response": {}},
        {"trace_id": full_id, "response": {}},
    ])) == 1


def test_tempo_discovery_is_independent_of_partial_loki_results() -> None:
    class IndependentTempoClient(FakeClient):
        def get(self, url: str, params: dict) -> FakeResponse:
            self.calls.append((url, params))
            if "/api/search" in url:
                correlation_id = params["q"].split('"')[1]
                return FakeResponse({"traces": [{"traceID": f"tempo-{correlation_id}"}]})
            if "/api/traces/" in url:
                trace_id = url.rsplit("/", 1)[-1]
                correlation_id = trace_id.removeprefix("tempo-")
                return FakeResponse(
                    {
                        "batches": [
                            {
                                "scopeSpans": [
                                    {
                                        "spans": [
                                            {
                                                "spanId": "server-1",
                                                "attributes": [
                                                    {
                                                        "key": "clinweave.correlation_id",
                                                        "value": {"stringValue": correlation_id},
                                                    }
                                                ],
                                            }
                                        ]
                                    }
                                ]
                            }
                        ]
                    }
                )
            return FakeResponse({"status": "success", "data": {"result": []}})

    client = IndependentTempoClient()
    tempo = tempo_query(
        client,
        "2026-12-24T10:00:00+00:00",
        "2026-12-24T10:01:00+00:00",
        [],
        correlation_ids=["corr-1", "corr-2"],
    )
    coverage = correlation_coverage(
        [{"correlation_id": "corr-1"}, {"correlation_id": "corr-2"}],
        {"queries": []},
        tempo,
    )

    assert tempo["requested_correlation_ids"] == ["corr-1", "corr-2"]
    assert tempo["failed_correlation_ids"] == []
    assert coverage["trace_correlation_count"] == 2
    assert coverage["missing_trace_correlation_ids"] == []
    assert sum("/api/search" in url for url, _ in client.calls) == 2


def test_collection_padding_is_telemetry_only_and_recorded() -> None:
    client = FakeClient()
    phase = {"phase": "baseline", "started_at_utc": "2026-12-24T10:00:00+00:00", "ended_at_utc": "2026-12-24T10:01:00+00:00"}
    _, metadata = collect_phase(
        client,
        phase,
        [{"correlation_id": "corr-1"}],
        ingestion_wait_seconds=0,
        query_padding_seconds=7,
    )

    assert metadata["phase_window"] == {"started_at_utc": phase["started_at_utc"], "ended_at_utc": phase["ended_at_utc"]}
    assert metadata["telemetry_query_window"]["padding_before_seconds"] == 7
    assert metadata["telemetry_query_window"]["analytical_phase_window_unchanged"] is True
    loki_call = next(params for url, params in client.calls if "loki" in url)
    assert loki_call["start"] < 1798106400 * 1_000_000_000
    assert loki_call["end"] > 1798106460 * 1_000_000_000


def test_quality_policy_rejects_truncated_telemetry() -> None:
    report = quality_report(
        {"phase": "baseline", "started_at_utc": "2026-12-24T10:00:00+00:00", "ended_at_utc": "2026-12-24T10:01:00+00:00"},
        [{"correlation_id": "corr-1"}],
        {"data": {"result": [{"values": [["1", "1"]]}]}},
        {"queries": [{"response": {"data": {"result": []}}}]},
        {"traces": [], "truncated": True, "truncated_trace_ids": ["trace-missing"]},
        [],
    )

    assert report["status"] == "partial"
    assert report["tempo_truncated"] is True
    assert any("truncated" in issue for issue in report["issues"])


def test_correlation_coverage_reports_missing_log_and_trace_ids() -> None:
    client = FakeClient()
    loki = loki_query(client, "2026-12-24T10:00:00+00:00", "2026-12-24T10:01:00+00:00", ["corr-1"])
    tempo = tempo_query(client, "2026-12-24T10:00:00+00:00", "2026-12-24T10:01:00+00:00", ["trace-1"])

    coverage = correlation_coverage(
        [{"correlation_id": "corr-1"}, {"correlation_id": "corr-2"}],
        loki,
        tempo,
    )

    assert coverage["missing_log_correlation_ids"] == ["corr-2"]
    assert coverage["missing_trace_correlation_ids"] == ["corr-2"]


def test_collection_retries_are_bounded() -> None:
    class EmptyTelemetryClient(FakeClient):
        def get(self, url: str, params: dict) -> FakeResponse:
            self.calls.append((url, params))
            if "loki" in url:
                return FakeResponse({"status": "success", "data": {"result": []}})
            if "/api/traces/" in url:
                return FakeResponse({"batches": []})
            return FakeResponse({"status": "success", "data": {"result": []}})

    client = EmptyTelemetryClient()
    _, metadata = collect_phase(
        client,
        {"phase": "baseline", "started_at_utc": "2026-12-24T10:00:00+00:00", "ended_at_utc": "2026-12-24T10:01:00+00:00"},
        [{"correlation_id": "corr-1"}],
        ingestion_wait_seconds=60,
        poll_interval_seconds=0.001,
        max_attempts=2,
    )

    assert metadata["attempt_count"] == 2


def test_raw_phase_artifacts_are_immutable(tmp_path) -> None:
    incident = tmp_path / "incident"
    phase = {"phase": "baseline", "started_at_utc": "2026-12-24T10:00:00+00:00", "ended_at_utc": "2026-12-24T10:01:00+00:00"}
    raw = {"prometheus": {}, "tempo": {}, "loki": {}}
    metadata = {"quality": {"status": "partial"}}
    write_phase_collection(incident, phase, [], raw, metadata)

    try:
        write_phase_collection(incident, phase, [], raw, metadata)
    except FileExistsError:
        pass
    else:
        raise AssertionError("completed raw phase artifacts must not be overwritten")
