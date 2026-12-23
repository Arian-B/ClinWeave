from __future__ import annotations

import asyncio
import json

from scripts.dataset_collection import (
    collect_phase,
    log_entries,
    loki_query,
    prometheus_query,
    quality_report,
    tempo_query,
    trace_ids_from_logs,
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
