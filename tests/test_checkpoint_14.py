from __future__ import annotations

import json
import asyncio
import random
from argparse import Namespace
from datetime import datetime, timedelta, timezone

import pytest

from scripts.run_scenario import (
    build_incident_manifest,
    compose_fault_command,
    run_phase,
    write_artifacts,
)
from scripts.smoke_observability import verify_trace_relationships
from scripts.workload_generator import (
    DEFAULT_DISTRIBUTION,
    WorkloadConfig,
    choose_workflow,
    parse_distribution,
)
from services.simulated.common.faults import FaultController


def test_workload_distribution_and_seed_are_reproducible() -> None:
    distribution = parse_distribution("patient-registration=1,laboratory-request=2,pharmacy-request=3,billing=4")
    first = [choose_workflow(random.Random(7), distribution) for _ in range(1)]
    random_a = random.Random(7)
    random_b = random.Random(7)
    sequence_a = [choose_workflow(random_a, distribution) for _ in range(20)]
    sequence_b = [choose_workflow(random_b, distribution) for _ in range(20)]

    assert set(DEFAULT_DISTRIBUTION) == set(distribution)
    assert first
    assert sequence_a == sequence_b


def test_workload_configuration_rejects_unbounded_values() -> None:
    config = WorkloadConfig(
        base_url="http://127.0.0.1:8100",
        request_rate=1,
        duration_seconds=1,
        workflow_distribution=DEFAULT_DISTRIBUTION,
        seed=1,
        max_concurrency=20,
    )
    config.validate()

    with pytest.raises(ValueError):
        WorkloadConfig(
            base_url=config.base_url,
            request_rate=1,
            duration_seconds=1,
            workflow_distribution={"only-one": 1},
            seed=1,
        ).validate()


def test_fault_activation_expiration_and_cleanup(tmp_path) -> None:
    controller = FaultController(tmp_path / "fault.json")
    try:
        config = controller.activate("intermittent", 0.5, 30)
        assert controller.active(now=config.expires_at - 1) == config
        assert controller.should_fail(config, random_value=0.49)
        assert not controller.should_fail(config, random_value=0.50)
        controller.path.write_text(
            json.dumps({"fault_type": "latency", "severity": 1, "expires_at": 1}),
            encoding="utf-8",
        )
        assert controller.active(now=2) is None
        assert not controller.path.exists()
    finally:
        controller.clear()
    assert not controller.path.exists()


def _phase_config() -> WorkloadConfig:
    return WorkloadConfig(
        base_url="http://127.0.0.1:8100",
        request_rate=2,
        duration_seconds=1,
        workflow_distribution=DEFAULT_DISTRIBUTION,
        seed=11,
        run_id="timing-test",
    )


def test_run_phase_waits_for_early_workload_completion(monkeypatch) -> None:
    async def early_workload(config):
        return []

    monkeypatch.setattr("scripts.run_scenario.run_workload", early_workload)
    phase = asyncio.run(run_phase(_phase_config(), "baseline", 0.03))

    assert phase["status"] == "complete"
    assert phase["configured_duration_seconds"] == 0.03
    assert phase["actual_elapsed_monotonic_seconds"] >= 0.03
    assert phase["deadline_wait_seconds"] > 0
    assert phase["workload_activity_started_at_utc"] is None


def test_run_phase_waits_for_small_utc_clock_discrepancy(monkeypatch) -> None:
    async def early_workload(config):
        return []

    real_datetime = datetime
    started = real_datetime.now(timezone.utc)
    monotonic_start = 100.0

    class CoordinatedClock:
        monotonic_value = monotonic_start

        @classmethod
        def monotonic(cls):
            return cls.monotonic_value

        @classmethod
        def utc_now(cls):
            # UTC trails monotonic time by 1 ms until the bounded UTC guard
            # advances both clocks through the fake sleep.
            elapsed = max(0.0, cls.monotonic_value - monotonic_start - 0.001)
            return started + timedelta(seconds=elapsed)

    async def coordinated_sleep(seconds):
        CoordinatedClock.monotonic_value += seconds

    class SlightlySlowUtcClock:
        @classmethod
        def now(cls, tz=None):
            return CoordinatedClock.utc_now()

    monkeypatch.setattr("scripts.run_scenario.run_workload", early_workload)
    monkeypatch.setattr("scripts.run_scenario.time.monotonic", CoordinatedClock.monotonic)
    monkeypatch.setattr("scripts.run_scenario.asyncio.sleep", coordinated_sleep)
    monkeypatch.setattr("scripts.run_scenario.datetime", SlightlySlowUtcClock)

    phase = asyncio.run(run_phase(_phase_config(), "baseline", 0.03, max_phase_overrun_seconds=0.01))

    assert phase["status"] == "complete"
    assert phase["actual_elapsed_monotonic_seconds"] == 0.031
    assert phase["actual_elapsed_utc_seconds"] >= 0.03
    assert phase["utc_guard_wait_seconds"] > 0
    assert phase["phase_overrun_seconds"] == 0.001


def test_run_phase_marks_utc_shortfall_invalid_after_bounded_wait(monkeypatch) -> None:
    async def early_workload(config):
        return []

    real_datetime = datetime
    started = real_datetime.now(timezone.utc)

    class StalledUtcClock:
        @classmethod
        def now(cls, tz=None):
            return started

    monkeypatch.setattr("scripts.run_scenario.run_workload", early_workload)
    monkeypatch.setattr("scripts.run_scenario.datetime", StalledUtcClock)

    phase = asyncio.run(run_phase(_phase_config(), "baseline", 0.01, max_phase_overrun_seconds=0.001))

    assert phase["status"] == "invalid"
    assert "UTC phase duration" in phase["phase_error"]


def test_run_phase_marks_excessive_slow_request_overrun_invalid(monkeypatch) -> None:
    async def slow_workload(config):
        await asyncio.sleep(0.03)
        return []

    monkeypatch.setattr("scripts.run_scenario.run_workload", slow_workload)
    phase = asyncio.run(
        run_phase(_phase_config(), "fault-active", 0.005, max_phase_overrun_seconds=0.005)
    )

    assert phase["configured_duration_seconds"] == 0.005
    assert phase["actual_elapsed_monotonic_seconds"] >= 0.03
    assert phase["phase_overrun_seconds"] > 0.005
    assert phase["status"] == "invalid"
    assert "overrun" in phase["phase_error"]


def test_fault_activation_ttl_covers_intended_interval_with_bounded_margin() -> None:
    args = Namespace(
        fault_type="http_503",
        severity=1.0,
        fault_seconds=60.0,
        fault_expiration_safety_margin_seconds=2.0,
    )

    command = compose_fault_command("compose.yaml", "auth", "activate", args)

    assert command[-2:] == ["--duration-seconds", "62.0"]


def test_fault_expiration_is_independent_between_services(tmp_path) -> None:
    first = FaultController(tmp_path / "first.json")
    second = FaultController(tmp_path / "second.json")
    try:
        expired = first.activate("http_503", 1.0, 10)
        active = second.activate("latency", 0.1, 30)

        assert first.active(now=expired.expires_at + 1) is None
        assert second.active(now=active.expires_at - 1) == active
        assert second.path.exists()
    finally:
        first.clear()
        second.clear()


def test_trace_relationship_verification_uses_actual_parent_child_spans() -> None:
    edges = {
        "gateway": ["auth", "ehr", "lab", "pharmacy", "billing"],
        "ehr": ["records-store"],
        "lab": ["ehr", "records-store"],
        "pharmacy": ["ehr", "records-store"],
        "billing": ["records-store"],
        "auth": [],
        "records-store": [],
    }
    batches = []
    number = 0
    for source, targets in edges.items():
        for target in targets:
            number += 1
            batches.append(
                {
                    "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": source}}]},
                    "scopeSpans": [{"spans": [{"spanId": f"client-{number}", "parentSpanId": "root", "kind": 3}]}],
                }
            )
            batches.append(
                {
                    "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": target}}]},
                    "scopeSpans": [{"spans": [{"spanId": f"server-{number}", "parentSpanId": f"client-{number}", "kind": 2}]}],
                }
            )

    assert verify_trace_relationships({"batches": batches}, edges)


def _single_edge_trace(
    source: str = "gateway",
    target: str = "auth",
    client_span_id: str = "client-1",
    server_parent_span_id: str | None = None,
) -> dict:
    if server_parent_span_id is None:
        server_parent_span_id = client_span_id
    return {
        "batches": [
            {
                "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": source}}]},
                "scopeSpans": [{"spans": [{"spanId": client_span_id, "parentSpanId": "root", "kind": 3}]}],
            },
            {
                "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": target}}]},
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "spanId": "server-1",
                                "parentSpanId": server_parent_span_id,
                                "kind": 2,
                            }
                        ]
                    }
                ],
            },
        ]
    }


def test_trace_relationship_verification_accepts_multiple_trace_payloads() -> None:
    expected = {"gateway": ["auth"], "ehr": ["records-store"]}

    assert verify_trace_relationships(
        [_single_edge_trace(), _single_edge_trace("ehr", "records-store", "client-2")],
        expected,
    )


def test_trace_relationship_verification_rejects_incorrect_parent_child_relationship() -> None:
    assert not verify_trace_relationships(
        _single_edge_trace(server_parent_span_id="unrelated-span"),
        {"gateway": ["auth"]},
    )


def test_trace_relationship_verification_does_not_cross_trace_boundaries() -> None:
    client_trace = {
        "batches": [
            {
                "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "gateway"}}]},
                "scopeSpans": [{"spans": [{"spanId": "shared-span", "parentSpanId": "root", "kind": 3}]}],
            }
        ]
    }
    server_trace = {
        "batches": [
            {
                "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "auth"}}]},
                "scopeSpans": [{"spans": [{"spanId": "server-1", "parentSpanId": "shared-span", "kind": 2}]}],
            }
        ]
    }

    assert not verify_trace_relationships([client_trace, server_trace], {"gateway": ["auth"]})


def test_incident_metadata_is_separate_from_observations(tmp_path) -> None:
    args = Namespace(
        target_service="lab",
        fault_type="http_503",
        severity=1.0,
        fault_seconds=10.0,
        base_url="http://127.0.0.1:8100",
        request_rate=2.0,
        seed=42,
        workflow_distribution=None,
        max_concurrency=10,
        baseline_seconds=5.0,
        recovery_seconds=5.0,
        dry_run=True,
        compose_file="compose.yaml",
    )
    manifest = build_incident_manifest(args, "scenario-1", datetime.now(timezone.utc).isoformat())
    directory = write_artifacts(tmp_path, "scenario-1", manifest, [{"phase": "baseline", "results": []}])

    ground_truth = json.loads((directory / "ground_truth/incident_manifest.json").read_text())
    observations = json.loads((directory / "observations/workflow_results.json").read_text())
    assert ground_truth["ground_truth"]["fault_type"] == "http_503"
    assert "ground_truth" not in observations
