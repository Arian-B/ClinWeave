from __future__ import annotations

import json
import random
from argparse import Namespace
from datetime import datetime, timezone

import pytest

from scripts.run_scenario import build_incident_manifest, write_artifacts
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
