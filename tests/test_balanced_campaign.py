from __future__ import annotations

from types import SimpleNamespace

from scripts.balanced_campaign import (
    FAULT_TYPES,
    TARGET_SERVICES,
    audit_incident_artifacts,
    rate_allocation_audit,
    build_balanced_plan,
    build_split_manifest,
    campaign_summary,
    scenario_command,
)


def test_balanced_plan_has_reproducible_matrix_and_seeded_order() -> None:
    first = build_balanced_plan("campaign-a", 42)
    second = build_balanced_plan("campaign-a", 42)
    other = build_balanced_plan("campaign-a", 43)

    assert first == second
    assert [item["scenario_id"] for item in first] != [item["scenario_id"] for item in other]
    assert len(first) == 105
    assert {(item["target_service"], item["fault_type"]) for item in first} == {
        (service, fault) for service in TARGET_SERVICES for fault in FAULT_TYPES
    }
    assert len({item["request_rate"] for item in first}) > 1


def test_split_manifest_is_incident_stratified() -> None:
    plan = build_balanced_plan("campaign-a", 42)
    manifest = build_split_manifest("campaign-a", plan, 42)

    assert manifest["counts"] == {"train": 63, "validation": 21, "test": 21}
    for service in TARGET_SERVICES:
        for fault in FAULT_TYPES:
            assert manifest["stratum_split_counts"][service][fault] == {"train": 3, "validation": 1, "test": 1}
    assert manifest["pilot_exclusion"]["excluded_campaign_ids"] == ["pilot-001"]


def test_workload_rates_are_balanced_within_each_split() -> None:
    plan = build_balanced_plan("campaign-a", 42)
    audit = rate_allocation_audit(plan)

    for counts in audit["by_split"].values():
        values = [count for count in counts.values()]
        assert max(values) - min(values) <= 1


def test_every_service_fault_stratum_contains_all_four_rates() -> None:
    plan = build_balanced_plan("campaign-a", 42)
    audit = rate_allocation_audit(plan)

    assert audit["all_rates_present_per_stratum"] is True
    for counts in audit["by_stratum"].values():
        assert set(counts) == {0.5, 1.0, 1.5, 2.0}
        assert sum(counts.values()) == 5


def test_rate_assignment_is_reproducible_and_split_balanced() -> None:
    first = build_balanced_plan("campaign-a", 42)
    second = build_balanced_plan("campaign-a", 42)
    assert [(item["scenario_id"], item["request_rate"]) for item in first] == [
        (item["scenario_id"], item["request_rate"]) for item in second
    ]
    audit = rate_allocation_audit(first)
    for counts in audit["by_split"].values():
        assert max(counts.values()) - min(counts.values()) <= 1


def test_existing_plan_can_be_represented_without_reallocation() -> None:
    plan = build_balanced_plan("legacy-campaign", 42)
    legacy_rates = [0.5, 1.0, 1.5, 2.0]
    for index, item in enumerate(plan):
        item["request_rate"] = legacy_rates[index % len(legacy_rates)]

    manifest = build_split_manifest("legacy-campaign", plan, 42, require_balanced_rates=False)

    assert manifest["counts"] == {"train": 63, "validation": 21, "test": 21}
    assert [item["request_rate"] for item in plan] == [legacy_rates[index % 4] for index in range(105)]


def test_balanced_scenario_command_uses_item_rate_and_seed() -> None:
    args = SimpleNamespace(
        baseline_seconds=20,
        fault_seconds=30,
        recovery_seconds=20,
        base_url="http://127.0.0.1:8100",
        max_concurrency=10,
        compose_file="compose.yaml",
    )
    item = build_balanced_plan("campaign-a", 42)[0]
    command = scenario_command(args, item, __import__("pathlib").Path("artifacts/datasets/campaign-a"))

    assert "--request-rate" in command
    assert command[command.index("--request-rate") + 1] == str(item["request_rate"])
    assert command[command.index("--seed") + 1] == str(item["seed"])
    assert command[command.index("--scenario-id") + 1] == item["scenario_id"]


def test_campaign_summary_keeps_execution_audit_separate_from_labels() -> None:
    plan = build_balanced_plan("campaign-a", 42)
    summary = campaign_summary(
        "campaign-a",
        plan,
        [{
            "scenario_id": plan[0]["scenario_id"],
            "status": "complete",
            "audit": {"fault_activation_verified": True, "fault_cleanup_verified": True},
        }],
    )

    assert summary["verified_fault_activations"] == 1
    assert summary["pilot_excluded"] is True
    assert "target_service" not in summary["records"][0]


def test_artifact_audit_reports_missing_execution_evidence(tmp_path) -> None:
    audit = audit_incident_artifacts(tmp_path / "scenario-1")

    assert audit["fault_activation_verified"] is False
    assert audit["fault_cleanup_verified"] is False
    assert audit["scenario_execution_failure"] is None


def test_artifact_audit_does_not_accept_incomplete_raw_phase_directory(tmp_path) -> None:
    incident = tmp_path / "scenario-1"
    observations = incident / "observations"
    observations.mkdir(parents=True)
    (observations / "workflow_results.json").write_text(
        '''{"phases": [
          {"phase": "baseline", "started_at_utc": "2026-12-24T10:00:00+00:00", "ended_at_utc": "2026-12-24T10:01:00+00:00", "results": [{"correlation_id": "c1", "success": true}]},
          {"phase": "fault-active", "started_at_utc": "2026-12-24T10:01:00+00:00", "ended_at_utc": "2026-12-24T10:02:00+00:00", "results": [{"correlation_id": "c2", "success": false}]},
          {"phase": "recovery", "started_at_utc": "2026-12-24T10:02:00+00:00", "ended_at_utc": "2026-12-24T10:03:00+00:00", "results": [{"correlation_id": "c3", "success": true}]}
        ]}''',
        encoding="utf-8",
    )
    (incident / "raw_telemetry" / "baseline").mkdir(parents=True)
    for name in ("prometheus", "tempo", "loki"):
        (incident / "raw_telemetry" / "baseline" / f"{name}.json").write_text("{}", encoding="utf-8")

    audit = audit_incident_artifacts(incident)

    assert audit["execution_status"] == "complete"
    assert audit["telemetry_quality_status"] == "partial"
    assert audit["dataset_eligible"] is False
    assert set(audit["telemetry_coverage"]["missing_raw_phases"]) == {"fault-active", "recovery"}


def test_artifact_audit_rejects_explicit_invalid_phase(tmp_path) -> None:
    incident = tmp_path / "scenario-invalid"
    observations = incident / "observations"
    observations.mkdir(parents=True)
    (observations / "workflow_results.json").write_text(
        '''{"phases": [
          {"phase": "baseline", "started_at_utc": "2026-12-24T10:00:00+00:00", "ended_at_utc": "2026-12-24T10:01:00+00:00", "status": "complete", "results": []},
          {"phase": "fault-active", "started_at_utc": "2026-12-24T10:01:00+00:00", "ended_at_utc": "2026-12-24T10:02:00+00:00", "status": "invalid", "phase_error": "overrun", "results": []},
          {"phase": "recovery", "started_at_utc": "2026-12-24T10:02:00+00:00", "ended_at_utc": "2026-12-24T10:03:00+00:00", "status": "complete", "results": []}
        ]}''',
        encoding="utf-8",
    )

    audit = audit_incident_artifacts(incident)

    assert audit["execution_status"] == "incomplete"
    assert audit["dataset_eligible"] is False
