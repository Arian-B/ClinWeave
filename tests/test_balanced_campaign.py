from __future__ import annotations

from types import SimpleNamespace
import json

from scripts.balanced_campaign import (
    FAULT_TYPES,
    TARGET_SERVICES,
    audit_incident_artifacts,
    rate_allocation_audit,
    build_balanced_plan,
    build_split_manifest,
    campaign_summary,
    scenario_command,
    archive_existing_scenario,
    attempt_run_id,
    new_attempt_id,
    promote_attempt,
    recover_staged_promotions,
    execute_campaign,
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


def test_failed_canonical_attempt_is_archived_without_overwrite(tmp_path) -> None:
    campaign = tmp_path / "campaign"
    scenario = campaign / "scenarios" / "incident-001"
    (scenario / "ground_truth").mkdir(parents=True)
    (scenario / "ground_truth" / "incident_manifest.json").write_text("{\"attempt\": 1}\n", encoding="utf-8")

    archived = archive_existing_scenario(campaign, "incident-001")

    assert archived is not None
    assert not scenario.exists()
    assert (archived / "ground_truth" / "incident_manifest.json").read_text(encoding="utf-8") == "{\"attempt\": 1}\n"
    assert (archived / "metadata" / "raw_artifact_hashes.json").exists()


def test_retry_run_scope_is_fresh_while_logical_plan_identity_remains_stable() -> None:
    logical_run_id = "planned-run-id"
    first_attempt = new_attempt_id()
    second_attempt = new_attempt_id()

    assert first_attempt != second_attempt
    assert attempt_run_id(logical_run_id, first_attempt) != attempt_run_id(logical_run_id, second_attempt)
    assert logical_run_id == "planned-run-id"


def test_promotion_is_idempotent_and_never_replaces_eligible_canonical(tmp_path, monkeypatch) -> None:
    campaign = tmp_path / "campaign"
    attempt = campaign / "attempts" / "incident-001" / "attempt-a" / "scenarios" / "incident-001"
    attempt.mkdir(parents=True)
    canonical = campaign / "scenarios" / "incident-001"

    monkeypatch.setattr("scripts.balanced_campaign.completed_artifacts_verified", lambda path: True)
    monkeypatch.setattr("scripts.balanced_campaign.audit_incident_artifacts", lambda path: {"dataset_eligible": True})

    assert promote_attempt(campaign, "incident-001", attempt, "attempt-a") is True
    assert canonical.exists()
    assert promote_attempt(campaign, "incident-001", attempt, "attempt-a") is False
    assert canonical.exists()


def test_interrupted_promotion_staging_is_recovered_without_replacing_destination(tmp_path, monkeypatch) -> None:
    campaign = tmp_path / "campaign"
    staging = campaign / "scenarios" / ".incident-001.promotion-attempt-a"
    staging.mkdir(parents=True)
    monkeypatch.setattr("scripts.balanced_campaign.completed_artifacts_verified", lambda path: True)

    recovered = recover_staged_promotions(campaign, [{"scenario_id": "incident-001"}])

    assert recovered == ["incident-001"]
    assert (campaign / "scenarios" / "incident-001").exists()
    assert not staging.exists()


def test_dry_run_reports_pending_recovery_and_preserves_temporary_manifest(tmp_path, capsys) -> None:
    campaign_id = "recovery-fixture"
    campaign = tmp_path / campaign_id
    plan = build_balanced_plan(campaign_id, 20270107)
    split = build_split_manifest(campaign_id, plan, 20270107)
    manifest = {
        "campaign_id": campaign_id,
        "campaign_purpose": "final",
        "seed": 20270107,
        "plan": plan,
        "progress": [{"scenario_id": plan[0]["scenario_id"], "status": "failed", "execution_status": "failed"}],
    }
    campaign.mkdir(parents=True)
    (campaign / "campaign_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (campaign / "experiment_split_manifest.json").write_text(json.dumps(split), encoding="utf-8")
    temporary = campaign / "campaign_manifest.json.tmp"
    temporary.write_text("recovery evidence", encoding="utf-8")
    before = temporary.read_bytes()
    args = SimpleNamespace(
        campaign_id=campaign_id,
        campaign_purpose="final",
        artifacts_dir=tmp_path,
        resume=True,
        dry_run=True,
        seed=20270107,
        batch_size=1,
        baseline_seconds=60.0,
        fault_seconds=60.0,
        recovery_seconds=60.0,
        base_url="http://127.0.0.1:8100",
        max_concurrency=20,
        compose_file="compose.yaml",
    )

    assert execute_campaign(args, lambda *_args, **_kwargs: {}) == 0
    output = capsys.readouterr().out
    assert '"action": "retry-failed-or-interrupted"' in output
    assert '"attempt_scope": "new-attempt-directory-and-run-id"' in output
    assert temporary.read_bytes() == before
