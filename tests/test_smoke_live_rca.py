import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.smoke_live_rca import _commands, observation_path, recorded_trigger_utc


def test_smoke_runner_reads_canonical_workflow_results_and_fault_trigger(tmp_path: Path) -> None:
    path = observation_path(tmp_path, "incident-001")
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "phases": [
                    {"phase": "baseline", "started_at_utc": "2027-01-01T00:00:00+00:00"},
                    {"phase": "fault-active", "started_at_utc": "2027-01-01T00:01:00+00:00"},
                ],
            }
        ),
        encoding="utf-8",
    )

    assert path.name == "workflow_results.json"
    assert recorded_trigger_utc(path) == "2027-01-01T00:01:00+00:00"


def test_smoke_runner_result_command_is_run_scoped_and_does_not_use_sanitized_name(tmp_path: Path) -> None:
    args = SimpleNamespace(
        target_service="lab",
        fault_type="http_503",
        severity=1.0,
        fault_seconds=60.0,
        baseline_seconds=60.0,
        recovery_seconds=60.0,
        request_rate=1.0,
        seed=20270107,
        compose_file="compose.yaml",
        base_url="http://127.0.0.1:8100",
        scenario_id="incident-001",
        run_id="analysis-001",
        artifacts_dir=tmp_path,
        registry=Path("registry"),
        normalization=Path("normalization.json"),
        model="gatv2-gru",
        horizon=20,
    )

    scenario, live = _commands(args)

    assert "workflow_observations.json" not in " ".join(scenario + live)
    assert str(tmp_path / "results" / "analysis-001.json") in live


def test_recorded_trigger_rejects_missing_fault_phase(tmp_path: Path) -> None:
    path = tmp_path / "workflow_results.json"
    path.write_text(json.dumps({"phases": [{"phase": "baseline"}]}), encoding="utf-8")

    with pytest.raises(ValueError, match="fault-active trigger"):
        recorded_trigger_utc(path)
