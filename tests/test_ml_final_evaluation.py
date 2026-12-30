from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import subprocess
import sys

import pytest

from clinweave.ml.baselines import DependencyAwareBaseline, GraphBaseline, RandomBaseline, StatisticalBaseline
from clinweave.ml.evaluation import PreparedGraphStep, PreparedLabel, PreparedSample, RCAOutput, TestDataAccessError
from clinweave.ml.final_evaluation import paired_incident_bootstrap, wilson_interval
from clinweave.ml.inventory import SERVICES
from clinweave.ml.training import predict_with_trained_model
from clinweave.ml.xgb_baseline import XGBContractError, XGBRankerRCA
from scripts.evaluate_frozen_models import evaluate_frozen_models


UTC = timezone.utc
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _sample(sample_id: str, incident_id: str, target: int) -> PreparedSample:
    start = datetime(2027, 1, 1, tzinfo=UTC)
    values = tuple(tuple(0.0 for _ in range(30)) for _ in SERVICES)
    masks = tuple(tuple(False for _ in range(30)) for _ in SERVICES)
    step = PreparedGraphStep(
        node_features=tuple(tuple(0.0 for _ in range(60)) for _ in SERVICES),
        node_values=values,
        node_masks=masks,
        observed_node_mask=tuple(True for _ in SERVICES),
        edge_index=((), ()),
        edge_features=(),
        edge_values=(),
        edge_masks=(),
        window_start_utc=start,
        window_end_utc=start + timedelta(seconds=20),
        analysis_cutoff_utc=start + timedelta(seconds=20),
    )
    return PreparedSample(
        sample_id=sample_id,
        incident_id=incident_id,
        split="test",
        horizon_seconds=20,
        incident_trigger_utc=start,
        cutoff_utc=start + timedelta(seconds=20),
        model_sequence=(step,),
        label=PreparedLabel(sample_id, "snapshot", SERVICES[target], target, True, "http_503", 1.0),
        baseline_snapshot_ids=(),
        incident_snapshot_ids=("snapshot",),
    )


def test_wilson_interval_is_bounded_for_small_test_partition():
    lower, upper = wilson_interval(21, 21)
    assert 0.0 <= lower <= upper <= 1.0
    assert upper == pytest.approx(1.0)


def test_paired_bootstrap_is_deterministic_and_incident_level():
    samples = tuple(_sample(f"s-{i}", f"incident-{i}", i % len(SERVICES)) for i in range(7))
    left = {sample.sample_id: RCAOutput(tuple(1.0 if i == sample.label.target_service_index else 0.0 for i in range(7))) for sample in samples}
    right = {sample.sample_id: RCAOutput((1.0,) * 7) for sample in samples}
    first = paired_incident_bootstrap(samples, left, right, seed=20270107, resamples=100)
    second = paired_incident_bootstrap(samples, left, right, seed=20270107, resamples=100)
    assert first == second
    assert first["incident_count"] == 7
    assert first["point_estimate"]["top1_delta"] == pytest.approx(6 / 7)


def test_paired_bootstrap_rejects_duplicate_incident_horizons():
    first = _sample("s-1", "incident-1", 0)
    duplicate = _sample("s-2", "incident-1", 1)
    outputs = {"s-1": RCAOutput((1.0,) + (0.0,) * 6), "s-2": RCAOutput((1.0,) + (0.0,) * 6)}
    with pytest.raises(ValueError, match="one sample per incident"):
        paired_incident_bootstrap((first, duplicate), outputs, outputs, seed=1, resamples=10)


def test_final_runner_requires_explicit_test_authorization(tmp_path):
    with pytest.raises(PermissionError, match="authorize-test-evaluation"):
        evaluate_frozen_models(tmp_path / "dataset", tmp_path / "registry", tmp_path / "out")


@pytest.mark.parametrize("factory", [RandomBaseline, StatisticalBaseline, GraphBaseline, DependencyAwareBaseline])
def test_registered_baselines_reject_test_inference_without_authorization(factory):
    with pytest.raises(TestDataAccessError):
        factory().predict(_sample("test-sample", "test-incident", 0))


def test_registered_baseline_authorization_is_explicit_and_narrow():
    output = RandomBaseline().predict(_sample("test-sample", "test-incident", 0), authorize_test=True)
    assert len(output.scores) == len(SERVICES)


def test_xgboost_rejects_test_inference_before_model_access():
    with pytest.raises(TestDataAccessError):
        XGBRankerRCA().predict(_sample("test-sample", "test-incident", 0))


def test_xgboost_authorization_reaches_model_path_without_bypassing_guard():
    with pytest.raises(XGBContractError, match="not fitted"):
        XGBRankerRCA().predict(_sample("test-sample", "test-incident", 0), authorize_test=True)


def test_neural_inference_rejects_test_by_default_and_has_explicit_boundary(monkeypatch):
    sample = _sample("test-sample", "test-incident", 0)
    with pytest.raises(TestDataAccessError):
        predict_with_trained_model(object(), (sample,))

    import clinweave.ml.training as training

    monkeypatch.setattr(
        training,
        "_predict",
        lambda model, samples, batch_size, *, authorize_test=False: {
            item.sample_id: RCAOutput((0.0,) * len(SERVICES)) for item in samples
        },
    )
    outputs = predict_with_trained_model(object(), (sample,), authorize_test=True)
    assert tuple(outputs) == (sample.sample_id,)


@pytest.mark.parametrize("script", ["freeze_models.py", "evaluate_frozen_models.py"])
def test_cli_scripts_support_direct_execution_without_checkout_import_path(script):
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, str(REPOSITORY_ROOT / "scripts" / script), "--help"],
        cwd=REPOSITORY_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


@pytest.mark.parametrize("module", ["scripts.freeze_models", "scripts.evaluate_frozen_models"])
def test_cli_modules_support_help_from_repository_root(module):
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()
