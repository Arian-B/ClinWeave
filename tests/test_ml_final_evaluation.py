from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from clinweave.ml.baselines import DependencyAwareBaseline, GraphBaseline, RandomBaseline, StatisticalBaseline
from clinweave.ml.evaluation import (
    PreparedGraphStep,
    PreparedLabel,
    PreparedSample,
    RCAOutput,
    TestDataAccessError as PreparedTestDataAccessError,
)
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


def _horizon_sample(sample_id: str, incident_id: str, target: int, horizon: int, *, split: str) -> PreparedSample:
    start = datetime(2027, 1, 1, tzinfo=UTC)
    steps = []
    for index in range(horizon // 20):
        window_start = start + timedelta(seconds=index * 20)
        steps.append(
            PreparedGraphStep(
                node_features=tuple(tuple(0.0 for _ in range(60)) for _ in SERVICES),
                node_values=tuple(tuple(0.0 for _ in range(30)) for _ in SERVICES),
                node_masks=tuple(tuple(False for _ in range(30)) for _ in SERVICES),
                observed_node_mask=tuple(True for _ in SERVICES),
                edge_index=((), ()),
                edge_features=(),
                edge_values=(),
                edge_masks=(),
                window_start_utc=window_start,
                window_end_utc=window_start + timedelta(seconds=20),
                analysis_cutoff_utc=window_start + timedelta(seconds=20),
            )
        )
    return PreparedSample(
        sample_id=sample_id,
        incident_id=incident_id,
        split=split,
        horizon_seconds=horizon,
        incident_trigger_utc=start,
        cutoff_utc=steps[-1].window_end_utc,
        model_sequence=tuple(steps),
        label=PreparedLabel(sample_id, "snapshot", SERVICES[target], target, True, "http_503", 1.0),
        baseline_snapshot_ids=(),
        incident_snapshot_ids=tuple(f"snapshot-{index}" for index in range(len(steps))),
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
    with pytest.raises(PreparedTestDataAccessError):
        factory().predict(_sample("test-sample", "test-incident", 0))


def test_registered_baseline_authorization_is_explicit_and_narrow():
    output = RandomBaseline().predict(_sample("test-sample", "test-incident", 0), authorize_test=True)
    assert len(output.scores) == len(SERVICES)


def test_xgboost_rejects_test_inference_before_model_access():
    with pytest.raises(PreparedTestDataAccessError):
        XGBRankerRCA().predict(_sample("test-sample", "test-incident", 0))


def test_xgboost_authorization_reaches_model_path_without_bypassing_guard():
    with pytest.raises(XGBContractError, match="not fitted"):
        XGBRankerRCA().predict(_sample("test-sample", "test-incident", 0), authorize_test=True)


def test_neural_inference_rejects_test_by_default_and_has_explicit_boundary(monkeypatch):
    sample = _sample("test-sample", "test-incident", 0)
    with pytest.raises(PreparedTestDataAccessError):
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


def test_synthetic_authorized_pipeline_exercises_all_registered_models_and_reports(tmp_path):
    """Exercise real tensorization/model inference for every registered family.

    This uses synthetic train/test fixtures only.  It is intentionally skipped
    when the optional CPU ML dependencies are unavailable; it never loads the
    repository's held-out partition.
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    pytest.importorskip("xgboost")

    from clinweave.ml.ablations import ABLATION_VARIANTS, transform_samples
    from clinweave.ml.evaluation import evaluate_predictions, rank_services
    from clinweave.ml.final_evaluation import markdown_report
    from clinweave.ml.gat_gru import GATv2GRUConfig, GATv2GRURCA
    from clinweave.ml.model_registry import FROZEN_MODEL_IDS

    horizons = (20, 40, 60)
    training_samples = tuple(
        _horizon_sample(
            f"train-{horizon}-{rep}",
            f"train-incident-{horizon}-{rep}",
            (rep + horizon // 20) % len(SERVICES),
            horizon,
            split="train",
        )
        for horizon in horizons
        for rep in range(2)
    )
    held_out_samples = tuple(
        _horizon_sample(
            f"test-{horizon}", f"test-incident-{horizon}", horizon // 20, horizon, split="test"
        )
        for horizon in horizons
    )

    from clinweave.ml.xgb_baseline import XGBRankerRCA

    xgb_dir = tmp_path / "xgb"
    xgb = XGBRankerRCA(seed=23, cv_folds=2).fit(training_samples)
    xgb.save(xgb_dir)
    xgb = XGBRankerRCA.load(xgb_dir)

    baseline_factories = {
        "uniform-random": RandomBaseline,
        "statistical": StatisticalBaseline,
        "graph-statistical": GraphBaseline,
        "dependency-aware-statistical": DependencyAwareBaseline,
    }
    results = []
    for horizon in horizons:
        samples = tuple(sample for sample in held_out_samples if sample.horizon_seconds == horizon)
        for model_id, factory in baseline_factories.items():
            model = factory(seed=23) if model_id == "uniform-random" else factory()
            predictions = {sample.sample_id: model.predict(sample, authorize_test=True) for sample in samples}
            metrics = evaluate_predictions(samples, predictions, split="test", horizon_seconds=horizon).to_dict()
            results.append({"model_id": model_id, "horizon_seconds": horizon, "metrics": metrics})

        predictions = {sample.sample_id: xgb.predict(sample, authorize_test=True) for sample in samples}
        metrics = evaluate_predictions(samples, predictions, split="test", horizon_seconds=horizon).to_dict()
        results.append({"model_id": "xgboost-ranker", "horizon_seconds": horizon, "metrics": metrics})

        for variant in ABLATION_VARIANTS:
            model = GATv2GRURCA(
                GATv2GRUConfig(dropout=0.0, random_seed=23, **variant.model_overrides())
            )
            transformed = transform_samples(samples, variant)
            predictions = predict_with_trained_model(model, transformed, authorize_test=True)
            assert all(torch.isfinite(torch.tensor(output.scores)).all() for output in predictions.values())
            assert all(tuple(rank_services(output)) for output in predictions.values())
            metrics = evaluate_predictions(transformed, predictions, split="test", horizon_seconds=horizon).to_dict()
            model_id = "gatv2-gru" if variant.name == "full-gatv2-gru" else variant.name
            results.append({"model_id": model_id, "horizon_seconds": horizon, "metrics": metrics})

    assert {result["model_id"] for result in results} == set(FROZEN_MODEL_IDS)
    assert len(results) == len(FROZEN_MODEL_IDS) * len(horizons)
    report = {"model_ids": list(FROZEN_MODEL_IDS), "results": results}
    json_path = tmp_path / "comparative_report.json"
    markdown_path = tmp_path / "comparative_report.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(markdown_report(report), encoding="utf-8")
    assert json.loads(json_path.read_text(encoding="utf-8"))["results"] == results
    assert "# ClinWeave Checkpoint 2.5C Final Evaluation" in markdown_path.read_text(encoding="utf-8")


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
