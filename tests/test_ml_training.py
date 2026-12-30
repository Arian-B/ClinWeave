from datetime import datetime, timedelta, timezone

import pytest
import numpy as np

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from clinweave.ml.evaluation import PreparedGraphStep, PreparedLabel, PreparedSample, RCAOutput, TestDataAccessError as PreparedTestDataAccessError
from clinweave.ml.inventory import SERVICES
from clinweave.ml.tensor_adapter import collate_temporal_samples
from clinweave.ml.training import (
    TrainingConfig,
    TrainingContractError,
    _finite_loss,
    build_incident_folds,
    final_refit_horizon,
    load_trained_model,
    model_state_fingerprint,
    predict_with_trained_model,
    save_checkpoint,
    train_horizon,
)


UTC = timezone.utc


def _step(start, value=1.0):
    values = [[0.0] * 30 for _ in SERVICES]
    masks = [[False] * 30 for _ in SERVICES]
    values[4][11] = value
    masks[4][11] = True
    return PreparedGraphStep(
        node_features=tuple(tuple(row + [1.0 if item else 0.0 for item in mask]) for row, mask in zip(values, masks)),
        node_values=tuple(tuple(row) for row in values),
        node_masks=tuple(tuple(row) for row in masks),
        observed_node_mask=(True,) * 7,
        edge_index=((3,), (4,)),
        edge_features=((1.0, 2.0, 0.5, 1.0, 1.0, 1.0),),
        edge_values=((1.0, 2.0, 0.5),),
        edge_masks=((True, True, True),),
        window_start_utc=start,
        window_end_utc=start + timedelta(seconds=20),
        analysis_cutoff_utc=start + timedelta(seconds=20),
    )


def _samples(count=6, split="train", fault_type="http_503"):
    start = datetime(2027, 1, 1, tzinfo=UTC)
    return tuple(
        PreparedSample(
            sample_id=f"sample-{index}",
            incident_id=f"incident-{index}",
            split=split,
            horizon_seconds=20,
            incident_trigger_utc=start,
            cutoff_utc=start + timedelta(seconds=20),
            model_sequence=(_step(start, value=float(index + 1)),),
            label=PreparedLabel(
                sample_id=f"sample-{index}",
                snapshot_id=f"snapshot-{index}",
                target_service=SERVICES[index % len(SERVICES)],
                target_service_index=index % len(SERVICES),
                fault_active=True,
                fault_type=fault_type,
                severity=1.0,
            ),
            baseline_snapshot_ids=(),
            incident_snapshot_ids=(f"snapshot-{index}",),
        )
        for index in range(count)
    )


def _planned_samples():
    samples = []
    index = 0
    fault_types = ("http_503", "latency", "intermittent")
    start = datetime(2027, 1, 1, tzinfo=UTC)
    for fault_index, fault_type in enumerate(fault_types):
        for service_index in range(len(SERVICES)):
            for repetition in range(3):
                samples.append(
                    PreparedSample(
                        sample_id=f"planned-{index}",
                        incident_id=f"planned-incident-{index}",
                        split="train",
                        horizon_seconds=20,
                        incident_trigger_utc=start,
                        cutoff_utc=start + timedelta(seconds=20),
                        model_sequence=(_step(start, value=float(index + 1)),),
                        label=PreparedLabel(
                            sample_id=f"planned-{index}",
                            snapshot_id=f"planned-snapshot-{index}",
                            target_service=SERVICES[service_index],
                            target_service_index=service_index,
                            fault_active=True,
                            fault_type=fault_type,
                            severity=float(fault_index + 1),
                        ),
                        baseline_snapshot_ids=(),
                        incident_snapshot_ids=(f"planned-snapshot-{index}",),
                    )
                )
                index += 1
    return tuple(samples)


def _config(seed=7, max_epochs=1, patience=1):
    return (TrainingConfig(hidden_dim=4, learning_rate=0.001, dropout=0.1, batch_size=3, max_epochs=max_epochs, patience=patience, seed=seed),)


def test_incident_folds_are_deterministic_and_disjoint():
    samples = _samples(9)
    first = build_incident_folds(samples, seed=23)
    second = build_incident_folds(samples, seed=23)
    assert first == second
    all_ids = set()
    for fold in first:
        validation = set(fold.validation_incident_ids)
        training = set(fold.training_incident_ids)
        assert not validation & training
        all_ids.update(validation)
        assert validation | training == {sample.incident_id for sample in samples}
    assert all_ids == {sample.incident_id for sample in samples}


def test_sparse_strata_use_a_global_cursor_and_keep_all_folds_nonempty():
    folds = build_incident_folds(_samples(6), seed=23)
    assert [len(fold.validation_incident_ids) for fold in folds] == [2, 2, 2]
    assert all(fold.training_incident_ids for fold in folds)


def test_imbalanced_service_fault_strata_remain_balanced_where_feasible():
    samples = _samples(5, fault_type="http_503") + _samples(4, fault_type="latency")
    # Give the second stratum unique incident IDs and labels so it represents
    # one sparse service/fault group rather than duplicate incidents.
    adjusted = tuple(
        sample
        if index < 5
        else PreparedSample(
            **{**sample.__dict__, "sample_id": f"sparse-{index}", "incident_id": f"sparse-incident-{index}", "label": PreparedLabel(
                sample_id=f"sparse-{index}", snapshot_id=f"sparse-snapshot-{index}", target_service=SERVICES[6],
                target_service_index=6, fault_active=True, fault_type="latency", severity=1.0,
            )}
        )
        for index, sample in enumerate(samples)
    )
    folds = build_incident_folds(adjusted, seed=4)
    sizes = [len(fold.validation_incident_ids) for fold in folds]
    assert max(sizes) - min(sizes) <= 1
    assert all(fold.validation_incident_ids and fold.training_incident_ids for fold in folds)


def test_planned_63_incident_distribution_produces_21_21_21_folds():
    samples = _planned_samples()
    folds = build_incident_folds(samples, seed=20270107)
    assert [len(fold.validation_incident_ids) for fold in folds] == [21, 21, 21]
    assert [len(fold.training_incident_ids) for fold in folds] == [42, 42, 42]
    for fold in folds:
        validation = {sample.incident_id for sample in samples if sample.incident_id in fold.validation_incident_ids}
        strata = {(sample.label.target_service_index, sample.label.fault_type) for sample in samples if sample.incident_id in validation}
        assert len(validation) == 21
        assert len(strata) == 21


def test_invalid_fold_counts_are_rejected():
    with pytest.raises(TrainingContractError):
        build_incident_folds(_samples(6), n_splits=1)
    with pytest.raises(TrainingContractError):
        build_incident_folds(_samples(6), n_splits=7)


def test_training_keeps_labels_outside_graph_inputs_and_runs_bounded_epochs():
    samples = _samples()
    result = train_horizon(samples, 20, seed=7, search_configs=_config(max_epochs=1))
    batch = collate_temporal_samples(samples[:2])
    assert not hasattr(batch.graphs[0], "target_service_index")
    assert tuple(batch.target_service_index.shape) == (2,)
    assert result.parameter_count > 0
    assert len(result.refit_history) == 1
    assert result.selected_config.hidden_dim == 4


def test_training_and_batch_order_are_reproducible():
    samples = _samples()
    first = train_horizon(samples, 20, seed=17, search_configs=_config(seed=17, max_epochs=1))
    second = train_horizon(samples, 20, seed=17, search_configs=_config(seed=17, max_epochs=1))
    assert first.folds == second.folds
    assert first.candidate_scores == second.candidate_scores
    for key, value in first.model.state_dict().items():
        assert torch.equal(value, second.model.state_dict()[key])


def test_early_stopping_uses_validation_patience(monkeypatch):
    import clinweave.ml.training as training

    constant = {sample.sample_id: RCAOutput((0.0,) * 7) for sample in _samples()}
    monkeypatch.setattr(training, "_predict", lambda model, samples, batch_size: {sample.sample_id: constant[sample.sample_id] for sample in samples})
    result = train_horizon(_samples(), 20, seed=8, search_configs=_config(max_epochs=5, patience=1))
    assert all(len(fold.history) == 2 for fold in result.fold_results)


def test_checkpoint_reload_and_inference_match(tmp_path):
    samples = _samples()
    result = train_horizon(samples, 20, seed=9, search_configs=_config())
    checkpoint = save_checkpoint(result, tmp_path / "model-20s.pt")
    loaded, metadata = load_trained_model(checkpoint, expected_horizon=20)
    original = predict_with_trained_model(result.model, samples[:2])
    restored = predict_with_trained_model(loaded, samples[:2])
    assert metadata["horizon_seconds"] == 20
    assert original.keys() == restored.keys()
    for sample_id in original:
        assert original[sample_id].scores == restored[sample_id].scores


def test_final_refit_resets_unrelated_rng_consumption():
    samples = _samples()
    config = TrainingConfig(hidden_dim=4, learning_rate=0.001, dropout=0.1, batch_size=3, max_epochs=2, patience=0, seed=91)
    first = final_refit_horizon(samples, 20, config=config, epoch_budget=2, refit_seed=9091)
    # Consume each supported RNG after the first refit. The second refit must
    # still start from the explicit refit seed, not from this incidental state.
    import random
    random.random()
    np.random.random()
    torch.rand(17)
    second = final_refit_horizon(samples, 20, config=config, epoch_budget=2, refit_seed=9091)
    assert first.history == second.history
    assert model_state_fingerprint(first.model) == model_state_fingerprint(second.model)


def test_nonfinite_loss_is_rejected():
    with pytest.raises(TrainingContractError):
        _finite_loss(torch, torch.tensor(float("nan")), "synthetic test")


def test_held_out_test_access_is_rejected():
    with pytest.raises(PreparedTestDataAccessError):
        build_incident_folds(_samples(split="test"), seed=3)
