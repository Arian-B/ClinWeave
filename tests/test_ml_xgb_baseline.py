from datetime import datetime, timedelta, timezone

import pytest

from clinweave.ml.evaluation import PreparedGraphStep, PreparedLabel, PreparedSample
from clinweave.ml.inventory import SERVICES
from clinweave.ml.xgb_baseline import CandidateFeatureExtractor, XGBContractError, XGBRankerRCA, build_ranker_groups


UTC = timezone.utc


def _step(*, value=0.0, observed=None, edges=(), duration=20, start=None):
    values = [[0.0] * 30 for _ in SERVICES]
    masks = [[False] * 30 for _ in SERVICES]
    values[4][11] = value
    masks[4][11] = value != 0.0
    observed = [True] * 7 if observed is None else observed
    edge_index = [[], []]
    edge_values = []
    edge_masks = []
    edge_features = []
    for source, target in edges:
        edge_index[0].append(source)
        edge_index[1].append(target)
        edge_values.append([1.0, 2.0, 0.5])
        edge_masks.append([True, True, True])
        edge_features.append([1.0, 2.0, 0.5, 1.0, 1.0, 1.0])
    start = start or datetime(2027, 1, 1, tzinfo=UTC)
    return PreparedGraphStep(
        node_features=tuple(tuple(row + [1.0 if item else 0.0 for item in mask]) for row, mask in zip(values, masks)),
        node_values=tuple(tuple(row) for row in values),
        node_masks=tuple(tuple(row) for row in masks),
        observed_node_mask=tuple(observed),
        edge_index=(tuple(edge_index[0]), tuple(edge_index[1])),
        edge_features=tuple(tuple(row) for row in edge_features),
        edge_values=tuple(tuple(row) for row in edge_values),
        edge_masks=tuple(tuple(row) for row in edge_masks),
        window_start_utc=start,
        window_end_utc=start + timedelta(seconds=duration),
        analysis_cutoff_utc=start + timedelta(seconds=duration),
    )


def _sample(sample_id="sample-1", target="lab", *, horizon=20, value=4.0, edges=(), observed=None, steps=None, incident_trigger=None, cutoff=None):
    sequence = tuple(steps or (_step(value=value, edges=edges, observed=observed, duration=horizon),))
    start = incident_trigger or sequence[0].window_start_utc
    return PreparedSample(
        sample_id=sample_id,
        incident_id=f"incident-{sample_id}",
        split="train",
        horizon_seconds=horizon,
        incident_trigger_utc=start,
        cutoff_utc=cutoff or sequence[-1].window_end_utc,
        model_sequence=sequence,
        label=PreparedLabel(
            sample_id=sample_id,
            snapshot_id="snapshot-1",
            target_service=target,
            target_service_index=SERVICES.index(target),
            fault_active=True,
            fault_type="http_503",
            severity=1.0,
        ),
        baseline_snapshot_ids=(),
        incident_snapshot_ids=("snapshot-1",),
    )


def test_candidate_features_are_fixed_dimensional_and_grouped_by_seven_services():
    group = CandidateFeatureExtractor.extract_group(_sample(edges=((3, 4),)))
    assert len(group.rows) == 7
    assert len(group.rows[0].values) == len(CandidateFeatureExtractor.feature_names())
    assert len(set(row.service_index for row in group.rows)) == 7
    assert group.rows[4].relevance == 1
    assert sum(row.relevance for row in group.rows) == 1


def test_missing_node_and_edge_measurements_are_masked_not_fabricated():
    missing = _sample(value=0.0, observed=[False] * 7)
    row = CandidateFeatureExtractor.extract_group(missing).rows[4]
    names = row.feature_names
    assert row.values[names.index("latest_mask_11")] == 0.0
    assert row.values[names.index("latest_observed")] == 0.0
    assert row.values[names.index("incoming_edge_count")] == 0.0
    assert row.values[names.index("incoming_call_count_mask")] == 0.0


def test_features_do_not_contain_ground_truth_or_identity_columns():
    names = CandidateFeatureExtractor.feature_names()
    forbidden = ("target", "fault", "phase", "scenario", "incident", "split", "correlation", "service_name")
    assert not any(any(term in name.lower() for term in forbidden) for name in names)


def test_group_builder_rejects_duplicate_incident_horizon_groups():
    first = _sample("one")
    duplicate = _sample("two")
    duplicate = PreparedSample(duplicate.sample_id, first.incident_id, duplicate.split, duplicate.horizon_seconds, duplicate.incident_trigger_utc, duplicate.cutoff_utc, duplicate.model_sequence, duplicate.label, (), ())
    with pytest.raises(XGBContractError):
        build_ranker_groups((first, duplicate), 20)


def test_future_dated_step_is_rejected():
    first = _step(value=1.0)
    future = _step(value=2.0, start=first.window_end_utc, duration=20)
    invalid = _sample("future", steps=(first, future))
    invalid = PreparedSample(invalid.sample_id, invalid.incident_id, invalid.split, invalid.horizon_seconds, invalid.incident_trigger_utc, first.window_end_utc, invalid.model_sequence, invalid.label, (), ())
    with pytest.raises(XGBContractError):
        CandidateFeatureExtractor.extract_group(invalid)


def test_duplicate_windows_are_rejected():
    first = _step(value=1.0)
    duplicate = _step(value=2.0)
    invalid = _sample("duplicate", steps=(first, duplicate))
    with pytest.raises(XGBContractError):
        CandidateFeatureExtractor.extract_group(invalid)


def test_overlapping_windows_are_rejected():
    origin = datetime(2027, 1, 1, tzinfo=UTC)
    first = _step(value=1.0, start=origin)
    overlap = _step(value=2.0, start=origin + timedelta(seconds=10), duration=20)
    invalid = _sample(
        "overlap",
        steps=(first, overlap),
        incident_trigger=origin,
        cutoff=origin + timedelta(seconds=30),
    )
    with pytest.raises(XGBContractError):
        CandidateFeatureExtractor.extract_group(invalid)


def test_out_of_order_windows_are_rejected():
    origin = datetime(2027, 1, 1, tzinfo=UTC)
    first = _step(value=1.0, start=origin + timedelta(seconds=20))
    second = _step(value=2.0, start=origin + timedelta(seconds=40))
    invalid = _sample(
        "out-of-order",
        steps=(second, first),
        incident_trigger=origin,
        cutoff=origin + timedelta(seconds=60),
    )
    with pytest.raises(XGBContractError):
        CandidateFeatureExtractor.extract_group(invalid)


def test_valid_non_overlapping_variable_length_sequence_is_accepted():
    baseline = _step(value=1.0, duration=20)
    incident = _step(value=2.0, start=baseline.window_end_utc, duration=20)
    valid = _sample("valid-sequence", steps=(baseline, incident), incident_trigger=baseline.window_end_utc)
    valid = PreparedSample(valid.sample_id, valid.incident_id, valid.split, valid.horizon_seconds, valid.incident_trigger_utc, valid.cutoff_utc, valid.model_sequence, valid.label, ("baseline-1",), ("incident-1",))
    assert len(CandidateFeatureExtractor.extract_group(valid).rows) == 7


def test_extraction_is_deterministic_and_label_changes_do_not_change_features():
    first = _sample("stable", target="lab")
    second = _sample("stable", target="billing")
    first_row = CandidateFeatureExtractor.extract_group(first).rows[0]
    second_row = CandidateFeatureExtractor.extract_group(second).rows[0]
    assert first_row.values == second_row.values


def test_xgboost_fit_save_reload_and_inference_when_dependency_is_available(tmp_path):
    pytest.importorskip("xgboost")
    samples = tuple(
        _sample(
            f"incident-{horizon}-{index}",
            target=SERVICES[index % 7],
            horizon=horizon,
        )
        for horizon in (20, 40, 60)
        for index in range(6)
    )
    model = XGBRankerRCA(seed=3, cv_folds=2).fit(samples)
    saved = model.save(tmp_path / "model")
    reloaded = XGBRankerRCA.load(saved)
    for horizon in (20, 40, 60):
        output = reloaded.predict(next(sample for sample in samples if sample.horizon_seconds == horizon))
        assert len(output.scores) == 7
        assert all(isinstance(score, float) for score in output.scores)
