from datetime import datetime, timedelta, timezone

from clinweave.ml.baselines import (
    DependencyAwareBaseline,
    DependencyAwareBaselineConfig,
    GraphBaseline,
    RandomBaseline,
    StatisticalBaseline,
)
from clinweave.ml.evaluation import PreparedGraphStep, PreparedLabel, PreparedSample
from clinweave.ml.inventory import SERVICES
from scripts.run_baselines import run_baselines


UTC = timezone.utc


def _step(*, node_values=None, node_masks=None, observed=None, edges=()):
    values = [[0.0] * 30 for _ in SERVICES] if node_values is None else node_values
    masks = [[False] * 30 for _ in SERVICES] if node_masks is None else node_masks
    observed = [True] * len(SERVICES) if observed is None else observed
    edge_index = [[], []]
    edge_values = []
    edge_masks = []
    edge_features = []
    for source, target, failure in edges:
        edge_index[0].append(source)
        edge_index[1].append(target)
        edge_values.append([0.0, 0.0, failure])
        edge_masks.append([False, False, True])
        edge_features.append([0.0, 0.0, failure, 0.0, 0.0, 1.0])
    start = datetime(2027, 1, 1, tzinfo=UTC)
    return PreparedGraphStep(
        node_features=tuple(tuple(row + [1.0 if mask else 0.0 for mask in mask_row]) for row, mask_row in zip(values, masks)),
        node_values=tuple(tuple(row) for row in values),
        node_masks=tuple(tuple(row) for row in masks),
        observed_node_mask=tuple(observed),
        edge_index=(tuple(edge_index[0]), tuple(edge_index[1])),
        edge_features=tuple(tuple(row) for row in edge_features),
        edge_values=tuple(tuple(row) for row in edge_values),
        edge_masks=tuple(tuple(row) for row in edge_masks),
        window_start_utc=start,
        window_end_utc=start + timedelta(seconds=20),
        analysis_cutoff_utc=start + timedelta(seconds=20),
    )


def _sample(step, sample_id="sample-1", target="lab"):
    start = step.window_start_utc
    return PreparedSample(
        sample_id=sample_id,
        incident_id=f"incident-{sample_id}",
        split="validation",
        horizon_seconds=20,
        incident_trigger_utc=start,
        cutoff_utc=step.window_end_utc,
        model_sequence=(step,),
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


def test_statistical_baseline_respects_masks_and_does_not_call_missing_healthy():
    values = [[0.0] * 30 for _ in SERVICES]
    masks = [[False] * 30 for _ in SERVICES]
    values[4][11] = 10.0
    masks[4][11] = True
    scores = StatisticalBaseline().predict(_sample(_step(node_values=values, node_masks=masks))).scores
    assert scores[4] > 0.0
    assert scores[0] == 0.0
    assert scores[1] == 0.0


def test_graph_baseline_propagates_downstream_evidence_to_caller():
    values = [[0.0] * 30 for _ in SERVICES]
    masks = [[False] * 30 for _ in SERVICES]
    values[4][11] = 4.0
    masks[4][11] = True
    step = _step(node_values=values, node_masks=masks, edges=((3, 4, 1.0),))
    statistical = StatisticalBaseline().predict(_sample(step)).scores
    graph = GraphBaseline().predict(_sample(step)).scores
    assert statistical[4] > statistical[3]
    assert graph[3] > statistical[3]
    assert graph[4] == statistical[4]


def test_isolated_nodes_and_empty_dynamic_graphs_remain_valid():
    step = _step(observed=[True, False, True, False, True, False, True])
    output = GraphBaseline().predict(_sample(step))
    assert len(output.scores) == 7
    assert all(score == 0.0 for score in output.scores)


def test_dynamic_topology_uses_only_edges_in_current_step():
    values = [[0.0] * 30 for _ in SERVICES]
    masks = [[False] * 30 for _ in SERVICES]
    values[4][11] = 4.0
    masks[4][11] = True
    first = _step(node_values=values, node_masks=masks, edges=((3, 4, 0.0),))
    second = _step(node_values=values, node_masks=masks, edges=())
    sample = _sample(first)
    current = PreparedSample(sample.sample_id, sample.incident_id, sample.split, sample.horizon_seconds, sample.incident_trigger_utc, sample.cutoff_utc, (first, second), sample.label, (), ())
    assert GraphBaseline().predict(current).scores[3] == 0.0


def test_random_baseline_is_seeded_and_has_separate_chance_reference():
    sample = _sample(_step())
    first = RandomBaseline(seed=7).predict(sample)
    second = RandomBaseline(seed=7).predict(sample)
    assert first == second
    chance = RandomBaseline.theoretical_chance()
    assert chance["top1_accuracy"] == 1 / 7
    assert chance["top3_accuracy"] == 3 / 7


def test_baseline_does_not_use_supervised_label_or_ground_truth_fields():
    sample_a = _sample(_step(), target="lab")
    sample_b = PreparedSample(
        sample_id=sample_a.sample_id,
        incident_id=sample_a.incident_id,
        split=sample_a.split,
        horizon_seconds=sample_a.horizon_seconds,
        incident_trigger_utc=sample_a.incident_trigger_utc,
        cutoff_utc=sample_a.cutoff_utc,
        model_sequence=sample_a.model_sequence,
        label=PreparedLabel(
            sample_id=sample_a.sample_id,
            snapshot_id="snapshot-1",
            target_service="billing",
            target_service_index=SERVICES.index("billing"),
            fault_active=False,
            fault_type="different_synthetic_fixture",
            severity=99.0,
        ),
        baseline_snapshot_ids=(),
        incident_snapshot_ids=(),
    )
    baseline = GraphBaseline()
    assert baseline.predict(sample_a) == baseline.predict(sample_b)


def test_dependency_aware_baseline_does_not_accumulate_downstream_gateway_evidence():
    values = [[0.0] * 30 for _ in SERVICES]
    masks = [[False] * 30 for _ in SERVICES]
    for service_index in (0, 4, 5):
        values[service_index][11] = 4.0
        masks[service_index][11] = True
    step = _step(
        node_values=values,
        node_masks=masks,
        edges=((3, 0, 1.0), (3, 4, 1.0), (3, 5, 1.0)),
    )
    output = DependencyAwareBaseline().predict(_sample(step)).scores
    # Gateway has no local evidence and must not receive a sum of its callees'
    # evidence. The observed caller -> callee direction is retained.
    assert output[3] == 0.0
    assert output[0] > 0.0
    assert output[4] > 0.0


def test_dependency_aware_baseline_degree_normalizes_and_caps_rootward_support():
    values = [[0.0] * 30 for _ in SERVICES]
    masks = [[False] * 30 for _ in SERVICES]
    values[3][11] = 4.0
    masks[3][11] = True
    step = _step(node_values=values, node_masks=masks, edges=((3, 4, 0.0),))
    config = DependencyAwareBaselineConfig(
        local_weight=0.0,
        rootward_corroboration_weight=1.0,
        edge_failure_weight=0.0,
        max_rootward_corroboration=0.5,
    )
    output = DependencyAwareBaseline(config=config).predict(_sample(step)).scores
    assert output[4] == 0.5
    assert output[0] == 0.0


def test_dependency_aware_baseline_uses_only_current_dynamic_edges_and_labels_are_ignored():
    values = [[0.0] * 30 for _ in SERVICES]
    masks = [[False] * 30 for _ in SERVICES]
    values[4][11] = 4.0
    masks[4][11] = True
    current = _step(node_values=values, node_masks=masks, edges=())
    sample_a = _sample(current, target="lab")
    sample_b = PreparedSample(
        sample_id=sample_a.sample_id,
        incident_id=sample_a.incident_id,
        split=sample_a.split,
        horizon_seconds=sample_a.horizon_seconds,
        incident_trigger_utc=sample_a.incident_trigger_utc,
        cutoff_utc=sample_a.cutoff_utc,
        model_sequence=sample_a.model_sequence,
        label=PreparedLabel(
            sample_id=sample_a.sample_id,
            snapshot_id="different",
            target_service="gateway",
            target_service_index=SERVICES.index("gateway"),
            fault_active=False,
            fault_type="different",
            severity=99.0,
        ),
        baseline_snapshot_ids=(),
        incident_snapshot_ids=(),
    )
    baseline = DependencyAwareBaseline()
    assert baseline.predict(sample_a) == baseline.predict(sample_b)
    assert baseline.predict(sample_a).scores[3] == 0.0


def test_dependency_aware_baseline_handles_empty_edges_and_isolated_nodes():
    step = _step(observed=[True, False, True, False, True, False, True], edges=())
    output = DependencyAwareBaseline().predict(_sample(step))
    assert len(output.scores) == len(SERVICES)
    assert output.scores[1] == 0.0
    assert output.scores[3] == 0.0
    assert all(score == 0.0 for score in output.scores)


def test_runner_rejects_held_out_test_split_before_dataset_access(tmp_path):
    try:
        run_baselines(tmp_path / "dataset", tmp_path / "output", splits=("test",))
    except ValueError as exc:
        assert "train and validation" in str(exc)
    else:
        raise AssertionError("baseline runner accepted held-out test split")
