"""P4.1: effort score, corruption generator port, image formula oracle, development sample."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alce.object_errors.controlled_corruption import CorruptionPlan, class_groups
from alce.object_errors.corruption_experiment import _level_rank, development_sample
from alce.object_errors.effort_score import (
    EffortLevels,
    correction_ratio,
    effort_level,
    effort_score,
    level_metrics,
)
from alce.object_errors.followup_analysis import _bins, _slopes, image_formula
from alce.object_errors.quality_score import normalized_error
from alce.object_errors.workflow_cost import WorkflowParameters

GROUPS = {
    "vehicle": ["car", "truck", "bus"],
    "two_wheel": ["bicycle", "motorcycle"],
    "human": ["pedestrian", "rider"],
    "infrastructure": ["traffic light", "traffic sign"],
    "rail": ["train"],
}


# --- effort score -------------------------------------------------------------------------------


def test_correction_ratio_is_unbounded_and_uses_at_least_one_object():
    ratio = correction_ratio([0.0, 10.0, 30.0, 4.5], [5, 0, 1, 3], create_seconds=10.0)
    assert ratio.tolist() == pytest.approx([0.0, 1.0, 3.0, 0.15])  # G = 0 counts as 1
    assert effort_score(ratio).tolist() == pytest.approx([0.0, 1.0, 1.0, 0.15])


def test_correction_ratio_rejects_bad_inputs():
    with pytest.raises(ValueError):
        correction_ratio([1.0], [1], create_seconds=0.0)
    with pytest.raises(ValueError):
        correction_ratio([-1.0], [1], create_seconds=10.0)
    with pytest.raises(ValueError):
        EffortLevels(0.6, 0.2)


def test_effort_levels_boundaries_follow_v4():
    levels = EffortLevels(0.2, 0.6)
    result = effort_level([0.0, 0.1999, 0.2, 0.5999, 0.6, 1.0], levels)
    assert result.tolist() == ["low", "low", "medium", "medium", "high", "high"]


def test_level_metrics_confusion_and_recall():
    observed = ["low", "low", "medium", "high", "high"]
    predicted = ["low", "medium", "medium", "medium", "high"]
    metrics = level_metrics(observed, predicted)
    assert metrics["confusion_observed_rows_predicted_columns"] == [
        [1, 1, 0],
        [0, 1, 0],
        [0, 1, 1],
    ]
    assert metrics["recall"] == {"low": 0.5, "medium": 1.0, "high": 0.5}
    assert metrics["balanced_accuracy"] == pytest.approx(2 / 3)


# --- image formula ------------------------------------------------------------------------------


def _parameters() -> WorkflowParameters:
    from alce.configuration import load_configuration

    return WorkflowParameters.from_configuration(None, load_configuration("v5/workflow"))


def test_image_formula_matches_quality_score_and_cost():
    parameters = _parameters()
    components = pd.DataFrame(
        {
            "prelabel_count": [5.0, 0.0],
            "expected_delete": [1.0, 0.0],
            "expected_matched_severity": [0.5, 0.0],
            "expected_prelabel_cost": [parameters.delete + parameters.resize, 0.0],
            "expected_prelabel_error_objects": [2.0, 0.0],
            "expected_add_b1": [1.0, 0.0],
            "expected_add_region_share": [1.0, 0.0],
        },
        index=["a", "empty"],
    )
    result = image_formula(components, parameters, false_positive_weight=0.5)
    ground_truth = 5 - 1 + 2
    expected = normalized_error(ground_truth, 2, [0.5], 1, 0.5)
    assert result.loc["a", "normalized_error"] == pytest.approx(expected)
    cost = parameters.delete + parameters.resize + 2 * parameters.create
    assert result.loc["a", "correction_cost"] == pytest.approx(cost)
    assert result.loc["a", "correction_ratio"] == pytest.approx(cost / (parameters.create * 6))
    assert result.loc["empty", "normalized_error"] == 0.0  # empty image, nothing predicted


def test_bins_and_slopes():
    assert _bins(np.array([0, 1, 2, 3, 5, 6, 25]), [0, 1, 3, 6, 1000]).tolist() == [
        "0",
        "1-2",
        "1-2",
        "3-5",
        "3-5",
        "6-999",
        "6-999",
    ]
    observed = np.array([0.0, 1.0, 2.0, 3.0])
    shrunk = 1.5 + 0.5 * (observed - 1.5)  # regression to the mean: half the spread
    slopes = _slopes(shrunk, observed)
    assert slopes["prediction_on_observation"] == pytest.approx(0.5)
    assert slopes["observation_on_prediction"] == pytest.approx(2.0)


# --- corruption generator -----------------------------------------------------------------------


def _scene():
    truth = pd.DataFrame(
        {
            "x1": [10.0, 200.0, 400.0, 600.0],
            "y1": [10.0, 10.0, 10.0, 10.0],
            "x2": [60.0, 260.0, 470.0, 680.0],
            "y2": [60.0, 70.0, 80.0, 90.0],
            "class_id": [2, 2, 0, 9],
        }
    )
    predictions = truth.assign(pred_id=[0, 1, 2, 3], confidence=[0.9, 0.8, 0.7, 0.6]).reset_index(
        drop=True
    )
    return predictions, truth


def _plan(operation: str, seed: int = 42) -> CorruptionPlan:
    from alce.data.schema import CLASS_ID_BY_NAME

    predictions, truth = _scene()
    predictions["class_id"] = [
        CLASS_ID_BY_NAME["car"],
        CLASS_ID_BY_NAME["car"],
        CLASS_ID_BY_NAME["pedestrian"],
        CLASS_ID_BY_NAME["traffic sign"],
    ]
    return CorruptionPlan(
        "image",
        operation,
        predictions,
        np.arange(4),
        np.arange(4),
        truth,
        (1280, 720),
        class_groups(GROUPS),
        seed,
        0.6,
        0.2,
        first_new_pred_id=100,
    )


def test_corruption_levels_are_nested_and_deterministic():
    plan = _plan("delete")
    kept = [set(plan.at(f, np.zeros(4, int)).predictions["pred_id"]) for f in (0.25, 0.5, 1.0)]
    assert len(kept[0]) == 3 and len(kept[1]) == 2 and len(kept[2]) == 0
    assert kept[1] <= kept[0]  # a higher level contains the lower one
    again = _plan("delete").at(0.5, np.zeros(4, int)).predictions
    assert set(again["pred_id"]) == kept[1]


def test_duplicates_and_false_boxes_keep_confidences_and_new_ids():
    duplicate = _plan("duplicate").at(0.5, np.zeros(4, int)).predictions
    new = duplicate[duplicate["pred_id"] >= 100]
    assert len(new) == 2
    original = _scene()[0].set_index(["x1", "y1"])["confidence"]
    for row in new.itertuples():
        assert row.confidence == original.loc[(row.x1, row.y1)]
    added = _plan("add").at(1.0, np.array([2, 2, 0, 9])).predictions
    false_boxes = added[added["pred_id"] >= 100]
    assert len(false_boxes) >= 1
    assert set(false_boxes["confidence"]) <= {0.9, 0.8, 0.7, 0.6}


def test_relabel_cross_group_leaves_the_group():
    from alce.data.schema import CLASS_ID_BY_NAME

    groups = class_groups(GROUPS)
    plan = _plan("relabel_cross_group")
    frame = plan.at(1.0, np.zeros(4, int)).predictions
    original = [CLASS_ID_BY_NAME[n] for n in ("car", "car", "pedestrian", "traffic sign")]
    for before, after in zip(original, frame["class_id"], strict=True):
        assert after not in groups[before]


# --- development sample and series rank ---------------------------------------------------------


def test_development_sample_takes_whole_groups_deterministically():
    summary = pd.DataFrame(
        {"image_id": [f"i{k}" for k in range(10)], "group_id": list("aabbccddee")}
    )
    first = development_sample(summary, 3, seed=1)
    assert first == development_sample(summary, 3, seed=1)
    assert len(first) == 4  # two whole groups of two
    chosen_groups = summary.set_index("image_id").loc[first, "group_id"]
    assert chosen_groups.value_counts().eq(2).all()


def test_level_rank_is_nan_for_a_constant_series():
    levels = np.array([0.0, 0.5, 1.0])
    assert np.isnan(_level_rank(levels, np.array([0.3, 0.3, 0.3])))
    assert _level_rank(levels, np.array([0.1, 0.2, 0.4])) == pytest.approx(1.0)
