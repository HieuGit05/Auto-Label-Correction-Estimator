"""V5 review V1: the independent formula re-computation on hand-computed values."""

import math

import numpy as np
import pandas as pd
import pytest

from alce.service.v5_technical_check import independent_duplicate_flags, maximum_difference
from alce.service.v5_validation_formulas import (
    FormulaConstants,
    ImageInputs,
    correction_cost,
    decision,
    effort,
    expected_counts,
    recompute,
)


def constants(**overrides) -> FormulaConstants:
    values = dict(
        create=10.0,
        delete=1.5,
        resize=4.0,
        relabel=2.5,
        penalty_factor=2.0,
        quick_check=0.5,
        region_check=3.0,
        targeted_setup=5.0,
        quick_review_glance=12.0,
        full_review_scan=10.0,
        full_review_verify=1.0,
        manual_scan=30.0,
        targeted_glance=8.0,
        targeted_verify=8.0,
        search_time_constants={"small": 28.47, "medium": 4.33, "large": 4.33},
        box_time_constants={"small": 4.75, "medium": 0.72, "large": 0.72},
        region_size_bucket="small",
        effort_cut_points={"original": {"medium_from": 0.2, "high_from": 0.6}},
    )
    values.update(overrides)
    return FormulaConstants(**values)


def empty_frames():
    return (
        pd.DataFrame(columns=["pred_id", "p_missing", "size_bucket"]),
        pd.DataFrame(columns=["pred_id", "expected_objects"]),
        pd.DataFrame(columns=["region_key", "expected_objects", "area_fraction"]),
    )


def two_box_image(region_share: float = 0.0) -> ImageInputs:
    boxes = pd.DataFrame(
        {
            "pred_id": [1, 2],
            "p_delete": [0.5, 0.0],
            "p_duplicate_given_delete": [0.4, 0.0],
            "p_resize_given_keep": [0.2, 0.5],
            "p_relabel_given_keep": [0.0, 0.1],
            "size_bucket": ["medium", "large"],
        }
    )
    candidates = pd.DataFrame({"pred_id": [7], "p_missing": [0.3], "size_bucket": ["small"]})
    _, merged, regions = empty_frames()
    return ImageInputs(boxes, candidates, merged, regions, region_share)


def test_expected_counts_by_hand():
    counts = expected_counts(two_box_image(region_share=0.7))
    assert counts["expected_delete"] == pytest.approx(0.5)
    assert counts["expected_duplicate"] == pytest.approx(0.2)
    assert counts["expected_resize"] == pytest.approx(0.5 * 0.2 + 0.5)
    assert counts["expected_relabel"] == pytest.approx(0.1)
    assert counts["expected_add"] == pytest.approx(1.0)
    assert counts["expected_ground_truth"] == pytest.approx(2 - 0.5 + 1.0)


def test_duplicate_is_not_charged_twice():
    cost = correction_cost(two_box_image(), constants())
    box_one = 0.5 * 1.5 + 0.5 * (0.2 * 4.0)
    box_two = 0.5 * 4.0 + 0.1 * 2.5
    assert cost["correction_cost"] == pytest.approx(box_one + box_two + 10.0 * 0.3)
    assert cost["correction_cost_if_duplicate_double_counted"] == pytest.approx(
        cost["correction_cost"] + 1.5 * 0.2
    )


def test_effort_is_capped_and_uses_at_least_one_object():
    values = effort(25.0, 0.2, constants())
    assert values["correction_ratio"] == pytest.approx(2.5)
    assert values["effort_score"] == 1.0
    assert values["levels"]["original"] == "high"
    assert effort(3.0, 3.0, constants())["levels"]["original"] == "low"


def test_empty_image_costs_only_fixed_steps():
    boxes = pd.DataFrame(
        columns=[
            "pred_id",
            "p_delete",
            "p_duplicate_given_delete",
            "p_resize_given_keep",
            "p_relabel_given_keep",
            "size_bucket",
        ]
    )
    candidates, merged, regions = empty_frames()
    candidates = pd.DataFrame({"pred_id": [1], "p_missing": [0.0], "size_bucket": ["small"]})
    values = recompute(ImageInputs(boxes, candidates, merged, regions, 0.0), constants())
    workflows = values["workflows"]
    assert values["cost"]["correction_cost"] == 0.0
    assert workflows["quick_review"]["annotation_workload"] == pytest.approx(12.0)
    assert workflows["manual"]["annotation_workload"] == pytest.approx(30.0)
    assert workflows["full_review"]["decision_objective"] == pytest.approx(10.0)
    assert values["decision"]["workflow"] == "full_review"


def test_quick_review_detection_follows_the_exponential_law():
    image = two_box_image()
    values = recompute(image, constants())["workflows"]["quick_review"]
    medium_box = 1 - math.exp(-0.5 / 0.72)
    large_box = medium_box
    small_search = 1 - math.exp(-12.0 / 28.47)
    fix = [0.5 * 1.5 + 0.5 * 0.8, 0.5 * 4.0 + 0.1 * 2.5, 3.0]
    found = [medium_box, large_box, small_search]
    correction = sum(f * d for f, d in zip(fix, found, strict=True))
    assert values["correction_seconds"] == pytest.approx(correction)
    assert values["annotation_workload"] == pytest.approx(12.0 + 0.5 * 2 + correction)
    residual_cost = sum(f * (1 - d) for f, d in zip(fix, found, strict=True))
    assert values["decision_objective"] == pytest.approx(
        values["annotation_workload"] + 2.0 * residual_cost
    )


def test_decision_takes_the_first_minimum_in_fixed_order():
    workflow = {"annotation_workload": 1.0, "residual_errors": 0.0, "residual_cost": 0.0}
    values = {
        "quick_review": {**workflow, "decision_objective": 5.0},
        "targeted_model": {**workflow, "decision_objective": 5.0},
        "full_review": {**workflow, "decision_objective": 6.0},
        "manual": {**workflow, "annotation_workload": 4.0, "decision_objective": 9.0},
    }
    result = decision(values)
    assert result["workflow"] == "quick_review"
    assert result["saving_rate"] == pytest.approx(0.75)


def test_independent_duplicate_rule_keeps_the_most_confident_box():
    boxes = pd.DataFrame(
        {
            "image_id": ["a"] * 4,
            "pred_id": [1, 2, 3, 4],
            "class_id": [0, 0, 0, 1],
            "confidence": [0.4, 0.9, 0.5, 0.9],
            "x1": [0.0, 1.0, 100.0, 0.0],
            "y1": [0.0, 0.0, 100.0, 0.0],
            "x2": [10.0, 11.0, 110.0, 10.0],
            "y2": [10.0, 10.0, 110.0, 10.0],
        }
    )
    flags = independent_duplicate_flags(boxes, minimum_iou=0.7)
    assert flags.tolist() == [True, False, False, False]


def test_maximum_difference_treats_shared_nan_as_equal_and_shape_change_as_infinite():
    assert maximum_difference([np.nan, 1.0], [np.nan, 1.5]) == pytest.approx(0.5)
    assert maximum_difference([1.0], [1.0, 2.0]) == math.inf
    assert maximum_difference([np.nan], [1.0]) == math.inf
