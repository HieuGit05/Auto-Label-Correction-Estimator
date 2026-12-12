"""V5 review V3: pure helpers of the equal-quality and ranking analyses (no data needed)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from alce.object_errors.review_analysis import (
    _cheapest,
    _frontier,
    _oriented_isotonic,
    _rate_by_class_and_size,
    _region_coverage,
    _top_share_flags,
)


def test_cheapest_point_per_image_and_unreachable_is_infinite():
    workload = np.array([[10.0, 5.0], [20.0, 8.0], [30.0, 9.0]])
    residual = np.array([[3.0, 1.0], [1.0, 1.0], [0.0, 1.0]])
    result = _cheapest(workload, residual, np.array([1.0, 0.5]))
    assert result[0] == 20.0
    assert np.isinf(result[1])


def test_frontier_reports_cheapest_feasible_point_or_not_reachable():
    points = [
        {"mean_workload": 50.0, "weighted_error_rate": 0.2, "critical_missed_per_image": 0.0},
        {"mean_workload": 80.0, "weighted_error_rate": 0.08, "critical_missed_per_image": 0.05},
        {"mean_workload": 60.0, "weighted_error_rate": 0.09, "critical_missed_per_image": 0.5},
    ]
    result = _frontier(points, [0.1, 0.01], critical_maximum=0.1)
    assert result["0.1"]["status"] == "reached"
    assert result["0.1"]["mean_workload"] == 80.0  # the cheaper point breaks the critical cap
    assert result["0.01"]["status"] == "not reachable in the grid"
    assert result["0.01"]["lowest_rate_in_grid"] == 0.08


def fake_model(entries: pd.DataFrame, image_ids) -> SimpleNamespace:
    return SimpleNamespace(
        entries=entries,
        index=pd.Index(image_ids),
        is_box=(entries["item_kind"] == "prelabel").to_numpy(),
    )


def test_top_share_flags_takes_the_ceiling_share_per_image_and_only_error_boxes():
    entries = pd.DataFrame(
        {
            "image_id": ["a", "a", "b"],
            "item_kind": ["prelabel", "region", "prelabel"],
            "item_key": [2, 2, 7],
        }
    )
    ranking = pd.DataFrame(
        {
            "image_id": ["a", "a", "a", "b", "b"],
            "pred_id": [1, 2, 3, 7, 8],
            "score": [0.1, 0.9, 0.5, 0.2, 0.3],
        }
    )
    flagged, counts = _top_share_flags(fake_model(entries, ["a", "b"]), ranking, 0.25)
    assert flagged.tolist() == [True, False, False]  # b's top box is 8, not the error box 7
    assert counts.tolist() == [1.0, 1.0]


def test_region_coverage_uses_top_regions_and_smallest_area():
    entries = pd.DataFrame(
        {
            "image_id": ["a", "a", "a"],
            "item_kind": ["region", "region", "prelabel"],
            "center_x": [5.0, 50.0, np.nan],
            "center_y": [5.0, 50.0, np.nan],
        }
    )
    regions = pd.DataFrame(
        {
            "image_id": ["a", "a", "a"],
            "x1": [0.0, 0.0, 40.0],
            "y1": [0.0, 0.0, 40.0],
            "x2": [10.0, 100.0, 60.0],
            "y2": [10.0, 100.0, 60.0],
            "area_fraction": [0.01, 0.5, 0.02],
            "expected_objects": [0.9, 0.8, 0.1],
        }
    )
    area, used = _region_coverage(fake_model(entries, ["a"]), regions, top=2)
    assert area[0] == pytest.approx(0.01)
    assert area[1] == pytest.approx(0.5)  # the small region around it is not in the top 2
    assert np.isnan(area[2])
    assert used.tolist() == [2.0]


def test_oriented_isotonic_follows_a_decreasing_relation():
    score = np.linspace(0, 1, 50)
    label = (score < 0.5).astype(float)
    result = _oriented_isotonic(score, label, np.array([0.1, 0.9]))
    assert result[0] > result[1]


def test_rate_by_class_and_size_falls_back_to_the_overall_rate():
    fit = pd.DataFrame({"class_id": [0, 0, 1], "size_bucket": ["small", "small", "large"]})
    labels = pd.Series([1.0, 0.0, 1.0])
    apply = pd.DataFrame({"class_id": [0, 2], "size_bucket": ["small", "small"]})
    assert _rate_by_class_and_size(fit, labels, apply).tolist() == pytest.approx([0.5, 2 / 3])
