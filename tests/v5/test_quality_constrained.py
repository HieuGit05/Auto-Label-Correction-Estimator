"""V5 quality-constrained feasibility: option menu, region coverage and the Lagrangian choice."""

import numpy as np
import pandas as pd
import pytest

from alce.object_errors.quality_constrained import (
    EntryTable,
    OptionValues,
    best_constant,
    coverage,
    evaluate_menu,
    lagrangian_gap,
    option_menu,
)
from alce.object_errors.workflow_cost import WorkflowParameters

SETTINGS = {
    "menu": {
        "search_seconds": [3, 60],
        "box_check_seconds": [0.5, 8],
        "region_counts": [1],
        "region_seconds": [3],
        "manual_search_seconds": [60],
        "quick_review_maximum_search_seconds": 12,
        "quick_review_maximum_box_check_seconds": 1,
    }
}


def table() -> EntryTable:
    return EntryTable(
        index=pd.Index(["a"]),
        codes=np.array([0, 0, 0]),
        is_box=np.array([True, False, False]),
        fix=np.array([4.0, 10.0, 10.0]),
        weight=np.array([1.0, 1.5, 1.0]),
        critical=np.array([0.0, 1.0, 0.0]),
        size=np.array(["medium", "small", "small"], dtype=object),
        centre_x=np.array([np.nan, 5.0, 500.0]),
        centre_y=np.array([np.nan, 5.0, 500.0]),
        prelabels=np.array([4.0]),
        manual_sizes=np.array([[3.0, 2.0, 0.0]]),
        manual_weighted_sizes=np.array([[2.0, 2.0, 0.0]]),
        manual_critical_sizes=np.array([[1.0, 0.0, 0.0]]),
    )


REGIONS = pd.DataFrame(
    {
        "image_id": ["a"],
        "x1": [0.0],
        "y1": [0.0],
        "x2": [10.0],
        "y2": [10.0],
        "area_fraction": [0.01],
        "expected_objects": [1.0],
    }
)


def test_menu_maps_options_to_the_three_decisions():
    menu = option_menu(SETTINGS)
    assert len(menu) == 2 * 2 * 2 + 1
    assert set(menu["decision"]) == {"quick_review", "correction", "manual_annotation"}
    quick = menu[menu["decision"] == "quick_review"]
    assert (quick["family"] == "uniform_review").all() and (quick["search"] <= 12).all()


def test_coverage_uses_centres_inside_the_top_regions():
    area, used = coverage(table(), REGIONS, top=1)
    assert np.isnan(area[0]) and area[1] == pytest.approx(0.01) and np.isnan(area[2])
    assert used.tolist() == [1.0]


def test_region_check_raises_detection_only_for_covered_objects():
    parameters = WorkflowParameters()
    menu = option_menu(SETTINGS)
    values = evaluate_menu(table(), REGIONS, menu, parameters)
    uniform = menu.index[
        (menu["family"] == "uniform_review") & (menu["search"] == 3) & (menu["check"] == 0.5)
    ][0]
    guided = menu.index[
        (menu["family"] == "region_guided_review") & (menu["search"] == 3) & (menu["check"] == 0.5)
    ][0]
    assert values.residual[guided, 0] < values.residual[uniform, 0]
    assert values.critical[guided, 0] < values.critical[uniform, 0]
    detection_small = 1 - np.exp(-3 / parameters.search_time_constants[0])
    box = 1 - np.exp(-0.5 / parameters.box_check_time_constants[1])
    expected = 3 + 0.5 * 4 + 4 * box + 20 * detection_small
    assert values.workload[uniform, 0] == pytest.approx(expected)


def test_best_constant_and_lagrangian_bounds():
    workload = np.array([[1.0, 1.0], [5.0, 5.0], [2.0, 9.0]])
    residual = np.array([[4.0, 4.0], [0.0, 0.0], [0.0, 0.0]])
    values = OptionValues(workload, residual, np.zeros_like(workload))
    objects = np.array([10.0, 10.0])
    assert best_constant(values, objects, 0.1) == 1
    gap = lagrangian_gap(values, objects, 0.1, np.logspace(-2, 3, 200))
    assert gap["feasible_mean_workload"] == pytest.approx(3.5)  # option 2 then option 1
    assert gap["dual_lower_bound"] <= gap["feasible_mean_workload"] + 1e-9
