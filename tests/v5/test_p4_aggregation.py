"""P4: calibration halves, inspection items, aggregation engine, decision policies, audit."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from alce.object_errors import aggregation_engine as engine
from alce.object_errors import decision_policy as policy
from alce.object_errors.commands import require_scoring_split
from alce.object_errors.delete_audit import sample_delete_boxes
from alce.object_errors.head_calibration import (
    CAL_A,
    calibration_halves,
    cell_target_counts,
)
from alce.object_errors.inspection_items import (
    image_regions,
    merge_regions_into_candidates,
    scale_regions_to_count,
    unified_items,
    window_sums,
)
from alce.object_errors.quality_score import (
    combined_severity,
    localization_severity,
    normalized_error,
)
from alce.object_errors.workflow_cost import WorkflowParameters, evaluate_workflows

PARAMETERS = WorkflowParameters()


def test_final_test_is_never_a_scoring_split():
    require_scoring_split("calibration")
    with pytest.raises(ValueError):
        require_scoring_split("final_test")


def test_calibration_halves_keep_groups_together():
    summary = pd.DataFrame(
        {"image_id": [f"i{k}" for k in range(40)], "group_id": [f"g{k // 2}" for k in range(40)]}
    )
    halves = calibration_halves(summary, 0.5, seed=42)
    by_group = pd.Series(halves.to_numpy(), index=summary["group_id"]).groupby(level=0).nunique()
    assert (by_group == 1).all()
    assert (halves == CAL_A).sum() == 20
    assert halves.equals(calibration_halves(summary, 0.5, seed=42))


def test_cell_target_counts_counts_every_centre():
    sizes = pd.DataFrame({"image_id": ["a"], "width": [80.0], "height": [40.0]})
    targets = pd.DataFrame(
        {"image_id": ["a", "a", "a"], "center_x": [1.0, 2.0, 79.0], "center_y": [1.0, 3.0, 39.0]}
    )
    counts = cell_target_counts(np.array(["a"]), sizes, targets, (4, 8))
    assert counts[0, 0, 0] == 2 and counts[0, 3, 7] == 1 and counts.sum() == 3


def test_window_sums_match_brute_force():
    generator = np.random.default_rng(0)
    cells = generator.random((7, 9))
    sums = window_sums(cells, 3)
    brute = np.array([[cells[r : r + 3, c : c + 3].sum() for c in range(7)] for r in range(5)])
    np.testing.assert_allclose(sums, brute)


def test_image_regions_take_the_heaviest_window_and_remove_it():
    cells = np.zeros((10, 10))
    cells[2, 2], cells[7, 7] = 1.0, 0.5
    regions = image_regions(cells, 3, maximum_regions=5, minimum_expected=0.1)
    assert [round(mass, 3) for _, _, mass, _, _ in regions] == [1.0, 0.5]
    assert (regions[0][3], regions[0][4]) == (2, 2)


def _regions(rows):
    return pd.DataFrame(
        rows,
        columns=[
            "image_id",
            "region_key",
            "x1",
            "y1",
            "x2",
            "y2",
            "peak_x",
            "peak_y",
            "expected_objects",
            "area_fraction",
        ],
    )


def test_region_with_peak_inside_a_candidate_becomes_one_item():
    regions = _regions(
        [
            ("a", 0, 0, 0, 64, 64, 10, 10, 0.4, 0.01),
            ("a", 1, 100, 100, 164, 164, 130, 130, 0.3, 0.01),
        ]
    )
    candidates = pd.DataFrame(
        {
            "image_id": ["a"],
            "pred_id": [7],
            "p_missing": [0.5],
            "x1": [5.0],
            "y1": [5.0],
            "x2": [20.0],
            "y2": [20.0],
            "size_bucket": ["small"],
        }
    )
    kept, merged = merge_regions_into_candidates(regions, candidates)
    assert kept["region_key"].tolist() == [1]
    assert merged[["region_key", "pred_id"]].values.tolist() == [[0, 7]]
    items = unified_items(candidates, kept, merged)
    candidate = items[items["item_kind"] == "candidate"].iloc[0]
    assert candidate["expected_objects"] == pytest.approx(0.9)
    assert len(items) == 2


def test_regions_are_scaled_down_to_the_count_never_up():
    regions = _regions(
        [
            ("a", 0, 0, 0, 1, 1, 0, 0, 2.0, 0.1),
            ("a", 1, 0, 0, 1, 1, 0, 0, 2.0, 0.1),
            ("b", 0, 0, 0, 1, 1, 0, 0, 1.0, 0.1),
        ]
    )
    scaled = scale_regions_to_count(regions, pd.Series({"a": 1.0, "b": 5.0}))
    assert scaled.groupby("image_id")["expected_objects"].sum().to_dict() == pytest.approx(
        {"a": 1.0, "b": 1.0}
    )


def _calibrated(p_delete, p_resize, p_relabel, predicted_iou, p_missing, region_count):
    prelabels = pd.DataFrame(
        {
            "image_id": "a",
            "pred_id": range(len(p_delete)),
            "size_bucket": "medium",
            "p_delete": p_delete,
            "p_duplicate_given_delete": 0.0,
            "p_resize_given_keep": p_resize,
            "p_severe_given_keep": 0.0,
            "p_relabel_given_keep": p_relabel,
            "predicted_iou": predicted_iou,
        }
    )
    keep = 1.0 - prelabels["p_delete"]
    prelabels["event_delete"] = prelabels["p_delete"]
    prelabels["event_duplicate"] = 0.0
    prelabels["event_resize"] = keep * prelabels["p_resize_given_keep"]
    prelabels["event_severe_resize"] = 0.0
    prelabels["event_relabel"] = keep * prelabels["p_relabel_given_keep"]
    candidates = pd.DataFrame(
        {
            "image_id": "a",
            "pred_id": range(len(p_missing)),
            "p_missing": p_missing,
            "size_bucket": "small",
            "x1": 0.0,
            "y1": 0.0,
            "x2": 10.0,
            "y2": 10.0,
        }
    )
    return {
        "prelabels": prelabels,
        "candidates": candidates,
        "images": pd.DataFrame({"image_id": ["a"], "lightgbm_add": [3.0]}),
        "region": {"image_id": np.array(["a"]), "region_count": np.array([region_count])},
    }


def test_expected_pqs_equals_the_ground_truth_formula_at_certain_probabilities():
    # box 0 deleted, box 1 kept with IoU 0.45 and wrong class, box 2 perfect; 1 + 1 missed
    calibrated = _calibrated(
        [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.45, 1.0], [1.0], 1.0
    )
    counts = engine.missing_count_split(calibrated, "b1_plus_b2")
    frame = engine.image_expectations(calibrated, counts, PARAMETERS, 0.5, 0.7, 0.2)
    row = frame.loc["a"]
    severities = combined_severity(localization_severity([0.45, 1.0], 0.7, 0.2), [1.0, 0.0])
    expected = normalized_error(4.0, 2.0, severities, 1.0, 0.5)
    assert row["expected_ground_truth"] == pytest.approx(4.0)
    assert row["predicted_normalized_error"] == pytest.approx(expected)
    # a certain DELETE carries no RESIZE / RELABEL cost
    cost = PARAMETERS.delete + PARAMETERS.resize + PARAMETERS.relabel + 2 * PARAMETERS.create
    assert row["predicted_correction_cost"] == pytest.approx(cost)


def test_lightgbm_count_source_never_gives_a_negative_region_share():
    calibrated = _calibrated([0.0], [0.0], [0.0], [1.0], [0.9, 0.9, 0.9, 0.9], 0.5)
    counts = engine.missing_count_split(calibrated, "image_lightgbm")
    assert counts.loc["a", "expected_add_region_share"] == 0.0
    assert counts.loc["a", "expected_add"] == pytest.approx(3.6)


def test_object_weight_scales_residual_errors_and_defaults_to_one():
    summary = pd.DataFrame({"image_id": ["a"], "prelabel_count": [1]})
    entries = pd.DataFrame(
        {
            "image_id": ["a"],
            "item_kind": ["prelabel"],
            "item_key": [0],
            "fix_cost": [4.0],
            "action_count": [1],
            "size_bucket": ["medium"],
            "region_area_fraction": [np.nan],
        }
    )
    sizes = pd.DataFrame({"small": [0], "medium": [1], "large": [0]}, index=["a"])
    plain = evaluate_workflows(summary, entries, sizes, PARAMETERS, {}, ("quick_review",))
    weighted = evaluate_workflows(
        summary, entries.assign(object_weight=0.25), sizes, PARAMETERS, {}, ("quick_review",)
    )
    assert weighted["quick_review__residual_errors"].iloc[0] == pytest.approx(
        0.25 * plain["quick_review__residual_errors"].iloc[0]
    )
    assert "quick_review__residual_critical_errors" not in plain


def _entries(kind, key, cost, weight=1.0, area=np.nan):
    return pd.DataFrame(
        {
            "image_id": ["a"],
            "item_kind": [kind],
            "item_key": [key],
            "fix_cost": [cost],
            "action_count": [1],
            "size_bucket": ["small"],
            "region_area_fraction": [area],
            "object_weight": [weight],
        }
    )


def test_no_flag_when_the_penalty_factor_is_one():
    entries = _entries("prelabel", 0, 100.0)
    assert len(engine.model_flags(entries, PARAMETERS)) == 1
    assert engine.model_flags(entries, replace(PARAMETERS, penalty_factor=1.0)).empty


def test_merged_item_pays_one_check():
    entries = pd.concat([_entries("candidate", 3, 20.0), _entries("candidate", 3, 20.0)])
    single = engine.model_flags(_entries("candidate", 3, 40.0), PARAMETERS)
    merged = engine.model_flags(entries.reset_index(drop=True), PARAMETERS)
    assert len(merged) == len(single) == 1
    assert merged["benefit"].iloc[0] == pytest.approx(single["benefit"].iloc[0])


def test_unlocated_mass_is_never_flagged():
    entries = _entries("region", engine.UNLOCATED_KEY, 1000.0, 100.0, 1.0)
    assert engine.model_flags(entries, PARAMETERS).empty


def test_quality_constrained_route_respects_the_level_and_falls_back():
    predicted = pd.DataFrame(
        {
            "quick_review__annotation_workload": [10.0, 10.0],
            "quick_review__residual_errors": [5.0, 5.0],
            "manual__annotation_workload": [100.0, 100.0],
            "manual__residual_errors": [1.0, 3.0],
        }
    )
    routes = policy.route_quality_constrained(predicted, ["quick_review", "manual"], 2.0)
    assert routes.tolist() == ["manual", "manual"]
    routes = policy.route_quality_constrained(predicted, ["quick_review", "manual"], 6.0)
    assert routes.tolist() == ["quick_review", "quick_review"]


def test_flagged_region_flags_the_gt_objects_inside_with_one_check():
    entries = pd.DataFrame(
        {
            "image_id": ["a", "a", "a"],
            "item_kind": ["region", "region", "prelabel"],
            "item_key": [11, 12, 4],
            "fix_cost": [10.0, 10.0, 4.0],
            "action_count": [1, 1, 1],
            "size_bucket": ["small"] * 3,
            "region_area_fraction": [0.001, 0.001, np.nan],
            "center_x": [30.0, 500.0, np.nan],
            "center_y": [30.0, 500.0, np.nan],
            "critical_weight": [0.0, 0.0, 0.0],
        }
    )
    flags = pd.DataFrame(
        {
            "image_id": ["a", "a"],
            "item_kind": ["region", "prelabel"],
            "item_key": [0, 4],
            "check_seconds": [3.0, 2.0],
        }
    )
    regions = _regions([("a", 0, 0, 0, 64, 64, 32, 32, 0.5, 0.02)])
    flag_set, flagged = policy.realized_flags(flags, regions, entries, PARAMETERS)
    assert flagged.loc[0, "region_area_fraction"] == pytest.approx(0.02)
    assert flagged.loc[1, "region_area_fraction"] == pytest.approx(0.001)
    region_rows = flag_set[flag_set["item_kind"] == "region"]
    assert region_rows["check_seconds"].sum() == pytest.approx(PARAMETERS.region_check_seconds)
    assert set(region_rows["item_key"]) == {-2, 11}


def test_delete_audit_sample_is_deterministic_and_disjoint():
    generator = np.random.default_rng(1)
    rows = pd.DataFrame(
        {
            "image_id": [f"i{k}" for k in range(200)],
            "pred_id": range(200),
            "needs_delete": generator.random(200) < 0.6,
            "confidence": generator.random(200),
        }
    )
    settings = {"high_confidence_minimum": 0.7, "high_confidence_boxes": 5, "random_boxes": 5}
    first = sample_delete_boxes(rows, settings, 42)
    assert first.equals(sample_delete_boxes(rows, settings, 42))
    high = first[first["sample_kind"] == "high_confidence"]
    assert len(high) == 5 and (high["confidence"] >= 0.7).all()
    assert first["pred_id"].is_unique and first["needs_delete"].all()


def test_spatial_prior_counts_images_per_cell_not_objects():
    from alce.object_errors.spatial_prior import spatial_prior_map

    images = pd.DataFrame({"image_id": ["a", "b"], "width": [80, 80], "height": [40, 40]})
    missing = pd.DataFrame(
        {
            "image_id": ["a", "a", "b", "b"],
            "center_x": [5.0, 6.0, 5.0, 75.0],
            "center_y": [5.0, 5.0, 5.0, 35.0],
            "is_region_estimator_target": [True, True, True, False],
        }
    )
    prior = spatial_prior_map(images, missing, (4, 8))
    assert prior.shape == (4, 8)
    assert prior[0, 0] == 2.0  # two objects of image a in one cell count once, plus image b
    assert prior.sum() == 2.0  # the group-C object of image b is not a region target
