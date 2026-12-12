"""S5 protocol lock: parity helpers, acceptance table and the declared P5 evaluation protocol."""

from __future__ import annotations

import numpy as np
import pandas as pd

from alce.configuration import load_configuration
from alce.object_errors.protocol_lock import (
    OPERATIONS,
    acceptance_table,
    frame_parity,
    locked_parity,
    operation_parity,
)


def test_frame_parity_identical_and_different() -> None:
    baseline = pd.DataFrame({"image_id": ["a", "b"], "x": [1.0, np.nan], "route": ["q", "f"]})
    assert frame_parity(baseline.iloc[::-1].reset_index(drop=True), baseline)["identical"]
    changed = baseline.assign(x=[1.5, np.nan], extra=[0, 0])
    result = frame_parity(changed, baseline)
    assert not result["identical"]
    assert result["max_abs_difference"] == 0.5
    assert result["only_in_new"] == ["extra"]
    assert not frame_parity(baseline.assign(route=["q", "q"]), baseline)["identical"]


def test_locked_parity_ignores_run_specific_keys() -> None:
    baseline = {"version": "1", "git_commit": "a", "maps": {"x": [1, 2]}, "side": 12}
    same = {"version": "2", "git_commit": "b", "maps": {"x": [1, 2]}, "side": 12}
    assert locked_parity(same, baseline)["identical"]
    assert locked_parity({**same, "side": 8}, baseline)["differing_keys"] == ["side"]


def _synthetic(values: dict) -> dict:
    return {
        "operations": {
            operation: {"mean_spearman_predicted": value, "monotone_share_predicted": 0.5}
            for operation, value in values.items()
        }
    }


def test_operation_parity_allows_only_duplicate_to_change() -> None:
    baseline = _synthetic({operation: 0.1 for operation in OPERATIONS})
    assert operation_parity(
        _synthetic({**{o: 0.1 for o in OPERATIONS}, "duplicate": 0.9}), baseline
    )["passes"]
    assert not operation_parity(
        _synthetic({**{o: 0.1 for o in OPERATIONS}, "shift": 0.2}), baseline
    )["passes"]


def test_acceptance_table_statuses() -> None:
    evaluation = load_configuration("v5/p5_evaluation")["acceptance"]
    values = {operation: 0.95 if operation == "delete" else 0.1 for operation in OPERATIONS}
    corruption = {
        "natural_errors": {
            "good_bad_auroc_predicted_score": {"auroc": 0.97, "ci95": [0.95, 0.99]},
            "good_images_spearman_predicted_score_vs_gt_count": -0.2,
        },
        "synthetic_errors": _synthetic(values),
        "acceptance": {
            "status": "x",
            "synthetic_level_spearman": {"value": 0.1, "threshold": 0.5, "passes_point": False},
        },
    }
    levels = {
        "good_images_predicted_low": {
            "original_cut_points": {"predicted_low_share": 0.1},
            "cal_b_tuned": {"predicted_low_share": 0.6},
        }
    }
    change = {"1": {"predicted_assigned_class_error": 0.0}}
    severity = {
        "decision": {"protocol_weighting": "assigned_class"},
        "corruption": {
            "responses": {
                "relabel_same_group": {"change_by_fraction": {"1": {**change["1"]}}},
                "relabel_cross_group": {
                    "change_by_fraction": {"1": {"predicted_assigned_class_error": 0.02}}
                },
            }
        },
    }
    weak = {
        "paired_pretrained_minus_fine_tuned": {
            "predicted_effort_score": {"difference": 0.13, "ci95": [0.12, 0.14]}
        }
    }
    table = acceptance_table(evaluation, corruption, levels, severity, weak)
    criteria = table["criteria"]
    assert criteria["natural_good_bad_auroc"]["status"] == "met"
    assert criteria["corruption_level_spearman_delete"]["status"] == "met"
    assert criteria["corruption_level_spearman_shift"]["status"] == "not met"
    assert not table["primary_all_met"]
    assert criteria["good_images_predicted_low_share_cal_b_tuned"]["status"] == "met"
    assert criteria["relabel_same_group_risk_rise_below_cross_group"]["status"] == "met"
    assert criteria["weak_detector_predicted_effort_higher"]["status"] == "met"
    assert criteria["p4_1_proposed_synthetic_level_spearman"]["status"] == "not met"
    assert all("development only" in row["evidence"] for row in criteria.values())


def test_p5_protocol_keeps_original_targets_and_reused_holdout() -> None:
    evaluation = load_configuration("v5/p5_evaluation")
    primary = evaluation["acceptance"]["primary_retake_targets"]
    assert primary["natural_good_bad_auroc_minimum"] == 0.9
    assert primary["controlled_corruption_level_spearman_minimum"] == 0.9
    assert "reused holdout" in evaluation["final_test"]["nature"]
    assert set(evaluation["decision_outputs"].values()) == {
        "quick_review",
        "correction",
        "manual_annotation",
    }
    assert evaluation["effort_levels"]["ground_truth"] == {"medium_from": 0.2, "high_from": 0.6}


def test_attach_box_context_feeds_the_duplicate_rule() -> None:
    import pytest

    from alce.object_errors.box_rules import apply_box_rules
    from alce.object_errors.corruption_experiment import attach_box_context

    predictions = pd.DataFrame(
        {
            "image_id": ["v", "v", "v"],
            "pred_id": [0, 1, 2],
            "class_id": [2, 2, 2],
            "confidence": [0.9, 0.8, 0.7],
            "x1": [0.0, 0.0, 50.0],
            "y1": [0.0, 0.0, 50.0],
            "x2": [10.0, 10.0, 60.0],
            "y2": [10.0, 10.0, 60.0],
        }
    )
    scores = pd.DataFrame(
        {
            "image_id": ["v"] * 3,
            "pred_id": [2, 0, 1],
            "p_delete": [0.1] * 3,
            "p_duplicate_given_delete": [0.1] * 3,
            "p_resize_given_keep": [0.1] * 3,
            "p_severe_given_keep": [0.1] * 3,
            "p_relabel_given_keep": [0.1] * 3,
        }
    )
    merged = attach_box_context(scores, predictions)
    settings = {"box_rules": {"duplicate": {"enabled": True, "minimum_iou": 0.95}}}
    result = apply_box_rules({"prelabels": merged}, settings)
    assert result["rule_marked_boxes"] == 1
    marked = result["prelabels"].set_index("pred_id")["p_delete"]
    assert marked[1] == 1.0 and marked[0] == 0.1 and marked[2] == 0.1
    with pytest.raises(ValueError):
        attach_box_context(scores.assign(pred_id=[5, 0, 1]), predictions)
