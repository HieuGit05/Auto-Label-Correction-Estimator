"""P4.2 S0 retake diagnostics: pure helpers (no data, no torch)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alce.object_errors.retake_diagnostics import (
    box_iou,
    change_kind,
    classify_levels,
    cross_fitted_isotonic,
    decision_of,
    old_formula_cost,
    oriented_auroc,
    tune_level_thresholds,
)

PROFILE = {"scan": 5, "verify": 2, "add": 10, "delete": 1.5, "resize": 4, "relabel": 2.5}
MAPPING = {
    "quick_review": "quick_review",
    "targeted_model": "correction",
    "full_review": "correction",
    "manual": "manual_annotation",
}


def test_old_formula_reproduces_the_demo_example():
    # retake document: 30 cars all correct -> ~65 s; 4 objects all missed -> ~45 s
    good_dense = old_formula_cost(30, 0, 0, 0, 0, PROFILE)
    bad_sparse = old_formula_cost(0, 4, 0, 0, 0, PROFILE)
    assert float(good_dense) == 65.0
    assert float(bad_sparse) == 45.0
    assert good_dense > bad_sparse


def test_old_formula_counts_every_operation():
    cost = old_formula_cost([2], [1], [1], [1], [1], PROFILE)
    assert cost[0] == pytest.approx(5 + 4 + 10 + 1.5 + 4 + 2.5)


def test_decision_mapping_has_three_outputs_and_rejects_unknown_routes():
    decisions = decision_of(["quick_review", "targeted_model", "full_review", "manual"], MAPPING)
    assert list(decisions) == ["quick_review", "correction", "correction", "manual_annotation"]
    assert set(MAPPING.values()) == {"quick_review", "correction", "manual_annotation"}
    with pytest.raises(ValueError, match="without a decision mapping"):
        decision_of(["targeted_oracle"], MAPPING)


def test_level_thresholds_separate_perfectly_separable_scores():
    score = np.r_[
        np.linspace(0.30, 0.35, 20), np.linspace(0.40, 0.45, 20), np.linspace(0.6, 0.7, 20)
    ]
    observed = np.array(["low"] * 20 + ["medium"] * 20 + ["high"] * 20)
    medium_from, high_from, f1 = tune_level_thresholds(score, observed, 0.01)
    assert f1 == pytest.approx(1.0)
    assert 0.35 < medium_from <= 0.40 < 0.45 < high_from <= 0.6
    assert list(classify_levels([0.1, 0.5, 0.9], 0.2, 0.6)) == ["low", "medium", "high"]


def test_oriented_auroc_reports_direction_and_handles_one_class():
    labels = np.array([0, 0, 1, 1])
    assert oriented_auroc(labels, [0.1, 0.2, 0.8, 0.9])["direction"] == "higher_for_positive"
    reversed_result = oriented_auroc(labels, [0.9, 0.8, 0.2, 0.1])
    assert reversed_result["direction"] == "lower_for_positive"
    assert reversed_result["separation"] == pytest.approx(1.0)
    assert oriented_auroc([1, 1], [0.1, 0.2])["auroc"] is None


def test_cross_fitted_isotonic_is_out_of_fold():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(20), 10)
    predicted = rng.uniform(0, 5, len(groups))
    observed = 2 * predicted
    observed[groups == 3] += 1000.0  # an outlier group must not inflate its own fitted values
    fitted = cross_fitted_isotonic(predicted, observed, groups, folds=5, seed=1)
    assert fitted.shape == predicted.shape
    assert fitted[groups == 3].max() < 1000.0
    clean = cross_fitted_isotonic(predicted, 2 * predicted, groups, folds=5, seed=1)
    assert pd.Series(clean).corr(pd.Series(predicted), method="spearman") > 0.9
    assert np.abs(clean - 2 * predicted).mean() < 0.5


def test_change_kind_labels_every_corruption():
    natural = pd.DataFrame(
        {
            "pred_id": [0, 1, 2],
            "class_id": [2, 2, 3],
            "x1": [0.0, 10.0, 20.0],
            "y1": [0.0, 0.0, 0.0],
            "x2": [5.0, 15.0, 25.0],
            "y2": [5.0, 5.0, 5.0],
        }
    )
    corrupted = natural.copy()
    corrupted.loc[1, ["x1", "x2"]] = [12.0, 17.0]  # shifted
    corrupted.loc[2, "class_id"] = 4  # relabelled
    corrupted = pd.concat(
        [corrupted, natural.iloc[[0]].assign(pred_id=10)], ignore_index=True
    )  # injected copy
    kinds = change_kind(natural, corrupted)
    assert kinds.to_dict() == {0: "unchanged", 1: "shifted", 2: "relabelled", 10: "injected"}


def test_box_iou_rowwise():
    first = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10]], float)
    second = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    assert box_iou(first, second) == pytest.approx([1.0, 50 / 150, 0.0])
