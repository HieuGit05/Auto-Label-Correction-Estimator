"""Expected true-class weighting of the predicted SQS: confusion smoothing and oracle parity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alce.data.schema import BDD_CLASSES, CLASS_ID_BY_NAME
from alce.object_errors.severity import (
    RelabelConfusion,
    SeverityPriors,
    SeveritySettings,
    observed_quality,
    predicted_quality_parts,
)

CAR, TRUCK = CLASS_ID_BY_NAME["car"], CLASS_ID_BY_NAME["truck"]
PEDESTRIAN, TRAIN = CLASS_ID_BY_NAME["pedestrian"], CLASS_ID_BY_NAME["train"]
BUCKETS = {"small_maximum_area": 1024.0, "medium_maximum_area": 9216.0}


def _relabel_rows(pairs):
    return pd.DataFrame(
        {
            "class_id": [a for a, _ in pairs],
            "gt_class_id": [c for _, c in pairs],
            "is_matched": True,
            "needs_relabel": True,
        }
    )


def test_confusion_rows_are_distributions_without_the_assigned_class():
    rows = _relabel_rows([(TRUCK, CAR)] * 40 + [(CAR, TRUCK)] * 10 + [(CAR, PEDESTRIAN)] * 2)
    confusion = RelabelConfusion.fit(rows, smoothing=5.0)
    np.testing.assert_allclose(confusion.probabilities.sum(axis=1), 1.0)
    assert np.allclose(np.diag(confusion.probabilities), 0.0)
    assert confusion.probabilities[TRUCK, CAR] > 0.9
    # a class never seen as assigned falls back to the pooled true-class distribution
    pooled = confusion.counts.sum(axis=0).astype(float)
    pooled[TRAIN] = 0.0
    np.testing.assert_allclose(confusion.probabilities[TRAIN], pooled / pooled.sum())
    with pytest.raises(ValueError):
        RelabelConfusion.fit(rows, smoothing=0.0)


def test_expected_true_class_weighting_reproduces_the_observed_quality_with_oracle_inputs():
    settings = SeveritySettings.from_configuration()
    truth = pd.DataFrame(
        {
            "image_id": ["a", "a"],
            "box_index": [0, 1],
            "x1": [0.0, 200.0],
            "y1": [0.0, 0.0],
            "x2": [100.0, 300.0],
            "y2": [100.0, 100.0],
            "class_id": [CAR, PEDESTRIAN],
            "occluded": [False, False],
            "truncated": [False, False],
        }
    )
    errors = pd.DataFrame(
        {
            "image_id": ["a", "a"],
            "pred_id": [0, 1],
            "class_id": [TRUCK, CAR],
            "gt_class_id": [CAR, np.nan],
            "gt_box_index": [0, np.nan],
            "is_matched": [True, False],
            "localization_severity": [0.0, np.nan],
            "needs_relabel": [True, False],
            "needs_delete": [False, True],
        }
    )
    missing = pd.DataFrame({"image_id": ["a"], "gt_box_index": [1]})
    observed = observed_quality(errors, missing, truth, ["a"], settings, BUCKETS)
    priors = SeverityPriors({(PEDESTRIAN, "large"): 1.5}, 1.0, 1.0, {}, 0.0)
    one_hot = np.zeros((len(BDD_CLASSES), len(BDD_CLASSES)))
    one_hot[TRUCK, CAR] = 1.0  # the true class of the relabelled truck is known (oracle)
    confusion = RelabelConfusion(one_hot, one_hot, 1.0)
    prelabels = pd.DataFrame(
        {
            "image_id": ["a", "a"],
            "class_id": [TRUCK, CAR],
            "size_bucket": ["large", "large"],
            "p_delete": [0.0, 1.0],
            "p_relabel_given_keep": [1.0, 0.0],
            "predicted_iou": [1.0, 0.0],
        }
    )
    candidates = pd.DataFrame(
        {"image_id": ["a"], "class_id": [PEDESTRIAN], "size_bucket": ["large"], "p_missing": [1.0]}
    )
    counts = pd.DataFrame({"expected_add_region_share": [0.0]}, index=pd.Index(["a"]))
    calibrated = {"prelabels": prelabels, "candidates": candidates}
    expected = predicted_quality_parts(calibrated, counts, priors, settings, 0.7, 0.3, confusion)
    for column in ("weighted_objects", "weighted_errors", "severity_quality_score"):
        assert expected.at["a", column] == pytest.approx(observed.at["a", column])
    # the control (assigned class: truck = large vehicle, critical) inflates the denominator
    control = predicted_quality_parts(calibrated, counts, priors, settings, 0.7, 0.3)
    assert control.at["a", "weighted_objects"] > observed.at["a", "weighted_objects"]


def test_expected_weighting_equals_control_without_relabel_probability():
    settings = SeveritySettings.from_configuration()
    priors = SeverityPriors({}, 1.0, 1.0, {}, 0.0)
    confusion = RelabelConfusion.fit(_relabel_rows([(CAR, TRUCK)] * 5), smoothing=5.0)
    prelabels = pd.DataFrame(
        {
            "image_id": ["a", "a"],
            "class_id": [CAR, PEDESTRIAN],
            "size_bucket": ["large", "small"],
            "p_delete": [0.2, 0.1],
            "p_relabel_given_keep": [0.0, 0.0],
            "predicted_iou": [0.6, 0.9],
        }
    )
    candidates = pd.DataFrame(columns=["image_id", "class_id", "size_bucket", "p_missing"])
    counts = pd.DataFrame({"expected_add_region_share": [0.5]}, index=pd.Index(["a"]))
    calibrated = {"prelabels": prelabels, "candidates": candidates}
    new = predicted_quality_parts(calibrated, counts, priors, settings, 0.7, 0.3, confusion)
    old = predicted_quality_parts(calibrated, counts, priors, settings, 0.7, 0.3)
    pd.testing.assert_frame_equal(new, old)
