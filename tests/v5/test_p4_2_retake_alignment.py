"""P4.2 S1 / S2 / S2B: severity weights, visual verifier inputs and outputs, Duplicate Rule and
hurdle count features (synthetic inputs; no data, no weights)."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from alce.data.schema import CLASS_ID_BY_NAME
from alce.object_errors.hurdle_count import (
    HurdleCountModel,
    uncovered_visual_features,
    visual_columns,
)
from alce.object_errors.severity import (
    SeveritySettings,
    entry_weights,
    matched_severity,
    object_weights,
    observed_quality,
    relabel_factor,
)
from alce.object_errors.visual_verifier import (
    BACKGROUND,
    CONTENT_CLASSES,
    NO_LABEL,
    SupervisionRules,
    VisualVerifier,
    apply_duplicate_rule,
    feature_size,
    group_folds,
    natural_box_labels,
    pooled_box_features,
    redundant_duplicates,
    verifier_columns,
)

CAR, TRUCK = CLASS_ID_BY_NAME["car"], CLASS_ID_BY_NAME["truck"]
PEDESTRIAN = CLASS_ID_BY_NAME["pedestrian"]
SIGN = CLASS_ID_BY_NAME["traffic sign"]
BUCKETS = {"small_maximum_area": 1024.0, "medium_maximum_area": 9216.0}


@pytest.fixture
def severity() -> SeveritySettings:
    return SeveritySettings.from_configuration()


# --- S1 severity ---------------------------------------------------------------------------------


def test_critical_objects_outweigh_normal_and_are_never_reduced(severity):
    weights = object_weights(
        [PEDESTRIAN, PEDESTRIAN, CAR, CAR],
        ["small", "large", "large", "small"],
        [True, False, False, False],
        [False, False, False, False],
        severity,
    )
    assert weights[0] == weights[1] == severity.critical
    assert weights[2] == severity.normal
    assert weights[3] == severity.reduced
    assert severity.critical > severity.normal > severity.reduced


def test_same_group_relabel_is_lighter_than_cross_group(severity):
    factor = relabel_factor([CAR, CAR], [TRUCK, SIGN], severity)
    assert factor[0] == severity.same_group < factor[1] == severity.cross_group
    same, cross = matched_severity(1.0, 0.0, 1.0, factor)
    assert same < cross
    assert matched_severity(1.0, 0.0, 0.0, 1.0) == 0.0
    assert matched_severity(2.0, 1.0, 0.0, 1.0) == 2.0


def _tables():
    truth = pd.DataFrame(
        {
            "image_id": ["a", "a", "b"],
            "box_index": [0, 1, 0],
            "x1": [0.0, 200.0, 0.0],
            "y1": [0.0, 0.0, 0.0],
            "x2": [100.0, 300.0, 100.0],
            "y2": [100.0, 100.0, 100.0],
            "class_id": [CAR, PEDESTRIAN, CAR],
            "occluded": [False, False, False],
            "truncated": [False, False, False],
        }
    )
    errors = pd.DataFrame(
        {
            "image_id": ["a", "b", "b"],
            "pred_id": [0, 0, 1],
            "class_id": [TRUCK, CAR, CAR],
            "gt_class_id": [CAR, CAR, np.nan],
            "gt_box_index": [0, 0, np.nan],
            "is_matched": [True, True, False],
            "localization_severity": [0.0, 0.0, np.nan],
            "needs_relabel": [True, False, False],
            "needs_resize": [False, False, False],
            "needs_delete": [False, False, True],
            "is_error_object": [True, False, True],
        }
    )
    missing = pd.DataFrame({"image_id": ["a"], "gt_box_index": [1]})
    return truth, errors, missing


def test_observed_quality_weights_missed_critical_object_and_same_group_relabel(severity):
    truth, errors, missing = _tables()
    quality = observed_quality(errors, missing, truth, ["a", "b"], severity, BUCKETS)
    # image a: car (1.0) relabelled to truck (same group) + missed pedestrian (critical)
    expected_a = 1.0 - (severity.same_group + severity.critical) / (1.0 + severity.critical)
    assert quality.at["a", "severity_quality_score"] == pytest.approx(expected_a)
    # image b: correct car + one false box
    false_box = severity.false_box_weight
    assert quality.at["b", "severity_quality_score"] == pytest.approx(
        1.0 - false_box / (1.0 + false_box)
    )


def test_entry_weights_follow_entry_order_and_reject_misalignment(severity):
    truth, errors, missing = _tables()
    entries = pd.DataFrame(index=range(3))
    weights = entry_weights(entries, errors, missing, truth, severity, BUCKETS)
    np.testing.assert_allclose(
        weights, [severity.same_group, severity.false_box_weight, severity.critical]
    )
    with pytest.raises(ValueError):
        entry_weights(pd.DataFrame(index=range(2)), errors, missing, truth, severity, BUCKETS)


# --- S2 visual verifier ------------------------------------------------------------------------


def test_pooled_box_features_shape_and_geometry():
    patches = np.random.default_rng(0).normal(size=(9, 16, 4)).astype(np.float32)
    boxes = np.array([[0.0, 0.0, 1280.0, 720.0], [640.0, 360.0, 720.0, 440.0]])
    features = pooled_box_features(patches, boxes, 1280.0, 720.0)
    assert features.shape == (2, feature_size(4))
    np.testing.assert_allclose(features[0, :4], patches.mean(axis=(0, 1)), atol=1e-5)
    assert features[0, 6 * 4] == pytest.approx(0.0)  # log(width / W) of a full-image box


def test_natural_box_labels_content_background_and_suspect_boxes():
    rules = SupervisionRules(0.5, 0.1, 0.5)
    truth = np.array([[0.0, 0.0, 100.0, 100.0]])
    boxes = np.array(
        [
            [0.0, 0.0, 100.0, 100.0],  # matched -> GT class
            [500.0, 500.0, 600.0, 600.0],  # low-confidence pre-label, no overlap -> background
            [700.0, 500.0, 800.0, 600.0],  # confident unmatched pre-label -> no label, no target
            [0.0, 0.0, 100.0, 40.0],  # IoU 0.4 -> no content label, IoU target kept
        ]
    )
    content, target, best = natural_box_labels(
        boxes, [True, True, True, True], [0.9, 0.3, 0.8, 0.9], truth, [PEDESTRIAN], rules
    )
    assert content.tolist() == [PEDESTRIAN, BACKGROUND, NO_LABEL, NO_LABEL]
    assert np.isnan(target[2]) and target[3] == pytest.approx(0.4)
    assert best[0] == pytest.approx(1.0)


def test_verifier_columns_compare_content_with_assigned_class(severity):
    probabilities = np.zeros((2, CONTENT_CLASSES))
    probabilities[0, TRUCK] = 0.8  # assigned car, content looks like a truck
    probabilities[0, CAR] = 0.2
    probabilities[1, BACKGROUND] = 0.9  # assigned car, looks like background
    probabilities[1, SIGN] = 0.1
    columns = verifier_columns(probabilities, [0.9, 0.1], [CAR, CAR], severity.group_of_class)
    assert columns.at[0, "verifier_p_assigned_class"] == pytest.approx(0.2)
    assert columns.at[0, "verifier_p_same_group_other"] == pytest.approx(0.8)
    assert columns.at[0, "same_group_share"] == pytest.approx(1.0)
    assert columns.at[1, "verifier_p_background"] == pytest.approx(0.9)
    assert columns.at[1, "same_group_share"] == pytest.approx(0.0)


def test_verifier_inference_takes_no_ground_truth():
    parameters = set(inspect.signature(VisualVerifier.predict).parameters)
    assert parameters == {"self", "features", "device"}
    parameters = set(inspect.signature(verifier_columns).parameters)
    assert parameters == {"probabilities", "visual_iou", "assigned_classes", "group_of_class"}


def test_group_folds_keep_groups_together():
    groups = np.repeat(np.arange(20), 3)
    folds = group_folds(groups, 5, 0)
    for group in range(20):
        assert len(set(folds[groups == group])) == 1
    assert set(folds) == set(range(5))


# --- Duplicate Rule -----------------------------------------------------------------------


def _prelabels():
    return pd.DataFrame(
        {
            "image_id": ["a"] * 5,
            "pred_id": [0, 1, 2, 3, 4],
            "class_id": [CAR, CAR, CAR, TRUCK, CAR],
            "confidence": [0.6, 0.9, 0.9, 0.9, 0.9],
            "x1": [0.0, 0.0, 0.5, 0.0, 300.0],
            "y1": [0.0] * 5,
            "x2": [100.0, 100.0, 100.5, 100.0, 400.0],
            "y2": [100.0, 100.0, 100.0, 100.0, 400.0],
            "p_delete": [0.1] * 5,
            "p_duplicate_given_delete": [0.2] * 5,
            "p_resize_given_keep": [0.1] * 5,
            "p_severe_given_keep": [0.05] * 5,
            "p_relabel_given_keep": [0.1] * 5,
        }
    )


def test_duplicate_rule_marks_only_redundant_copies():
    prelabels = _prelabels()
    redundant = redundant_duplicates(prelabels, 0.95)
    # cluster {0, 1, 2}: keep pred 1 (highest confidence, lowest id among ties)
    assert redundant.tolist() == [True, False, True, False, False]
    marked, count = apply_duplicate_rule(prelabels, 0.95)
    assert count == 2
    assert marked.loc[redundant, "event_duplicate"].eq(1.0).all()
    assert marked.loc[~redundant, "p_delete"].eq(0.1).all()
    # the expected duplicate count rises by exactly the number of redundant boxes beyond before
    before = (prelabels["p_delete"] * prelabels["p_duplicate_given_delete"]).sum()
    assert marked["event_duplicate"].sum() == pytest.approx(before + 2 * (1 - 0.02))


def test_duplicate_rule_ignores_lower_overlap():
    prelabels = _prelabels()
    prelabels.loc[1, "x1"] = 8.0  # IoU 0.92 with box 0
    prelabels.loc[2, "x1"] = 50.0
    assert not redundant_duplicates(prelabels, 0.95).any()


# --- S2B hurdle ----------------------------------------------------------------------------------


def test_uncovered_visual_features():
    patches = np.random.default_rng(1).normal(size=(9, 16, 4)).astype(np.float32)
    full = uncovered_visual_features(patches, np.array([[0.0, 0.0, 1280.0, 720.0]]), 1280, 720)
    assert len(full) == len(visual_columns(4)) == 9
    np.testing.assert_allclose(full[:4], full[4:8], atol=1e-6)
    assert full[-1] == 0.0
    empty = uncovered_visual_features(patches, np.zeros((0, 4)), 1280, 720)
    assert empty[-1] == 1.0


def test_hurdle_expected_count_is_presence_times_amount():
    generator = np.random.default_rng(2)
    features = pd.DataFrame(generator.normal(size=(400, 3)), columns=["a", "b", "c"])
    counts = np.where(features["a"] > 0, generator.poisson(3, 400) + 1, 0)
    model = HurdleCountModel.fit(features, counts, 0)
    predicted = model.predict(features)
    assert (predicted["amount"] >= 1).all()
    np.testing.assert_allclose(predicted["expected"], predicted["presence"] * predicted["amount"])
    positive = counts > 0
    assert predicted["presence"][positive].mean() > predicted["presence"][~positive].mean()


@pytest.mark.slow
def test_visual_verifier_fits_and_predicts_without_ground_truth():
    pytest.importorskip("torch")
    from alce.object_errors.visual_verifier import NetworkSettings

    generator = np.random.default_rng(3)
    labels = generator.integers(0, CONTENT_CLASSES, 256)
    features = generator.normal(size=(256, 8)).astype(np.float32)
    features[:, 0] += labels
    settings = NetworkSettings.from_mapping(
        {
            "hidden": [16],
            "dropout": 0.0,
            "epochs": 3,
            "batch_size": 64,
            "learning_rate": 0.01,
            "weight_decay": 0.0,
            "iou_loss_weight": 1.0,
        }
    )
    targets = np.where(labels == BACKGROUND, 0.0, np.nan)
    verifier = VisualVerifier.fit(features, labels, targets, settings, 0, "cpu")
    probabilities, iou = verifier.predict(features, "cpu")
    assert probabilities.shape == (256, CONTENT_CLASSES)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert ((iou >= 0) & (iou <= 1)).all()
