"""P4.2 after the S1/S2/S2B review: Duplicate Rule in the main pipeline, limit analyses
(denominator scenarios, severity oracle hook) and the weak-detector configuration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alce.configuration import load_configuration
from alce.data.schema import CLASS_ID_BY_NAME
from alce.object_errors.box_rules import apply_box_rules
from alce.object_errors.limit_analyses import DENOMINATOR_SCENARIOS, denominator_scores
from alce.object_errors.severity import (
    SeverityPriors,
    SeveritySettings,
    observed_quality,
    predicted_quality_parts,
)
from alce.object_errors.workflow_cost import WorkflowParameters

CAR, TRUCK = CLASS_ID_BY_NAME["car"], CLASS_ID_BY_NAME["truck"]
BUCKETS = {"small_maximum_area": 1024.0, "medium_maximum_area": 9216.0}


def _calibrated():
    prelabels = pd.DataFrame(
        {
            "image_id": ["a", "a", "a"],
            "pred_id": [0, 1, 2],
            "class_id": [CAR, CAR, CAR],
            "confidence": [0.9, 0.8, 0.7],
            "x1": [0.0, 0.0, 300.0],
            "y1": [0.0, 0.0, 0.0],
            "x2": [100.0, 100.0, 400.0],
            "y2": [100.0, 100.0, 100.0],
            "p_delete": [0.1, 0.1, 0.1],
            "p_duplicate_given_delete": [0.2, 0.2, 0.2],
            "p_resize_given_keep": [0.1, 0.1, 0.1],
            "p_severe_given_keep": [0.0, 0.0, 0.0],
            "p_relabel_given_keep": [0.1, 0.1, 0.1],
        }
    )
    return {"prelabels": prelabels}


def test_main_pipeline_applies_the_duplicate_rule_only_when_enabled():
    settings = load_configuration("v5/aggregation")
    assert settings["box_rules"]["duplicate"]["enabled"] is True
    assert settings["box_rules"]["duplicate"]["minimum_iou"] == 0.95
    calibrated = apply_box_rules(_calibrated(), settings)
    assert calibrated["rule_marked_boxes"] == 1
    assert calibrated["prelabels"]["p_delete"].tolist() == [0.1, 1.0, 0.1]
    unchanged = apply_box_rules(_calibrated(), {"box_rules": {"duplicate": {"enabled": False}}})
    assert "rule_marked_boxes" not in unchanged
    assert apply_box_rules(_calibrated(), {}) is not None


def _component_frame():
    return pd.DataFrame(
        {
            "expected_add": [1.0, 0.0],
            "expected_delete": [0.5, 2.0],
            "expected_resize": [1.0, 0.0],
            "expected_relabel": [0.0, 1.0],
            "observed_add_count": [3.0, 0.0],
            "observed_delete_count": [0.0, 4.0],
            "observed_resize_count": [1.0, 0.0],
            "observed_relabel_count": [0.0, 1.0],
            "prelabel_count": [5.0, 10.0],
            "observed_ground_truth_count": [8.0, 6.0],
            "reference_ground_truth": [5.0, 7.0],
        }
    )


def test_denominator_scenarios_isolate_numerator_and_denominator():
    parameters = WorkflowParameters.from_configuration(None, load_configuration("v5/workflow"))
    frame = _component_frame()
    frame["expected_ground_truth"] = (
        frame["prelabel_count"] - frame["expected_delete"] + frame["expected_add"]
    )
    frame["predicted_correction_cost"] = (
        parameters.create * frame["expected_add"]
        + parameters.delete * frame["expected_delete"]
        + parameters.resize * frame["expected_resize"]
        + parameters.relabel * frame["expected_relabel"]
    )
    frame["observed_correction_cost"] = (
        parameters.create * frame["observed_add_count"]
        + parameters.delete * frame["observed_delete_count"]
        + parameters.resize * frame["observed_resize_count"]
        + parameters.relabel * frame["observed_relabel_count"]
    )
    scores = denominator_scores(frame, parameters)
    assert list(scores.columns) == list(DENOMINATOR_SCENARIOS)
    observed = frame["observed_correction_cost"] / (
        parameters.create * frame["observed_ground_truth_count"]
    )
    np.testing.assert_allclose(scores["oracle_all"], observed.clip(0, 1))
    # E[ADD] and E[DELETE] oracles together make the predicted G the true G
    oracle_cost = (
        frame["predicted_correction_cost"]
        + parameters.create * (frame["observed_add_count"] - frame["expected_add"])
        + parameters.delete * (frame["observed_delete_count"] - frame["expected_delete"])
    )
    np.testing.assert_allclose(
        scores["oracle_add_delete"],
        (oracle_cost / (parameters.create * frame["observed_ground_truth_count"])).clip(0, 1),
    )
    np.testing.assert_allclose(
        scores["fixed_reference_denominator"],
        (
            frame["predicted_correction_cost"]
            / (parameters.create * frame["reference_ground_truth"])
        ).clip(0, 1),
    )


def test_oracle_weight_hook_reproduces_observed_quality():
    """GT inputs and GT weights through the inference formula give the observed SQS when the
    localization term agrees (perfect IoU here)."""
    settings = SeveritySettings.from_configuration()
    truth = pd.DataFrame(
        {
            "image_id": ["a", "a"],
            "box_index": [0, 1],
            "x1": [0.0, 200.0],
            "y1": [0.0, 0.0],
            "x2": [100.0, 300.0],
            "y2": [100.0, 100.0],
            "class_id": [CAR, CLASS_ID_BY_NAME["pedestrian"]],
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
    missing = pd.DataFrame(
        {
            "image_id": ["a"],
            "gt_box_index": [1],
            "class_id": [CLASS_ID_BY_NAME["pedestrian"]],
            "size_bucket": ["large"],
        }
    )
    observed = observed_quality(errors, missing, truth, ["a"], settings, BUCKETS)
    priors = SeverityPriors({(CLASS_ID_BY_NAME["pedestrian"], "large"): 1.5}, 1.0, 1.0, {}, 0.0)
    prelabels = pd.DataFrame(
        {
            "image_id": ["a", "a"],
            "class_id": [TRUCK, CAR],
            "size_bucket": ["large", "large"],
            "p_delete": [0.0, 1.0],
            "p_relabel_given_keep": [1.0, 0.0],
            "predicted_iou": [1.0, 0.0],
            "same_group_share": [1.0, 0.0],
            "object_weight": [settings.normal, 0.0],
        }
    )
    candidates = missing.assign(p_missing=1.0, object_weight=settings.critical)
    counts = pd.DataFrame({"expected_add_region_share": [0.0]}, index=pd.Index(["a"]))
    parts = predicted_quality_parts(
        {"prelabels": prelabels, "candidates": candidates}, counts, priors, settings, 0.7, 0.3
    )
    for column in ("weighted_objects", "weighted_errors", "severity_quality_score"):
        assert parts.at["a", column] == pytest.approx(observed.at["a", column])
    # without the hook the assigned class (truck, a large vehicle = critical) sets the weight
    inference = predicted_quality_parts(
        {
            "prelabels": prelabels.drop(columns="object_weight"),
            "candidates": candidates.drop(columns="object_weight"),
        },
        counts,
        priors,
        settings,
        0.7,
        0.3,
    )
    assert inference.at["a", "weighted_objects"] > observed.at["a", "weighted_objects"]


def test_weak_detector_class_mapping_targets_bdd_classes():
    values = load_configuration("v5/weak_detector")
    mapping = values["pretrained"]["coco_to_bdd"]
    assert set(mapping.values()) <= set(CLASS_ID_BY_NAME)
    assert "rider" not in mapping.values()
    assert values["images"]["pilot_part"] == "estimator_val"
