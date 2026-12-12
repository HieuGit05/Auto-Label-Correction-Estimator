"""Golden tests for PQS and the workflow model (expected values computed by hand)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from alce.object_errors.diagnostics import pareto_front, workload_at_residual
from alce.object_errors.quality_score import (
    combined_severity,
    localization_severity,
    normalized_error,
)
from alce.object_errors.workflow_cost import (
    DETECTION_LEGACY_IDEAL_REVIEW,
    DETECTION_PERFECT,
    ITEM_CANDIDATE,
    ITEM_PRELABEL,
    ITEM_REGION,
    WORKFLOW_FULL_REVIEW,
    WORKFLOW_MANUAL,
    WORKFLOW_QUICK_REVIEW,
    WORKFLOW_TARGETED,
    WorkflowParameters,
    choose_workflow,
    evaluate_workflows,
    expected_item_objective,
    expected_prelabel_error_cost,
    flag_benefit,
    oracle_flags,
    review_detection,
    time_constant_from_anchor,
)

# base_v1: verify 2, create 10, delete 1.5, lambda 2; anchors 3 s glance / 0.5 s quick check
# -> 10% small, 50% medium / large; full scan 5 s
SEARCH_SMALL = time_constant_from_anchor(3.0, 0.1)
SEARCH_OTHER = time_constant_from_anchor(3.0, 0.5)
BOX_SMALL = time_constant_from_anchor(0.5, 0.1)
BOX_OTHER = time_constant_from_anchor(0.5, 0.5)
BASE = WorkflowParameters(
    search_time_constants=(SEARCH_SMALL, SEARCH_OTHER, SEARCH_OTHER),
    box_check_time_constants=(BOX_SMALL, BOX_OTHER, BOX_OTHER),
)
LEGACY = replace(BASE, detection_model=DETECTION_LEGACY_IDEAL_REVIEW)
SMALL_REGION = 64 * 64 / 921600


def anchored(seconds, anchor_seconds, anchor_probability):
    """Detection implied by the anchor: 1 - (1 - p) ** (t / t_anchor)."""
    return 1 - (1 - anchor_probability) ** (seconds / anchor_seconds)


@pytest.mark.parametrize(
    ("ground_truth", "missing", "severities", "false_positives", "expected"),
    [
        (0, 0, [], 0, 0.0),
        (30, 0, [0.0] * 30, 0, 0.0),
        (4, 4, [], 0, 1.0),
        (0, 0, [], 20, 1.0),
        (10, 0, [0.0] * 10, 2, 1 / 11),
        (10, 0, [0.0] * 10, 10, 1 / 3),
        (10, 0, [0.2], 0, 0.02),
        (10, 2, [], 2, 3 / 11),
        (10, 2, [0.5], 2, 3.5 / 11),
    ],
)
def test_normalized_error_golden(ground_truth, missing, severities, false_positives, expected):
    value = normalized_error(ground_truth, missing, severities, false_positives, 0.5)
    assert value == pytest.approx(expected, abs=1e-12)


def test_severities():
    severities = localization_severity([0.7, 0.2, 0.45, 0.95], 0.7, 0.2)
    assert severities.tolist() == pytest.approx([0, 1, 0.5, 0])
    assert combined_severity(0.4, 0.0) == pytest.approx(0.4)
    assert combined_severity(0.4, 1.0) == pytest.approx(1.0)


def test_time_constant_reproduces_anchor():
    assert BASE.search_detection(3.0, ["small", "medium"]).tolist() == pytest.approx([0.1, 0.5])
    assert BASE.box_detection(0.5, ["small", "large"]).tolist() == pytest.approx([0.1, 0.5])
    # search over a smaller area is denser: 3 s on half the image = 6 s on the whole image
    assert BASE.search_detection(3.0, ["medium"], 0.5)[0] == pytest.approx(0.75)
    with pytest.raises(ValueError):
        time_constant_from_anchor(3.0, 1.0)


def test_flag_rule_is_derived_from_the_objective():
    generator = np.random.default_rng(0)
    for _ in range(200):
        probability, cost = generator.uniform(0, 1), generator.uniform(0.5, 30)
        unflagged = generator.uniform(0, 1)
        flagged = generator.uniform(unflagged, 1)
        check, penalty = generator.uniform(0, 5), generator.uniform(0.5, 4)
        difference = expected_item_objective(
            probability, cost, unflagged, 0.0, penalty
        ) - expected_item_objective(probability, cost, flagged, check, penalty)
        benefit = flag_benefit(probability * cost, unflagged, flagged, check, penalty)
        assert difference == pytest.approx(float(benefit))


def test_flag_rule_edge_cases():
    # delete of a medium box: 1.5 x (2 - 1) x (1 - 0.5) - 2 = -1.25 -> not flagged
    assert flag_benefit(1.5, 0.5, 1.0, 2.0, 2.0) == pytest.approx(-1.25)
    # missed small object as a region: 10 x 1 x (1 - 0.1) - 3 = 6 -> flagged
    assert flag_benefit(10.0, 0.1, 1.0, 3.0, 2.0) == pytest.approx(6.0)
    # lambda = 1, a flag that does not raise detection, or no error -> never flag
    assert flag_benefit(10.0, 0.1, 1.0, 3.0, 1.0) < 0
    assert flag_benefit(10.0, 0.6, 0.6, 3.0, 2.0) < 0
    assert flag_benefit(0.0, 0.1, 1.0, 0.5, 2.0) < 0


def test_expected_prelabel_cost_does_not_double_count():
    assert expected_prelabel_error_cost(1.0, 0.9, 0.9, BASE) == pytest.approx(1.5)
    # 0.5 x 1.5 + 0.5 x (0.5 x 4 + 0.2 x 2.5)
    assert expected_prelabel_error_cost(0.5, 0.5, 0.2, BASE) == pytest.approx(2.0)


def three_images():
    """clean: one correct box. mixed: one correct box, one false box (medium), one missed small
    object without candidate. empty: no pre-label, ten missed small objects."""
    summary = pd.DataFrame(
        {
            "image_id": ["clean", "mixed", "empty"],
            "prelabel_count": [1, 2, 0],
            "ground_truth_count": [1, 2, 10],
        }
    )
    entries = pd.DataFrame(
        {
            "image_id": ["mixed", "mixed"] + ["empty"] * 10,
            "item_kind": [ITEM_PRELABEL, ITEM_REGION] + [ITEM_REGION] * 10,
            "item_key": [2, 1] + list(range(10)),
            "fix_cost": [1.5, 10.0] + [10.0] * 10,
            "action_count": [1, 1] + [1] * 10,
            "size_bucket": ["medium", "small"] + ["small"] * 10,
            "region_area_fraction": [np.nan, SMALL_REGION] + [SMALL_REGION] * 10,
        }
    )
    size_counts = pd.DataFrame(
        {"small": [0, 1, 10], "medium": [1, 1, 0], "large": [0, 0, 0]},
        index=["clean", "mixed", "empty"],
    )
    return summary, entries, size_counts


def evaluate(parameters):
    summary, entries, size_counts = three_images()
    flags = {"oracle": oracle_flags(entries, parameters)}
    return evaluate_workflows(summary, entries, size_counts, parameters, flags).set_index(
        "image_id"
    )


QUICK, TARGETED = WORKFLOW_QUICK_REVIEW, f"{WORKFLOW_TARGETED}_oracle"


def test_legacy_model_reproduces_p1_v1_numbers():
    evaluation = evaluate(LEGACY)
    # mixed, quick review: workload 3 + 0.5 x 2 + 1.5 x 0.5 + 10 x 0.1 = 5.75
    assert evaluation.at["mixed", f"{QUICK}__annotation_workload"] == pytest.approx(5.75)
    assert evaluation.at["mixed", f"{QUICK}__residual_errors"] == pytest.approx(1.4)
    assert evaluation.at["mixed", f"{QUICK}__decision_objective"] == pytest.approx(25.25)
    # mixed, targeted: only the region is worth a flag -> 4 + 5 + 3 + 0.75 + 10 = 22.75
    assert evaluation.at["mixed", f"{TARGETED}__annotation_workload"] == pytest.approx(22.75)
    assert evaluation.at["mixed", f"{TARGETED}__decision_objective"] == pytest.approx(24.25)
    assert evaluation.at["mixed", f"{WORKFLOW_MANUAL}__decision_objective"] == pytest.approx(25.0)
    assert evaluation.at["mixed", f"{WORKFLOW_FULL_REVIEW}__annotation_workload"] == (
        pytest.approx(20.5)
    )
    assert evaluation.at["mixed", "correction_cost"] == pytest.approx(11.5)
    # empty: targeted 3 + 5 + 30 + 100 = 138, manual 5 + 100 = 105, quick 13 + 2 x 90 = 193
    assert evaluation.at["empty", f"{TARGETED}__decision_objective"] == pytest.approx(138.0)
    assert evaluation.at["empty", f"{WORKFLOW_MANUAL}__decision_objective"] == pytest.approx(105.0)
    assert evaluation.at["empty", f"{QUICK}__decision_objective"] == pytest.approx(193.0)
    # clean: quick 3.5, targeted pays the setup: 8.5
    assert evaluation.at["clean", f"{QUICK}__decision_objective"] == pytest.approx(3.5)
    assert evaluation.at["clean", f"{TARGETED}__decision_objective"] == pytest.approx(8.5)
    choice = choose_workflow(evaluation.reset_index(), "oracle", include_full_review=False)
    assert choice.tolist() == [WORKFLOW_QUICK_REVIEW, WORKFLOW_TARGETED, WORKFLOW_MANUAL]
    # with full review considered: mixed 5 + 4 + 11.5 = 20.5 wins; empty ties with manual at
    # 105 (both assumed to find everything after a 5 s scan), first minimum wins
    with_full = choose_workflow(evaluation.reset_index(), "oracle")
    assert with_full.tolist() == [WORKFLOW_QUICK_REVIEW, WORKFLOW_FULL_REVIEW, WORKFLOW_FULL_REVIEW]


def test_consistent_model_golden():
    evaluation = evaluate(BASE)
    # quick review: anchors make glance / quick check identical to the legacy values
    assert evaluation.at["mixed", f"{QUICK}__decision_objective"] == pytest.approx(25.25)
    # full review, mixed: box checked 2 s, missed small object searched 5 s over the image
    box = anchored(2.0, 0.5, 0.5)
    small = anchored(5.0, 3.0, 0.1)
    workload = 5 + 2 * 2 + 1.5 * box + 10 * small
    residual_cost = 1.5 * (1 - box) + 10 * (1 - small)
    column = f"{WORKFLOW_FULL_REVIEW}__"
    assert evaluation.at["mixed", column + "search_seconds"] == pytest.approx(5.0)
    assert evaluation.at["mixed", column + "verification_seconds"] == pytest.approx(4.0)
    assert evaluation.at["mixed", column + "annotation_workload"] == pytest.approx(workload)
    assert evaluation.at["mixed", column + "residual_errors"] == pytest.approx(2 - box - small)
    assert evaluation.at["mixed", column + "decision_objective"] == pytest.approx(
        workload + 2 * residual_cost
    )
    # manual, empty: 5 s scan, ten small objects each found with the same probability
    assert evaluation.at["empty", f"{WORKFLOW_MANUAL}__annotation_workload"] == pytest.approx(
        5 + 100 * small
    )
    assert evaluation.at["empty", f"{WORKFLOW_MANUAL}__residual_errors"] == pytest.approx(
        10 * (1 - small)
    )
    # targeted, mixed: the region (64 x 64) is searched for glance + 3 s / area share
    region = anchored(3.0 + 3.0 / SMALL_REGION, 3.0, 0.1)
    targeted = 3 + 5 + 0.5 * 2 + 3 + 1.5 * 0.5 + 10 * region
    assert evaluation.at["mixed", f"{TARGETED}__annotation_workload"] == pytest.approx(targeted)
    # components add up for every workflow
    for workflow in (QUICK, TARGETED, WORKFLOW_FULL_REVIEW, WORKFLOW_MANUAL):
        parts = sum(
            evaluation[f"{workflow}__{name}"]
            for name in ("search_seconds", "verification_seconds", "correction_seconds")
        )
        assert np.allclose(parts, evaluation[f"{workflow}__annotation_workload"])


def test_flagged_detection_adds_effort_and_candidate_combines_two_chances():
    entries = pd.DataFrame(
        {
            "item_kind": [ITEM_PRELABEL, ITEM_CANDIDATE, ITEM_REGION],
            "size_bucket": ["small", "small", "medium"],
            "region_area_fraction": [np.nan, SMALL_REGION, 0.01],
        }
    )
    flagged = review_detection(entries, BASE, np.ones(3, dtype=bool))
    assert flagged[0] == pytest.approx(anchored(2.5, 0.5, 0.1))  # quick 0.5 + verify 2
    assert flagged[1] == pytest.approx(1 - 0.9 * (1 - anchored(2.0, 0.5, 0.1)))
    assert flagged[2] == pytest.approx(anchored(3.0 + 3.0 / 0.01, 3.0, 0.5))
    unflagged = review_detection(entries, BASE, None)
    assert (flagged >= unflagged).all()


def test_more_search_never_finds_less_and_perfect_finds_all():
    efforts = np.array([1.0, 5.0, 30.0, 120.0])
    for size in ("small", "medium"):
        detection = BASE.search_detection(efforts, [size] * 4)
        assert (np.diff(detection) > 0).all()
    perfect = replace(BASE, detection_model=DETECTION_PERFECT)
    evaluation = evaluate(perfect)
    for workflow in (QUICK, TARGETED, WORKFLOW_FULL_REVIEW, WORKFLOW_MANUAL):
        assert evaluation[f"{workflow}__residual_errors"].abs().max() == pytest.approx(0.0)


def test_image_objective_is_sum_of_item_objectives():
    summary, entries, size_counts = three_images()
    flags = oracle_flags(entries, BASE)
    evaluation = evaluate(BASE)
    flagged_mask = (
        entries[["item_kind", "item_key"]]
        .apply(tuple, axis=1)
        .isin(set(zip(flags["item_kind"], flags["item_key"], strict=True)))
        .to_numpy()
    )
    detection = review_detection(entries, BASE, flagged_mask)
    for image_id in ("mixed", "empty"):
        rows = np.flatnonzero(entries["image_id"].to_numpy() == image_id)
        total = 0.0
        for row in rows:
            item = entries.iloc[row]
            check = 0.0
            if flagged_mask[row]:
                check = BASE.region_check_seconds if item.item_kind == ITEM_REGION else 2.0
            total += expected_item_objective(1.0, item.fix_cost, detection[row], check, 2.0)
        prelabels = 2 if image_id == "mixed" else 0
        expected = total + BASE.glance_seconds + 0.5 * prelabels + BASE.targeted_setup_seconds
        assert evaluation.at[image_id, f"{TARGETED}__decision_objective"] == pytest.approx(expected)


def test_equal_risk_interpolation():
    front = pareto_front([(5.0, 10.0), (1.0, 50.0), (3.0, 20.0), (3.0, 40.0), (6.0, 30.0)])
    assert front == [(1.0, 50.0), (3.0, 20.0), (5.0, 10.0)]
    assert workload_at_residual(front, 2.0) == pytest.approx(35.0)
    assert workload_at_residual(front, 8.0) == pytest.approx(10.0)
    assert workload_at_residual(front, 0.5) is None
