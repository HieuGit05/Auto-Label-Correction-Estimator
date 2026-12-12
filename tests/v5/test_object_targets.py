"""Golden tests for the V5 error supervision (expected values computed by hand)."""

import pandas as pd
import pytest

from alce.object_errors.candidate_preprocessing import (
    KEPT,
    REMOVED_BY_NMS,
    REMOVED_OVERLAPS_PRELABEL,
    REMOVED_ZERO_AREA,
    CandidateFilterParameters,
    filter_candidates,
)
from alce.object_errors.object_targets import (
    DELETE_BACKGROUND,
    DELETE_DUPLICATE,
    DELETE_OVERLAPS_GROUND_TRUTH,
    DUPLICATE_CROSS_CLASS,
    DUPLICATE_SAME_CLASS,
    MISSING_CANDIDATE,
    MISSING_CONTESTED,
    MISSING_INTERMEDIATE,
    MISSING_NO_CANDIDATE,
    OPERATION_KEEP,
    OPERATION_RESIZE_RELABEL,
    ErrorSupervisionParameters,
    build_image_error_supervision,
    check_summary_identities,
)

CAR, PEDESTRIAN, TRUCK = 2, 0, 3
PARAMETERS = ErrorSupervisionParameters()


def predictions(prelabels=(), candidates=()):
    rows = []
    for is_prelabel, boxes in ((True, prelabels), (False, candidates)):
        for box, class_id, confidence in boxes:
            rows.append(
                {
                    "pred_id": len(rows),
                    "x1": box[0],
                    "y1": box[1],
                    "x2": box[2],
                    "y2": box[3],
                    "class_id": class_id,
                    "confidence": confidence,
                    "is_prelabel": is_prelabel,
                }
            )
    columns = ["pred_id", "x1", "y1", "x2", "y2", "class_id", "confidence", "is_prelabel"]
    return pd.DataFrame(rows, columns=columns)


def ground_truth(boxes=()):
    rows = [
        {
            "box_index": index,
            "x1": box[0],
            "y1": box[1],
            "x2": box[2],
            "y2": box[3],
            "class_id": class_id,
            "occluded": False,
            "truncated": False,
        }
        for index, (box, class_id) in enumerate(boxes)
    ]
    columns = ["box_index", "x1", "y1", "x2", "y2", "class_id", "occluded", "truncated"]
    return pd.DataFrame(rows, columns=columns)


def build(prelabels=(), candidates=(), truths=(), parameters=PARAMETERS):
    result = build_image_error_supervision(
        "image", predictions(prelabels, candidates), ground_truth(truths), parameters
    )
    assert check_summary_identities(result.summary) == []
    return result


def test_empty_image_has_no_error():
    summary = build().summary
    assert summary["error_object_count"] == 0
    assert summary["correction_action_count"] == 0
    assert summary["normalized_error"] == 0.0
    assert summary["prediction_quality_score"] == 1.0


def test_perfect_prelabels():
    boxes = [((0, 0, 100, 100), CAR), ((200, 0, 300, 100), TRUCK), ((400, 0, 440, 90), PEDESTRIAN)]
    result = build(prelabels=[(box, cls, 0.9) for box, cls in boxes], truths=boxes)
    assert result.summary["error_object_count"] == 0
    assert result.summary["quality_true_positive_count"] == 3
    assert result.summary["normalized_error"] == 0.0
    assert all(row["operation"] == OPERATION_KEEP for row in result.prelabel_rows)


def test_all_objects_missed():
    truths = [((index * 100, 0, index * 100 + 50, 50), CAR) for index in range(4)]
    summary = build(truths=truths).summary
    assert summary["add_count"] == 4
    assert summary[f"missing_{MISSING_NO_CANDIDATE}_count"] == 4
    assert summary["normalized_error"] == 1.0


def test_false_positives_only():
    summary = build(prelabels=[((0, 0, 50, 50), CAR, 0.9), ((100, 0, 150, 50), CAR, 0.8)]).summary
    assert summary["delete_count"] == 2
    assert summary["normalized_error"] == 1.0  # (0.5 * 2) / (0 + 0.5 * 2)


def test_duplicate_is_one_delete():
    result = build(
        prelabels=[((0, 0, 100, 100), CAR, 0.9), ((0, 0, 100, 95), CAR, 0.6)],
        truths=[((0, 0, 100, 100), CAR)],
    )
    duplicate = result.prelabel_rows[1]
    assert duplicate["needs_delete"] and duplicate["is_duplicate"]
    assert duplicate["delete_reason"] == DELETE_DUPLICATE
    assert duplicate["duplicate_kind"] == DUPLICATE_SAME_CLASS
    assert duplicate["action_count"] == 1
    assert result.summary["delete_count"] == 1
    assert result.summary["duplicate_count"] == 1
    assert result.summary["correction_action_count"] == 1
    # E = (0 + 0 + 0.5 * 1) / (1 + 0.5)
    assert result.summary["normalized_error"] == pytest.approx(1 / 3)


def test_cross_class_duplicate_of_the_same_object():
    # the car box takes the GT; the truck box describes the same object (IoU 0.95 with it)
    result = build(
        prelabels=[((0, 0, 100, 100), CAR, 0.9), ((0, 0, 100, 95), TRUCK, 0.6)],
        truths=[((0, 0, 100, 100), CAR)],
    )
    duplicate = result.prelabel_rows[1]
    assert duplicate["delete_reason"] == DELETE_DUPLICATE
    assert duplicate["duplicate_kind"] == DUPLICATE_CROSS_CLASS
    assert duplicate["action_count"] == 1 and not duplicate["needs_relabel"]
    assert result.prelabel_rows[0]["duplicate_kind"] is None
    assert result.summary["correction_action_count"] == 1


def test_overlap_with_a_prelabel_alone_is_not_a_duplicate():
    # P0 (shifted 30 px) matches the GT; P1 overlaps P0 with IoU 70 / 130 >= 0.5 but the GT only
    # with IoU 40 / 160 = 0.25: it does not describe the same object -> overlaps_ground_truth
    result = build(
        prelabels=[((30, 0, 130, 100), CAR, 0.9), ((60, 0, 160, 100), CAR, 0.6)],
        truths=[((0, 0, 100, 100), CAR)],
    )
    row = result.prelabel_rows[1]
    assert row["needs_delete"] and not row["is_duplicate"]
    assert row["delete_reason"] == DELETE_OVERLAPS_GROUND_TRUTH
    # two valid overlapping objects, both matched: nothing to delete
    valid = build(
        prelabels=[((0, 0, 100, 100), CAR, 0.9), ((20, 0, 120, 100), CAR, 0.8)],
        truths=[((0, 0, 100, 100), CAR), ((20, 0, 120, 100), CAR)],
    )
    assert valid.summary["delete_count"] == 0 and valid.summary["duplicate_count"] == 0


def test_far_false_positive_is_background():
    result = build(prelabels=[((500, 500, 520, 520), CAR, 0.3)], truths=[((0, 0, 50, 50), CAR)])
    assert result.prelabel_rows[0]["delete_reason"] == DELETE_BACKGROUND


def test_resize_and_relabel_are_one_object_two_actions():
    # GT 100 x 100; prediction shifted 30 px (> max(4, 15)), wrong class
    result = build(prelabels=[((30, 0, 130, 100), TRUCK, 0.9)], truths=[((0, 0, 100, 100), CAR)])
    row = result.prelabel_rows[0]
    assert row["operation"] == OPERATION_RESIZE_RELABEL
    assert row["largest_edge_offset_pixels"] == 30
    assert row["normalized_boundary_deviation"] == pytest.approx(0.3)
    assert result.summary["error_object_count"] == 1
    assert result.summary["correction_action_count"] == 2
    # IoU = 70 x 100 / (130 x 100); s_loc = (0.7 - IoU) / 0.5, s_cls = 1 -> severity 1
    assert result.summary["normalized_error"] == pytest.approx(1.0)


def test_resize_tolerance_depends_on_object_size():
    # small 20 x 20 GT, 3 px shift: within the 4 px tolerance though IoU = 340 / 460 < 0.85
    small = build(prelabels=[((3, 0, 23, 20), CAR, 0.9)], truths=[((0, 0, 20, 20), CAR)])
    row = small.prelabel_rows[0]
    assert row["iou"] == pytest.approx(340 / 460)
    assert not row["needs_resize"]
    assert row["needs_resize_iou_085"] and not row["needs_resize_iou_070"]
    # large 200 x 200 GT: tolerance 0.15 x 200 = 30 px
    within = build(prelabels=[((20, 0, 220, 200), CAR, 0.9)], truths=[((0, 0, 200, 200), CAR)])
    beyond = build(prelabels=[((40, 0, 240, 200), CAR, 0.9)], truths=[((0, 0, 200, 200), CAR)])
    assert not within.prelabel_rows[0]["needs_resize"]
    assert beyond.prelabel_rows[0]["needs_resize"]


def test_missing_object_groups_partition_every_missed_object():
    truths = [
        ((100, 100, 150, 150), CAR),  # 0: exact candidate -> candidate
        ((300, 300, 350, 350), CAR),  # 1: candidate IoU 25/75 = 1/3 -> intermediate
        ((900, 600, 950, 650), CAR),  # 2: nothing near -> no_candidate
        ((500, 500, 550, 550), CAR),  # 3: exact candidate -> candidate
        ((505, 500, 555, 550), CAR),  # 4: same candidate (IoU 45/55) taken by 3 -> contested
    ]
    candidates = [
        ((100, 100, 150, 150), CAR, 0.2),
        ((325, 300, 375, 350), CAR, 0.1),
        ((500, 500, 550, 550), CAR, 0.15),
    ]
    result = build(candidates=candidates, truths=truths)
    groups = {row["gt_box_index"]: row["missing_group"] for row in result.missing_rows}
    assert groups == {
        0: MISSING_CANDIDATE,
        1: MISSING_INTERMEDIATE,
        2: MISSING_NO_CANDIDATE,
        3: MISSING_CANDIDATE,
        4: MISSING_CONTESTED,
    }
    summary = result.summary
    assert summary["add_count"] == 5
    assert summary["positive_candidate_count"] == 2
    assert [row["is_missing_object"] for row in result.candidate_rows] == [True, False, True]
    region_targets = [row["is_region_estimator_target"] for row in result.missing_rows]
    assert sum(region_targets) == 3


def test_candidate_lost_by_filtering_is_reported():
    # pre-label boxes GT 0; GT 1 (missed) has a raw candidate, but it overlaps the pre-label
    # (IoU 90/110 >= 0.5) and is dropped before assignment
    result = build(
        prelabels=[((0, 0, 100, 100), CAR, 0.9)],
        candidates=[((10, 0, 110, 100), CAR, 0.2)],
        truths=[((0, 0, 100, 100), CAR), ((10, 0, 110, 100), CAR)],
    )
    missing = result.missing_rows[0]
    assert missing["raw_candidate_reaches_assignment_iou"]
    assert not missing["kept_candidate_reaches_assignment_iou"]
    assert missing["missing_group"] == MISSING_NO_CANDIDATE
    assert result.candidate_rows[0]["filter_status"] == REMOVED_OVERLAPS_PRELABEL


def test_candidate_filter_nms_keeps_the_most_confident():
    result = filter_candidates(
        [],
        [(0, 0, 100, 100), (0, 0, 100, 90), (300, 300, 350, 350)],
        [0.1, 0.2, 0.1],
        CandidateFilterParameters(overlaps_prelabel_iou=0.5, nms_iou=0.6),
    )
    assert list(result.status) == [REMOVED_BY_NMS, KEPT, KEPT]
    assert list(result.suppressed_count) == [0, 1, 0]
    assert list(result.suppressed_by) == [1, -1, -1]


def test_non_finite_boxes_are_rejected():
    with pytest.raises(ValueError):
        build(truths=[((0, 0, float("nan"), 10), CAR)])


def test_zero_area_candidate_is_dropped():
    result = filter_candidates(
        [], [(470, 0, 563, 0), (0, 0, 50, 50)], [0.06, 0.1], CandidateFilterParameters()
    )
    assert list(result.status) == [REMOVED_ZERO_AREA, KEPT]
