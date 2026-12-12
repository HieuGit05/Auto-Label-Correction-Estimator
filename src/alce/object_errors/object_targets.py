"""Error supervision for one image (offline, uses GT): what is wrong and where.

Three tables plus one summary row per image:
  prelabel errors   one row per pre-label: DELETE (with reason and duplicate kind) or, when
                    matched, RESIZE / RELABEL needs, IoU, boundary deviation
  candidates        one row per low-confidence candidate: filter status and, if kept, whether
                    it points at a missed GT object (B1 target)
  missing objects   one row per GT without a pre-label (ADD): its group
                      candidate     assigned one-to-one to a kept candidate (IoU >= tau_c): B1
                      contested     a kept candidate reaches tau_c but went to another GT: B2
                      intermediate  best kept candidate IoU in [intermediate_minimum, tau_c): B2
                      no_candidate  no kept candidate reaches intermediate_minimum: B2
                    so every missed object belongs to exactly one group (B1 xor B2).

Counting: an *error object* is a pre-label with at least one action or a missed GT; a
*correction action* is one CVAT operation. A box needing RESIZE and RELABEL is one error
object and two actions. Identities: G = P - D + A and M = P - D.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alce.data.schema import CLASS_ID_BY_NAME
from alce.matching.hungarian import assign_with_dummies
from alce.matching.iou import as_boxes, pairwise_iou
from alce.object_errors.candidate_preprocessing import (
    KEPT,
    CandidateFilterParameters,
    filter_candidates,
)
from alce.object_errors.quality_score import (
    combined_severity,
    localization_severity,
    normalized_error,
)

BOX_COLUMNS = ["x1", "y1", "x2", "y2"]

SIZE_SMALL, SIZE_MEDIUM, SIZE_LARGE = "small", "medium", "large"

OPERATION_KEEP = "KEEP"
OPERATION_DELETE = "DELETE"
OPERATION_RESIZE = "RESIZE"
OPERATION_RELABEL = "RELABEL"
OPERATION_RESIZE_RELABEL = "RESIZE+RELABEL"

DELETE_DUPLICATE = "duplicate"
DELETE_OVERLAPS_GROUND_TRUTH = "overlaps_ground_truth"
DELETE_BACKGROUND = "background"

# a duplicate is an unmatched pre-label whose best GT (IoU >= duplicate_iou) is matched to
# another pre-label; kind = class of that pre-label vs its own. Still one DELETE action.
DUPLICATE_SAME_CLASS = "same_class"
DUPLICATE_CROSS_CLASS = "cross_class"

MISSING_CANDIDATE = "candidate"
MISSING_CONTESTED = "contested"
MISSING_INTERMEDIATE = "intermediate"
MISSING_NO_CANDIDATE = "no_candidate"
MISSING_GROUPS = (
    MISSING_CANDIDATE,
    MISSING_CONTESTED,
    MISSING_INTERMEDIATE,
    MISSING_NO_CANDIDATE,
)
REGION_ESTIMATOR_GROUPS = (MISSING_CONTESTED, MISSING_INTERMEDIATE, MISSING_NO_CANDIDATE)

CANDIDATE_MISSING_OBJECT = "missing_object"
CANDIDATE_DUPLICATE_OF_LABELED = "duplicate_of_labeled_object"
CANDIDATE_NEAR_MISSING = "near_missing_object"
CANDIDATE_BACKGROUND = "background"

# a box that touches a GT this much is "near" it (reason codes only, no effect on targets)
NEAR_IOU = 0.1


@dataclass(frozen=True)
class ErrorSupervisionParameters:
    version: str = "v5-error-supervision-1"
    matching_minimum_iou: float = 0.2
    class_mismatch_penalty: float = 0.1
    unmatched_cost: float = 0.5
    quality_minimum_iou: float = 0.5
    small_maximum_area: float = 1024.0
    medium_maximum_area: float = 9216.0
    pixel_tolerance: float = 4.0
    relative_tolerance: float = 0.15
    severe_iou: float = 0.5
    iou_thresholds: tuple[float, ...] = (0.5, 0.7, 0.85)
    severity_tolerance_iou: float = 0.7
    severity_minimum_iou: float = 0.2
    duplicate_iou: float = 0.5
    candidate_filter: CandidateFilterParameters = field(default_factory=CandidateFilterParameters)
    candidate_assignment_iou: float = 0.5
    intermediate_minimum_iou: float = 0.1
    false_positive_weight: float = 0.5
    critical_class_ids: frozenset[int] = frozenset(
        {CLASS_ID_BY_NAME["pedestrian"], CLASS_ID_BY_NAME["rider"]}
    )

    @classmethod
    def from_configuration(cls, values: dict | None = None) -> ErrorSupervisionParameters:
        if values is None:
            from alce.configuration import load_configuration

            values = load_configuration("v5/targets")
        operation, localization = values["operation_matching"], values["localization"]
        candidates = values["candidates"]
        return cls(
            version=str(values["version"]),
            matching_minimum_iou=float(operation["minimum_iou"]),
            class_mismatch_penalty=float(operation["class_mismatch_penalty"]),
            unmatched_cost=float(operation["unmatched_cost"]),
            quality_minimum_iou=float(values["quality_matching"]["minimum_iou"]),
            small_maximum_area=float(values["size_buckets"]["small_maximum_area"]),
            medium_maximum_area=float(values["size_buckets"]["medium_maximum_area"]),
            pixel_tolerance=float(localization["pixel_tolerance"]),
            relative_tolerance=float(localization["relative_tolerance"]),
            severe_iou=float(localization["severe_iou"]),
            iou_thresholds=tuple(float(value) for value in localization["iou_thresholds"]),
            severity_tolerance_iou=float(localization["severity_tolerance_iou"]),
            severity_minimum_iou=float(localization["severity_minimum_iou"]),
            duplicate_iou=float(values["duplicate_iou"]),
            candidate_filter=CandidateFilterParameters.from_mapping(candidates),
            candidate_assignment_iou=float(candidates["assignment_iou"]),
            intermediate_minimum_iou=float(candidates["intermediate_minimum_iou"]),
            false_positive_weight=float(values["quality_score"]["false_positive_weight"]),
            critical_class_ids=frozenset(
                CLASS_ID_BY_NAME[name] for name in values["critical_classes"]
            ),
        )


def iou_column_suffix(threshold: float) -> str:
    """0.85 -> '085' (column names such as needs_resize_iou_085)."""
    return f"{round(threshold * 100):03d}"


def size_buckets(areas, parameters: ErrorSupervisionParameters) -> np.ndarray:
    areas = np.asarray(areas, dtype=np.float64)
    return np.where(
        areas < parameters.small_maximum_area,
        SIZE_SMALL,
        np.where(areas < parameters.medium_maximum_area, SIZE_MEDIUM, SIZE_LARGE),
    ).astype(object)


def box_areas(boxes: np.ndarray) -> np.ndarray:
    return np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)


def boundary_deviation(predicted_box, ground_truth_box) -> tuple[float, float]:
    """(largest edge offset in pixels, that offset / GT short side)."""
    predicted, ground_truth = np.asarray(predicted_box, float), np.asarray(ground_truth_box, float)
    largest_offset = float(np.abs(predicted - ground_truth).max())
    short_side = float(min(ground_truth[2] - ground_truth[0], ground_truth[3] - ground_truth[1]))
    return largest_offset, largest_offset / max(short_side, 1.0)


def needs_resize_by_tolerance(
    largest_offset: float, ground_truth_short_side: float, parameters: ErrorSupervisionParameters
) -> bool:
    tolerance = max(
        parameters.pixel_tolerance, parameters.relative_tolerance * ground_truth_short_side
    )
    return largest_offset > tolerance


@dataclass
class ImageErrorSupervision:
    prelabel_rows: list[dict]
    candidate_rows: list[dict]
    missing_rows: list[dict]
    summary: dict


def build_image_error_supervision(
    image_id: str,
    predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
    parameters: ErrorSupervisionParameters,
) -> ImageErrorSupervision:
    """`predictions`: pred_id, x1..y2, class_id, confidence, is_prelabel (pre-labels and
    candidates of this image). `ground_truth`: box_index, x1..y2, class_id, occluded,
    truncated."""
    prelabels = predictions[predictions["is_prelabel"].astype(bool)].reset_index(drop=True)
    candidates = predictions[~predictions["is_prelabel"].astype(bool)].reset_index(drop=True)
    ground_truth = ground_truth.reset_index(drop=True)
    prelabel_boxes = as_boxes(prelabels[BOX_COLUMNS].to_numpy(float))
    candidate_boxes = as_boxes(candidates[BOX_COLUMNS].to_numpy(float))
    ground_truth_boxes = as_boxes(ground_truth[BOX_COLUMNS].to_numpy(float))
    _check_finite(image_id, prelabel_boxes, candidate_boxes, ground_truth_boxes)
    prelabel_classes = prelabels["class_id"].to_numpy(int)
    candidate_classes = candidates["class_id"].to_numpy(int)
    ground_truth_classes = ground_truth["class_id"].to_numpy(int)

    prelabel_ground_truth_iou = _iou(prelabel_boxes, ground_truth_boxes)
    assignment = assign_with_dummies(
        prelabel_ground_truth_iou,
        prelabel_classes,
        ground_truth_classes,
        parameters.matching_minimum_iou,
        parameters.class_mismatch_penalty,
        parameters.unmatched_cost,
    )
    quality_assignment = assign_with_dummies(
        prelabel_ground_truth_iou,
        prelabel_classes,
        ground_truth_classes,
        parameters.quality_minimum_iou,
        0.0,
        parameters.unmatched_cost,
        require_same_class=True,
    )
    ground_truth_of_prelabel = dict(assignment.pairs)

    prelabel_rows = _prelabel_rows(
        image_id,
        prelabels,
        prelabel_boxes,
        ground_truth,
        ground_truth_boxes,
        prelabel_ground_truth_iou,
        ground_truth_of_prelabel,
        parameters,
    )

    missing_indices = np.asarray(assignment.unmatched_ground_truth, dtype=int)
    filter_result = filter_candidates(
        prelabel_boxes,
        candidate_boxes,
        candidates["confidence"].to_numpy(float),
        parameters.candidate_filter,
    )
    kept_indices = np.flatnonzero(filter_result.kept)
    candidate_missing_iou = _iou(candidate_boxes, ground_truth_boxes[missing_indices])
    kept_missing_iou = candidate_missing_iou[kept_indices]
    candidate_assignment = assign_with_dummies(
        kept_missing_iou,
        candidate_classes[kept_indices],
        ground_truth_classes[missing_indices],
        parameters.candidate_assignment_iou,
        parameters.class_mismatch_penalty,
        parameters.unmatched_cost,
    )
    # kept-candidate position -> missing position, both directions
    missing_of_kept = dict(candidate_assignment.pairs)
    kept_of_missing = {missing: kept for kept, missing in candidate_assignment.pairs}

    missing_rows = _missing_rows(
        image_id,
        ground_truth,
        ground_truth_boxes,
        ground_truth_classes,
        missing_indices,
        candidates,
        candidate_classes,
        candidate_missing_iou,
        kept_indices,
        kept_of_missing,
        prelabel_ground_truth_iou,
        parameters,
    )
    candidate_rows = _candidate_rows(
        image_id,
        candidates,
        candidate_boxes,
        candidate_classes,
        filter_result,
        kept_indices,
        missing_of_kept,
        missing_indices,
        ground_truth,
        ground_truth_boxes,
        ground_truth_of_prelabel,
        parameters,
    )
    summary = _summary(
        image_id,
        prelabel_rows,
        candidate_rows,
        missing_rows,
        len(ground_truth),
        len(quality_assignment.pairs),
        parameters,
    )
    return ImageErrorSupervision(prelabel_rows, candidate_rows, missing_rows, summary)


def _iou(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    if len(first) == 0 or len(second) == 0:
        return np.zeros((len(first), len(second)))
    return pairwise_iou(first, second)


def _check_finite(image_id: str, *box_arrays: np.ndarray) -> None:
    for boxes in box_arrays:
        if len(boxes) and not np.isfinite(boxes).all():
            raise ValueError(f"{image_id}: non-finite box coordinates")
        if len(boxes) and ((boxes[:, 2] < boxes[:, 0]) | (boxes[:, 3] < boxes[:, 1])).any():
            raise ValueError(f"{image_id}: box with x2 < x1 or y2 < y1")


def _prelabel_rows(
    image_id,
    prelabels,
    prelabel_boxes,
    ground_truth,
    ground_truth_boxes,
    prelabel_ground_truth_iou,
    ground_truth_of_prelabel,
    parameters,
) -> list[dict]:
    areas = box_areas(prelabel_boxes) if len(prelabel_boxes) else np.zeros(0)
    buckets = size_buckets(areas, parameters)
    classes = prelabels["class_id"].to_numpy(int)
    prelabel_of_ground_truth = {
        ground_truth_index: index for index, ground_truth_index in ground_truth_of_prelabel.items()
    }
    rows = []
    for index in range(len(prelabels)):
        class_id = int(classes[index])
        row = {
            "image_id": image_id,
            "pred_id": int(prelabels.at[index, "pred_id"]),
            "class_id": class_id,
            "confidence": float(prelabels.at[index, "confidence"]),
            **dict(zip(BOX_COLUMNS, prelabel_boxes[index].tolist(), strict=True)),
            "area": float(areas[index]),
            "size_bucket": buckets[index],
            "is_critical_class": class_id in parameters.critical_class_ids,
            "maximum_iou_with_ground_truth": float(prelabel_ground_truth_iou[index].max())
            if prelabel_ground_truth_iou.shape[1]
            else 0.0,
        }
        ground_truth_index = ground_truth_of_prelabel.get(index)
        if ground_truth_index is None:
            duplicate_kind = _duplicate_kind(
                index, classes, prelabel_ground_truth_iou, prelabel_of_ground_truth, parameters
            )
            if duplicate_kind is not None:
                reason = DELETE_DUPLICATE
            elif row["maximum_iou_with_ground_truth"] >= NEAR_IOU:
                reason = DELETE_OVERLAPS_GROUND_TRUTH
            else:
                reason = DELETE_BACKGROUND
            row.update(_unmatched_prelabel_fields(parameters, duplicate_kind, reason))
        else:
            row.update(
                _matched_prelabel_fields(
                    class_id,
                    prelabel_boxes[index],
                    ground_truth,
                    ground_truth_boxes,
                    ground_truth_index,
                    float(prelabel_ground_truth_iou[index, ground_truth_index]),
                    parameters,
                )
            )
        rows.append(row)
    return rows


def _duplicate_kind(
    index, classes, prelabel_ground_truth_iou, prelabel_of_ground_truth, parameters
) -> str | None:
    """An unmatched pre-label is a duplicate when the GT object it overlaps best (IoU >=
    duplicate_iou) is already matched to another pre-label: both boxes describe the same object.
    Overlap with another pre-label alone is not enough (two valid objects can overlap).
    Returns same_class / cross_class (class of the matched pre-label) or None."""
    if prelabel_ground_truth_iou.shape[1] == 0:
        return None
    best_ground_truth = int(np.argmax(prelabel_ground_truth_iou[index]))
    if prelabel_ground_truth_iou[index, best_ground_truth] < parameters.duplicate_iou:
        return None
    matched_prelabel = prelabel_of_ground_truth.get(best_ground_truth)
    if matched_prelabel is None:
        return None
    if classes[matched_prelabel] == classes[index]:
        return DUPLICATE_SAME_CLASS
    return DUPLICATE_CROSS_CLASS


def _unmatched_prelabel_fields(parameters, duplicate_kind: str | None, reason: str) -> dict:
    fields = {
        "is_matched": False,
        "gt_box_index": None,
        "gt_class_id": None,
        "gt_size_bucket": None,
        "iou": None,
        "largest_edge_offset_pixels": None,
        "normalized_boundary_deviation": None,
        "localization_severity": None,
        "needs_delete": True,
        "is_duplicate": duplicate_kind is not None,
        "duplicate_kind": duplicate_kind,
        "delete_reason": reason,
        "needs_resize": False,
        "needs_relabel": False,
        "severe_localization": False,
        "operation": OPERATION_DELETE,
        "action_count": 1,
        "is_error_object": True,
    }
    for threshold in parameters.iou_thresholds:
        fields[f"needs_resize_iou_{iou_column_suffix(threshold)}"] = False
    return fields


def _matched_prelabel_fields(
    class_id, predicted_box, ground_truth, ground_truth_boxes, ground_truth_index, iou, parameters
) -> dict:
    ground_truth_box = ground_truth_boxes[ground_truth_index]
    ground_truth_class = int(ground_truth.at[ground_truth_index, "class_id"])
    largest_offset, normalized = boundary_deviation(predicted_box, ground_truth_box)
    short_side = float(
        min(ground_truth_box[2] - ground_truth_box[0], ground_truth_box[3] - ground_truth_box[1])
    )
    needs_resize = needs_resize_by_tolerance(largest_offset, short_side, parameters)
    needs_relabel = class_id != ground_truth_class
    if needs_resize and needs_relabel:
        operation = OPERATION_RESIZE_RELABEL
    elif needs_resize:
        operation = OPERATION_RESIZE
    elif needs_relabel:
        operation = OPERATION_RELABEL
    else:
        operation = OPERATION_KEEP
    ground_truth_area = float(box_areas(ground_truth_box[None])[0])
    fields = {
        "is_matched": True,
        "gt_box_index": int(ground_truth.at[ground_truth_index, "box_index"]),
        "gt_class_id": ground_truth_class,
        "gt_size_bucket": size_buckets([ground_truth_area], parameters)[0],
        "iou": iou,
        "largest_edge_offset_pixels": largest_offset,
        "normalized_boundary_deviation": normalized,
        "localization_severity": float(
            localization_severity(
                iou, parameters.severity_tolerance_iou, parameters.severity_minimum_iou
            )
        ),
        "needs_delete": False,
        "is_duplicate": False,
        "duplicate_kind": None,
        "delete_reason": None,
        "needs_resize": bool(needs_resize),
        "needs_relabel": bool(needs_relabel),
        "severe_localization": iou < parameters.severe_iou,
        "operation": operation,
        "action_count": int(needs_resize) + int(needs_relabel),
        "is_error_object": bool(needs_resize or needs_relabel),
    }
    for threshold in parameters.iou_thresholds:
        fields[f"needs_resize_iou_{iou_column_suffix(threshold)}"] = iou < threshold
    return fields


def _missing_rows(
    image_id,
    ground_truth,
    ground_truth_boxes,
    ground_truth_classes,
    missing_indices,
    candidates,
    candidate_classes,
    candidate_missing_iou,
    kept_indices,
    kept_of_missing,
    prelabel_ground_truth_iou,
    parameters,
) -> list[dict]:
    rows = []
    kept_mask = np.zeros(len(candidates), dtype=bool)
    kept_mask[kept_indices] = True
    for position, ground_truth_index in enumerate(missing_indices):
        box = ground_truth_boxes[ground_truth_index]
        class_id = int(ground_truth_classes[ground_truth_index])
        area = float(box_areas(box[None])[0])
        column = candidate_missing_iou[:, position] if len(candidates) else np.zeros(0)
        same_class = candidate_classes == class_id
        best_raw = float(column.max()) if len(column) else 0.0
        best_raw_same_class = float(column[same_class].max()) if same_class.any() else 0.0
        best_kept = float(column[kept_mask].max()) if kept_mask.any() else 0.0
        assigned_kept = kept_of_missing.get(position)
        if assigned_kept is not None:
            group = MISSING_CANDIDATE
            candidate_index = int(kept_indices[assigned_kept])
            assigned_pred_id = int(candidates.at[candidate_index, "pred_id"])
            assigned_iou = float(column[candidate_index])
            assigned_same_class = bool(candidate_classes[candidate_index] == class_id)
        else:
            assigned_pred_id, assigned_iou, assigned_same_class = None, None, None
            if best_kept >= parameters.candidate_assignment_iou:
                group = MISSING_CONTESTED
            elif best_kept >= parameters.intermediate_minimum_iou:
                group = MISSING_INTERMEDIATE
            else:
                group = MISSING_NO_CANDIDATE
        prelabel_column = prelabel_ground_truth_iou[:, ground_truth_index]
        rows.append(
            {
                "image_id": image_id,
                "gt_box_index": int(ground_truth.at[ground_truth_index, "box_index"]),
                "class_id": class_id,
                **dict(zip(BOX_COLUMNS, box.tolist(), strict=True)),
                "center_x": float((box[0] + box[2]) / 2),
                "center_y": float((box[1] + box[3]) / 2),
                "area": area,
                "size_bucket": size_buckets([area], parameters)[0],
                "occluded": bool(ground_truth.at[ground_truth_index, "occluded"]),
                "truncated": bool(ground_truth.at[ground_truth_index, "truncated"]),
                "is_critical_class": class_id in parameters.critical_class_ids,
                "maximum_iou_with_prelabel": float(prelabel_column.max())
                if len(prelabel_column)
                else 0.0,
                "best_raw_candidate_iou": best_raw,
                "best_raw_candidate_same_class_iou": best_raw_same_class,
                "best_kept_candidate_iou": best_kept,
                "raw_candidate_reaches_assignment_iou": best_raw
                >= parameters.candidate_assignment_iou,
                "kept_candidate_reaches_assignment_iou": best_kept
                >= parameters.candidate_assignment_iou,
                "missing_group": group,
                "is_region_estimator_target": group in REGION_ESTIMATOR_GROUPS,
                "assigned_candidate_pred_id": assigned_pred_id,
                "assigned_candidate_iou": assigned_iou,
                "assigned_candidate_same_class": assigned_same_class,
            }
        )
    return rows


def _candidate_rows(
    image_id,
    candidates,
    candidate_boxes,
    candidate_classes,
    filter_result,
    kept_indices,
    missing_of_kept,
    missing_indices,
    ground_truth,
    ground_truth_boxes,
    ground_truth_of_prelabel,
    parameters,
) -> list[dict]:
    if len(candidates) == 0:
        return []
    areas = box_areas(candidate_boxes)
    buckets = size_buckets(areas, parameters)
    candidate_ground_truth_iou = _iou(candidate_boxes, ground_truth_boxes)
    labeled = np.zeros(len(ground_truth_boxes), dtype=bool)
    labeled[list(ground_truth_of_prelabel.values())] = True
    missing = ~labeled
    kept_position = {int(index): position for position, index in enumerate(kept_indices)}
    pred_ids = candidates["pred_id"].to_numpy(int)
    rows = []
    for index in range(len(candidates)):
        position = kept_position.get(index)
        missing_position = missing_of_kept.get(position) if position is not None else None
        iou_row = candidate_ground_truth_iou[index]
        maximum_labeled = float(iou_row[labeled].max()) if labeled.any() else 0.0
        maximum_missing = float(iou_row[missing].max()) if missing.any() else 0.0
        if missing_position is not None:
            status = CANDIDATE_MISSING_OBJECT
        elif maximum_labeled >= parameters.candidate_assignment_iou:
            status = CANDIDATE_DUPLICATE_OF_LABELED
        elif maximum_missing >= NEAR_IOU:
            status = CANDIDATE_NEAR_MISSING
        else:
            status = CANDIDATE_BACKGROUND
        suppressor = int(filter_result.suppressed_by[index])
        assigned_ground_truth = (
            int(missing_indices[missing_position]) if missing_position is not None else None
        )
        rows.append(
            {
                "image_id": image_id,
                "pred_id": int(pred_ids[index]),
                "class_id": int(candidate_classes[index]),
                "confidence": float(candidates.at[index, "confidence"]),
                **dict(zip(BOX_COLUMNS, candidate_boxes[index].tolist(), strict=True)),
                "area": float(areas[index]),
                "size_bucket": buckets[index],
                "filter_status": str(filter_result.status[index]),
                "is_kept": filter_result.status[index] == KEPT,
                "maximum_iou_with_prelabel": float(filter_result.maximum_iou_with_prelabel[index]),
                "suppressed_count": int(filter_result.suppressed_count[index]),
                "suppressed_by_pred_id": int(pred_ids[suppressor]) if suppressor >= 0 else None,
                "is_missing_object": missing_position is not None,
                "assigned_gt_box_index": int(ground_truth.at[assigned_ground_truth, "box_index"])
                if assigned_ground_truth is not None
                else None,
                "assigned_gt_iou": float(iou_row[assigned_ground_truth])
                if assigned_ground_truth is not None
                else None,
                "maximum_iou_with_labeled_ground_truth": maximum_labeled,
                "maximum_iou_with_missing_ground_truth": maximum_missing,
                "candidate_status": status,
            }
        )
    return rows


def _summary(
    image_id,
    prelabel_rows,
    candidate_rows,
    missing_rows,
    ground_truth_count,
    quality_true_positive_count,
    parameters,
) -> dict:
    prelabel_count = len(prelabel_rows)
    delete_count = sum(row["needs_delete"] for row in prelabel_rows)
    resize_count = sum(row["needs_resize"] for row in prelabel_rows)
    relabel_count = sum(row["needs_relabel"] for row in prelabel_rows)
    add_count = len(missing_rows)
    matched_severities = [
        float(combined_severity(row["localization_severity"], float(row["needs_relabel"])))
        for row in prelabel_rows
        if row["is_matched"]
    ]
    error = normalized_error(
        ground_truth_count,
        add_count,
        matched_severities,
        delete_count,
        parameters.false_positive_weight,
    )
    summary = {
        "image_id": image_id,
        "prelabel_count": prelabel_count,
        "ground_truth_count": ground_truth_count,
        "matched_count": prelabel_count - delete_count,
        "delete_count": delete_count,
        "duplicate_count": sum(row["is_duplicate"] for row in prelabel_rows),
        "add_count": add_count,
        "resize_count": resize_count,
        "relabel_count": relabel_count,
        "resize_and_relabel_count": sum(
            row["needs_resize"] and row["needs_relabel"] for row in prelabel_rows
        ),
        "severe_localization_count": sum(row["severe_localization"] for row in prelabel_rows),
        "prelabel_error_object_count": sum(row["is_error_object"] for row in prelabel_rows),
        "error_object_count": sum(row["is_error_object"] for row in prelabel_rows) + add_count,
        "correction_action_count": delete_count + resize_count + relabel_count + add_count,
        "critical_missing_count": sum(row["is_critical_class"] for row in missing_rows),
        "quality_true_positive_count": quality_true_positive_count,
        "raw_candidate_count": len(candidate_rows),
        "kept_candidate_count": sum(row["is_kept"] for row in candidate_rows),
        "positive_candidate_count": sum(row["is_missing_object"] for row in candidate_rows),
        "normalized_error": error,
        "prediction_quality_score": 1.0 - error,
    }
    for threshold in parameters.iou_thresholds:
        suffix = iou_column_suffix(threshold)
        summary[f"resize_count_iou_{suffix}"] = sum(
            row[f"needs_resize_iou_{suffix}"] for row in prelabel_rows
        )
    for group in MISSING_GROUPS:
        summary[f"missing_{group}_count"] = sum(
            row["missing_group"] == group for row in missing_rows
        )
    return summary


def check_summary_identities(summary: dict) -> list[str]:
    """Violated identities (empty list = consistent)."""
    problems = []
    if summary["ground_truth_count"] != (
        summary["prelabel_count"] - summary["delete_count"] + summary["add_count"]
    ):
        problems.append("G != P - D + A")
    if summary["matched_count"] != summary["prelabel_count"] - summary["delete_count"]:
        problems.append("M != P - D")
    group_total = sum(summary[f"missing_{group}_count"] for group in MISSING_GROUPS)
    if group_total != summary["add_count"]:
        problems.append("missing groups do not add up to A")
    if summary["positive_candidate_count"] != summary[f"missing_{MISSING_CANDIDATE}_count"]:
        problems.append("positive candidates != candidate-group missing objects")
    if summary["correction_action_count"] < summary["error_object_count"]:
        problems.append("fewer actions than error objects")
    if not 0.0 <= summary["normalized_error"] <= 1.0:
        problems.append("normalized error outside [0, 1]")
    return problems
