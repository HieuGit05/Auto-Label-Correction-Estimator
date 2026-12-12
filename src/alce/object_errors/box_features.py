"""Hand-crafted features per pre-label and per kept candidate (MetaDetect-style), no GT.

Only prediction columns are read (PREDICTION_COLUMNS), so the same function serves offline
training and inference. Per box: confidence, class, geometry, overlap with the other
pre-labels and with the low-confidence candidates (detector disagreement), and a few image
counts. Candidates are filtered with the same GT-free filter as the supervision tables.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alce.matching.iou import box_areas, pairwise_iou
from alce.object_errors.candidate_preprocessing import (
    CandidateFilterParameters,
    filter_candidates,
)

PREDICTION_COLUMNS = ["image_id", "pred_id", "x1", "y1", "x2", "y2", "class_id", "confidence"]
BOX_COLUMNS = ["x1", "y1", "x2", "y2"]
OVERLAP_IOU = 0.1
SAME_OBJECT_IOU = 0.5
BORDER_PIXELS = 2.0


def _geometry(boxes: np.ndarray, width: float, height: float) -> dict[str, np.ndarray]:
    box_width = np.clip(boxes[:, 2] - boxes[:, 0], 0, None)
    box_height = np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    return {
        "log_area": np.log1p(box_width * box_height),
        "log_width": np.log1p(box_width),
        "log_height": np.log1p(box_height),
        "log_aspect": np.log((box_width + 1) / (box_height + 1)),
        "center_x": (boxes[:, 0] + boxes[:, 2]) / 2 / width,
        "center_y": (boxes[:, 1] + boxes[:, 3]) / 2 / height,
        "bottom_y": boxes[:, 3] / height,
        "touches_border": (
            (boxes[:, 0] <= BORDER_PIXELS)
            | (boxes[:, 1] <= BORDER_PIXELS)
            | (boxes[:, 2] >= width - BORDER_PIXELS)
            | (boxes[:, 3] >= height - BORDER_PIXELS)
        ).astype(float),
    }


def _masked_max(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if values.shape[1] == 0:
        return np.zeros(values.shape[0])
    return np.where(mask, values, 0.0).max(axis=1)


def _overlap_features(
    prefix: str,
    iou: np.ndarray,
    own_classes: np.ndarray,
    other_classes: np.ndarray,
    other_confidences: np.ndarray,
) -> dict[str, np.ndarray]:
    same = own_classes[:, None] == other_classes[None, :]
    every = np.ones_like(same)
    strongest = np.argmax(iou, axis=1) if iou.shape[1] else np.zeros(iou.shape[0], dtype=int)
    strongest_confidence = (
        other_confidences[strongest] * (iou.max(axis=1) > 0)
        if iou.shape[1]
        else np.zeros(iou.shape[0])
    )
    return {
        f"{prefix}_maximum_iou": _masked_max(iou, every),
        f"{prefix}_maximum_iou_same_class": _masked_max(iou, same),
        f"{prefix}_maximum_iou_other_class": _masked_max(iou, ~same),
        f"{prefix}_overlapping_count": (iou >= OVERLAP_IOU).sum(axis=1).astype(float),
        f"{prefix}_same_object_count": (iou >= SAME_OBJECT_IOU).sum(axis=1).astype(float),
        f"{prefix}_same_object_other_class_maximum_confidence": _masked_max(
            np.broadcast_to(other_confidences[None, :], iou.shape),
            (iou >= SAME_OBJECT_IOU) & ~same,
        ),
        f"{prefix}_strongest_overlap_confidence": strongest_confidence,
    }


def image_box_features(
    predictions: pd.DataFrame,
    image_width: float,
    image_height: float,
    prelabel_threshold: float,
    filter_parameters: CandidateFilterParameters,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(pre-label features, kept-candidate features) of one image, keyed by pred_id."""
    predictions = predictions[PREDICTION_COLUMNS].reset_index(drop=True)
    is_prelabel = predictions["confidence"].to_numpy() >= prelabel_threshold
    prelabels = predictions[is_prelabel].reset_index(drop=True)
    candidates = predictions[~is_prelabel].reset_index(drop=True)
    prelabel_boxes = prelabels[BOX_COLUMNS].to_numpy(float)
    candidate_boxes = candidates[BOX_COLUMNS].to_numpy(float)
    prelabel_classes = prelabels["class_id"].to_numpy(int)
    candidate_classes = candidates["class_id"].to_numpy(int)
    prelabel_confidence = prelabels["confidence"].to_numpy(float)
    candidate_confidence = candidates["confidence"].to_numpy(float)
    image_values = {
        "image_prelabel_count": float(len(prelabels)),
        "image_candidate_count": float(len(candidates)),
        "image_prelabel_confidence_mean": float(prelabel_confidence.mean())
        if len(prelabels)
        else 0.0,
        "image_small_prelabel_share": float((box_areas(prelabel_boxes) < 1024).mean())
        if len(prelabels)
        else 0.0,
    }

    prelabel_self_iou = pairwise_iou(prelabel_boxes, prelabel_boxes)
    np.fill_diagonal(prelabel_self_iou, 0.0)
    prelabel_frame = pd.DataFrame(
        {
            "image_id": prelabels["image_id"].to_numpy(),
            "pred_id": prelabels["pred_id"].to_numpy(),
            "confidence": prelabel_confidence,
            "class_id": prelabel_classes,
            "confidence_rank": pd.Series(prelabel_confidence).rank(pct=True).to_numpy(),
            **_geometry(prelabel_boxes, image_width, image_height),
            **_overlap_features(
                "prelabel",
                prelabel_self_iou,
                prelabel_classes,
                prelabel_classes,
                prelabel_confidence,
            ),
            **_overlap_features(
                "candidate",
                pairwise_iou(prelabel_boxes, candidate_boxes),
                prelabel_classes,
                candidate_classes,
                candidate_confidence,
            ),
            **image_values,
        }
    )

    filtered = filter_candidates(
        prelabel_boxes, candidate_boxes, candidate_confidence, filter_parameters
    )
    kept = np.flatnonzero(filtered.kept)
    kept_boxes = candidate_boxes[kept]
    kept_self_iou = pairwise_iou(kept_boxes, candidate_boxes)
    kept_self_iou[np.arange(len(kept)), kept] = 0.0
    candidate_frame = pd.DataFrame(
        {
            "image_id": candidates["image_id"].to_numpy()[kept],
            "pred_id": candidates["pred_id"].to_numpy()[kept],
            "confidence": candidate_confidence[kept],
            "class_id": candidate_classes[kept],
            "confidence_rank": pd.Series(candidate_confidence[kept]).rank(pct=True).to_numpy(),
            "suppressed_count": np.asarray(filtered.suppressed_count, float)[kept],
            **_geometry(kept_boxes, image_width, image_height),
            **_overlap_features(
                "prelabel",
                pairwise_iou(kept_boxes, prelabel_boxes),
                candidate_classes[kept],
                prelabel_classes,
                prelabel_confidence,
            ),
            **_overlap_features(
                "candidate",
                kept_self_iou,
                candidate_classes[kept],
                candidate_classes,
                candidate_confidence,
            ),
            **image_values,
        }
    )
    return prelabel_frame, candidate_frame


def split_box_features(
    predictions: pd.DataFrame,
    image_sizes: pd.DataFrame,
    prelabel_threshold: float,
    filter_parameters: CandidateFilterParameters,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All images of a split. image_sizes: image_id, width, height (images without any
    prediction produce no rows)."""
    sizes = image_sizes.set_index("image_id")
    prelabel_parts, candidate_parts = [], []
    for image_id, rows in predictions[PREDICTION_COLUMNS].groupby("image_id", sort=True):
        prelabel_frame, candidate_frame = image_box_features(
            rows,
            float(sizes.at[image_id, "width"]),
            float(sizes.at[image_id, "height"]),
            prelabel_threshold,
            filter_parameters,
        )
        prelabel_parts.append(prelabel_frame)
        candidate_parts.append(candidate_frame)
    return (
        pd.concat(prelabel_parts, ignore_index=True),
        pd.concat(candidate_parts, ignore_index=True),
    )


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if column not in ("image_id", "pred_id")]


def prediction_boxes(
    predictions: pd.DataFrame,
    prelabel_threshold: float,
    filter_parameters: CandidateFilterParameters,
) -> pd.DataFrame:
    """Pre-labels and kept candidates of every image (image_id, pred_id, kind, x1..y2), from
    predictions only: the boxes whose DINOv3 embeddings are extracted."""
    parts = []
    for _, rows in predictions[PREDICTION_COLUMNS].groupby("image_id", sort=True):
        rows = rows.reset_index(drop=True)
        is_prelabel = rows["confidence"].to_numpy() >= prelabel_threshold
        prelabels, candidates = rows[is_prelabel], rows[~is_prelabel].reset_index(drop=True)
        kept = filter_candidates(
            prelabels[BOX_COLUMNS].to_numpy(float),
            candidates[BOX_COLUMNS].to_numpy(float),
            candidates["confidence"].to_numpy(float),
            filter_parameters,
        ).kept
        parts.append(prelabels[["image_id", "pred_id", *BOX_COLUMNS]].assign(kind="prelabel"))
        parts.append(
            candidates.loc[kept, ["image_id", "pred_id", *BOX_COLUMNS]].assign(kind="candidate")
        )
    return pd.concat(parts, ignore_index=True)
