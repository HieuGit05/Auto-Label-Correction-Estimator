"""Low-confidence candidate boxes: the same filtering at training and at inference.

Candidates are detector boxes with store threshold <= confidence < pre-label threshold. They
are hints of missed objects. Filtering uses predictions only (never GT):
  0. drop zero-area boxes (a box clipped flat against the image border cannot hold an object);
  1. drop candidates that overlap a pre-label (IoU >= overlaps_prelabel_iou): the detector
     already boxed that object, so the candidate is a duplicate, not a missed object;
  2. class-agnostic greedy NMS among the remaining candidates (IoU >= nms_iou), highest
     confidence first, ties broken by input order. Each kept candidate records how many boxes
     it suppressed (a feature: several weak boxes on one spot).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from alce.matching.iou import as_boxes, pairwise_iou

REMOVED_ZERO_AREA = "zero_area"
REMOVED_OVERLAPS_PRELABEL = "overlaps_prelabel"
REMOVED_BY_NMS = "suppressed_by_nms"
KEPT = "kept"


@dataclass(frozen=True)
class CandidateFilterParameters:
    overlaps_prelabel_iou: float = 0.5
    nms_iou: float = 0.6

    @classmethod
    def from_mapping(cls, values: dict) -> CandidateFilterParameters:
        return cls(
            overlaps_prelabel_iou=float(values["overlaps_prelabel_iou"]),
            nms_iou=float(values["nms_iou"]),
        )


@dataclass(frozen=True)
class CandidateFilterResult:
    status: np.ndarray  # KEPT or the reason it was removed, per candidate
    maximum_iou_with_prelabel: np.ndarray
    suppressed_count: np.ndarray  # boxes this candidate suppressed (0 unless kept)
    suppressed_by: np.ndarray  # index of the kept candidate that suppressed it, -1 otherwise

    @property
    def kept(self) -> np.ndarray:
        return self.status == KEPT


def filter_candidates(
    prelabel_boxes,
    candidate_boxes,
    candidate_confidences,
    parameters: CandidateFilterParameters,
) -> CandidateFilterResult:
    prelabels, candidates = as_boxes(prelabel_boxes), as_boxes(candidate_boxes)
    confidences = np.asarray(candidate_confidences, dtype=np.float64).reshape(-1)
    count = len(candidates)
    if len(confidences) != count:
        raise ValueError("candidate boxes and confidences differ in length")
    status = np.full(count, KEPT, dtype=object)
    suppressed_count = np.zeros(count, dtype=np.int64)
    suppressed_by = np.full(count, -1, dtype=np.int64)
    if count == 0:
        return CandidateFilterResult(status, np.zeros(0), suppressed_count, suppressed_by)

    if len(prelabels):
        maximum_iou = pairwise_iou(candidates, prelabels).max(axis=1)
    else:
        maximum_iou = np.zeros(count)
    status[maximum_iou >= parameters.overlaps_prelabel_iou] = REMOVED_OVERLAPS_PRELABEL
    zero_area = (candidates[:, 2] <= candidates[:, 0]) | (candidates[:, 3] <= candidates[:, 1])
    status[zero_area] = REMOVED_ZERO_AREA

    remaining = np.flatnonzero(status == KEPT)
    # highest confidence first; stable sort keeps input order on ties
    order = remaining[np.argsort(-confidences[remaining], kind="stable")]
    candidate_iou = pairwise_iou(candidates, candidates)
    for rank, index in enumerate(order):
        if status[index] != KEPT:
            continue
        for other in order[rank + 1 :]:
            if status[other] == KEPT and candidate_iou[index, other] >= parameters.nms_iou:
                status[other] = REMOVED_BY_NMS
                suppressed_by[other] = index
                suppressed_count[index] += 1
    return CandidateFilterResult(status, maximum_iou, suppressed_count, suppressed_by)
