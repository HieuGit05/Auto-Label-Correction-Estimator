"""Prediction Quality Score (PQS) = 1 - E, with E the V4 T2 normalized weighted error.

E = (FN + ME + w_fp * FP) / (G + w_fp * FP), uniform object weights:
  FN  missed GT objects (ADD), ME sum of matched-pair severities in [0, 1], FP pre-labels to
  delete, w_fp > 0. Empty image with no prediction: E = 0. Perfect = 0, all missed = 1,
  false positives only = 1. Matched severity = 1 - (1 - s_loc)(1 - s_cls); not a probability.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def localization_severity(iou, tolerance_iou: float, minimum_iou: float) -> np.ndarray:
    """clip((tolerance - IoU) / (tolerance - minimum), 0, 1): 0 at IoU >= tolerance."""
    if not tolerance_iou > minimum_iou:
        raise ValueError("tolerance_iou must exceed minimum_iou")
    values = np.asarray(iou, dtype=np.float64)
    return np.clip((tolerance_iou - values) / (tolerance_iou - minimum_iou), 0.0, 1.0)


def combined_severity(localization, classification) -> np.ndarray:
    localization = np.asarray(localization, dtype=np.float64)
    classification = np.asarray(classification, dtype=np.float64)
    return 1.0 - (1.0 - localization) * (1.0 - classification)


def normalized_error(
    ground_truth_count: float,
    missing_count: float,
    matched_severities: Sequence[float],
    false_positive_count: float,
    false_positive_weight: float,
) -> float:
    if false_positive_weight <= 0:
        raise ValueError("false_positive_weight must be positive")
    denominator = ground_truth_count + false_positive_weight * false_positive_count
    if denominator == 0:
        return 0.0
    numerator = (
        missing_count
        + float(np.sum(matched_severities))
        + false_positive_weight * false_positive_count
    )
    return float(numerator / denominator)


def prediction_quality_score(*arguments, **keyword_arguments) -> float:
    return 1.0 - normalized_error(*arguments, **keyword_arguments)
