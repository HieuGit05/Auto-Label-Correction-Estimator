"""Normalized Correction Effort Score (0-1) and Low / Medium / High levels.

Follows the operation-cost target of the original retake (V4 candidate T1, configs/v4 in the
V4 backup): the simulated seconds of the CVAT operations that fix the pre-labels, divided by
the seconds needed to draw every object of the image from scratch,

    correction_ratio = correction_cost / (create_seconds * max(G, 1))     (not bounded)
    effort_score     = min(1, correction_ratio)
    level            = Low < medium_from <= Medium < high_from <= High   (V4: 0.2 / 0.6)

G is the number of objects: the GT count for the observed score, the GT-free estimate
Ĝ = P - E[DELETE] + E[ADD] for the predicted score. This is a different quantity from

  - PQS (1 - normalized error): how wrong the pre-labels are, not how long fixing them takes,
  - Annotation Workload: seconds spent in one workflow (search + verification + correction of
    the errors that workflow finds),
  - Decision Objective J: workload plus a penalty for residual errors (a utility, not time).

The ratio is kept unbounded so that images where fixing costs more than redrawing stay visible.
All seconds are simulated (cost profile), not measured annotation time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LEVELS = ("low", "medium", "high")


@dataclass(frozen=True)
class EffortLevels:
    medium_from: float
    high_from: float

    def __post_init__(self) -> None:
        if not 0.0 < self.medium_from < self.high_from <= 1.0:
            raise ValueError("expected 0 < medium_from < high_from <= 1")


def correction_ratio(correction_cost, object_count, create_seconds: float) -> np.ndarray:
    """Unbounded ratio of correction seconds to drawing max(G, 1) objects from scratch."""
    if create_seconds <= 0:
        raise ValueError("create_seconds must be positive")
    cost = np.asarray(correction_cost, float)
    count = np.maximum(np.asarray(object_count, float), 1.0)
    if np.any(cost < 0):
        raise ValueError("correction cost cannot be negative")
    return cost / (create_seconds * count)


def effort_score(ratio) -> np.ndarray:
    return np.clip(np.asarray(ratio, float), 0.0, 1.0)


def effort_level(score, levels: EffortLevels) -> np.ndarray:
    score = np.asarray(score, float)
    return np.where(
        score >= levels.high_from,
        "high",
        np.where(score >= levels.medium_from, "medium", "low"),
    )


def level_metrics(observed_levels, predicted_levels) -> dict:
    """Confusion (rows observed, columns predicted, order low / medium / high), macro F1,
    balanced accuracy and per-level recall / precision."""
    observed = np.asarray(observed_levels)
    predicted = np.asarray(predicted_levels)
    confusion = np.array(
        [[int(((observed == o) & (predicted == p)).sum()) for p in LEVELS] for o in LEVELS]
    )
    recall, precision, f1 = {}, {}, []
    for position, level in enumerate(LEVELS):
        true_positive = confusion[position, position]
        actual = confusion[position].sum()
        chosen = confusion[:, position].sum()
        recall[level] = float(true_positive / actual) if actual else None
        precision[level] = float(true_positive / chosen) if chosen else None
        if actual:
            denominator = actual + chosen
            f1.append(2 * true_positive / denominator if denominator else 0.0)
    present = [r for r in recall.values() if r is not None]
    return {
        "confusion_observed_rows_predicted_columns": confusion.tolist(),
        "level_order": list(LEVELS),
        "recall": recall,
        "precision": precision,
        "macro_f1": float(np.mean(f1)) if f1 else None,
        "balanced_accuracy": float(np.mean(present)) if present else None,
    }
