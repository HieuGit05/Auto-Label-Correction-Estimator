"""P2 baselines (no DINOv3): what confidence and hand-crafted features already achieve.

  RQ1  pre-label errors     confidence only vs LightGBM on hand-crafted box features
  RQ2  missed objects (B1)  kept candidates ranked by confidence vs LightGBM; recall of missed
                            objects at an inspected-area budget
  count E[ADD]              training mean vs image-level LightGBM Poisson (a re-implementation
                            in the spirit of the V4 count model, not the V4 artifact)
Models are fit on estimator_train with fixed hyper-parameters and only reported on
estimator_val. Paired bootstrap resamples groups (group_id).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from alce.object_errors.box_features import feature_columns

LIGHTGBM_PARAMETERS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "verbose": -1,
}

# RQ1 primary: macro AUPRC over these pre-label error types (one row per pre-label)
PRELABEL_TARGETS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "delete": lambda rows: rows["needs_delete"],
    "relabel": lambda rows: rows["needs_relabel"],
    "severe_resize_iou_below_050": lambda rows: rows["is_matched"] & rows["severe_localization"],
    "duplicate": lambda rows: rows["is_duplicate"],
}
SECONDARY_PRELABEL_TARGETS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "resize_tolerance": lambda rows: rows["needs_resize"],
    "any_error": lambda rows: rows["is_error_object"],
}


def fit_classifier(features: pd.DataFrame, labels, seed: int):
    from lightgbm import LGBMClassifier

    model = LGBMClassifier(objective="binary", random_state=seed, **LIGHTGBM_PARAMETERS)
    categorical = ["class_id"] if "class_id" in features.columns else "auto"
    model.fit(features, np.asarray(labels, dtype=int), categorical_feature=categorical)
    return model


def fit_count_regressor(features: pd.DataFrame, counts, seed: int):
    from lightgbm import LGBMRegressor

    model = LGBMRegressor(objective="poisson", random_state=seed, **LIGHTGBM_PARAMETERS)
    model.fit(features, np.asarray(counts, dtype=float))
    return model


def safe_average_precision(labels, scores) -> float | None:
    labels = np.asarray(labels, dtype=int)
    if labels.sum() == 0 or labels.sum() == len(labels):
        return None
    return float(average_precision_score(labels, scores))


def safe_roc_auc(labels, scores) -> float | None:
    labels = np.asarray(labels, dtype=int)
    if labels.sum() == 0 or labels.sum() == len(labels):
        return None
    return float(roc_auc_score(labels, scores))


class GroupBootstrap:
    """Resample groups with replacement; each resample is a list of row indices."""

    def __init__(self, group_ids, resamples: int, seed: int) -> None:
        codes, uniques = pd.factorize(pd.Series(group_ids))
        order = np.argsort(codes, kind="stable")
        boundaries = np.searchsorted(codes[order], np.arange(len(uniques) + 1))
        self.rows_of_group = [
            order[boundaries[index] : boundaries[index + 1]] for index in range(len(uniques))
        ]
        generator = np.random.default_rng(seed)
        self.draws = [generator.integers(0, len(uniques), len(uniques)) for _ in range(resamples)]

    def indices(self):
        for draw in self.draws:
            yield np.concatenate([self.rows_of_group[group] for group in draw])


def paired_difference(
    bootstrap: GroupBootstrap,
    metric: Callable[[np.ndarray], float | None],
    other_metric: Callable[[np.ndarray], float | None],
    row_count: int,
) -> dict:
    """metric - other_metric on all rows, with a 95% percentile interval over resamples."""
    every = np.arange(row_count)
    first, second = metric(every), other_metric(every)
    differences = []
    for indices in bootstrap.indices():
        value, other = metric(indices), other_metric(indices)
        if value is not None and other is not None:
            differences.append(value - other)
    low, high = (
        (float(np.percentile(differences, 2.5)), float(np.percentile(differences, 97.5)))
        if differences
        else (None, None)
    )
    return {
        "value": None if first is None else round(first, 4),
        "reference": None if second is None else round(second, 4),
        "difference": None if first is None or second is None else round(first - second, 4),
        "ci95": [None if low is None else round(low, 4), None if high is None else round(high, 4)],
        "resamples_used": len(differences),
    }


def macro_average_precision(labels: dict[str, np.ndarray], scores: dict[str, np.ndarray]):
    def metric(indices: np.ndarray) -> float | None:
        values = [
            safe_average_precision(labels[name][indices], scores[name][indices]) for name in labels
        ]
        values = [value for value in values if value is not None]
        return float(np.mean(values)) if values else None

    return metric


def image_aggregate_features(
    prelabel_features: pd.DataFrame, candidate_features: pd.DataFrame, image_ids
) -> pd.DataFrame:
    """Image-level features for count baselines (predictions only)."""
    index = pd.Index(image_ids, name="image_id")
    prelabels = prelabel_features.groupby("image_id")
    candidates = candidate_features.groupby("image_id")
    frame = pd.DataFrame(index=index)
    frame["prelabel_count"] = prelabels.size()
    frame["prelabel_confidence_mean"] = prelabels["confidence"].mean()
    frame["prelabel_confidence_minimum"] = prelabels["confidence"].min()
    frame["prelabel_small_count"] = prelabels["log_area"].apply(
        lambda v: (v < np.log1p(1024)).sum()
    )
    frame["kept_candidate_count"] = candidates.size()
    frame["kept_candidate_confidence_sum"] = candidates["confidence"].sum()
    frame["kept_candidate_confidence_maximum"] = candidates["confidence"].max()
    frame["kept_candidate_small_count"] = candidates["log_area"].apply(
        lambda v: (v < np.log1p(1024)).sum()
    )
    for low, high in ((0.05, 0.1), (0.1, 0.15), (0.15, 0.2), (0.2, 0.25)):
        frame[f"kept_candidates_confidence_{low}_{high}"] = (
            candidate_features[
                (candidate_features["confidence"] >= low)
                & (candidate_features["confidence"] < high)
            ]
            .groupby("image_id")
            .size()
        )
    return frame.fillna(0.0)


def area_budget_recall(
    items: pd.DataFrame,
    missing: pd.DataFrame,
    image_sizes: pd.DataFrame,
    budget: float,
    raster_step: int = 8,
) -> pd.DataFrame:
    """Per missed object: whether its centre falls inside the inspected boxes of its image.
    items: image_id, x1..y2, score. Boxes are taken in descending score while the union of
    inspected area stays within `budget` x image area (raster at `raster_step` px)."""
    sizes = image_sizes.set_index("image_id")
    items_by_image = dict(tuple(items.groupby("image_id")))
    hits = np.zeros(len(missing), dtype=bool)
    for image_id, rows in missing.groupby("image_id"):
        image_items = items_by_image.get(image_id)
        if image_items is None:
            continue
        width, height = int(sizes.at[image_id, "width"]), int(sizes.at[image_id, "height"])
        mask = np.zeros((height // raster_step + 1, width // raster_step + 1), dtype=bool)
        limit = budget * mask.size
        for row in image_items.sort_values("score", ascending=False).itertuples():
            top, bottom = int(row.y1 // raster_step), int(np.ceil(row.y2 / raster_step))
            left, right = int(row.x1 // raster_step), int(np.ceil(row.x2 / raster_step))
            trial = mask.copy()
            trial[top : max(bottom, top + 1), left : max(right, left + 1)] = True
            if trial.sum() > limit:
                break
            mask = trial
        columns = np.clip((rows["center_x"] // raster_step).astype(int), 0, mask.shape[1] - 1)
        lines = np.clip((rows["center_y"] // raster_step).astype(int), 0, mask.shape[0] - 1)
        hits[missing.index.get_indexer(rows.index)] = mask[lines, columns]
    return pd.DataFrame({"hit": hits}, index=missing.index)


__all__ = [
    "PRELABEL_TARGETS",
    "SECONDARY_PRELABEL_TARGETS",
    "GroupBootstrap",
    "area_budget_recall",
    "feature_columns",
    "fit_classifier",
    "fit_count_regressor",
    "image_aggregate_features",
    "macro_average_precision",
    "paired_difference",
    "safe_average_precision",
    "safe_roc_auc",
]
