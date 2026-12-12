"""P4.2 S2B: one bounded Hurdle Count Model for the B2 share of missed objects.

Two parts, fit on estimator_train with the fixed P2 LightGBM parameters (no tuning):
  presence  P(the image has at least one region target)          binary classifier
  amount    E[region targets | at least one]                      Poisson regression on the
                                                                  images with at least one
  expected count = presence x amount, then an isotonic map fit on cal-A (as every B2 count).

Inputs (GT-free): the P2 image-level count features plus a new visual signal that the P3
heads did not have at image level, pooled from the DINOv3 PCA-64 patch map: the mean patch
embedding over the cells covered by no pre-label and no kept candidate (where an unboxed object
would be), the mean over the whole image, and the uncovered share of the image. One attempt
only: if the declared keep criteria fail, B2 stays as it is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alce.object_errors.baselines import LIGHTGBM_PARAMETERS
from alce.object_errors.patch_features import coverage_maps


def uncovered_visual_features(
    patches: np.ndarray, boxes_xyxy: np.ndarray, image_width: float, image_height: float
) -> np.ndarray:
    """(2k + 1,): uncovered mean, image mean, uncovered share. With no uncovered cell the
    uncovered mean repeats the image mean."""
    rows, columns, _ = patches.shape
    patches = np.asarray(patches, np.float32)
    covered, _ = coverage_maps(
        np.asarray(boxes_xyxy, float).reshape(-1, 4),
        np.ones(len(np.asarray(boxes_xyxy).reshape(-1, 4))),
        image_width,
        image_height,
        rows,
        columns,
    )
    image_mean = patches.mean(axis=(0, 1))
    uncovered = ~covered
    uncovered_mean = patches[uncovered].mean(axis=0) if uncovered.any() else image_mean
    return np.concatenate([uncovered_mean, image_mean, [uncovered.mean()]]).astype(np.float32)


def visual_columns(component_count: int) -> list[str]:
    return (
        [f"uncovered_mean_{i:02d}" for i in range(component_count)]
        + [f"image_mean_{i:02d}" for i in range(component_count)]
        + ["uncovered_share"]
    )


@dataclass
class HurdleCountModel:
    columns: list[str]
    presence: object
    amount: object

    @classmethod
    def fit(cls, features: pd.DataFrame, counts, seed: int) -> HurdleCountModel:
        from lightgbm import LGBMClassifier, LGBMRegressor

        counts = np.asarray(counts, float)
        positive = counts > 0
        presence = LGBMClassifier(objective="binary", random_state=seed, **LIGHTGBM_PARAMETERS)
        presence.fit(features, positive.astype(int))
        amount = LGBMRegressor(objective="poisson", random_state=seed, **LIGHTGBM_PARAMETERS)
        amount.fit(features[positive], counts[positive])
        return cls(list(features.columns), presence, amount)

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        frame = features[self.columns]
        presence = self.presence.predict_proba(frame)[:, 1]
        amount = np.maximum(self.amount.predict(frame), 1.0)
        return pd.DataFrame(
            {"presence": presence, "amount": amount, "expected": presence * amount},
            index=features.index,
        )
