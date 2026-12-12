"""P4 step 2: isotonic calibration of the heads locked in P3.

The calibration split is halved by group_id: cal-A fits the maps, cal-B (and estimator_val)
measure them. Each part of head A is calibrated on its own conditioning set (plan 4.1c):
  p_delete                  all pre-labels           label needs_delete
  p_duplicate_given_delete  pre-labels to delete     label is_duplicate
  p_resize_given_keep       matched pre-labels       label needs_resize
  p_severe_given_keep       matched pre-labels       label severe_localization
  p_relabel_given_keep      matched pre-labels       label needs_relabel
B1: P(kept candidate is a missed object). B2: raw cell probability -> expected number of region
targets whose centre lies in the cell (the heatmap was trained with a positive weight, so raw
probabilities rank cells but are not counts), and raw Poisson rate -> expected region-target
count. The P2 image-level count baseline is calibrated the same way, so both missing-count
sources are compared after calibration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alce.estimators.probability_calibration import (
    IsotonicCalibration,
    fit_isotonic_calibration,
)
from alce.object_errors.object_heads import expected_calibration_error

CAL_A, CAL_B = "cal_a", "cal_b"

A_PARTS: dict[str, tuple[str, str | None]] = {
    # calibrated name: (label column, conditioning column or None for all pre-labels)
    "p_delete": ("needs_delete", None),
    "p_duplicate_given_delete": ("is_duplicate", "needs_delete"),
    "p_resize_given_keep": ("needs_resize", "is_matched"),
    "p_severe_given_keep": ("severe_localization", "is_matched"),
    "p_relabel_given_keep": ("needs_relabel", "is_matched"),
}


def calibration_halves(image_summary: pd.DataFrame, cal_a_share: float, seed: int) -> pd.Series:
    """image_id -> cal_a / cal_b, whole groups (group_id) on one side."""
    groups = np.sort(image_summary["group_id"].astype(str).unique())
    shuffled = np.random.default_rng(seed).permutation(groups)
    cal_a = set(shuffled[: int(round(cal_a_share * len(groups)))])
    halves = np.where(image_summary["group_id"].astype(str).isin(cal_a), CAL_A, CAL_B)
    return pd.Series(halves, index=image_summary["image_id"].to_numpy(), name="half")


def cell_target_counts(
    image_ids: np.ndarray, sizes: pd.DataFrame, targets: pd.DataFrame, grid: tuple[int, int]
) -> np.ndarray:
    """(images, rows, columns) number of region-target centres per cell (same cell mapping as
    region_estimator.top_cell_hits)."""
    rows, columns = grid
    counts = np.zeros((len(image_ids), rows, columns), np.float32)
    position = pd.Series(np.arange(len(image_ids)), index=image_ids)
    targets = targets[targets["image_id"].isin(position.index)]
    if targets.empty:
        return counts
    size = sizes.set_index("image_id").loc[targets["image_id"]]
    row = np.clip(
        (targets["center_y"].to_numpy(float) / (size["height"].to_numpy(float) / rows)).astype(int),
        0,
        rows - 1,
    )
    column = np.clip(
        (targets["center_x"].to_numpy(float) / (size["width"].to_numpy(float) / columns)).astype(
            int
        ),
        0,
        columns - 1,
    )
    np.add.at(counts, (position.loc[targets["image_id"]].to_numpy(), row, column), 1.0)
    return counts


@dataclass
class HeadCalibration:
    maps: dict[str, IsotonicCalibration]

    @classmethod
    def fit(
        cls,
        prelabels: pd.DataFrame,
        candidates: pd.DataFrame,
        images: pd.DataFrame,
        region: dict,
        cell_counts: np.ndarray,
    ) -> HeadCalibration:
        """All inputs restricted to cal-A by the caller."""
        maps = {}
        for name, (label, condition) in A_PARTS.items():
            rows = (
                np.ones(len(prelabels), bool)
                if condition is None
                else prelabels[condition].to_numpy(bool)
            )
            maps[name] = fit_isotonic_calibration(
                prelabels.loc[rows, f"raw_{name}"], prelabels.loc[rows, label].astype(float)
            )
        maps["p_missing"] = fit_isotonic_calibration(
            candidates["raw_p_missing"], candidates["is_missing_object"].astype(float)
        )
        maps["cell_expected_objects"] = fit_isotonic_calibration(
            region["probabilities"].astype(np.float32).ravel(), cell_counts.ravel(), upper=np.inf
        )
        maps["region_count"] = fit_isotonic_calibration(
            region["counts"], region["target_counts"], upper=np.inf
        )
        maps["lightgbm_add"] = fit_isotonic_calibration(
            images["raw_lightgbm_add"], images["add_count"].astype(float), upper=np.inf
        )
        return cls(maps)

    def apply(self, scores: dict) -> dict:
        """Calibrated copies: pre-label part / event probabilities, p_missing, cell expected
        objects (float32 maps), region count, LightGBM count."""
        prelabels = scores["prelabels"].copy()
        for name in A_PARTS:
            prelabels[name] = self.maps[name](prelabels[f"raw_{name}"])
        prelabels["predicted_iou"] = prelabels["raw_predicted_iou"].clip(0.0, 1.0)
        keep = 1.0 - prelabels["p_delete"]
        prelabels["event_delete"] = prelabels["p_delete"]
        prelabels["event_duplicate"] = prelabels["p_delete"] * prelabels["p_duplicate_given_delete"]
        prelabels["event_resize"] = keep * prelabels["p_resize_given_keep"]
        prelabels["event_severe_resize"] = keep * prelabels["p_severe_given_keep"]
        prelabels["event_relabel"] = keep * prelabels["p_relabel_given_keep"]
        candidates = scores["candidates"].copy()
        candidates["p_missing"] = self.maps["p_missing"](candidates["raw_p_missing"])
        images = scores["images"].copy()
        images["lightgbm_add"] = self.maps["lightgbm_add"](images["raw_lightgbm_add"])
        region = dict(scores["region"])
        raw = region["probabilities"].astype(np.float32)
        region["cell_expected_objects"] = (
            self.maps["cell_expected_objects"](raw.ravel()).reshape(raw.shape).astype(np.float32)
        )
        region["region_count"] = self.maps["region_count"](region["counts"])
        return {
            "prelabels": prelabels,
            "candidates": candidates,
            "images": images,
            "region": region,
        }

    def to_dict(self) -> dict:
        return {name: calibration.to_dict() for name, calibration in self.maps.items()}

    @classmethod
    def from_dict(cls, values: dict) -> HeadCalibration:
        return cls({name: IsotonicCalibration.from_dict(v) for name, v in values.items()})


def calibration_report(raw_and_calibrated: dict, cell_counts: np.ndarray, bins: int) -> dict:
    """ECE before / after for every probability part; mean and MAE for the counts."""
    prelabels = raw_and_calibrated["prelabels"]
    report = {}
    for name, (label, condition) in A_PARTS.items():
        rows = (
            np.ones(len(prelabels), bool)
            if condition is None
            else prelabels[condition].to_numpy(bool)
        )
        labels = prelabels.loc[rows, label].astype(float)
        report[name] = {
            "rows": int(rows.sum()),
            "positives": int(labels.sum()),
            "ece_raw": expected_calibration_error(labels, prelabels.loc[rows, f"raw_{name}"], bins)[
                "ece"
            ],
            **{
                f"{key}_calibrated": value
                for key, value in expected_calibration_error(
                    labels, prelabels.loc[rows, name], bins
                ).items()
            },
        }
    candidates = raw_and_calibrated["candidates"]
    labels = candidates["is_missing_object"].astype(float)
    report["p_missing"] = {
        "rows": len(candidates),
        "positives": int(labels.sum()),
        "ece_raw": expected_calibration_error(labels, candidates["raw_p_missing"], bins)["ece"],
        **{
            f"{key}_calibrated": value
            for key, value in expected_calibration_error(
                labels, candidates["p_missing"], bins
            ).items()
        },
    }
    region = raw_and_calibrated["region"]
    images = raw_and_calibrated["images"]
    observed_region = np.asarray(region["target_counts"], float)
    report["region_count"] = _count_entry(region["counts"], region["region_count"], observed_region)
    report["cell_expected_objects_sum"] = _count_entry(
        region["probabilities"].astype(np.float32).sum(axis=(1, 2)),
        region["cell_expected_objects"].sum(axis=(1, 2)),
        cell_counts.sum(axis=(1, 2)),
    )
    report["lightgbm_add"] = _count_entry(
        images["raw_lightgbm_add"], images["lightgbm_add"], images["add_count"].astype(float)
    )
    return report


def _count_entry(raw, calibrated, observed) -> dict:
    raw, calibrated, observed = (np.asarray(v, float) for v in (raw, calibrated, observed))
    return {
        "observed_mean": round(float(observed.mean()), 4),
        "raw_mean": round(float(raw.mean()), 4),
        "calibrated_mean": round(float(calibrated.mean()), 4),
        "raw_mae": round(float(np.abs(raw - observed).mean()), 4),
        "calibrated_mae": round(float(np.abs(calibrated - observed).mean()), 4),
    }
