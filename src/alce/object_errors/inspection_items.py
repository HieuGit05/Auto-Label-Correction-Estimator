"""P4: inspectable items for missed objects on one priority scale.

Items (GT-free):
  candidate  a kept candidate box, expected objects = calibrated P(missed object) (B1)
  region     a square window of B2 cells around a peak of the calibrated cell map, expected
             objects = calibrated expected region targets inside the window (B2)
Regions are taken greedily (highest window sum first, its cells removed) up to a maximum per
image or until a window holds less than a minimum expected mass. A region whose peak cell
centre lies inside a kept candidate box is merged into that candidate (one item, one check,
plan 4.1b). Both kinds are ranked on the same quantity:
  objects_per_area   expected objects found per inspected pixel (area-budget ranking)
The decision-level priority (expected correction benefit minus inspection cost, in J units) is
computed by the aggregation engine from the same expected objects.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BOX = ["x1", "y1", "x2", "y2"]


def window_sums(cell_map: np.ndarray, side: int) -> np.ndarray:
    """Sum of every side x side window (valid positions), via an integral image."""
    integral = np.pad(cell_map.astype(np.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (
        integral[side:, side:]
        - integral[:-side, side:]
        - integral[side:, :-side]
        + integral[:-side, :-side]
    )


def image_regions(
    cell_map: np.ndarray, side: int, maximum_regions: int, minimum_expected: float
) -> list[tuple[int, int, float, int, int]]:
    """Greedy windows: (top row, left column, expected objects, peak row, peak column)."""
    rows, columns = cell_map.shape
    side = min(side, rows, columns)
    remaining = cell_map.astype(np.float64).copy()
    regions = []
    for _ in range(maximum_regions):
        sums = window_sums(remaining, side)
        top, left = np.unravel_index(int(np.argmax(sums)), sums.shape)
        mass = float(sums[top, left])
        if mass < minimum_expected:
            break
        window = remaining[top : top + side, left : left + side]
        peak_row, peak_column = np.unravel_index(int(np.argmax(window)), window.shape)
        regions.append((int(top), int(left), mass, int(top + peak_row), int(left + peak_column)))
        remaining[top : top + side, left : left + side] = 0.0
    return regions


def region_items(
    image_ids: np.ndarray,
    sizes: pd.DataFrame,
    cell_expected: np.ndarray,
    side_cells: int,
    maximum_regions: int,
    minimum_expected: float,
) -> pd.DataFrame:
    """One row per region: image_id, region_key, x1..y2 (pixels), peak_x, peak_y,
    expected_objects, area_fraction."""
    count, rows, columns = cell_expected.shape
    lookup = sizes.set_index("image_id")
    records = []
    for position, image_id in enumerate(image_ids):
        width = float(lookup.at[image_id, "width"])
        height = float(lookup.at[image_id, "height"])
        cell_width, cell_height = width / columns, height / rows
        for key, (top, left, mass, peak_row, peak_column) in enumerate(
            image_regions(cell_expected[position], side_cells, maximum_regions, minimum_expected)
        ):
            side = min(side_cells, rows, columns)
            records.append(
                {
                    "image_id": image_id,
                    "region_key": key,
                    "x1": left * cell_width,
                    "y1": top * cell_height,
                    "x2": (left + side) * cell_width,
                    "y2": (top + side) * cell_height,
                    "peak_x": (peak_column + 0.5) * cell_width,
                    "peak_y": (peak_row + 0.5) * cell_height,
                    "expected_objects": mass,
                    "area_fraction": (side * side) / (rows * columns),
                }
            )
    columns_out = [
        "image_id",
        "region_key",
        *BOX,
        "peak_x",
        "peak_y",
        "expected_objects",
        "area_fraction",
    ]
    return pd.DataFrame.from_records(records, columns=columns_out)


def merge_regions_into_candidates(
    regions: pd.DataFrame, candidates: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Regions whose peak lies inside a kept candidate box -> (kept regions, merged): merged has
    image_id, region_key, candidate pred_id, expected_objects (one row per merged region, the
    candidate with the highest calibrated probability wins)."""
    if regions.empty:
        return regions, regions.assign(pred_id=pd.Series(dtype="int64"))
    joined = regions.merge(
        candidates[["image_id", "pred_id", "p_missing", *BOX]],
        on="image_id",
        how="inner",
        suffixes=("", "_candidate"),
    )
    inside = (
        (joined["peak_x"] >= joined["x1_candidate"])
        & (joined["peak_x"] <= joined["x2_candidate"])
        & (joined["peak_y"] >= joined["y1_candidate"])
        & (joined["peak_y"] <= joined["y2_candidate"])
    )
    merged = (
        joined[inside]
        .sort_values("p_missing", ascending=False)
        .drop_duplicates(["image_id", "region_key"])
    )
    merged = merged[["image_id", "region_key", "pred_id", "expected_objects"]]
    kept = regions.merge(
        merged[["image_id", "region_key"]],
        on=["image_id", "region_key"],
        how="left",
        indicator=True,
    )
    kept = kept[kept["_merge"] == "left_only"].drop(columns="_merge")
    return kept.reset_index(drop=True), merged.reset_index(drop=True)


def scale_regions_to_count(regions: pd.DataFrame, image_counts: pd.Series) -> pd.DataFrame:
    """Scale region masses down so that their sum never exceeds the image's expected region
    count (count and regions stay consistent; masses are never scaled up)."""
    if regions.empty:
        return regions.assign(scale=pd.Series(dtype=float))
    totals = regions.groupby("image_id")["expected_objects"].transform("sum")
    counts = image_counts.reindex(regions["image_id"]).fillna(0.0).to_numpy()
    scale = np.where(totals > counts, counts / np.maximum(totals, 1e-12), 1.0)
    return regions.assign(expected_objects=regions["expected_objects"] * scale, scale=scale)


def unified_items(
    candidates: pd.DataFrame, regions: pd.DataFrame, merged: pd.DataFrame
) -> pd.DataFrame:
    """Candidate items (B1 mass + merged region mass) and the remaining region items, with
    expected_objects, area and objects_per_area."""
    merged_mass = merged.groupby(["image_id", "pred_id"])["expected_objects"].sum()
    candidate_items = candidates[["image_id", "pred_id", *BOX, "p_missing", "size_bucket"]].copy()
    candidate_items["merged_region_objects"] = (
        merged_mass.reindex(pd.MultiIndex.from_frame(candidate_items[["image_id", "pred_id"]]))
        .fillna(0.0)
        .to_numpy()
    )
    candidate_items["expected_objects"] = (
        candidate_items["p_missing"] + candidate_items["merged_region_objects"]
    )
    candidate_items = candidate_items.rename(columns={"pred_id": "item_key"})
    candidate_items["item_kind"] = "candidate"
    region_frame = regions.rename(columns={"region_key": "item_key"}).copy()
    region_frame["item_kind"] = "region"
    frame = pd.concat(
        [
            candidate_items[["image_id", "item_kind", "item_key", *BOX, "expected_objects"]],
            region_frame[["image_id", "item_kind", "item_key", *BOX, "expected_objects"]],
        ],
        ignore_index=True,
    )
    area = ((frame["x2"] - frame["x1"]) * (frame["y2"] - frame["y1"])).clip(lower=1.0)
    frame["area_pixels"] = area
    frame["objects_per_area"] = frame["expected_objects"] / area
    return frame
