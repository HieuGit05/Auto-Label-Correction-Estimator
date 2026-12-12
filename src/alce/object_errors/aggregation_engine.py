"""P4 (C) Error Aggregation Engine: deterministic, GT-free, from calibrated head outputs.

Per image:
  expected errors   E[DELETE] = sum p_del, E[DUPLICATE] = sum p_del p_dup|del,
                    E[RESIZE] = sum (1 - p_del) p_rs|k, E[RELABEL] = sum (1 - p_del) p_rl|k,
                    E[ADD] from the chosen missing-count source:
                      b1_plus_b2      sum p_B1 + N_B2 (calibrated count head)
                      image_lightgbm  calibrated P2 image-level count
  expected GT       G = P - E[DELETE] + E[ADD]
  PQS               1 - E with E the V5 / V4-T2 formula evaluated at expected values (a plug-in:
                    ratio of expectations, not the expectation of the ratio); matched severity
                    of a box = 1 - (1 - s_loc(predicted IoU)) (1 - p_rl|k), weighted by 1 - p_del
  Correction Effort (CC)  sum of expected CVAT operation costs (simulated seconds)
Expected-value entries (one per pre-label, candidate, region item and the unlocated remainder of
the B2 mass) feed the same workflow model as the GT entries, which gives predicted workload,
residual errors and J per workflow. Flags of the model's targeted workflow follow the approved
rule: flag an item when its expected benefit p c (lambda - 1)(d_flag - d_unflag) exceeds its
check time.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from alce.object_errors.inspection_items import (
    merge_regions_into_candidates,
    region_items,
    scale_regions_to_count,
)
from alce.object_errors.quality_score import localization_severity
from alce.object_errors.workflow_cost import (
    ITEM_CANDIDATE,
    ITEM_PRELABEL,
    ITEM_REGION,
    SIZE_BUCKETS,
    WorkflowParameters,
    check_seconds_of,
    expected_prelabel_error_cost,
    flag_benefit,
    review_detection,
)

COUNT_SOURCES = ("b1_plus_b2", "image_lightgbm")
UNLOCATED_KEY = -1


def missing_count_split(calibrated: dict, source: str) -> pd.DataFrame:
    """Per image: expected missed objects at candidates (B1), in the B2 share, and in total."""
    images = calibrated["images"].set_index("image_id")
    b1 = calibrated["candidates"].groupby("image_id")["p_missing"].sum()
    b1 = b1.reindex(images.index, fill_value=0.0)
    region = calibrated["region"]
    region_count = pd.Series(region["region_count"], index=region["image_id"]).reindex(
        images.index, fill_value=0.0
    )
    if source == "b1_plus_b2":
        region_share = region_count
    elif source == "image_lightgbm":
        region_share = (images["lightgbm_add"] - b1).clip(lower=0.0)
    else:
        raise ValueError(f"unknown missing-count source {source!r}")
    return pd.DataFrame(
        {"expected_add_b1": b1, "expected_add_region_share": region_share}, index=images.index
    ).assign(expected_add=lambda frame: frame.sum(axis=1))


def build_regions(calibrated: dict, sizes: pd.DataFrame, region_settings: dict, side: int):
    region = calibrated["region"]
    return region_items(
        np.asarray(region["image_id"]),
        sizes,
        region["cell_expected_objects"],
        side,
        int(region_settings["maximum_regions_per_image"]),
        float(region_settings["minimum_expected_objects"]),
    )


def located_missing(calibrated: dict, regions: pd.DataFrame, counts: pd.DataFrame):
    """Scale the regions to the B2 share of the count source, then merge regions whose peak is
    inside a candidate. Returns (regions, merged, unlocated per image, raw region mass)."""
    raw_mass = regions.groupby("image_id")["expected_objects"].sum()
    scaled = scale_regions_to_count(regions, counts["expected_add_region_share"])
    kept, merged = merge_regions_into_candidates(scaled, calibrated["candidates"])
    located = scaled.groupby("image_id")["expected_objects"].sum()
    unlocated = (
        counts["expected_add_region_share"] - located.reindex(counts.index, fill_value=0.0)
    ).clip(lower=0.0)
    return kept, merged, unlocated, raw_mass.reindex(counts.index, fill_value=0.0)


def image_expectations(
    calibrated: dict,
    counts: pd.DataFrame,
    parameters: WorkflowParameters,
    false_positive_weight: float,
    severity_tolerance_iou: float,
    severity_minimum_iou: float,
) -> pd.DataFrame:
    """Expected error counts, predicted PQS and Correction Effort per image (GT-free)."""
    prelabels = calibrated["prelabels"]
    index = counts.index
    grouped = prelabels.groupby("image_id")
    keep = 1.0 - prelabels["p_delete"]
    location = pd.Series(
        localization_severity(
            prelabels["predicted_iou"], severity_tolerance_iou, severity_minimum_iou
        ),
        index=prelabels.index,
    )
    severity = 1.0 - (1.0 - location) * (1.0 - prelabels["p_relabel_given_keep"])
    box_cost = pd.Series(
        expected_prelabel_error_cost(
            prelabels["p_delete"],
            prelabels["p_resize_given_keep"],
            prelabels["p_relabel_given_keep"],
            parameters,
        ),
        index=prelabels.index,
    )
    error_object = prelabels["p_delete"] + keep * (
        1.0 - (1.0 - prelabels["p_resize_given_keep"]) * (1.0 - prelabels["p_relabel_given_keep"])
    )
    frame = pd.DataFrame(index=index)
    frame["prelabel_count"] = grouped.size().reindex(index, fill_value=0).astype(float)
    for name, values in {
        "expected_delete": prelabels["event_delete"],
        "expected_duplicate": prelabels["event_duplicate"],
        "expected_resize": prelabels["event_resize"],
        "expected_severe_resize": prelabels["event_severe_resize"],
        "expected_relabel": prelabels["event_relabel"],
        "expected_matched_severity": keep * severity,
        "expected_prelabel_cost": box_cost,
        "expected_prelabel_error_objects": error_object,
    }.items():
        frame[name] = values.groupby(prelabels["image_id"]).sum().reindex(index, fill_value=0.0)
    frame = frame.join(counts)
    frame["expected_ground_truth"] = (
        frame["prelabel_count"] - frame["expected_delete"] + frame["expected_add"]
    )
    false_positive = false_positive_weight * frame["expected_delete"]
    denominator = frame["expected_ground_truth"] + false_positive
    numerator = frame["expected_add"] + frame["expected_matched_severity"] + false_positive
    frame["predicted_normalized_error"] = np.where(
        denominator > 0, numerator / denominator.where(denominator > 0, 1.0), 0.0
    ).clip(0.0, 1.0)
    frame["predicted_pqs"] = 1.0 - frame["predicted_normalized_error"]
    frame["predicted_correction_cost"] = (
        frame["expected_prelabel_cost"] + parameters.create * frame["expected_add"]
    )
    frame["expected_error_objects"] = (
        frame["expected_prelabel_error_objects"] + frame["expected_add"]
    )
    return frame


def expected_entries(
    calibrated: dict,
    regions: pd.DataFrame,
    merged: pd.DataFrame,
    unlocated: pd.Series,
    parameters: WorkflowParameters,
    region_size_bucket: str,
) -> pd.DataFrame:
    """Expected-value error entries for the workflow model (fix_cost = expected cost,
    object_weight = expected error objects)."""
    prelabels = calibrated["prelabels"]
    keep = 1.0 - prelabels["p_delete"]
    prelabel_entries = pd.DataFrame(
        {
            "image_id": prelabels["image_id"].to_numpy(),
            "item_kind": ITEM_PRELABEL,
            "item_key": prelabels["pred_id"].astype("int64").to_numpy(),
            "fix_cost": expected_prelabel_error_cost(
                prelabels["p_delete"],
                prelabels["p_resize_given_keep"],
                prelabels["p_relabel_given_keep"],
                parameters,
            ),
            "action_count": 1,
            "size_bucket": prelabels["size_bucket"].to_numpy(),
            "region_area_fraction": np.nan,
            "object_weight": (
                prelabels["p_delete"]
                + keep
                * (
                    1.0
                    - (1.0 - prelabels["p_resize_given_keep"])
                    * (1.0 - prelabels["p_relabel_given_keep"])
                )
            ).to_numpy(),
        }
    )
    candidates = calibrated["candidates"]
    candidate_entries = pd.DataFrame(
        {
            "image_id": candidates["image_id"].to_numpy(),
            "item_kind": ITEM_CANDIDATE,
            "item_key": candidates["pred_id"].astype("int64").to_numpy(),
            "fix_cost": parameters.create * candidates["p_missing"].to_numpy(),
            "action_count": 1,
            "size_bucket": candidates["size_bucket"].to_numpy(),
            "region_area_fraction": np.nan,
            "object_weight": candidates["p_missing"].to_numpy(),
        }
    )
    candidate_size = candidates.set_index(["image_id", "pred_id"])["size_bucket"]
    merged_entries = pd.DataFrame(
        {
            "image_id": merged["image_id"].to_numpy(),
            "item_kind": ITEM_CANDIDATE,
            "item_key": merged["pred_id"].astype("int64").to_numpy(),
            "fix_cost": parameters.create * merged["expected_objects"].to_numpy(),
            "action_count": 1,
            "size_bucket": candidate_size.reindex(
                pd.MultiIndex.from_frame(merged[["image_id", "pred_id"]])
            ).to_numpy(),
            "region_area_fraction": np.nan,
            "object_weight": merged["expected_objects"].to_numpy(),
        }
    )
    region_entries = pd.DataFrame(
        {
            "image_id": regions["image_id"].to_numpy(),
            "item_kind": ITEM_REGION,
            "item_key": regions["region_key"].astype("int64").to_numpy(),
            "fix_cost": parameters.create * regions["expected_objects"].to_numpy(),
            "action_count": 1,
            "size_bucket": region_size_bucket,
            "region_area_fraction": regions["area_fraction"].to_numpy(),
            "object_weight": regions["expected_objects"].to_numpy(),
        }
    )
    remainder = unlocated[unlocated > 0]
    unlocated_entries = pd.DataFrame(
        {
            "image_id": remainder.index.to_numpy(),
            "item_kind": ITEM_REGION,
            "item_key": UNLOCATED_KEY,
            "fix_cost": parameters.create * remainder.to_numpy(),
            "action_count": 1,
            "size_bucket": region_size_bucket,
            "region_area_fraction": 1.0,
            "object_weight": remainder.to_numpy(),
        }
    )
    parts = [prelabel_entries, candidate_entries, merged_entries, region_entries]
    parts.append(unlocated_entries)
    entries = pd.concat([p for p in parts if len(p)], ignore_index=True)
    entries["item_key"] = entries["item_key"].astype("int64")
    return entries


def predicted_size_counts(
    calibrated: dict, merged: pd.DataFrame, region_mass: pd.Series, region_size_bucket: str
) -> pd.DataFrame:
    """Expected GT objects per size bucket (for the manual workflow): kept pre-labels at their
    predicted size, B1 mass at the candidate size, B2 mass at the region size bucket."""
    prelabels = calibrated["prelabels"]
    candidates = calibrated["candidates"]
    kept = (
        (1.0 - prelabels["p_delete"])
        .groupby([prelabels["image_id"], prelabels["size_bucket"]])
        .sum()
    )
    found = candidates.groupby(["image_id", "size_bucket"])["p_missing"].sum()
    table = kept.add(found, fill_value=0.0).unstack(fill_value=0.0)
    table = table.reindex(columns=list(SIZE_BUCKETS), fill_value=0.0)
    table = table.reindex(region_mass.index, fill_value=0.0)
    table[region_size_bucket] = table[region_size_bucket] + region_mass
    return table


def model_flags(entries: pd.DataFrame, parameters: WorkflowParameters) -> pd.DataFrame:
    """Items whose expected flag benefit is positive (the unlocated remainder is never an item).
    Benefit and decision use the item's own expected cost; check time = verify (box) or
    region_check (region)."""
    unflagged = review_detection(entries, parameters, None)
    flagged = review_detection(entries, parameters, np.ones(len(entries), dtype=bool))
    check = check_seconds_of(entries["item_kind"], parameters)
    benefit = flag_benefit(
        entries["fix_cost"], unflagged, flagged, check, parameters.penalty_factor
    )
    keys = ["image_id", "item_kind", "item_key"]
    frame = entries[keys].assign(benefit=benefit, check_seconds=check)
    frame = frame[frame["item_key"] != UNLOCATED_KEY]
    # one decision per item: merged region mass and the candidate itself are one item
    frame = frame.groupby(keys, as_index=False).agg(
        benefit=("benefit", "sum"), check_seconds=("check_seconds", "first")
    )
    # a merged item was counted with its check time once per part: add the parts back
    parts = entries[keys].assign(part=1).groupby(keys, as_index=False)["part"].sum()
    frame = frame.merge(parts, on=keys)
    frame["benefit"] = frame["benefit"] + (frame["part"] - 1) * frame["check_seconds"]
    return frame.loc[frame["benefit"] > 0, [*keys, "check_seconds", "benefit"]].reset_index(
        drop=True
    )


def targeted_parameters(parameters: WorkflowParameters, glance: float, verify: float):
    return replace(parameters, glance_seconds=float(glance), verify_seconds=float(verify))
