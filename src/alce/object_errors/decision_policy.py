"""P4 decision policies and their realized (GT-scored) costs.

Predicted side (GT-free): every workflow is costed on the aggregation engine's expected entries.
  cost_sensitive       per image the workflow with the lowest predicted J
  quality_constrained  the lowest predicted workload among workflows whose predicted residual
                       errors are <= q; none qualifies -> the lowest predicted residual errors
Realized side (offline, uses GT): the chosen workflow is scored with the GT error entries and
the model's own flags (plan 4.4: chi phí thực hiện được tính lại bằng GT). A flagged B2 region
flags the GT missed objects whose centre lies inside it; their search covers the region's area.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from alce.object_errors.workflow_cost import (
    ITEM_CANDIDATE,
    ITEM_REGION,
    SIZE_BUCKETS,
    WORKFLOW_FULL_REVIEW,
    WORKFLOW_MANUAL,
    WORKFLOW_QUICK_REVIEW,
    WorkflowParameters,
    error_entries,
    evaluate_workflows,
    manual_detection_by_size,
)

TARGETED_MODEL = "targeted_model"
POLICY_QUANTITIES = (
    "annotation_workload",
    "residual_errors",
    "residual_cost",
    "decision_objective",
    "residual_critical_errors",
)
KEYS = ["image_id", "item_kind", "item_key"]


def ground_truth_entries(tables: dict, parameters: WorkflowParameters) -> pd.DataFrame:
    """GT error entries with the missed objects' centres and a critical weight (missed objects of
    a critical class)."""
    errors = tables["prelabel_errors"]
    missing = tables["missing_objects"]
    entries = error_entries(errors, missing, parameters)
    prelabel_rows = int(errors["is_error_object"].sum())
    if len(entries) != prelabel_rows + len(missing):
        raise ValueError("error entries do not align with the supervision tables")
    entries["center_x"] = np.nan
    entries["center_y"] = np.nan
    entries["critical_weight"] = 0.0
    tail = entries.index[prelabel_rows:]
    entries.loc[tail, "center_x"] = missing["center_x"].to_numpy(float)
    entries.loc[tail, "center_y"] = missing["center_y"].to_numpy(float)
    entries.loc[tail, "critical_weight"] = missing["is_critical_class"].astype(float).to_numpy()
    return entries


def realized_flags(
    flags: pd.DataFrame,
    regions: pd.DataFrame,
    entries: pd.DataFrame,
    parameters: WorkflowParameters,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """GT-side flag set and entries for model flags. Box flags keep their keys; a flagged region
    contributes one check (a key no entry uses) and flags the GT missed objects whose centre is
    inside it (check time 0, region search over the region's area)."""
    box_flags = flags[flags["item_kind"] != ITEM_REGION][[*KEYS, "check_seconds"]]
    region_flags = flags[flags["item_kind"] == ITEM_REGION].merge(
        regions[["image_id", "region_key", "x1", "y1", "x2", "y2", "area_fraction"]],
        left_on=["image_id", "item_key"],
        right_on=["image_id", "region_key"],
        how="left",
        validate="one_to_one",
    )
    checks = pd.DataFrame(
        {
            "image_id": region_flags["image_id"],
            "item_kind": ITEM_REGION,
            "item_key": -2 - region_flags["item_key"].astype("int64"),
            "check_seconds": parameters.region_check_seconds,
        }
    )
    entries = entries.copy()
    missing = entries[entries["center_x"].notna()].reset_index()
    covered = missing.merge(region_flags, on="image_id", suffixes=("", "_region"))
    covered = covered[
        (covered["center_x"] >= covered["x1"])
        & (covered["center_x"] <= covered["x2"])
        & (covered["center_y"] >= covered["y1"])
        & (covered["center_y"] <= covered["y2"])
    ]
    smallest = covered.groupby("index")["area_fraction"].min()
    is_region_entry = entries.loc[smallest.index, "item_kind"].to_numpy() == ITEM_REGION
    region_rows = smallest.index[is_region_entry]
    entries.loc[region_rows, "region_area_fraction"] = smallest.loc[region_rows].to_numpy()
    covered_flags = entries.loc[smallest.index, KEYS].assign(check_seconds=0.0)
    flag_set = pd.concat([box_flags, checks, covered_flags], ignore_index=True)
    flag_set["item_key"] = flag_set["item_key"].astype("int64")
    return flag_set, entries


def workflow_frame(
    summary: pd.DataFrame,
    entries: pd.DataFrame,
    size_counts: pd.DataFrame,
    parameters: WorkflowParameters,
    efforts,
    targeted: dict[str, tuple[WorkflowParameters, pd.DataFrame, pd.DataFrame | None]],
) -> pd.DataFrame:
    """Constant workflows at their P1 efforts plus targeted variants:
    targeted[name] = (parameters, flags, entries override or None)."""
    quick = replace(parameters, glance_seconds=efforts.quick_review_glance)
    full = replace(
        parameters,
        full_scan_seconds=efforts.full_review_scan,
        verify_seconds=efforts.full_review_verify,
    )
    manual = replace(parameters, full_scan_seconds=efforts.manual_scan)
    frame = evaluate_workflows(summary, entries, size_counts, quick, {}, (WORKFLOW_QUICK_REVIEW,))
    frame = frame.set_index("image_id")
    for workflow_parameters, fixed in ((full, WORKFLOW_FULL_REVIEW), (manual, WORKFLOW_MANUAL)):
        part = evaluate_workflows(
            summary, entries, size_counts, workflow_parameters, {}, (fixed,)
        ).set_index("image_id")
        frame = frame.join(part[[c for c in part.columns if c.startswith(f"{fixed}__")]])
    for name, (workflow_parameters, flags, override) in targeted.items():
        part = evaluate_workflows(
            summary,
            entries if override is None else override,
            size_counts,
            workflow_parameters,
            {name: flags},
            (),
        ).set_index("image_id")
        prefix = f"targeted_{name}__"
        frame = frame.join(part[[c for c in part.columns if c.startswith(prefix)]])
    return frame.reset_index()


def manual_residual_critical(
    critical_size_counts: pd.DataFrame, parameters: WorkflowParameters, image_ids
) -> np.ndarray:
    detection = manual_detection_by_size(replace(parameters))
    table = critical_size_counts.reindex(image_ids, fill_value=0).reindex(
        columns=list(SIZE_BUCKETS), fill_value=0
    )
    return sum(table[size].to_numpy(float) * (1.0 - detection[size]) for size in SIZE_BUCKETS)


def route_cost_sensitive(predicted: pd.DataFrame, workflows: list[str]) -> np.ndarray:
    values = np.column_stack(
        [predicted[f"{w}__decision_objective"].to_numpy(float) for w in workflows]
    )
    return np.asarray(workflows)[np.argmin(values, axis=1)]


def route_quality_constrained(
    predicted: pd.DataFrame, workflows: list[str], level: float
) -> np.ndarray:
    workload = np.column_stack(
        [predicted[f"{w}__annotation_workload"].to_numpy(float) for w in workflows]
    )
    residual = np.column_stack(
        [predicted[f"{w}__residual_errors"].to_numpy(float) for w in workflows]
    )
    feasible = residual <= level
    constrained = np.where(feasible, workload, np.inf)
    choice = np.where(
        feasible.any(axis=1), np.argmin(constrained, axis=1), np.argmin(residual, axis=1)
    )
    return np.asarray(workflows)[choice]


def picked(realized: pd.DataFrame, routes: np.ndarray, quantity: str) -> np.ndarray:
    """Realized value of `quantity` under the per-image route."""
    result = np.full(len(realized), np.nan)
    for workflow in np.unique(routes):
        mask = routes == workflow
        result[mask] = realized[f"{workflow}__{quantity}"].to_numpy(float)[mask]
    return result


def policy_values(realized: pd.DataFrame, routes: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {quantity: picked(realized, routes, quantity) for quantity in POLICY_QUANTITIES},
        index=realized.index,
    )


__all__ = [
    "ITEM_CANDIDATE",
    "POLICY_QUANTITIES",
    "TARGETED_MODEL",
    "ground_truth_entries",
    "manual_residual_critical",
    "picked",
    "policy_values",
    "realized_flags",
    "route_cost_sensitive",
    "route_quality_constrained",
    "workflow_frame",
]
