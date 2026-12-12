"""Post-calibration box rules of the main pipeline (configs/v5/aggregation.yaml, box_rules).

Duplicate Rule (P4.2, designed AFTER the development controlled corruption showed that exact
copies never occur in training data, so head A cannot learn them; kept in the main pipeline by
team-lead decision, to be re-evaluated in P5): among pre-labels of the same class whose IoU >=
minimum_iou, the one with the highest confidence (then the lowest pred_id) is kept and every
other one is marked as a redundant duplicate (p_delete = 1, p_duplicate | delete = 1). The kept
box is unchanged, so a duplicate is paid once, as one DELETE, and a cluster is never removed as
a whole. Inputs are predictions only (GT-free).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alce.matching.iou import pairwise_iou


def _root(parent: list[int], node: int) -> int:
    while parent[node] != node:
        parent[node] = parent[parent[node]]
        node = parent[node]
    return node


def redundant_duplicates(boxes: pd.DataFrame, minimum_iou: float) -> np.ndarray:
    """True for every pre-label that is a redundant copy (same class, IoU >= minimum_iou with a
    box of its cluster) other than the cluster's kept box (highest confidence, then lowest
    pred_id). `boxes`: image_id, pred_id, class_id, x1..y2, confidence."""
    result = np.zeros(len(boxes), bool)
    positions = pd.Series(np.arange(len(boxes)), index=boxes.index)
    for _, rows in boxes.groupby(["image_id", "class_id"], sort=False):
        if len(rows) < 2:
            continue
        iou = pairwise_iou(
            rows[["x1", "y1", "x2", "y2"]].to_numpy(float),
            rows[["x1", "y1", "x2", "y2"]].to_numpy(float),
        )
        np.fill_diagonal(iou, 0.0)
        linked = iou >= minimum_iou
        if not linked.any():
            continue
        parent = list(range(len(rows)))
        for first, second in zip(*np.nonzero(linked), strict=True):
            parent[_root(parent, first)] = _root(parent, second)
        clusters = pd.Series([_root(parent, node) for node in range(len(rows))])
        order = rows.assign(cluster=clusters.to_numpy()).sort_values(
            ["cluster", "confidence", "pred_id"], ascending=[True, False, True]
        )
        redundant = order.duplicated("cluster", keep="first")
        result[positions.loc[redundant.index[redundant.to_numpy()]].to_numpy()] = True
    return result


def recompute_events(prelabels: pd.DataFrame) -> pd.DataFrame:
    """Event columns from the calibrated part probabilities (as HeadCalibration.apply)."""
    prelabels = prelabels.copy()
    keep = 1.0 - prelabels["p_delete"]
    prelabels["event_delete"] = prelabels["p_delete"]
    prelabels["event_duplicate"] = prelabels["p_delete"] * prelabels["p_duplicate_given_delete"]
    prelabels["event_resize"] = keep * prelabels["p_resize_given_keep"]
    prelabels["event_severe_resize"] = keep * prelabels["p_severe_given_keep"]
    prelabels["event_relabel"] = keep * prelabels["p_relabel_given_keep"]
    return prelabels


def apply_duplicate_rule(prelabels: pd.DataFrame, minimum_iou: float) -> tuple[pd.DataFrame, int]:
    """Calibrated pre-labels with the rule applied, and the number of boxes it marked."""
    redundant = redundant_duplicates(prelabels, minimum_iou)
    prelabels = prelabels.copy()
    prelabels.loc[redundant, "p_delete"] = 1.0
    prelabels.loc[redundant, "p_duplicate_given_delete"] = 1.0
    return recompute_events(prelabels), int(redundant.sum())


def apply_box_rules(calibrated: dict, settings: dict) -> dict:
    """Calibrated scores with the enabled rules of `settings["box_rules"]` applied; adds
    `rule_marked_boxes`. Without a box_rules section the scores are returned unchanged."""
    duplicate = (settings.get("box_rules") or {}).get("duplicate") or {}
    if not duplicate.get("enabled", False):
        return calibrated
    prelabels, marked = apply_duplicate_rule(
        calibrated["prelabels"], float(duplicate["minimum_iou"])
    )
    return {**calibrated, "prelabels": prelabels, "rule_marked_boxes": marked}
