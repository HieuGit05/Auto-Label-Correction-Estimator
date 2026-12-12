"""V5 review (V1): an independent re-computation of the V5 aggregation formulas.

Starts from the calibrated head outputs of one image (pre-label probabilities after the Duplicate
Rule, B1 candidate probabilities, B2 region masses, the calibrated B2 count) and the locked
constants read directly from the configuration and protocol files. It deliberately does not call
the aggregation engine or the workflow model, so a disagreement with the API points at an
implementation difference, not at shared code.

    E[DELETE]   = sum p_del              E[DUPLICATE] = sum p_del p_dup|del (part of E[DELETE])
    E[RESIZE]   = sum (1 - p_del) p_rs|k E[RELABEL]   = sum (1 - p_del) p_rl|k
    E[ADD]      = sum p_missing (B1) + calibrated B2 count
    G           = P - E[DELETE] + E[ADD]
    CC          = sum [p_del c_del + (1 - p_del)(p_rs|k c_rs + p_rl|k c_rl)] + c_add E[ADD]
    effort      = min(1, CC / (c_add max(G, 1)));  level by the locked cut points
    workload    = search + verification + correction (each workflow)
    J           = workload + lambda x residual cost;  decision = argmin J (fixed order)
    saving rate = (manual workload - chosen workload) / manual workload

A duplicate is a DELETE (its correction is one delete): E[DUPLICATE] is reported, never added to
the cost a second time. Every second is a simulated annotation cost estimate.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SIZE_BUCKETS = ("small", "medium", "large")
WORKFLOW_ORDER = ("quick_review", "targeted_model", "full_review", "manual")


def _time_constant(seconds: float, probability: float) -> float:
    return -seconds / math.log1p(-probability)


@dataclass(frozen=True)
class FormulaConstants:
    """Locked constants, read from the files (not from the engine objects)."""

    create: float
    delete: float
    resize: float
    relabel: float
    penalty_factor: float
    quick_check: float
    region_check: float
    targeted_setup: float
    quick_review_glance: float
    full_review_scan: float
    full_review_verify: float
    manual_scan: float
    targeted_glance: float
    targeted_verify: float
    search_time_constants: dict
    box_time_constants: dict
    region_size_bucket: str
    effort_cut_points: dict

    @classmethod
    def from_files(cls, project_root: Path, models: Path, experiments: Path) -> FormulaConstants:
        configs = project_root / "configs"
        workflow = yaml.safe_load((configs / "v5" / "workflow.yaml").read_text(encoding="utf-8"))
        profile = workflow["default_profile"]
        costs = yaml.safe_load((configs / "cost_profiles.yaml").read_text(encoding="utf-8"))
        operations = costs["profiles"][profile]
        steps = workflow["review_steps"][profile]
        anchors = workflow["detection_anchors"]
        diagnostics = json.loads(
            (experiments / "v5" / "p1" / "diagnostics.json").read_text(encoding="utf-8")
        )
        efforts = diagnostics["workflow"]["after_consistent_search"][
            "efforts_tuned_on_estimator_train"
        ]
        final = models / "v5" / "final"
        locked = json.loads((final / "locked_protocol.json").read_text(encoding="utf-8"))
        protocol = json.loads((final / "final_protocol.json").read_text(encoding="utf-8"))
        aggregation = yaml.safe_load(
            (configs / "v5" / "aggregation.yaml").read_text(encoding="utf-8")
        )
        return cls(
            create=float(operations["add"]),
            delete=float(operations["delete"]),
            resize=float(operations["resize"]),
            relabel=float(operations["relabel"]),
            penalty_factor=float(workflow["penalty_factor"]),
            quick_check=float(steps["quick_check_per_box"]),
            region_check=float(steps["region_check"]),
            targeted_setup=float(steps["targeted_setup"]),
            quick_review_glance=float(efforts["quick_review_glance"]),
            full_review_scan=float(efforts["full_review_scan"]),
            full_review_verify=float(efforts["full_review_verify"]),
            manual_scan=float(efforts["manual_scan"]),
            targeted_glance=float(locked["targeted_glance_seconds"]),
            targeted_verify=float(locked["targeted_verify_seconds"]),
            search_time_constants={
                size: _time_constant(anchors["search"]["seconds"], anchors["search"][size])
                for size in SIZE_BUCKETS
            },
            box_time_constants={
                size: _time_constant(anchors["box_check"]["seconds"], anchors["box_check"][size])
                for size in SIZE_BUCKETS
            },
            region_size_bucket=str(aggregation["regions"]["size_bucket"]),
            effort_cut_points={
                name: {"medium_from": float(v["medium_from"]), "high_from": float(v["high_from"])}
                for name, v in protocol["architecture"]["effort_levels"].items()
            },
        )

    def search(self, seconds, sizes) -> np.ndarray:
        tau = np.array([self.search_time_constants[s] for s in sizes], float)
        return 1.0 - np.exp(-np.asarray(seconds, float) / tau)

    def box(self, seconds, sizes) -> np.ndarray:
        tau = np.array([self.box_time_constants[s] for s in sizes], float)
        return 1.0 - np.exp(-np.asarray(seconds, float) / tau)


@dataclass
class ImageInputs:
    """Calibrated head outputs of one image (after the Duplicate Rule).

    boxes       p_delete, p_duplicate_given_delete, p_resize_given_keep, p_relabel_given_keep,
                size_bucket, pred_id
    candidates  pred_id, p_missing, size_bucket (kept candidates)
    merged      pred_id, expected_objects (B2 regions merged into a candidate, already scaled)
    regions     region_key, expected_objects, area_fraction (kept regions, already scaled)
    region_share  calibrated B2 count of the image (the B2 part of E[ADD])
    """

    boxes: pd.DataFrame
    candidates: pd.DataFrame
    merged: pd.DataFrame
    regions: pd.DataFrame
    region_share: float


def expected_counts(inputs: ImageInputs) -> dict:
    boxes = inputs.boxes
    p_delete = boxes["p_delete"].to_numpy(float)
    keep = 1.0 - p_delete
    add_b1 = float(inputs.candidates["p_missing"].sum())
    add = add_b1 + float(inputs.region_share)
    delete = float(p_delete.sum())
    return {
        "prelabel_count": float(len(boxes)),
        "expected_add_b1": add_b1,
        "expected_add_region_share": float(inputs.region_share),
        "expected_add": add,
        "expected_delete": delete,
        "expected_duplicate": float(
            (p_delete * boxes["p_duplicate_given_delete"].to_numpy(float)).sum()
        ),
        "expected_resize": float((keep * boxes["p_resize_given_keep"].to_numpy(float)).sum()),
        "expected_relabel": float((keep * boxes["p_relabel_given_keep"].to_numpy(float)).sum()),
        "expected_ground_truth": float(len(boxes)) - delete + add,
    }


def box_fix_costs(boxes: pd.DataFrame, constants: FormulaConstants) -> np.ndarray:
    p_delete = boxes["p_delete"].to_numpy(float)
    return p_delete * constants.delete + (1.0 - p_delete) * (
        boxes["p_resize_given_keep"].to_numpy(float) * constants.resize
        + boxes["p_relabel_given_keep"].to_numpy(float) * constants.relabel
    )


def box_error_objects(boxes: pd.DataFrame) -> np.ndarray:
    p_delete = boxes["p_delete"].to_numpy(float)
    return p_delete + (1.0 - p_delete) * (
        1.0
        - (1.0 - boxes["p_resize_given_keep"].to_numpy(float))
        * (1.0 - boxes["p_relabel_given_keep"].to_numpy(float))
    )


def correction_cost(inputs: ImageInputs, constants: FormulaConstants) -> dict:
    counts = expected_counts(inputs)
    prelabel_cost = float(box_fix_costs(inputs.boxes, constants).sum())
    cost = prelabel_cost + constants.create * counts["expected_add"]
    # what the cost would be if duplicates were charged on top of their delete (must differ
    # from the API value whenever E[DUPLICATE] > 0: shows the API does not double-count)
    double_counted = cost + constants.delete * counts["expected_duplicate"]
    return {
        "expected_prelabel_cost": prelabel_cost,
        "correction_cost": cost,
        "correction_cost_if_duplicate_double_counted": double_counted,
    }


def effort(cost: float, ground_truth: float, constants: FormulaConstants) -> dict:
    ratio = cost / (constants.create * max(ground_truth, 1.0))
    score = min(1.0, max(0.0, ratio))
    levels = {}
    for name, cuts in constants.effort_cut_points.items():
        levels[name] = (
            "high"
            if score >= cuts["high_from"]
            else ("medium" if score >= cuts["medium_from"] else "low")
        )
    return {"correction_ratio": ratio, "effort_score": score, "levels": levels}


def _entries(inputs: ImageInputs, constants: FormulaConstants) -> pd.DataFrame:
    """Expected error entries: one per pre-label, candidate, merged region part, kept region
    and the unlocated rest of the B2 count."""
    boxes, candidates = inputs.boxes, inputs.candidates
    sizes = dict(zip(candidates["pred_id"].astype(int), candidates["size_bucket"], strict=True))
    located = float(
        inputs.regions["expected_objects"].sum() + inputs.merged["expected_objects"].sum()
    )
    unlocated = max(0.0, float(inputs.region_share) - located)
    rows = [
        pd.DataFrame(
            {
                "kind": "prelabel",
                "key": boxes["pred_id"].astype(int).to_numpy(),
                "fix_cost": box_fix_costs(boxes, constants),
                "objects": box_error_objects(boxes),
                "size": boxes["size_bucket"].to_numpy(object),
                "area": np.nan,
            }
        ),
        pd.DataFrame(
            {
                "kind": "candidate",
                "key": candidates["pred_id"].astype(int).to_numpy(),
                "fix_cost": constants.create * candidates["p_missing"].to_numpy(float),
                "objects": candidates["p_missing"].to_numpy(float),
                "size": candidates["size_bucket"].to_numpy(object),
                "area": np.nan,
            }
        ),
        pd.DataFrame(
            {
                "kind": "candidate",
                "key": inputs.merged["pred_id"].astype(int).to_numpy(),
                "fix_cost": constants.create * inputs.merged["expected_objects"].to_numpy(float),
                "objects": inputs.merged["expected_objects"].to_numpy(float),
                "size": [sizes[int(k)] for k in inputs.merged["pred_id"]],
                "area": np.nan,
            }
        ),
        pd.DataFrame(
            {
                "kind": "region",
                "key": inputs.regions["region_key"].astype(int).to_numpy(),
                "fix_cost": constants.create * inputs.regions["expected_objects"].to_numpy(float),
                "objects": inputs.regions["expected_objects"].to_numpy(float),
                "size": constants.region_size_bucket,
                "area": inputs.regions["area_fraction"].to_numpy(float),
            }
        ),
    ]
    if unlocated > 0:
        rows.append(
            pd.DataFrame(
                {
                    "kind": ["unlocated"],
                    "key": [-1],
                    "fix_cost": [constants.create * unlocated],
                    "objects": [unlocated],
                    "size": [constants.region_size_bucket],
                    "area": [1.0],
                }
            )
        )
    return pd.concat([r for r in rows if len(r)], ignore_index=True)


def _review_detection(entries, constants, glance, flagged=None, verify=None) -> np.ndarray:
    sizes = entries["size"].to_numpy(object)
    is_box = entries["kind"].to_numpy() == "prelabel"
    base = np.where(
        is_box,
        constants.box(np.full(len(entries), constants.quick_check), sizes),
        constants.search(np.full(len(entries), glance), sizes),
    )
    if flagged is None:
        return base
    count = len(entries)
    flagged_box = constants.box(np.full(count, constants.quick_check + verify), sizes)
    flagged_candidate = 1.0 - (1.0 - base) * (1.0 - constants.box(np.full(count, verify), sizes))
    area = entries["area"].fillna(1.0).to_numpy(float)
    flagged_region = constants.search(glance + constants.region_check / area, sizes)
    kind = entries["kind"].to_numpy()
    detection = np.select(
        [is_box, kind == "candidate"], [flagged_box, flagged_candidate], flagged_region
    )
    return np.where(flagged, detection, base)


def targeted_flags(entries: pd.DataFrame, constants: FormulaConstants) -> pd.DataFrame:
    """Items whose expected benefit p c (lambda - 1)(d_flag - d_unflag) - check is positive;
    one decision per item (a candidate and its merged region parts are one item)."""
    glance, verify = constants.targeted_glance, constants.targeted_verify
    unflagged = _review_detection(entries, constants, glance)
    flagged = _review_detection(entries, constants, glance, np.ones(len(entries), bool), verify)
    gain = (
        entries["fix_cost"].to_numpy(float)
        * (constants.penalty_factor - 1.0)
        * (flagged - unflagged)
    )
    frame = entries[["kind", "key"]].assign(gain=gain)
    frame = frame[frame["kind"] != "unlocated"]
    frame = frame.groupby(["kind", "key"], as_index=False)["gain"].sum()
    frame["check_seconds"] = np.where(frame["kind"] == "region", constants.region_check, verify)
    frame["benefit"] = frame["gain"] - frame["check_seconds"]
    return frame[frame["benefit"] > 0].reset_index(drop=True)


def _workflow(search, verification, fix_cost, objects, detection, penalty) -> dict:
    correction = float((fix_cost * detection).sum())
    residual_cost = float((fix_cost * (1.0 - detection)).sum())
    workload = float(search) + float(verification) + correction
    return {
        "search_seconds": float(search),
        "verification_seconds": float(verification),
        "correction_seconds": correction,
        "annotation_workload": workload,
        "residual_errors": float((objects * (1.0 - detection)).sum()),
        "residual_cost": residual_cost,
        "decision_objective": workload + penalty * residual_cost,
    }


def workflows(inputs: ImageInputs, constants: FormulaConstants) -> dict:
    """search / verification / correction / workload / residual / J of the 4 workflows."""
    entries = _entries(inputs, constants)
    count = float(len(inputs.boxes))
    fix_cost = entries["fix_cost"].to_numpy(float)
    objects = entries["objects"].to_numpy(float)
    sizes = entries["size"].to_numpy(object)
    is_box = entries["kind"].to_numpy() == "prelabel"
    penalty = constants.penalty_factor
    result = {
        "quick_review": _workflow(
            constants.quick_review_glance,
            constants.quick_check * count,
            fix_cost,
            objects,
            _review_detection(entries, constants, constants.quick_review_glance),
            penalty,
        ),
        "full_review": _workflow(
            constants.full_review_scan,
            constants.full_review_verify * count,
            fix_cost,
            objects,
            np.where(
                is_box,
                constants.box(np.full(len(entries), constants.full_review_verify), sizes),
                constants.search(np.full(len(entries), constants.full_review_scan), sizes),
            ),
            penalty,
        ),
    }
    flags = targeted_flags(entries, constants)
    keys = set(zip(flags["kind"], flags["key"], strict=True))
    flagged = np.array(
        [(k, int(v)) in keys for k, v in zip(entries["kind"], entries["key"], strict=True)]
    )
    region_checks = float(flags.loc[flags["kind"] == "region", "check_seconds"].sum())
    box_checks = float(flags.loc[flags["kind"] != "region", "check_seconds"].sum())
    result["targeted_model"] = _workflow(
        constants.targeted_glance + region_checks,
        constants.targeted_setup + constants.quick_check * count + box_checks,
        fix_cost,
        objects,
        _review_detection(
            entries, constants, constants.targeted_glance, flagged, constants.targeted_verify
        ),
        penalty,
    )
    # manual: every expected object drawn from scratch (kept pre-labels at their size, B1 mass
    # at the candidate size, the whole B2 count at the region size bucket)
    size_counts = dict.fromkeys(SIZE_BUCKETS, 0.0)
    keep = 1.0 - inputs.boxes["p_delete"].to_numpy(float)
    for size, value in zip(inputs.boxes["size_bucket"], keep, strict=True):
        size_counts[size] += float(value)
    for size, value in zip(
        inputs.candidates["size_bucket"], inputs.candidates["p_missing"], strict=True
    ):
        size_counts[size] += float(value)
    size_counts[constants.region_size_bucket] += float(inputs.region_share)
    detection = dict(
        zip(
            SIZE_BUCKETS,
            constants.search(np.full(3, constants.manual_scan), list(SIZE_BUCKETS)),
            strict=True,
        )
    )
    found = sum(size_counts[s] * detection[s] for s in SIZE_BUCKETS)
    missed = sum(size_counts[s] * (1.0 - detection[s]) for s in SIZE_BUCKETS)
    workload = constants.manual_scan + constants.create * found
    result["manual"] = {
        "search_seconds": constants.manual_scan,
        "verification_seconds": 0.0,
        "correction_seconds": constants.create * found,
        "annotation_workload": workload,
        "residual_errors": missed,
        "residual_cost": constants.create * missed,
        "decision_objective": workload + penalty * constants.create * missed,
    }
    return {
        "workflows": result,
        "targeted_flags": [(k, int(v)) for k, v in sorted(keys)],
    }


def decision(workflow_values: dict) -> dict:
    """argmin J in the fixed order (first minimum wins), saving against Manual."""
    objectives = [workflow_values[w]["decision_objective"] for w in WORKFLOW_ORDER]
    chosen = WORKFLOW_ORDER[int(np.argmin(objectives))]
    manual = workflow_values["manual"]["annotation_workload"]
    chosen_workload = workflow_values[chosen]["annotation_workload"]
    return {
        "workflow": chosen,
        "ai_assisted_workload": chosen_workload,
        "manual_workload": manual,
        "saving": manual - chosen_workload,
        "saving_rate": (manual - chosen_workload) / manual if manual > 0 else float("nan"),
        "residual_errors": workflow_values[chosen]["residual_errors"],
        "residual_cost": workflow_values[chosen]["residual_cost"],
        "decision_objective": workflow_values[chosen]["decision_objective"],
    }


def recompute(inputs: ImageInputs, constants: FormulaConstants) -> dict:
    counts = expected_counts(inputs)
    cost = correction_cost(inputs, constants)
    effort_values = effort(cost["correction_cost"], counts["expected_ground_truth"], constants)
    workflow_values = workflows(inputs, constants)
    return {
        "counts": counts,
        "cost": cost,
        "effort": effort_values,
        **workflow_values,
        "decision": decision(workflow_values["workflows"]),
    }
