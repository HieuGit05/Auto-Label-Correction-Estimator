"""P1 diagnostics on estimator_train / estimator_val only (calibration and final_test are never
summarised here, so no method choice can depend on them).

Sections: detection protocol, error distribution (error objects vs correction actions),
localization by size, candidate coverage before / after filtering, workflow and oracle
diagnostics (route shares are descriptive, not a target).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from alce.object_errors.object_targets import (
    DELETE_BACKGROUND,
    DELETE_DUPLICATE,
    DELETE_OVERLAPS_GROUND_TRUTH,
    MISSING_GROUPS,
    SIZE_LARGE,
    SIZE_MEDIUM,
    SIZE_SMALL,
)
from alce.object_errors.workflow_cost import (
    QUANTITIES,
    WORKFLOW_FULL_REVIEW,
    WORKFLOW_MANUAL,
    WORKFLOW_QUICK_REVIEW,
    WORKFLOW_TARGETED,
    WorkflowParameters,
    choose_workflow,
    confidence_flags,
    error_entries,
    evaluate_workflows,
    oracle_flags,
)

DIAGNOSTIC_SPLITS = ("estimator_train", "estimator_val")
SIZE_ORDER = (SIZE_SMALL, SIZE_MEDIUM, SIZE_LARGE)
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)


def require_diagnostic_split(split_name: str) -> None:
    if split_name not in DIAGNOSTIC_SPLITS:
        raise ValueError(
            f"diagnostics read only {DIAGNOSTIC_SPLITS}; '{split_name}' is reserved for "
            "calibration / final evaluation"
        )


def _quantiles(values) -> dict:
    values = pd.Series(values, dtype=float).dropna()
    if values.empty:
        return {}
    return {f"q{round(q * 100):02d}": round(float(values.quantile(q)), 4) for q in QUANTILES}


def _rate(mask) -> float:
    mask = pd.Series(mask)
    return round(float(mask.mean()), 4) if len(mask) else float("nan")


def detection_protocol(summary: pd.DataFrame) -> dict:
    ground_truth = summary["ground_truth_count"].sum()
    prelabels = summary["prelabel_count"].sum()
    true_positives = summary["quality_true_positive_count"].sum()
    return {
        "protocol_note": "micro over all boxes, pre-labels conf >= 0.25; class-aware IoU >= 0.5 "
        "for recall/precision; operation matching class-agnostic IoU >= 0.2 for ADD. "
        "Ultralytics R (macro over classes, own operating point) is not comparable.",
        "recall_class_aware_iou_050": round(float(true_positives / ground_truth), 4),
        "precision_class_aware_iou_050": round(float(true_positives / max(prelabels, 1)), 4),
        "missed_share_operation_matching": round(
            float(summary["add_count"].sum() / ground_truth), 4
        ),
    }


def error_distribution(tables: dict[str, pd.DataFrame]) -> dict:
    prelabels, missing = tables["prelabel_errors"], tables["missing_objects"]
    summary = tables["image_summary"]
    ground_truth = int(summary["ground_truth_count"].sum())
    deletes = prelabels[prelabels["needs_delete"]]
    matched = prelabels[prelabels["is_matched"]]
    resize_only = int((matched["needs_resize"] & ~matched["needs_relabel"]).sum())
    relabel_only = int((~matched["needs_resize"] & matched["needs_relabel"]).sum())
    both = int((matched["needs_resize"] & matched["needs_relabel"]).sum())
    error_objects = len(deletes) + resize_only + relabel_only + both + len(missing)
    actions = {
        "delete": len(deletes),
        "resize": int(matched["needs_resize"].sum()),
        "relabel": int(matched["needs_relabel"].sum()),
        "add": len(missing),
    }
    actions["total"] = sum(actions.values())
    return {
        "images": len(summary),
        "prelabels": len(prelabels),
        "ground_truth_objects": ground_truth,
        "error_objects": {
            "total": error_objects,
            "delete": {
                "total": len(deletes),
                DELETE_DUPLICATE: int((deletes["delete_reason"] == DELETE_DUPLICATE).sum()),
                "duplicate_by_kind": deletes["duplicate_kind"].dropna().value_counts().to_dict(),
                DELETE_OVERLAPS_GROUND_TRUTH: int(
                    (deletes["delete_reason"] == DELETE_OVERLAPS_GROUND_TRUTH).sum()
                ),
                DELETE_BACKGROUND: int((deletes["delete_reason"] == DELETE_BACKGROUND).sum()),
            },
            "resize_only": resize_only,
            "relabel_only": relabel_only,
            "resize_and_relabel": both,
            "missing": len(missing),
            "share_of_prelabels_with_error": round(
                (len(deletes) + resize_only + relabel_only + both) / max(len(prelabels), 1), 4
            ),
            "missing_share_of_ground_truth": round(len(missing) / max(ground_truth, 1), 4),
        },
        "correction_actions": actions,
        "actions_per_error_object": round(actions["total"] / max(error_objects, 1), 4),
        "per_image": {
            "error_objects": _quantiles(summary["error_object_count"]),
            "correction_actions": _quantiles(summary["correction_action_count"]),
            "missing": _quantiles(summary["add_count"]),
            "prediction_quality_score": _quantiles(summary["prediction_quality_score"]),
            "share_with_no_error_object": _rate(summary["error_object_count"] == 0),
            "share_with_at_most_one_error_object": _rate(summary["error_object_count"] <= 1),
        },
    }


def errors_by_group(tables: dict[str, pd.DataFrame], class_names) -> pd.DataFrame:
    """Error objects per GT-side size bucket and class (delete uses the predicted box)."""
    prelabels, missing = tables["prelabel_errors"], tables["missing_objects"]
    rows = []
    for size in SIZE_ORDER:
        for class_id, class_name in enumerate(class_names):
            matched = prelabels[
                prelabels["is_matched"]
                & (prelabels["gt_size_bucket"] == size)
                & (prelabels["gt_class_id"] == class_id)
            ]
            deletes = prelabels[
                prelabels["needs_delete"]
                & (prelabels["size_bucket"] == size)
                & (prelabels["class_id"] == class_id)
            ]
            missed = missing[(missing["size_bucket"] == size) & (missing["class_id"] == class_id)]
            ground_truth = len(matched) + len(missed)
            if ground_truth == 0 and deletes.empty:
                continue
            rows.append(
                {
                    "size_bucket": size,
                    "class_name": class_name,
                    "ground_truth_objects": ground_truth,
                    "missed": len(missed),
                    "missed_rate": round(len(missed) / max(ground_truth, 1), 4),
                    "matched": len(matched),
                    "resize_tolerance_rate": _rate(matched["needs_resize"]),
                    "resize_iou_085_rate": _rate(matched["needs_resize_iou_085"]),
                    "relabel_rate": _rate(matched["needs_relabel"]),
                    "false_boxes": len(deletes),
                }
            )
    return pd.DataFrame(rows)


def localization(tables: dict[str, pd.DataFrame]) -> dict:
    prelabels, summary = tables["prelabel_errors"], tables["image_summary"]
    matched = prelabels[prelabels["is_matched"]].join(
        summary.set_index("image_id")["time_of_day"], on="image_id"
    )
    by_size = {}
    for size in SIZE_ORDER:
        rows = matched[matched["gt_size_bucket"] == size]
        by_size[size] = {
            "matched_pairs": len(rows),
            "iou": _quantiles(rows["iou"]),
            "normalized_boundary_deviation": _quantiles(rows["normalized_boundary_deviation"]),
            "largest_edge_offset_pixels": _quantiles(rows["largest_edge_offset_pixels"]),
            "resize_rate_size_aware_tolerance": _rate(rows["needs_resize"]),
            "resize_rate_iou_below_050": _rate(rows["needs_resize_iou_050"]),
            "resize_rate_iou_below_070": _rate(rows["needs_resize_iou_070"]),
            "resize_rate_iou_below_085": _rate(rows["needs_resize_iou_085"]),
        }
    by_time = {
        str(name): {
            "matched_pairs": len(rows),
            "resize_rate_size_aware_tolerance": _rate(rows["needs_resize"]),
            "resize_rate_iou_below_085": _rate(rows["needs_resize_iou_085"]),
            "median_iou": round(float(rows["iou"].median()), 4),
        }
        for name, rows in matched.groupby("time_of_day")
    }
    return {
        "note": "Whether deviations are detector error or GT annotation noise cannot be told "
        "apart without repeated annotations; rules are reported side by side.",
        "by_size": by_size,
        "by_time_of_day": by_time,
        "overall_resize_rate_size_aware_tolerance": _rate(matched["needs_resize"]),
        "overall_resize_rate_iou_below_085": _rate(matched["needs_resize_iou_085"]),
    }


def candidate_coverage(tables: dict[str, pd.DataFrame], class_names) -> dict:
    missing, candidates = tables["missing_objects"], tables["candidates"]
    summary = tables["image_summary"]
    missing = missing.join(summary.set_index("image_id")["time_of_day"], on="image_id")

    def coverage(rows: pd.DataFrame) -> dict:
        raw = rows["raw_candidate_reaches_assignment_iou"]
        kept = rows["kept_candidate_reaches_assignment_iou"]
        values = {
            "missing_objects": len(rows),
            "before_filter_candidate_iou_050": _rate(raw),
            "after_filter_candidate_iou_050": _rate(kept),
            "lost_by_filter": _rate(raw & ~kept),
            "before_filter_candidate_iou_030": _rate(rows["best_raw_candidate_iou"] >= 0.3),
            "after_filter_candidate_iou_030_upper_bound": _rate(
                rows["best_kept_candidate_iou"] >= 0.3
            ),
            "before_filter_no_candidate_iou_010": _rate(rows["best_raw_candidate_iou"] < 0.1),
        }
        for group in MISSING_GROUPS:
            values[f"group_{group}"] = _rate(rows["missing_group"] == group)
        return values

    kept = candidates[candidates["is_kept"]]
    bins = pd.cut(kept["confidence"], [0.05, 0.1, 0.15, 0.2, 0.25], right=False)
    positive_by_confidence = {
        str(interval): {
            "kept_candidates": len(rows),
            "positive_rate": _rate(rows["is_missing_object"]),
        }
        for interval, rows in kept.groupby(bins, observed=False)
    }
    return {
        "overall": coverage(missing),
        "by_size": {size: coverage(missing[missing["size_bucket"] == size]) for size in SIZE_ORDER},
        "by_class": {
            class_names[class_id]: coverage(rows) for class_id, rows in missing.groupby("class_id")
        },
        "by_time_of_day": {
            str(name): coverage(rows) for name, rows in missing.groupby("time_of_day")
        },
        "candidate_filter": {
            "raw_candidates": len(candidates),
            "filter_status": candidates["filter_status"].value_counts().to_dict(),
            "kept_candidate_status": kept["candidate_status"].value_counts().to_dict(),
            "kept_positive_rate": _rate(kept["is_missing_object"]),
            "positive_rate_by_confidence": positive_by_confidence,
        },
        "region_estimator_target_share": _rate(missing["is_region_estimator_target"]),
    }


# --- workflow ----------------------------------------------------------------------------------
# Every workflow runs at its own search effort, tuned on estimator_train to minimise its own
# mean J; estimator_val only reports.

TARGETED_ORACLE = f"{WORKFLOW_TARGETED}_oracle"
TARGETED_CONFIDENCE = f"{WORKFLOW_TARGETED}_confidence"
REPORTED_WORKFLOWS = (
    WORKFLOW_QUICK_REVIEW,
    TARGETED_ORACLE,
    TARGETED_CONFIDENCE,
    WORKFLOW_FULL_REVIEW,
    WORKFLOW_MANUAL,
)
# policies a deployed system could run without GT (targeted_oracle needs GT flags)
FEASIBLE_CONSTANT_POLICIES = (
    WORKFLOW_QUICK_REVIEW,
    TARGETED_CONFIDENCE,
    WORKFLOW_FULL_REVIEW,
    WORKFLOW_MANUAL,
)


@dataclass(frozen=True)
class WorkflowEfforts:
    """Search / check time each workflow chooses for itself (seconds)."""

    quick_review_glance: float
    targeted_oracle_glance: float
    targeted_oracle_verify: float
    targeted_confidence_glance: float
    targeted_confidence_verify: float
    full_review_scan: float
    full_review_verify: float
    manual_scan: float

    @classmethod
    def from_parameters(cls, parameters: WorkflowParameters) -> WorkflowEfforts:
        return cls(
            quick_review_glance=parameters.glance_seconds,
            targeted_oracle_glance=parameters.glance_seconds,
            targeted_oracle_verify=parameters.verify_seconds,
            targeted_confidence_glance=parameters.glance_seconds,
            targeted_confidence_verify=parameters.verify_seconds,
            full_review_scan=parameters.full_scan_seconds,
            full_review_verify=parameters.verify_seconds,
            manual_scan=parameters.full_scan_seconds,
        )


def ground_truth_size_counts(
    ground_truth: pd.DataFrame, small_maximum_area: float, medium_maximum_area: float
) -> pd.DataFrame:
    area = (ground_truth["x2"] - ground_truth["x1"]) * (ground_truth["y2"] - ground_truth["y1"])
    size = np.select(
        [area < small_maximum_area, area < medium_maximum_area],
        [SIZE_SMALL, SIZE_MEDIUM],
        SIZE_LARGE,
    )
    counts = pd.crosstab(ground_truth["image_id"].to_numpy(), size)
    return counts.reindex(columns=list(SIZE_ORDER), fill_value=0)


def _columns(evaluation: pd.DataFrame, workflow: str) -> pd.DataFrame:
    return evaluation[[c for c in evaluation.columns if c.startswith(f"{workflow}__")]]


def evaluate_split(
    tables,
    size_counts,
    parameters: WorkflowParameters,
    efforts: WorkflowEfforts | None = None,
    confidence_thresholds: tuple[float, float] | None = None,
    entries: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Every reported workflow at its own effort (efforts None: all at `parameters`)."""
    efforts = efforts or WorkflowEfforts.from_parameters(parameters)
    if entries is None:
        entries = error_entries(tables["prelabel_errors"], tables["missing_objects"], parameters)
    summary = tables["image_summary"]

    def run(workflow_parameters, fixed, flag_sets) -> pd.DataFrame:
        return evaluate_workflows(
            summary, entries, size_counts, workflow_parameters, flag_sets, fixed
        )

    quick = replace(parameters, glance_seconds=efforts.quick_review_glance)
    base_frame = run(quick, (WORKFLOW_QUICK_REVIEW,), {})
    parts = [base_frame]
    full = replace(
        parameters,
        full_scan_seconds=efforts.full_review_scan,
        verify_seconds=efforts.full_review_verify,
    )
    parts.append(_columns(run(full, (WORKFLOW_FULL_REVIEW,), {}), WORKFLOW_FULL_REVIEW))
    manual = replace(parameters, full_scan_seconds=efforts.manual_scan)
    parts.append(_columns(run(manual, (WORKFLOW_MANUAL,), {}), WORKFLOW_MANUAL))
    oracle = replace(
        parameters,
        glance_seconds=efforts.targeted_oracle_glance,
        verify_seconds=efforts.targeted_oracle_verify,
    )
    parts.append(
        _columns(run(oracle, (), {"oracle": oracle_flags(entries, oracle)}), TARGETED_ORACLE)
    )
    if confidence_thresholds is not None:
        confidence = replace(
            parameters,
            glance_seconds=efforts.targeted_confidence_glance,
            verify_seconds=efforts.targeted_confidence_verify,
        )
        flags = confidence_flags(
            tables["prelabel_errors"], tables["candidates"], *confidence_thresholds, confidence
        )
        parts.append(_columns(run(confidence, (), {"confidence": flags}), TARGETED_CONFIDENCE))
    return pd.concat(parts, axis=1)


def _mean_objective(evaluation: pd.DataFrame, workflow: str) -> float:
    return float(evaluation[f"{workflow}__decision_objective"].mean())


def tune_efforts(
    tables,
    size_counts,
    parameters: WorkflowParameters,
    tuning: dict,
    confidence_grid: dict | None,
    fixed_thresholds: tuple[float, float] | None = None,
) -> tuple[WorkflowEfforts, tuple[float, float], dict]:
    """Each workflow's own effort with the lowest mean J on the given (training) split.
    Targeted with confidence flags: thresholds at the base glance / verify, then its glance
    and verify (only those when thresholds are fixed)."""
    entries = error_entries(tables["prelabel_errors"], tables["missing_objects"], parameters)
    summary = tables["image_summary"]
    glance_grid = [float(v) for v in tuning["glance_grid"]]
    scan_grid = [float(v) for v in tuning["full_scan_grid"]]
    verify_grid = [float(v) for v in tuning["verify_grid"]]
    log: dict[str, dict] = {}

    def objective(workflow_parameters, workflow, flag_sets=None, fixed=()) -> float:
        frame = evaluate_workflows(
            summary, entries, size_counts, workflow_parameters, flag_sets or {}, fixed
        )
        return _mean_objective(frame, workflow)

    def best(name, candidates: dict) -> object:
        log[name] = {str(key): round(value, 4) for key, value in candidates.items()}
        return min(candidates, key=candidates.get)

    quick_glance = best(
        WORKFLOW_QUICK_REVIEW,
        {
            glance: objective(
                replace(parameters, glance_seconds=glance),
                WORKFLOW_QUICK_REVIEW,
                fixed=(WORKFLOW_QUICK_REVIEW,),
            )
            for glance in glance_grid
        },
    )
    full_scan, full_verify = best(
        WORKFLOW_FULL_REVIEW,
        {
            (scan, verify): objective(
                replace(parameters, full_scan_seconds=scan, verify_seconds=verify),
                WORKFLOW_FULL_REVIEW,
                fixed=(WORKFLOW_FULL_REVIEW,),
            )
            for scan in scan_grid
            for verify in verify_grid
        },
    )
    manual_scan = best(
        WORKFLOW_MANUAL,
        {
            scan: objective(
                replace(parameters, full_scan_seconds=scan),
                WORKFLOW_MANUAL,
                fixed=(WORKFLOW_MANUAL,),
            )
            for scan in scan_grid
        },
    )
    oracle_candidates = {}
    for glance in glance_grid:
        for verify in verify_grid:
            oracle = replace(parameters, glance_seconds=glance, verify_seconds=verify)
            oracle_candidates[(glance, verify)] = objective(
                oracle, TARGETED_ORACLE, {"oracle": oracle_flags(entries, oracle)}
            )
    oracle_glance, oracle_verify = best(TARGETED_ORACLE, oracle_candidates)

    def confidence_objective(glance, verify, thresholds) -> float:
        confidence = replace(parameters, glance_seconds=glance, verify_seconds=verify)
        flags = confidence_flags(
            tables["prelabel_errors"], tables["candidates"], *thresholds, confidence
        )
        return objective(confidence, TARGETED_CONFIDENCE, {"confidence": flags})

    if fixed_thresholds is None:
        thresholds = best(
            f"{TARGETED_CONFIDENCE}_thresholds_at_base_glance",
            {
                (float(low), float(high)): confidence_objective(
                    parameters.glance_seconds, parameters.verify_seconds, (low, high)
                )
                for low in confidence_grid["prelabel_confidence_grid"]
                for high in confidence_grid["candidate_confidence_grid"]
            },
        )
    else:
        thresholds = fixed_thresholds
    confidence_glance, confidence_verify = best(
        f"{TARGETED_CONFIDENCE}_effort",
        {
            (glance, verify): confidence_objective(glance, verify, thresholds)
            for glance in glance_grid
            for verify in verify_grid
        },
    )
    efforts = WorkflowEfforts(
        quick_review_glance=quick_glance,
        targeted_oracle_glance=oracle_glance,
        targeted_oracle_verify=oracle_verify,
        targeted_confidence_glance=confidence_glance,
        targeted_confidence_verify=confidence_verify,
        full_review_scan=full_scan,
        full_review_verify=full_verify,
        manual_scan=manual_scan,
    )
    return efforts, thresholds, log


def workflow_means(evaluation: pd.DataFrame, workflows=REPORTED_WORKFLOWS) -> dict:
    return {
        workflow: {
            quantity: round(float(evaluation[f"{workflow}__{quantity}"].mean()), 4)
            for quantity in QUANTITIES
        }
        for workflow in workflows
        if f"{workflow}__decision_objective" in evaluation
    }


def oracle_summary(evaluation: pd.DataFrame, include_full_review: bool = True) -> dict:
    """Per-image best of quick_review / targeted (oracle flags) / full_review / manual."""
    choice = choose_workflow(evaluation, "oracle", include_full_review)
    column_of = {
        WORKFLOW_QUICK_REVIEW: WORKFLOW_QUICK_REVIEW,
        WORKFLOW_TARGETED: TARGETED_ORACLE,
        WORKFLOW_FULL_REVIEW: WORKFLOW_FULL_REVIEW,
        WORKFLOW_MANUAL: WORKFLOW_MANUAL,
    }
    routes = [r for r in column_of if include_full_review or r != WORKFLOW_FULL_REVIEW]
    values = {}
    for quantity in ("annotation_workload", "residual_errors", "decision_objective"):
        picked = np.select(
            [choice == route for route in routes],
            [evaluation[f"{column_of[route]}__{quantity}"] for route in routes],
        )
        values[f"mean_{quantity}"] = round(float(np.mean(picked)), 4)
    return {
        "routes_considered": routes,
        "route_share_descriptive_only": {route: _rate(choice == route) for route in routes},
        **values,
    }


def constant_policies(evaluation: pd.DataFrame) -> dict:
    return {
        name: round(_mean_objective(evaluation, name), 4)
        for name in REPORTED_WORKFLOWS
        if f"{name}__decision_objective" in evaluation
    }


def best_feasible_constant(constants: dict) -> tuple[str, float]:
    feasible = {name: constants[name] for name in FEASIBLE_CONSTANT_POLICIES if name in constants}
    name = min(feasible, key=feasible.get)
    return name, feasible[name]


def policy_report(evaluation: pd.DataFrame) -> dict:
    constants = constant_policies(evaluation)
    best_name, best_value = best_feasible_constant(constants)
    oracle = oracle_summary(evaluation)
    oracle_without_full = oracle_summary(evaluation, include_full_review=False)
    return {
        "means": workflow_means(evaluation),
        "mean_correction_cost_seconds": round(float(evaluation["correction_cost"].mean()), 4),
        "mean_error_objects": round(float(evaluation["error_object_count"].mean()), 4),
        "mean_correction_actions": round(float(evaluation["correction_action_count"].mean()), 4),
        "constant_policy_mean_objective": constants,
        "best_feasible_constant_policy": best_name,
        "best_feasible_constant_objective": best_value,
        "oracle": oracle,
        "oracle_without_full_review": oracle_without_full,
        "best_constant_minus_oracle": round(best_value - oracle["mean_decision_objective"], 4),
    }


# --- equal residual risk ----------------------------------------------------------------------


def pareto_front(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Non-dominated (residual, workload) points, residual ascending, workload descending."""
    front = []
    for residual, workload in sorted(points):
        if not front or workload < front[-1][1]:
            front.append((residual, workload))
    return front


def workload_at_residual(front: list[tuple[float, float]], level: float) -> float | None:
    """Lowest workload reaching residual <= level, linear between front points; None when the
    workflow never gets that low."""
    if not front or level < front[0][0]:
        return None
    for (residual_low, workload_low), (residual_high, workload_high) in zip(
        front, front[1:], strict=False
    ):
        if residual_low <= level <= residual_high:
            share = (level - residual_low) / (residual_high - residual_low)
            return workload_low + share * (workload_high - workload_low)
    return front[-1][1]


def effort_sweep(
    tables, size_counts, parameters: WorkflowParameters, tuning: dict, confidence_grid: dict
) -> dict[str, list[tuple[float, float]]]:
    """(mean residual errors, mean workload) per effort setting of every workflow family."""
    entries = error_entries(tables["prelabel_errors"], tables["missing_objects"], parameters)
    summary = tables["image_summary"]
    glance_grid = [float(v) for v in tuning["glance_grid"]]
    scan_grid = [float(v) for v in tuning["full_scan_grid"]]
    verify_grid = [float(v) for v in tuning["verify_grid"]]
    points: dict[str, list[tuple[float, float]]] = {name: [] for name in REPORTED_WORKFLOWS}

    def add(workflow, frame) -> None:
        points[workflow].append(
            (
                float(frame[f"{workflow}__residual_errors"].mean()),
                float(frame[f"{workflow}__annotation_workload"].mean()),
            )
        )

    def run(workflow_parameters, fixed, flag_sets=None) -> pd.DataFrame:
        return evaluate_workflows(
            summary, entries, size_counts, workflow_parameters, flag_sets or {}, fixed
        )

    for glance in glance_grid:
        add(
            WORKFLOW_QUICK_REVIEW,
            run(replace(parameters, glance_seconds=glance), (WORKFLOW_QUICK_REVIEW,)),
        )
        for verify in verify_grid:
            effort = replace(parameters, glance_seconds=glance, verify_seconds=verify)
            add(TARGETED_ORACLE, run(effort, (), {"oracle": oracle_flags(entries, effort)}))
            for low in confidence_grid["prelabel_confidence_grid"]:
                for high in confidence_grid["candidate_confidence_grid"]:
                    flags = confidence_flags(
                        tables["prelabel_errors"], tables["candidates"], low, high, effort
                    )
                    add(TARGETED_CONFIDENCE, run(effort, (), {"confidence": flags}))
    for scan in scan_grid:
        add(WORKFLOW_MANUAL, run(replace(parameters, full_scan_seconds=scan), (WORKFLOW_MANUAL,)))
        for verify in verify_grid:
            full = replace(parameters, full_scan_seconds=scan, verify_seconds=verify)
            add(WORKFLOW_FULL_REVIEW, run(full, (WORKFLOW_FULL_REVIEW,)))
    return points


def equal_risk_comparison(points: dict, levels) -> dict:
    report = {}
    for workflow, workflow_points in points.items():
        front = pareto_front(workflow_points)
        report[workflow] = {
            "lowest_reachable_residual_errors": round(front[0][0], 4) if front else None,
            "workload_at_residual_errors": {
                str(level): (
                    None
                    if (value := workload_at_residual(front, float(level))) is None
                    else round(value, 4)
                )
                for level in levels
            },
            "pareto_front": [(round(r, 4), round(w, 4)) for r, w in front],
        }
    return report
