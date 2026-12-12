"""P4 experiment: calibrate (cal-A), select technical settings (cal-B), lock, report (val).

Steps (approved protocol, configs/v5/aggregation.yaml):
  1. isotonic maps of the locked P3 heads fit on cal-A; ECE / count checks on cal-B and val
  2. on cal-B: region window side and the glance / verify efforts of the model-flagged targeted
     workflow, by the realized mean J of the cost-sensitive policy (default count source);
     main quality level q = realized mean residual errors of the P1 best constant policy
  3. lock everything in models/v5/locked_protocol.json
  4. on estimator_val: area-budget recall (2 / 5 / 10 / 20 %), missing-count source comparison
     (declared rule), estimation quality (PQS, Correction Effort, expected counts) overall and on
     the V4 challenge groups, decision policies against constants, oracle and V4 (same cost
     model), workload-risk curves, per-image outputs.
Workflow parameters (anchors, lambda, cost profile) are read unchanged; the constant workflows
keep the efforts tuned on estimator_train in P1 (primary comparison). P4.1 adds a fairness check:
the constant workflows re-tuned on cal-B with the same search space as the model's targeted
workflow. final_test is never read.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

from alce.configuration import load_configuration, resolve_path
from alce.object_errors import aggregation_engine as engine
from alce.object_errors import baselines as b
from alce.object_errors import decision_policy as policy
from alce.object_errors.box_rules import apply_box_rules
from alce.object_errors.commands import (
    _read_ground_truth,
    _read_manifest,
    git_commit,
    load_supervision_tables,
    v5_experiment_path,
    write_json,
)
from alce.object_errors.diagnostics import (
    TARGETED_CONFIDENCE,
    WorkflowEfforts,
    equal_risk_comparison,
    evaluate_split,
    ground_truth_size_counts,
    tune_efforts,
)
from alce.object_errors.head_calibration import (
    CAL_A,
    CAL_B,
    HeadCalibration,
    calibration_halves,
    calibration_report,
    cell_target_counts,
)
from alce.object_errors.head_scoring import aggregation_settings, load_scores
from alce.object_errors.inspection_items import unified_items
from alce.object_errors.protocol_provenance import provenance
from alce.object_errors.region_estimator import cell_items
from alce.object_errors.workflow_cost import (
    WorkflowParameters,
    confidence_flags,
    oracle_flags,
)

VALIDATION, CALIBRATION = "estimator_val", "calibration"
WORKFLOWS = ["quick_review", policy.TARGETED_MODEL, "full_review", "manual"]
GT_COUNTS = {
    "expected_delete": "delete_count",
    "expected_duplicate": "duplicate_count",
    "expected_resize": "resize_count",
    "expected_severe_resize": "severe_localization_count",
    "expected_relabel": "relabel_count",
    "expected_add": "add_count",
    "expected_ground_truth": "ground_truth_count",
    "expected_error_objects": "error_object_count",
}


def _log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


def _round(value):
    return None if value is None or not np.isfinite(value) else round(float(value), 4)


# --- inputs -----------------------------------------------------------------------------------


def p1_protocol(workflow_version: str) -> dict:
    """Efforts, confidence thresholds and best constant fixed in P1 (estimator_train tuning)."""
    report = json.loads(v5_experiment_path("p1", "diagnostics.json").read_text(encoding="utf-8"))
    if report["workflow_version"] != workflow_version:
        raise ValueError("P1 diagnostics were made with another workflow version")
    after = report["workflow"]["after_consistent_search"]
    return {
        "efforts": WorkflowEfforts(**after["efforts_tuned_on_estimator_train"]),
        "thresholds": tuple(
            float(v) for v in after["confidence_thresholds_tuned_on_estimator_train"]
        ),
        "best_constant": after[VALIDATION]["best_feasible_constant_policy"],
    }


def subset(scores: dict, image_ids) -> dict:
    keep = set(image_ids)
    region = scores["region"]
    mask = np.isin(np.asarray(region["image_id"]), list(keep))
    return {
        "prelabels": scores["prelabels"][scores["prelabels"]["image_id"].isin(keep)].reset_index(
            drop=True
        ),
        "candidates": scores["candidates"][scores["candidates"]["image_id"].isin(keep)].reset_index(
            drop=True
        ),
        "images": scores["images"][scores["images"]["image_id"].isin(keep)].reset_index(drop=True),
        "region": {
            key: (value[mask] if np.ndim(value) and len(value) == len(mask) else value)
            for key, value in region.items()
        },
    }


def subset_tables(tables: dict, image_ids) -> dict:
    keep = set(image_ids)
    return {
        name: frame[frame["image_id"].isin(keep)].reset_index(drop=True)
        for name, frame in tables.items()
    }


@dataclass
class SplitContext:
    """GT-side inputs of one evaluated image set (offline scoring only)."""

    name: str
    calibrated: dict
    tables: dict
    sizes: pd.DataFrame
    size_counts: pd.DataFrame
    critical_size_counts: pd.DataFrame
    entries: pd.DataFrame

    @property
    def summary(self) -> pd.DataFrame:
        return self.tables["image_summary"]


def critical_class_ids() -> set[int]:
    from alce.data.schema import CLASS_ID_BY_NAME

    return {CLASS_ID_BY_NAME[name] for name in load_configuration("v5/targets")["critical_classes"]}


def make_context(name, calibrated, tables, sizes, ground_truth, buckets, parameters):
    ids = tables["image_summary"]["image_id"]
    truth = ground_truth[ground_truth["image_id"].isin(set(ids))]
    small, medium = float(buckets["small_maximum_area"]), float(buckets["medium_maximum_area"])
    critical = truth[truth["class_id"].isin(critical_class_ids())]
    critical_counts = ground_truth_size_counts(critical, small, medium) if len(critical) else None
    return SplitContext(
        name,
        calibrated,
        tables,
        sizes[sizes["image_id"].isin(set(ids))].reset_index(drop=True),
        ground_truth_size_counts(truth, small, medium),
        critical_counts if critical_counts is not None else pd.DataFrame(),
        policy.ground_truth_entries(tables, parameters),
    )


# --- one configuration -------------------------------------------------------------------------


def predicted_configuration(
    calibrated: dict,
    sizes: pd.DataFrame,
    settings: dict,
    parameters: WorkflowParameters,
    p1: dict,
    side: int,
    glance: float,
    verify: float,
    source: str,
) -> dict:
    """The GT-free half of one setting: missing counts, regions, expectations, expected error
    entries, model flags and the predicted per-image frame of every workflow. Offline evaluation
    (`run_configuration`) and the P6 serving engine both call this function."""
    region_settings = settings["regions"]
    region_size = region_settings["size_bucket"]
    counts = engine.missing_count_split(calibrated, source)
    regions = engine.build_regions(calibrated, sizes, region_settings, side)
    kept, merged, unlocated, raw_mass = engine.located_missing(calibrated, regions, counts)
    targets = load_configuration("v5/targets")
    expectations = engine.image_expectations(
        calibrated,
        counts,
        parameters,
        float(targets["quality_score"]["false_positive_weight"]),
        float(targets["localization"]["severity_tolerance_iou"]),
        float(targets["localization"]["severity_minimum_iou"]),
    )
    expected = engine.expected_entries(calibrated, kept, merged, unlocated, parameters, region_size)
    predicted_sizes = engine.predicted_size_counts(
        calibrated, merged, counts["expected_add_region_share"], region_size
    )
    targeted = engine.targeted_parameters(parameters, glance, verify)
    flags = engine.model_flags(expected, targeted)
    predicted = policy.workflow_frame(
        expectations[["prelabel_count"]].reset_index(),
        expected,
        predicted_sizes,
        parameters,
        p1["efforts"],
        {"model": (targeted, flags, None)},
    ).set_index("image_id")
    return {
        "counts": counts,
        "regions": regions,
        "kept_regions": kept,
        "merged": merged,
        "unlocated": unlocated,
        "raw_region_mass": raw_mass,
        "expectations": expectations,
        "expected_entries": expected,
        "flags": flags,
        "predicted": predicted,
    }


def run_configuration(
    context: SplitContext,
    settings: dict,
    parameters: WorkflowParameters,
    p1: dict,
    side: int,
    glance: float,
    verify: float,
    source: str,
    with_baselines: bool = False,
) -> dict:
    """Predicted and realized per-image frames of every workflow for one setting."""
    prediction = predicted_configuration(
        context.calibrated, context.sizes, settings, parameters, p1, side, glance, verify, source
    )
    kept, flags = prediction["kept_regions"], prediction["flags"]
    predicted = prediction["predicted"]
    targeted = engine.targeted_parameters(parameters, glance, verify)
    flag_set, flagged_entries = policy.realized_flags(flags, kept, context.entries, targeted)
    variants = {"model": (targeted, flag_set, flagged_entries)}
    if with_baselines:
        efforts = p1["efforts"]
        confidence = replace(
            parameters,
            glance_seconds=efforts.targeted_confidence_glance,
            verify_seconds=efforts.targeted_confidence_verify,
        )
        variants["confidence"] = (
            confidence,
            confidence_flags(
                context.tables["prelabel_errors"],
                context.tables["candidates"],
                *p1["thresholds"],
                confidence,
            ),
            None,
        )
        oracle = replace(
            parameters,
            glance_seconds=efforts.targeted_oracle_glance,
            verify_seconds=efforts.targeted_oracle_verify,
        )
        variants["oracle"] = (oracle, oracle_flags(context.entries, oracle), None)
    realized = policy.workflow_frame(
        context.summary, context.entries, context.size_counts, parameters, p1["efforts"], variants
    ).set_index("image_id")
    realized = realized.reindex(predicted.index)
    manual = replace(parameters, full_scan_seconds=p1["efforts"].manual_scan)
    realized["manual__residual_critical_errors"] = policy.manual_residual_critical(
        context.critical_size_counts, manual, realized.index
    )
    return {**prediction, "realized": realized}


def mean_policy_objective(result: dict) -> float:
    routes = policy.route_cost_sensitive(result["predicted"], WORKFLOWS)
    return float(policy.picked(result["realized"], routes, "decision_objective").mean())


# --- statistics ---------------------------------------------------------------------------------


class Statistics:
    def __init__(self, resamples: int, seed: int) -> None:
        self.resamples, self.seed = resamples, seed

    def bootstrap(self, groups) -> b.GroupBootstrap:
        return b.GroupBootstrap(np.asarray(groups), self.resamples, self.seed)

    def difference(self, groups, first, second) -> dict:
        """Paired mean difference first - second with a group-bootstrap 95% CI."""
        first, second = np.asarray(first, float), np.asarray(second, float)
        return b.paired_difference(
            self.bootstrap(groups),
            lambda i: float(first[i].mean()),
            lambda i: float(second[i].mean()),
            len(first),
        )

    def estimate(self, groups, predicted, observed) -> dict:
        """MAE, RMSE, signed bias (predicted - observed), Spearman; CI for MAE and bias."""
        predicted, observed = np.asarray(predicted, float), np.asarray(observed, float)
        error = predicted - observed
        zero = np.zeros(len(error))
        mae = self.difference(groups, np.abs(error), zero)
        bias = self.difference(groups, error, zero)
        spearman = pd.Series(predicted).corr(pd.Series(observed), method="spearman")
        return {
            "images": len(error),
            "observed_mean": _round(observed.mean()),
            "predicted_mean": _round(predicted.mean()),
            "mae": mae["value"],
            "mae_ci95": mae["ci95"],
            "rmse": _round(np.sqrt((error**2).mean())),
            "bias": bias["value"],
            "bias_ci95": bias["ci95"],
            "spearman": _round(spearman),
        }


# --- the run ------------------------------------------------------------------------------------


def run_aggregation(
    skip_tuning: bool = False,
    output_name: str = "p4",
    locked_relative_path: str = "locked_protocol.json",
) -> dict:
    """P4 run. `output_name` (experiments/v5/<name>) and `locked_relative_path` (under
    models/v5) let a re-run (S5 protocol lock) write next to the P4 baseline, never over it."""
    settings = aggregation_settings()
    workflow_values = load_configuration("v5/workflow")
    parameters = WorkflowParameters.from_configuration(None, workflow_values)
    p1 = p1_protocol(workflow_values["version"])
    seed = int(settings["seed"])
    stats = Statistics(int(settings["bootstrap"]["resamples"]), int(settings["bootstrap"]["seed"]))
    buckets = load_configuration("v5/targets")["size_buckets"]
    manifest = _read_manifest()
    sizes = manifest[["image_id", "width", "height"]]
    ground_truth = _read_ground_truth()
    output = v5_experiment_path(output_name)
    output.mkdir(parents=True, exist_ok=True)

    # 1. calibration ---------------------------------------------------------------------------
    calibration_scores = load_scores(CALIBRATION)
    calibration_tables = load_supervision_tables(CALIBRATION)
    halves = calibration_halves(
        calibration_tables["image_summary"],
        float(settings["calibration_halves"]["cal_a_share"]),
        seed,
    )
    ids_a = halves.index[halves == CAL_A]
    ids_b = halves.index[halves == CAL_B]
    scores_a = subset(calibration_scores, ids_a)
    region_ids_a = np.asarray(scores_a["region"]["image_id"])
    cells_a = cell_target_counts(
        region_ids_a,
        sizes,
        calibration_tables["missing_objects"][
            calibration_tables["missing_objects"]["is_region_estimator_target"].astype(bool)
        ],
        scores_a["region"]["probabilities"].shape[1:],
    )
    calibrator = HeadCalibration.fit(
        scores_a["prelabels"],
        scores_a["candidates"],
        scores_a["images"],
        scores_a["region"],
        cells_a,
    )
    _log("calibration fitted on cal-A")
    validation_scores = load_scores(VALIDATION)
    validation_tables = load_supervision_tables(VALIDATION)
    calibrated_b = apply_box_rules(calibrator.apply(subset(calibration_scores, ids_b)), settings)
    calibrated_val = apply_box_rules(calibrator.apply(validation_scores), settings)
    bins = int(settings["calibration_halves"]["bins"])
    region_targets = {
        name: tables["missing_objects"][
            tables["missing_objects"]["is_region_estimator_target"].astype(bool)
        ]
        for name, tables in ((CALIBRATION, calibration_tables), (VALIDATION, validation_tables))
    }
    report = {
        "version": settings["version"],
        "git_commit": git_commit(),
        "protocol_note": (
            "Calibration maps fit on cal-A; technical settings selected on cal-B; estimator_val "
            "compares declared alternatives and was also used for P3 model selection, so it is "
            "not an independent test. All costs are simulated seconds from the workflow model, "
            "not measured annotation time. final_test was not read."
        ),
        "calibration_halves": {"cal_a_images": len(ids_a), "cal_b_images": len(ids_b)},
        "calibration": {
            "cal_b": calibration_report(
                calibrated_b,
                cell_target_counts(
                    np.asarray(calibrated_b["region"]["image_id"]),
                    sizes,
                    region_targets[CALIBRATION],
                    calibrated_b["region"]["probabilities"].shape[1:],
                ),
                bins,
            ),
            "estimator_val": calibration_report(
                calibrated_val,
                cell_target_counts(
                    np.asarray(calibrated_val["region"]["image_id"]),
                    sizes,
                    region_targets[VALIDATION],
                    calibrated_val["region"]["probabilities"].shape[1:],
                ),
                bins,
            ),
        },
    }
    _log("calibration report done")

    # 2. technical settings on cal-B -------------------------------------------------------------
    context_b = make_context(
        "cal_b",
        calibrated_b,
        subset_tables(calibration_tables, ids_b),
        sizes,
        ground_truth,
        buckets,
        parameters,
    )
    grid = settings["targeted_effort_grid"]
    sides = [int(v) for v in settings["regions"]["side_cells_grid"]]
    default_source = settings["missing_count"]["default_source"]
    tuning = {}
    if skip_tuning:
        side, glance, verify = sides[0], float(grid["glance"][0]), float(grid["verify"][0])
    else:
        for side_value in sides:
            for glance_value in grid["glance"]:
                for verify_value in grid["verify"]:
                    result = run_configuration(
                        context_b,
                        settings,
                        parameters,
                        p1,
                        side_value,
                        float(glance_value),
                        float(verify_value),
                        default_source,
                    )
                    tuning[(side_value, float(glance_value), float(verify_value))] = (
                        mean_policy_objective(result)
                    )
            _log(f"cal-B tuning: side {side_value} done")
        side, glance, verify = min(tuning, key=tuning.get)
    chosen_b = run_configuration(
        context_b, settings, parameters, p1, side, glance, verify, default_source, True
    )
    best_constant = p1["best_constant"]
    quality_main = float(chosen_b["realized"][f"{best_constant}__residual_errors"].mean())
    report["selection_on_cal_b"] = {
        "objective": "realized mean J of the cost-sensitive policy (default count source)",
        "grid_mean_objective": {
            f"side={k[0]} glance={k[1]} verify={k[2]}": round(v, 4) for k, v in tuning.items()
        },
        "chosen": {"region_side_cells": side, "glance_seconds": glance, "verify_seconds": verify},
        "best_constant_policy_from_p1": best_constant,
        "quality_level_main": round(quality_main, 4),
        "quality_level_note": "realized mean residual errors of the best constant on cal-B",
    }
    _log(f"chosen on cal-B: side {side}, glance {glance}, verify {verify}, q {quality_main:.3f}")

    # 3. lock ----------------------------------------------------------------------------------
    locked = {
        "version": settings["version"],
        "git_commit": git_commit(),
        "selected_heads": settings["selected_heads"],
        "calibration_maps": calibrator.to_dict(),
        "calibration_halves": {"seed": seed, "cal_a_groups_hash": _hash(sorted(ids_a))},
        "region_side_cells": side,
        "region_settings": settings["regions"],
        "targeted_glance_seconds": glance,
        "targeted_verify_seconds": verify,
        "quality_level_main": quality_main,
        "quality_levels_relative_to_main": settings["policies"]["quality_levels_relative_to_main"],
        "constant_workflow_efforts_p1": asdict(p1["efforts"]),
        "confidence_thresholds_p1": list(p1["thresholds"]),
        "best_constant_policy_p1": best_constant,
        "workflow_version": workflow_values["version"],
        "workflow_parameters": asdict(parameters),
        "provenance": provenance(settings["selected_heads"]),
    }
    locked_path = resolve_path("models") / "v5" / locked_relative_path
    locked_path.parent.mkdir(parents=True, exist_ok=True)

    # 4. estimator_val ---------------------------------------------------------------------------
    context_val = make_context(
        VALIDATION, calibrated_val, validation_tables, sizes, ground_truth, buckets, parameters
    )
    groups_val = context_val.summary.set_index("image_id")["group_id"]
    results = {
        source: run_configuration(
            context_val, settings, parameters, p1, side, glance, verify, source, True
        )
        for source in settings["missing_count"]["sources"]
    }
    _log("estimator_val configurations done")
    report["missing_count_sources"], selected_source = compare_count_sources(
        results, context_val, groups_val, stats, settings
    )
    locked["missing_count_source"] = selected_source
    write_json(locked, locked_path)
    result = results[selected_source]
    image_ids = result["predicted"].index
    groups = groups_val.reindex(image_ids).to_numpy()

    report["area_budget_recall"] = area_budget_report(
        context_val, calibrated_val, validation_scores, result, groups, stats, settings, sizes
    )
    _log("area-budget recall done")
    report["estimation"] = estimation_report(context_val, result, groups, stats)
    report["decision"], per_image_policies = decision_report(
        context_val, result, groups, stats, settings, quality_main, best_constant
    )
    _log("decision report done")
    report["lambda_sweep"] = lambda_sweep(
        context_val,
        settings,
        parameters,
        p1,
        side,
        glance,
        verify,
        selected_source,
        workflow_values["penalty_factor_grid"],
    )
    report["equal_residual_risk"] = equal_risk_report(
        context_val, result, settings, parameters, p1, workflow_values, quality_main
    )
    v4 = v4_comparison(context_val, result, groups_val, stats, settings, per_image_policies)
    report["v4_comparison"] = v4["report"]
    report["challenge_groups"] = challenge_report(
        context_val, result, groups_val, stats, settings, v4["frame"]
    )
    report["flags"] = flag_summary(result)
    report["fair_tuning"] = fair_tuning_report(
        context_b, context_val, result, groups, stats, settings, parameters, workflow_values
    )
    locked["fair_tuning_constant_efforts_cal_b"] = report["fair_tuning"]["efforts_cal_b"]
    locked["fair_tuning_confidence_thresholds_cal_b"] = report["fair_tuning"]["thresholds_cal_b"]
    write_json(locked, locked_path)
    _log("fair tuning done")
    per_image = per_image_frame(context_val, result, per_image_policies, v4["frame"])
    per_image.to_parquet(output / "per_image_estimator_val.parquet", index=False)
    per_image_frame(
        context_b,
        chosen_b,
        {
            "cost_sensitive": policy.route_cost_sensitive(chosen_b["predicted"], WORKFLOWS),
        },
        None,
    ).to_parquet(output / "per_image_cal_b.parquet", index=False)
    write_json(report, output / "aggregation_report.json")
    return report


def _project_path(relative: str):
    """A path under experiments/ given relative to the project root in the configuration."""
    parts = relative.replace("\\", "/").split("/")
    if parts[0] != "experiments":
        raise ValueError(f"expected a path under experiments/: {relative}")
    return resolve_path("experiments").joinpath(*parts[1:])


def _hash(values) -> str:
    import hashlib

    return hashlib.sha256("\n".join(map(str, values)).encode()).hexdigest()


# --- report sections ------------------------------------------------------------------------------


def compare_count_sources(results, context, groups_val, stats, settings) -> tuple[dict, str]:
    report = {"rule": settings["missing_count"], "sources": {}}
    objectives = {}
    summary = context.summary.set_index("image_id")
    for source, result in results.items():
        ids = result["predicted"].index
        groups = groups_val.reindex(ids).to_numpy()
        expectations = result["expectations"]
        observed = summary.loc[ids]
        routes = policy.route_cost_sensitive(result["predicted"], WORKFLOWS)
        objective = policy.picked(result["realized"], routes, "decision_objective")
        objectives[source] = objective
        located = (
            result["kept_regions"].groupby("image_id")["expected_objects"].sum()
            + result["merged"].groupby("image_id")["expected_objects"].sum()
        ).reindex(ids, fill_value=0.0)
        region_targets = observed[
            ["missing_contested_count", "missing_intermediate_count", "missing_no_candidate_count"]
        ].sum(axis=1)
        report["sources"][source] = {
            "count_add": stats.estimate(
                groups, expectations["expected_add"], observed["add_count"]
            ),
            "region_share_vs_region_targets": stats.estimate(
                groups, expectations["expected_add_region_share"], region_targets
            ),
            "correction_effort": stats.estimate(
                groups,
                expectations["predicted_correction_cost"],
                result["realized"]["correction_cost"],
            ),
            "pqs": stats.estimate(
                groups, expectations["predicted_pqs"], observed["prediction_quality_score"]
            ),
            "count_region_consistency": {
                "raw_region_mass_vs_count_mae": _round(
                    np.abs(result["raw_region_mass"] - expectations["expected_add_region_share"])
                    .reindex(ids)
                    .mean()
                ),
                "raw_region_mass_vs_count_spearman": _round(
                    result["raw_region_mass"]
                    .reindex(ids)
                    .corr(expectations["expected_add_region_share"], method="spearman")
                ),
                "located_share_of_region_count": _round(
                    located.sum() / max(expectations["expected_add_region_share"].sum(), 1e-12)
                ),
                "images_with_regions_scaled_down": _round(
                    (
                        result["raw_region_mass"].reindex(ids)
                        > expectations["expected_add_region_share"] + 1e-9
                    ).mean()
                ),
            },
            "cost_sensitive_mean_objective": _round(objective.mean()),
        }
    first, second = settings["missing_count"]["sources"]
    ids = results[first]["predicted"].index
    difference = stats.difference(
        groups_val.reindex(ids).to_numpy(), objectives[second], objectives[first]
    )
    report[f"J {second} - {first}"] = difference
    low, high = difference["ci95"]
    default = settings["missing_count"]["default_source"]
    if low is not None and (low > 0 or high < 0):
        selected = first if difference["difference"] > 0 else second
    else:
        selected = default
    report["selected"] = selected
    return report, selected


def area_budget_report(context, calibrated, raw_scores, result, groups, stats, settings, sizes):
    missing = context.tables["missing_objects"].reset_index(drop=True)
    summary = context.summary.set_index("image_id")
    image_sizes = sizes[sizes["image_id"].isin(set(summary.index))]
    region = calibrated["region"]
    images = pd.DataFrame({"image_id": np.asarray(region["image_id"])}).merge(
        image_sizes, on="image_id", how="left"
    )
    candidates = calibrated["candidates"]
    raw_candidates = raw_scores["candidates"]
    cell_area = (images["width"].iloc[0] / region["probabilities"].shape[2]) * (
        images["height"].iloc[0] / region["probabilities"].shape[1]
    )

    def per_area(frame, column):
        area = ((frame["x2"] - frame["x1"]) * (frame["y2"] - frame["y1"])).clip(lower=1.0)
        return frame[["image_id", "x1", "y1", "x2", "y2"]].assign(score=frame[column] / area)

    def cells(values, budget):
        keep = int(np.ceil(budget * values.shape[1] * values.shape[2]))
        frame = cell_items(values, images, keep)
        return frame.assign(score=frame["score"] / cell_area)

    unified = unified_items(candidates, result["kept_regions"], result["merged"])
    unified_frame = unified[["image_id", "x1", "y1", "x2", "y2"]].assign(
        score=unified["objects_per_area"]
    )
    regions_only = unified[unified["item_kind"] == "region"]
    methods = {
        "p3_raw_merge": lambda budget: pd.concat(
            [
                per_area(raw_candidates, "raw_p_missing"),
                cells(region["probabilities"].astype(np.float32), budget),
            ],
            ignore_index=True,
        ),
        "calibrated_cells_plus_b1": lambda budget: pd.concat(
            [per_area(candidates, "p_missing"), cells(region["cell_expected_objects"], budget)],
            ignore_index=True,
        ),
        "unified_regions": lambda budget: unified_frame,
        "b1_only": lambda budget: per_area(candidates, "p_missing"),
        "b2_regions_only": lambda budget: regions_only[["image_id", "x1", "y1", "x2", "y2"]].assign(
            score=regions_only["objects_per_area"]
        ),
    }
    subsets = {
        "all_missed": np.ones(len(missing), bool),
        "group_c_candidate": (missing["missing_group"] == "candidate").to_numpy(),
        "group_r_region_targets": missing["is_region_estimator_target"].to_numpy(bool),
        "small": (missing["size_bucket"] == "small").to_numpy(),
    }
    missing_groups = summary.loc[missing["image_id"], "group_id"].to_numpy()
    report = {"budgets": {}, "comparisons": {}}
    for budget in [float(v) for v in settings["evaluation"]["area_budgets"]]:
        hits = {
            name: b.area_budget_recall(build(budget), missing, image_sizes, budget)[
                "hit"
            ].to_numpy()
            for name, build in methods.items()
        }
        report["budgets"][str(budget)] = {
            name: {subset: _round(h[mask].mean()) for subset, mask in subsets.items()}
            for name, h in hits.items()
        }
        if budget <= 0.1:
            for first, second in (
                ("unified_regions", "p3_raw_merge"),
                ("unified_regions", "b1_only"),
            ):
                for subset in ("all_missed", "group_c_candidate", "group_r_region_targets"):
                    rows = np.flatnonzero(subsets[subset])
                    report["comparisons"][f"{budget} {first} - {second} {subset}"] = (
                        stats.difference(
                            missing_groups[rows],
                            hits[first][rows].astype(float),
                            hits[second][rows].astype(float),
                        )
                    )
    report["note"] = (
        "Hit = GT centre inside the union of inspected items, items taken in descending score "
        "while the union stays within the budget share of the image area (8 px raster). "
        "p3_raw_merge reproduces the P3 ranking (raw B1 probability and raw B2 cell probability "
        "per area); unified_regions ranks calibrated expected objects per area over candidates "
        "and merged B2 regions."
    )
    return report


def estimation_report(context, result, groups, stats) -> dict:
    expectations = result["expectations"]
    observed = context.summary.set_index("image_id").loc[expectations.index]
    report = {
        "pqs": stats.estimate(
            groups, expectations["predicted_pqs"], observed["prediction_quality_score"]
        ),
        "normalized_error": stats.estimate(
            groups, expectations["predicted_normalized_error"], observed["normalized_error"]
        ),
        "correction_effort_seconds": stats.estimate(
            groups,
            expectations["predicted_correction_cost"],
            result["realized"]["correction_cost"],
        ),
        "expected_counts": {
            name: stats.estimate(groups, expectations[name], observed[column])
            for name, column in GT_COUNTS.items()
        },
        "note": "Correction Effort = simulated seconds of CVAT operations (cost profile base_v1).",
    }
    return report


def decision_report(context, result, groups, stats, settings, quality_main, best_constant):
    predicted, realized = result["predicted"], result["realized"]
    routes = {
        "cost_sensitive": policy.route_cost_sensitive(predicted, WORKFLOWS),
        "quality_constrained_main": policy.route_quality_constrained(
            predicted, WORKFLOWS, quality_main
        ),
    }
    for factor in settings["policies"]["quality_levels_relative_to_main"]:
        routes[f"quality_constrained_q_x{factor}"] = policy.route_quality_constrained(
            predicted, WORKFLOWS, quality_main * float(factor)
        )
    constants = {
        name: np.full(len(realized), column)
        for name, column in {
            "always_quick_review": "quick_review",
            "always_targeted_confidence": TARGETED_CONFIDENCE,
            "always_targeted_model": policy.TARGETED_MODEL,
            "always_full_review": "full_review",
            "always_manual": "manual",
        }.items()
    }
    realized = realized.copy()
    realized[f"{TARGETED_CONFIDENCE}__residual_critical_errors"] = realized.get(
        f"{TARGETED_CONFIDENCE}__residual_critical_errors", np.nan
    )
    oracle_columns = ["quick_review", "targeted_oracle", "full_review", "manual"]
    oracle_choice = np.asarray(oracle_columns)[
        np.argmin(
            np.column_stack(
                [realized[f"{w}__decision_objective"].to_numpy(float) for w in oracle_columns]
            ),
            axis=1,
        )
    ]
    all_routes = {**constants, **routes, "oracle": oracle_choice}
    values = {name: policy.policy_values(realized, r) for name, r in all_routes.items()}
    report = {"policies": {}, "comparisons": {}}
    for name, frame in values.items():
        entry = {q: _round(frame[q].mean()) for q in policy.POLICY_QUANTITIES}
        r = all_routes[name]
        entry["route_share_descriptive_only"] = {w: _round((r == w).mean()) for w in np.unique(r)}
        if name.startswith("quality_constrained"):
            level = (
                quality_main
                if name.endswith("main")
                else quality_main * float(name.split("_x")[-1])
            )
            entry["quality_level"] = _round(level)
            entry["constraint_violation_rate"] = _round((frame["residual_errors"] > level).mean())
            entry["predicted_infeasible_rate"] = _round(
                (
                    np.column_stack(
                        [predicted[f"{w}__residual_errors"].to_numpy(float) for w in WORKFLOWS]
                    ).min(axis=1)
                    > level
                ).mean()
            )
        report["policies"][name] = entry
    best = f"always_{best_constant}"
    for name in ("cost_sensitive", "quality_constrained_main", "always_targeted_model"):
        for quantity in ("decision_objective", "annotation_workload", "residual_errors"):
            report["comparisons"][f"{name} - {best} {quantity}"] = stats.difference(
                groups, values[name][quantity], values[best][quantity]
            )
    report["comparisons"]["cost_sensitive - oracle decision_objective"] = stats.difference(
        groups,
        values["cost_sensitive"]["decision_objective"],
        values["oracle"]["decision_objective"],
    )
    report["best_constant_policy_p1"] = best
    report["quality_level_main"] = _round(quality_main)
    per_image = {name: all_routes[name] for name in ("cost_sensitive", "quality_constrained_main")}
    per_image["oracle"] = oracle_choice
    return report, per_image


def lambda_sweep(context, settings, parameters, p1, side, glance, verify, source, grid) -> dict:
    """Cost-sensitive policy re-run at each penalty factor (flags and routes recomputed; efforts
    fixed), realized at the same factor; the best constant at that factor for reference."""
    report = {}
    for factor in grid:
        varied = replace(parameters, penalty_factor=float(factor))
        result = run_configuration(context, settings, varied, p1, side, glance, verify, source)
        routes = policy.route_cost_sensitive(result["predicted"], WORKFLOWS)
        values = policy.policy_values(result["realized"], routes)
        constants = {
            w: float(result["realized"][f"{w}__decision_objective"].mean())
            for w in ("quick_review", "full_review", "manual")
        }
        report[str(factor)] = {
            "cost_sensitive": {q: _round(values[q].mean()) for q in policy.POLICY_QUANTITIES},
            "constant_mean_objective": {k: _round(v) for k, v in constants.items()},
            "route_share_descriptive_only": {
                w: _round((routes == w).mean()) for w in np.unique(routes)
            },
        }
    return report


def equal_risk_report(context, result, settings, parameters, p1, workflow_values, quality_main):
    """Workload at equal realized residual errors: constant workflows over their effort grids
    (P1 sweep on this split) against the quality-constrained policy over a q grid."""
    from alce.object_errors.diagnostics import effort_sweep

    points = effort_sweep(
        context.tables,
        context.size_counts,
        parameters,
        workflow_values["effort_tuning"],
        workflow_values["confidence_flag_baseline"],
    )
    predicted, realized = result["predicted"], result["realized"]
    curve = []
    for factor in (0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0):
        routes = policy.route_quality_constrained(predicted, WORKFLOWS, quality_main * factor)
        values = policy.policy_values(realized, routes)
        curve.append(
            (float(values["residual_errors"].mean()), float(values["annotation_workload"].mean()))
        )
    points["v5_quality_constrained"] = curve
    levels = workflow_values["effort_tuning"]["equal_risk_levels"]
    return {
        "note": "mean workload (simulated seconds) to reach a realized mean residual error level;"
        " None = the family never gets that low",
        "workload_at_residual": equal_risk_comparison(points, levels),
        "v5_quality_curve_residual_workload": [[_round(r), _round(w)] for r, w in curve],
    }


def v4_comparison(
    context, result, groups_val, stats, settings, per_image_policies, v4_table=None
) -> dict:
    """V4 against V5 on the same target definitions only (estimator_val by default; P5 passes
    the V4 final_test table: effort, T2, n_add, n_delete, n_relabel, route)."""
    if v4_table is None:
        v4_table = pd.read_parquet(_project_path(settings["evaluation"]["v4_predictions"]))
    v4 = v4_table.reset_index()
    v4 = v4[v4["variant_id"] == "natural"]
    expectations = result["expectations"]
    summary = context.summary.set_index("image_id")
    ids = expectations.index
    v4 = v4.set_index("image_id").reindex(ids)
    if v4["effort"].isna().any():
        raise ValueError(f"V4 predictions do not cover every {context.name} image")
    groups = groups_val.reindex(ids).to_numpy()
    observed = summary.loc[ids]
    parameters = WorkflowParameters.from_configuration()
    shared_v5 = (
        parameters.create * expectations["expected_add"]
        + parameters.delete * expectations["expected_delete"]
        + parameters.relabel * expectations["expected_relabel"]
    )
    shared_v4 = (
        parameters.create * v4["n_add"]
        + parameters.delete * v4["n_delete"]
        + parameters.relabel * v4["n_relabel"]
    )
    shared_observed = (
        parameters.create * observed["add_count"]
        + parameters.delete * observed["delete_count"]
        + parameters.relabel * observed["relabel_count"]
    )
    frame = pd.DataFrame(
        {
            "v4_t2_target": v4["T2"],
            "v4_predicted_t2": v4["effort"],
            "v4_shared_cost": shared_v4,
            "v5_shared_cost": shared_v5,
            "observed_shared_cost": shared_observed,
            "v4_route": v4["route"],
        },
        index=ids,
    )

    def pair(first, second, target) -> dict:
        return {
            "v5": stats.estimate(groups, first, target),
            "v4": stats.estimate(groups, second, target),
            "mae v5 - v4": stats.difference(
                groups, np.abs(first - target), np.abs(second - target)
            ),
        }

    report = {
        "normalized_error_on_v5_target": pair(
            expectations["predicted_normalized_error"].to_numpy(),
            v4["effort"].to_numpy(),
            observed["normalized_error"].to_numpy(float),
        ),
        "normalized_error_on_v4_t2_target": pair(
            expectations["predicted_normalized_error"].to_numpy(),
            v4["effort"].to_numpy(),
            v4["T2"].to_numpy(float),
        ),
        "shared_operation_cost": pair(
            shared_v5.to_numpy(), shared_v4.to_numpy(), shared_observed.to_numpy(float)
        ),
        "counts": {
            name: pair(
                expectations[f"expected_{name}"].to_numpy(),
                v4[v4_column].to_numpy(),
                observed[column].to_numpy(float),
            )
            for name, v4_column, column in (
                ("add", "n_add", "add_count"),
                ("delete", "n_delete", "delete_count"),
                ("relabel", "n_relabel", "relabel_count"),
            )
        },
        "definitions": (
            "V4 'effort' = D0_F3 prediction of T2 (V4 normalized error, V4 object weights); V5 "
            "predicts the same formula with uniform weights, so both are scored on both targets. "
            "Shared operation cost = 10 ADD + 1.5 DELETE + 2.5 RELABEL (base_v1), the operations "
            "both versions define with the same Hungarian matching; RESIZE is left out because "
            "V4 uses IoU < 0.85 and V5 the size-aware rule. V4 routes are costed with the V5 "
            "workflow model (AI_ASSISTED -> quick_review, MANUAL -> manual)."
        ),
    }
    realized = result["realized"]
    v4_routes = np.where(frame["v4_route"].to_numpy() == "MANUAL", "manual", "quick_review")
    v4_values = policy.policy_values(realized, v4_routes)
    v5_values = policy.policy_values(realized, per_image_policies["cost_sensitive"])
    report["decision_same_cost_model"] = {
        "v4_policy": {q: _round(v4_values[q].mean()) for q in policy.POLICY_QUANTITIES},
        "v4_route_share": {r: _round((v4_routes == r).mean()) for r in np.unique(v4_routes)},
        "v5_cost_sensitive - v4_policy decision_objective": stats.difference(
            groups, v5_values["decision_objective"], v4_values["decision_objective"]
        ),
    }
    frame["v4_policy_decision_objective"] = v4_values["decision_objective"].to_numpy()
    return {"report": report, "frame": frame}


def challenge_report(
    context, result, groups_val, stats, settings, v4_frame, membership=None, group_names=None
) -> dict:
    if membership is None:
        membership = pd.read_parquet(_project_path(settings["evaluation"]["challenge_membership"]))
    membership = membership[~membership["is_synthetic"].astype(bool)]
    expectations = result["expectations"]
    observed = context.summary.set_index("image_id").loc[expectations.index]
    report = {
        "note": "V4 natural challenge membership on estimator_val (same definitions as V4 P2); "
        "small groups have wide intervals.",
    }
    for group_name in group_names or settings["evaluation"]["challenge_groups"]:
        ids = membership.loc[membership["group"] == group_name, "image_id"]
        ids = [i for i in ids if i in expectations.index]
        if not ids:
            report[group_name] = {"images": 0}
            continue
        rows = expectations.index.get_indexer(ids)
        groups = groups_val.reindex(ids).to_numpy()
        entry = {"images": len(ids)}
        entry["pqs_v5"] = stats.estimate(
            groups,
            expectations["predicted_pqs"].to_numpy()[rows],
            observed["prediction_quality_score"].to_numpy(float)[rows],
        )
        entry["normalized_error"] = {
            "v5": stats.estimate(
                groups,
                expectations["predicted_normalized_error"].to_numpy()[rows],
                observed["normalized_error"].to_numpy(float)[rows],
            ),
            "v4_on_v5_target": stats.estimate(
                groups,
                v4_frame["v4_predicted_t2"].to_numpy()[rows],
                observed["normalized_error"].to_numpy(float)[rows],
            ),
            "v4_on_v4_t2_target": stats.estimate(
                groups,
                v4_frame["v4_predicted_t2"].to_numpy()[rows],
                v4_frame["v4_t2_target"].to_numpy()[rows],
            ),
            "v5_on_v4_t2_target": stats.estimate(
                groups,
                expectations["predicted_normalized_error"].to_numpy()[rows],
                v4_frame["v4_t2_target"].to_numpy()[rows],
            ),
        }
        entry["correction_effort_v5"] = stats.estimate(
            groups,
            expectations["predicted_correction_cost"].to_numpy()[rows],
            result["realized"]["correction_cost"].to_numpy(float)[rows],
        )
        entry["shared_operation_cost"] = {
            "v5": stats.estimate(
                groups,
                v4_frame["v5_shared_cost"].to_numpy()[rows],
                v4_frame["observed_shared_cost"].to_numpy()[rows],
            ),
            "v4": stats.estimate(
                groups,
                v4_frame["v4_shared_cost"].to_numpy()[rows],
                v4_frame["observed_shared_cost"].to_numpy()[rows],
            ),
        }
        entry["expected_counts_bias_v5"] = {
            name: stats.estimate(
                groups,
                expectations[name].to_numpy()[rows],
                observed[column].to_numpy(float)[rows],
            )["bias"]
            for name, column in GT_COUNTS.items()
        }
        report[group_name] = entry
    return report


CONSTANT_WORKFLOWS = ["quick_review", TARGETED_CONFIDENCE, "full_review", "manual"]


def fair_tuning_report(
    context_b, context_val, result, groups, stats, settings, parameters, workflow_values
) -> dict:
    """Constant workflows re-tuned on cal-B with the search space of the model's targeted
    workflow (same glance / verify lists); best re-tuned constant chosen on cal-B; V5
    cost-sensitive against it on estimator_val. The P1 anchors stay the primary comparison."""
    grid = settings["targeted_effort_grid"]
    search = {
        "glance_grid": grid["glance"],
        "verify_grid": grid["verify"],
        "full_scan_grid": settings["fair_tuning"]["full_scan_grid"],
    }
    efforts, thresholds, log = tune_efforts(
        context_b.tables,
        context_b.size_counts,
        parameters,
        search,
        workflow_values["confidence_flag_baseline"],
    )

    def evaluate(context) -> pd.DataFrame:
        return evaluate_split(context.tables, context.size_counts, parameters, efforts, thresholds)

    on_b = evaluate(context_b)
    means_b = {w: float(on_b[f"{w}__decision_objective"].mean()) for w in CONSTANT_WORKFLOWS}
    best = min(means_b, key=means_b.get)
    on_val = evaluate(context_val).set_index("image_id").reindex(result["predicted"].index)
    routes = policy.route_cost_sensitive(result["predicted"], WORKFLOWS)
    v5 = np.asarray(policy.picked(result["realized"], routes, "decision_objective"), float)
    report = {
        "search_space": search,
        "efforts_cal_b": asdict(efforts),
        "thresholds_cal_b": [float(v) for v in thresholds],
        "tuning_log_cal_b": log,
        "mean_objective_cal_b": {w: _round(v) for w, v in means_b.items()},
        "best_retuned_constant_cal_b": best,
        "estimator_val_means": {
            w: {
                q: _round(on_val[f"{w}__{q}"].mean())
                for q in ("annotation_workload", "residual_errors", "decision_objective")
            }
            for w in CONSTANT_WORKFLOWS
        },
        f"cost_sensitive - retuned {best} decision_objective": stats.difference(
            groups, v5, on_val[f"{best}__decision_objective"].to_numpy(float)
        ),
        "note": (
            "Fairness check only: the primary comparison keeps the P1 anchors (efforts tuned on "
            "estimator_train). Re-tuned constants use the same glance / verify lists as the "
            "model's targeted workflow."
        ),
    }
    return report


def flag_summary(result) -> dict:
    flags = result["flags"]
    images = len(result["predicted"])
    return {
        "flags_per_image": {
            kind: _round((flags["item_kind"] == kind).sum() / images)
            for kind in ("prelabel", "candidate", "region")
        },
        "regions_per_image": _round(len(result["kept_regions"]) / images),
        "merged_regions_per_image": _round(len(result["merged"]) / images),
    }


def per_image_frame(context, result, routes: dict, v4_frame) -> pd.DataFrame:
    """Every predicted and realized component per image, for later analyses without refitting."""
    predicted = result["predicted"].add_prefix("predicted__")
    realized = result["realized"].add_prefix("realized__")
    frame = result["expectations"].join(predicted).join(realized)
    summary = context.summary.set_index("image_id")
    observed = summary.loc[frame.index].add_prefix("observed__")
    frame = frame.join(observed)
    route_columns = pd.DataFrame(
        {f"route__{name}": values for name, values in routes.items()}, index=frame.index
    )
    frame = pd.concat([frame, route_columns], axis=1)
    if v4_frame is not None:
        frame = frame.join(v4_frame.add_prefix("v4__"))
    frame = frame.assign(split_half=context.name)
    return frame.reset_index()
