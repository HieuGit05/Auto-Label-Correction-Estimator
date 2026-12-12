"""V5 independent review, V3 (and the model part of V2): is the method sound? (exploratory)

Every analysis runs on estimator_val (cal-A / cal-B of the calibration split where a fit or a
choice is needed); final_test is not read. Nothing is trained; the locked heads, calibration
maps, thresholds and policy are only read. Settings: configs/v5/review.yaml. Every second is a
simulated annotation cost of the V5 workflow model (same detection law for every workflow), not
measured human time. Outputs: experiments/v5/review/<step>.json (exploratory: true).

  context          the locked estimator_val configuration rebuilt; cross-check with the S5 lock
  decision         where the decision benefit comes from (workflow vs per-image routing)
  equal-quality    workload needed by each workflow family to reach the SAME output quality
                   (severity-weighted residual error rate + missed critical objects), Relative
                   Effort per image, and the analytic / numeric conditions for Manual to win
  ablation         head A, B1 and B2 replaced by cheap or oracle stand-ins, everything else fixed
  effort-variants  the current Effort Score against alternative definitions
  sensitivity      decisions and benefits when one cost assumption changes (efforts re-tuned on
                   cal-B for every setting)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

from alce.configuration import load_configuration, resolve_path
from alce.object_errors import aggregation_engine as engine
from alce.object_errors import decision_policy as policy
from alce.object_errors.aggregation_experiment import (
    WORKFLOWS,
    SplitContext,
    Statistics,
    make_context,
    mean_policy_objective,
    run_configuration,
    subset,
    subset_tables,
)
from alce.object_errors.box_rules import apply_box_rules, recompute_events
from alce.object_errors.effort_score import correction_ratio, effort_score
from alce.object_errors.head_calibration import A_PARTS, calibration_halves
from alce.object_errors.workflow_cost import ITEM_PRELABEL, SIZE_BUCKETS

VALIDATION, CALIBRATION = "estimator_val", "calibration"
TARGETED_CONFIDENCE, TARGETED_ORACLE = "targeted_confidence", "targeted_oracle"
SIMULATED = "simulated seconds of the V5 workflow model (not measured human time)"


def _log(message: str) -> None:
    print(f"[v5-review] {message}", flush=True)


def _round(value, digits: int = 4):
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else round(value, digits)


def review_settings() -> dict:
    return load_configuration("v5/review")


def review_directory():
    return resolve_path("experiments") / review_settings()["output"]


def write_report(name: str, report: dict) -> None:
    from alce.object_errors.commands import git_commit

    values = review_settings()
    header = {
        "version": values["version"],
        "exploratory": True,
        "git_commit": git_commit(),
        "split": VALIDATION,
        "final_test_read": False,
        "cost_unit": SIMULATED,
    }
    directory = review_directory()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    path.write_text(json.dumps({**header, **report}, indent=1, default=float), encoding="utf-8")
    _log(f"wrote {path.name}")


# --- shared data ---------------------------------------------------------------------------------


@dataclass
class ReviewData:
    settings: dict
    pipeline: object
    sizes: pd.DataFrame
    ground_truth: pd.DataFrame
    buckets: dict
    scores: dict
    context: SplitContext
    base: dict
    image_ids: pd.Index
    groups: np.ndarray
    stats: Statistics

    @property
    def parameters(self):
        return self.pipeline.parameters

    def configuration(
        self,
        context=None,
        parameters=None,
        p1=None,
        glance=None,
        verify=None,
        with_baselines: bool = False,
    ) -> dict:
        pipeline = self.pipeline
        return run_configuration(
            context or self.context,
            pipeline.aggregation,
            parameters or pipeline.parameters,
            p1 or pipeline.p1,
            pipeline.side,
            pipeline.glance if glance is None else glance,
            pipeline.verify if verify is None else verify,
            pipeline.source,
            with_baselines,
        )


def load_review_data() -> ReviewData:
    from alce.object_errors.commands import (
        _read_ground_truth,
        _read_manifest,
        load_supervision_tables,
    )
    from alce.object_errors.head_scoring import load_scores
    from alce.object_errors.inference_engine import LockedPipeline

    values = review_settings()
    pipeline = LockedPipeline.from_artifacts("cpu", load_models=False)
    sizes = _read_manifest()[["image_id", "width", "height"]]
    tables = load_supervision_tables(VALIDATION)
    ground_truth = _read_ground_truth()
    ground_truth = ground_truth[
        ground_truth["image_id"].isin(set(tables["image_summary"]["image_id"]))
    ].reset_index(drop=True)
    buckets = load_configuration("v5/targets")["size_buckets"]
    scores = load_scores(VALIDATION)
    calibrated = apply_box_rules(pipeline.calibrator.apply(scores), pipeline.aggregation)
    context = make_context(
        VALIDATION, calibrated, tables, sizes, ground_truth, buckets, pipeline.parameters
    )
    stats = Statistics(int(values["bootstrap"]["resamples"]), int(values["bootstrap"]["seed"]))
    data = ReviewData(
        values,
        pipeline,
        sizes,
        ground_truth,
        buckets,
        scores,
        context,
        {},
        pd.Index([]),
        np.array([]),
        stats,
    )
    data.base = data.configuration(with_baselines=True)
    data.image_ids = data.base["predicted"].index
    data.groups = (
        context.summary.set_index("image_id")["group_id"].reindex(data.image_ids).to_numpy()
    )
    _log(f"estimator_val context: {len(data.image_ids)} images")
    return data


def routes_of(result: dict) -> np.ndarray:
    return policy.route_cost_sensitive(result["predicted"], WORKFLOWS)


def context_check(data: ReviewData) -> dict:
    """The rebuilt configuration against the S5 lock per-image table (must be identical)."""
    reference = (
        pd.read_parquet(
            resolve_path("experiments") / "v5" / "p5_lock" / "per_image_estimator_val.parquet"
        )
        .set_index("image_id")
        .reindex(data.image_ids)
    )
    differences = {}
    for prefix, frame in (
        ("predicted__", data.base["predicted"]),
        ("realized__", data.base["realized"]),
    ):
        for column in frame.columns:
            name = prefix + column
            if name in reference and pd.api.types.is_numeric_dtype(frame[column]):
                first = frame[column].to_numpy(float)
                second = reference[name].to_numpy(float)
                both_nan = np.isnan(first) & np.isnan(second)
                differences[name] = float(
                    np.nan_to_num(np.abs(first - second), nan=np.inf)[~both_nan].max(initial=0.0)
                )
    for column in ("expected_add", "expected_delete", "predicted_correction_cost", "predicted_pqs"):
        first = data.base["expectations"][column].reindex(data.image_ids).to_numpy(float)
        differences[column] = float(np.abs(first - reference[column].to_numpy(float)).max())
    route_mismatches = int(
        (routes_of(data.base) != reference["route__cost_sensitive"].to_numpy()).sum()
    )
    worst = max(differences, key=differences.get)
    return {
        "images": len(data.image_ids),
        "columns_compared": len(differences),
        "maximum_absolute_difference": differences[worst],
        "worst_column": worst,
        "route_mismatches": route_mismatches,
        "identical": differences[worst] == 0.0 and route_mismatches == 0,
    }


# --- decision decomposition ----------------------------------------------------------------------


def policy_summary(realized: pd.DataFrame, routes: np.ndarray, errors: np.ndarray) -> dict:
    workload = policy.picked(realized, routes, "annotation_workload")
    residual = policy.picked(realized, routes, "residual_errors")
    objective = policy.picked(realized, routes, "decision_objective")
    return {
        "mean_workload": _round(np.mean(workload)),
        "mean_residual_errors": _round(np.mean(residual)),
        "share_of_real_errors_left": _round(np.sum(residual) / max(np.sum(errors), 1e-12)),
        "mean_decision_objective": _round(np.mean(objective)),
    }


def decision_decomposition(data: ReviewData) -> dict:
    """Where the benefit over the best model-free constant comes from: the targeted workflow
    (B2 regions) itself, or the per-image choice between workflows."""
    predicted, realized = data.base["predicted"], data.base["realized"]
    count = len(predicted)
    errors = realized["error_object_count"].to_numpy(float)
    routes = routes_of(data.base)
    oracle_columns = [f"{w}__decision_objective" for w in WORKFLOWS]
    oracle_routes = np.asarray(WORKFLOWS)[
        np.argmin(realized[oracle_columns].to_numpy(float), axis=1)
    ]
    policies = {"cost_sensitive": routes, "oracle_route_of_4_workflows": oracle_routes}
    for workflow in [*WORKFLOWS, TARGETED_CONFIDENCE, TARGETED_ORACLE]:
        policies[f"always_{workflow}"] = np.full(count, workflow, dtype=object)
    summaries = {name: policy_summary(realized, r, errors) for name, r in policies.items()}

    def objective(name):
        return policy.picked(realized, policies[name], "decision_objective")

    pairs = [
        ("cost_sensitive", "always_quick_review"),
        ("always_targeted_model", "always_quick_review"),
        ("cost_sensitive", "always_targeted_model"),
        ("cost_sensitive", "always_targeted_confidence"),
        ("oracle_route_of_4_workflows", "cost_sensitive"),
        ("always_targeted_oracle", "cost_sensitive"),
    ]
    differences = {
        f"{a} - {b}": data.stats.difference(data.groups, objective(a), objective(b))
        for a, b in pairs
    }
    model_free = [
        "always_quick_review",
        "always_full_review",
        "always_manual",
        "always_targeted_confidence",
    ]
    best_model_free = min(model_free, key=lambda n: summaries[n]["mean_decision_objective"])
    values = np.sort(predicted[oracle_columns].to_numpy(float), axis=1)
    margin = values[:, 1] - values[:, 0]
    manual_gap = predicted["manual__decision_objective"].to_numpy(float) - values[:, 0]
    shares = pd.Series(routes).value_counts(normalize=True)
    oracle_shares = pd.Series(oracle_routes).value_counts(normalize=True)
    return {
        "policies": summaries,
        "paired_differences_of_mean_j": differences,
        "best_model_free_constant_on_val": best_model_free,
        "p1_best_constant": data.pipeline.p1["best_constant"],
        "route_shares": {k: _round(v) for k, v in shares.items()},
        "oracle_route_shares": {k: _round(v) for k, v in oracle_shares.items()},
        "predicted_j_margin_best_to_second": {
            "median": _round(np.median(margin)),
            "share_below_1s": _round(np.mean(margin < 1)),
            "share_below_2s": _round(np.mean(margin < 2)),
            "share_below_5s": _round(np.mean(margin < 5)),
        },
        "predicted_manual_j_minus_best": {
            "median": _round(np.median(manual_gap)),
            "minimum": _round(np.min(manual_gap)),
        },
        "mean_real_error_objects_per_image": _round(errors.mean()),
        "note": "J = workload + lambda x residual cost; residual errors are GT error objects the "
        "workflow model expects to stay unfound. Oracle routes use GT (upper bound only).",
    }


# --- equal output quality ------------------------------------------------------------------------


class QualityModel:
    """GT error entries of estimator_val evaluated with the V5 detection law at any effort,
    vectorized (the workflow model's own functions give the detection probabilities)."""

    def __init__(self, data: ReviewData):
        from alce.object_errors.severity import (
            SeveritySettings,
            entry_weights,
            ground_truth_object_weights,
            weighted_size_counts,
        )

        context, index = data.context, data.image_ids
        self.parameters = data.parameters
        self.index = index
        entries = context.entries
        self.entries = entries
        self.codes = index.get_indexer(entries["image_id"])
        if (self.codes < 0).any():
            raise ValueError("error entries of an image outside the configuration")
        self.fix = entries["fix_cost"].to_numpy(float)
        self.size = entries["size_bucket"].to_numpy(object)
        self.is_box = entries["item_kind"].to_numpy() == ITEM_PRELABEL
        settings = SeveritySettings.from_configuration()
        tables = context.tables
        self.weight = entry_weights(
            entries,
            tables["prelabel_errors"],
            tables["missing_objects"],
            data.ground_truth,
            settings,
            data.buckets,
        )
        self.critical = entries["critical_weight"].to_numpy(float)
        truth = data.ground_truth
        object_weights = ground_truth_object_weights(truth, settings, data.buckets)
        self.weighted_objects = (
            object_weights.groupby(level=0).sum().reindex(index, fill_value=0.0).to_numpy(float)
        )
        self.weighted_sizes = (
            weighted_size_counts(truth, settings, data.buckets)
            .reindex(index, fill_value=0.0)
            .reindex(columns=list(SIZE_BUCKETS), fill_value=0.0)
        )
        self.sizes = (
            context.size_counts.reindex(index, fill_value=0)
            .reindex(columns=list(SIZE_BUCKETS), fill_value=0)
            .astype(float)
        )
        critical = context.critical_size_counts
        self.critical_sizes = (
            critical.reindex(index, fill_value=0).reindex(columns=list(SIZE_BUCKETS), fill_value=0)
            if len(critical)
            else pd.DataFrame(0.0, index=index, columns=list(SIZE_BUCKETS))
        ).astype(float)
        self.prelabels = (
            context.summary.set_index("image_id")["prelabel_count"].reindex(index).to_numpy(float)
        )
        self.count = len(index)

    def per_image(self, values) -> np.ndarray:
        return np.bincount(self.codes, weights=np.asarray(values, float), minlength=self.count)

    def review(self, search, check, box_extra=None, search_effort=None, extra_workload=None):
        """Uniform review: `search` s over the image for unboxed objects, `check` s per box;
        `box_extra` per-entry extra check seconds (flagged boxes), `search_effort` per-entry
        effective search effort (region guidance), `extra_workload` per image."""
        box_seconds = check + (0.0 if box_extra is None else box_extra)
        effort = np.full(len(self.fix), float(search)) if search_effort is None else search_effort
        detection = np.where(
            self.is_box,
            self.parameters.box_detection(np.broadcast_to(box_seconds, self.fix.shape), self.size),
            self.parameters.search_detection(effort, self.size),
        )
        workload = search + check * self.prelabels + self.per_image(self.fix * detection)
        if extra_workload is not None:
            workload = workload + extra_workload
        return self._outcome(workload, detection)

    def _outcome(self, workload, detection) -> dict:
        missed = 1.0 - detection
        return {
            "workload": workload,
            "weighted_residual": self.per_image(self.weight * missed),
            "critical_residual": self.per_image(self.critical * missed),
            "residual_errors": self.per_image(missed),
        }

    def manual(self, search) -> dict:
        detection = self.parameters.search_detection(
            np.full(len(SIZE_BUCKETS), float(search)), list(SIZE_BUCKETS)
        )
        found = self.sizes.to_numpy() @ detection
        return {
            "workload": search + self.parameters.create * found,
            "weighted_residual": self.weighted_sizes.to_numpy() @ (1.0 - detection),
            "critical_residual": self.critical_sizes.to_numpy() @ (1.0 - detection),
            "residual_errors": self.sizes.to_numpy() @ (1.0 - detection),
        }

    def pooled(self, outcome: dict) -> dict:
        return {
            "mean_workload": float(np.mean(outcome["workload"])),
            "weighted_error_rate": float(
                outcome["weighted_residual"].sum() / max(self.weighted_objects.sum(), 1e-12)
            ),
            "critical_missed_per_image": float(np.mean(outcome["critical_residual"])),
            "residual_errors_per_image": float(np.mean(outcome["residual_errors"])),
        }


def _frontier(points: list[dict], targets, critical_maximum: float) -> dict:
    """Cheapest grid point reaching each target (pooled); 'not reachable' otherwise."""
    result = {}
    for target in targets:
        feasible = [
            p
            for p in points
            if p["weighted_error_rate"] <= target
            and p["critical_missed_per_image"] <= critical_maximum
        ]
        if not feasible:
            best_rate = min(points, key=lambda p: p["weighted_error_rate"])
            result[str(target)] = {
                "status": "not reachable in the grid",
                "lowest_rate_in_grid": _round(best_rate["weighted_error_rate"]),
            }
            continue
        best = min(feasible, key=lambda p: p["mean_workload"])
        result[str(target)] = {
            "status": "reached",
            **{k: (_round(v) if isinstance(v, float) else v) for k, v in best.items()},
        }
    return result


def _top_share_flags(model: QualityModel, ranking: pd.DataFrame, share: float) -> tuple:
    """Per image the top ceil(share x P) pre-labels by `score` (descending): per-entry flag of the
    GT error boxes and the number of flagged boxes per image."""
    ranking = ranking.sort_values(["image_id", "score"], ascending=[True, False])
    position = ranking.groupby("image_id").cumcount().to_numpy()
    totals = ranking.groupby("image_id")["pred_id"].transform("size").to_numpy()
    chosen = ranking[position < np.ceil(share * totals)]
    keys = set(zip(chosen["image_id"], chosen["pred_id"].astype("int64"), strict=True))
    entries = model.entries
    flagged = np.array(
        [
            bool(box) and (image, int(key)) in keys
            for image, key, box in zip(
                entries["image_id"], entries["item_key"], model.is_box, strict=True
            )
        ]
    )
    counts = chosen.groupby("image_id").size().reindex(model.index, fill_value=0).to_numpy(float)
    return flagged, counts


def _region_coverage(model: QualityModel, regions: pd.DataFrame, top: int) -> tuple:
    """Missed-object entries whose centre lies in one of the image's `top` B2 regions (highest
    expected objects): smallest covering area fraction; regions used per image."""
    entries = model.entries
    ranked = regions.sort_values(["image_id", "expected_objects"], ascending=[True, False])
    ranked = ranked[ranked.groupby("image_id").cumcount() < top]
    used = ranked.groupby("image_id").size().reindex(model.index, fill_value=0).to_numpy(float)
    missing = entries[entries["center_x"].notna()].reset_index()
    covered = missing.merge(
        ranked[["image_id", "x1", "y1", "x2", "y2", "area_fraction"]], on="image_id"
    )
    covered = covered[
        (covered["center_x"] >= covered["x1"])
        & (covered["center_x"] <= covered["x2"])
        & (covered["center_y"] >= covered["y1"])
        & (covered["center_y"] <= covered["y2"])
    ]
    area = np.full(len(entries), np.nan)
    smallest = covered.groupby("index")["area_fraction"].min()
    area[smallest.index.to_numpy()] = smallest.to_numpy(float)
    return area, used


def equal_quality(data: ReviewData) -> tuple[dict, pd.DataFrame]:
    rule = data.settings["equal_quality"]
    model = QualityModel(data)
    targets = [float(v) for v in rule["weighted_error_rate_targets"]]
    critical_maximum = float(rule["critical_missed_per_image_maximum"])
    search_grid = [float(v) for v in rule["search_seconds_grid"]]
    check_grid = [float(v) for v in rule["box_check_seconds_grid"]]
    efforts = data.pipeline.p1["efforts"]
    realized = data.base["realized"]

    # 0. the model's own functions reproduced at the locked efforts (cross-check)
    quick = model.review(efforts.quick_review_glance, data.parameters.quick_check_seconds)
    full = model.review(efforts.full_review_scan, efforts.full_review_verify)
    manual_locked = model.manual(efforts.manual_scan)
    cross_check = {
        name: max(
            float(
                np.abs(
                    outcome["workload"]
                    - realized[f"{workflow}__annotation_workload"].to_numpy(float)
                ).max()
            ),
            float(
                np.abs(
                    outcome["residual_errors"]
                    - realized[f"{workflow}__residual_errors"].to_numpy(float)
                ).max()
            ),
        )
        for name, workflow, outcome in (
            ("quick_review", "quick_review", quick),
            ("full_review", "full_review", full),
            ("manual", "manual", manual_locked),
        )
    }

    # 1. current operating points, measured with the common quality measure
    targeted = _targeted_weighted(data, model)
    routes = routes_of(data.base)
    current = {
        "quick_review (P1 effort)": model.pooled(quick),
        "full_review (P1 effort)": model.pooled(full),
        "manual (P1 effort)": model.pooled(manual_locked),
        "targeted_model (locked)": model.pooled(targeted),
    }
    by_workflow = {
        "quick_review": quick,
        "full_review": full,
        "manual": manual_locked,
        "targeted_model": targeted,
    }
    chosen = {
        key: np.select([routes == w for w in WORKFLOWS], [by_workflow[w][key] for w in WORKFLOWS])
        for key in quick
    }
    current["cost_sensitive policy (locked)"] = model.pooled(chosen)
    current["pre-labels unreviewed"] = {
        "mean_workload": 0.0,
        "weighted_error_rate": float(model.weight.sum() / model.weighted_objects.sum()),
        "critical_missed_per_image": float(model.critical.sum() / model.count),
        "residual_errors_per_image": float(len(model.fix) / model.count),
    }

    # 2. families on the grid
    uniform_points, uniform_outcomes = [], []
    for search in search_grid:
        for check in check_grid:
            outcome = model.review(search, check)
            uniform_outcomes.append(outcome)
            uniform_points.append(
                {"search_seconds": search, "box_check_seconds": check, **model.pooled(outcome)}
            )
    manual_points, manual_outcomes = [], []
    for search in search_grid:
        outcome = model.manual(search)
        manual_outcomes.append(outcome)
        manual_points.append({"search_seconds": search, **model.pooled(outcome)})

    calibrated = data.context.calibrated["prelabels"]
    error_probability = 1.0 - (1.0 - calibrated["p_delete"]) * (
        1.0 - calibrated["p_resize_given_keep"]
    ) * (1.0 - calibrated["p_relabel_given_keep"])
    random = np.random.default_rng(int(data.settings["seed"])).random(len(calibrated))
    rankers = {
        "head_a": error_probability.to_numpy(float),
        "confidence": -calibrated["confidence"].to_numpy(float),
        "random": random,
    }
    guided = {}
    for ranker in rule["guided_rankers"]:
        points = []
        for share in rule["guided_flag_shares"]:
            ranking = calibrated[["image_id", "pred_id"]].assign(score=rankers[ranker])
            flagged, flagged_count = _top_share_flags(model, ranking, float(share))
            caught = {}
            for extra in rule["guided_extra_check_seconds"]:
                box_extra = np.where(flagged, float(extra), 0.0)
                for search in search_grid:
                    for check in check_grid:
                        outcome = model.review(
                            search,
                            check,
                            box_extra=box_extra,
                            extra_workload=float(extra) * flagged_count,
                        )
                        points.append(
                            {
                                "flag_share": float(share),
                                "extra_check_seconds": float(extra),
                                "search_seconds": search,
                                "box_check_seconds": check,
                                **model.pooled(outcome),
                            }
                        )
            caught = float(
                model.weight[flagged].sum() / max(model.weight[model.is_box].sum(), 1e-12)
            )
            guided.setdefault(ranker, {})[f"share_{share}_weighted_box_errors_in_flags"] = _round(
                caught
            )
        guided[ranker]["frontier"] = _frontier(points, targets, critical_maximum)

    regions = data.base["kept_regions"]
    region_points = []
    for top in rule["region_counts"]:
        area, used = _region_coverage(model, regions, int(top))
        covered = ~np.isnan(area)
        for extra in rule["region_extra_search_seconds"]:
            for search in search_grid:
                effort = np.where(
                    covered, search + float(extra) / np.where(covered, area, 1.0), search
                )
                for check in check_grid:
                    outcome = model.review(
                        search, check, search_effort=effort, extra_workload=float(extra) * used
                    )
                    region_points.append(
                        {
                            "regions": int(top),
                            "extra_search_seconds": float(extra),
                            "search_seconds": search,
                            "box_check_seconds": check,
                            **model.pooled(outcome),
                        }
                    )
        missing = model.entries["center_x"].notna().to_numpy()
        guided.setdefault("b2_regions", {})[f"top_{top}_weighted_missed_objects_covered"] = _round(
            model.weight[covered & missing].sum() / max(model.weight[missing].sum(), 1e-12)
        )
    guided["b2_regions"]["frontier"] = _frontier(region_points, targets, critical_maximum)

    frontiers = {
        "uniform_review": _frontier(uniform_points, targets, critical_maximum),
        "manual": _frontier(manual_points, targets, critical_maximum),
    }
    saving = {}
    for target in map(str, targets):
        ai, manual = frontiers["uniform_review"][target], frontiers["manual"][target]
        if ai["status"] == "reached" and manual["status"] == "reached":
            saving[target] = _round(1.0 - ai["mean_workload"] / manual["mean_workload"])
        else:
            saving[target] = "not defined (a workflow does not reach the target)"

    # 3. per image: cheapest grid point reaching the target (uniform review vs manual)
    per_image = pd.DataFrame(index=model.index)
    objects = model.weighted_objects
    uniform_workload = np.vstack([o["workload"] for o in uniform_outcomes])
    uniform_residual = np.vstack([o["weighted_residual"] for o in uniform_outcomes])
    manual_workload = np.vstack([o["workload"] for o in manual_outcomes])
    manual_residual = np.vstack([o["weighted_residual"] for o in manual_outcomes])
    relative = {}
    for target in targets:
        ai = _cheapest(uniform_workload, uniform_residual, target * objects)
        manual = _cheapest(manual_workload, manual_residual, target * objects)
        valid = objects > 0
        per_image[f"ai_workload_{target}"] = ai
        per_image[f"manual_workload_{target}"] = manual
        ratio = np.where(
            valid & np.isfinite(ai) & np.isfinite(manual) & (manual > 0),
            ai / np.where(manual > 0, manual, 1),
            np.nan,
        )
        per_image[f"relative_effort_{target}"] = ratio
        finite = ratio[np.isfinite(ratio)]
        relative[str(target)] = {
            "images_with_objects": int(valid.sum()),
            "ai_not_reachable": int((valid & ~np.isfinite(ai)).sum()),
            "manual_not_reachable": int((valid & ~np.isfinite(manual)).sum()),
            "relative_effort_median": _round(np.median(finite)) if len(finite) else None,
            "relative_effort_quartiles": [_round(q) for q in np.quantile(finite, [0.25, 0.75])]
            if len(finite)
            else None,
            "share_manual_cheaper": _round(np.mean(finite > 1.0)) if len(finite) else None,
            "spearman_with_predicted_effort_score": _round(
                pd.Series(ratio).corr(
                    pd.Series(
                        data.base["expectations"]["predicted_correction_cost"]
                        .reindex(model.index)
                        .to_numpy(float)
                        / (
                            data.parameters.create
                            * np.maximum(
                                data.base["expectations"]["expected_ground_truth"]
                                .reindex(model.index)
                                .to_numpy(float),
                                1,
                            )
                        )
                    ),
                    method="spearman",
                )
            ),
        }
    per_image["weighted_objects"] = objects
    per_image["prelabel_count"] = model.prelabels
    per_image["error_entries"] = model.per_image(np.ones(len(model.fix)))
    per_image["box_fix_cost_total"] = model.per_image(np.where(model.is_box, model.fix, 0.0))
    report = {
        "quality_measure": "weighted output error rate = sum of severity-weighted residual "
        "errors / sum of severity-weighted GT objects (configs/v5/severity.yaml), pooled; plus "
        "missed critical objects (pedestrian, rider) per image. Same GT and same measure for "
        "every workflow. A drawn (manual) box is assumed correct.",
        "cross_check_against_workflow_model": cross_check,
        "current_operating_points": {
            k: {q: _round(v) for q, v in values.items()} for k, values in current.items()
        },
        "frontier": {**frontiers, **{f"guided_{k}": v for k, v in guided.items()}},
        "pooled_saving_at_equal_quality_uniform_review_vs_manual": saving,
        "per_image_relative_effort_uniform_review_over_manual": relative,
        "critical_missed_per_image_maximum": critical_maximum,
        "grid": {"search_seconds": search_grid, "box_check_seconds": check_grid},
    }
    report["manual_conditions"] = manual_conditions(data, model, per_image, targets)
    return report, per_image.reset_index()


def _cheapest(workload: np.ndarray, residual: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    feasible = residual <= allowed[None, :] + 1e-12
    values = np.where(feasible, workload, np.inf)
    return values.min(axis=0)


def _targeted_weighted(data: ReviewData, model: QualityModel) -> dict:
    """The locked targeted workflow (model flags, B2 regions) with the common quality measure."""
    from alce.object_errors.workflow_cost import evaluate_workflows

    pipeline = data.pipeline
    targeted = engine.targeted_parameters(pipeline.parameters, pipeline.glance, pipeline.verify)
    entries = data.context.entries.assign(object_weight=model.weight)
    flag_set, flagged_entries = policy.realized_flags(
        data.base["flags"], data.base["kept_regions"], entries, targeted
    )
    frame = (
        evaluate_workflows(
            data.context.summary,
            flagged_entries,
            data.context.size_counts,
            targeted,
            {"model": flag_set},
            (),
        )
        .set_index("image_id")
        .reindex(model.index)
    )
    unweighted = data.base["realized"]["targeted_model__residual_errors"].to_numpy(float)
    entries_critical = flagged_entries.assign(object_weight=flagged_entries["critical_weight"])
    critical = (
        evaluate_workflows(
            data.context.summary,
            entries_critical,
            data.context.size_counts,
            targeted,
            {"model": flag_set},
            (),
        )
        .set_index("image_id")
        .reindex(model.index)
    )
    return {
        "workload": frame["targeted_model__annotation_workload"].to_numpy(float),
        "weighted_residual": frame["targeted_model__residual_errors"].to_numpy(float),
        "critical_residual": critical["targeted_model__residual_errors"].to_numpy(float),
        "residual_errors": unweighted,
    }


def manual_conditions(
    data: ReviewData, model: QualityModel, per_image: pd.DataFrame, targets
) -> dict:
    """When can Manual be cheaper? Under the model one search of s seconds finds an unboxed
    object with the same probability in every workflow, so at equal search Manual pays
    create x (objects found) while review pays check x P + fixes of the errors found. Manual
    wins only when check x P + fixes exceed create x (objects a correct pre-label already
    covers): the break-even share of correct pre-labels is computed per image."""
    parameters = data.parameters
    summary = data.context.summary.set_index("image_id").reindex(model.index)
    correct = (summary["prelabel_count"] - summary["prelabel_error_object_count"]).to_numpy(float)
    prelabels = model.prelabels
    precision = np.where(prelabels > 0, correct / np.maximum(prelabels, 1), np.nan)
    box_fix = per_image["box_fix_cost_total"].to_numpy(float)
    result = {
        "rule": "at equal search effort and a box check of c s, Manual is cheaper only if "
        "c x P + (fix seconds of the wrong pre-labels) > create x (correct pre-labels found)",
        "maximum_fix_seconds_of_one_prelabel": max(
            parameters.delete, parameters.resize + parameters.relabel
        ),
        "create_seconds": parameters.create,
        "prelabel_precision_quantiles": [
            _round(q) for q in np.nanquantile(precision, [0.05, 0.25, 0.5])
        ],
    }
    for check in (0.5, 2.0, 8.0):
        manual_cheaper = check * prelabels + box_fix > parameters.create * correct
        result[f"share_images_manual_cheaper_by_rule_check_{check}s"] = _round(
            np.mean(manual_cheaper)
        )
    for target in targets:
        ratio = per_image[f"relative_effort_{target}"].to_numpy(float)
        cheaper = ratio > 1
        if cheaper.any():
            result[f"images_manual_cheaper_at_{target}"] = {
                "count": int(cheaper.sum()),
                "median_prelabel_precision": _round(np.nanmedian(precision[cheaper])),
                "median_prelabel_count": _round(np.median(prelabels[cheaper])),
            }
        else:
            result[f"images_manual_cheaper_at_{target}"] = {"count": 0}
    return result


# --- ablation ------------------------------------------------------------------------------------


@dataclass
class CalibrationHalf:
    prelabels: pd.DataFrame
    candidates: pd.DataFrame
    region: dict


def calibration_half_a(data: ReviewData) -> CalibrationHalf:
    from alce.object_errors.commands import load_supervision_tables
    from alce.object_errors.head_scoring import load_scores

    settings = data.pipeline.aggregation
    tables = load_supervision_tables(CALIBRATION)
    halves = calibration_halves(
        tables["image_summary"],
        float(settings["calibration_halves"]["cal_a_share"]),
        int(settings["seed"]),
    )
    scores = subset(load_scores(CALIBRATION), halves.index[halves == "cal_a"])
    return CalibrationHalf(scores["prelabels"], scores["candidates"], scores["region"])


def _oriented_isotonic(score_fit, label_fit, score_apply):
    from alce.estimators.probability_calibration import fit_isotonic_calibration

    sign = 1.0 if pd.Series(score_fit).corr(pd.Series(label_fit), method="spearman") >= 0 else -1.0
    calibration = fit_isotonic_calibration(
        sign * np.asarray(score_fit, float), np.asarray(label_fit, float)
    )
    return calibration(sign * np.asarray(score_apply, float))


def _rate_by_class_and_size(fit: pd.DataFrame, label: pd.Series, apply: pd.DataFrame) -> np.ndarray:
    frame = fit[["class_id", "size_bucket"]].assign(label=label.to_numpy(float))
    rates = frame.groupby(["class_id", "size_bucket"])["label"].mean()
    keys = pd.MultiIndex.from_frame(apply[["class_id", "size_bucket"]])
    return rates.reindex(keys).fillna(frame["label"].mean()).to_numpy(float)


def head_a_variant(calibrated: dict, half: CalibrationHalf, kind: str) -> pd.DataFrame:
    prelabels = calibrated["prelabels"].copy()
    for name, (label, condition) in A_PARTS.items():
        rows = (
            np.ones(len(half.prelabels), bool)
            if condition is None
            else half.prelabels[condition].to_numpy(bool)
        )
        fit, labels = half.prelabels[rows], half.prelabels.loc[rows, label].astype(float)
        if kind == "confidence":
            prelabels[name] = _oriented_isotonic(fit["confidence"], labels, prelabels["confidence"])
        elif kind == "class_size_rate":
            prelabels[name] = _rate_by_class_and_size(fit, labels, prelabels)
        elif kind == "oracle":
            prelabels[name] = prelabels[label].fillna(False).astype(float)
        elif kind == "zero":
            prelabels[name] = 0.0
        else:
            raise ValueError(kind)
    return recompute_events(prelabels)


def b1_variant(calibrated: dict, half: CalibrationHalf, kind: str) -> pd.DataFrame:
    candidates = calibrated["candidates"].copy()
    labels = half.candidates["is_missing_object"].astype(float)
    if kind == "confidence":
        candidates["p_missing"] = _oriented_isotonic(
            half.candidates["confidence"], labels, candidates["confidence"]
        )
    elif kind == "class_size_rate":
        candidates["p_missing"] = _rate_by_class_and_size(half.candidates, labels, candidates)
    elif kind == "oracle":
        candidates["p_missing"] = candidates["is_missing_object"].astype(float)
    elif kind == "zero":
        candidates["p_missing"] = 0.0
    else:
        raise ValueError(kind)
    return candidates


def b2_variant(calibrated: dict, half: CalibrationHalf, kind: str) -> dict:
    region = dict(calibrated["region"])
    if kind == "constant_mean":
        region["region_count"] = np.full(
            len(region["region_count"]), float(np.mean(half.region["target_counts"]))
        )
    elif kind == "oracle_count":
        region["region_count"] = np.asarray(region["target_counts"], float)
    elif kind == "zero":
        region["region_count"] = np.zeros(len(region["region_count"]))
    else:
        raise ValueError(kind)
    return region


def ablation_variants(data: ReviewData, half: CalibrationHalf) -> dict[str, dict]:
    pipeline = data.pipeline
    raw = pipeline.calibrator.apply(data.scores)  # before the Duplicate Rule

    def assemble(head_a=None, b1=None, b2=None, rules=True) -> dict:
        calibrated = dict(raw)
        if head_a:
            calibrated["prelabels"] = head_a_variant(raw, half, head_a)
        if b1:
            calibrated["candidates"] = b1_variant(raw, half, b1)
        if b2:
            calibrated["region"] = b2_variant(raw, half, b2)
        return apply_box_rules(calibrated, pipeline.aggregation) if rules else calibrated

    variants = {"locked": data.context.calibrated}
    for kind in ("confidence", "class_size_rate", "oracle", "zero"):
        variants[f"head_a={kind}"] = assemble(head_a=kind, rules=kind != "oracle")
        variants[f"b1={kind}"] = assemble(b1=kind)
    for kind in ("constant_mean", "oracle_count", "zero"):
        variants[f"b2={kind}"] = assemble(b2=kind)
    variants["cheap_all (head_a=confidence, b1=confidence, b2=constant_mean)"] = assemble(
        "confidence", "confidence", "constant_mean"
    )
    variants["oracle_all"] = assemble("oracle", "oracle", "oracle_count", rules=False)
    return variants


def estimation_quality(data: ReviewData, result: dict) -> dict:
    expectations = result["expectations"].reindex(data.image_ids)
    realized = result["realized"]
    summary = data.context.summary.set_index("image_id").reindex(data.image_ids)
    create = data.parameters.create
    observed_effort = effort_score(
        correction_ratio(realized["correction_cost"], summary["ground_truth_count"], create)
    )
    predicted_effort = effort_score(
        correction_ratio(
            expectations["predicted_correction_cost"], expectations["expected_ground_truth"], create
        )
    )
    pairs = {
        "effort_score": (predicted_effort, observed_effort),
        "correction_cost": (expectations["predicted_correction_cost"], realized["correction_cost"]),
        "expected_add": (expectations["expected_add"], summary["add_count"]),
        "expected_delete": (expectations["expected_delete"], summary["delete_count"]),
        "expected_ground_truth": (
            expectations["expected_ground_truth"],
            summary["ground_truth_count"],
        ),
    }
    return {
        name: {
            "mae": _round(np.mean(np.abs(np.asarray(p, float) - np.asarray(o, float)))),
            "bias": _round(np.mean(np.asarray(p, float) - np.asarray(o, float))),
            "spearman": _round(
                pd.Series(np.asarray(p, float)).corr(
                    pd.Series(np.asarray(o, float)), method="spearman"
                )
            ),
        }
        for name, (p, o) in pairs.items()
    }


def ablation(data: ReviewData) -> dict:
    half = calibration_half_a(data)
    variants = ablation_variants(data, half)
    realized_base = data.base["realized"]
    locked_routes = routes_of(data.base)
    locked_objective = policy.picked(realized_base, locked_routes, "decision_objective")
    quick = realized_base["quick_review__decision_objective"].to_numpy(float)
    report = {}
    for name, calibrated in variants.items():
        _log(f"ablation {name}")
        context = replace(data.context, calibrated=calibrated)
        result = data.base if name == "locked" else data.configuration(context=context)
        routes = routes_of(result)
        objective = policy.picked(result["realized"], routes, "decision_objective")
        targeted = result["realized"]["targeted_model__decision_objective"].to_numpy(float)
        report[name] = {
            "policy_mean_j": _round(np.mean(objective)),
            "policy_minus_locked": data.stats.difference(data.groups, objective, locked_objective),
            "policy_minus_always_quick_review": data.stats.difference(
                data.groups, objective, quick
            ),
            "always_targeted_model_mean_j": _round(np.mean(targeted)),
            "route_shares": {
                k: _round(v) for k, v in pd.Series(routes).value_counts(normalize=True).items()
            },
            "routes_changed_vs_locked": _round(np.mean(routes != locked_routes)),
            "model_flags_per_image": {
                kind: _round((result["flags"]["item_kind"] == kind).sum() / len(routes))
                for kind in ("prelabel", "candidate", "region")
            },
            "estimation": estimation_quality(data, result),
        }
    return {
        "variants": report,
        "fit_note": "confidence stand-ins: isotonic of the detector confidence (direction by "
        "Spearman) fit on cal-A; class_size_rate: label rate per class and size on cal-A; oracle: "
        "GT labels of estimator_val (upper bound, not a usable model); zero: no signal. The rest "
        "of the pipeline (aggregation, regions, workflow model, lambda, policy) is unchanged.",
    }


# --- effort variants -----------------------------------------------------------------------------


def _auroc(labels, scores):
    from sklearn.metrics import roc_auc_score

    labels, scores = np.asarray(labels, bool), np.asarray(scores, float)
    keep = np.isfinite(scores)
    if labels[keep].all() or not labels[keep].any():
        return None
    return _round(roc_auc_score(labels[keep], scores[keep]))


def _predicted_relative_effort(data: ReviewData, target: float) -> tuple[np.ndarray, np.ndarray]:
    """Relative Effort at an UNWEIGHTED residual error rate, predicted (expected entries and
    predicted size counts, GT-free) and observed (GT entries) with the same grid."""
    rule = data.settings["equal_quality"]
    parameters = data.parameters
    index = data.image_ids
    calibrated, base = data.context.calibrated, data.base
    predicted_sizes = (
        engine.predicted_size_counts(
            calibrated,
            base["merged"],
            base["counts"]["expected_add_region_share"],
            data.pipeline.aggregation["regions"]["size_bucket"],
        )
        .reindex(index, fill_value=0.0)
        .reindex(columns=list(SIZE_BUCKETS), fill_value=0.0)
    )
    expected = base["expected_entries"]
    sources = {
        "predicted": (
            expected,
            expected["object_weight"].to_numpy(float),
            predicted_sizes,
            base["expectations"]["expected_ground_truth"].reindex(index).to_numpy(float),
        ),
        "observed": (
            data.context.entries,
            np.ones(len(data.context.entries)),
            data.context.size_counts.reindex(index, fill_value=0)
            .reindex(columns=list(SIZE_BUCKETS), fill_value=0)
            .astype(float),
            data.context.summary.set_index("image_id")["ground_truth_count"]
            .reindex(index)
            .to_numpy(float),
        ),
    }
    prelabels = base["expectations"]["prelabel_count"].reindex(index).to_numpy(float)
    result = {}
    for name, (entries, weight, sizes, objects) in sources.items():
        codes = index.get_indexer(entries["image_id"])
        fix = entries["fix_cost"].to_numpy(float)
        size = entries["size_bucket"].to_numpy(object)
        is_box = entries["item_kind"].to_numpy() == ITEM_PRELABEL
        workloads, residuals = [], []
        for search in rule["search_seconds_grid"]:
            for check in rule["box_check_seconds_grid"]:
                detection = np.where(
                    is_box,
                    parameters.box_detection(np.full(len(fix), float(check)), size),
                    parameters.search_detection(np.full(len(fix), float(search)), size),
                )
                workloads.append(
                    search + check * prelabels + np.bincount(codes, fix * detection, len(index))
                )
                residuals.append(np.bincount(codes, weight * (1 - detection), len(index)))
        manual_workloads, manual_residuals = [], []
        for search in rule["search_seconds_grid"]:
            detection = parameters.search_detection(np.full(3, float(search)), list(SIZE_BUCKETS))
            manual_workloads.append(search + parameters.create * (sizes.to_numpy() @ detection))
            manual_residuals.append(sizes.to_numpy() @ (1 - detection))
        allowed = target * np.maximum(objects, 1.0)
        ai = _cheapest(np.vstack(workloads), np.vstack(residuals), allowed)
        manual = _cheapest(np.vstack(manual_workloads), np.vstack(manual_residuals), allowed)
        result[name] = np.where(
            np.isfinite(ai) & np.isfinite(manual) & (manual > 0),
            ai / np.where(manual > 0, manual, 1),
            np.nan,
        )
    return result["predicted"], result["observed"]


def effort_variants(data: ReviewData) -> dict:
    from alce.object_errors.aggregation_experiment import _project_path

    index = data.image_ids
    create = data.parameters.create
    expectations = data.base["expectations"].reindex(index)
    realized = data.base["realized"]
    summary = data.context.summary.set_index("image_id").reindex(index)
    prelabels = summary["prelabel_count"].to_numpy(float)
    boxes = data.context.calibrated["prelabels"]
    box_error = 1.0 - (1.0 - boxes["p_delete"]) * (1.0 - boxes["p_resize_given_keep"]) * (
        1.0 - boxes["p_relabel_given_keep"]
    )
    predicted_box_errors = (
        box_error.groupby(boxes["image_id"]).sum().reindex(index, fill_value=0.0).to_numpy(float)
    )
    target = float(data.settings["equal_quality"]["weighted_error_rate_targets"][1])
    predicted_relative, observed_relative = _predicted_relative_effort(data, target)
    variants = {
        "a_current_effort_score (CC / (create x max(G, 1)), capped at 1)": (
            effort_score(
                correction_ratio(
                    expectations["predicted_correction_cost"],
                    expectations["expected_ground_truth"],
                    create,
                )
            ),
            effort_score(
                correction_ratio(realized["correction_cost"], summary["ground_truth_count"], create)
            ),
        ),
        "b_correction_cost_seconds": (
            expectations["predicted_correction_cost"].to_numpy(float),
            realized["correction_cost"].to_numpy(float),
        ),
        "c_relative_effort (review / manual workload at equal unweighted error rate)": (
            predicted_relative,
            observed_relative,
        ),
        "d_share_of_prelabels_needing_correction": (
            np.where(prelabels > 0, predicted_box_errors / np.maximum(prelabels, 1), np.nan),
            np.where(
                prelabels > 0,
                summary["prelabel_error_object_count"].to_numpy(float) / np.maximum(prelabels, 1),
                np.nan,
            ),
        ),
        "e_correction_cost_per_prelabel (CC / (create x max(P, 1)))": (
            expectations["predicted_correction_cost"].to_numpy(float)
            / (create * np.maximum(prelabels, 1)),
            realized["correction_cost"].to_numpy(float) / (create * np.maximum(prelabels, 1)),
        ),
    }
    membership = pd.read_parquet(
        _project_path(data.pipeline.aggregation["evaluation"]["challenge_membership"])
    )
    membership = (
        membership.drop_duplicates("image_id").set_index("image_id")["group"].reindex(index)
    )
    natural_good = (membership == "natural_good").to_numpy()
    labelled = membership.notna().to_numpy() & ~membership.isin(["empty_predictions"]).to_numpy()
    bad = membership.astype(str).str.endswith("_bad").to_numpy()
    ground_truth = summary["ground_truth_count"].to_numpy(float)
    report = {}
    for name, (predicted, observed) in variants.items():
        predicted, observed = np.asarray(predicted, float), np.asarray(observed, float)
        valid = np.isfinite(predicted) & np.isfinite(observed)
        report[name] = {
            "images": int(valid.sum()),
            "spearman_predicted_vs_observed": _round(
                pd.Series(predicted[valid]).corr(pd.Series(observed[valid]), method="spearman")
            ),
            "mean_absolute_error": _round(np.mean(np.abs(predicted[valid] - observed[valid]))),
            "density_dependence_natural_good |spearman with GT count|": {
                "predicted": _round(
                    abs(
                        pd.Series(predicted[natural_good & valid]).corr(
                            pd.Series(ground_truth[natural_good & valid]), method="spearman"
                        )
                    )
                ),
                "observed": _round(
                    abs(
                        pd.Series(observed[natural_good & valid]).corr(
                            pd.Series(ground_truth[natural_good & valid]), method="spearman"
                        )
                    )
                ),
            },
            "good_vs_bad_auroc": {
                "predicted": _auroc(bad[labelled & valid], predicted[labelled & valid]),
                "observed": _auroc(bad[labelled & valid], observed[labelled & valid]),
                "images": int((labelled & valid).sum()),
            },
        }
    report["corruption_monotonicity (P5-lock development variants, estimator_val)"] = (
        corruption_monotonicity(create)
    )
    return {
        "variants": report,
        "relative_effort_target_unweighted_error_rate": target,
        "note": "observed values use GT (simulated workflow model); predicted values are GT-free. "
        "Relative Effort is undefined where a workflow does not reach the target in the grid.",
    }


def corruption_monotonicity(create: float) -> dict:
    frame = pd.read_parquet(
        resolve_path("experiments") / "v5" / "p5_lock" / "corruption_development_variants.parquet"
    )
    frame = frame.assign(
        current=np.clip(frame["predicted_correction_ratio"], 0, 1),
        seconds=frame["predicted_correction_cost"],
        per_prelabel=frame["predicted_correction_cost"]
        / (create * np.maximum(frame["prelabel_count"], 1)),
    )
    natural = frame[frame["operation"] == "natural"].set_index("image_id")
    result = {}
    for operation, rows in frame[frame["operation"] != "natural"].groupby("operation"):
        strongest = rows[rows["fraction"] == rows["fraction"].max()].set_index("image_id")
        common = strongest.index.intersection(natural.index)
        result[operation] = {
            name: _round(
                np.mean(
                    strongest.loc[common, name].to_numpy(float)
                    > natural.loc[common, name].to_numpy(float)
                )
            )
            for name in ("current", "seconds", "per_prelabel")
        }
        result[operation]["images"] = len(common)
    return {"share_of_images_whose_value_rises_at_the_strongest_corruption": result}


# --- sensitivity ---------------------------------------------------------------------------------


def _sensitivity_settings(data: ReviewData) -> dict[str, object]:
    rule = data.settings["sensitivity"]
    base = data.parameters
    settings = {"base (re-tuned on cal-B)": base}
    for value in rule["penalty_factor"]:
        if float(value) != base.penalty_factor:
            settings[f"lambda={value}"] = replace(base, penalty_factor=float(value))
    for value in rule["create_seconds"]:
        if float(value) != base.create:
            settings[f"create={value}"] = replace(base, create=float(value))
    for value in rule["search_time_constant_scale"]:
        settings[f"search_tau_x{value}"] = base.scaled_time_constants(float(value), 1.0)
    for value in rule["box_check_time_constant_scale"]:
        settings[f"box_check_tau_x{value}"] = base.scaled_time_constants(1.0, float(value))
    for value in rule["noisy_box_extra_seconds"]:
        if float(value) > 0:
            settings[f"noisy_box_extra={value}"] = replace(
                base,
                delete=base.delete + value,
                resize=base.resize + value,
                relabel=base.relabel + value,
            )
    return settings


def sensitivity(data: ReviewData, only: list[str] | None = None) -> dict:
    from alce.object_errors.commands import load_supervision_tables
    from alce.object_errors.diagnostics import tune_efforts
    from alce.object_errors.head_scoring import load_scores

    rule = data.settings["sensitivity"]
    pipeline = data.pipeline
    aggregation = pipeline.aggregation
    tables = load_supervision_tables(CALIBRATION)
    halves = calibration_halves(
        tables["image_summary"],
        float(aggregation["calibration_halves"]["cal_a_share"]),
        int(aggregation["seed"]),
    )
    ids_b = halves.index[halves == "cal_b"]
    calibrated_b = apply_box_rules(
        pipeline.calibrator.apply(subset(load_scores(CALIBRATION), ids_b)), aggregation
    )
    from alce.object_errors.commands import _read_ground_truth

    truth_b = _read_ground_truth()
    truth_b = truth_b[truth_b["image_id"].isin(set(ids_b))]
    workflow_values = load_configuration("v5/workflow")
    locked_routes = routes_of(data.base)
    report = {}
    for name, parameters in _sensitivity_settings(data).items():
        if only and name not in only:
            continue
        _log(f"sensitivity {name}")
        context_b = make_context(
            "cal_b",
            calibrated_b,
            subset_tables(tables, ids_b),
            data.sizes,
            truth_b,
            data.buckets,
            parameters,
        )
        context_val = make_context(
            VALIDATION,
            data.context.calibrated,
            data.context.tables,
            data.sizes,
            data.ground_truth,
            data.buckets,
            parameters,
        )
        efforts, thresholds, _ = tune_efforts(
            context_b.tables,
            context_b.size_counts,
            parameters,
            workflow_values["effort_tuning"],
            workflow_values["confidence_flag_baseline"],
        )
        p1 = {"efforts": efforts, "thresholds": thresholds, "best_constant": None}
        grid = rule["targeted_retune_grid"]
        tuning = {
            (float(g), float(v)): mean_policy_objective(
                data.configuration(context_b, parameters, p1, float(g), float(v))
            )
            for g in grid["glance"]
            for v in grid["verify"]
        }
        glance, verify = min(tuning, key=tuning.get)
        on_b = data.configuration(context_b, parameters, p1, glance, verify, with_baselines=True)[
            "realized"
        ]
        constants = ["quick_review", "targeted_confidence", "full_review", "manual"]
        best = min(constants, key=lambda w: float(on_b[f"{w}__decision_objective"].mean()))
        result = data.configuration(
            context_val, parameters, p1, glance, verify, with_baselines=True
        )
        realized = result["realized"]
        routes = routes_of(result)
        objective = policy.picked(realized, routes, "decision_objective")
        errors = realized["error_object_count"].to_numpy(float)
        residual = policy.picked(realized, routes, "residual_errors")
        report[name] = {
            "efforts_retuned_on_cal_b": asdict(efforts),
            "targeted_glance_verify_on_cal_b": [glance, verify],
            "best_model_free_constant_on_cal_b": best,
            "route_shares": {
                k: _round(v) for k, v in pd.Series(routes).value_counts(normalize=True).items()
            },
            "manual_share": _round(np.mean(routes == "manual")),
            "routes_changed_vs_locked": _round(np.mean(routes != locked_routes)),
            "share_of_real_errors_left": _round(residual.sum() / max(errors.sum(), 1e-12)),
            "policy_mean_workload": _round(
                np.mean(policy.picked(realized, routes, "annotation_workload"))
            ),
            "policy_minus_best_constant": data.stats.difference(
                data.groups, objective, realized[f"{best}__decision_objective"].to_numpy(float)
            ),
            "policy_minus_always_targeted_model": data.stats.difference(
                data.groups,
                objective,
                realized["targeted_model__decision_objective"].to_numpy(float),
            ),
        }
    return {
        "settings": report,
        "note": "one assumption changed at a time; constant efforts, "
        "confidence thresholds and the targeted glance / verify re-tuned on cal-B for every "
        "setting (base included), then evaluated on estimator_val under the same setting.",
    }


# --- runner --------------------------------------------------------------------------------------


STEPS = (
    "decision",
    "equal-quality",
    "ablation",
    "effort-variants",
    "model-usefulness",
    "sensitivity",
    "resize",
)


def run_review(steps: list[str]) -> dict:
    data = load_review_data()
    check = context_check(data)
    write_report("context_check", {"context_check": check})
    if not check["identical"]:
        _log(f"WARNING: rebuilt context differs from the S5 lock: {check}")
    done = {}
    for step in steps:
        if step == "decision":
            write_report("decision", decision_decomposition(data))
        elif step == "equal-quality":
            report, per_image = equal_quality(data)
            write_report("equal_quality", report)
            per_image.to_parquet(
                review_directory() / "equal_quality_per_image.parquet", index=False
            )
        elif step == "ablation":
            write_report("ablation", ablation(data))
        elif step == "effort-variants":
            write_report("effort_variants", effort_variants(data))
        elif step == "model-usefulness":
            write_report("model_usefulness", model_usefulness(data))
        elif step == "resize":
            write_report("resize", resize_stability())
        elif step == "sensitivity":
            write_report("sensitivity", sensitivity(data))
        else:
            raise ValueError(f"unknown step {step}")
        done[step] = True
    return {"context_check": check, "steps": done}


# --- V2: are the model outputs useful to a reviewer? ---------------------------------------------


def ranking_usefulness(data: ReviewData) -> dict:
    """Errors a reviewer catches when checking the top boxes of an image ranked by head A,
    by detector confidence or at random (GT error labels, estimator_val)."""
    from alce.object_errors.severity import SeveritySettings, entry_weights

    boxes = data.context.calibrated["prelabels"].copy()
    tables = data.context.tables
    weights = entry_weights(
        data.context.entries,
        tables["prelabel_errors"],
        tables["missing_objects"],
        data.ground_truth,
        SeveritySettings.from_configuration(),
        data.buckets,
    )
    entries = data.context.entries
    is_box = (entries["item_kind"] == ITEM_PRELABEL).to_numpy()
    weight_of = pd.Series(
        weights[is_box],
        index=pd.MultiIndex.from_arrays(
            [entries.loc[is_box, "image_id"], entries.loc[is_box, "item_key"].astype("int64")]
        ),
    )
    keys = pd.MultiIndex.from_arrays([boxes["image_id"], boxes["pred_id"].astype("int64")])
    boxes["severity_weight"] = weight_of.reindex(keys).fillna(0.0).to_numpy(float)
    boxes["is_error"] = boxes["is_error_object"].fillna(False).astype(bool)
    random = np.random.default_rng(int(data.settings["seed"])).random(len(boxes))
    scorers = {
        "head_a (1 - P(no error))": 1.0
        - (1.0 - boxes["p_delete"])
        * (1.0 - boxes["p_resize_given_keep"])
        * (1.0 - boxes["p_relabel_given_keep"]),
        "head_a p_delete only": boxes["p_delete"],
        "confidence (lowest first)": -boxes["confidence"],
        "random": pd.Series(random, index=boxes.index),
        "oracle (GT, ceiling)": boxes["severity_weight"] + boxes["is_error"].astype(float),
    }
    total_errors = boxes["is_error"].sum()
    total_weight = boxes["severity_weight"].sum()
    report = {}
    for name, score in scorers.items():
        frame = boxes.assign(score=np.asarray(score, float)).sort_values(
            ["image_id", "score"], ascending=[True, False]
        )
        position = frame.groupby("image_id").cumcount().to_numpy()
        size = frame.groupby("image_id")["pred_id"].transform("size").to_numpy()
        entry = {}
        for share in (0.1, 0.25, 0.5):
            top = position < np.ceil(share * size)
            entry[f"errors_caught_checking_top_{share}"] = _round(
                frame.loc[top, "is_error"].sum() / total_errors
            )
            entry[f"weighted_errors_caught_checking_top_{share}"] = _round(
                frame.loc[top, "severity_weight"].sum() / total_weight
            )
        for k in (1, 3, 5):
            eligible = size >= k
            top = (position < k) & eligible
            images = frame.loc[top, "image_id"].nunique()
            entry[f"precision_at_{k}"] = _round(
                frame.loc[top, "is_error"].sum() / max(k * images, 1)
            )
        report[name] = entry
    report["base_error_rate_of_prelabels"] = _round(total_errors / len(boxes))
    return report


def empty_region_causes(data: ReviewData) -> dict:
    """What lies under the B2 regions of the locked configuration: a missed GT object, an
    already labelled GT object, a detector candidate without any GT (possible GT omission), or
    nothing."""
    regions = data.base["kept_regions"][
        ["image_id", "region_key", "x1", "y1", "x2", "y2", "expected_objects"]
    ]

    def centres_inside(points: pd.DataFrame) -> set:
        joined = regions.merge(points, on="image_id")
        inside = joined[
            (joined["cx"] >= joined["x1"])
            & (joined["cx"] <= joined["x2"])
            & (joined["cy"] >= joined["y1"])
            & (joined["cy"] <= joined["y2"])
        ]
        return set(zip(inside["image_id"], inside["region_key"], strict=True))

    def centres(frame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "image_id": frame["image_id"],
                "cx": (frame["x1"] + frame["x2"]) / 2,
                "cy": (frame["y1"] + frame["y2"]) / 2,
            }
        )

    missing = data.context.tables["missing_objects"]
    truth = data.ground_truth
    candidates = data.context.tables["candidates"]
    no_truth = candidates[
        (candidates["maximum_iou_with_labeled_ground_truth"].fillna(0) < 0.1)
        & (candidates["maximum_iou_with_missing_ground_truth"].fillna(0) < 0.1)
    ]
    has_missing = centres_inside(centres(missing))
    has_truth = centres_inside(centres(truth))
    has_candidate = centres_inside(centres(no_truth))
    keys = list(zip(regions["image_id"], regions["region_key"], strict=True))
    causes = []
    for key in keys:
        if key in has_missing:
            causes.append("contains a missed GT object")
        elif key in has_truth:
            causes.append("over an already labelled GT object")
        elif key in has_candidate:
            causes.append("detector candidate without GT (possible GT omission)")
        else:
            causes.append("background (nothing found)")
    shares = pd.Series(causes).value_counts(normalize=True)
    mass = (
        regions.assign(cause=causes).groupby("cause")["expected_objects"].sum()
        / regions["expected_objects"].sum()
    )
    return {
        "regions": len(regions),
        "regions_per_image": _round(len(regions) / len(data.image_ids)),
        "share_of_regions": {k: _round(v) for k, v in shares.items()},
        "share_of_region_expected_objects": {k: _round(v) for k, v in mass.items()},
        "note": "centre-in-region test; a candidate 'without GT' has IoU < 0.1 with every GT box",
    }


def model_usefulness(data: ReviewData) -> dict:
    return {"ranking": ranking_usefulness(data), "b2_regions": empty_region_causes(data)}


# --- V4: input-size stability --------------------------------------------------------------------


RESIZE_COLUMNS = (
    "prelabel_count",
    "expected_add",
    "expected_delete",
    "expected_ground_truth",
    "predicted_correction_cost",
    "predicted_effort_score",
    "predicted_pqs",
)


def resize_stability(device: str = "cpu") -> dict:
    """Live detector + locked engine on resized copies of estimator_val images (no GT read)."""
    import tempfile
    from pathlib import Path

    from PIL import Image

    from alce.object_errors.commands import _read_manifest, local_image_path
    from alce.service.v5_api import V5Service

    values = review_settings()
    rule = values["resize"]
    service = V5Service.from_artifacts(device)
    manifest = _read_manifest().set_index("image_id")
    reference = pd.read_parquet(
        resolve_path("experiments") / "v5" / "p5_lock" / "per_image_estimator_val.parquet"
    )
    available = [
        image_id
        for image_id in sorted(reference["image_id"])
        if local_image_path(manifest.loc[image_id, "path"]).is_file()
    ]
    random = np.random.default_rng(int(values["seed"]))
    image_ids = sorted(random.choice(available, int(rule["images"]), replace=False))
    sizes = [(1280, 720), *[tuple(int(v) for v in size) for size in rule["sizes"]]]
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        for image_id in image_ids:
            source = local_image_path(manifest.loc[image_id, "path"])
            with Image.open(source) as image:
                image = image.convert("RGB")
                for width, height in sizes:
                    if (width, height) == image.size:
                        path = source
                    else:
                        path = Path(directory) / f"{image_id}_{width}x{height}.jpg"
                        image.resize((width, height), Image.BILINEAR).save(
                            path, quality=int(rule["jpeg_quality"])
                        )
                    predictions = service.detector([path], [image_id])[0]
                    frame = pd.DataFrame(
                        {"image_id": [image_id], "width": [width], "height": [height]}
                    )
                    scored = service.pipeline.score(predictions, frame)
                    row = scored["per_image"].loc[image_id]
                    rows.append(
                        {
                            "image_id": image_id,
                            "size": f"{width}x{height}",
                            **{c: float(row[c]) for c in RESIZE_COLUMNS},
                            "route": str(row["route__cost_sensitive"]),
                            "effort_level": str(row["predicted_effort_level_original"]),
                        }
                    )
            _log(f"resize {len(rows) // len(sizes)}/{len(image_ids)}")
    frame = pd.DataFrame(rows)
    base = frame[frame["size"] == "1280x720"].set_index("image_id")
    report = {}
    for size, part in frame[frame["size"] != "1280x720"].groupby("size"):
        part = part.set_index("image_id").reindex(base.index)
        entry = {
            "route_agreement": _round(np.mean(part["route"] == base["route"])),
            "effort_level_agreement": _round(np.mean(part["effort_level"] == base["effort_level"])),
        }
        for column in RESIZE_COLUMNS:
            difference = part[column] - base[column]
            entry[column] = {
                "mean_difference": _round(difference.mean()),
                "median_absolute_difference": _round(difference.abs().median()),
                "p90_absolute_difference": _round(difference.abs().quantile(0.9)),
                "spearman_with_1280x720": _round(
                    part[column].corr(base[column], method="spearman")
                ),
            }
        report[size] = entry
    cached = reference.set_index("image_id").reindex(base.index)
    report["live_1280x720_vs_cached_p5_lock"] = {
        "route_agreement": _round(np.mean(cached["route__cost_sensitive"] == base["route"])),
        "effort_score_max_absolute_difference": _round(
            np.abs(
                effort_score(
                    correction_ratio(
                        cached["predicted_correction_cost"],
                        cached["expected_ground_truth"],
                        service.pipeline.parameters.create,
                    )
                )
                - base["predicted_effort_score"]
            ).max()
        ),
    }
    directory = review_directory()
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(directory / "resize_per_image.parquet", index=False)
    return {
        "images": len(image_ids),
        "device": device,
        "sizes": report,
        "note": "plain resize (aspect changes for 1085 x 717), JPEG re-encoded; reference is "
        "the live run on the original 1280 x 720 file. Size / aspect stability only.",
    }
