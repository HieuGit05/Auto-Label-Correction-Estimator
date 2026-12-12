"""V5 quality-constrained decision: feasibility stage (exploratory, v5/quality_constrained).

Question: choose per image one option (workflow x discrete effort) so that the dataset reaches a
target severity-weighted residual error rate with the least simulated workload.

    minimize  sum_i W_i(k_i)   subject to   sum_i R_i(k_i) <= target x sum_i O_i

Lagrangian: for a multiplier mu, every image takes argmin_k W_i(k) + mu R_i(k); the smallest mu
whose solution meets the target is feasible, and max_mu [sum_i min_k (W + mu R) - mu target O] is
a lower bound of the optimum, so the reported gap bounds the loss of the Lagrangian solution with
discrete options (it is the LP relaxation of the multiple-choice knapsack).

E3  one detection rule for the predicted and the realized side (region checks credit every
    unboxed object whose centre lies in a checked region; nothing else is flagged)
E1  oracle ceiling: per-image choice with the realized (GT) W and R, against the best single
    option for every image
E4  pilot: the same choice with predicted W and R (locked heads, GT-free); mu calibrated on cal-B
    (point and bootstrap upper bound), realized quality and workload on estimator_val

Every second is a simulated cost of the V5 workflow model; final_test is not read.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alce.configuration import load_configuration, resolve_path
from alce.object_errors.aggregation_experiment import (
    Statistics,
    make_context,
    predicted_configuration,
    subset,
    subset_tables,
)
from alce.object_errors.box_rules import apply_box_rules
from alce.object_errors.head_calibration import CAL_B, calibration_halves
from alce.object_errors.workflow_cost import ITEM_PRELABEL, SIZE_BUCKETS

VALIDATION, CALIBRATION, FINAL_TEST = "estimator_val", "calibration", "final_test"
QUICK_REVIEW, CORRECTION, MANUAL = "quick_review", "correction", "manual_annotation"


def _log(message: str) -> None:
    print(f"[v5-qc] {message}", flush=True)


def _round(value, digits: int = 4):
    if value is None:
        return None
    value = float(value)
    return None if not np.isfinite(value) else round(value, digits)


def qc_settings() -> dict:
    return load_configuration("v5/quality_constrained")


# --- option menu ---------------------------------------------------------------------------------


def option_menu(settings: dict) -> pd.DataFrame:
    menu = settings["menu"]
    rows = []
    for search in menu["search_seconds"]:
        for check in menu["box_check_seconds"]:
            rows.append(("uniform_review", float(search), float(check), 0, 0.0))
            for regions in menu["region_counts"]:
                for seconds in menu["region_seconds"]:
                    rows.append(
                        (
                            "region_guided_review",
                            float(search),
                            float(check),
                            int(regions),
                            float(seconds),
                        )
                    )
    for search in menu["manual_search_seconds"]:
        rows.append(("manual", float(search), 0.0, 0, 0.0))
    frame = pd.DataFrame(rows, columns=["family", "search", "check", "regions", "region_seconds"])
    quick = (
        (frame["family"] == "uniform_review")
        & (frame["search"] <= float(menu["quick_review_maximum_search_seconds"]))
        & (frame["check"] <= float(menu["quick_review_maximum_box_check_seconds"]))
    )
    frame["decision"] = np.where(
        frame["family"] == "manual", MANUAL, np.where(quick, QUICK_REVIEW, CORRECTION)
    )
    return frame


# --- entry tables (one structure for the predicted and the realized side) -------------------------


@dataclass
class EntryTable:
    """Error entries of one split in one structure. weight = severity-weighted error objects
    behind the entry; centre NaN = not locatable (never covered by a region)."""

    index: pd.Index
    codes: np.ndarray
    is_box: np.ndarray
    fix: np.ndarray
    weight: np.ndarray
    critical: np.ndarray
    size: np.ndarray
    centre_x: np.ndarray
    centre_y: np.ndarray
    prelabels: np.ndarray
    manual_sizes: np.ndarray  # images x 3, objects per size bucket
    manual_weighted_sizes: np.ndarray
    manual_critical_sizes: np.ndarray


def _per_image(table: EntryTable, values) -> np.ndarray:
    return np.bincount(table.codes, weights=np.asarray(values, float), minlength=len(table.index))


def realized_table(split) -> tuple[EntryTable, np.ndarray]:
    """GT entries (severity weights) and the weighted GT objects per image."""
    from alce.object_errors.review_analysis import QualityModel

    model = QualityModel(split)
    entries = model.entries
    table = EntryTable(
        model.index,
        model.codes,
        model.is_box,
        model.fix,
        np.asarray(model.weight, float),
        model.critical,
        model.size,
        entries["center_x"].to_numpy(float),
        entries["center_y"].to_numpy(float),
        model.prelabels,
        model.sizes.to_numpy(float),
        model.weighted_sizes.to_numpy(float),
        model.critical_sizes.to_numpy(float),
    )
    return table, model.weighted_objects


def predicted_table(
    pipeline, image_ids: pd.Index, calibrated: dict, prediction: dict
) -> EntryTable:
    """GT-free expected entries with predicted severity weights (locked priors)."""
    priors = pipeline.severity_priors
    index = pd.Index(image_ids)
    entries = prediction["expected_entries"].copy()
    boxes = pipeline.box_frame(calibrated)
    candidates = calibrated["candidates"]
    regions = prediction["kept_regions"]
    box_keys = pd.MultiIndex.from_arrays([boxes["image_id"], boxes["pred_id"].astype("int64")])
    candidate_keys = pd.MultiIndex.from_arrays(
        [candidates["image_id"], candidates["pred_id"].astype("int64")]
    )
    region_keys = pd.MultiIndex.from_arrays(
        [regions["image_id"], regions["region_key"].astype("int64")]
    )
    severity = pd.Series(boxes["expected_severity"].to_numpy(float), index=box_keys)
    candidate_weight = pd.Series(
        priors.object_weight(candidates["class_id"], candidates["size_bucket"]),
        index=candidate_keys,
    )
    candidate_x = pd.Series(
        ((candidates["x1"] + candidates["x2"]) / 2).to_numpy(float), index=candidate_keys
    )
    candidate_y = pd.Series(
        ((candidates["y1"] + candidates["y2"]) / 2).to_numpy(float), index=candidate_keys
    )
    region_x = pd.Series(regions["peak_x"].to_numpy(float), index=region_keys)
    region_y = pd.Series(regions["peak_y"].to_numpy(float), index=region_keys)
    keys = pd.MultiIndex.from_arrays([entries["image_id"], entries["item_key"].astype("int64")])
    kind = entries["item_kind"].to_numpy()
    mass = entries["object_weight"].to_numpy(float)
    is_box = kind == ITEM_PRELABEL
    is_candidate = kind == "candidate"
    is_region = (kind == "region") & (entries["item_key"].to_numpy() >= 0)
    weight = np.where(
        is_box,
        severity.reindex(keys).to_numpy(float),
        np.where(
            is_candidate,
            candidate_weight.reindex(keys).to_numpy(float),
            priors.region_target_weight,
        )
        * mass,
    )
    centre_x = np.where(
        is_candidate,
        candidate_x.reindex(keys).to_numpy(float),
        np.where(is_region, region_x.reindex(keys).to_numpy(float), np.nan),
    )
    centre_y = np.where(
        is_candidate,
        candidate_y.reindex(keys).to_numpy(float),
        np.where(is_region, region_y.reindex(keys).to_numpy(float), np.nan),
    )
    centre_x[is_box] = np.nan
    centre_y[is_box] = np.nan
    if np.isnan(weight).any():
        raise ValueError("predicted entries without a severity weight")
    # manual: expected objects per size (kept pre-labels, B1 mass, B2 share) and their weights
    prelabels = calibrated["prelabels"]
    keep = 1.0 - prelabels["p_delete"].to_numpy(float)
    prelabel_weight = priors.object_weight(prelabels["class_id"], prelabels["size_bucket"])
    region_size = pipeline.aggregation["regions"]["size_bucket"]
    share = prediction["counts"]["expected_add_region_share"].reindex(index, fill_value=0.0)
    parts = [
        pd.DataFrame(
            {
                "image_id": prelabels["image_id"],
                "size": prelabels["size_bucket"],
                "n": keep,
                "w": keep * prelabel_weight,
            }
        ),
        pd.DataFrame(
            {
                "image_id": candidates["image_id"],
                "size": candidates["size_bucket"],
                "n": candidates["p_missing"].to_numpy(float),
                "w": candidates["p_missing"].to_numpy(float) * candidate_weight.to_numpy(float),
            }
        ),
        pd.DataFrame(
            {
                "image_id": share.index,
                "size": region_size,
                "n": share.to_numpy(float),
                "w": share.to_numpy(float) * priors.region_target_weight,
            }
        ),
    ]
    frame = pd.concat(parts, ignore_index=True)
    counts = frame.pivot_table(
        index="image_id", columns="size", values=["n", "w"], aggfunc="sum"
    ).fillna(0.0)

    def by_size(value):
        return (
            counts[value]
            .reindex(index, fill_value=0.0)
            .reindex(columns=list(SIZE_BUCKETS), fill_value=0.0)
            .to_numpy(float)
        )

    codes = index.get_indexer(entries["image_id"])
    if (codes < 0).any():
        raise ValueError("predicted entries of an image outside the split")
    return EntryTable(
        index,
        codes,
        is_box,
        entries["fix_cost"].to_numpy(float),
        weight,
        np.zeros(len(entries)),
        entries["size_bucket"].to_numpy(object),
        centre_x,
        centre_y,
        prediction["expectations"]["prelabel_count"].reindex(index).to_numpy(float),
        by_size("n"),
        by_size("w"),
        np.zeros((len(index), 3)),
    )


def coverage(table: EntryTable, regions: pd.DataFrame, top: int) -> tuple[np.ndarray, np.ndarray]:
    """Area of the smallest of the image's top regions containing each entry's centre (NaN:
    none) and the number of regions used per image. Regions are GT-free (model output)."""
    ranked = regions.sort_values(["image_id", "expected_objects"], ascending=[True, False])
    ranked = ranked[ranked.groupby("image_id").cumcount() < top]
    used = ranked.groupby("image_id").size().reindex(table.index, fill_value=0).to_numpy(float)
    area = np.full(len(table.codes), np.nan)
    locatable = np.flatnonzero(~np.isnan(table.centre_x))
    if len(locatable) == 0 or len(ranked) == 0:
        return area, used
    points = pd.DataFrame(
        {
            "row": locatable,
            "image_id": np.asarray(table.index)[table.codes[locatable]],
            "x": table.centre_x[locatable],
            "y": table.centre_y[locatable],
        }
    )
    joined = points.merge(
        ranked[["image_id", "x1", "y1", "x2", "y2", "area_fraction"]], on="image_id"
    )
    inside = joined[
        (joined["x"] >= joined["x1"])
        & (joined["x"] <= joined["x2"])
        & (joined["y"] >= joined["y1"])
        & (joined["y"] <= joined["y2"])
    ]
    smallest = inside.groupby("row")["area_fraction"].min()
    area[smallest.index.to_numpy()] = smallest.to_numpy(float)
    return area, used


@dataclass
class OptionValues:
    workload: np.ndarray  # options x images
    residual: np.ndarray  # severity-weighted residual errors
    critical: np.ndarray


def evaluate_menu(
    table: EntryTable, regions: pd.DataFrame, menu: pd.DataFrame, parameters
) -> OptionValues:
    count = len(table.index)
    box, missing = table.is_box, ~table.is_box
    box_parts, search_parts = {}, {}
    for check in menu["check"].unique():
        detection = parameters.box_detection(np.full(box.sum(), check), table.size[box])
        rows = table.codes[box]
        box_parts[check] = (
            np.bincount(rows, table.fix[box] * detection, count),
            np.bincount(rows, table.weight[box] * (1 - detection), count),
            np.bincount(rows, table.critical[box] * (1 - detection), count),
        )
    coverages = {0: (np.full(len(table.codes), np.nan), np.zeros(count))}
    for top in menu["regions"].unique():
        if top > 0:
            coverages[top] = coverage(table, regions, int(top))
    rows = table.codes[missing]
    for (search, top, seconds), _ in menu.groupby(["search", "regions", "region_seconds"]):
        area = coverages[top][0][missing]
        effort = np.where(
            np.isnan(area), search, search + seconds / np.where(np.isnan(area), 1.0, area)
        )
        detection = parameters.search_detection(effort, table.size[missing])
        search_parts[(search, top, seconds)] = (
            np.bincount(rows, table.fix[missing] * detection, count),
            np.bincount(rows, table.weight[missing] * (1 - detection), count),
            np.bincount(rows, table.critical[missing] * (1 - detection), count),
        )
    workload = np.zeros((len(menu), count))
    residual = np.zeros((len(menu), count))
    critical = np.zeros((len(menu), count))
    for position, option in enumerate(menu.itertuples()):
        if option.family == "manual":
            detection = parameters.search_detection(np.full(3, option.search), list(SIZE_BUCKETS))
            workload[position] = option.search + parameters.create * (
                table.manual_sizes @ detection
            )
            residual[position] = table.manual_weighted_sizes @ (1 - detection)
            critical[position] = table.manual_critical_sizes @ (1 - detection)
            continue
        box_correction, box_residual, box_critical = box_parts[option.check]
        found, left, critical_left = search_parts[
            (option.search, option.regions, option.region_seconds)
        ]
        used = coverages[option.regions][1]
        workload[position] = (
            option.search
            + option.check * table.prelabels
            + option.region_seconds * used
            + box_correction
            + found
        )
        residual[position] = box_residual + left
        critical[position] = box_critical + critical_left
    return OptionValues(workload, residual, critical)


# --- Lagrangian choice ---------------------------------------------------------------------------


def multipliers(settings: dict) -> np.ndarray:
    grid = settings["lagrange_multiplier_grid"]
    return np.logspace(np.log10(grid["minimum"]), np.log10(grid["maximum"]), int(grid["points"]))


def choices(predicted: OptionValues, grid: np.ndarray) -> np.ndarray:
    """Chosen option per image for every multiplier (multipliers x images)."""
    return np.vstack(
        [np.argmin(predicted.workload + mu * predicted.residual, axis=0) for mu in grid]
    )


def picked(values: np.ndarray, choice: np.ndarray) -> np.ndarray:
    return np.take_along_axis(values, choice[None, :], axis=0)[0]


def group_bootstrap_rates(
    residual_by_mu: np.ndarray, objects: np.ndarray, groups, resamples: int, seed: int
) -> np.ndarray:
    """Upper bootstrap distribution of the pooled rate for every multiplier (resamples x mu)."""
    codes, unique = pd.factorize(pd.Series(groups))
    group_residual = np.vstack(
        [np.bincount(codes, r, len(unique)) for r in residual_by_mu]
    )  # mu x G
    group_objects = np.bincount(codes, objects, len(unique))
    random = np.random.default_rng(seed)
    draws = random.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=resamples)
    return (draws @ group_residual.T) / (draws @ group_objects)[:, None]


def calibrate(
    predicted: OptionValues, realized: OptionValues, objects, groups, target, grid, settings
) -> dict:
    """Smallest multiplier whose realized pooled rate meets the target (point) and whose bootstrap
    upper bound meets it (conservative). Realized = GT of the calibration split."""
    chosen = choices(predicted, grid)
    residual = np.vstack([picked(realized.residual, c) for c in chosen])
    rate = residual.sum(axis=1) / objects.sum()
    boot = settings["bootstrap"]
    upper = np.quantile(
        group_bootstrap_rates(residual, objects, groups, int(boot["resamples"]), int(boot["seed"])),
        float(settings["calibration_confidence"]),
        axis=0,
    )

    def first(mask):
        positions = np.flatnonzero(mask)
        return None if len(positions) == 0 else float(grid[positions[0]])

    return {"point": first(rate <= target), "conservative": first(upper <= target)}


def outcome(
    realized: OptionValues, choice: np.ndarray, objects: np.ndarray, menu: pd.DataFrame
) -> dict:
    workload = picked(realized.workload, choice)
    residual = picked(realized.residual, choice)
    critical = picked(realized.critical, choice)
    per_image = np.where(objects > 0, residual / np.where(objects > 0, objects, 1), np.nan)
    decisions = menu["decision"].to_numpy()[choice]
    families = menu["family"].to_numpy()[choice]
    return {
        "mean_workload": float(workload.mean()),
        "weighted_error_rate": float(residual.sum() / objects.sum()),
        "critical_missed_per_image": float(critical.mean()),
        "per_image_error_rate_quantiles_50_90_99": [
            _round(q) for q in np.nanquantile(per_image, [0.5, 0.9, 0.99])
        ],
        "decision_shares": {
            k: _round(v) for k, v in pd.Series(decisions).value_counts(normalize=True).items()
        },
        "family_shares": {
            k: _round(v) for k, v in pd.Series(families).value_counts(normalize=True).items()
        },
        "_workload": workload,
        "_residual": residual,
        "_choice": choice,
    }


def best_constant(realized: OptionValues, objects: np.ndarray, target: float) -> int | None:
    rates = realized.residual.sum(axis=1) / objects.sum()
    feasible = np.flatnonzero(rates <= target)
    if len(feasible) == 0:
        return None
    return int(feasible[np.argmin(realized.workload[feasible].mean(axis=1))])


def lagrangian_gap(realized: OptionValues, objects, target, grid) -> dict:
    """Upper bound (feasible Lagrangian solution) and dual lower bound of the exact optimum."""
    total = objects.sum()
    best_feasible, lower = np.inf, -np.inf
    for mu in grid:
        values = realized.workload + mu * realized.residual
        choice = np.argmin(values, axis=0)
        lower = max(lower, (values.min(axis=0).sum() - mu * target * total) / len(objects))
        if picked(realized.residual, choice).sum() <= target * total:
            best_feasible = min(best_feasible, picked(realized.workload, choice).mean())
    return {
        "feasible_mean_workload": _round(best_feasible),
        "dual_lower_bound": _round(lower),
        "gap": _round(best_feasible - lower),
    }


# --- splits --------------------------------------------------------------------------------------


@dataclass
class Split:
    name: str
    pipeline: object
    context: object
    scores: dict
    ground_truth: pd.DataFrame
    buckets: dict
    image_ids: pd.Index
    groups: np.ndarray
    sizes: pd.DataFrame

    @property
    def parameters(self):
        return self.pipeline.parameters

    def predict(self, calibrated: dict) -> dict:
        pipeline = self.pipeline
        return predicted_configuration(
            calibrated,
            self.sizes,
            pipeline.aggregation,
            pipeline.parameters,
            pipeline.p1,
            pipeline.side,
            pipeline.glance,
            pipeline.verify,
            pipeline.source,
        )


def load_split(name: str, pipeline, sizes, ground_truth_all, buckets) -> Split:
    from alce.object_errors.commands import load_supervision_tables
    from alce.object_errors.head_scoring import load_scores

    if name == VALIDATION:
        tables = load_supervision_tables(VALIDATION)
        scores = load_scores(VALIDATION)
    elif name == FINAL_TEST:
        # only inside final_test_access (load_supervision_tables refuses otherwise); the stored
        # P5 scores of the locked heads are reused, nothing is re-scored
        from alce.object_errors.final_evaluation import scores_directory

        tables = load_supervision_tables(FINAL_TEST)
        scores = load_scores(FINAL_TEST, scores_directory())
    else:
        all_tables = load_supervision_tables(CALIBRATION)
        aggregation = pipeline.aggregation
        halves = calibration_halves(
            all_tables["image_summary"],
            float(aggregation["calibration_halves"]["cal_a_share"]),
            int(aggregation["seed"]),
        )
        ids = halves.index[halves == CAL_B]
        tables = subset_tables(all_tables, ids)
        scores = subset(load_scores(CALIBRATION), ids)
    ids = set(tables["image_summary"]["image_id"])
    truth = ground_truth_all[ground_truth_all["image_id"].isin(ids)].reset_index(drop=True)
    calibrated = apply_box_rules(pipeline.calibrator.apply(scores), pipeline.aggregation)
    context = make_context(name, calibrated, tables, sizes, truth, buckets, pipeline.parameters)
    image_ids = pd.Index(sorted(ids), name="image_id")
    groups = context.summary.set_index("image_id")["group_id"].reindex(image_ids).to_numpy()
    return Split(name, pipeline, context, scores, truth, buckets, image_ids, groups, context.sizes)


# --- run -----------------------------------------------------------------------------------------


def run_feasibility() -> dict:
    from alce.object_errors.commands import _read_ground_truth, _read_manifest, git_commit
    from alce.object_errors.inference_engine import LockedPipeline
    from alce.object_errors.review_analysis import ablation_variants, calibration_half_a

    settings = qc_settings()
    pipeline = LockedPipeline.from_artifacts("cpu", load_models=False)
    sizes = _read_manifest()[["image_id", "width", "height"]]
    ground_truth = _read_ground_truth()
    buckets = load_configuration("v5/targets")["size_buckets"]
    menu = option_menu(settings)
    grid = multipliers(settings)
    stats = Statistics(int(settings["bootstrap"]["resamples"]), int(settings["bootstrap"]["seed"]))
    splits = {
        name: load_split(name, pipeline, sizes, ground_truth, buckets)
        for name in (CALIBRATION, VALIDATION)
    }
    realized, objects, tables = {}, {}, {}
    for name, split in splits.items():
        table, objects[name] = realized_table(split)
        tables[name] = table
        locked_prediction = split.predict(split.context.calibrated)
        realized[name] = evaluate_menu(
            table, locked_prediction["kept_regions"], menu, pipeline.parameters
        )
        _log(f"{name}: {len(split.image_ids)} images, {len(menu)} options")
    validation = splits[VALIDATION]
    targets = [float(t) for t in settings["weighted_error_rate_targets"]]
    report = {
        "version": settings["version"],
        "exploratory": True,
        "git_commit": git_commit(),
        "final_test_read": False,
        "cost_unit": "simulated seconds of the V5 workflow model (not measured human time)",
        "options": len(menu),
        "unreviewed_prelabels_weighted_error_rate": _round(
            tables[VALIDATION].weight.sum() / objects[VALIDATION].sum()
        ),
        "targets": {},
    }
    # predicted option values for every variant of the information ladder
    half = None
    predicted = {}
    for name, split in splits.items():
        if half is None:
            half = calibration_half_a(_ReviewShim(split))
        variants = ablation_variants(_ReviewShim(split), half)
        for variant in settings["variants"]:
            calibrated = variants[variant]
            prediction = split.predict(calibrated)
            table = predicted_table(split.pipeline, split.image_ids, calibrated, prediction)
            predicted[(name, variant)] = evaluate_menu(
                table, prediction["kept_regions"], menu, pipeline.parameters
            )
            _log(f"predicted {name} {variant}")
    for target in targets:
        entry = {}
        # E1: oracle ceiling and the best single option (both chosen with estimator_val GT)
        constant_val = best_constant(realized[VALIDATION], objects[VALIDATION], target)
        oracle = calibrate(
            realized[VALIDATION],
            realized[VALIDATION],
            objects[VALIDATION],
            validation.groups,
            target,
            grid,
            settings,
        )
        oracle_choice = np.argmin(
            realized[VALIDATION].workload + oracle["point"] * realized[VALIDATION].residual, axis=0
        )
        oracle_outcome = outcome(realized[VALIDATION], oracle_choice, objects[VALIDATION], menu)
        no_manual = menu["family"].to_numpy() != "manual"
        restricted = OptionValues(
            *(
                np.where(no_manual[:, None], v, np.inf if k == 0 else 0)
                for k, v in enumerate(
                    (
                        realized[VALIDATION].workload,
                        realized[VALIDATION].residual,
                        realized[VALIDATION].critical,
                    )
                )
            )
        )
        oracle_no_manual = calibrate(
            restricted, restricted, objects[VALIDATION], validation.groups, target, grid, settings
        )
        constant_outcome = outcome(
            realized[VALIDATION],
            np.full(len(validation.image_ids), constant_val),
            objects[VALIDATION],
            menu,
        )
        entry["E1_oracle"] = {
            "best_single_option": {**_describe(menu, constant_val), **_public(constant_outcome)},
            "per_image_oracle": _public(oracle_outcome),
            "per_image_oracle_without_manual_mean_workload": _round(
                picked(
                    realized[VALIDATION].workload,
                    np.argmin(
                        restricted.workload + oracle_no_manual["point"] * restricted.residual,
                        axis=0,
                    ),
                ).mean()
            )
            if oracle_no_manual["point"]
            else None,
            "ceiling_saving_vs_single_option": stats.difference(
                validation.groups, oracle_outcome["_workload"], constant_outcome["_workload"]
            ),
            "lagrangian_gap": lagrangian_gap(
                realized[VALIDATION], objects[VALIDATION], target, grid
            ),
        }
        # constant chosen on cal-B (model-free baseline that a deployment could use)
        constant_b = best_constant(realized[CALIBRATION], objects[CALIBRATION], target)
        constant_b_outcome = outcome(
            realized[VALIDATION],
            np.full(len(validation.image_ids), constant_b),
            objects[VALIDATION],
            menu,
        )
        entry["E4_constant_from_cal_b"] = {
            **_describe(menu, constant_b),
            **_public(constant_b_outcome),
        }
        # E4: predicted choice, multiplier calibrated on cal-B
        pilot = {}
        for variant in settings["variants"]:
            mu = calibrate(
                predicted[(CALIBRATION, variant)],
                realized[CALIBRATION],
                objects[CALIBRATION],
                splits[CALIBRATION].groups,
                target,
                grid,
                settings,
            )
            result = {"multiplier_cal_b": mu}
            for mode in ("point", "conservative"):
                if mu[mode] is None:
                    result[mode] = "target not reached on cal-B"
                    continue
                choice = np.argmin(
                    predicted[(VALIDATION, variant)].workload
                    + mu[mode] * predicted[(VALIDATION, variant)].residual,
                    axis=0,
                )
                values = outcome(realized[VALIDATION], choice, objects[VALIDATION], menu)
                result[mode] = {
                    **_public(values),
                    "workload_minus_constant_from_cal_b": stats.difference(
                        validation.groups, values["_workload"], constant_b_outcome["_workload"]
                    ),
                    "share_of_oracle_saving_captured": _round(
                        (constant_b_outcome["_workload"].mean() - values["_workload"].mean())
                        / max(
                            constant_b_outcome["_workload"].mean()
                            - oracle_outcome["_workload"].mean(),
                            1e-9,
                        )
                    ),
                    "manual_detection": _manual_detection(
                        values["_choice"], oracle_outcome["_choice"], menu
                    ),
                }
            pilot[variant] = result
        entry["E4_predicted"] = pilot
        report["targets"][str(target)] = entry
        _log(f"target {target} done")
    directory = resolve_path("experiments") / settings["output"]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "feasibility.json").write_text(
        json.dumps(report, indent=1, default=float), encoding="utf-8"
    )
    return report


class _ReviewShim:
    """The attributes review_analysis helpers read, for any split."""

    def __init__(self, split: Split):
        self.pipeline = split.pipeline
        self.scores = split.scores
        self.context = split.context
        self.ground_truth = split.ground_truth
        self.buckets = split.buckets
        self.image_ids = split.image_ids
        self.parameters = split.pipeline.parameters


def _describe(menu: pd.DataFrame, position) -> dict:
    if position is None:
        return {"option": "no single option reaches the target"}
    row = menu.iloc[int(position)]
    return {"option": {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}}


def _public(values: dict) -> dict:
    return {
        k: (_round(v) if isinstance(v, float) else v)
        for k, v in values.items()
        if not k.startswith("_")
    }


def _manual_detection(choice: np.ndarray, oracle_choice: np.ndarray, menu: pd.DataFrame) -> dict:
    manual = menu["family"].to_numpy() == "manual"
    predicted, truth = manual[choice], manual[oracle_choice]
    return {
        "oracle_manual_images": int(truth.sum()),
        "predicted_manual_images": int(predicted.sum()),
        "precision": _round(np.mean(truth[predicted])) if predicted.any() else None,
        "recall": _round(np.mean(predicted[truth])) if truth.any() else None,
    }
