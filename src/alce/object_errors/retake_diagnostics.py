"""P4.2 S0: retake-alignment diagnostics on the locked V5 artifacts.

Settings: configs/v5/retake_diagnostics.yaml.

Nothing here trains or locks a model, and the V5 baseline artifacts (P0-P4.1) are only read.
GT is used offline (targets and evaluation). estimator_val is a development split (not
independent); final_test is not read. The six diagnostics answer the questions of Gate 1:

  1. old formula      the pre-retake (V3 demo) effort number on the same images: does it rank
                      good images below bad ones, does it follow the object count?
  2. routes           routes per challenge group, mapped onto the three output decisions
  3. corruption boxes why the locked heads miss most synthetic corruptions (box level), and
                      whether the training data ever showed such boxes
  4. level thresholds prediction-side Low / Medium / High cut points tuned on cal-B (the GT
                      levels stay 0.2 / 0.6): a classification change, not a better estimate
  5. separability     can the current signals tell images without missed objects from images
                      with many (resolution), and where is the B2 count biased?
  6. recalibration    exploratory: does an extra isotonic map on the B2 share reduce the bias of
                      good images, and what does it cost on Dense Bad?
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from alce.configuration import load_configuration, resolve_path
from alce.estimators.probability_calibration import fit_isotonic_calibration
from alce.object_errors import baselines as b
from alce.object_errors.aggregation_experiment import VALIDATION, _round
from alce.object_errors.commands import (
    git_commit,
    load_box_features,
    load_supervision_tables,
    v5_experiment_path,
    write_json,
)
from alce.object_errors.effort_score import (
    LEVELS,
    EffortLevels,
    correction_ratio,
    effort_level,
    effort_score,
    level_metrics,
)
from alce.object_errors.followup_analysis import FollowupData, _bins, image_formula
from alce.object_errors.head_calibration import A_PARTS, HeadCalibration

TRAINING = "estimator_train"
CHANGE_KINDS = ("unchanged", "shifted", "relabelled", "injected")


def _log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


def diagnostics_settings() -> dict:
    return load_configuration("v5/retake_diagnostics")


# --- pure helpers ---------------------------------------------------------------------------------


def old_formula_cost(prelabel_count, add, delete, resize, relabel, profile: dict) -> np.ndarray:
    """Pre-retake effort (simulated seconds): scan + verify * N_pred + operation costs."""
    return (
        float(profile["scan"])
        + float(profile["verify"]) * np.asarray(prelabel_count, float)
        + float(profile["add"]) * np.asarray(add, float)
        + float(profile["delete"]) * np.asarray(delete, float)
        + float(profile["resize"]) * np.asarray(resize, float)
        + float(profile["relabel"]) * np.asarray(relabel, float)
    )


def decision_of(routes, mapping: dict) -> np.ndarray:
    """Internal workflow -> output decision; an unknown workflow is an error."""
    routes = np.asarray(routes, dtype=object)
    unknown = sorted(set(routes) - set(mapping))
    if unknown:
        raise ValueError(f"routes without a decision mapping: {unknown}")
    return np.array([mapping[route] for route in routes], dtype=object)


def tune_level_thresholds(
    predicted_score, observed_levels, quantile_step: float
) -> tuple[float, float, float]:
    """(medium_from, high_from, macro F1) maximizing macro F1 over predicted-score quantile
    pairs; ties keep the first (lowest) pair in grid order."""
    predicted = np.asarray(predicted_score, float)
    observed = np.asarray(observed_levels)
    quantiles = np.arange(quantile_step, 1.0, quantile_step)
    grid = np.unique(np.quantile(predicted, quantiles))
    best = (np.nan, np.nan, -np.inf)
    for position, medium_from in enumerate(grid):
        for high_from in grid[position + 1 :]:
            levels = np.where(
                predicted >= high_from, "high", np.where(predicted >= medium_from, "medium", "low")
            )
            f1 = level_metrics(observed, levels)["macro_f1"]
            if f1 is not None and f1 > best[2] + 1e-12:
                best = (float(medium_from), float(high_from), float(f1))
    return best


def classify_levels(score, medium_from: float, high_from: float) -> np.ndarray:
    score = np.asarray(score, float)
    return np.where(score >= high_from, "high", np.where(score >= medium_from, "medium", "low"))


def oriented_auroc(labels, scores) -> dict:
    """AUROC of a score for a binary label and the direction in which the score separates."""
    value = b.safe_roc_auc(np.asarray(labels, bool), np.asarray(scores, float))
    if value is None:
        return {"auroc": None, "separation": None, "direction": None}
    return {
        "auroc": _round(value),
        "separation": _round(max(value, 1.0 - value)),
        "direction": "higher_for_positive" if value >= 0.5 else "lower_for_positive",
    }


def cross_fitted_isotonic(predicted, observed, groups, folds: int, seed: int) -> np.ndarray:
    """Out-of-fold isotonic map of observed on predicted (folds drawn over whole groups)."""
    predicted, observed = np.asarray(predicted, float), np.asarray(observed, float)
    groups = np.asarray(groups)
    unique = np.random.default_rng(seed).permutation(np.unique(groups))
    fold_of_group = {group: position % folds for position, group in enumerate(unique)}
    fold = np.array([fold_of_group[group] for group in groups])
    result = np.empty(len(predicted))
    for chosen in range(folds):
        held = fold == chosen
        mapping = fit_isotonic_calibration(
            predicted[~held], observed[~held], lower=0.0, upper=np.inf
        )
        result[held] = mapping(predicted[held])
    return result


def change_kind(natural: pd.DataFrame, corrupted: pd.DataFrame) -> pd.Series:
    """Per pre-label of a corrupted variant: unchanged / shifted / relabelled / injected,
    against the natural pre-labels of the same image (keyed by pred_id)."""
    reference = natural.set_index("pred_id")
    rows = corrupted.set_index("pred_id")
    known = rows.index.isin(reference.index)
    kinds = pd.Series("injected", index=rows.index, dtype=object)
    if known.any():
        own = rows[known]
        base = reference.loc[own.index]
        moved = ~np.isclose(
            own[["x1", "y1", "x2", "y2"]].to_numpy(float),
            base[["x1", "y1", "x2", "y2"]].to_numpy(float),
        ).all(axis=1)
        relabelled = own["class_id"].to_numpy(int) != base["class_id"].to_numpy(int)
        kinds[known] = np.where(relabelled, "relabelled", np.where(moved, "shifted", "unchanged"))
    return kinds


def box_iou(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Row-wise IoU of two (n, 4) box arrays."""
    width = np.minimum(first[:, 2], second[:, 2]) - np.maximum(first[:, 0], second[:, 0])
    height = np.minimum(first[:, 3], second[:, 3]) - np.maximum(first[:, 1], second[:, 1])
    intersection = np.clip(width, 0, None) * np.clip(height, 0, None)
    area = (first[:, 2] - first[:, 0]) * (first[:, 3] - first[:, 1])
    area_second = (second[:, 2] - second[:, 0]) * (second[:, 3] - second[:, 1])
    union = area + area_second - intersection
    return np.where(union > 0, intersection / np.where(union > 0, union, 1), 0.0)


# --- shared frames -----------------------------------------------------------------------------


def effort_frame_from(per_image: pd.DataFrame, data: FollowupData) -> pd.DataFrame:
    """Observed (GT) and predicted effort score of a P4 per-image table."""
    predicted = image_formula(
        per_image[["prelabel_count", *_component_columns()]].astype(float),
        data.parameters,
        data.false_positive_weight,
    )
    observed_ratio = correction_ratio(
        per_image["realized__correction_cost"],
        per_image["observed__ground_truth_count"],
        data.parameters.create,
    )
    return pd.DataFrame(
        {
            "observed_effort_score": effort_score(observed_ratio),
            "predicted_effort_score": predicted["effort_score"].to_numpy(),
            "predicted_correction_cost": predicted["correction_cost"].to_numpy(),
        },
        index=per_image.index,
    )


def _component_columns() -> list[str]:
    from alce.object_errors.followup_analysis import COMPONENT_COLUMNS

    return sum(COMPONENT_COLUMNS.values(), [])


def _group_auroc(data: FollowupData, low_group: str, high_group: str, scores: pd.Series) -> dict:
    from alce.object_errors.corruption_experiment import _auroc_with_interval

    low = data.mask(low_group)
    high = data.mask(high_group)
    chosen = low | high
    resamples, seed = data.stats.resamples, data.stats.seed
    return _auroc_with_interval(
        data.groups[chosen], high[chosen], scores.to_numpy(float)[chosen], resamples, seed
    )


# --- (1) old formula ------------------------------------------------------------------------------


def old_formula_report(data: FollowupData, settings: dict, effort: pd.DataFrame) -> dict:
    values = settings["old_formula"]
    profile = load_configuration("cost_profiles")["profiles"][values["cost_profile"]]
    frame = data.per_image
    scores = {
        "old_formula_observed": old_formula_cost(
            frame["observed__prelabel_count"],
            frame["observed__add_count"],
            frame["observed__delete_count"],
            frame[values["observed_resize_column"]],
            frame["observed__relabel_count"],
            profile,
        ),
        "old_formula_with_v5_components": old_formula_cost(
            frame["prelabel_count"],
            frame["expected_add"],
            frame["expected_delete"],
            frame["expected_resize"],
            frame["expected_relabel"],
            profile,
        ),
        "effort_score_observed": effort["observed_effort_score"].to_numpy(),
        "effort_score_predicted_v5": effort["predicted_effort_score"].to_numpy(),
    }
    count = frame["observed__ground_truth_count"].to_numpy(float)
    good = data.mask("natural_good")
    report = {
        "formula": (
            f"C_AI = {profile['scan']} + {profile['verify']} N_pred + {profile['add']} N_add + "
            f"{profile['delete']} N_delete + {profile['resize']} N_resize(IoU<0.85) + "
            f"{profile['relabel']} N_relabel (simulated seconds, profile {values['cost_profile']})"
        ),
        "scores": {},
    }
    for name, score in scores.items():
        series = pd.Series(score, index=frame.index)
        entry = {
            "pairs_auroc_high_group_scored_higher": {
                f"{low}_vs_{high}": _group_auroc(data, low, high, series)
                for low, high in values["good_bad_pairs"]
            },
            "good_images_spearman_with_gt_count": _round(
                pd.Series(score[good]).corr(pd.Series(count[good]), method="spearman")
            ),
            "group_medians": {
                group: _round(float(np.median(score[data.mask(group)])))
                for group in settings["challenge_groups"]
            },
        }
        report["scores"][name] = entry
    report["note"] = (
        "old_formula_observed is the pre-retake target recomputed from V5 supervision (GT counts, "
        "RESIZE at IoU < 0.85); old_formula_with_v5_components plugs V5 expected counts into it. "
        "AUROC = probability that an image of the high-effort group scores above one of the low "
        "group (group-bootstrap CI)."
    )
    return report


# --- (2) routes -----------------------------------------------------------------------------------


def route_report(data: FollowupData, settings: dict, effort: pd.DataFrame) -> dict:
    mapping = settings["decisions"]
    frame = data.per_image
    levels = effort_level(effort["observed_effort_score"], data.levels)
    report = {"decision_mapping": mapping, "routes": {}}
    for column in settings["route_columns"]:
        routes = frame[column].to_numpy(dtype=object)
        decisions = decision_of(routes, mapping)
        entry = {}
        for group in ["overall", *settings["challenge_groups"]]:
            mask = data.mask(group)
            entry[group] = {
                "images": int(mask.sum()),
                "workflow_share": {
                    k: _round(v)
                    for k, v in pd.Series(routes[mask]).value_counts(normalize=True).items()
                },
                "decision_share": {
                    k: _round(v)
                    for k, v in pd.Series(decisions[mask]).value_counts(normalize=True).items()
                },
            }
        crosstab = pd.crosstab(pd.Series(levels, name="observed_level"), pd.Series(decisions))
        entry["observed_effort_level_by_decision_counts"] = {
            level: {k: int(v) for k, v in crosstab.loc[level].items()}
            for level in LEVELS
            if level in crosstab.index
        }
        report["routes"][column] = entry
    report["note"] = (
        "Routes are those of the locked P4 policies (no change). Decisions are the display mapping "
        "of team-lead decision 6. Effort level (GT) and decision are separate outputs."
    )
    return report


# --- (3) corruption boxes ------------------------------------------------------------------------


def _score_prelabels(predictions: pd.DataFrame, sizes: pd.DataFrame, locked: dict) -> pd.DataFrame:
    """Locked head A + its cal-A calibration on every pre-label of the given pseudo-images."""
    import joblib

    from alce.object_errors.box_features import split_box_features
    from alce.object_errors.candidate_preprocessing import CandidateFilterParameters
    from alce.object_errors.corruption_experiment import PREDICTION_FIELDS
    from alce.object_errors.heads_experiment import model_directory

    threshold = float(load_configuration("detector")["predict"]["prelabel_confidence_threshold"])
    filter_parameters = CandidateFilterParameters.from_mapping(
        load_configuration("v5/targets")["candidates"]
    )
    features, _ = split_box_features(
        predictions[PREDICTION_FIELDS], sizes, threshold, filter_parameters
    )
    head_name = locked["selected_heads"]["object_error_head"]
    head = joblib.load(model_directory() / f"object_error_head_{head_name}.joblib")
    predicted = head.predict(features)
    calibrator = HeadCalibration.from_dict(locked["calibration_maps"])
    scored = features[
        [
            "image_id",
            "pred_id",
            "confidence",
            "class_id",
            "prelabel_maximum_iou_same_class",
            "prelabel_same_object_count",
        ]
    ].copy()
    for name in A_PARTS:
        scored[name] = calibrator.maps[name](predicted[name].to_numpy())
    scored["predicted_iou"] = predicted["predicted_iou"].clip(0.0, 1.0).to_numpy()
    return scored


def _kind_summary(rows: pd.DataFrame) -> dict:
    return {
        "boxes": int(len(rows)),
        "p_delete_mean": _round(rows["p_delete"].mean()),
        "p_relabel_given_keep_mean": _round(rows["p_relabel_given_keep"].mean()),
        "p_resize_given_keep_mean": _round(rows["p_resize_given_keep"].mean()),
        "predicted_iou_mean": _round(rows["predicted_iou"].mean()),
        "confidence_mean": _round(rows["confidence"].mean()),
    }


def corruption_box_report(data: FollowupData, settings: dict) -> dict:
    import json

    from alce.object_errors.corruption_experiment import NATURAL, build_variants, development_sample
    from alce.object_errors.followup_analysis import followup_settings
    from alce.object_errors.object_targets import ErrorSupervisionParameters

    followup = followup_settings()
    followup["controlled_corruption"] = {
        **followup["controlled_corruption"],
        "fractions": [float(v) for v in settings["corruption_boxes"]["fractions"]],
    }
    locked = json.loads(
        (resolve_path("models") / "v5" / "locked_protocol.json").read_text(encoding="utf-8")
    )
    threshold = float(load_configuration("detector")["predict"]["prelabel_confidence_threshold"])
    minimum_iou = ErrorSupervisionParameters.from_configuration().matching_minimum_iou
    summary = data.tables["image_summary"]
    image_ids = development_sample(
        summary,
        int(followup["controlled_corruption"]["development_images"]),
        int(followup["seed"]),
    )
    predictions, variants, sizes, truth_by_image = build_variants(
        image_ids, followup, threshold, minimum_iou
    )
    _log(f"corruption boxes: {len(variants)} variants")
    prelabels = predictions[predictions["is_prelabel"].astype(bool)]
    scored = _score_prelabels(predictions, sizes, locked)
    _log("corruption boxes: head A scored")
    boxes = prelabels.merge(
        scored.drop(columns=["confidence", "class_id"]), on=["image_id", "pred_id"]
    )
    index = variants.set_index("variant_id")
    boxes["source_image"] = index.loc[boxes["image_id"], "image_id"].to_numpy()
    boxes["operation"] = index.loc[boxes["image_id"], "operation"].to_numpy()
    boxes["fraction"] = index.loc[boxes["image_id"], "fraction"].to_numpy()
    natural = boxes[boxes["operation"] == NATURAL]
    natural_by_image = dict(tuple(natural.groupby("source_image")))
    errors = data.tables["prelabel_errors"].set_index(["image_id", "pred_id"])
    natural_keys = pd.MultiIndex.from_arrays([natural["source_image"], natural["pred_id"]])
    natural_labels = errors.reindex(natural_keys)
    natural = natural.assign(
        needs_delete=natural_labels["needs_delete"].to_numpy(bool),
        is_correct=(
            natural_labels["is_matched"].astype(bool)
            & (natural_labels["iou"].astype(float) >= 0.7)
            & ~natural_labels["needs_resize"].astype(bool)
            & ~natural_labels["needs_relabel"].astype(bool)
        ).to_numpy(),
    )
    reference = {
        "natural_correct_boxes": _kind_summary(natural[natural["is_correct"]]),
        "natural_delete_boxes": _kind_summary(natural[natural["needs_delete"]]),
    }
    correct_p_delete = natural.loc[natural["is_correct"], "p_delete"].to_numpy()
    report = {"development_images": len(image_ids), "reference": reference, "operations": {}}
    corrupted = boxes[boxes["operation"] != NATURAL]
    kinds = []
    for _key, rows in corrupted.groupby(["image_id", "operation", "fraction"], sort=False):
        base = natural_by_image.get(rows["source_image"].iloc[0])
        kind = change_kind(base, rows) if base is not None else None
        kinds.append(pd.Series(kind.to_numpy(), index=rows.index) if kind is not None else None)
    corrupted = corrupted.assign(change=pd.concat([k for k in kinds if k is not None]))
    natural_indexed = natural.set_index(["source_image", "pred_id"])
    truth_boxes = {
        image: frame.set_index("box_index")[["x1", "y1", "x2", "y2"]]
        for image, frame in truth_by_image.items()
    }
    for (operation, fraction), rows in corrupted.groupby(["operation", "fraction"]):
        entry = {}
        for kind in CHANGE_KINDS:
            chosen = rows[rows["change"] == kind]
            if chosen.empty or (kind == "unchanged"):
                continue
            summary_entry = _kind_summary(chosen)
            if kind != "injected":
                paired = natural_indexed.loc[
                    pd.MultiIndex.from_arrays([chosen["source_image"], chosen["pred_id"]])
                ]
                summary_entry["same_boxes_before_corruption"] = _kind_summary(paired)
            else:
                labels = np.concatenate([np.zeros(len(correct_p_delete)), np.ones(len(chosen))])
                values = np.concatenate([correct_p_delete, chosen["p_delete"].to_numpy()])
                summary_entry["p_delete_auroc_vs_natural_correct_boxes"] = oriented_auroc(
                    labels, values
                )
                summary_entry["same_class_overlap_iou_mean"] = _round(
                    chosen["prelabel_maximum_iou_same_class"].mean()
                )
            if kind == "shifted":
                keys = pd.MultiIndex.from_arrays([chosen["source_image"], chosen["pred_id"]])
                partner = errors.reindex(keys)["gt_box_index"].to_numpy()
                gt = np.array(
                    [
                        truth_boxes[image].loc[int(box)].to_numpy(float)
                        for image, box in zip(chosen["source_image"], partner, strict=True)
                    ]
                )
                actual = box_iou(chosen[["x1", "y1", "x2", "y2"]].to_numpy(float), gt)
                summary_entry["actual_iou_with_gt_mean"] = _round(actual.mean())
                summary_entry["predicted_vs_actual_iou_spearman"] = _round(
                    pd.Series(chosen["predicted_iou"].to_numpy()).corr(
                        pd.Series(actual), method="spearman"
                    )
                )
            entry[kind] = summary_entry
        report["operations"].setdefault(operation, {})[f"{fraction:g}"] = entry
    report["image_level"] = _image_level_corruption(settings)
    report["training_coverage"] = training_coverage(settings)
    report["note"] = (
        "Box-level re-scoring of the P4.1 development sample with the locked head A and its "
        "cal-A maps (no refit). 'same_boxes_before_corruption' pairs every changed box with "
        "itself in the natural image. The development sample shaped this analysis: not an "
        "independent test."
    )
    return report


def _image_level_corruption(settings: dict) -> dict:
    """Changes of the image formula terms against the natural image (P4.1 variant table)."""
    variants = pd.read_parquet(
        v5_experiment_path("p4_1", "corruption_development_variants.parquet")
    )
    natural = variants[variants["operation"] == "natural"].set_index("image_id")
    columns = {
        "expected_ground_truth": "observed_ground_truth_count",
        "expected_add": "observed_add_count",
        "expected_delete": "observed_delete_count",
        "predicted_correction_cost": "observed_correction_cost",
        "predicted_effort_score": "observed_effort_score",
    }
    report = {}
    for (operation, fraction), rows in variants[variants["operation"] != "natural"].groupby(
        ["operation", "fraction"]
    ):
        if float(fraction) not in [float(v) for v in settings["corruption_boxes"]["fractions"]]:
            continue
        base = natural.loc[rows["image_id"]]
        report.setdefault(operation, {})[f"{fraction:g}"] = {
            "variants": int(len(rows)),
            "applied_boxes_mean": _round(rows["applied_count"].mean()),
            **{
                f"change_{predicted}": {
                    "predicted": _round(
                        (rows[predicted].to_numpy() - base[predicted].to_numpy()).mean()
                    ),
                    "observed": _round(
                        (rows[observed].to_numpy() - base[observed].to_numpy()).mean()
                    ),
                }
                for predicted, observed in columns.items()
            },
        }
    return report


def training_coverage(settings: dict) -> dict:
    """How often the training pre-labels look like the injected boxes, and their labels."""
    overlap = float(settings["corruption_boxes"]["duplicate_overlap_iou"])
    features, _ = load_box_features(TRAINING)
    errors = load_supervision_tables(TRAINING)["prelabel_errors"]
    frame = features.merge(
        errors[
            ["image_id", "pred_id", "needs_delete", "is_duplicate", "is_matched", "needs_relabel"]
        ],
        on=["image_id", "pred_id"],
    )
    copies = frame["prelabel_maximum_iou_same_class"] >= overlap
    confident = frame["confidence"] >= 0.5
    matched = frame["is_matched"].astype(bool)
    return {
        "training_prelabels": int(len(frame)),
        "near_exact_same_class_copies": {
            "share": _round(copies.mean()),
            "boxes": int(copies.sum()),
            "delete_rate": _round(frame.loc[copies, "needs_delete"].mean())
            if copies.any()
            else None,
        },
        "delete_rate_by_confidence": {
            "confidence_at_least_0.5": _round(frame.loc[confident, "needs_delete"].mean()),
            "confidence_below_0.5": _round(frame.loc[~confident, "needs_delete"].mean()),
        },
        "relabel_rate_of_matched_by_confidence": {
            "confidence_at_least_0.5": _round(
                frame.loc[matched & confident, "needs_relabel"].mean()
            ),
            "confidence_below_0.5": _round(frame.loc[matched & ~confident, "needs_relabel"].mean()),
        },
        "note": (
            f"near-exact copy = same-class IoU >= {overlap:g} with another pre-label. Shows what "
            "head A could learn from natural errors only."
        ),
    }


# --- (4) level thresholds ------------------------------------------------------------------------


def level_threshold_report(data: FollowupData, settings: dict, effort: pd.DataFrame) -> dict:
    values = settings["level_thresholds"]
    cal_b = pd.read_parquet(v5_experiment_path("p4", "per_image_cal_b.parquet")).set_index(
        "image_id"
    )
    effort_cal_b = effort_frame_from(cal_b, data)
    observed_cal_b = effort_level(effort_cal_b["observed_effort_score"], data.levels)
    medium_from, high_from, f1_cal_b = tune_level_thresholds(
        effort_cal_b["predicted_effort_score"], observed_cal_b, float(values["quantile_grid_step"])
    )
    observed_val = effort_level(effort["observed_effort_score"], data.levels)
    original = (data.levels.medium_from, data.levels.high_from)
    report = {
        "ground_truth_levels": {"medium_from": original[0], "high_from": original[1]},
        "tuned_on_cal_b": {
            "medium_from": _round(medium_from),
            "high_from": _round(high_from),
            "cal_b_macro_f1": _round(f1_cal_b),
            "cal_b_macro_f1_original_cut_points": _round(
                level_metrics(
                    observed_cal_b,
                    classify_levels(effort_cal_b["predicted_effort_score"], *original),
                )["macro_f1"]
            ),
        },
        "estimator_val": {},
    }
    for group in [
        "overall",
        "natural_good",
        "dense_good",
        "natural_bad",
        "sparse_bad",
        "dense_bad",
    ]:
        mask = data.mask(group)
        score = effort["predicted_effort_score"].to_numpy()[mask]
        report["estimator_val"][group] = {
            "original_cut_points": level_metrics(
                observed_val[mask], classify_levels(score, *original)
            ),
            "cal_b_cut_points": level_metrics(
                observed_val[mask], classify_levels(score, medium_from, high_from)
            ),
        }
    report["note"] = (
        "Only the prediction-side cut points change; GT levels stay 0.2 / 0.6 and the continuous "
        "estimate (MAE, Spearman) is untouched. A gain here is a classification gain, not a better "
        "effort estimate."
    )
    return report


# --- (5) missing-object separability -------------------------------------------------------------


def missing_separability_report(data: FollowupData, settings: dict) -> dict:
    values = settings["missing_separability"]
    frame = data.per_image
    index = frame.index
    region_scores = np.load(
        resolve_path("data") / "derived" / "v5" / "p4" / VALIDATION / "region_scores.npz",
        allow_pickle=True,
    )
    raw_region = pd.Series(region_scores["counts"], index=region_scores["image_id"]).reindex(index)
    image_scores = pd.read_parquet(
        resolve_path("data") / "derived" / "v5" / "p4" / VALIDATION / "image_scores.parquet"
    ).set_index("image_id")
    calibrator = HeadCalibration.from_dict(data.locked["calibration_maps"])
    lightgbm = pd.Series(
        calibrator.maps["lightgbm_add"](image_scores["raw_lightgbm_add"].to_numpy()),
        index=image_scores.index,
    ).reindex(index)
    prelabel_features, candidate_features = load_box_features(VALIDATION)
    aggregates = b.image_aggregate_features(prelabel_features, candidate_features, index)
    scores = {
        "expected_add_total": frame["expected_add"],
        "expected_add_b1": frame["expected_add_b1"],
        "b2_region_share_calibrated": frame["expected_add_region_share"],
        "b2_region_count_raw": raw_region,
        "lightgbm_count_calibrated": lightgbm,
        **{f"feature__{column}": aggregates[column] for column in aggregates.columns},
    }
    missing = frame["observed__add_count"].to_numpy(float)
    region_targets = data.truth["expected_add_region_share"].to_numpy(float)
    many = float(values["many_missing_from"])
    tasks = {
        "any_missing_vs_none": (np.ones(len(index), bool), missing >= 1),
        "many_missing_vs_none": ((missing == 0) | (missing >= many), missing >= many),
        "any_region_target_vs_none": (np.ones(len(index), bool), region_targets >= 1),
    }
    report = {
        "images": int(len(index)),
        "share_without_missing": _round((missing == 0).mean()),
        "share_without_region_target": _round((region_targets == 0).mean()),
        "separability": {},
    }
    for task, (subset, labels) in tasks.items():
        report["separability"][task] = {
            "images": int(subset.sum()),
            "positives": int(labels[subset].sum()),
            "scores": {
                name: oriented_auroc(labels[subset], score.to_numpy(float)[subset])
                for name, score in scores.items()
            },
        }
    report["p3_region_head_variants_raw_count"] = _region_variant_separability(
        index, region_targets, data
    )
    share = frame["expected_add_region_share"].to_numpy(float)
    report["b2_share_bias_by_real_region_targets"] = _bias_by_bins(
        share, region_targets, region_targets, values["missing_count_bins"], data
    )
    report["b2_share_bias_by_prelabel_count"] = _bias_by_bins(
        share,
        region_targets,
        frame["prelabel_count"].to_numpy(float),
        values["prelabel_count_bins"],
        data,
    )
    deciles = pd.qcut(share, int(values["predicted_decile_count"]), labels=False, duplicates="drop")
    report["b2_share_calibration_by_predicted_decile"] = {
        f"decile_{int(decile)}": {
            "images": int((deciles == decile).sum()),
            "predicted_mean": _round(share[deciles == decile].mean()),
            "observed_mean": _round(region_targets[deciles == decile].mean()),
        }
        for decile in np.unique(deciles)
    }
    conditional = cross_fitted_isotonic(
        share,
        region_targets,
        data.groups,
        int(settings["count_recalibration"]["folds"]),
        int(settings["seed"]),
    )
    report["regression_to_the_mean_by_group"] = {
        group: {
            "images": int(data.mask(group).sum()),
            "predicted_share_mean": _round(share[data.mask(group)].mean()),
            "expected_given_prediction_mean": _round(conditional[data.mask(group)].mean()),
            "observed_region_targets_mean": _round(region_targets[data.mask(group)].mean()),
            "share_without_region_target": _round((region_targets[data.mask(group)] == 0).mean()),
        }
        for group in ["overall", *settings["challenge_groups"]]
    }
    report["note"] = (
        "separability = max(AUROC, 1 - AUROC): how well one score orders the two image sets "
        "(0.5 = no signal). Region targets = GT missed objects of group R (B2 target). "
        "expected_given_prediction = cross-fitted E[observed | predicted share]: if it matches "
        "the prediction but not the observation of a GT-selected group, the bias is regression to "
        "the mean (missing resolution), which recalibration cannot remove."
    )
    return report


def _region_variant_separability(index: pd.Index, region_targets: np.ndarray, data) -> dict:
    """Rank-based signal of the raw count of every P3 region-head variant (cached P3 scores on
    estimator_val, no rescoring): does DINOv3 add count resolution?"""
    directory = resolve_path("data") / "derived" / "v5" / "heads" / VALIDATION
    good = data.mask("natural_good")
    result = {}
    for path in sorted(directory.glob("region_*.npz")):
        cached = np.load(path, allow_pickle=True)
        counts = pd.Series(cached["counts"], index=cached["image_id"]).reindex(index)
        if counts.isna().any():
            raise ValueError(f"{path.name}: images missing from the cached P3 scores")
        values = counts.to_numpy(float)
        result[path.stem.removeprefix("region_")] = {
            "any_region_target_vs_none": oriented_auroc(region_targets >= 1, values),
            "spearman_with_region_targets": _round(
                pd.Series(values).corr(pd.Series(region_targets), method="spearman")
            ),
            "natural_good_vs_rest_rank_mean": _round(
                pd.Series(values).rank(pct=True).to_numpy()[good].mean()
            ),
        }
    return result


def _bias_by_bins(predicted, observed, binned_on, edges, data: FollowupData) -> dict:
    labels = _bins(np.asarray(binned_on, float), edges)
    order = dict.fromkeys(_bins(np.asarray(edges[:-1], float), edges))
    result = {}
    for label in order:
        mask = labels == label
        if not mask.any():
            continue
        result[label] = {
            "images": int(mask.sum()),
            "predicted_mean": _round(predicted[mask].mean()),
            "observed_mean": _round(observed[mask].mean()),
            "bias": _round((predicted[mask] - observed[mask]).mean()),
        }
    return result


# --- (6) count recalibration potential -----------------------------------------------------------


def count_recalibration_report(data: FollowupData, settings: dict, effort: pd.DataFrame) -> dict:
    folds = int(settings["count_recalibration"]["folds"])
    components = data.per_image[["prelabel_count", *_component_columns()]].astype(float)
    share = components["expected_add_region_share"].to_numpy()
    region_targets = data.truth["expected_add_region_share"].to_numpy(float)
    recalibrated = components.copy()
    recalibrated["expected_add_region_share"] = cross_fitted_isotonic(
        share, region_targets, data.groups, folds, int(settings["seed"])
    )
    after = image_formula(recalibrated, data.parameters, data.false_positive_weight)
    observed = data.observed()
    report = {"estimator_val_cross_fitted": {}}
    for group in [
        "overall",
        "natural_good",
        "dense_good",
        "sparse_good",
        "natural_bad",
        "sparse_bad",
        "dense_bad",
    ]:
        mask = data.mask(group)
        groups = data.groups[mask]
        report["estimator_val_cross_fitted"][group] = {
            "effort_score_before": data.stats.estimate(
                groups,
                effort["predicted_effort_score"].to_numpy()[mask],
                effort["observed_effort_score"].to_numpy()[mask],
            ),
            "effort_score_after": data.stats.estimate(
                groups,
                after["effort_score"].to_numpy()[mask],
                effort["observed_effort_score"].to_numpy()[mask],
            ),
            "expected_add_before": data.stats.estimate(
                groups,
                data.per_image["expected_add"].to_numpy()[mask],
                observed["add"].to_numpy()[mask],
            ),
            "expected_add_after": data.stats.estimate(
                groups, after["add"].to_numpy()[mask], observed["add"].to_numpy()[mask]
            ),
        }
    mapping = fit_isotonic_calibration(share, region_targets, lower=0.0, upper=np.inf)
    cal_b = pd.read_parquet(v5_experiment_path("p4", "per_image_cal_b.parquet")).set_index(
        "image_id"
    )
    cal_b_effort = effort_frame_from(cal_b, data)
    cal_b_components = cal_b[["prelabel_count", *_component_columns()]].astype(float)
    cal_b_after_components = cal_b_components.copy()
    cal_b_after_components["expected_add_region_share"] = mapping(
        cal_b_components["expected_add_region_share"].to_numpy()
    )
    cal_b_after = image_formula(cal_b_after_components, data.parameters, data.false_positive_weight)
    cal_b_groups = cal_b["observed__group_id"].to_numpy()
    report["cal_b_fit_on_estimator_val"] = {
        "effort_score_before": data.stats.estimate(
            cal_b_groups,
            cal_b_effort["predicted_effort_score"],
            cal_b_effort["observed_effort_score"],
        ),
        "effort_score_after": data.stats.estimate(
            cal_b_groups, cal_b_after["effort_score"], cal_b_effort["observed_effort_score"]
        ),
    }
    report["note"] = (
        "Exploratory only, nothing is locked: an extra isotonic map of the GT region-target count "
        "on the locked (already cal-A calibrated) B2 share. Cross-fitted over group folds on "
        "estimator_val, and fitted on estimator_val then applied to cal-B. Shows how much of the "
        "good-image bias a pure recalibration can remove and what it costs on Dense Bad."
    )
    return report


# --- run ----------------------------------------------------------------------------------------


def run_retake_diagnostics() -> dict:
    settings = diagnostics_settings()
    data = FollowupData()
    if not (
        data.levels.medium_from == EffortLevels(0.2, 0.6).medium_from
        and data.levels.high_from == 0.6
    ):
        raise ValueError("GT effort levels must stay 0.2 / 0.6 (team-lead decision 3)")
    effort = effort_frame_from(data.per_image, data)
    check = pd.read_parquet(v5_experiment_path("p4_1", "effort_score_estimator_val.parquet"))
    check = check.set_index("image_id").reindex(effort.index)
    parity = float(
        max(
            np.abs(check["predicted_effort_score"] - effort["predicted_effort_score"]).max(),
            np.abs(check["observed_effort_score"] - effort["observed_effort_score"]).max(),
        )
    )
    _log("old formula and routes")
    report = {
        "version": settings["version"],
        "git_commit": git_commit(),
        "split": VALIDATION,
        "parity_effort_score_vs_p4_1_max_abs_difference": _round(parity),
        "old_formula": old_formula_report(data, settings, effort),
        "routes": route_report(data, settings, effort),
    }
    _log("level thresholds")
    report["level_thresholds"] = level_threshold_report(data, settings, effort)
    _log("missing separability")
    report["missing_separability"] = missing_separability_report(data, settings)
    report["count_recalibration"] = count_recalibration_report(data, settings, effort)
    _log("corruption boxes")
    report["corruption_boxes"] = corruption_box_report(data, settings)
    report["note"] = (
        "P4.2 S0 diagnostics on estimator_val (development split, not independent) and cal-B. "
        "No model trained or locked; V5 baseline artifacts unchanged; final_test not read."
    )
    write_json(report, v5_experiment_path("p4_2", "retake_diagnostics_report.json"))
    return report
