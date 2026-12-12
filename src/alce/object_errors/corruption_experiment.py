"""P4.1 controlled corruption experiment and retake acceptance tests (development run).

Protocol (configs/v5/followup.yaml, written before any result was seen):
  - a development sample of estimator_val images (by group_id, seeded),
  - every operation of the corruption-v1 generator at every declared fraction, applied to the
    pre-labels (confidence >= the pre-label threshold) of each image; low-confidence candidates
    are left untouched,
  - every variant is matched against the GT again (observed target, offline) and scored by the
    locked P4 pipeline: P3 heads (A, B1, B2 without DINOv3), P2 count baseline, locked cal-A
    calibration maps, locked missing-count source, image formula. No head is refit.
  - each variant is a pseudo-image `<image_id>#<operation>#<fraction>`; fraction 0 is the
    natural image (one per image) and must reproduce the P4 per-image prediction (parity check).

Acceptance tests (thresholds are proposals awaiting approval; natural and synthetic separate):
  natural:   AUROC of the predicted effort score, natural_bad vs natural_good (V4 membership);
             |Spearman| of the predicted score with the GT object count on natural_good images
  synthetic: per-image Spearman of the predicted score with the corruption fraction, averaged
             over images and operations; share of image/operation series whose predicted score
             never falls as the fraction rises
estimator_val is a development split (not independent); final_test is not read.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from alce.configuration import load_configuration, resolve_path
from alce.object_errors import aggregation_engine as engine
from alce.object_errors import baselines as b
from alce.object_errors.aggregation_experiment import VALIDATION, _round
from alce.object_errors.commands import (
    _read_ground_truth,
    _read_manifest,
    git_commit,
    load_supervision_tables,
    v5_experiment_path,
    write_json,
)
from alce.object_errors.controlled_corruption import (
    GENERATOR_VERSION,
    CorruptionPlan,
    class_groups,
)
from alce.object_errors.effort_score import correction_ratio, effort_score
from alce.object_errors.followup_analysis import followup_settings
from alce.object_errors.head_calibration import HeadCalibration
from alce.object_errors.head_scoring import aggregation_settings
from alce.object_errors.heads_experiment import model_directory
from alce.object_errors.protocol_provenance import provenance
from alce.object_errors.workflow_cost import WorkflowParameters

SEPARATOR = "#"
NATURAL = "natural"
PREDICTION_FIELDS = ["image_id", "pred_id", "x1", "y1", "x2", "y2", "class_id", "confidence"]


def _log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


def variant_id(image_id: str, operation: str, fraction: float) -> str:
    return f"{image_id}{SEPARATOR}{operation}{SEPARATOR}{fraction:g}"


def development_sample(summary: pd.DataFrame, count: int, seed: int) -> list[str]:
    """Whole groups drawn with the seed until `count` images are reached (sorted ids)."""
    groups = summary.groupby("group_id")["image_id"].apply(list)
    order = np.random.default_rng(seed).permutation(sorted(groups.index))
    chosen: list[str] = []
    for group in order:
        if len(chosen) >= count:
            break
        chosen.extend(groups[group])
    return sorted(chosen)


# --- variants -----------------------------------------------------------------------------------


def _add_variant(context, operation: str, fraction: float, frame, applied: int) -> None:
    """Append one pseudo-image (corrupted pre-labels + untouched candidates) and its index row."""
    image_id, candidates, correct_count, parts, index = context
    name = variant_id(image_id, operation, fraction)
    table = pd.concat(
        [frame.assign(is_prelabel=True), candidates[frame.columns].assign(is_prelabel=False)],
        ignore_index=True,
    ).assign(image_id=name)
    parts.append(table)
    index.append(
        {
            "variant_id": name,
            "image_id": image_id,
            "operation": operation,
            "fraction": fraction,
            "applied_count": applied,
            "correct_box_count": correct_count,
        }
    )


def build_variants(
    image_ids, settings: dict, threshold: float, minimum_iou: float, split: str = VALIDATION
):
    """All corrupted prediction tables (pseudo-image ids) and the variant index."""
    corruption = settings["controlled_corruption"]
    from alce.pipeline import load_predictions

    tables = load_supervision_tables(split)
    errors = tables["prelabel_errors"].set_index(["image_id", "pred_id"])
    predictions = load_predictions(split)
    predictions = predictions[predictions["image_id"].isin(set(image_ids))]
    truth = _read_ground_truth()
    truth = truth[truth["image_id"].isin(set(image_ids))]
    sizes = _read_manifest().set_index("image_id")[["width", "height"]]
    groups = class_groups(corruption["semantic_groups"])
    minimum_correct_iou = float(corruption["correct_box"]["minimum_iou"])
    fractions = [float(v) for v in corruption["fractions"]]
    seed = int(settings["seed"])
    shift = float(corruption["maximum_shift_fraction"])
    truth_by_image = dict(tuple(truth.groupby("image_id")))
    parts, index = [], []
    for image_id, rows in predictions.groupby("image_id", sort=True):
        rows = rows.reset_index(drop=True)
        is_prelabel = rows["confidence"].to_numpy(float) >= threshold
        prelabels = rows[is_prelabel].reset_index(drop=True)
        candidates = rows[~is_prelabel]
        image_truth = truth_by_image.get(image_id, truth.iloc[:0]).reset_index(drop=True)
        position_of_box = {int(v): i for i, v in enumerate(image_truth["box_index"])}
        keys = pd.MultiIndex.from_arrays(
            [np.full(len(prelabels), image_id, dtype=object), prelabels["pred_id"].to_numpy()]
        )
        labels = errors.reindex(keys)
        if labels["is_matched"].isna().any():
            raise ValueError(f"{image_id}: pre-labels without supervision rows")
        correct = (
            labels["is_matched"].astype(bool)
            & (labels["iou"].astype(float) >= minimum_correct_iou)
            & ~labels["needs_resize"].astype(bool)
            & ~labels["needs_relabel"].astype(bool)
        ).to_numpy()
        correct_rows = np.flatnonzero(correct)
        partners = np.array(
            [position_of_box[int(v)] for v in labels["gt_box_index"].to_numpy()[correct_rows]],
            dtype=int,
        )
        size = (int(sizes.at[image_id, "width"]), int(sizes.at[image_id, "height"]))
        first_new = int(rows["pred_id"].max()) + 1 if len(rows) else 0
        truth_classes = image_truth["class_id"].to_numpy(int)

        frame_columns = ["pred_id", "class_id", "x1", "y1", "x2", "y2", "confidence"]
        context = (image_id, candidates, len(correct_rows), parts, index)
        _add_variant(context, NATURAL, 0.0, prelabels[frame_columns], 0)
        if len(image_truth) == 0:
            continue
        for operation in corruption["operations"]:
            plan = CorruptionPlan(
                image_id,
                operation,
                prelabels,
                correct_rows,
                partners,
                image_truth,
                size,
                groups,
                seed,
                shift,
                minimum_iou,
                first_new,
            )
            for fraction in fractions:
                if fraction == 0:
                    continue
                corrupted = plan.at(fraction, truth_classes)
                _add_variant(
                    context, operation, fraction, corrupted.predictions, corrupted.applied_count
                )
    variants = pd.DataFrame(index)
    variant_sizes = pd.DataFrame(
        {
            "image_id": variants["variant_id"],
            "width": sizes.loc[variants["image_id"], "width"].to_numpy(),
            "height": sizes.loc[variants["image_id"], "height"].to_numpy(),
        }
    )
    return pd.concat(parts, ignore_index=True), variants, variant_sizes, truth_by_image


# --- observed targets ---------------------------------------------------------------------------


def observed_targets(
    predictions, variants, truth_by_image, parameters, collect: list | None = None
) -> pd.DataFrame:
    """GT target of every variant (offline). `collect`, when given, receives
    (variant_id, pre-label rows, missed-object rows) for further offline targets."""
    from alce.object_errors.object_targets import (
        ErrorSupervisionParameters,
        build_image_error_supervision,
    )
    from alce.object_errors.supervision_dataset import GROUND_TRUTH_COLUMNS, PREDICTION_COLUMNS

    supervision = ErrorSupervisionParameters.from_configuration()
    by_variant = dict(tuple(predictions.groupby("image_id")))
    rows = []
    for variant in variants.itertuples(index=False):
        truth = truth_by_image.get(variant.image_id)
        truth = (
            truth[GROUND_TRUTH_COLUMNS]
            if truth is not None
            else pd.DataFrame(columns=GROUND_TRUTH_COLUMNS)
        )
        result = build_image_error_supervision(
            variant.variant_id,
            by_variant[variant.variant_id][PREDICTION_COLUMNS],
            truth,
            supervision,
        )
        summary = result.summary
        if collect is not None:
            collect.append((variant.variant_id, result.prelabel_rows, result.missing_rows))
        cost = (
            parameters.create * summary["add_count"]
            + parameters.delete * summary["delete_count"]
            + sum(
                parameters.resize * row["needs_resize"] + parameters.relabel * row["needs_relabel"]
                for row in result.prelabel_rows
                if not row["needs_delete"]
            )
        )
        ratio = float(correction_ratio(cost, summary["ground_truth_count"], parameters.create))
        rows.append(
            {
                "variant_id": variant.variant_id,
                "observed_normalized_error": summary["normalized_error"],
                "observed_correction_cost": cost,
                "observed_correction_ratio": ratio,
                "observed_effort_score": float(effort_score(ratio)),
                "observed_ground_truth_count": summary["ground_truth_count"],
                "observed_add_count": summary["add_count"],
                "observed_delete_count": summary["delete_count"],
                "observed_duplicate_count": summary["duplicate_count"],
                "observed_resize_count": summary["resize_count"],
                "observed_relabel_count": summary["relabel_count"],
                "prelabel_count": summary["prelabel_count"],
            }
        )
    return pd.DataFrame(rows).set_index("variant_id")


# --- scoring with the locked pipeline -----------------------------------------------------------


RAW_PRELABEL_COLUMNS = (
    "p_delete",
    "p_duplicate_given_delete",
    "p_resize_given_keep",
    "p_severe_given_keep",
    "p_relabel_given_keep",
    "predicted_iou",
)


def locked_prelabel_scores(
    prelabel_features: pd.DataFrame, locked: dict, head=None
) -> pd.DataFrame:
    """Raw scores of the locked head A (image_id, pred_id, raw_<part>). `head` is the loaded
    head A (serving); by default it is read from the locked checkpoint."""
    if head is None:
        import joblib

        heads = locked["selected_heads"]
        head = joblib.load(
            model_directory() / f"object_error_head_{heads['object_error_head']}.joblib"
        )
    if prelabel_features.empty:  # an image without pre-labels (serving): LightGBM needs rows
        scores = prelabel_features[["image_id", "pred_id"]].copy()
        for column in RAW_PRELABEL_COLUMNS:
            scores[f"raw_{column}"] = pd.Series(dtype=float)
        return scores
    return raw_prelabel_scores(prelabel_features, head.predict(prelabel_features))


def raw_prelabel_scores(prelabel_features: pd.DataFrame, predicted: pd.DataFrame) -> pd.DataFrame:
    scores = prelabel_features[["image_id", "pred_id"]].copy()
    for column in RAW_PRELABEL_COLUMNS:
        scores[f"raw_{column}"] = predicted[column].to_numpy()
    return scores


def variant_raw_scores(predictions, variant_sizes, locked, device: str, models=None) -> dict:
    """Everything except head A, computed once per variant set: box features, raw B1, raw
    LightGBM count, raw B2 maps and counts (locked P3 heads, P2 count baseline). `models`
    (LockedHeadModels) is loaded from the locked checkpoints when not given."""
    import torch

    from alce.object_errors import region_estimator as r
    from alce.object_errors.box_features import prediction_boxes, split_box_features
    from alce.object_errors.candidate_preprocessing import CandidateFilterParameters
    from alce.object_errors.locked_models import LockedHeadModels

    if models is None:
        models = LockedHeadModels.load(locked, device)
    threshold = float(load_configuration("detector")["predict"]["prelabel_confidence_threshold"])
    targets = load_configuration("v5/targets")
    filter_parameters = CandidateFilterParameters.from_mapping(targets["candidates"])
    heads = locked["selected_heads"]
    if heads != models.selected_heads:
        raise ValueError("loaded head models differ from the locked selected heads")
    fields = predictions[PREDICTION_FIELDS]
    prelabel_features, candidate_features = split_box_features(
        fields, variant_sizes, threshold, filter_parameters
    )
    _log(f"features: {len(prelabel_features)} pre-labels, {len(candidate_features)} candidates")
    candidate_model = models.candidate_head
    candidate_scores = candidate_features[["image_id", "pred_id", "class_id"]].copy()
    candidate_scores["raw_p_missing"] = (
        candidate_model.predict_proba(candidate_features[candidate_model.feature_name_])[:, 1]
        if len(candidate_features)  # an image without candidates (serving): no rows to score
        else np.zeros(0)
    )
    image_ids = pd.Index(variant_sizes["image_id"], name="image_id")
    aggregates = b.image_aggregate_features(prelabel_features, candidate_features, image_ids)
    images = pd.DataFrame(
        {
            "image_id": image_ids,
            "raw_lightgbm_add": models.count_baseline.predict(aggregates.loc[image_ids]),
        }
    )
    # B2 (without DINOv3: box coverage channels + coordinates)
    boxes = prediction_boxes(fields, threshold, filter_parameters).merge(
        fields[["image_id", "pred_id", "confidence"]], on=["image_id", "pred_id"]
    )
    grid = tuple(int(v) for v in locked["region_grid"])
    channels = r.box_channels(
        variant_sizes,
        boxes[boxes["kind"] == "prelabel"],
        boxes[boxes["kind"] == "candidate"],
        grid,
    )
    variant = heads["region_head"]
    network = models.region_network
    batch_size = models.region_batch_size
    probabilities = np.zeros((len(variant_sizes), *grid), np.float32)
    counts = np.zeros(len(variant_sizes), np.float32)
    with torch.no_grad():
        for start in range(0, len(variant_sizes), batch_size):
            chosen = slice(start, start + batch_size)
            inputs = r.assemble_inputs(None, channels[chosen], grid, variant)
            logits, log_rate = network(torch.from_numpy(inputs).to(models.device))
            probabilities[chosen] = torch.sigmoid(logits).cpu().numpy()
            counts[chosen] = torch.exp(log_rate).cpu().numpy()
    _log("heads scored")
    return {
        "prelabel_features": prelabel_features,
        "candidate_features": candidate_features,
        "candidates": candidate_scores,
        "images": images,
        "aggregates": aggregates,
        "kept_boxes": boxes,
        "region": {
            "image_id": variant_sizes["image_id"].to_numpy(),
            "probabilities": probabilities,
            "counts": counts.astype(np.float64),
        },
    }


def variant_expectations(raw: dict, prelabel_scores, calibrator, locked, parameters, adjust=None):
    """(image expectations, calibrated scores) of one method on shared raw scores. `adjust`
    (calibrated -> calibrated) applies rules or count replacements after calibration."""
    targets = load_configuration("v5/targets")
    calibrated = calibrator.apply(
        {
            "prelabels": prelabel_scores,
            "candidates": raw["candidates"],
            "images": raw["images"],
            "region": raw["region"],
        }
    )
    if adjust is not None:
        calibrated = adjust(calibrated)
    split = engine.missing_count_split(calibrated, locked["missing_count_source"])
    expectations = engine.image_expectations(
        calibrated,
        split,
        parameters,
        float(targets["quality_score"]["false_positive_weight"]),
        float(targets["localization"]["severity_tolerance_iou"]),
        float(targets["localization"]["severity_minimum_iou"]),
    )
    return expectations, calibrated


def expectation_frame(expectations: pd.DataFrame, parameters) -> pd.DataFrame:
    ratio = correction_ratio(
        expectations["predicted_correction_cost"],
        expectations["expected_ground_truth"],
        parameters.create,
    )
    return pd.DataFrame(
        {
            "predicted_normalized_error": expectations["predicted_normalized_error"],
            "predicted_correction_cost": expectations["predicted_correction_cost"],
            "predicted_correction_ratio": ratio,
            "predicted_effort_score": effort_score(ratio),
            "expected_ground_truth": expectations["expected_ground_truth"],
            "expected_add": expectations["expected_add"],
            "expected_delete": expectations["expected_delete"],
        },
        index=expectations.index,
    )


BOX_CONTEXT_COLUMNS = ["class_id", "confidence", "x1", "y1", "x2", "y2"]


def attach_box_context(scores: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Head-A scores with the class, confidence and coordinates of each pre-label (inputs of the
    box rules; predictions only, GT-free). Every scored pre-label must have exactly one box."""
    boxes = predictions[["image_id", "pred_id", *BOX_CONTEXT_COLUMNS]]
    merged = scores.merge(boxes, on=["image_id", "pred_id"], how="left", validate="one_to_one")
    if merged["class_id"].isna().any():
        raise ValueError("scored pre-labels without a matching prediction box")
    return merged


def score_variants(predictions, variant_sizes, locked, parameters, device: str) -> pd.DataFrame:
    raw = variant_raw_scores(predictions, variant_sizes, locked, device)
    calibrator = HeadCalibration.from_dict(locked["calibration_maps"])
    from alce.object_errors.box_rules import apply_box_rules
    from alce.object_errors.head_scoring import aggregation_settings

    settings = aggregation_settings()
    expectations, _ = variant_expectations(
        raw,
        attach_box_context(locked_prelabel_scores(raw["prelabel_features"], locked), predictions),
        calibrator,
        locked,
        parameters,
        lambda calibrated: apply_box_rules(calibrated, settings),
    )
    return expectation_frame(expectations, parameters)


# --- acceptance tests ---------------------------------------------------------------------------


def _auroc_with_interval(groups, labels, scores, resamples: int, seed: int) -> dict:
    bootstrap = b.GroupBootstrap(groups, resamples, seed)
    labels, scores = np.asarray(labels, bool), np.asarray(scores, float)
    result = b.paired_difference(
        bootstrap,
        lambda i: b.safe_roc_auc(labels[i], scores[i]),
        lambda i: 0.0,
        len(labels),
    )
    return {"auroc": result["value"], "ci95": result["ci95"], "images": int(len(labels))}


def natural_tests(
    effort_frame: pd.DataFrame, per_image: pd.DataFrame, settings, aggregation, membership=None
):
    """Acceptance tests on real detector errors (full estimator_val by default; P5 passes the
    final_test membership)."""
    from alce.object_errors.aggregation_experiment import _project_path

    tests = settings["acceptance_tests"]
    if membership is None:
        membership = pd.read_parquet(
            _project_path(aggregation["evaluation"]["challenge_membership"])
        )
    membership = membership[~membership["is_synthetic"].astype(bool)]
    good = set(membership.loc[membership["group"] == tests["good_bad_groups"]["good"], "image_id"])
    bad = set(membership.loc[membership["group"] == tests["good_bad_groups"]["bad"], "image_id"])
    frame = effort_frame.join(per_image[["observed__group_id", "observed__ground_truth_count"]])
    frame = frame.join(per_image[["prelabel_count"]])
    chosen = frame[frame.index.isin(good | bad)]
    labels = chosen.index.isin(bad)
    resamples = int(aggregation["bootstrap"]["resamples"])
    seed = int(aggregation["bootstrap"]["seed"])
    groups = chosen["observed__group_id"].to_numpy()
    good_frame = frame[frame.index.isin(good)]

    def spearman(first, second) -> float:
        return _round(pd.Series(first).corr(pd.Series(second), method="spearman"))

    return {
        "good_images": len(good),
        "bad_images": len(bad),
        "good_bad_auroc_predicted_score": _auroc_with_interval(
            groups, labels, chosen["predicted_effort_score"], resamples, seed
        ),
        "good_bad_auroc_observed_score_reference": _auroc_with_interval(
            groups, labels, chosen["observed_effort_score"], resamples, seed
        ),
        "good_images_spearman_predicted_score_vs_gt_count": spearman(
            good_frame["predicted_effort_score"].to_numpy(),
            good_frame["observed__ground_truth_count"].to_numpy(),
        ),
        "good_images_spearman_observed_score_vs_gt_count_reference": spearman(
            good_frame["observed_effort_score"].to_numpy(),
            good_frame["observed__ground_truth_count"].to_numpy(),
        ),
        "good_images_spearman_predicted_correction_seconds_vs_gt_count": spearman(
            good_frame["predicted_correction_ratio"].to_numpy()
            * np.maximum(good_frame["observed__ground_truth_count"].to_numpy(), 1),
            good_frame["observed__ground_truth_count"].to_numpy(),
        ),
    }


def _level_rank(levels: np.ndarray, values: np.ndarray) -> float:
    """Spearman of a score with the corruption fraction along one series (nan if constant)."""
    if np.ptp(values) == 0:
        return np.nan
    return float(pd.Series(levels).corr(pd.Series(values), method="spearman"))


def synthetic_tests(frame: pd.DataFrame, variants: pd.DataFrame) -> dict:
    """Acceptance tests on controlled corruption (pseudo-images of the development sample)."""
    data = variants.set_index("variant_id").join(frame)
    natural = data[data["operation"] == NATURAL].set_index("image_id")
    report = {"operations": {}}
    per_series = []
    for operation, rows in data[data["operation"] != NATURAL].groupby("operation"):
        series = []
        for image_id, image_rows in rows.groupby("image_id"):
            if image_id not in natural.index:
                continue
            base = natural.loc[image_id]
            levels = np.concatenate([[0.0], image_rows["fraction"].to_numpy(float)])
            predicted = np.concatenate(
                [[base["predicted_effort_score"]], image_rows["predicted_effort_score"].to_numpy()]
            )
            observed = np.concatenate(
                [[base["observed_effort_score"]], image_rows["observed_effort_score"].to_numpy()]
            )
            order = np.argsort(levels)
            predicted, observed, levels = predicted[order], observed[order], levels[order]
            applied = image_rows["applied_count"].to_numpy()
            if applied.max() == 0:
                continue  # nothing to corrupt in this image (no correct box / no space)

            series.append(
                {
                    "predicted_spearman": _level_rank(levels, predicted),
                    "observed_spearman": _level_rank(levels, observed),
                    "predicted_monotone": bool(np.all(np.diff(predicted) >= -1e-9)),
                    "observed_monotone": bool(np.all(np.diff(observed) >= -1e-9)),
                    "predicted_change": float(predicted[-1] - predicted[0]),
                    "observed_change": float(observed[-1] - observed[0]),
                }
            )
        table = pd.DataFrame(series)
        per_series.append(table)
        level_rows = data[data["operation"] == operation].groupby("fraction")
        report["operations"][operation] = {
            "series": len(table),
            "mean_spearman_predicted": _round(table["predicted_spearman"].mean()),
            "mean_spearman_observed_reference": _round(table["observed_spearman"].mean()),
            "monotone_share_predicted": _round(table["predicted_monotone"].mean()),
            "monotone_share_observed_reference": _round(table["observed_monotone"].mean()),
            "mean_change_level0_to_max_predicted": _round(table["predicted_change"].mean()),
            "mean_change_level0_to_max_observed": _round(table["observed_change"].mean()),
            "by_fraction": {
                f"{fraction:g}": {
                    "predicted_score_mean": _round(level["predicted_effort_score"].mean()),
                    "observed_score_mean": _round(level["observed_effort_score"].mean()),
                    "score_mae": _round(
                        (level["predicted_effort_score"] - level["observed_effort_score"])
                        .abs()
                        .mean()
                    ),
                }
                for fraction, level in level_rows
            },
        }
    every = pd.concat(per_series, ignore_index=True)
    report["pooled"] = {
        "series": len(every),
        "mean_spearman_predicted": _round(every["predicted_spearman"].mean()),
        "mean_spearman_observed_reference": _round(every["observed_spearman"].mean()),
        "monotone_share_predicted": _round(every["predicted_monotone"].mean()),
        "monotone_share_observed_reference": _round(every["observed_monotone"].mean()),
    }
    return report


def acceptance_verdicts(natural: dict, synthetic: dict, thresholds: dict) -> dict:
    auroc = natural["good_bad_auroc_predicted_score"]
    return {
        "status": "development run against PROPOSED thresholds (not approved, not final_test)",
        "natural_good_bad_auroc": {
            "value": auroc["auroc"],
            "ci95": auroc["ci95"],
            "threshold": thresholds["natural_good_bad_auroc_minimum"],
            "passes_point": auroc["auroc"] >= thresholds["natural_good_bad_auroc_minimum"],
        },
        "good_images_object_count_spearman": {
            "value": natural["good_images_spearman_predicted_score_vs_gt_count"],
            "threshold_absolute_maximum": thresholds["good_images_object_count_spearman_maximum"],
            "passes_point": abs(natural["good_images_spearman_predicted_score_vs_gt_count"])
            <= thresholds["good_images_object_count_spearman_maximum"],
        },
        "synthetic_level_spearman": {
            "value": synthetic["pooled"]["mean_spearman_predicted"],
            "threshold": thresholds["synthetic_level_spearman_minimum"],
            "passes_point": synthetic["pooled"]["mean_spearman_predicted"]
            >= thresholds["synthetic_level_spearman_minimum"],
        },
        "synthetic_monotone_share": {
            "value": synthetic["pooled"]["monotone_share_predicted"],
            "threshold": thresholds["synthetic_monotone_image_share_minimum"],
            "passes_point": synthetic["pooled"]["monotone_share_predicted"]
            >= thresholds["synthetic_monotone_image_share_minimum"],
        },
    }


# --- run ----------------------------------------------------------------------------------------


def run_corruption_experiment(
    device: str = "cuda",
    locked_relative_path: str = "locked_protocol.json",
    p4_output_name: str = "p4",
    output_name: str = "p4_1",
    acceptance_relative_path: str = "retake_acceptance_protocol.json",
) -> dict:
    """P4.1 run. The path arguments let the S5 protocol lock re-run it on the re-locked P4
    outputs, writing next to the P4.1 baseline instead of over it. The natural effort frame is
    the P4.1 follow-up output (valid while the re-run P4 per-image table is identical, which the
    protocol lock checks)."""
    settings = followup_settings()
    aggregation = aggregation_settings()
    corruption = settings["controlled_corruption"]
    if corruption["development_split"] != VALIDATION:
        raise ValueError("the development run uses estimator_val only")
    workflow_values = load_configuration("v5/workflow")
    parameters = WorkflowParameters.from_configuration(None, workflow_values)
    locked_path = resolve_path("models") / "v5" / locked_relative_path
    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    from alce.object_errors.head_scoring import load_scores
    from alce.object_errors.object_targets import ErrorSupervisionParameters

    locked["region_grid"] = list(load_scores(VALIDATION)["region"]["probabilities"].shape[1:])
    threshold = float(load_configuration("detector")["predict"]["prelabel_confidence_threshold"])
    minimum_iou = ErrorSupervisionParameters.from_configuration().matching_minimum_iou
    summary = load_supervision_tables(VALIDATION)["image_summary"]
    image_ids = development_sample(
        summary, int(corruption["development_images"]), int(settings["seed"])
    )
    _log(f"development sample: {len(image_ids)} images")
    predictions, variants, variant_sizes, truth_by_image = build_variants(
        image_ids, settings, threshold, minimum_iou
    )
    _log(f"{len(variants)} variants, {len(predictions)} boxes")
    observed = observed_targets(predictions, variants, truth_by_image, parameters)
    _log("observed targets done")
    scored = score_variants(predictions, variant_sizes, locked, parameters, device)
    frame = observed.join(scored)
    per_image = pd.read_parquet(
        v5_experiment_path(p4_output_name, "per_image_estimator_val.parquet")
    ).set_index("image_id")
    natural_rows = variants[variants["operation"] == NATURAL]
    natural_scored = frame.loc[natural_rows["variant_id"]]
    parity = float(
        np.abs(
            natural_scored["predicted_normalized_error"].to_numpy()
            - per_image.loc[natural_rows["image_id"], "predicted_normalized_error"].to_numpy()
        ).max()
    )
    observed_parity = float(
        np.abs(
            natural_scored["observed_normalized_error"].to_numpy()
            - per_image.loc[natural_rows["image_id"], "observed__normalized_error"].to_numpy()
        ).max()
    )
    effort_frame = pd.read_parquet(
        v5_experiment_path("p4_1", "effort_score_estimator_val.parquet")
    ).set_index("image_id")
    natural = natural_tests(effort_frame, per_image, settings, aggregation)
    synthetic = synthetic_tests(frame, variants)
    output = v5_experiment_path(output_name)
    output.mkdir(parents=True, exist_ok=True)
    variants.set_index("variant_id").join(frame).reset_index().to_parquet(
        output / "corruption_development_variants.parquet", index=False
    )
    report = {
        "version": settings["version"],
        "generator_version": GENERATOR_VERSION,
        "git_commit": git_commit(),
        "development_split": VALIDATION,
        "development_images": len(image_ids),
        "variants": len(variants),
        "unchanged_variants": int(
            ((variants["operation"] != NATURAL) & (variants["applied_count"] == 0)).sum()
        ),
        "parity_natural_variants_vs_p4_prediction_max_abs_difference": _round(parity),
        "parity_natural_variants_vs_p4_target_max_abs_difference": _round(observed_parity),
        "natural_errors": natural,
        "synthetic_errors": synthetic,
        "acceptance": acceptance_verdicts(
            natural, synthetic, settings["acceptance_tests"]["proposed_thresholds"]
        ),
        "note": (
            "Development run on estimator_val (not independent). Natural = real detector errors; "
            "synthetic = controlled corruption of the pre-labels. Thresholds are proposals. "
            "final_test was not read."
        ),
    }
    write_json(report, output / "corruption_development_report.json")
    protocol = {
        "version": settings["version"],
        "status": "locked before final_test; thresholds pending team-lead approval",
        "controlled_corruption": corruption,
        "acceptance_tests": settings["acceptance_tests"],
        "effort_score": settings["effort_score"],
        "scoring_pipeline": f"models/v5/{locked_relative_path}",
        "provenance": provenance(
            locked["selected_heads"], [v5_experiment_path("p4_1", "followup_report.json")]
        ),
    }
    acceptance_path = resolve_path("models") / "v5" / acceptance_relative_path
    acceptance_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(protocol, acceptance_path)
    return report
