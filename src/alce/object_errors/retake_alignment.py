"""P4.2 S1 / S2 / S2B experiment (configs/v5/{severity,verifier}.yaml, approved at Gate 1).

Steps (estimator_train fit, cal-A isotonic maps, cal-B prediction-side level cut points,
estimator_val comparison; final_test is not read; the P0-P4.1 baseline is not modified):
  1. Visual verifier: 5-fold group-aware out-of-fold predictions on estimator_train (stacking
     inputs of A+V), then the final verifier on all of estimator_train.
  2. A+V: head A refit with the four verifier features; its five part maps refit on cal-A (B1,
     B2 and LightGBM maps stay the locked ones).
  3. Ablation on estimator_val: A (locked), A+V, A+Rule, A+V+Rule (Duplicate Rule designed after
     the development corruption), each through the unchanged aggregation, workflow model and
     locked technical settings: box AUPRC, image estimates, challenge groups, realized J,
     severity (S1: SQS and realized severity-weighted residual risk).
  4. S2B: one Hurdle Count Model replacing the B2 share (B2 heatmap unchanged), with the declared
     keep criteria.
  5. Controlled corruption (P4.1 development sample, the same generator): every method, with the
     response of every error component (E[ADD], E[DELETE], E[DUPLICATE], E[RESIZE], E[RELABEL])
     and of the effort-score numerator with G fixed, so a score that rises only because the
     denominator fell is not read as error detection. The development sample shaped the
     Duplicate Rule and this analysis: it is not an independent test.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from alce.configuration import load_configuration, resolve_path
from alce.estimators.probability_calibration import fit_isotonic_calibration
from alce.object_errors import aggregation_engine as engine
from alce.object_errors import baselines as b
from alce.object_errors import decision_policy as policy
from alce.object_errors.aggregation_experiment import (
    CALIBRATION,
    VALIDATION,
    WORKFLOWS,
    Statistics,
    _round,
    make_context,
    p1_protocol,
    run_configuration,
    subset,
)
from alce.object_errors.commands import (
    _read_ground_truth,
    _read_manifest,
    git_commit,
    load_box_features,
    load_supervision_tables,
    prelabel_training_frame,
    v5_experiment_path,
    write_json,
)
from alce.object_errors.effort_score import (
    EffortLevels,
    correction_ratio,
    effort_level,
    effort_score,
    level_metrics,
)
from alce.object_errors.head_calibration import (
    A_PARTS,
    CAL_A,
    CAL_B,
    HeadCalibration,
    calibration_halves,
)
from alce.object_errors.head_scoring import aggregation_settings, load_scores
from alce.object_errors.hurdle_count import HurdleCountModel, uncovered_visual_features
from alce.object_errors.retake_alignment_data import load_split, verifier_settings
from alce.object_errors.retake_diagnostics import classify_levels, tune_level_thresholds
from alce.object_errors.severity import (
    SeverityPriors,
    SeveritySettings,
    entry_weights,
    observed_quality,
    predicted_quality,
    size_bucket_of_area,
    weighted_size_counts,
)
from alce.object_errors.visual_verifier import (
    NO_LABEL,
    VERIFIER_COLUMNS,
    NetworkSettings,
    VisualVerifier,
    apply_duplicate_rule,
    feature_size,
    group_folds,
    pooled_box_features,
    verifier_columns,
)
from alce.object_errors.workflow_cost import WorkflowParameters

TRAIN = "estimator_train"
METHODS = ("A", "A+V", "A+Rule", "A+V+Rule")
BOX = ["x1", "y1", "x2", "y2"]
CONTEXT = ["class_id", "confidence", "size_bucket", *BOX]
EVENTS = {  # event column -> label column (P3 primary events)
    "event_delete": "needs_delete",
    "event_relabel": "needs_relabel",
    "event_severe_resize": "severe_localization",
    "event_duplicate": "is_duplicate",
}
COMPONENTS = {  # predicted -> observed (variant table)
    "expected_add": "observed_add_count",
    "expected_delete": "observed_delete_count",
    "expected_duplicate": "observed_duplicate_count",
    "expected_resize": "observed_resize_count",
    "expected_relabel": "observed_relabel_count",
    "expected_ground_truth": "observed_ground_truth_count",
    "predicted_effort_score": "observed_effort_score",
    "predicted_effort_score_fixed_count": "observed_effort_score",
    "predicted_severity_error": "observed_severity_error",
}


def _log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


def models_directory():
    path = resolve_path("models") / "v5" / "p4_2"
    path.mkdir(parents=True, exist_ok=True)
    return path


class Context:
    """Shared configuration and locked inputs."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.settings = verifier_settings()
        self.seed = int(self.settings["seed"])
        self.aggregation = aggregation_settings()
        self.workflow_values = load_configuration("v5/workflow")
        self.parameters = WorkflowParameters.from_configuration(None, self.workflow_values)
        self.targets = load_configuration("v5/targets")
        self.buckets = self.targets["size_buckets"]
        self.severity = SeveritySettings.from_configuration()
        self.locked = json.loads(
            (resolve_path("models") / "v5" / "locked_protocol.json").read_text(encoding="utf-8")
        )
        self.locked_calibrator = HeadCalibration.from_dict(self.locked["calibration_maps"])
        self.ground_truth = _read_ground_truth()
        self.manifest = _read_manifest()
        self.sizes = self.manifest[["image_id", "width", "height"]]
        bootstrap = self.aggregation["bootstrap"]
        self.stats = Statistics(int(bootstrap["resamples"]), int(bootstrap["seed"]))
        self.network = NetworkSettings.from_mapping(self.settings["network"])
        self.tolerance = float(self.targets["localization"]["severity_tolerance_iou"])
        self.minimum = float(self.targets["localization"]["severity_minimum_iou"])
        self.false_positive_weight = float(self.targets["quality_score"]["false_positive_weight"])
        self.levels = EffortLevels(0.2, 0.6)

    def group_of(self, image_ids) -> np.ndarray:
        return self.manifest.set_index("image_id").loc[list(image_ids), "group_id"].to_numpy()


# --- 1. verifier ---------------------------------------------------------------------------------


def _verifier_frame(context: Context, index: pd.DataFrame, probabilities, iou) -> pd.DataFrame:
    columns = verifier_columns(
        probabilities, iou, index["class_id"].to_numpy(int), context.severity.group_of_class
    )
    columns.insert(0, "pred_id", index["key"].to_numpy(np.int64))
    columns.insert(0, "image_id", index["image_id"].to_numpy())
    return columns


def train_verifier(context: Context) -> tuple[VisualVerifier, pd.DataFrame, dict]:
    index, features, _ = load_split(TRAIN)
    labelled = ((index["content_label"] != NO_LABEL) | index["iou_target"].notna()).to_numpy()
    folds = group_folds(
        context.group_of(index["image_id"]),
        int(context.settings["out_of_fold"]["folds"]),
        context.seed,
    )
    prelabel = (index["kind"] == "prelabel").to_numpy()
    out_of_fold = []
    for fold in range(int(context.settings["out_of_fold"]["folds"])):
        chosen = labelled & (folds != fold)
        verifier = VisualVerifier.fit(
            np.asarray(features[chosen], np.float32),
            index.loc[chosen, "content_label"].to_numpy(),
            index.loc[chosen, "iou_target"].to_numpy(float),
            context.network,
            context.seed + fold,
            context.device,
        )
        held = prelabel & (folds == fold)
        probabilities, iou = verifier.predict(
            np.asarray(features[held], np.float32), context.device
        )
        out_of_fold.append(_verifier_frame(context, index[held], probabilities, iou))
        _log(f"verifier fold {fold}: fit on {int(chosen.sum())} rows, {int(held.sum())} predicted")
    final = VisualVerifier.fit(
        np.asarray(features[labelled], np.float32),
        index.loc[labelled, "content_label"].to_numpy(),
        index.loc[labelled, "iou_target"].to_numpy(float),
        context.network,
        context.seed,
        context.device,
    )
    _log("final verifier fitted")
    return final, pd.concat(out_of_fold, ignore_index=True), {"training_rows": int(labelled.sum())}


def verifier_split_frame(context: Context, verifier: VisualVerifier, split: str) -> pd.DataFrame:
    index, features, _ = load_split(split)
    prelabel = (index["kind"] == "prelabel").to_numpy()
    probabilities, iou = verifier.predict(
        np.asarray(features[prelabel], np.float32), context.device
    )
    return _verifier_frame(context, index[prelabel], probabilities, iou)


def verifier_quality(context: Context, verifier: VisualVerifier) -> dict:
    """The verifier on its own targets, estimator_val (natural boxes and GT boxes)."""
    from alce.data.schema import BDD_CLASSES

    index, features, _ = load_split(VALIDATION)
    probabilities, iou = verifier.predict(np.asarray(features, np.float32), context.device)
    groups = context.group_of(index["image_id"])
    truth = (index["kind"] == "ground_truth").to_numpy()
    predicted = probabilities.argmax(axis=1)
    labels = index["content_label"].to_numpy()
    natural = ~truth
    background_rows = natural & np.isin(labels, list(range(11)))
    target = index["iou_target"].to_numpy(float)
    has_target = natural & ~np.isnan(target)
    group_of = context.severity.group_of_class
    truth_labels = labels[truth]
    wrong = predicted[truth] != truth_labels
    same_group_wrong = np.array(
        [
            group_of.get(int(p), -1) == group_of.get(int(t), -2)
            for p, t in zip(predicted[truth][wrong], truth_labels[wrong], strict=True)
        ]
    )
    return {
        "ground_truth_boxes": int(truth.sum()),
        "content_accuracy_ground_truth_boxes": _round((~wrong).mean()),
        "share_of_errors_inside_semantic_group": _round(same_group_wrong.mean())
        if len(same_group_wrong)
        else None,
        "content_recall_by_class": {
            BDD_CLASSES[c]: _round((predicted[truth][truth_labels == c] == c).mean())
            for c in range(10)
            if (truth_labels == c).any()
        },
        "background_auroc_natural_boxes": _round(
            b.safe_roc_auc(labels[background_rows] == 10, probabilities[background_rows, 10])
        ),
        "visual_iou_spearman_natural_boxes": _round(
            pd.Series(iou[has_target]).corr(pd.Series(target[has_target]), method="spearman")
        ),
        "visual_iou_mae_natural_boxes": _round(np.abs(iou[has_target] - target[has_target]).mean()),
        "images_groups": int(len(np.unique(groups))),
    }


# --- 2. A+V head and scores ----------------------------------------------------------------------


def fit_head_with_verifier(context: Context, out_of_fold: pd.DataFrame):
    from alce.object_errors.object_heads import ObjectErrorHead

    tables = load_supervision_tables(TRAIN)
    prelabel_features, _ = load_box_features(TRAIN)
    rows = prelabel_training_frame(TRAIN, tables, prelabel_features)
    rows = rows.merge(
        out_of_fold[["image_id", "pred_id", *VERIFIER_COLUMNS]],
        on=["image_id", "pred_id"],
        how="left",
        validate="one_to_one",
    )
    if rows[VERIFIER_COLUMNS].isna().any().any():
        raise ValueError("training pre-labels without out-of-fold verifier features")
    columns = [*b.feature_columns(prelabel_features), *VERIFIER_COLUMNS]
    head = ObjectErrorHead.fit(rows, columns, context.seed)
    _log("A+V head fitted")
    return head, columns


def split_scores(context: Context, split: str, head, verifier_frame: pd.DataFrame) -> dict:
    """Locked raw scores of a split (A) and the A+V raw scores, with box context columns."""
    from alce.object_errors.corruption_experiment import RAW_PRELABEL_COLUMNS

    locked = load_scores(split)
    tables = load_supervision_tables(split)
    prelabel_features, _ = load_box_features(split)
    rows = prelabel_training_frame(split, tables, prelabel_features).merge(
        verifier_frame, on=["image_id", "pred_id"], how="left", validate="one_to_one"
    )
    predicted = head.predict(rows)
    replaced = locked["prelabels"].merge(
        rows[["image_id", "pred_id", "same_group_share"]].assign(
            **{f"new_{c}": predicted[c].to_numpy() for c in RAW_PRELABEL_COLUMNS}
        ),
        on=["image_id", "pred_id"],
        how="left",
        validate="one_to_one",
    )
    if replaced[[f"new_{c}" for c in RAW_PRELABEL_COLUMNS]].isna().any().any():
        raise ValueError(f"{split}: pre-labels without A+V scores")
    with_verifier = dict(locked)
    with_verifier["prelabels"] = replaced.drop(
        columns=[f"raw_{c}" for c in RAW_PRELABEL_COLUMNS]
    ).rename(columns={f"new_{c}": f"raw_{c}" for c in RAW_PRELABEL_COLUMNS})
    return {"A": locked, "A+V": with_verifier, "tables": tables}


def refit_object_maps(calibrator: HeadCalibration, prelabels: pd.DataFrame) -> HeadCalibration:
    """Locked maps with the five head-A part maps refit on the given (cal-A) pre-labels."""
    maps = dict(calibrator.maps)
    for name, (label, condition) in A_PARTS.items():
        rows = (
            np.ones(len(prelabels), bool)
            if condition is None
            else prelabels[condition].to_numpy(bool)
        )
        maps[name] = fit_isotonic_calibration(
            prelabels.loc[rows, f"raw_{name}"], prelabels.loc[rows, label].astype(float)
        )
    return HeadCalibration(maps)


def calibrated_method(context: Context, method: str, scores: dict, calibrators: dict) -> dict:
    base = "A+V" if method.startswith("A+V") else "A"
    calibrated = calibrators[base].apply(scores[base])
    if method.endswith("Rule"):
        prelabels, marked = apply_duplicate_rule(
            calibrated["prelabels"], float(context.settings["duplicate_rule"]["minimum_iou"])
        )
        calibrated = {**calibrated, "prelabels": prelabels, "rule_marked_boxes": marked}
    if base == "A" and "same_group_share" in calibrated["prelabels"]:
        calibrated["prelabels"] = calibrated["prelabels"].drop(columns=["same_group_share"])
    return calibrated


# --- evaluation on estimator_val -----------------------------------------------------------------


def box_auprc(context: Context, calibrated: dict, reference: dict) -> dict:
    prelabels = calibrated["prelabels"]
    base = (
        reference["prelabels"]
        .set_index(["image_id", "pred_id"])
        .loc[pd.MultiIndex.from_frame(prelabels[["image_id", "pred_id"]])]
    )
    groups = context.group_of(prelabels["image_id"])
    labels = {event: prelabels[label].to_numpy(bool) for event, label in EVENTS.items()}
    metric = b.macro_average_precision(
        labels, {event: prelabels[event].to_numpy(float) for event in EVENTS}
    )
    other = b.macro_average_precision(
        labels, {event: base[event].to_numpy(float) for event in EVENTS}
    )
    bootstrap = b.GroupBootstrap(groups, context.stats.resamples, context.stats.seed)
    return {
        "macro_auprc_vs_locked_a": b.paired_difference(bootstrap, metric, other, len(prelabels)),
        "per_event": {
            event: _round(b.safe_average_precision(labels[event], prelabels[event].to_numpy(float)))
            for event in EVENTS
        },
    }


def method_frame(context: Context, result: dict, per_image: pd.DataFrame) -> pd.DataFrame:
    expectations = result["expectations"]
    ratio = correction_ratio(
        expectations["predicted_correction_cost"],
        expectations["expected_ground_truth"],
        context.parameters.create,
    )
    routes = policy.route_cost_sensitive(result["predicted"], WORKFLOWS)
    frame = pd.DataFrame(
        {
            "predicted_effort_score": effort_score(ratio),
            "predicted_normalized_error": expectations["predicted_normalized_error"],
            "expected_add": expectations["expected_add"],
            "route": routes,
            "realized_decision_objective": policy.picked(
                result["realized"], routes, "decision_objective"
            ),
            "realized_quick_review_objective": result["realized"][
                "quick_review__decision_objective"
            ].to_numpy(),
        },
        index=expectations.index,
    )
    observed_ratio = correction_ratio(
        per_image.loc[frame.index, "realized__correction_cost"],
        per_image.loc[frame.index, "observed__ground_truth_count"],
        context.parameters.create,
    )
    frame["observed_effort_score"] = effort_score(observed_ratio)
    frame["observed_add"] = per_image.loc[frame.index, "observed__add_count"].to_numpy(float)
    return frame


def severity_context(context: Context, split_context):
    """A copy of a split context whose per-entry weight is the severity weight (the workflow
    model then reports the severity-weighted residual risk in its critical-error column)."""
    from dataclasses import replace as dataclass_replace

    tables = split_context.tables
    truth = context.ground_truth[
        context.ground_truth["image_id"].isin(set(tables["image_summary"]["image_id"]))
    ]
    entries = split_context.entries.copy()
    entries["critical_weight"] = entry_weights(
        entries,
        tables["prelabel_errors"],
        tables["missing_objects"],
        truth,
        context.severity,
        context.buckets,
    )
    return dataclass_replace(
        split_context,
        entries=entries,
        critical_size_counts=weighted_size_counts(truth, context.severity, context.buckets),
    )


def evaluate_methods(context: Context, val_scores: dict, calibrators: dict, priors) -> dict:
    from alce.object_errors.followup_analysis import FollowupData

    data = FollowupData()
    per_image = data.per_image
    p1 = p1_protocol(context.workflow_values["version"])
    side = int(context.locked["region_side_cells"])
    glance = float(context.locked["targeted_glance_seconds"])
    verify = float(context.locked["targeted_verify_seconds"])
    source = context.locked["missing_count_source"]
    tables = val_scores["tables"]
    truth = context.ground_truth[
        context.ground_truth["image_id"].isin(set(tables["image_summary"]["image_id"]))
    ]
    observed_severity = observed_quality(
        tables["prelabel_errors"],
        tables["missing_objects"],
        truth,
        per_image.index,
        context.severity,
        context.buckets,
    )
    reference = calibrated_method(context, "A", val_scores, calibrators)
    report, frames, calibrated_all = {}, {}, {}
    for method in METHODS:
        calibrated = calibrated_method(context, method, val_scores, calibrators)
        calibrated_all[method] = calibrated
        split_context = make_context(
            VALIDATION,
            calibrated,
            tables,
            context.sizes,
            context.ground_truth,
            context.buckets,
            context.parameters,
        )
        result = run_configuration(
            split_context, context.aggregation, context.parameters, p1, side, glance, verify, source
        )
        frame = method_frame(context, result, per_image)
        severity_result = run_configuration(
            severity_context(context, split_context),
            context.aggregation,
            context.parameters,
            p1,
            side,
            glance,
            verify,
            source,
        )
        frame["realized_severity_risk"] = policy.picked(
            severity_result["realized"], frame["route"].to_numpy(), "residual_critical_errors"
        )
        frame["realized_severity_risk_quick_review"] = severity_result["realized"][
            "quick_review__residual_critical_errors"
        ].to_numpy()
        frame["predicted_severity_quality"] = predicted_quality(
            calibrated,
            result["counts"],
            priors,
            context.severity,
            context.tolerance,
            context.minimum,
        ).to_numpy()
        frame["observed_severity_quality"] = observed_severity.loc[
            frame.index, "severity_quality_score"
        ].to_numpy()
        frames[method] = frame
        report[method] = {
            "rule_marked_boxes": calibrated.get("rule_marked_boxes", 0),
            "box_auprc": box_auprc(context, calibrated, reference),
        }
        _log(f"estimator_val {method} evaluated")
    groups = data.groups
    base = frames["A"]
    for method in METHODS:
        frame = frames[method]
        entry = report[method]
        entry["effort_score"] = context.stats.estimate(
            groups, frame["predicted_effort_score"], frame["observed_effort_score"]
        )
        entry["effort_score_mae_vs_locked_a"] = context.stats.difference(
            groups,
            np.abs(frame["predicted_effort_score"] - frame["observed_effort_score"]),
            np.abs(base["predicted_effort_score"] - base["observed_effort_score"]),
        )
        entry["decision_objective_cost_sensitive"] = {
            "mean": _round(frame["realized_decision_objective"].mean()),
            "vs_locked_a": context.stats.difference(
                groups, frame["realized_decision_objective"], base["realized_decision_objective"]
            ),
            "vs_quick_review": context.stats.difference(
                groups,
                frame["realized_decision_objective"],
                frame["realized_quick_review_objective"],
            ),
        }
        entry["severity"] = {
            "quality_score": context.stats.estimate(
                groups, frame["predicted_severity_quality"], frame["observed_severity_quality"]
            ),
            "realized_risk_cost_sensitive_mean": _round(frame["realized_severity_risk"].mean()),
            "realized_risk_quick_review_mean": _round(
                frame["realized_severity_risk_quick_review"].mean()
            ),
            "realized_risk_vs_locked_a": context.stats.difference(
                groups, frame["realized_severity_risk"], base["realized_severity_risk"]
            ),
        }
        entry["groups"] = {}
        for group in [
            "natural_good",
            "dense_good",
            "natural_bad",
            "sparse_bad",
            "dense_bad",
            "confident_but_wrong",
        ]:
            if group not in data.challenge:
                continue
            mask = data.mask(group)
            entry["groups"][group] = {
                "effort_score": context.stats.estimate(
                    groups[mask],
                    frame["predicted_effort_score"].to_numpy()[mask],
                    frame["observed_effort_score"].to_numpy()[mask],
                ),
                "route_share": {
                    k: _round(v)
                    for k, v in frame["route"][mask].value_counts(normalize=True).items()
                },
            }
        from alce.object_errors.corruption_experiment import _auroc_with_interval

        good, bad = data.mask("natural_good"), data.mask("natural_bad")
        chosen = good | bad
        entry["natural_good_bad_auroc"] = _auroc_with_interval(
            groups[chosen],
            bad[chosen],
            frame["predicted_effort_score"].to_numpy()[chosen],
            context.stats.resamples,
            context.stats.seed,
        )
        entry["route_share"] = {
            k: _round(v) for k, v in frame["route"].value_counts(normalize=True).items()
        }
    report["severity_sensitivity_observed"] = severity_sensitivity(
        context, tables, truth, per_image.index, data
    )
    return {"report": report, "frames": frames, "calibrated": calibrated_all, "data": data}


def severity_sensitivity(context: Context, tables, truth, image_ids, data) -> dict:
    """Observed SQS under one-at-a-time weight changes (the weights are assumptions)."""
    values = load_configuration("v5/severity")["sensitivity"]
    result = {}
    good, bad = data.mask("natural_good"), data.mask("natural_bad")
    for name, grid in values.items():
        for value in grid:
            settings = context.severity.with_values(**{name: float(value)})
            quality = observed_quality(
                tables["prelabel_errors"],
                tables["missing_objects"],
                truth,
                image_ids,
                settings,
                context.buckets,
            )["severity_quality_score"].to_numpy()
            result[f"{name}={value}"] = {
                "mean": _round(quality.mean()),
                "natural_good_mean": _round(quality[good].mean()),
                "natural_bad_mean": _round(quality[bad].mean()),
            }
    return result


# --- level cut points on cal-B ------------------------------------------------------------------


def cal_b_levels(context: Context, method_calibrated_cal_b: dict, frames: dict) -> dict:
    per_image_cal_b = pd.read_parquet(v5_experiment_path("p4", "per_image_cal_b.parquet"))
    per_image_cal_b = per_image_cal_b.set_index("image_id")
    observed = effort_score(
        correction_ratio(
            per_image_cal_b["realized__correction_cost"],
            per_image_cal_b["observed__ground_truth_count"],
            context.parameters.create,
        )
    )
    observed_levels = pd.Series(effort_level(observed, context.levels), index=per_image_cal_b.index)
    step = float(context.settings["level_thresholds"]["quantile_grid_step"])
    report = {}
    for method, calibrated in method_calibrated_cal_b.items():
        counts = engine.missing_count_split(calibrated, context.locked["missing_count_source"])
        expectations = engine.image_expectations(
            calibrated,
            counts,
            context.parameters,
            context.false_positive_weight,
            context.tolerance,
            context.minimum,
        )
        predicted = effort_score(
            correction_ratio(
                expectations["predicted_correction_cost"],
                expectations["expected_ground_truth"],
                context.parameters.create,
            )
        )
        predicted = pd.Series(predicted, index=expectations.index).reindex(observed_levels.index)
        medium_from, high_from, f1 = tune_level_thresholds(
            predicted.to_numpy(), observed_levels.to_numpy(), step
        )
        frame = frames[method]
        val_levels = effort_level(frame["observed_effort_score"], context.levels)
        report[method] = {
            "cal_b_cut_points": {
                "medium_from": _round(medium_from),
                "high_from": _round(high_from),
            },
            "cal_b_macro_f1": _round(f1),
            "estimator_val_original_cut_points": level_metrics(
                val_levels, classify_levels(frame["predicted_effort_score"], 0.2, 0.6)
            ),
            "estimator_val_cal_b_cut_points": level_metrics(
                val_levels,
                classify_levels(frame["predicted_effort_score"], medium_from, high_from),
            ),
        }
    return report


# --- S2B hurdle ---------------------------------------------------------------------------------


def hurdle_features(split: str) -> pd.DataFrame:
    prelabel_features, candidate_features = load_box_features(split)
    _, _, visual = load_split(split)
    visual = visual.set_index("image_id")
    aggregates = b.image_aggregate_features(prelabel_features, candidate_features, visual.index)
    return aggregates.join(visual)


def region_target_counts(tables: dict, image_ids) -> np.ndarray:
    missing = tables["missing_objects"]
    region = missing[missing["is_region_estimator_target"].astype(bool)]
    return region.groupby("image_id").size().reindex(image_ids, fill_value=0).to_numpy(float)


def fit_hurdle(context: Context, cal_scores: dict, ids_a) -> tuple[HurdleCountModel, object]:
    train_features = hurdle_features(TRAIN)
    tables = load_supervision_tables(TRAIN)
    model = HurdleCountModel.fit(
        train_features, region_target_counts(tables, train_features.index), context.seed
    )
    cal_features = hurdle_features(CALIBRATION).loc[list(ids_a)]
    expected = model.predict(cal_features)["expected"].to_numpy()
    mapping = fit_isotonic_calibration(
        expected,
        region_target_counts(cal_scores["tables"], cal_features.index),
        lower=0.0,
        upper=np.inf,
    )
    _log("hurdle fitted (estimator_train) and calibrated (cal-A)")
    return model, mapping


def with_region_count(calibrated: dict, counts: pd.Series) -> dict:
    region = dict(calibrated["region"])
    region["region_count"] = counts.reindex(np.asarray(region["image_id"])).to_numpy(float)
    if np.isnan(region["region_count"]).any():
        raise ValueError("images without a hurdle count")
    return {**calibrated, "region": region}


def evaluate_hurdle(context: Context, model, mapping, evaluation: dict, val_scores, calibrators):
    data = evaluation["data"]
    features = hurdle_features(VALIDATION)
    predicted = model.predict(features)
    calibrated_count = pd.Series(mapping(predicted["expected"].to_numpy()), index=features.index)
    calibrated = with_region_count(
        calibrated_method(context, "A", val_scores, calibrators), calibrated_count
    )
    p1 = p1_protocol(context.workflow_values["version"])
    split_context = make_context(
        VALIDATION,
        calibrated,
        val_scores["tables"],
        context.sizes,
        context.ground_truth,
        context.buckets,
        context.parameters,
    )
    result = run_configuration(
        split_context,
        context.aggregation,
        context.parameters,
        p1,
        int(context.locked["region_side_cells"]),
        float(context.locked["targeted_glance_seconds"]),
        float(context.locked["targeted_verify_seconds"]),
        context.locked["missing_count_source"],
    )
    frame = method_frame(context, result, data.per_image)
    base = evaluation["frames"]["A"]
    groups = data.groups
    index = frame.index
    region_targets = data.truth["expected_add_region_share"].reindex(index).to_numpy(float)
    presence_labels = region_targets >= 1
    hurdle_presence = predicted["presence"].reindex(index).to_numpy()
    baseline_share = data.per_image.loc[index, "expected_add_region_share"].to_numpy(float)
    bootstrap = b.GroupBootstrap(groups, context.stats.resamples, context.stats.seed)
    presence = b.paired_difference(
        bootstrap,
        lambda i: b.safe_roc_auc(presence_labels[i], hurdle_presence[i]),
        lambda i: b.safe_roc_auc(presence_labels[i], baseline_share[i]),
        len(index),
    )
    good = data.mask("natural_good")
    bias_change = context.stats.difference(
        groups[good],
        (frame["predicted_effort_score"] - frame["observed_effort_score"]).to_numpy()[good],
        (base["predicted_effort_score"] - base["observed_effort_score"]).to_numpy()[good],
    )
    add_mae = context.stats.difference(
        groups,
        np.abs(frame["expected_add"] - frame["observed_add"]),
        np.abs(base["expected_add"] - base["observed_add"]),
    )
    dense_bad = data.mask("dense_bad")
    dense_bad_change = float(
        (frame["expected_add"] - base["expected_add"]).to_numpy()[dense_bad].mean()
    )
    objective = context.stats.difference(
        groups, frame["realized_decision_objective"], base["realized_decision_objective"]
    )
    criteria = context.settings["keep_criteria"]["hurdle"]
    checks = {
        "presence_auroc_gain": {
            **presence,
            "passes": presence["difference"] is not None
            and presence["difference"] >= criteria["presence_auroc_gain_minimum"]
            and presence["ci95"][0] is not None
            and presence["ci95"][0] > 0,
        },
        "natural_good_effort_bias_change": {
            **bias_change,
            "passes": bias_change["ci95"][1] is not None and bias_change["ci95"][1] < 0,
        },
        "expected_add_mae_change": {
            **add_mae,
            "passes": add_mae["ci95"][1] is not None
            and add_mae["ci95"][1] <= criteria["expected_add_mae_ci_upper_maximum"],
        },
        "dense_bad_add_bias_change": {
            "value": _round(dense_bad_change),
            "passes": dense_bad_change >= criteria["dense_bad_add_bias_change_minimum"],
        },
        "decision_objective_change": {
            **objective,
            "passes": objective["ci95"][1] is not None
            and objective["ci95"][1] <= criteria["decision_objective_ci_upper_maximum"],
        },
    }
    keep = all(check["passes"] for check in checks.values())
    report = {
        "keep": keep,
        "checks": checks,
        "effort_score": context.stats.estimate(
            groups, frame["predicted_effort_score"], frame["observed_effort_score"]
        ),
        "groups": {
            group: {
                "expected_add_bias_before": _round(
                    (base["expected_add"] - base["observed_add"])
                    .to_numpy()[data.mask(group)]
                    .mean()
                ),
                "expected_add_bias_after": _round(
                    (frame["expected_add"] - frame["observed_add"])
                    .to_numpy()[data.mask(group)]
                    .mean()
                ),
                "effort_bias_after": _round(
                    (frame["predicted_effort_score"] - frame["observed_effort_score"])
                    .to_numpy()[data.mask(group)]
                    .mean()
                ),
            }
            for group in ["natural_good", "dense_good", "natural_bad", "sparse_bad", "dense_bad"]
        },
        "presence_auroc_hurdle_expected_count": _round(
            b.safe_roc_auc(presence_labels, calibrated_count.reindex(index).to_numpy())
        ),
        "decision": "keep" if keep else "stop: B2 share stays (negative result)",
    }
    return report, frame


# --- 5. controlled corruption -------------------------------------------------------------------


def _series_spearman(data: pd.DataFrame, natural: pd.DataFrame, column: str) -> float:
    from alce.object_errors.corruption_experiment import _level_rank

    values = []
    for image_id, rows in data.groupby("image_id"):
        if image_id not in natural.index or rows["applied_count"].max() == 0:
            continue
        levels = np.concatenate([[0.0], rows["fraction"].to_numpy(float)])
        series = np.concatenate([[natural.at[image_id, column]], rows[column].to_numpy(float)])
        order = np.argsort(levels)
        values.append(_level_rank(levels[order], series[order]))
    return _round(np.nanmean(values)) if values else None


def corruption_report(context: Context, assets: dict) -> dict:
    from alce.object_errors.corruption_experiment import (
        NATURAL,
        build_variants,
        development_sample,
        locked_prelabel_scores,
        observed_targets,
        raw_prelabel_scores,
        variant_expectations,
    )
    from alce.object_errors.followup_analysis import followup_settings
    from alce.object_errors.heads_experiment import feature_store
    from alce.object_errors.object_targets import ErrorSupervisionParameters

    followup = followup_settings()
    locked = dict(context.locked)
    locked["region_grid"] = list(load_scores(VALIDATION)["region"]["probabilities"].shape[1:])
    threshold = float(load_configuration("detector")["predict"]["prelabel_confidence_threshold"])
    minimum_iou = ErrorSupervisionParameters.from_configuration().matching_minimum_iou
    summary = load_supervision_tables(VALIDATION)["image_summary"]
    image_ids = development_sample(
        summary, int(followup["controlled_corruption"]["development_images"]), int(followup["seed"])
    )
    predictions, variants, variant_sizes, truth_by_image = build_variants(
        image_ids, followup, threshold, minimum_iou
    )
    _log(f"corruption: {len(variants)} variants")
    collected: list = []
    observed = observed_targets(
        predictions, variants, truth_by_image, context.parameters, collected
    )
    observed = observed.join(
        _observed_variant_severity(context, collected, variants, truth_by_image)
    )
    _log("corruption: observed targets done")
    raw = variant_raw_scores_with_context(predictions, variant_sizes, locked, context.device)
    source_of = variants.set_index("variant_id")["image_id"]
    store = feature_store()
    maps = dict(zip(image_ids, store.maps(image_ids), strict=True))
    prelabel_boxes = raw["prelabel_boxes"]
    sizes = context.manifest.set_index("image_id")[["width", "height"]]
    component_count = next(iter(maps.values())).shape[-1]
    pooled = np.zeros((len(prelabel_boxes), feature_size(component_count)), np.float32)
    for variant_id, rows in prelabel_boxes.groupby("image_id", sort=False):
        source = source_of[variant_id]
        pooled[rows.index] = pooled_box_features(
            maps[source],
            rows[BOX].to_numpy(float),
            float(sizes.at[source, "width"]),
            float(sizes.at[source, "height"]),
        )
    probabilities, iou = assets["verifier"].predict(pooled, context.device)
    verifier_frame = verifier_columns(
        probabilities,
        iou,
        prelabel_boxes["class_id"].to_numpy(int),
        context.severity.group_of_class,
    )
    features_with_verifier = raw["prelabel_features"].merge(
        pd.concat([prelabel_boxes[["image_id", "pred_id"]], verifier_frame], axis=1),
        on=["image_id", "pred_id"],
        how="left",
        validate="one_to_one",
    )
    _log("corruption: verifier features done")
    context_columns = prelabel_boxes[["image_id", "pred_id", *CONTEXT]]
    scores = {
        "A": locked_prelabel_scores(raw["prelabel_features"], locked).merge(
            context_columns, on=["image_id", "pred_id"]
        ),
        "A+V": raw_prelabel_scores(
            features_with_verifier, assets["head"].predict(features_with_verifier)
        )
        .merge(context_columns, on=["image_id", "pred_id"])
        .merge(
            features_with_verifier[["image_id", "pred_id", "same_group_share"]],
            on=["image_id", "pred_id"],
        ),
    }
    kept_by_variant = {
        key: rows[BOX].to_numpy(float) for key, rows in raw["kept_boxes"].groupby("image_id")
    }
    hurdle_visual = np.vstack(
        [
            uncovered_visual_features(
                maps[source_of[row.image_id]],
                kept_by_variant.get(row.image_id, np.zeros((0, 4))),
                float(row.width),
                float(row.height),
            )
            for row in variant_sizes.itertuples(index=False)
        ]
    )
    hurdle_frame = raw["aggregates"].join(
        pd.DataFrame(
            hurdle_visual,
            index=variant_sizes["image_id"].to_numpy(),
            columns=[c for c in assets["hurdle"].columns if c not in raw["aggregates"].columns],
        )
    )
    hurdle_counts = pd.Series(
        assets["hurdle_map"](assets["hurdle"].predict(hurdle_frame)["expected"].to_numpy()),
        index=hurdle_frame.index,
    )
    rule_iou = float(context.settings["duplicate_rule"]["minimum_iou"])
    methods = {
        "A": ("A", None),
        "A+V": ("A+V", None),
        "A+Rule": (
            "A",
            lambda c: {**c, "prelabels": apply_duplicate_rule(c["prelabels"], rule_iou)[0]},
        ),
        "A+V+Rule": (
            "A+V",
            lambda c: {**c, "prelabels": apply_duplicate_rule(c["prelabels"], rule_iou)[0]},
        ),
        "A+Hurdle": ("A", lambda c: with_region_count(c, hurdle_counts)),
    }
    data = variants.set_index("variant_id").join(observed)
    report = {
        "development_images": len(image_ids),
        "variants": len(variants),
        "note": (
            "Development sample of P4.1 (estimator_val): it shaped the Duplicate Rule and this "
            "analysis, so it is not an independent test. Components: mean change from the "
            "natural image, predicted vs observed. 'fixed_count' = effort score with G held at "
            "the natural image's value: it isolates the numerator (error cost) from the change "
            "of the denominator."
        ),
        "methods": {},
    }
    per_variant = {}
    for name, (base, adjust) in methods.items():
        calibrator = assets["calibrators"][base]
        expectations, calibrated = variant_expectations(
            raw, scores[base], calibrator, locked, context.parameters, adjust
        )
        frame = _variant_prediction_frame(context, expectations, calibrated, locked, assets)
        frame = data.join(frame)
        natural = frame[frame["operation"] == NATURAL].set_index("image_id")
        frame["predicted_effort_score_fixed_count"] = effort_score(
            correction_ratio(
                frame["predicted_correction_cost"],
                natural.loc[frame["image_id"], "expected_ground_truth"].to_numpy(),
                context.parameters.create,
            )
        )
        natural = frame[frame["operation"] == NATURAL].set_index("image_id")
        per_variant[name] = frame
        report["methods"][name] = _operation_responses(frame, natural)
        if name == "A":
            p4 = pd.read_parquet(v5_experiment_path("p4", "per_image_estimator_val.parquet"))
            p4 = p4.set_index("image_id")
            report["parity_locked_a_natural_vs_p4_max_abs_difference"] = _round(
                float(
                    np.abs(
                        natural["predicted_normalized_error"].to_numpy()
                        - p4.loc[natural.index, "predicted_normalized_error"].to_numpy()
                    ).max()
                )
            )
        _log(f"corruption: {name} scored")
    return {"report": report, "frames": per_variant}


def variant_raw_scores_with_context(predictions, variant_sizes, locked, device) -> dict:
    """Shared raw variant scores plus box context (class, size, coordinates) for rules,
    severity and the verifier."""
    from alce.object_errors.corruption_experiment import variant_raw_scores

    raw = variant_raw_scores(predictions, variant_sizes, locked, device)
    targets = load_configuration("v5/targets")["size_buckets"]
    threshold = float(load_configuration("detector")["predict"]["prelabel_confidence_threshold"])
    boxes = predictions[predictions["confidence"] >= threshold][
        ["image_id", "pred_id", "class_id", "confidence", *BOX]
    ]
    boxes = raw["prelabel_features"][["image_id", "pred_id"]].merge(
        boxes, on=["image_id", "pred_id"], how="left", validate="one_to_one"
    )
    area = (boxes["x2"] - boxes["x1"]) * (boxes["y2"] - boxes["y1"])
    boxes["size_bucket"] = size_bucket_of_area(
        area, float(targets["small_maximum_area"]), float(targets["medium_maximum_area"])
    )
    raw["prelabel_boxes"] = boxes.reset_index(drop=True)
    candidates = raw["candidates"].merge(
        raw["kept_boxes"][raw["kept_boxes"]["kind"] == "candidate"][["image_id", "pred_id", *BOX]],
        on=["image_id", "pred_id"],
        how="left",
    )
    candidate_area = (candidates["x2"] - candidates["x1"]) * (candidates["y2"] - candidates["y1"])
    raw["candidates"] = raw["candidates"].assign(
        size_bucket=size_bucket_of_area(
            candidate_area.to_numpy(),
            float(targets["small_maximum_area"]),
            float(targets["medium_maximum_area"]),
        )
    )
    raw["kept_boxes"] = raw["kept_boxes"].reset_index(drop=True)
    return raw


def _variant_prediction_frame(context, expectations, calibrated, locked, assets) -> pd.DataFrame:
    counts = engine.missing_count_split(calibrated, locked["missing_count_source"])
    quality = predicted_quality(
        calibrated, counts, assets["priors"], context.severity, context.tolerance, context.minimum
    )
    ratio = correction_ratio(
        expectations["predicted_correction_cost"],
        expectations["expected_ground_truth"],
        context.parameters.create,
    )
    return pd.DataFrame(
        {
            "predicted_effort_score": effort_score(ratio),
            "predicted_correction_cost": expectations["predicted_correction_cost"],
            "predicted_normalized_error": expectations["predicted_normalized_error"],
            "expected_add": expectations["expected_add"],
            "expected_delete": expectations["expected_delete"],
            "expected_duplicate": expectations["expected_duplicate"],
            "expected_resize": expectations["expected_resize"],
            "expected_relabel": expectations["expected_relabel"],
            "expected_ground_truth": expectations["expected_ground_truth"],
            "predicted_severity_error": 1.0 - quality,
        },
        index=expectations.index,
    )


def _observed_variant_severity(context, collected, variants, truth_by_image) -> pd.DataFrame:
    source_of = variants.set_index("variant_id")["image_id"]
    prelabel_rows, missing_rows, truth_parts = [], [], []
    for variant_id, prelabels, missing in collected:
        prelabel_rows.extend(prelabels)
        missing_rows.extend(missing)
        truth = truth_by_image.get(source_of[variant_id])
        if truth is not None:
            truth_parts.append(truth.assign(image_id=variant_id))
    prelabel_errors = pd.DataFrame(prelabel_rows)
    missing = pd.DataFrame(missing_rows)
    truth = pd.concat(truth_parts, ignore_index=True)
    if missing.empty:
        missing = pd.DataFrame(columns=["image_id", "gt_box_index"])
    quality = observed_quality(
        prelabel_errors,
        missing,
        truth,
        variants["variant_id"],
        context.severity,
        context.buckets,
    )
    return pd.DataFrame(
        {"observed_severity_error": 1.0 - quality["severity_quality_score"]}, index=quality.index
    )


def _operation_responses(frame: pd.DataFrame, natural: pd.DataFrame) -> dict:
    result = {}
    for operation, rows in frame[frame["operation"] != "natural"].groupby("operation"):
        base = natural.loc[rows["image_id"]]
        entry = {"series_spearman": {}, "change_by_fraction": {}}
        for predicted, observed in COMPONENTS.items():
            entry["series_spearman"][predicted] = {
                "predicted": _series_spearman(rows, natural, predicted),
                "observed": _series_spearman(rows, natural, observed),
            }
        for fraction, level in rows.groupby("fraction"):
            level_base = natural.loc[level["image_id"]]
            entry["change_by_fraction"][f"{fraction:g}"] = {
                predicted: {
                    "predicted": _round(
                        (level[predicted].to_numpy() - level_base[predicted].to_numpy()).mean()
                    ),
                    "observed": _round(
                        (level[observed].to_numpy() - level_base[observed].to_numpy()).mean()
                    ),
                }
                for predicted, observed in COMPONENTS.items()
            }
        entry["variants"] = int(len(rows))
        entry["natural_images"] = int(len(base.index.unique()))
        result[operation] = entry
    return result


# --- run ----------------------------------------------------------------------------------------


def acceptance_a_plus_verifier(context: Context, evaluation: dict, corruption: dict) -> dict:
    criteria = context.settings["keep_criteria"]["a_plus_verifier"]
    report = {}
    for method in ("A+V", "A+V+Rule"):
        entry = evaluation["report"][method]
        auprc = entry["box_auprc"]["macro_auprc_vs_locked_a"]
        mae = entry["effort_score_mae_vs_locked_a"]
        responses = corruption["report"]["methods"]
        improvements = {
            operation: {
                "locked_a": responses["A"][operation]["series_spearman"]["predicted_effort_score"][
                    "predicted"
                ],
                method: responses[method][operation]["series_spearman"]["predicted_effort_score"][
                    "predicted"
                ],
            }
            for operation in criteria["corruption_must_improve"]
        }
        same = responses[method]["relabel_same_group"]["change_by_fraction"]["1"][
            "predicted_severity_error"
        ]["predicted"]
        cross = responses[method]["relabel_cross_group"]["change_by_fraction"]["1"][
            "predicted_severity_error"
        ]["predicted"]
        checks = {
            "natural_macro_auprc_non_inferior": {
                **auprc,
                "passes": auprc["ci95"][0] is not None
                and auprc["ci95"][0] >= criteria["natural_macro_auprc_ci_lower_minimum"],
            },
            "effort_score_mae_non_inferior": {
                **mae,
                "passes": mae["ci95"][1] is not None
                and mae["ci95"][1] <= criteria["effort_score_mae_ci_upper_maximum"],
            },
            "corruption_spearman_improves": {
                "values": improvements,
                "passes": all(
                    (v[method] or -1) > (v["locked_a"] or -1) for v in improvements.values()
                ),
            },
            "relabel_same_group_below_cross_group_risk": {
                "same_group_severity_error_change": same,
                "cross_group_severity_error_change": cross,
                # the declared wording: same-group relabel must raise risk LESS than
                # cross-group relabel, so cross-group must raise it at all (a fall passes nothing)
                "passes": same is not None and cross is not None and cross > 0 and same < cross,
            },
        }
        report[method] = {
            "checks": checks,
            "keep": all(check["passes"] for check in checks.values()),
        }
    return report


def trained_assets(context: Context, retrain: bool):
    """Verifier, its out-of-fold training features and the A+V head: fitted once, then loaded
    (models/v5/p4_2) so that later evaluation steps can be rerun without refitting."""
    import joblib
    import torch

    models = models_directory()
    verifier_path = models / "visual_verifier.pt"
    head_path = models / "object_error_head_handcrafted_plus_verifier.joblib"
    out_of_fold_path = models / "visual_verifier_out_of_fold_estimator_train.parquet"
    if (
        not retrain
        and verifier_path.is_file()
        and head_path.is_file()
        and out_of_fold_path.is_file()
    ):
        saved = torch.load(verifier_path, map_location="cpu", weights_only=False)
        verifier = VisualVerifier(saved["mean"], saved["scale"], saved["state"], context.network)
        head, columns = joblib.load(head_path)
        _log("verifier and A+V head loaded")
        return verifier, head, columns, saved["info"]
    verifier, out_of_fold, info = train_verifier(context)
    head, columns = fit_head_with_verifier(context, out_of_fold)
    torch.save(
        {"mean": verifier.mean, "scale": verifier.scale, "state": verifier.state, "info": info},
        verifier_path,
    )
    joblib.dump((head, columns), head_path)
    out_of_fold.to_parquet(out_of_fold_path, index=False)
    return verifier, head, columns, info


def run_retake_alignment(device: str = "cuda", retrain: bool = False) -> dict:
    context = Context(device)
    output = v5_experiment_path("p4_2")
    output.mkdir(parents=True, exist_ok=True)
    models = models_directory()
    verifier, head, columns, verifier_info = trained_assets(context, retrain)
    import joblib

    val_scores = split_scores(
        context, VALIDATION, head, verifier_split_frame(context, verifier, VALIDATION)
    )
    cal_scores = split_scores(
        context, CALIBRATION, head, verifier_split_frame(context, verifier, CALIBRATION)
    )
    halves = calibration_halves(
        cal_scores["tables"]["image_summary"],
        float(context.aggregation["calibration_halves"]["cal_a_share"]),
        int(context.aggregation["seed"]),
    )
    ids_a, ids_b = halves.index[halves == CAL_A], halves.index[halves == CAL_B]
    calibrators = {
        "A": context.locked_calibrator,
        "A+V": refit_object_maps(
            context.locked_calibrator, subset(cal_scores["A+V"], ids_a)["prelabels"]
        ),
    }
    write_json(
        {name: calibrators["A+V"].maps[name].to_dict() for name in A_PARTS},
        models / "object_error_head_handcrafted_plus_verifier_cal_a_maps.json",
    )
    truth_train = context.ground_truth[
        context.ground_truth["image_id"].isin(
            set(load_supervision_tables(TRAIN)["image_summary"]["image_id"])
        )
    ]
    priors = SeverityPriors.fit(
        load_supervision_tables(TRAIN), truth_train, context.severity, context.buckets
    )
    write_json(priors.to_dict(), models / "severity_priors.json")
    _log("scores, calibration and severity priors ready")
    report = {
        "version": context.settings["version"],
        "git_commit": git_commit(),
        "protocol": (
            "estimator_train fit (verifier OOF for A+V stacking), cal-A isotonic maps, cal-B level "
            "cut points, estimator_val comparison (development split, not independent). Locked "
            "technical settings, anchor, lambda and cost profile unchanged. final_test not read."
        ),
        "verifier": {**verifier_info, "estimator_val_quality": verifier_quality(context, verifier)},
        "head_columns": columns,
    }
    evaluation = evaluate_methods(context, val_scores, calibrators, priors)
    report["ablation_estimator_val"] = evaluation["report"]
    cal_b_calibrated = {
        method: calibrated_method(
            context,
            method,
            {k: subset(v, ids_b) if k in ("A", "A+V") else v for k, v in cal_scores.items()},
            calibrators,
        )
        for method in METHODS
    }
    report["level_cut_points"] = cal_b_levels(context, cal_b_calibrated, evaluation["frames"])
    hurdle, hurdle_map = fit_hurdle(context, cal_scores, ids_a)
    joblib.dump({"model": hurdle, "map": hurdle_map.to_dict()}, models / "hurdle_count.joblib")
    report["hurdle"], hurdle_frame = evaluate_hurdle(
        context, hurdle, hurdle_map, evaluation, val_scores, calibrators
    )
    _log("hurdle evaluated")
    assets = {
        "verifier": verifier,
        "head": head,
        "calibrators": calibrators,
        "priors": priors,
        "hurdle": hurdle,
        "hurdle_map": hurdle_map,
    }
    corruption = corruption_report(context, assets)
    report["corruption"] = corruption["report"]
    report["acceptance_a_plus_verifier"] = acceptance_a_plus_verifier(
        context, evaluation, corruption
    )
    for method, frame in evaluation["frames"].items():
        frame.reset_index().to_parquet(
            output / f"per_image_estimator_val_{method.replace('+', '_plus_')}.parquet",
            index=False,
        )
    hurdle_frame.reset_index().to_parquet(
        output / "per_image_estimator_val_A_plus_Hurdle.parquet", index=False
    )
    pd.concat(
        [frame.assign(method=name) for name, frame in corruption["frames"].items()]
    ).reset_index().to_parquet(output / "corruption_methods_variants.parquet", index=False)
    write_json(report, output / "retake_alignment_report.json")
    return report
