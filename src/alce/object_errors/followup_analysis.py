"""P4.1 analyses on the locked P4 artifacts (configs/v5/followup.yaml).

No head is refit and final_test is not read. Everything starts from the per-image P4 outputs of
estimator_val (predicted components, realized workflow values, observed GT counts) plus the GT
supervision tables, which are used offline only:

  (1) quality-constrained policy: oracle versions and why it routes images to Manual,
  (3) sensitivity to the AI-reviewed DELETE boxes (40-box sample, no extrapolation),
  (4) oracle component replacement: one component of the image formula at a time replaced by
      its GT value, to see which one causes the bias of the challenge groups,
  (5) Normalized Correction Effort Score and its Low / Medium / High levels,
  (7) bias by the real number of missed objects and by correction action (regression to the
      mean).
All seconds are simulated (cost profile base_v1), not measured annotation time.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from alce.configuration import load_configuration, resolve_path
from alce.object_errors import decision_policy as policy
from alce.object_errors.aggregation_experiment import (
    VALIDATION,
    WORKFLOWS,
    Statistics,
    _project_path,
    _round,
)
from alce.object_errors.commands import (
    _read_ground_truth,
    git_commit,
    load_supervision_tables,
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
from alce.object_errors.head_scoring import aggregation_settings
from alce.object_errors.quality_score import combined_severity
from alce.object_errors.workflow_cost import WorkflowParameters

COMPONENT_COLUMNS = {
    "a": [
        "expected_delete",
        "expected_matched_severity",
        "expected_prelabel_cost",
        "expected_prelabel_error_objects",
    ],
    "b1": ["expected_add_b1"],
    "b2": ["expected_add_region_share"],
}
ACTIONS = {
    "add": ("expected_add", "observed__add_count", "create"),
    "delete": ("expected_delete", "observed__delete_count", "delete"),
    "resize": ("expected_resize", "observed__resize_count", "resize"),
    "relabel": ("expected_relabel", "observed__relabel_count", "relabel"),
}


def followup_settings() -> dict:
    return load_configuration("v5/followup")


# --- image formula --------------------------------------------------------------------------


def image_formula(
    components: pd.DataFrame, parameters: WorkflowParameters, false_positive_weight: float
) -> pd.DataFrame:
    """Normalized error, Correction Effort and effort ratio from per-image component values
    (the same formula as aggregation_engine.image_expectations, at image level)."""
    add = components["expected_add_b1"] + components["expected_add_region_share"]
    delete = components["expected_delete"]
    ground_truth = components["prelabel_count"] - delete + add
    false_positive = false_positive_weight * delete
    denominator = ground_truth + false_positive
    numerator = add + components["expected_matched_severity"] + false_positive
    normalized = np.where(denominator > 0, numerator / denominator.where(denominator > 0, 1), 0)
    cost = components["expected_prelabel_cost"] + parameters.create * add
    ratio = correction_ratio(cost, ground_truth, parameters.create)
    return pd.DataFrame(
        {
            "normalized_error": np.clip(normalized, 0.0, 1.0),
            "correction_cost": cost,
            "ground_truth": ground_truth,
            "add": add,
            "correction_ratio": ratio,
            "effort_score": effort_score(ratio),
        },
        index=components.index,
    )


def ground_truth_components(tables: dict, parameters: WorkflowParameters) -> pd.DataFrame:
    """GT value of every formula component per image (offline evaluation only)."""
    summary = tables["image_summary"].set_index("image_id")
    errors = tables["prelabel_errors"]
    matched = errors[errors["is_matched"].astype(bool)]
    severity = pd.Series(
        combined_severity(matched["localization_severity"], matched["needs_relabel"].astype(float)),
        index=matched.index,
    )
    prelabel_cost = np.where(
        errors["needs_delete"],
        parameters.delete,
        errors["needs_resize"].astype(float) * parameters.resize
        + errors["needs_relabel"].astype(float) * parameters.relabel,
    )
    missing = tables["missing_objects"]
    region = missing["is_region_estimator_target"].astype(bool)
    index = summary.index

    def per_image(values, image_ids) -> pd.Series:
        return pd.Series(np.asarray(values, float)).groupby(np.asarray(image_ids)).sum()

    return pd.DataFrame(
        {
            "prelabel_count": summary["prelabel_count"].astype(float),
            "expected_delete": summary["delete_count"].astype(float),
            "expected_matched_severity": per_image(severity, matched["image_id"]).reindex(
                index, fill_value=0.0
            ),
            "expected_prelabel_cost": per_image(prelabel_cost, errors["image_id"]).reindex(
                index, fill_value=0.0
            ),
            "expected_prelabel_error_objects": summary["prelabel_error_object_count"].astype(float),
            "expected_add_b1": per_image(~region, missing["image_id"]).reindex(
                index, fill_value=0.0
            ),
            "expected_add_region_share": per_image(region, missing["image_id"]).reindex(
                index, fill_value=0.0
            ),
        },
        index=index,
    )


# --- loading --------------------------------------------------------------------------------


class FollowupData:
    def __init__(
        self,
        per_image: pd.DataFrame | None = None,
        tables: dict | None = None,
        membership: pd.DataFrame | None = None,
        locked: dict | None = None,
    ) -> None:
        """estimator_val inputs by default; P5 passes the final_test per-image table, tables,
        challenge membership and the final locked protocol."""
        self.settings = followup_settings()
        self.aggregation = aggregation_settings()
        workflow_values = load_configuration("v5/workflow")
        self.parameters = WorkflowParameters.from_configuration(None, workflow_values)
        targets = load_configuration("v5/targets")
        self.false_positive_weight = float(targets["quality_score"]["false_positive_weight"])
        if per_image is None:
            per_image = pd.read_parquet(
                v5_experiment_path("p4", "per_image_estimator_val.parquet")
            ).set_index("image_id")
        self.per_image = per_image
        self.tables = tables if tables is not None else load_supervision_tables(VALIDATION)
        self.truth = ground_truth_components(self.tables, self.parameters).reindex(
            self.per_image.index
        )
        self.groups = self.per_image["observed__group_id"].to_numpy()
        bootstrap = self.aggregation["bootstrap"]
        self.stats = Statistics(int(bootstrap["resamples"]), int(bootstrap["seed"]))
        if membership is None:
            membership = pd.read_parquet(
                _project_path(self.aggregation["evaluation"]["challenge_membership"])
            )
        membership = membership[~membership["is_synthetic"].astype(bool)]
        self.challenge = {name: set(rows["image_id"]) for name, rows in membership.groupby("group")}
        self.locked = locked or json.loads(
            (resolve_path("models") / "v5" / "locked_protocol.json").read_text(encoding="utf-8")
        )
        self.levels = EffortLevels(
            float(self.settings["effort_score"]["medium_from"]),
            float(self.settings["effort_score"]["high_from"]),
        )

    def mask(self, group: str) -> np.ndarray:
        if group == "overall":
            return np.ones(len(self.per_image), bool)
        return self.per_image.index.isin(self.challenge[group])

    def predicted_components(self) -> pd.DataFrame:
        columns = ["prelabel_count", *sum(COMPONENT_COLUMNS.values(), [])]
        return self.per_image[columns].astype(float)

    def observed(self) -> pd.DataFrame:
        return image_formula(self.truth, self.parameters, self.false_positive_weight)


# --- (5) effort score -------------------------------------------------------------------------


def effort_score_report(data: FollowupData) -> tuple[dict, pd.DataFrame]:
    predicted = image_formula(
        data.predicted_components(), data.parameters, data.false_positive_weight
    )
    observed = data.observed()
    frame = pd.DataFrame(
        {
            "observed_correction_ratio": observed["correction_ratio"],
            "observed_effort_score": observed["effort_score"],
            "observed_effort_level": effort_level(observed["effort_score"], data.levels),
            "predicted_correction_ratio": predicted["correction_ratio"],
            "predicted_effort_score": predicted["effort_score"],
            "predicted_effort_level": effort_level(predicted["effort_score"], data.levels),
        },
        index=data.per_image.index,
    )
    check = float(
        np.abs(observed["correction_cost"] - data.per_image["realized__correction_cost"]).max()
    )
    report = {
        "definition": (
            "effort_score = min(1, correction seconds / (create seconds * max(G, 1))); "
            "observed: GT operations and GT count; predicted: expected operations and "
            "G-hat = P - E[DELETE] + E[ADD]. Levels: low < 0.2 <= medium < 0.6 <= high "
            "(V4 retake levels). Distinct from PQS (error share), workload and J."
        ),
        "check_observed_cost_matches_realized_max_abs_difference": _round(check),
        "groups": {},
    }
    for group in data.settings["oracle_replacement"]["groups"] + [
        "sparse_good",
        "natural_bad",
    ]:
        mask = data.mask(group)
        groups = data.groups[mask]
        entry = {
            "images": int(mask.sum()),
            "effort_score": data.stats.estimate(
                groups,
                frame["predicted_effort_score"].to_numpy()[mask],
                frame["observed_effort_score"].to_numpy()[mask],
            ),
            "correction_ratio_unbounded": data.stats.estimate(
                groups,
                frame["predicted_correction_ratio"].to_numpy()[mask],
                frame["observed_correction_ratio"].to_numpy()[mask],
            ),
            "observed_ratio_above_one_share": _round(
                (frame["observed_correction_ratio"].to_numpy()[mask] > 1).mean()
            ),
            "levels": level_metrics(
                frame["observed_effort_level"].to_numpy()[mask],
                frame["predicted_effort_level"].to_numpy()[mask],
            ),
        }
        report["groups"][group] = entry
    return report, frame


# --- (4) oracle component replacement ---------------------------------------------------------


def oracle_replacement_report(data: FollowupData) -> dict:
    predicted_components = data.predicted_components()
    observed = data.observed()
    target = data.per_image["observed__normalized_error"].to_numpy(float)
    report = {
        "check_gt_formula_reproduces_target_max_abs_difference": _round(
            np.abs(observed["normalized_error"].to_numpy() - target).max()
        ),
        "check_model_formula_reproduces_p4_prediction_max_abs_difference": _round(
            np.abs(
                image_formula(predicted_components, data.parameters, data.false_positive_weight)[
                    "normalized_error"
                ].to_numpy()
                - data.per_image["predicted_normalized_error"].to_numpy(float)
            ).max()
        ),
        "note": (
            "Each variant replaces the listed components by their GT value and keeps the others "
            "predicted. a = object-error head (DELETE, matched severity, pre-label cost); b1 = "
            "candidate count (missed objects of group C); b2 = region count (group R). GT is "
            "used offline only."
        ),
        "groups": {},
    }
    variants = {"model": []} | {
        name: list(parts)
        for name, parts in data.settings["oracle_replacement"]["components"].items()
    }
    formulas = {}
    for name, parts in variants.items():
        components = predicted_components.copy()
        for part in parts:
            for column in COMPONENT_COLUMNS[part]:
                components[column] = data.truth[column]
        formulas[name] = image_formula(components, data.parameters, data.false_positive_weight)
    quantities = {
        "normalized_error": "normalized_error",
        "correction_cost": "correction_cost",
        "effort_score": "effort_score",
        "add": "add",
    }
    for group in data.settings["oracle_replacement"]["groups"]:
        mask = data.mask(group)
        groups = data.groups[mask]
        entry = {"images": int(mask.sum())}
        for quantity, column in quantities.items():
            observed_values = observed[column].to_numpy()[mask]
            rows = {}
            for name, formula in formulas.items():
                predicted_values = formula[column].to_numpy()[mask]
                estimate = data.stats.estimate(groups, predicted_values, observed_values)
                rows[name] = {
                    "bias": estimate["bias"],
                    "bias_ci95": estimate["bias_ci95"],
                    "mae": estimate["mae"],
                    "spearman": estimate["spearman"],
                }
            base = abs(rows["model"]["bias"]) or np.nan
            for name in rows:
                rows[name]["bias_share_removed"] = _round(1 - abs(rows[name]["bias"]) / base)
            entry[quantity] = rows
        report["groups"][group] = entry
    return report


# --- (7) bias by real missing count and action ------------------------------------------------


def _bins(values: np.ndarray, edges: list[float]) -> np.ndarray:
    labels = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        labels.append(f"{int(low)}" if high - low == 1 else f"{int(low)}-{int(high) - 1}")
    position = np.digitize(values, edges[1:-1], right=False)
    return np.asarray(labels)[position]


def bias_report(data: FollowupData) -> dict:
    frame = data.per_image
    settings = data.settings["bias_analysis"]
    observed_cost = frame["realized__correction_cost"].to_numpy(float)
    predicted_cost = frame["predicted_correction_cost"].to_numpy(float)
    unit = {
        "create": data.parameters.create,
        "delete": data.parameters.delete,
        "resize": data.parameters.resize,
        "relabel": data.parameters.relabel,
    }
    missing_bins = _bins(
        frame["observed__add_count"].to_numpy(float), settings["missing_count_bins"]
    )
    report = {"by_real_missing_count": {}, "by_action": {}, "slopes": {}}
    for label in dict.fromkeys(
        _bins(
            np.asarray(settings["missing_count_bins"][:-1], float), settings["missing_count_bins"]
        )
    ):
        mask = missing_bins == label
        if not mask.any():
            continue
        groups = data.groups[mask]
        entry = {
            "images": int(mask.sum()),
            "correction_effort": data.stats.estimate(
                groups, predicted_cost[mask], observed_cost[mask]
            ),
            "normalized_error_bias": data.stats.estimate(
                groups,
                frame["predicted_normalized_error"].to_numpy(float)[mask],
                frame["observed__normalized_error"].to_numpy(float)[mask],
            )["bias"],
            "cost_bias_by_action_seconds": {},
        }
        for action, (expected, observed, price) in ACTIONS.items():
            difference = frame[expected].to_numpy(float) - frame[observed].to_numpy(float)
            entry["cost_bias_by_action_seconds"][action] = _round(
                unit[price] * difference[mask].mean()
            )
            entry[f"count_bias_{action}"] = _round(difference[mask].mean())
        report["by_real_missing_count"][label] = entry
    for action, (expected, observed, _price) in ACTIONS.items():
        observed_values = frame[observed].to_numpy(float)
        predicted_values = frame[expected].to_numpy(float)
        action_bins = _bins(observed_values, settings["action_count_bins"])
        rows = {}
        for label in dict.fromkeys(
            _bins(
                np.asarray(settings["action_count_bins"][:-1], float),
                settings["action_count_bins"],
            )
        ):
            mask = action_bins == label
            if not mask.any():
                continue
            rows[label] = {
                "images": int(mask.sum()),
                "observed_mean": _round(observed_values[mask].mean()),
                "predicted_mean": _round(predicted_values[mask].mean()),
                "bias": _round((predicted_values - observed_values)[mask].mean()),
            }
        report["by_action"][action] = rows
        report["slopes"][action] = _slopes(predicted_values, observed_values)
    report["slopes"]["correction_effort"] = _slopes(predicted_cost, observed_cost)
    report["slopes"]["normalized_error"] = _slopes(
        frame["predicted_normalized_error"].to_numpy(float),
        frame["observed__normalized_error"].to_numpy(float),
    )
    report["note"] = (
        "Regression to the mean shows as prediction-on-observation slope < 1 (high values "
        "under-predicted, low values over-predicted). observation-on-prediction slope ~ 1 means "
        "the predictions are calibrated in the mean (E[observed | predicted] = predicted)."
    )
    return report


def _slopes(predicted: np.ndarray, observed: np.ndarray) -> dict:
    def slope(y, x) -> float:
        x_centred = x - x.mean()
        denominator = (x_centred**2).sum()
        return float((x_centred * (y - y.mean())).sum() / denominator) if denominator else np.nan

    return {
        "prediction_on_observation": _round(slope(predicted, observed)),
        "observation_on_prediction": _round(slope(observed, predicted)),
        "standard_deviation_ratio_predicted_to_observed": _round(
            predicted.std() / observed.std() if observed.std() else np.nan
        ),
    }


# --- (1) quality-constrained policy ------------------------------------------------------------


def _realized_frame(per_image: pd.DataFrame, prefix: str) -> pd.DataFrame:
    columns = [c for c in per_image.columns if c.startswith(prefix)]
    return per_image[columns].rename(columns=lambda c: c[len(prefix) :])


def _route_realized_quality(realized: pd.DataFrame, workflows: list[str], level: float):
    """Oracle: lowest realized workload among workflows whose realized residual <= level."""
    return policy.route_quality_constrained(realized, workflows, level)


def quality_constrained_report(data: FollowupData) -> dict:
    per_image = data.per_image
    predicted = _realized_frame(per_image, "predicted__")
    realized = _realized_frame(per_image, "realized__")
    settings = data.settings["quality_constrained"]
    quality_main = float(data.locked["quality_level_main"])
    factors = [float(v) for v in data.locked["quality_levels_relative_to_main"]]
    report = {
        "quality_level_main": _round(quality_main),
        "levels": {},
        "residual_prediction": {},
        "manual_routes_main": {},
    }
    for factor in factors:
        level = quality_main * factor
        routes = {"model": policy.route_quality_constrained(predicted, WORKFLOWS, level)}
        for name, workflows in settings["oracle_workflow_sets"].items():
            routes[f"oracle_{name}"] = _route_realized_quality(realized, workflows, level)
        entry = {"quality_level": _round(level)}
        for name, route in routes.items():
            values = policy.policy_values(realized, route)
            entry[name] = {
                "annotation_workload": _round(values["annotation_workload"].mean()),
                "residual_errors": _round(values["residual_errors"].mean()),
                "violation_rate": _round((values["residual_errors"] > level).mean()),
                "manual_share": _round((route == "manual").mean()),
                "route_share": {w: _round((route == w).mean()) for w in np.unique(route)},
            }
        model_values = policy.policy_values(realized, routes["model"])
        oracle_values = policy.policy_values(realized, routes["oracle_model_flags"])
        entry["model - oracle_model_flags workload"] = data.stats.difference(
            data.groups,
            model_values["annotation_workload"].to_numpy(),
            oracle_values["annotation_workload"].to_numpy(),
        )
        report["levels"][f"x{factor}"] = entry
    # how well each workflow's residual errors are predicted
    bins = settings["predicted_residual_bins"]
    for workflow in WORKFLOWS:
        p = predicted[f"{workflow}__residual_errors"].to_numpy(float)
        r = realized[f"{workflow}__residual_errors"].to_numpy(float)
        labels = _bins(p, bins)
        report["residual_prediction"][workflow] = {
            "predicted_mean": _round(p.mean()),
            "realized_mean": _round(r.mean()),
            "bias": _round((p - r).mean()),
            "spearman": _round(pd.Series(p).corr(pd.Series(r), method="spearman")),
            "by_predicted_bin": {
                label: {
                    "images": int((labels == label).sum()),
                    "predicted_mean": _round(p[labels == label].mean()),
                    "realized_mean": _round(r[labels == label].mean()),
                }
                for label in dict.fromkeys(labels[np.argsort(p)])
            },
        }
    # the images the main policy sends to Manual
    main_route = policy.route_quality_constrained(predicted, WORKFLOWS, quality_main)
    oracle_route = _route_realized_quality(
        realized, settings["oracle_workflow_sets"]["model_flags"], quality_main
    )
    manual = main_route == "manual"
    non_manual = [w for w in WORKFLOWS if w != "manual"]
    best_predicted = np.column_stack(
        [predicted[f"{w}__residual_errors"].to_numpy(float) for w in non_manual]
    ).min(axis=1)
    best_realized = np.column_stack(
        [realized[f"{w}__residual_errors"].to_numpy(float) for w in non_manual]
    ).min(axis=1)
    report["manual_routes_main"] = {
        "images": int(manual.sum()),
        "share": _round(manual.mean()),
        "reason_no_other_workflow_predicted_feasible_share": _round(
            (best_predicted[manual] > quality_main).mean()
        ),
        "of_those_a_non_manual_workflow_was_feasible_in_reality_share": _round(
            (best_realized[manual] <= quality_main).mean()
        ),
        "predicted_best_non_manual_residual_mean": _round(best_predicted[manual].mean()),
        "realized_best_non_manual_residual_mean": _round(best_realized[manual].mean()),
        "predicted_manual_residual_mean": _round(
            predicted["manual__residual_errors"].to_numpy(float)[manual].mean()
        ),
        "realized_manual_residual_mean": _round(
            realized["manual__residual_errors"].to_numpy(float)[manual].mean()
        ),
        "realized_manual_violation_share": _round(
            (realized["manual__residual_errors"].to_numpy(float)[manual] > quality_main).mean()
        ),
        "observed_ground_truth_mean": _round(
            per_image["observed__ground_truth_count"].to_numpy(float)[manual].mean()
        ),
        "observed_ground_truth_mean_other_images": _round(
            per_image["observed__ground_truth_count"].to_numpy(float)[~manual].mean()
        ),
        "observed_add_mean": _round(
            per_image["observed__add_count"].to_numpy(float)[manual].mean()
        ),
        "oracle_route_share_on_these_images": {
            w: _round((oracle_route[manual] == w).mean()) for w in np.unique(oracle_route)
        },
        "realized_workload_manual_minus_oracle_choice_mean": _round(
            (
                realized["manual__annotation_workload"].to_numpy(float)[manual]
                - policy.picked(realized, oracle_route, "annotation_workload")[manual]
            ).mean()
        ),
    }
    return report


# --- (3) DELETE audit sensitivity --------------------------------------------------------------


def delete_audit_sensitivity(data: FollowupData) -> dict:
    """Rebuild the supervision of the images of the audit sample with the AI-reviewed boxes of
    a scenario added to a copy of their GT; report how the observed targets and the model's
    errors on those images move. The original GT is never written."""
    from alce.object_errors.object_targets import (
        ErrorSupervisionParameters,
        build_image_error_supervision,
    )
    from alce.object_errors.supervision_dataset import GROUND_TRUTH_COLUMNS, PREDICTION_COLUMNS
    from alce.pipeline import load_predictions

    settings = data.settings["delete_audit_sensitivity"]
    sample = pd.read_csv(_project_path(settings["sample"]))
    if sample["ai_review_category"].isna().any():
        raise ValueError("the audit sample has boxes without an AI review category")
    image_ids = sorted(sample["image_id"].unique())
    parameters = ErrorSupervisionParameters.from_configuration()
    predictions = load_predictions(VALIDATION)
    predictions = predictions[predictions["image_id"].isin(image_ids)]
    truth = _read_ground_truth()
    truth = truth[truth["image_id"].isin(image_ids)]
    frame = data.per_image.loc[image_ids]
    predicted_effort = image_formula(
        data.predicted_components().loc[image_ids], data.parameters, data.false_positive_weight
    )
    report = {
        "scope": (
            "40 sampled DELETE boxes on their images only (AI visual review, not a human audit). "
            "Not extrapolated to the dataset; GT is copied, never modified."
        ),
        "images": len(image_ids),
        "boxes_by_category": sample["ai_review_category"].value_counts().to_dict(),
        "scenarios": {},
    }
    calibrated_delete = _audit_box_p_delete(sample)
    for name, categories in settings["scenarios"].items():
        promoted = sample[sample["ai_review_category"].isin(categories)]
        rows = []
        for image_id in image_ids:
            image_predictions = predictions[predictions["image_id"] == image_id]
            image_truth = truth[truth["image_id"] == image_id][GROUND_TRUTH_COLUMNS]
            extra = image_predictions[
                image_predictions["pred_id"].isin(
                    promoted.loc[promoted["image_id"] == image_id, "pred_id"]
                )
            ]
            if len(extra):
                start = int(image_truth["box_index"].max()) + 1 if len(image_truth) else 0
                added = extra[["x1", "y1", "x2", "y2", "class_id"]].assign(
                    box_index=np.arange(start, start + len(extra)), occluded=False, truncated=False
                )
                image_truth = pd.concat(
                    [image_truth, added[GROUND_TRUTH_COLUMNS]], ignore_index=True
                )
            result = build_image_error_supervision(
                image_id, image_predictions[PREDICTION_COLUMNS], image_truth, parameters
            )
            summary = result.summary
            cost = (
                data.parameters.create * summary["add_count"]
                + data.parameters.delete * summary["delete_count"]
                + sum(
                    data.parameters.resize * row["needs_resize"]
                    + data.parameters.relabel * row["needs_relabel"]
                    for row in result.prelabel_rows
                    if not row["needs_delete"]
                )
            )
            ratio = correction_ratio(cost, summary["ground_truth_count"], data.parameters.create)
            rows.append(
                {
                    "image_id": image_id,
                    "normalized_error": summary["normalized_error"],
                    "correction_cost": cost,
                    "effort_score": float(effort_score(ratio)),
                    "delete_count": summary["delete_count"],
                }
            )
        observed = pd.DataFrame(rows).set_index("image_id").loc[image_ids]
        promoted_ids = set(zip(promoted["image_id"], promoted["pred_id"], strict=True))
        still_delete = np.array(
            [
                (i, p) not in promoted_ids
                for i, p in zip(sample["image_id"], sample["pred_id"], strict=True)
            ]
        )
        entry = {
            "promoted_boxes": len(promoted),
            "observed_mean": {
                "normalized_error": _round(observed["normalized_error"].mean()),
                "correction_cost": _round(observed["correction_cost"].mean()),
                "effort_score": _round(observed["effort_score"].mean()),
                "delete_count": _round(observed["delete_count"].mean()),
            },
            "model_error_on_these_images": {
                "normalized_error_bias": _round(
                    (frame["predicted_normalized_error"] - observed["normalized_error"]).mean()
                ),
                "normalized_error_mae": _round(
                    (frame["predicted_normalized_error"] - observed["normalized_error"])
                    .abs()
                    .mean()
                ),
                "correction_cost_bias": _round(
                    (predicted_effort["correction_cost"] - observed["correction_cost"]).mean()
                ),
                "correction_cost_mae": _round(
                    (predicted_effort["correction_cost"] - observed["correction_cost"]).abs().mean()
                ),
                "effort_score_bias": _round(
                    (predicted_effort["effort_score"] - observed["effort_score"]).mean()
                ),
            },
            "sample_boxes_delete_rate_by_kind": {
                kind: _round(still_delete[(sample["sample_kind"] == kind).to_numpy()].mean())
                for kind in sample["sample_kind"].unique()
            },
            "sample_boxes_mean_calibrated_p_delete_by_kind": {
                kind: _round(calibrated_delete[(sample["sample_kind"] == kind).to_numpy()].mean())
                for kind in sample["sample_kind"].unique()
            },
        }
        report["scenarios"][name] = entry
    return report


def _audit_box_p_delete(sample: pd.DataFrame) -> np.ndarray:
    """Calibrated p_delete of the audited boxes (locked calibration maps)."""
    from alce.object_errors.head_calibration import HeadCalibration
    from alce.object_errors.head_scoring import load_scores

    locked = json.loads(
        (resolve_path("models") / "v5" / "locked_protocol.json").read_text(encoding="utf-8")
    )
    calibrator = HeadCalibration.from_dict(locked["calibration_maps"])
    calibrated = calibrator.apply(load_scores(VALIDATION))["prelabels"]
    keyed = calibrated.set_index(["image_id", "pred_id"])["p_delete"]
    return keyed.loc[list(zip(sample["image_id"], sample["pred_id"], strict=True))].to_numpy(float)


# --- run ----------------------------------------------------------------------------------------


def run_followup() -> dict:
    data = FollowupData()
    output = v5_experiment_path("p4_1")
    output.mkdir(parents=True, exist_ok=True)
    effort, effort_frame = effort_score_report(data)
    report = {
        "version": data.settings["version"],
        "git_commit": git_commit(),
        "locked_protocol_commit": data.locked.get("provenance", {}).get("git_commit"),
        "note": (
            "estimator_val, not an independent test (used for P3 model selection and P4 "
            "comparisons). Simulated seconds, not measured annotation time. final_test not read."
        ),
        "quality_constrained": quality_constrained_report(data),
        "oracle_component_replacement": oracle_replacement_report(data),
        "effort_score": effort,
        "bias_analysis": bias_report(data),
        "delete_audit_sensitivity": delete_audit_sensitivity(data),
    }
    effort_frame.reset_index().to_parquet(
        output / "effort_score_estimator_val.parquet", index=False
    )
    write_json(report, output / "followup_report.json")
    return report
