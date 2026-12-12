"""P4.2 limit analyses on the development controlled corruption (offline, GT used for analysis
only; the main formula is not changed and nothing here is used at inference).

(4) Effort-score denominator. score = min(1, CC / (create x max(G, 1))). On the same variants the
    predicted score is recomputed with one ingredient replaced by its GT value:
      oracle_count_denominator     predicted CC / true G            (GT count oracle)
      fixed_reference_denominator  predicted CC / predicted G of the clean natural image
      oracle_numerator             true CC / predicted G
      oracle_add                   E[ADD] -> true ADD in CC and in G
      oracle_delete                E[DELETE] -> true DELETE in CC and in G
      oracle_add_delete            both (then predicted G == true G by construction)
      oracle_all                   true CC / true G (== the observed score)
    so that the error is split between the numerator, the denominator and the E[ADD] / E[DELETE]
    estimates that feed both. Neither the GT count nor the clean reference exists at inference.

(5) Severity (SQS = 1 - weighted errors / weighted objects). Numerator and denominator are
    checked separately (predicted, observed, mixed), and the inference formula is fed GT inputs:
      oracle_inputs_inference_weights   GT events / IoU / missed objects, object weights as at
                                        inference (assigned class, class x size prior)
      oracle_inputs_true_class_weights  as above with the GT class of matched boxes
      oracle_inputs_true_weights        GT object weights (must reproduce the observed SQS up to
                                        the localization term if formula and target agree)
    A gap between the last one and the observed SQS points to the formula / definition; a gap
    between the predicted and the oracle-input SQS points to the estimators.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alce.configuration import load_configuration
from alce.object_errors import aggregation_engine as engine
from alce.object_errors.aggregation_experiment import VALIDATION, _round
from alce.object_errors.box_rules import apply_box_rules
from alce.object_errors.commands import (
    git_commit,
    load_supervision_tables,
    v5_experiment_path,
    write_json,
)
from alce.object_errors.effort_score import effort_score
from alce.object_errors.head_scoring import load_scores
from alce.object_errors.retake_alignment import (
    CONTEXT,
    TRAIN,
    Context,
    _log,
    _series_spearman,
    variant_raw_scores_with_context,
)
from alce.object_errors.severity import (
    SeverityPriors,
    ground_truth_object_weights,
    observed_quality,
    predicted_quality_parts,
    same_group,
)

DENOMINATOR_SCENARIOS = (
    "predicted",
    "oracle_count_denominator",
    "fixed_reference_denominator",
    "oracle_numerator",
    "oracle_add",
    "oracle_delete",
    "oracle_add_delete",
    "oracle_all",
)
SEVERITY_SCENARIOS = (
    "predicted",
    "predicted_numerator_observed_denominator",
    "observed_numerator_predicted_denominator",
    "oracle_inputs_inference_weights",
    "oracle_inputs_true_class_weights",
    "oracle_inputs_true_weights",
    "observed",
)


def _score(numerator, denominator, create: float) -> np.ndarray:
    count = np.maximum(np.asarray(denominator, float), 1.0)
    return effort_score(np.maximum(np.asarray(numerator, float), 0.0) / (create * count))


def denominator_scores(frame: pd.DataFrame, parameters) -> pd.DataFrame:
    """Scenario scores per variant. `frame` needs the predicted and observed components and
    `reference_ground_truth` (predicted G of the variant's natural image)."""
    create, delete = parameters.create, parameters.delete
    predicted_add = create * frame["expected_add"]
    predicted_delete = delete * frame["expected_delete"]
    observed_add = create * frame["observed_add_count"]
    observed_delete = delete * frame["observed_delete_count"]
    predicted_cost = frame["predicted_correction_cost"]
    observed_cost = frame["observed_correction_cost"]
    prelabels = frame["prelabel_count"]
    predicted_count = frame["expected_ground_truth"]
    true_count = frame["observed_ground_truth_count"]
    pairs = {
        "predicted": (predicted_cost, predicted_count),
        "oracle_count_denominator": (predicted_cost, true_count),
        "fixed_reference_denominator": (predicted_cost, frame["reference_ground_truth"]),
        "oracle_numerator": (observed_cost, predicted_count),
        "oracle_add": (
            predicted_cost - predicted_add + observed_add,
            prelabels - frame["expected_delete"] + frame["observed_add_count"],
        ),
        "oracle_delete": (
            predicted_cost - predicted_delete + observed_delete,
            prelabels - frame["observed_delete_count"] + frame["expected_add"],
        ),
        "oracle_add_delete": (
            predicted_cost - predicted_add - predicted_delete + observed_add + observed_delete,
            prelabels - frame["observed_delete_count"] + frame["observed_add_count"],
        ),
        "oracle_all": (observed_cost, true_count),
    }
    return pd.DataFrame(
        {name: _score(*pair, create) for name, pair in pairs.items()}, index=frame.index
    )


def cost_components(frame: pd.DataFrame, parameters) -> pd.DataFrame:
    """Predicted and observed cost of every action (seconds of the workflow model)."""
    units = {
        "add": parameters.create,
        "delete": parameters.delete,
        "resize": parameters.resize,
        "relabel": parameters.relabel,
    }
    columns = {}
    for action, unit in units.items():
        columns[f"predicted_{action}_seconds"] = unit * frame[f"expected_{action}"]
        columns[f"observed_{action}_seconds"] = unit * frame[f"observed_{action}_count"]
    return pd.DataFrame(columns, index=frame.index)


def _responses(frame: pd.DataFrame, columns, observed_column: str | None = None) -> dict:
    """Per operation: level Spearman of every column and its mean change from the natural image
    at every fraction (and the MAE against `observed_column` at fraction 1)."""
    natural = frame[frame["operation"] == "natural"].set_index("image_id")
    result = {}
    for operation, rows in frame[frame["operation"] != "natural"].groupby("operation"):
        entry = {"series_spearman": {}, "change_by_fraction": {}}
        for column in columns:
            entry["series_spearman"][column] = _series_spearman(rows, natural, column)
        for fraction, level in rows.groupby("fraction"):
            base = natural.loc[level["image_id"]]
            entry["change_by_fraction"][f"{fraction:g}"] = {
                column: _round((level[column].to_numpy() - base[column].to_numpy()).mean())
                for column in columns
            }
        if observed_column is not None:
            top = rows[rows["fraction"] == rows["fraction"].max()]
            entry["mae_vs_observed_at_maximum_fraction"] = {
                column: _round(np.abs(top[column] - top[observed_column]).mean())
                for column in columns
            }
        result[operation] = entry
    if observed_column is not None:
        result["natural"] = {
            "mae_vs_observed": {
                column: _round(np.abs(natural[column] - natural[observed_column]).mean())
                for column in columns
            }
        }
    return result


# --- variant supervision ------------------------------------------------------------------------


def variant_supervision(collected, variants: pd.DataFrame, truth_by_image: dict) -> dict:
    """Supervision rows and GT boxes of every variant, keyed by the variant id."""
    source_of = variants.set_index("variant_id")["image_id"]
    prelabel_rows, missing_rows, truth_parts = [], [], []
    for variant_id, prelabels, missing in collected:
        prelabel_rows.extend(prelabels)
        missing_rows.extend(missing)
        truth = truth_by_image.get(source_of[variant_id])
        if truth is not None:
            truth_parts.append(truth.assign(image_id=variant_id))
    missing = pd.DataFrame(missing_rows)
    if missing.empty:
        missing = pd.DataFrame(columns=["image_id", "gt_box_index", "class_id", "size_bucket"])
    return {
        "prelabel_errors": pd.DataFrame(prelabel_rows),
        "missing_objects": missing,
        "ground_truth": pd.concat(truth_parts, ignore_index=True),
    }


def oracle_severity_parts(
    context: Context, supervision: dict, priors, image_ids, confusion=None
) -> dict:
    """SQS parts of the inference formula fed with GT inputs (three weight sources)."""
    errors = supervision["prelabel_errors"]
    missing = supervision["missing_objects"]
    truth = supervision["ground_truth"]
    weights = ground_truth_object_weights(truth, context.severity, context.buckets)
    matched = errors["is_matched"].astype(bool).to_numpy()
    gt_class = errors["gt_class_id"].fillna(-1).astype(int).to_numpy()
    relabel = errors["needs_relabel"].astype(float).to_numpy()
    share = same_group(errors["class_id"], gt_class, context.severity).astype(float)
    base = pd.DataFrame(
        {
            "image_id": errors["image_id"].to_numpy(),
            "class_id": errors["class_id"].astype(int).to_numpy(),
            "size_bucket": errors["size_bucket"].to_numpy(),
            "p_delete": errors["needs_delete"].astype(float).to_numpy(),
            "p_relabel_given_keep": relabel,
            "predicted_iou": errors["iou"].fillna(0.0).astype(float).to_numpy(),
            "same_group_share": share,
        }
    )
    missed = pd.DataFrame(
        {
            "image_id": missing["image_id"].to_numpy(),
            "class_id": missing["class_id"].astype(int).to_numpy(),
            "size_bucket": missing["size_bucket"].to_numpy(),
            "p_missing": 1.0,
        }
    )
    counts = pd.DataFrame(
        {"expected_add_region_share": 0.0}, index=pd.Index(image_ids, name="image_id")
    )
    keys = pd.MultiIndex.from_arrays(
        [errors["image_id"], errors["gt_box_index"].fillna(-1).astype("int64")]
    )
    matched_weight = np.nan_to_num(weights.reindex(keys).to_numpy(float), nan=0.0)
    missing_keys = pd.MultiIndex.from_arrays(
        [missing["image_id"], missing["gt_box_index"].astype("int64")]
    )
    variants = {
        "oracle_inputs_inference_weights": (base, missed),
        "oracle_inputs_true_class_weights": (
            base.assign(class_id=np.where(matched, gt_class, base["class_id"])),
            missed,
        ),
        "oracle_inputs_true_weights": (
            base.assign(object_weight=np.where(matched, matched_weight, 0.0)),
            missed.assign(object_weight=weights.reindex(missing_keys).to_numpy(float)),
        ),
    }
    result = {
        name: predicted_quality_parts(
            {"prelabels": prelabels, "candidates": candidates},
            counts,
            priors,
            context.severity,
            context.tolerance,
            context.minimum,
        )
        for name, (prelabels, candidates) in variants.items()
    }
    if confusion is not None:  # GT inputs, expected true-class weighting
        result["oracle_inputs_expected_true_class"] = predicted_quality_parts(
            {"prelabels": base, "candidates": missed},
            counts,
            priors,
            context.severity,
            context.tolerance,
            context.minimum,
            confusion,
        )
    return result


# --- run ----------------------------------------------------------------------------------------


def prepare_corruption(context: Context) -> dict:
    """Shared inputs of the corruption analyses: variants with observed targets, variant
    supervision, observed severity, shared raw scores, locked head-A scores, priors."""
    from alce.object_errors.corruption_experiment import (
        build_variants,
        development_sample,
        locked_prelabel_scores,
        observed_targets,
    )
    from alce.object_errors.followup_analysis import followup_settings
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
    collected: list = []
    observed = observed_targets(
        predictions, variants, truth_by_image, context.parameters, collected
    )
    supervision = variant_supervision(collected, variants, truth_by_image)
    variant_ids = variants["variant_id"]
    observed_severity = observed_quality(
        supervision["prelabel_errors"],
        supervision["missing_objects"],
        supervision["ground_truth"],
        variant_ids,
        context.severity,
        context.buckets,
    )
    _log("observed targets and severity done")
    raw = variant_raw_scores_with_context(predictions, variant_sizes, locked, context.device)
    scores = locked_prelabel_scores(raw["prelabel_features"], locked).merge(
        raw["prelabel_boxes"][["image_id", "pred_id", *CONTEXT]], on=["image_id", "pred_id"]
    )
    train_tables = load_supervision_tables(TRAIN)
    train_truth = context.ground_truth[
        context.ground_truth["image_id"].isin(set(train_tables["image_summary"]["image_id"]))
    ]
    priors = SeverityPriors.fit(train_tables, train_truth, context.severity, context.buckets)
    return {
        "locked": locked,
        "variants": variants,
        "variant_ids": variant_ids,
        "supervision": supervision,
        "observed_severity": observed_severity,
        "raw": raw,
        "scores": scores,
        "priors": priors,
        "train_tables": train_tables,
        "data": variants.set_index("variant_id").join(observed),
    }


def run_limit_analyses(device: str = "cuda") -> dict:
    from alce.object_errors.corruption_experiment import variant_expectations

    context = Context(device)
    prepared = prepare_corruption(context)
    locked, variants, variant_ids = (
        prepared["locked"],
        prepared["variants"],
        prepared["variant_ids"],
    )
    supervision, observed_severity = prepared["supervision"], prepared["observed_severity"]
    raw, scores, priors, data = (
        prepared["raw"],
        prepared["scores"],
        prepared["priors"],
        prepared["data"],
    )
    oracle = oracle_severity_parts(context, supervision, priors, variant_ids)
    report = {
        "version": context.settings["version"],
        "git_commit": git_commit(),
        "note": (
            "Development controlled corruption of P4.1 (600 estimator_val images; it shaped the "
            "Duplicate Rule, not an independent test). GT, GT counts and the clean natural image "
            "are used for analysis only and never at inference. Costs are simulated seconds."
        ),
        "variants": len(variants),
        "methods": {},
    }
    frames = {}
    for name, rule in (("A", False), ("A+Rule", True)):
        adjust = (lambda c: apply_box_rules(c, context.aggregation)) if rule else None
        expectations, calibrated = variant_expectations(
            raw, scores, context.locked_calibrator, locked, context.parameters, adjust
        )
        counts = engine.missing_count_split(calibrated, locked["missing_count_source"])
        parts = predicted_quality_parts(
            calibrated, counts, priors, context.severity, context.tolerance, context.minimum
        )
        frame = data.join(
            expectations[
                [
                    "expected_add",
                    "expected_delete",
                    "expected_duplicate",
                    "expected_resize",
                    "expected_relabel",
                    "expected_ground_truth",
                    "predicted_correction_cost",
                ]
            ]
        )
        natural = frame[frame["operation"] == "natural"].set_index("image_id")
        frame["reference_ground_truth"] = natural.loc[
            frame["image_id"], "expected_ground_truth"
        ].to_numpy()
        frame = frame.join(denominator_scores(frame, context.parameters))
        frame = frame.join(cost_components(frame, context.parameters))
        observed_parts = observed_severity.loc[frame.index]
        predicted_parts = parts.loc[frame.index]
        frame["severity_predicted_numerator"] = predicted_parts["weighted_errors"]
        frame["severity_predicted_denominator"] = predicted_parts["weighted_objects"]
        frame["severity_observed_numerator"] = observed_parts["weighted_errors"]
        frame["severity_observed_denominator"] = observed_parts["weighted_objects"]

        def ratio(numerator, denominator):
            numerator, denominator = np.asarray(numerator, float), np.asarray(denominator, float)
            return np.where(
                denominator > 0, numerator / np.where(denominator > 0, denominator, 1), 0
            )

        frame["severity_predicted"] = ratio(
            frame["severity_predicted_numerator"], frame["severity_predicted_denominator"]
        )
        frame["severity_predicted_numerator_observed_denominator"] = ratio(
            frame["severity_predicted_numerator"], frame["severity_observed_denominator"]
        )
        frame["severity_observed_numerator_predicted_denominator"] = ratio(
            frame["severity_observed_numerator"], frame["severity_predicted_denominator"]
        )
        for oracle_name, oracle_parts in oracle.items():
            values = oracle_parts.loc[frame.index]
            frame[f"severity_{oracle_name}_numerator"] = values["weighted_errors"]
            frame[f"severity_{oracle_name}_denominator"] = values["weighted_objects"]
            frame[f"severity_{oracle_name}"] = ratio(
                values["weighted_errors"], values["weighted_objects"]
            )
        frame["severity_observed"] = ratio(
            frame["severity_observed_numerator"], frame["severity_observed_denominator"]
        )
        identities = {
            "predicted_cost_minus_components_max_abs": _round(
                float(
                    np.abs(
                        frame["predicted_correction_cost"]
                        - frame[
                            [
                                c
                                for c in frame
                                if c.startswith("predicted_") and c.endswith("_seconds")
                            ]
                        ].sum(axis=1)
                    ).max()
                )
            ),
            "observed_cost_minus_components_max_abs": _round(
                float(
                    np.abs(
                        frame["observed_correction_cost"]
                        - frame[
                            [
                                c
                                for c in frame
                                if c.startswith("observed_") and c.endswith("_seconds")
                            ]
                        ].sum(axis=1)
                    ).max()
                )
            ),
            "oracle_all_minus_observed_score_max_abs": _round(
                float(np.abs(frame["oracle_all"] - frame["observed_effort_score"]).max())
            ),
            "true_count_identity_max_abs": _round(
                float(
                    np.abs(
                        frame["prelabel_count"]
                        - frame["observed_delete_count"]
                        + frame["observed_add_count"]
                        - frame["observed_ground_truth_count"]
                    ).max()
                )
            ),
        }
        severity_columns = [f"severity_{s}" for s in SEVERITY_SCENARIOS]
        severity_parts = [
            f"severity_{s}_{part}"
            for s in ("predicted", "observed", *oracle)
            for part in ("numerator", "denominator")
        ]
        report["methods"][name] = {
            "rule_marked_boxes": calibrated.get("rule_marked_boxes"),
            "identities": identities,
            "denominator": _responses(frame, DENOMINATOR_SCENARIOS, "oracle_all"),
            "cost_components": _responses(
                frame, [c for c in cost_components(frame, context.parameters).columns]
            ),
            "severity": _responses(frame, severity_columns, "severity_observed"),
            "severity_parts": _responses(frame, severity_parts),
        }
        frames[name] = frame
        _log(f"{name} analysed")
    output = v5_experiment_path("p4_2")
    pd.concat([f.assign(method=n) for n, f in frames.items()]).reset_index().to_parquet(
        output / "limit_analyses_variants.parquet", index=False
    )
    write_json(report, output / "limit_analyses_report.json")
    return report
