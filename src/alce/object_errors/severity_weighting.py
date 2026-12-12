"""P4.2 follow-up: expected true-class weighting of the predicted SQS (configs/v5/severity.yaml,
predicted_weighting) against the assigned-class weighting of v5-severity-1 (control).

Checked on natural errors (estimator_val: SQS, numerator, denominator, challenge groups) and on
the development controlled corruption (per-operation numerator / denominator / ratio, GT-input
variants). The keep criteria were written in the configuration before this comparison. Effort
Score, J, anchor, lambda and cost profile are not touched. GT is used offline only (the
confusion matrix on estimator_train, the targets).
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
from alce.object_errors.head_scoring import load_scores
from alce.object_errors.limit_analyses import (
    _responses,
    oracle_severity_parts,
    prepare_corruption,
)
from alce.object_errors.retake_alignment import TRAIN, Context, _log
from alce.object_errors.severity import (
    RelabelConfusion,
    SeverityPriors,
    observed_quality,
    predicted_quality_parts,
)

WEIGHTINGS = ("assigned_class", "expected_true_class")
OPERATIONS = (
    "delete",
    "add",
    "duplicate",
    "shift",
    "relabel_same_group",
    "relabel_cross_group",
    "mixed",
)


def _error_ratio(parts: pd.DataFrame) -> np.ndarray:
    objects = parts["weighted_objects"].to_numpy(float)
    errors = parts["weighted_errors"].to_numpy(float)
    return np.where(objects > 0, errors / np.where(objects > 0, objects, 1.0), 0.0)


def weighting_parts(context: Context, calibrated, counts, priors, confusion) -> dict:
    return {
        "assigned_class": predicted_quality_parts(
            calibrated, counts, priors, context.severity, context.tolerance, context.minimum
        ),
        "expected_true_class": predicted_quality_parts(
            calibrated,
            counts,
            priors,
            context.severity,
            context.tolerance,
            context.minimum,
            confusion,
        ),
    }


def natural_report(context: Context, priors, confusion) -> dict:
    from alce.object_errors.followup_analysis import FollowupData

    data = FollowupData()
    index = data.per_image.index
    calibrated = apply_box_rules(
        context.locked_calibrator.apply(load_scores(VALIDATION)), context.aggregation
    )
    counts = engine.missing_count_split(calibrated, context.locked["missing_count_source"])
    parts = weighting_parts(context, calibrated, counts, priors, confusion)
    tables = data.tables
    truth = context.ground_truth[context.ground_truth["image_id"].isin(set(index))]
    observed = observed_quality(
        tables["prelabel_errors"],
        tables["missing_objects"],
        truth,
        index,
        context.severity,
        context.buckets,
    )
    groups = data.groups
    observed_score = observed["severity_quality_score"].to_numpy()
    report = {}
    for name, frame in parts.items():
        frame = frame.loc[index]
        report[name] = {
            "severity_quality_score": context.stats.estimate(
                groups, frame["severity_quality_score"], observed_score
            ),
            "numerator_mae": _round(
                np.abs(frame["weighted_errors"] - observed["weighted_errors"]).mean()
            ),
            "denominator_mae": _round(
                np.abs(frame["weighted_objects"] - observed["weighted_objects"]).mean()
            ),
            "groups_bias": {
                group: _round(
                    (frame["severity_quality_score"].to_numpy() - observed_score)[
                        data.mask(group)
                    ].mean()
                )
                for group in (
                    "natural_good",
                    "dense_good",
                    "natural_bad",
                    "sparse_bad",
                    "dense_bad",
                )
            },
        }
    new = parts["expected_true_class"].loc[index, "severity_quality_score"].to_numpy()
    old = parts["assigned_class"].loc[index, "severity_quality_score"].to_numpy()
    report["mae_difference_new_minus_old"] = context.stats.difference(
        groups, np.abs(new - observed_score), np.abs(old - observed_score)
    )
    return report


def corruption_report(context: Context, priors, confusion) -> dict:
    from alce.object_errors.corruption_experiment import variant_expectations

    prepared = prepare_corruption(context)
    _, calibrated = variant_expectations(
        prepared["raw"],
        prepared["scores"],
        context.locked_calibrator,
        prepared["locked"],
        context.parameters,
        lambda c: apply_box_rules(c, context.aggregation),
    )
    counts = engine.missing_count_split(calibrated, prepared["locked"]["missing_count_source"])
    parts = weighting_parts(context, calibrated, counts, priors, confusion)
    oracle = oracle_severity_parts(
        context, prepared["supervision"], priors, prepared["variant_ids"], confusion
    )
    frame = prepared["data"].copy()
    observed = prepared["observed_severity"].loc[frame.index]
    columns = []
    for name, values in {
        **{f"predicted_{k}": v for k, v in parts.items()},
        **oracle,
        "observed": observed,
    }.items():
        values = values.loc[frame.index]
        frame[f"{name}_numerator"] = values["weighted_errors"].to_numpy()
        frame[f"{name}_denominator"] = values["weighted_objects"].to_numpy()
        frame[f"{name}_error"] = _error_ratio(values)
        columns += [f"{name}_numerator", f"{name}_denominator", f"{name}_error"]
    responses = _responses(frame, columns, "observed_error")
    natural = frame[frame["operation"] == "natural"]
    return {
        "responses": responses,
        "oracle_true_weights_parity_max_abs": _round(
            float(
                np.abs(
                    natural["oracle_inputs_true_weights_error"] - natural["observed_error"]
                ).max()
            )
        ),
    }


def keep_decision(settings: dict, natural: dict, corruption: dict) -> dict:
    criteria = settings["keep_criteria"]
    difference = natural["mae_difference_new_minus_old"]
    change = {
        operation: corruption["responses"][operation]["change_by_fraction"]["1"][
            "predicted_expected_true_class_error"
        ]
        for operation in ("relabel_same_group", "relabel_cross_group")
    }
    checks = {
        "natural_sqs_mae_non_inferior": {
            **difference,
            "passes": difference["ci95"][1] is not None
            and difference["ci95"][1] <= criteria["natural_sqs_mae_difference_ci_upper_maximum"],
        },
        "relabel_severity_error_rises": {
            "values": change,
            "passes": all(value is not None and value > 0 for value in change.values()),
        },
        "same_group_rise_below_cross_group": {
            "passes": change["relabel_same_group"] is not None
            and change["relabel_cross_group"] is not None
            and change["relabel_same_group"] < change["relabel_cross_group"],
        },
        "oracle_parity_exact": {
            "evidence": (
                "unit test tests/v5/test_p4_2_severity_weighting.py: one-hot true class and GT "
                "weights reproduce the observed SQS; GT-weight hook parity on the corruption "
                "natural images reported here"
            ),
            "true_weights_parity_max_abs": corruption["oracle_true_weights_parity_max_abs"],
            "passes": corruption["oracle_true_weights_parity_max_abs"] == 0.0,
        },
    }
    keep = all(check["passes"] for check in checks.values())
    return {
        "checks": checks,
        "keep": keep,
        "protocol_weighting": "expected_true_class" if keep else "assigned_class",
    }


def run_severity_weighting(device: str = "cuda") -> dict:
    context = Context(device)
    settings = load_configuration("v5/severity")["predicted_weighting"]
    train_tables = load_supervision_tables(TRAIN)
    confusion = RelabelConfusion.from_configuration(train_tables["prelabel_errors"])
    train_truth = context.ground_truth[
        context.ground_truth["image_id"].isin(set(train_tables["image_summary"]["image_id"]))
    ]
    priors = SeverityPriors.fit(train_tables, train_truth, context.severity, context.buckets)
    natural = natural_report(context, priors, confusion)
    _log("natural errors done")
    corruption = corruption_report(context, priors, confusion)
    _log("corruption done")
    report = {
        "version": load_configuration("v5/severity")["version"],
        "git_commit": git_commit(),
        "note": (
            "Expected true-class weighting vs assigned-class weighting (control) of the predicted "
            "SQS. Locked head A + Duplicate Rule. estimator_val and the development corruption "
            "are development data. p(relabel | keep) of head A is unchanged, so the numerator "
            "still under-reacts to relabels; this changes the weighting only."
        ),
        "relabel_confusion": confusion.to_dict(),
        "natural_estimator_val": natural,
        "corruption": corruption,
        "decision": keep_decision(settings, natural, corruption),
    }
    write_json(report, v5_experiment_path("p4_2", "severity_weighting_report.json"))
    return report
