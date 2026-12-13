"""V5 research evidence for the demo (`GET /v5/research`): six comparisons against baselines.

Every number is read from an existing artifact; nothing is recomputed, tuned or selected here.
Each section names its split, because the evidence comes from different stages:

    detector        models/detector/yolo26s_bdd/results.csv (detector_val, training log) and the
                    P5 weak-detector test (500 final_test images, pretrained vs fine-tuned)
    object_errors   P2 baselines / P3 ablation (estimator_val): confidence vs LightGBM
    missing         P3 ablation (estimator_val, with CI) and P5 area-budget recall (final_test)
    effort          P5 report (final_test): good / bad AUROC, effort accuracy, V4 on same images
    decision        P5 report (final_test): policies and paired comparisons
    ablation        P3 ablation (estimator_val) and P5 ablations (final_test)

Seconds are simulated annotation cost estimates, never measured human annotation time.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "v5-research-evidence-1"
DECISION_POLICIES = (
    "always_quick_review",
    "always_targeted_model",
    "always_full_review",
    "always_manual",
    "cost_sensitive",
    "oracle",
)
AREA_BUDGET = "0.1"
AREA_METHODS = ("b1_only", "b2_regions_only", "unified_regions")


def _read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _comparison(item: dict | None) -> dict | None:
    """value / reference / difference / ci95 of a paired bootstrap comparison."""
    if not item:
        return None
    return {key: item.get(key) for key in ("value", "reference", "difference", "ci95")}


def detector_training_metrics(results_csv: Path) -> dict | None:
    """Validation metrics of the epoch with the highest mAP50-95 in the YOLO training log."""
    if not results_csv.exists():
        return None
    with results_csv.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [{key.strip(): value for key, value in row.items()} for row in reader]
    if not rows:
        return None
    best = max(rows, key=lambda row: float(row["metrics/mAP50-95(B)"]))
    return {
        "split": "detector_val",
        "epoch": int(float(best["epoch"])),
        "epochs": len(rows),
        "precision": float(best["metrics/precision(B)"]),
        "recall": float(best["metrics/recall(B)"]),
        "map50": float(best["metrics/mAP50(B)"]),
        "map50_95": float(best["metrics/mAP50-95(B)"]),
    }


def detector_section(report: dict, training: dict | None) -> dict:
    weak = report.get("weak_detector", {})
    detectors = weak.get("detectors", {})

    def quality(name: str) -> dict | None:
        item = detectors.get(name, {}).get("quality")
        if not item:
            return None
        return {key: item.get(key) for key in ("precision", "recall", "f1", "prelabels")} | {
            "recall_by_class": {
                name: {"recall": value.get("recall"), "ground_truth": value.get("ground_truth")}
                for name, value in item.get("recall_by_class", {}).items()
            }
        }

    return {
        "split": "final_test (500-image weak-detector sample) and detector_val (training log)",
        "images": weak.get("images"),
        "pretrained": quality("pretrained"),
        "fine_tuned": quality("fine_tuned"),
        "training": training,
    }


def object_errors_section(baselines: dict | None, ablation: dict | None) -> dict:
    models = (ablation or {}).get("rq1_object_errors", {}).get("models", {})
    selected = (ablation or {}).get("rq1_object_errors", {}).get("selected", {}).get("model")
    candidates = (ablation or {}).get("b1_candidates", {}).get("models", {})
    rq1 = (baselines or {}).get("rq1_prelabel_errors", {})
    rescoring = (baselines or {}).get("b1_candidate_rescoring", {})

    def model(name: str) -> dict | None:
        item = models.get(name)
        if not item:
            return None
        return {
            "macro_auprc_all": item.get("macro_auprc_all"),
            "macro_auprc_small": item.get("macro_auprc_small"),
            "per_event_auprc": item.get("per_event_auprc"),
        }

    return {
        "split": "estimator_val",
        "selected_model": selected,
        "confidence": model("confidence"),
        "lightgbm_flat": model("flat_handcrafted"),
        "lightgbm_hierarchical": model("hierarchical_handcrafted"),
        "lightgbm_minus_confidence_all": _comparison(rq1.get("primary_macro_auprc_all")),
        "lightgbm_minus_confidence_small": _comparison(rq1.get("primary_macro_auprc_small")),
        "candidates": {
            "confidence_auprc": candidates.get("confidence", {}).get("auprc_all"),
            "lightgbm_auprc": candidates.get("handcrafted", {}).get("auprc_all"),
            "lightgbm_minus_confidence": _comparison(rescoring.get("auprc_all")),
        },
    }


def missing_section(report: dict, ablation: dict | None) -> dict:
    rq2 = (ablation or {}).get("rq2_missed_objects", {})
    budgets = report.get("area_budget_recall", {}).get("budgets", {})
    final_test = budgets.get(AREA_BUDGET, {})
    return {
        "area_budget": float(AREA_BUDGET),
        "estimator_val": {
            "split": "estimator_val",
            "b1_only": rq2.get("budgets", {}).get(AREA_BUDGET, {}).get("b1_only"),
            "b1_plus_b2": rq2.get("budgets", {}).get(AREA_BUDGET, {}).get("b1_plus_b2"),
            "group_r_difference": _comparison(rq2.get("PRIMARY b1_plus_b2 - b1_only on group R")),
            "all_missed_difference": _comparison(rq2.get("b1_plus_b2 - b1_only on all missed")),
        },
        "final_test": {
            "split": "final_test",
            "methods": {name: final_test.get(name) for name in AREA_METHODS},
            "note": report.get("area_budget_recall", {}).get("note"),
        },
    }


def effort_section(report: dict) -> dict:
    natural = report.get("natural_errors_acceptance_inputs", {})
    v4 = report.get("v4_comparison_same_images_same_definitions", {})
    normalized = v4.get("normalized_error_on_v5_target", {})
    estimation = report.get("estimation", {})
    groups = report.get("effort_score", {}).get("groups", {})
    return {
        "split": "final_test",
        "good_bad_auroc": natural.get("good_bad_auroc_predicted_score"),
        "good_bad_auroc_observed_reference": natural.get("good_bad_auroc_observed_score_reference"),
        "good_images": natural.get("good_images"),
        "bad_images": natural.get("bad_images"),
        "effort_score": groups.get("overall", {}).get("effort_score"),
        "correction_seconds": estimation.get("correction_effort_seconds"),
        "normalized_error_v5": normalized.get("v5"),
        "normalized_error_v4": normalized.get("v4"),
        "normalized_error_mae_v5_minus_v4": _comparison(normalized.get("mae v5 - v4")),
        "good_images_predicted_low": report.get("good_images_predicted_low"),
    }


def decision_section(report: dict) -> dict:
    decision = report.get("decision", {})
    policies = decision.get("policies", {})
    comparisons = decision.get("comparisons", {})
    return {
        "split": "final_test",
        "best_constant_policy": decision.get("best_constant_policy_p1"),
        "policies": {
            name: {
                key: policies[name].get(key)
                for key in ("annotation_workload", "residual_errors", "decision_objective")
            }
            | {"route_share": policies[name].get("route_share_descriptive_only")}
            for name in DECISION_POLICIES
            if name in policies
        },
        "cost_sensitive_minus_quick_review": {
            quantity: _comparison(
                comparisons.get(f"cost_sensitive - always_quick_review {quantity}")
            )
            for quantity in ("decision_objective", "annotation_workload", "residual_errors")
        },
        "penalty_factor": report.get("locked_settings_used", {}).get("penalty_factor"),
    }


def ablation_section(report: dict, ablation: dict | None) -> dict:
    rq1 = (ablation or {}).get("rq1_object_errors", {}).get("comparisons", {})
    rq3 = (ablation or {}).get("rq3_dinov3_per_branch", {})
    sources = report.get("missing_count_sources_ablation", {})
    duplicate = report.get("duplicate_rule_ablation", {})
    rows = [
        {
            "key": "hierarchical_vs_flat",
            "split": "estimator_val",
            "metric": "macro_auprc",
            "comparison": _comparison(
                rq1.get("hierarchical_handcrafted - flat_handcrafted (structure)", {}).get("all")
            ),
            "kept": True,
        },
        {
            "key": "dinov3_head_a",
            "split": "estimator_val",
            "metric": "macro_auprc",
            "comparison": _comparison(rq3.get("A", {}).get("all")),
            "kept": bool(rq3.get("kept", {}).get("A")),
        },
        {
            "key": "dinov3_head_b1",
            "split": "estimator_val",
            "metric": "auprc",
            "comparison": _comparison(rq3.get("B1")),
            "kept": bool(rq3.get("kept", {}).get("B1")),
        },
        {
            "key": "dinov3_head_b2",
            "split": "estimator_val",
            "metric": "cell_recall_at_0.1",
            "comparison": _comparison(rq3.get("B2")),
            "kept": rq3.get("kept", {}).get("B2") == "full",
        },
        {
            "key": "count_image_lightgbm_vs_b1_plus_b2",
            "split": "final_test",
            "metric": "decision_objective_seconds",
            "comparison": _comparison(sources.get("J image_lightgbm - b1_plus_b2")),
            "kept": sources.get("selected") == "image_lightgbm",
        },
        {
            "key": "duplicate_rule",
            "split": "final_test",
            "metric": "decision_objective_seconds",
            "comparison": _comparison(duplicate.get("j_with_rule_minus_without")),
            "kept": True,
            "marked_boxes": duplicate.get("marked_boxes"),
        },
    ]
    return {"rows": rows}


QUALITY_METHODS = {
    "proposed_conservative_mu": "proposed",
    "best_single_option_from_cal_b": "fixed_option",
    "manual_only_from_cal_b": "manual_only",
    "oracle_per_image_ground_truth_ceiling": "oracle",
}
POINT_FIELDS = (
    "mean_workload",
    "weighted_error_rate",
    "critical_missed_per_image",
    "meets_target",
    "decision_shares",
)


def quality_constrained_section(final: dict | None, feasibility: dict | None) -> dict | None:
    """The locked v5-qc decision on final_test: one (workload, realized quality) point per method
    and target, the P5 policy as the research baseline, paired differences with CIs, and the
    estimator_val result of the same locked policy (consistency)."""
    if final is None:
        return None
    targets = {}
    for target, entry in final["targets"].items():
        points = {
            QUALITY_METHODS[name]: {k: values.get(k) for k in POINT_FIELDS}
            for name, values in entry["methods"].items()
            if name in QUALITY_METHODS
        }
        points["p5_policy"] = {k: entry["p5_locked_policy"].get(k) for k in POINT_FIELDS}
        validation = None
        if feasibility is not None:
            pilot = feasibility["targets"].get(target, {}).get("E4_predicted", {}).get("locked")
            if isinstance(pilot, dict) and isinstance(pilot.get("conservative"), dict):
                validation = {
                    k: pilot["conservative"].get(k)
                    for k in ("mean_workload", "weighted_error_rate")
                }
        targets[target] = {
            "is_primary": entry["is_primary"],
            "points": points,
            "fixed_option": entry["best_single_option"].get("option"),
            "manual_only_option": entry["manual_only_option"].get("option"),
            "paired_workload_differences": entry["paired_workload_differences"],
            "share_of_oracle_saving_captured": entry["share_of_oracle_saving_captured"],
            "manual_detection_vs_oracle": entry["manual_detection_vs_oracle"],
            "estimator_val_proposed": validation,
        }
    return {
        "split": final["split"],
        "images": final["images"],
        "version": final["version"],
        "final_test_status": final["final_test_status"],
        "quality_measure": final["quality_measure"],
        "unreviewed_prelabels_weighted_error_rate": final[
            "unreviewed_prelabels_weighted_error_rate"
        ],
        "targets": targets,
    }


def decision_calibration(
    per_image: pd.DataFrame | None, targets=("0.1", "0.05", "0.02")
) -> dict | None:
    """Predicted vs realized (GT-simulated) weighted error rate and workload of the locked v5-qc
    choice on final_test, in 10 groups of images ordered by the predicted error rate. Rates are
    pooled inside a group (residual sum / object sum), as in the protocol."""
    if per_image is None:
        return None
    objects_true = per_image["realized_weighted_objects"].to_numpy(float)
    objects_predicted = per_image["qc__predicted_weighted_objects"].to_numpy(float)
    result = {}
    for target in targets:
        prefix = f"qc__{target}__"
        if prefix + "realized_workload" not in per_image:
            continue
        order = np.argsort(per_image[prefix + "predicted_weighted_error_rate"].to_numpy(float))
        groups = []
        for chunk in np.array_split(order, 10):
            predicted_residual = per_image[prefix + "predicted_weighted_residual"].to_numpy(float)[
                chunk
            ]
            realized_residual = per_image[prefix + "realized_weighted_residual"].to_numpy(float)[
                chunk
            ]
            groups.append(
                {
                    "images": int(len(chunk)),
                    "predicted_weighted_error_rate": float(
                        predicted_residual.sum() / max(objects_predicted[chunk].sum(), 1e-12)
                    ),
                    "realized_weighted_error_rate": float(
                        realized_residual.sum() / max(objects_true[chunk].sum(), 1e-12)
                    ),
                    "predicted_mean_workload": float(
                        per_image[prefix + "predicted_workload"].to_numpy(float)[chunk].mean()
                    ),
                    "realized_mean_workload": float(
                        per_image[prefix + "realized_workload"].to_numpy(float)[chunk].mean()
                    ),
                }
            )
        with np.errstate(divide="ignore", invalid="ignore"):
            per_image_rate = per_image[prefix + "realized_weighted_residual"] / objects_true
        per_image_rate = per_image_rate[np.isfinite(per_image_rate)]
        result[target] = {
            "groups": groups,
            "realized_per_image_rate_quantiles": {
                str(q): float(per_image_rate.quantile(q)) for q in (0.25, 0.5, 0.75, 0.9)
            },
        }
    return {
        "split": "final_test",
        "realized_is": "GT errors with the simulated workflow model, not measured annotation",
        "targets": result,
    }


def effort_density(per_image: pd.DataFrame | None, bins: int = 20) -> dict | None:
    """2D histogram of predicted vs observed Effort Score on final_test (P5, read-only)."""
    if per_image is None or "observed_effort_score" not in per_image:
        return None
    observed = per_image["observed_effort_score"].to_numpy(float)
    predicted = per_image["predicted_effort_score"].to_numpy(float)
    keep = np.isfinite(observed) & np.isfinite(predicted)
    edges = np.linspace(0.0, 1.0, bins + 1)
    counts, _, _ = np.histogram2d(
        np.clip(observed[keep], 0, 1), np.clip(predicted[keep], 0, 1), bins=[edges, edges]
    )
    return {"split": "final_test", "edges": edges.tolist(), "counts": counts.astype(int).tolist()}


def equal_quality_section(review: dict | None) -> dict | None:
    """Exploratory review (estimator_val): workload to reach the same quality."""
    if review is None:
        return None
    return {
        "exploratory": True,
        "split": review.get("split"),
        "frontier": review.get("frontier"),
        "pooled_saving_uniform_review_vs_manual": review.get(
            "pooled_saving_at_equal_quality_uniform_review_vs_manual"
        ),
        "per_image": review.get("per_image_relative_effort_uniform_review_over_manual"),
    }


def _read_parquet(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def research_evidence(experiments: Path, models: Path) -> dict:
    """The six evidence sections of the research page, read from the stored artifacts."""
    experiments, models = Path(experiments), Path(models)
    report = _read_json(experiments / "v5" / "p5" / "final_evaluation_report.json")
    if report is None:
        raise FileNotFoundError("P5 final evaluation report is missing")
    baselines = _read_json(experiments / "v5" / "p2" / "baselines.json")
    ablation = _read_json(experiments / "v5" / "p3" / "ablation.json")
    training = detector_training_metrics(models / "detector" / "yolo26s_bdd" / "results.csv")
    return {
        "version": VERSION,
        "p5_report_version": report.get("version"),
        "p5_git_commit": report.get("git_commit"),
        "final_test_nature": report.get("final_test_nature"),
        "sources_available": {
            "p5_report": True,
            "p2_baselines": baselines is not None,
            "p3_ablation": ablation is not None,
            "detector_training_log": training is not None,
        },
        "detector": detector_section(report, training),
        "object_errors": object_errors_section(baselines, ablation),
        "missing": missing_section(report, ablation),
        "effort": effort_section(report),
        "decision": decision_section(report),
        "ablation": ablation_section(report, ablation),
        "quality_constrained": quality_constrained_section(
            _read_json(experiments / "v5" / "qc_final" / "final_report.json"),
            _read_json(experiments / "v5" / "qc" / "feasibility.json"),
        ),
        "decision_calibration": decision_calibration(
            _read_parquet(experiments / "v5" / "qc_final" / "per_image_final_test.parquet")
        ),
        "effort_density": effort_density(
            _read_parquet(experiments / "v5" / "p5" / "per_image_final_test.parquet")
        ),
        "equal_quality": equal_quality_section(
            _read_json(experiments / "v5" / "review" / "equal_quality.json")
        ),
        "cost_label": "simulated annotation cost estimate",
    }
