"""P6 UI refinement: research evidence is read from stored artifacts, never recomputed."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from alce.service.v5_research import (
    decision_calibration,
    detector_training_metrics,
    effort_density,
    quality_constrained_section,
    research_evidence,
)


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _report() -> dict:
    comparison = {"value": 131.0, "reference": 135.0, "difference": -4.0, "ci95": [-4.5, -3.5]}
    return {
        "version": "v5-p5-final-evaluation-1",
        "git_commit": "abc",
        "locked_settings_used": {"penalty_factor": 2.0},
        "weak_detector": {
            "images": 500,
            "detectors": {
                "fine_tuned": {"quality": {"precision": 0.9, "recall": 0.7, "f1": 0.78}},
                "pretrained": {"quality": {"precision": 0.85, "recall": 0.37, "f1": 0.51}},
            },
        },
        "area_budget_recall": {"budgets": {"0.1": {"b1_only": {"all_missed": 0.69}}}},
        "decision": {
            "best_constant_policy_p1": "quick_review",
            "policies": {
                "always_quick_review": {"decision_objective": 135.0},
                "cost_sensitive": {"decision_objective": 131.0},
                "not_shown": {"decision_objective": 1.0},
            },
            "comparisons": {"cost_sensitive - always_quick_review decision_objective": comparison},
        },
        "duplicate_rule_ablation": {"marked_boxes": 0, "j_with_rule_minus_without": comparison},
    }


def test_research_evidence_reads_artifacts(tmp_path: Path) -> None:
    experiments, models = tmp_path / "experiments", tmp_path / "models"
    _write(experiments / "v5" / "p5" / "final_evaluation_report.json", _report())
    evidence = research_evidence(experiments, models)
    assert evidence["detector"]["fine_tuned"]["f1"] == 0.78
    assert evidence["detector"]["training"] is None
    assert evidence["sources_available"]["p3_ablation"] is False
    assert set(evidence["decision"]["policies"]) == {"always_quick_review", "cost_sensitive"}
    difference = evidence["decision"]["cost_sensitive_minus_quick_review"]["decision_objective"]
    assert difference["difference"] == -4.0
    assert evidence["missing"]["final_test"]["methods"]["b1_only"]["all_missed"] == 0.69
    assert evidence["ablation"]["rows"][-1]["marked_boxes"] == 0
    assert evidence["object_errors"]["confidence"] is None


def test_missing_report_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        research_evidence(tmp_path, tmp_path)


def test_detector_training_metrics_takes_best_map50_95(tmp_path: Path) -> None:
    path = tmp_path / "results.csv"
    header = "epoch, metrics/precision(B), metrics/recall(B), metrics/mAP50(B), metrics/mAP50-95(B)"
    path.write_text(f"{header}\n1,0.5,0.4,0.4,0.2\n2,0.6,0.5,0.5,0.3\n3,0.7,0.5,0.5,0.25\n")
    metrics = detector_training_metrics(path)
    assert metrics["epoch"] == 2 and metrics["epochs"] == 3 and metrics["map50_95"] == 0.3
    assert detector_training_metrics(tmp_path / "absent.csv") is None


def _point(workload: float, rate: float) -> dict:
    return {
        "mean_workload": workload,
        "weighted_error_rate": rate,
        "critical_missed_per_image": 0.01,
        "meets_target": rate <= 0.05,
        "decision_shares": {"correction": 1.0},
        "unused": 1,
    }


def test_quality_constrained_section_maps_methods_and_validation() -> None:
    final = {
        "split": "final_test",
        "images": 4,
        "version": "v5-qc-protocol-1",
        "final_test_status": "historical holdout",
        "quality_measure": "weighted residual",
        "unreviewed_prelabels_weighted_error_rate": 0.39,
        "targets": {
            "0.05": {
                "is_primary": True,
                "methods": {
                    "proposed_conservative_mu": _point(170.0, 0.045),
                    "not_a_method": _point(1.0, 0.9),
                },
                "p5_locked_policy": _point(59.0, 0.19),
                "best_single_option": {"option": {"family": "uniform_review"}},
                "manual_only_option": {"option": {"family": "manual"}},
                "paired_workload_differences": {},
                "share_of_oracle_saving_captured": 0.3,
                "manual_detection_vs_oracle": {},
            }
        },
    }
    feasibility = {
        "targets": {
            "0.05": {
                "E4_predicted": {
                    "locked": {
                        "conservative": {"mean_workload": 169.0, "weighted_error_rate": 0.046}
                    }
                }
            }
        }
    }
    section = quality_constrained_section(final, feasibility)
    target = section["targets"]["0.05"]
    assert set(target["points"]) == {"proposed", "p5_policy"}
    assert "unused" not in target["points"]["proposed"]
    assert target["points"]["p5_policy"]["meets_target"] is False
    assert target["estimator_val_proposed"] == {
        "mean_workload": 169.0,
        "weighted_error_rate": 0.046,
    }
    assert target["fixed_option"] == {"family": "uniform_review"}
    assert quality_constrained_section(None, feasibility) is None
    assert (
        quality_constrained_section(final, None)["targets"]["0.05"]["estimator_val_proposed"]
        is None
    )


def test_decision_calibration_pools_rates_per_group() -> None:
    images = 20
    frame = pd.DataFrame(
        {
            "realized_weighted_objects": [10.0] * images,
            "qc__predicted_weighted_objects": [10.0] * images,
            "qc__0.05__predicted_weighted_error_rate": [i / 100 for i in range(images)],
            "qc__0.05__predicted_weighted_residual": [i / 10 for i in range(images)],
            "qc__0.05__realized_weighted_residual": [i / 5 for i in range(images)],
            "qc__0.05__predicted_workload": [100.0] * images,
            "qc__0.05__realized_workload": [110.0] * images,
        }
    )
    section = decision_calibration(frame, targets=("0.05",))
    groups = section["targets"]["0.05"]["groups"]
    assert len(groups) == 10 and sum(g["images"] for g in groups) == images
    first = groups[0]  # images 0 and 1
    assert first["predicted_weighted_error_rate"] == pytest.approx(0.1 / 20)
    assert first["realized_weighted_error_rate"] == pytest.approx(0.2 / 20)
    assert first["realized_mean_workload"] == pytest.approx(110.0)
    assert decision_calibration(None) is None


def test_effort_density_counts_every_finite_image() -> None:
    frame = pd.DataFrame(
        {
            "observed_effort_score": [0.1, 0.5, float("nan")],
            "predicted_effort_score": [0.2, 1.4, 0.3],
        }
    )
    density = effort_density(frame, bins=4)
    assert sum(map(sum, density["counts"])) == 2
