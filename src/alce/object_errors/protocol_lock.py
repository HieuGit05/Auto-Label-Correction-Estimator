"""V5 P4.2 S5 protocol lock: re-run P4 (and the P4.1 development corruption) with the final
pipeline (locked heads + Duplicate Rule), check parity against the P4 / P4.1 baseline, and
write the final protocol that P5 runs once on final_test.

Nothing here reads final_test. The baseline artifacts (experiments/v5/p4, experiments/v5/p4_1,
models/v5/locked_protocol.json, models/v5/retake_acceptance_protocol.json) are only read; the
re-run writes experiments/v5/p5_lock and models/v5/final.

Acceptance statuses are development evidence (estimator_val, which was used for model selection,
and the development corruption sample, which shaped the Duplicate Rule): they are not test
results. Primary criteria are the original retake targets (0.9 / 0.9, unchanged); secondary
criteria were added after development results were seen and are labelled as such.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from alce.configuration import load_configuration, resolve_path
from alce.object_errors.aggregation_experiment import (
    VALIDATION,
    _round,
    aggregation_settings,
)
from alce.object_errors.commands import (
    _read_ground_truth,
    file_sha256,
    git_commit,
    load_supervision_tables,
    v5_experiment_path,
    write_json,
)
from alce.object_errors.protocol_provenance import working_tree_changes

PROTOCOL_VERSION = "v5-final-protocol-1"
OUTPUT_NAME = "p5_lock"
FINAL_DIRECTORY = "final"
LOCKED_RELATIVE_PATH = f"{FINAL_DIRECTORY}/locked_protocol.json"
ACCEPTANCE_RELATIVE_PATH = f"{FINAL_DIRECTORY}/retake_acceptance_protocol.json"
OPERATIONS = (
    "delete",
    "add",
    "duplicate",
    "shift",
    "relabel_same_group",
    "relabel_cross_group",
    "mixed",
)
# Locked-protocol keys that legitimately differ between the baseline and the re-run.
RUN_SPECIFIC_KEYS = ("version", "git_commit", "provenance")
DEVELOPMENT_EVIDENCE = (
    "development only: estimator_val / development corruption sample (not independent; used for "
    "model selection and to shape the Duplicate Rule). Measured once on final_test in P5."
)
TRAIN = "estimator_train"


def _log(message: str) -> None:
    print(f"[protocol-lock] {message}", flush=True)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


# --- parity ---


def frame_parity(new: pd.DataFrame, baseline: pd.DataFrame, key: str = "image_id") -> dict:
    """Largest absolute difference per shared numeric column (rows aligned on `key`), plus the
    columns present in only one of the two tables."""
    new_indexed = new.set_index(key)
    baseline_indexed = baseline.set_index(key)
    same_rows = set(new_indexed.index) == set(baseline_indexed.index)
    baseline_indexed = baseline_indexed.reindex(new_indexed.index)
    shared = [column for column in new_indexed.columns if column in baseline_indexed.columns]
    differences = {}
    mismatched_text = []
    for column in shared:
        first, second = new_indexed[column], baseline_indexed[column]
        if pd.api.types.is_numeric_dtype(first) and pd.api.types.is_numeric_dtype(second):
            first_values = first.to_numpy(float)
            second_values = second.to_numpy(float)
            both_missing = np.isnan(first_values) & np.isnan(second_values)
            gap = np.where(both_missing, 0.0, np.abs(first_values - second_values))
            differences[column] = float(np.nan_to_num(gap, nan=np.inf).max()) if len(gap) else 0.0
        elif not first.astype(str).equals(second.astype(str)):
            mismatched_text.append(column)
    maximum = max(differences.values(), default=0.0)
    return {
        "rows": len(new_indexed),
        "same_image_ids": same_rows,
        "max_abs_difference": maximum,
        "columns_with_difference": {k: v for k, v in differences.items() if v > 0},
        "text_columns_with_difference": mismatched_text,
        "only_in_new": [c for c in new_indexed.columns if c not in baseline_indexed.columns],
        "only_in_baseline": [c for c in baseline_indexed.columns if c not in new_indexed.columns],
        "identical": same_rows and maximum == 0.0 and not mismatched_text,
    }


def locked_parity(new: dict, baseline: dict) -> dict:
    """Locked settings (calibration maps, technical settings, count source, efforts) compared
    key by key, ignoring the run-specific keys."""
    keys = sorted((set(new) | set(baseline)) - set(RUN_SPECIFIC_KEYS))
    differing = [
        key
        for key in keys
        if json.dumps(new.get(key), sort_keys=True) != json.dumps(baseline.get(key), sort_keys=True)
    ]
    return {"compared_keys": keys, "differing_keys": differing, "identical": not differing}


def operation_parity(new: dict, baseline: dict) -> dict:
    """Per-operation level Spearman of the re-run vs P4.1; only duplicate may change (it is the
    operation the Duplicate Rule acts on)."""
    rows = {}
    for operation in OPERATIONS:
        first = new["operations"][operation]["mean_spearman_predicted"]
        second = baseline["operations"][operation]["mean_spearman_predicted"]
        rows[operation] = {"p5_lock": first, "p4_1_baseline": second}
    unexpected = [
        operation
        for operation, values in rows.items()
        if operation != "duplicate" and values["p5_lock"] != values["p4_1_baseline"]
    ]
    return {"operations": rows, "unexpected_changes": unexpected, "passes": not unexpected}


# --- level cut points ---


def level_report(per_image_val: pd.DataFrame, per_image_cal_b: pd.DataFrame) -> dict:
    """GT levels 0.2 / 0.6 (fixed); predicted cut points: original 0.2 / 0.6 and macro-F1 tuned on
    the re-run cal-B. Reported overall, per challenge group and as the share of good images
    predicted Low."""
    from alce.object_errors.effort_score import effort_level, level_metrics
    from alce.object_errors.followup_analysis import FollowupData
    from alce.object_errors.retake_diagnostics import (
        classify_levels,
        diagnostics_settings,
        effort_frame_from,
        tune_level_thresholds,
    )

    data = FollowupData()
    step = float(diagnostics_settings()["level_thresholds"]["quantile_grid_step"])
    effort_cal_b = effort_frame_from(per_image_cal_b.set_index("image_id"), data)
    observed_cal_b = effort_level(effort_cal_b["observed_effort_score"], data.levels)
    medium_from, high_from, f1_cal_b = tune_level_thresholds(
        effort_cal_b["predicted_effort_score"], observed_cal_b, step
    )
    original = (data.levels.medium_from, data.levels.high_from)
    tuned = (medium_from, high_from)
    effort_val = effort_frame_from(per_image_val.set_index("image_id"), data).reindex(
        data.per_image.index
    )
    observed_val = effort_level(effort_val["observed_effort_score"], data.levels)
    predicted_val = effort_val["predicted_effort_score"].to_numpy()
    groups = {}
    for group in ["overall", *sorted(data.challenge)]:
        mask = data.mask(group)
        if not mask.any():
            continue
        groups[group] = {
            name: level_metrics(observed_val[mask], classify_levels(predicted_val[mask], *cuts))
            for name, cuts in (("original_cut_points", original), ("cal_b_tuned", tuned))
        }
    good_group = data.settings["acceptance_tests"]["good_bad_groups"]["good"]
    good = data.mask(good_group)
    low_share = {}
    for name, cuts in (("original_cut_points", original), ("cal_b_tuned", tuned)):
        levels = classify_levels(predicted_val[good], *cuts)
        ground_truth_low = observed_val[good] == "low"
        low_share[name] = {
            "good_images": int(good.sum()),
            "predicted_low_share": _round(float(np.mean(levels == "low"))),
            "predicted_low_share_of_gt_low_good_images": _round(
                float(np.mean(levels[ground_truth_low] == "low")) if ground_truth_low.any() else 0
            ),
        }
    return {
        "ground_truth_levels": {"medium_from": original[0], "high_from": original[1]},
        "predicted_cut_points": {
            "original": {"medium_from": original[0], "high_from": original[1]},
            "cal_b_tuned": {
                "medium_from": _round(medium_from),
                "high_from": _round(high_from),
                "objective": "macro-F1 on cal-B (declared in P4.2 S0)",
                "cal_b_macro_f1": _round(f1_cal_b),
            },
        },
        "good_group": good_group,
        "good_images_predicted_low": low_share,
        "estimator_val": groups,
        "note": (
            "Only the prediction-side cut points are tuned; the GT definition stays 0.2 / 0.6 and "
            "the continuous estimate (MAE, Spearman) is unchanged by them."
        ),
    }


# --- acceptance ---


def _criterion(
    group, threshold, value, met, comparison, ci95=None, evidence=DEVELOPMENT_EVIDENCE, **extra
) -> dict:
    return {
        "group": group,
        "threshold": threshold,
        "comparison": comparison,
        "value": value,
        "ci95": ci95,
        "status": "met" if met else "not met",
        "evidence": evidence,
        **extra,
    }


def acceptance_table(
    evaluation: dict,
    corruption: dict,
    levels: dict,
    severity: dict,
    weak_detector: dict | None,
    evidence: str = DEVELOPMENT_EVIDENCE,
) -> dict:
    """Status of every declared criterion (development data by default; P5 passes final_test
    results and its evidence label). `evaluation` is configs/v5/p5_evaluation.yaml acceptance.
    Without a weak-detector result that criterion is reported as not measured."""
    from functools import partial

    criterion = partial(_criterion, evidence=evidence)
    primary = evaluation["primary_retake_targets"]
    secondary = evaluation["secondary_added_after_development_results"]
    natural = corruption["natural_errors"]
    synthetic = corruption["synthetic_errors"]["operations"]
    table = {}
    auroc = natural["good_bad_auroc_predicted_score"]
    table["natural_good_bad_auroc"] = criterion(
        "primary (original retake target)",
        primary["natural_good_bad_auroc_minimum"],
        auroc["auroc"],
        auroc["auroc"] >= primary["natural_good_bad_auroc_minimum"],
        ">=",
        auroc["ci95"],
    )
    minimum = primary["controlled_corruption_level_spearman_minimum"]
    for operation in OPERATIONS:
        value = synthetic[operation]["mean_spearman_predicted"]
        table[f"corruption_level_spearman_{operation}"] = criterion(
            "primary (original retake target)",
            minimum,
            value,
            value is not None and value >= minimum,
            ">=",
            monotone_share=synthetic[operation]["monotone_share_predicted"],
        )
    rho = natural["good_images_spearman_predicted_score_vs_gt_count"]
    table["good_images_object_count_spearman"] = criterion(
        "secondary (added after development results)",
        secondary["good_images_object_count_spearman_absolute_maximum"],
        rho,
        abs(rho) <= secondary["good_images_object_count_spearman_absolute_maximum"],
        "|value| <=",
    )
    for name, values in levels["good_images_predicted_low"].items():
        share = values["predicted_low_share"]
        table[f"good_images_predicted_low_share_{name}"] = criterion(
            "secondary (added after development results)",
            secondary["good_images_predicted_low_share_minimum"],
            share,
            share >= secondary["good_images_predicted_low_share_minimum"],
            ">=",
        )
    chosen = severity["decision"]["protocol_weighting"]
    responses = severity["corruption"]["responses"]
    change = {
        operation: responses[operation]["change_by_fraction"]["1"][f"predicted_{chosen}_error"]
        for operation in ("relabel_same_group", "relabel_cross_group")
    }
    same, cross = change["relabel_same_group"], change["relabel_cross_group"]
    table["relabel_same_group_risk_rise_below_cross_group"] = criterion(
        "secondary (added after development results)",
        "cross > 0 and same < cross (severity-weighted error at full corruption)",
        change,
        cross is not None and same is not None and cross > 0 and same < cross,
        "rule",
        severity_weighting=chosen,
    )
    if weak_detector is not None:
        paired = weak_detector["paired_pretrained_minus_fine_tuned"]["predicted_effort_score"]
        table["weak_detector_predicted_effort_higher"] = criterion(
            "secondary (added after development results)",
            "paired difference CI lower bound > 0",
            paired["difference"],
            paired["ci95"][0] > 0,
            "ci95[0] > 0",
            paired["ci95"],
            sample=weak_detector.get("images"),
        )
    for name, verdict in corruption["acceptance"].items():
        if name == "status":
            continue
        table[f"p4_1_proposed_{name}"] = criterion(
            "secondary (P4.1 proposals, declared before the corruption results)",
            verdict.get("threshold", verdict.get("threshold_absolute_maximum")),
            verdict["value"],
            bool(verdict["passes_point"]),
            "see P4.1",
            verdict.get("ci95"),
        )
    counts = {"met": 0, "not met": 0}
    for row in table.values():
        counts[row["status"]] += 1
    primary_rows = [row for row in table.values() if row["group"].startswith("primary")]
    return {
        "criteria": table,
        "status_counts": counts,
        "primary_all_met": all(row["status"] == "met" for row in primary_rows),
        "note": (
            "Primary thresholds are the original retake targets and were not lowered. The "
            "controlled-corruption target is not met for most operations on development data: "
            "a negative result kept as such (Future Work: corruption-aware training, an "
            "independent visual detector, multi-detector training)."
        ),
    }


# --- final artifacts ---


def severity_artifacts(final_directory: Path) -> dict:
    """Refit the relabel confusion and the severity priors on estimator_train (deterministic) and
    store them with the final protocol; parity with the P4.2 copies is recorded."""
    from alce.object_errors.severity import RelabelConfusion, SeverityPriors, SeveritySettings

    train_tables = load_supervision_tables(TRAIN)
    confusion = RelabelConfusion.from_configuration(train_tables["prelabel_errors"])
    ground_truth = _read_ground_truth()
    train_truth = ground_truth[
        ground_truth["image_id"].isin(set(train_tables["image_summary"]["image_id"]))
    ]
    buckets = load_configuration("v5/targets")["size_buckets"]
    priors = SeverityPriors.fit(
        train_tables, train_truth, SeveritySettings.from_configuration(), buckets
    )
    confusion_path = final_directory / "severity_relabel_confusion.json"
    priors_path = final_directory / "severity_priors.json"
    write_json(confusion.to_dict(), confusion_path)
    write_json(priors.to_dict(), priors_path)
    stored_priors = resolve_path("models") / "v5" / "p4_2" / "severity_priors.json"
    stored_report = v5_experiment_path("p4_2", "severity_weighting_report.json")
    parity = {}
    if stored_priors.is_file():
        parity["priors_equal_p4_2"] = json.loads(
            stored_priors.read_text(encoding="utf-8")
        ) == json.loads(priors_path.read_text(encoding="utf-8"))
    if stored_report.is_file():
        stored = json.loads(stored_report.read_text(encoding="utf-8"))["relabel_confusion"]
        parity["confusion_equal_p4_2_report"] = stored == json.loads(
            confusion_path.read_text(encoding="utf-8")
        )
    return {
        "fit_split": TRAIN,
        "relabel_confusion": confusion_path.name,
        "severity_priors": priors_path.name,
        "parity": parity,
    }


def _hash_files(paths: list[Path], root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): file_sha256(path) for path in paths if path.is_file()
    }


def checkpoint_hashes(selected_heads: dict) -> dict:
    models = resolve_path("models")
    heads = models / "v5" / "heads"
    locked = [
        heads / f"object_error_head_{selected_heads['object_error_head']}.joblib",
        heads / f"candidate_head_{selected_heads['candidate_head']}.joblib",
        heads / f"region_head_{selected_heads['region_head']}.pt",
        models / "v5" / "p4" / "count_baseline_lightgbm.joblib",
    ]
    detector = load_configuration("detector")
    detector_weights = {
        "pretrained_file": detector["pretrained_file"],
        "fine_tuned_run_name": detector["train"]["run_name"],
    }
    retained = sorted((models / "v5" / "p4_2").glob("*"))
    return {
        "locked_checkpoints": _hash_files(locked, models),
        "detector_weights_reference": detector_weights,
        "retained_not_in_protocol": {
            "files": _hash_files(retained, models),
            "why": {
                "object_error_head_handcrafted_plus_verifier": "A+V: failed the relabel "
                "same < cross criterion (P4.2 S2)",
                "visual_verifier": "only an input of A+V",
                "hurdle_count": "failed its keep criteria (P4.2 S2B)",
            },
        },
    }


def configuration_hashes() -> dict:
    configs = _project_root() / "configs"
    paths = sorted((configs / "v5").glob("*.yaml"))
    paths += [configs / name for name in ("cost_profiles.yaml", "detector.yaml", "paths.yaml")]
    return _hash_files(paths, configs)


def final_protocol(
    locked: dict,
    levels: dict,
    acceptance: dict,
    severity_choice: dict,
    severity_files: dict,
    final_directory: Path,
) -> dict:
    aggregation = aggregation_settings()
    workflow = load_configuration("v5/workflow")
    diagnostics = load_configuration("v5/retake_diagnostics")
    changes = working_tree_changes()
    models = resolve_path("models")
    return {
        "version": PROTOCOL_VERSION,
        "status": (
            "locked before final_test (S5); final_test not read. Pending team-lead review of "
            "the protocol before P5."
        ),
        "final_test": load_configuration("v5/p5_evaluation")["final_test"],
        "architecture": {
            "selected_heads": locked["selected_heads"],
            "missing_count_source": locked["missing_count_source"],
            "box_rules": aggregation["box_rules"],
            "box_rules_note": (
                "Duplicate Rule designed after the development corruption was seen; ablation "
                "(A vs A + Rule) is re-evaluated in P5."
            ),
            "severity_weighting": severity_choice,
            "severity_artifacts": severity_files,
            "severity_applies_to": "risk and quality (RER, SQS); never to time / Effort Score",
            "effort_score": load_configuration("v5/followup")["effort_score"],
            "effort_levels": levels["predicted_cut_points"],
            "ground_truth_levels": levels["ground_truth_levels"],
            "internal_workflows": ["quick_review", "targeted_model", "full_review", "manual"],
            "decision_outputs": diagnostics["decisions"],
            "penalty_factor_lambda": workflow["penalty_factor"],
            "cost_profile": locked["workflow_parameters"]["profile_name"],
            "not_in_protocol": ["A+V (visual verifier stacking)", "hurdle count"],
        },
        "scoring_pipeline": {
            "locked_protocol": LOCKED_RELATIVE_PATH,
            "locked_protocol_sha256": file_sha256(models / "v5" / LOCKED_RELATIVE_PATH),
            "acceptance_protocol": ACCEPTANCE_RELATIVE_PATH,
            "acceptance_protocol_sha256": file_sha256(models / "v5" / ACCEPTANCE_RELATIVE_PATH),
        },
        "checkpoints": checkpoint_hashes(locked["selected_heads"]),
        "severity_artifact_sha256": _hash_files(
            [final_directory / severity_files[k] for k in ("relabel_confusion", "severity_priors")],
            models,
        ),
        "acceptance_development": acceptance,
        "p5_evaluation_protocol": "configs/v5/p5_evaluation.yaml",
        "provenance": {
            "git_commit": git_commit(),
            "working_tree_clean": not changes,
            "uncommitted_changes": changes,
            "configuration_sha256": configuration_hashes(),
        },
    }


# --- run ---


def run_protocol_lock(device: str = "cuda") -> dict:
    from alce.object_errors.aggregation_experiment import run_aggregation
    from alce.object_errors.corruption_experiment import run_corruption_experiment

    if working_tree_changes():
        _log("WARNING: uncommitted changes under src/configs; provenance will record them")
    evaluation = load_configuration("v5/p5_evaluation")
    models = resolve_path("models")
    final_directory = models / "v5" / FINAL_DIRECTORY
    final_directory.mkdir(parents=True, exist_ok=True)
    output = v5_experiment_path(OUTPUT_NAME)
    output.mkdir(parents=True, exist_ok=True)

    run_aggregation(output_name=OUTPUT_NAME, locked_relative_path=LOCKED_RELATIVE_PATH)
    _log("P4 re-run done")
    corruption = run_corruption_experiment(
        device, LOCKED_RELATIVE_PATH, OUTPUT_NAME, OUTPUT_NAME, ACCEPTANCE_RELATIVE_PATH
    )
    _log("P4.1 corruption re-run done")

    baseline_corruption = json.loads(
        v5_experiment_path("p4_1", "corruption_development_report.json").read_text(encoding="utf-8")
    )
    locked = json.loads((models / "v5" / LOCKED_RELATIVE_PATH).read_text(encoding="utf-8"))
    baseline_locked = json.loads((models / "v5" / "locked_protocol.json").read_text("utf-8"))
    per_image = {}
    parity = {}
    for name in ("per_image_estimator_val", "per_image_cal_b"):
        per_image[name] = pd.read_parquet(v5_experiment_path(OUTPUT_NAME, f"{name}.parquet"))
        baseline = pd.read_parquet(v5_experiment_path("p4", f"{name}.parquet"))
        parity[name] = frame_parity(per_image[name], baseline)
    parity["locked_settings"] = locked_parity(locked, baseline_locked)
    parity["corruption_operations"] = operation_parity(
        corruption["synthetic_errors"], baseline_corruption["synthetic_errors"]
    )
    parity["corruption_natural_variants_vs_p5_lock_prediction"] = corruption[
        "parity_natural_variants_vs_p4_prediction_max_abs_difference"
    ]
    parity["natural_effort_frame_reuse_valid"] = parity["per_image_estimator_val"]["identical"]
    _log("parity done")

    levels = level_report(per_image["per_image_estimator_val"], per_image["per_image_cal_b"])
    severity = json.loads(
        v5_experiment_path("p4_2", "severity_weighting_report.json").read_text(encoding="utf-8")
    )
    weak_detector = json.loads(
        v5_experiment_path("p4_2", "weak_detector_report.json").read_text(encoding="utf-8")
    )
    acceptance = acceptance_table(
        evaluation["acceptance"], corruption, levels, severity, weak_detector
    )
    severity_choice = {
        "method": severity["decision"]["protocol_weighting"],
        "control_reported": "assigned_class",
        "keep_checks": severity["decision"]["checks"],
        "note": (
            "p(relabel | keep) of head A is unchanged; the weighting change does not repair the "
            "relabel under-reaction of the numerator."
        ),
    }
    severity_files = severity_artifacts(final_directory)
    protocol = final_protocol(
        locked, levels, acceptance, severity_choice, severity_files, final_directory
    )
    write_json(protocol, final_directory / "final_protocol.json")
    report = {
        "version": PROTOCOL_VERSION,
        "git_commit": git_commit(),
        "split": VALIDATION,
        "parity": parity,
        "levels": levels,
        "acceptance_development": acceptance,
        "severity_weighting": severity_choice,
        "final_protocol": f"models/v5/{FINAL_DIRECTORY}/final_protocol.json",
        "final_protocol_sha256": file_sha256(final_directory / "final_protocol.json"),
        "note": (
            "Re-run of P4 / P4.1 with the final pipeline; baselines kept untouched. Development "
            "data only; final_test not read. Proxy costs are simulated seconds, not measured "
            "annotation time."
        ),
    }
    write_json(report, output / "protocol_lock_report.json")
    return report
