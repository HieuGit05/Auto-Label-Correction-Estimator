"""Bodies of the V5 `alce` commands (registered in alce.pipeline).

v5-audit                    P0 integrity / leakage / detector exposure -> experiments/v5/audit.json
v5-build-error-supervision  P1 tables per split -> data/derived/v5/error_supervision/<split>/
v5-diagnose                 P1 diagnostics on estimator_train / estimator_val only
v5-visualize                P1 pictures of estimator_val images
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd
import typer

from alce.configuration import load_configuration, resolve_path
from alce.data.schema import BDD_CLASSES, ESTIMATOR_SPLITS
from alce.object_errors.diagnostics import (
    DIAGNOSTIC_SPLITS,
    candidate_coverage,
    detection_protocol,
    effort_sweep,
    equal_risk_comparison,
    error_distribution,
    errors_by_group,
    evaluate_split,
    ground_truth_size_counts,
    localization,
    policy_report,
    require_diagnostic_split,
    tune_efforts,
)
from alce.object_errors.object_targets import ErrorSupervisionParameters
from alce.object_errors.supervision_dataset import (
    build_split_error_supervision,
    parameters_hash,
    read_split_tables,
    split_is_built,
    write_split_tables,
)
from alce.object_errors.workflow_cost import (
    DETECTION_LEGACY_IDEAL_REVIEW,
    WorkflowParameters,
)


def supervision_directory(split_name: str) -> Path:
    return resolve_path("data") / "derived" / "v5" / "error_supervision" / split_name


def v5_experiment_path(*parts: str) -> Path:
    return resolve_path("experiments").joinpath("v5", *parts)


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(value, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=1, default=str), encoding="utf-8")
    temporary.replace(path)


def _read_manifest() -> pd.DataFrame:
    from alce.pipeline import data_path, read_table

    return read_table(data_path("manifests", "manifest.parquet"))


def _read_ground_truth() -> pd.DataFrame:
    from alce.pipeline import data_path, read_table

    return read_table(data_path("targets", "ground_truth.parquet"))


# --- P0 ---------------------------------------------------------------------------------------


def run_audit() -> dict:
    from alce.object_errors.audit import (
        EXPECTED_DETECTOR_SHA256,
        audit_detector_exposure,
        audit_failures,
        audit_ground_truth,
        audit_manifest,
        audit_predictions,
    )
    from alce.pipeline import load_predictions

    manifest = _read_manifest()
    ground_truth = _read_ground_truth()
    detector_values = load_configuration("detector")["predict"]
    expected_split = load_configuration("dataset")["splits"].get("expected_split_sha256")
    weights_path = resolve_path("detector_weights")
    weights_sha256 = file_sha256(weights_path) if weights_path.is_file() else None
    report = {
        "git_commit": git_commit(),
        "manifest": audit_manifest(manifest, expected_split),
        "detector": {
            "weights_path": str(weights_path),
            "weights_sha256": weights_sha256,
            "weights_sha256_matches": weights_sha256 == EXPECTED_DETECTOR_SHA256,
            "prelabel_confidence_threshold": detector_values["prelabel_confidence_threshold"],
            "store_confidence_threshold": detector_values["store_confidence_threshold"],
        },
        "detector_exposure": audit_detector_exposure(),
        "predictions": {},
        "ground_truth": {},
    }
    for split_name in ESTIMATOR_SPLITS:
        split_manifest = manifest[manifest["split"] == split_name]
        report["predictions"][split_name] = audit_predictions(
            load_predictions(split_name),
            split_manifest,
            float(detector_values["prelabel_confidence_threshold"]),
            float(detector_values["store_confidence_threshold"]),
            EXPECTED_DETECTOR_SHA256[:16],
        )
        report["ground_truth"][split_name] = audit_ground_truth(ground_truth, split_manifest)
    report["failures"] = audit_failures(report)
    report["passed"] = not report["failures"]
    write_json(report, v5_experiment_path("audit.json"))
    return report


# --- P1 build ---------------------------------------------------------------------------------


def run_build(split_names: list[str], overwrite: bool) -> dict:
    from alce.pipeline import data_path, load_predictions

    parameters = ErrorSupervisionParameters.from_configuration()
    configuration_hash = parameters_hash(parameters)
    manifest = _read_manifest()
    ground_truth = _read_ground_truth()
    ground_truth_sha256 = file_sha256(data_path("targets", "ground_truth.parquet"))
    outcomes = {}
    for split_name in split_names:
        if split_name not in ESTIMATOR_SPLITS:
            raise typer.BadParameter(
                f"{split_name}: error supervision is built for {ESTIMATOR_SPLITS}"
            )
        directory = supervision_directory(split_name)
        if not overwrite and split_is_built(directory, configuration_hash):
            outcomes[split_name] = "already built (same parameters)"
            continue
        split_manifest = manifest[manifest["split"] == split_name].sort_values("image_id")
        predictions = load_predictions(split_name)
        split_ground_truth = ground_truth[ground_truth["image_id"].isin(split_manifest["image_id"])]
        tables, violations = build_split_error_supervision(
            split_manifest, predictions, split_ground_truth, parameters
        )
        build_manifest = {
            "version": parameters.version,
            "parameters_hash": configuration_hash,
            "parameters": asdict(parameters),
            "split": split_name,
            "git_commit": git_commit(),
            "sources": {
                "predictions_detector_versions": sorted(predictions["detector_version"].unique()),
                "predictions_rows": len(predictions),
                "ground_truth_sha256": ground_truth_sha256,
                "ground_truth_rows": len(split_ground_truth),
            },
            "images": len(split_manifest),
            "table_rows": {name: len(frame) for name, frame in tables.items()},
            "identity_violations": len(violations),
            "identity_violation_examples": violations[:10],
        }
        write_split_tables(tables, directory, build_manifest)
        outcomes[split_name] = {
            "images": len(split_manifest),
            "identity_violations": len(violations),
            # row counts only for the diagnostic splits (calibration / final_test stay sealed)
            "table_rows": build_manifest["table_rows"] if split_name in DIAGNOSTIC_SPLITS else None,
        }
    return outcomes


# --- P1 diagnostics ---------------------------------------------------------------------------


def _load_diagnostic_tables(split_name: str) -> dict[str, pd.DataFrame]:
    require_diagnostic_split(split_name)
    directory = supervision_directory(split_name)
    if not (directory / "build_manifest.json").is_file():
        raise typer.BadParameter(f"{directory} is missing: run alce v5-build-error-supervision")
    return read_split_tables(directory)


def run_diagnostics() -> dict:
    target_values = load_configuration("v5/targets")
    workflow_values = load_configuration("v5/workflow")
    cost_values = load_configuration("cost_profiles")
    base = WorkflowParameters.from_configuration(None, workflow_values, cost_values)
    buckets = target_values["size_buckets"]
    ground_truth = _read_ground_truth()
    tables = {name: _load_diagnostic_tables(name) for name in DIAGNOSTIC_SPLITS}
    size_counts = {
        name: ground_truth_size_counts(
            ground_truth[ground_truth["image_id"].isin(tables[name]["image_summary"]["image_id"])],
            float(buckets["small_maximum_area"]),
            float(buckets["medium_maximum_area"]),
        )
        for name in DIAGNOSTIC_SPLITS
    }
    output = v5_experiment_path("p1")
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "splits_read": list(DIAGNOSTIC_SPLITS),
        "target_version": target_values["version"],
        "workflow_version": workflow_values["version"],
        "workflow_parameters": asdict(base),
        "git_commit": git_commit(),
    }
    for name in DIAGNOSTIC_SPLITS:
        report[name] = {
            "detection_protocol": detection_protocol(tables[name]["image_summary"]),
            "error_distribution": error_distribution(tables[name]),
            "localization": localization(tables[name]),
            "candidate_coverage": candidate_coverage(tables[name], BDD_CLASSES),
        }
        errors_by_group(tables[name], BDD_CLASSES).to_csv(
            output / f"errors_by_size_and_class_{name}.csv", index=False
        )

    tuning = workflow_values["effort_tuning"]
    confidence_grid = workflow_values["confidence_flag_baseline"]
    train, validation = "estimator_train", "estimator_val"

    def tuned(parameters, fixed_thresholds=None, tune_effort=True):
        grids = tuning if tune_effort else _fixed_effort_grid(parameters)
        return tune_efforts(
            tables[train], size_counts[train], parameters, grids, confidence_grid, fixed_thresholds
        )

    def reported(parameters, efforts, thresholds) -> dict:
        result = {}
        for name in DIAGNOSTIC_SPLITS:
            evaluation = evaluate_split(
                tables[name], size_counts[name], parameters, efforts, thresholds
            )
            result[name] = policy_report(evaluation)
            if name == validation and parameters is base:
                evaluation.to_parquet(
                    output / "workflow_evaluation_estimator_val.parquet", index=False
                )
        return result

    # before: P1 v1 detection model, efforts as configured, thresholds tuned on train
    legacy = replace(base, detection_model=DETECTION_LEGACY_IDEAL_REVIEW)
    legacy_efforts, legacy_thresholds, _ = tuned(legacy, tune_effort=False)
    # after: one detection law, each workflow tunes its own effort on train
    efforts, thresholds, tuning_log = tuned(base)
    workflow_report = {
        "note": "Simulated seconds and assumed detection probabilities, not measured human "
        "time. Efforts and confidence thresholds are tuned on estimator_train only.",
        "before_legacy_ideal_review": {
            "efforts": asdict(legacy_efforts),
            "confidence_thresholds": list(legacy_thresholds),
            **reported(legacy, legacy_efforts, legacy_thresholds),
        },
        "after_consistent_search": {
            "efforts_tuned_on_estimator_train": asdict(efforts),
            "confidence_thresholds_tuned_on_estimator_train": list(thresholds),
            "train_tuning_mean_objective": tuning_log,
            **reported(base, efforts, thresholds),
        },
    }
    points = effort_sweep(
        tables[validation], size_counts[validation], base, tuning, confidence_grid
    )
    workflow_report["equal_residual_risk_estimator_val"] = equal_risk_comparison(
        points, tuning["equal_risk_levels"]
    )
    workflow_report["penalty_factor_estimator_val"] = {}
    for penalty in workflow_values["penalty_factor_grid"]:
        parameters = replace(base, penalty_factor=float(penalty))
        penalty_efforts, _, _ = tuned(parameters, thresholds)
        evaluation = evaluate_split(
            tables[validation], size_counts[validation], parameters, penalty_efforts, thresholds
        )
        workflow_report["penalty_factor_estimator_val"][str(penalty)] = {
            "efforts": asdict(penalty_efforts),
            **policy_report(evaluation),
        }
    workflow_report["sensitivity_estimator_val"] = _sensitivity(
        tables, size_counts, base, thresholds, workflow_values, cost_values, tuned
    )
    report["workflow"] = workflow_report
    report["route_note"] = (
        "Route shares are descriptive. The cost model was fixed before these numbers were "
        "computed and is not tuned to produce any route mix."
    )
    write_json(report, output / "diagnostics.json")
    return report


def _fixed_effort_grid(parameters: WorkflowParameters) -> dict:
    return {
        "glance_grid": [parameters.glance_seconds],
        "full_scan_grid": [parameters.full_scan_seconds],
        "verify_grid": [parameters.verify_seconds],
    }


def _sensitivity(tables, size_counts, base, thresholds, workflow_values, cost_values, tuned):
    """One assumption changed at a time around the base; efforts re-tuned on estimator_train
    for every variant, confidence thresholds kept from the base tuning."""
    settings = workflow_values["sensitivity"]
    variants = {}
    for profile in settings["profiles"]:
        variants[f"profile={profile}"] = replace(
            WorkflowParameters.from_configuration(profile, workflow_values, cost_values),
            penalty_factor=base.penalty_factor,
        )
    for model in settings["detection_models"]:
        variants[f"detection_model={model}"] = replace(base, detection_model=model)
    for scale in settings["search_time_constant_scales"]:
        variants[f"search_time_constant_x{scale}"] = base.scaled_time_constants(float(scale), 1.0)
    for scale in settings["box_check_time_constant_scales"]:
        variants[f"box_check_time_constant_x{scale}"] = base.scaled_time_constants(
            1.0, float(scale)
        )
    for setup in settings["targeted_setup_grid"]:
        variants[f"targeted_setup={setup}"] = replace(base, targeted_setup_seconds=float(setup))
    for side in settings["minimum_region_side_grid"]:
        variants[f"minimum_region_side={side}"] = replace(
            base, minimum_region_side_pixels=float(side)
        )
    result = {}
    for name, parameters in variants.items():
        efforts, _, _ = tuned(parameters, thresholds)
        evaluation = evaluate_split(
            tables["estimator_val"], size_counts["estimator_val"], parameters, efforts, thresholds
        )
        report = policy_report(evaluation)
        result[name] = {
            "efforts": asdict(efforts),
            "constant_policy_mean_objective": report["constant_policy_mean_objective"],
            "best_feasible_constant_policy": report["best_feasible_constant_policy"],
            "oracle": report["oracle"],
            "best_constant_minus_oracle": report["best_constant_minus_oracle"],
            "means": report["means"],
        }
    return result


# --- P1 pictures ------------------------------------------------------------------------------


def run_visualize(count: int, seed: int, fetch_missing: bool) -> list[Path]:
    from alce.object_errors.visualization import (
        draw_error_supervision,
        fetch_images_from_kaggle,
        select_images,
    )

    split_name = "estimator_val"
    tables = _load_diagnostic_tables(split_name)
    selected = select_images(tables["image_summary"], count, seed)
    manifest = _read_manifest().set_index("image_id")
    rows = manifest.loc[selected["image_id"]].reset_index()
    image_directory = resolve_path("bdd_images_train")  # estimator splits are official train
    if fetch_missing:
        fetch_images_from_kaggle(rows, image_directory)
    output = v5_experiment_path("p1", "pictures")
    written = []
    for position, summary_row in enumerate(selected.itertuples(index=False)):
        image_id = summary_row.image_id
        image_path = image_directory / Path(rows.at[position, "path"].replace("\\", "/")).name
        if not image_path.is_file():
            raise typer.BadParameter(f"{image_path} missing: use --fetch-missing")
        target = output / f"{position:02d}_{image_id}.jpg"
        draw_error_supervision(
            image_path,
            pd.Series(summary_row._asdict()),
            tables["prelabel_errors"][tables["prelabel_errors"]["image_id"] == image_id],
            tables["candidates"][tables["candidates"]["image_id"] == image_id],
            tables["missing_objects"][tables["missing_objects"]["image_id"] == image_id],
            target,
        )
        written.append(target)
    selected.to_csv(output / "selected_images.csv", index=False)
    return written
