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
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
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

BOX = ["x1", "y1", "x2", "y2"]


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


# Splits whose supervision tables may be read for scoring and calibration (P4). final_test is
# never read before the locked final evaluation (P5).
SCORING_SPLITS = ("estimator_train", "estimator_val", "calibration")
FINAL_TEST = "final_test"
_final_test_access = {"open": False}


@contextmanager
def final_test_access(reason: str) -> Iterator[None]:
    """Open final_test to the scoring helpers for the locked P5 evaluation only. Outside this
    block every helper keeps refusing final_test."""
    print(f"[final-test-access] opened: {reason}", flush=True)
    _final_test_access["open"] = True
    try:
        yield
    finally:
        _final_test_access["open"] = False
        print("[final-test-access] closed", flush=True)


def require_scoring_split(split_name: str) -> None:
    if split_name == FINAL_TEST and _final_test_access["open"]:
        return
    if split_name not in SCORING_SPLITS:
        raise ValueError(
            f"only {SCORING_SPLITS} can be scored before P5; '{split_name}' is reserved for the "
            "locked final evaluation"
        )


def load_supervision_tables(split_name: str) -> dict[str, pd.DataFrame]:
    """Supervision tables of a scoring split (calibration included: offline calibration only)."""
    require_scoring_split(split_name)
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


# --- P2 resolution pilot ----------------------------------------------------------------------


def pilot_images() -> pd.DataFrame:
    from alce.object_errors.pilot_selection import select_pilot_images

    values = load_configuration("v5/pilot")
    return select_pilot_images(
        _read_manifest(),
        int(values["train_images"]),
        int(values["validation_images"]),
        int(values["seed"]),
    )


def local_image_path(manifest_path: str) -> Path:
    """Estimator splits come from the official BDD train set (images stored flat); final_test
    is the official val set (manifest paths end in /val/<file>)."""
    path = Path(manifest_path.replace("\\", "/"))
    root = "bdd_images_val" if path.parent.name == "val" else "bdd_images_train"
    return resolve_path(root) / path.name


def run_pilot_fetch_images() -> dict:
    """Download the pilot images that are not local yet (Kaggle CLI, read-only, in parallel)."""
    from concurrent.futures import ThreadPoolExecutor

    from alce.object_errors.visualization import fetch_images_from_kaggle

    values = load_configuration("v5/pilot")
    rows = pilot_images()
    missing = rows[[not local_image_path(path).is_file() for path in rows["path"]]]
    destination = resolve_path("bdd_images_train")
    chunks = [missing.iloc[[index]] for index in range(len(missing))]

    def fetch_with_retry(chunk: pd.DataFrame) -> str | None:
        for attempt in range(int(values["download_attempts"])):
            try:
                fetch_images_from_kaggle(chunk, destination)
                return None
            except (subprocess.CalledProcessError, FileNotFoundError) as error:
                last_error = error
                time.sleep(2.0 * (attempt + 1))
        return f"{chunk['image_id'].iloc[0]}: {last_error}"

    with ThreadPoolExecutor(max_workers=int(values["download_workers"])) as pool:
        failures = [failure for failure in pool.map(fetch_with_retry, chunks) if failure]
    still_missing = sum(not local_image_path(path).is_file() for path in rows["path"])
    return {
        "pilot_images": len(rows),
        "attempted": len(missing),
        "failures": failures[:10],
        "still_missing": still_missing,
    }


# --- P2 baselines -----------------------------------------------------------------------------


def box_feature_directory(split_name: str) -> Path:
    return resolve_path("data") / "derived" / "v5" / "box_features" / split_name


def load_box_features(
    split_name: str, overwrite: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """GT-free box features of a scoring split (cached as parquet)."""
    from alce.object_errors.box_features import split_box_features
    from alce.object_errors.candidate_preprocessing import CandidateFilterParameters
    from alce.pipeline import load_predictions

    require_scoring_split(split_name)
    directory = box_feature_directory(split_name)
    prelabel_path, candidate_path = directory / "prelabel.parquet", directory / "candidate.parquet"
    if not overwrite and prelabel_path.is_file() and candidate_path.is_file():
        return pd.read_parquet(prelabel_path), pd.read_parquet(candidate_path)
    manifest = _read_manifest()
    sizes = manifest.loc[manifest["split"] == split_name, ["image_id", "width", "height"]]
    threshold = float(load_configuration("detector")["predict"]["prelabel_confidence_threshold"])
    filter_parameters = CandidateFilterParameters.from_mapping(
        load_configuration("v5/targets")["candidates"]
    )
    prelabels, candidates = split_box_features(
        load_predictions(split_name), sizes, threshold, filter_parameters
    )
    directory.mkdir(parents=True, exist_ok=True)
    for frame, path in ((prelabels, prelabel_path), (candidates, candidate_path)):
        temporary = path.with_suffix(".tmp")
        frame.to_parquet(temporary, index=False)
        temporary.replace(path)
    return prelabels, candidates


KEYS = ["image_id", "pred_id"]
IMAGE_CONTEXT = ["group_id", "time_of_day", "weather"]


def prelabel_training_frame(name: str, tables: dict, prelabel_features: pd.DataFrame):
    """GT-free pre-label features joined with their offline labels and image context."""
    labels = tables["prelabel_errors"].drop(columns=["class_id", "confidence"])
    frame = prelabel_features.merge(labels, on=KEYS, how="inner", validate="one_to_one")
    if len(frame) != len(prelabel_features):
        raise ValueError(f"{name}: pre-label features and supervision do not align")
    return frame.join(_image_context(tables), on="image_id")


def candidate_training_frame(name: str, tables: dict, candidate_features: pd.DataFrame):
    """GT-free kept-candidate features joined with the B1 label and image context."""
    labels = tables["candidates"][KEYS + ["is_missing_object", "size_bucket", *BOX]]
    frame = candidate_features.merge(labels, on=KEYS, how="inner", validate="one_to_one")
    if len(frame) != len(candidate_features):
        raise ValueError(f"{name}: candidate features and supervision do not align")
    return frame.join(_image_context(tables), on="image_id")


def _image_context(tables) -> pd.DataFrame:
    return tables["image_summary"].set_index("image_id")[IMAGE_CONTEXT]


def run_baselines(overwrite_features: bool) -> dict:
    from alce.object_errors import baselines as b

    values = load_configuration("v5/baselines")
    seed = int(values["seed"])
    train, validation = "estimator_train", "estimator_val"
    tables = {name: _load_diagnostic_tables(name) for name in (train, validation)}
    features = {name: load_box_features(name, overwrite_features) for name in (train, validation)}

    def prelabel_frame(name):
        return prelabel_training_frame(name, tables[name], features[name][0])

    def candidate_frame(name):
        return candidate_training_frame(name, tables[name], features[name][1])

    columns = b.feature_columns(features[train][0])
    train_prelabels, validation_prelabels = prelabel_frame(train), prelabel_frame(validation)
    resamples, bootstrap_seed = (
        int(values["bootstrap"]["resamples"]),
        int(values["bootstrap"]["seed"]),
    )
    report: dict = {
        "version": values["version"],
        "fit_split": train,
        "report_split": validation,
        "lightgbm_parameters": b.LIGHTGBM_PARAMETERS,
        "feature_columns_prelabel": columns,
        "git_commit": git_commit(),
    }

    # RQ1: pre-label errors
    targets = {**b.PRELABEL_TARGETS, **b.SECONDARY_PRELABEL_TARGETS}
    labels, confidence_scores, model_scores, per_target = {}, {}, {}, {}
    for name, target in targets.items():
        model = b.fit_classifier(train_prelabels[columns], target(train_prelabels), seed)
        labels[name] = target(validation_prelabels).to_numpy(bool)
        confidence_scores[name] = 1.0 - validation_prelabels["confidence"].to_numpy()
        model_scores[name] = model.predict_proba(validation_prelabels[columns])[:, 1]
        per_target[name] = {
            "positives": int(labels[name].sum()),
            "prevalence": round(float(labels[name].mean()), 4),
        }
        for size in ("all", "small", "medium", "large"):
            mask = (
                np.ones(len(validation_prelabels), bool)
                if size == "all"
                else (validation_prelabels["size_bucket"] == size).to_numpy()
            )
            per_target[name][size] = {
                "auprc_confidence": _round(
                    b.safe_average_precision(labels[name][mask], confidence_scores[name][mask])
                ),
                "auprc_lightgbm": _round(
                    b.safe_average_precision(labels[name][mask], model_scores[name][mask])
                ),
                "auroc_lightgbm": _round(
                    b.safe_roc_auc(labels[name][mask], model_scores[name][mask])
                ),
            }
    primary = list(b.PRELABEL_TARGETS)
    report["rq1_prelabel_errors"] = {"per_target": per_target}
    for subset in ("all", "small"):
        rows = (
            np.arange(len(validation_prelabels))
            if subset == "all"
            else np.flatnonzero((validation_prelabels["size_bucket"] == "small").to_numpy())
        )
        subset_labels = {name: labels[name][rows] for name in primary}
        bootstrap = b.GroupBootstrap(
            validation_prelabels["group_id"].to_numpy()[rows], resamples, bootstrap_seed
        )
        report["rq1_prelabel_errors"][f"primary_macro_auprc_{subset}"] = b.paired_difference(
            bootstrap,
            b.macro_average_precision(
                subset_labels, {name: model_scores[name][rows] for name in primary}
            ),
            b.macro_average_precision(
                subset_labels, {name: confidence_scores[name][rows] for name in primary}
            ),
            len(rows),
        )
        report["rq1_prelabel_errors"][f"primary_macro_auprc_{subset}"]["comparison"] = (
            "lightgbm_handcrafted - confidence_only"
        )

    # B1: kept candidates that are missed objects
    train_candidates, validation_candidates = candidate_frame(train), candidate_frame(validation)
    candidate_columns = b.feature_columns(features[train][1])
    candidate_model = b.fit_classifier(
        train_candidates[candidate_columns], train_candidates["is_missing_object"], seed
    )
    validation_candidates["score_lightgbm"] = candidate_model.predict_proba(
        validation_candidates[candidate_columns]
    )[:, 1]
    validation_candidates["score_confidence"] = validation_candidates["confidence"]
    candidate_labels = validation_candidates["is_missing_object"].to_numpy(bool)
    b1 = {"kept_candidates": len(validation_candidates), "positives": int(candidate_labels.sum())}
    for subset in ("all", "small"):
        rows = (
            np.arange(len(validation_candidates))
            if subset == "all"
            else np.flatnonzero((validation_candidates["size_bucket"] == "small").to_numpy())
        )
        bootstrap = b.GroupBootstrap(
            validation_candidates["group_id"].to_numpy()[rows], resamples, bootstrap_seed
        )
        subset_labels = candidate_labels[rows]
        lightgbm = validation_candidates["score_lightgbm"].to_numpy()[rows]
        confidence = validation_candidates["score_confidence"].to_numpy()[rows]
        b1[f"auprc_{subset}"] = b.paired_difference(
            bootstrap,
            lambda index, s=lightgbm, y=subset_labels: b.safe_average_precision(y[index], s[index]),
            lambda index, s=confidence, y=subset_labels: b.safe_average_precision(
                y[index], s[index]
            ),
            len(rows),
        )
        b1[f"auprc_{subset}"]["comparison"] = "lightgbm_handcrafted - confidence"
    report["b1_candidate_rescoring"] = b1

    # RQ2: recall of missed objects at an inspected-area budget (candidates only, no B2 yet)
    report["rq2_missed_object_recall_candidates_only"] = _area_budget_report(
        b, tables[validation], validation_candidates, values, resamples, bootstrap_seed
    )

    # image-level count of missed objects
    report["missed_object_count"] = _count_report(
        b, tables, features, seed, resamples, bootstrap_seed
    )
    output = v5_experiment_path("p2")
    write_json(report, output / "baselines.json")
    return report


def _round(value):
    return None if value is None else round(float(value), 4)


def _groups(tables) -> pd.Series:
    return tables["image_summary"].set_index("image_id")["group_id"]


def _area_budget_report(b, tables, candidates, values, resamples, bootstrap_seed) -> dict:
    manifest = _read_manifest()
    sizes = manifest.loc[manifest["split"] == "estimator_val", ["image_id", "width", "height"]]
    missing = tables["missing_objects"].reset_index(drop=True)
    missing = missing.join(_groups(tables), on="image_id")
    budget = float(values["area_budget"])
    hits = {}
    for score in ("score_confidence", "score_lightgbm"):
        items = candidates[["image_id", "x1", "y1", "x2", "y2"]].assign(score=candidates[score])
        hits[score] = b.area_budget_recall(items, missing, sizes, budget)["hit"].to_numpy()
    report = {"area_budget": budget, "missed_objects": len(missing)}
    subsets = {
        "all": np.ones(len(missing), bool),
        "small": (missing["size_bucket"] == "small").to_numpy(),
        "group_candidate_b1": (missing["missing_group"] == "candidate").to_numpy(),
        "region_targets_b2": missing["is_region_estimator_target"].to_numpy(bool),
    }
    for name, mask in subsets.items():
        rows = np.flatnonzero(mask)
        bootstrap = b.GroupBootstrap(
            missing["group_id"].to_numpy()[rows], resamples, bootstrap_seed
        )
        lightgbm, confidence = hits["score_lightgbm"][rows], hits["score_confidence"][rows]
        report[f"recall_{name}"] = b.paired_difference(
            bootstrap,
            lambda index, h=lightgbm: float(h[index].mean()),
            lambda index, h=confidence: float(h[index].mean()),
            len(rows),
        )
        report[f"recall_{name}"]["comparison"] = "lightgbm_ranking - confidence_ranking"
    report["note"] = (
        "Only kept candidates are inspected (no B2 region estimator yet), so missed objects "
        "without a nearby candidate cannot be found: region_targets_b2 recall is a floor."
    )
    for count in values["recall_at_items"]:
        for score in ("score_confidence", "score_lightgbm"):
            top = (
                candidates.sort_values(score, ascending=False).groupby("image_id").head(int(count))
            )
            items = top[["image_id", "x1", "y1", "x2", "y2"]].assign(score=top[score])
            found = b.area_budget_recall(items, missing, sizes, 1.0)["hit"].to_numpy()
            report[f"recall_at_{count}_items_{score.removeprefix('score_')}"] = round(
                float(found.mean()), 4
            )
    return report


def _count_report(b, tables, features, seed, resamples, bootstrap_seed) -> dict:
    report = {}
    frames = {}
    for name in ("estimator_train", "estimator_val"):
        summary = tables[name]["image_summary"].set_index("image_id")
        aggregates = b.image_aggregate_features(*features[name], summary.index)
        aggregates["add_count"] = summary["add_count"]
        aggregates["region_target_count"] = (
            summary["missing_contested_count"]
            + summary["missing_intermediate_count"]
            + summary["missing_no_candidate_count"]
        )
        aggregates["group_id"] = summary["group_id"]
        frames[name] = aggregates
    train, validation = frames["estimator_train"], frames["estimator_val"]
    columns = [
        c for c in train.columns if c not in ("add_count", "region_target_count", "group_id")
    ]
    bootstrap = b.GroupBootstrap(validation["group_id"].to_numpy(), resamples, bootstrap_seed)
    for target in ("add_count", "region_target_count"):
        model = b.fit_count_regressor(train[columns], train[target], seed)
        observed = validation[target].to_numpy(float)
        predicted = model.predict(validation[columns])
        mean = np.full(len(validation), float(train[target].mean()))
        report[target] = b.paired_difference(
            bootstrap,
            lambda index, p=predicted, y=observed: float(np.abs(y[index] - p[index]).mean()),
            lambda index, p=mean, y=observed: float(np.abs(y[index] - p[index]).mean()),
            len(validation),
        )
        report[target]["comparison"] = "MAE lightgbm_poisson - MAE training_mean (lower is better)"
        report[target]["observed_mean"] = round(float(observed.mean()), 4)
    report["note"] = (
        "Image-level LightGBM Poisson on aggregated prediction features: a re-implementation "
        "in the spirit of the V4 count baseline, not the V4 artifact."
    )
    return report


def pilot_directory(resolution_name: str) -> Path:
    return resolve_path("data") / "derived" / "v5" / "pilot" / resolution_name


def _pilot_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pilot images (with local paths) and their pre-label / kept-candidate boxes."""
    images = pilot_images()
    images["local_path"] = [local_image_path(path) for path in images["path"]]
    missing = [str(path) for path in images["local_path"] if not path.is_file()]
    if missing:
        raise typer.BadParameter(f"{len(missing)} pilot images missing: run v5-pilot-fetch-images")
    pilot_ids = set(images["image_id"])
    parts = []
    for split_name in DIAGNOSTIC_SPLITS:
        tables = _load_diagnostic_tables(split_name)
        prelabels = tables["prelabel_errors"]
        candidates = tables["candidates"][tables["candidates"]["is_kept"]]
        for kind, frame in (("prelabel", prelabels), ("candidate", candidates)):
            rows = frame.loc[frame["image_id"].isin(pilot_ids), ["image_id", "pred_id", *BOX]]
            parts.append(rows.assign(kind=kind))
    return images, pd.concat(parts, ignore_index=True)


def run_pilot_extract(resolution_names: list[str] | None) -> dict:
    import torch

    from alce.features.dinov3 import DinoSettings
    from alce.object_errors.resolution_pilot import (
        PilotExtractor,
        PilotResolution,
        extract_resolution,
    )

    values = load_configuration("v5/pilot")
    images, boxes = _pilot_inputs()
    base_settings = DinoSettings.from_configuration()
    report = {}
    for entry in values["resolutions"]:
        resolution = PilotResolution(entry["name"], int(entry["width"]), int(entry["height"]))
        if resolution_names and resolution.name not in resolution_names:
            continue
        extractor = PilotExtractor(base_settings, resolution)
        report[resolution.name] = extract_resolution(
            extractor, images, boxes, pilot_directory(resolution.name), values
        )
        del extractor
        torch.cuda.empty_cache()
    write_json(report, v5_experiment_path("p2", "resolution_pilot_measurements.json"))
    return report


def _pilot_frames() -> dict:
    """Pilot rows (pre-labels, kept candidates, region-estimator targets) with labels, groups
    and the train / validation masks shared by the pilot evaluation and diagnostics."""
    from alce.object_errors import baselines as b
    from alce.object_errors.pilot_selection import PILOT_TRAIN, PILOT_VALIDATION

    images, _ = _pilot_inputs()
    part = images.set_index("image_id")["pilot_part"]
    keys = ["image_id", "pred_id"]
    prelabel_parts, candidate_parts, missing_parts = [], [], []
    for split_name in DIAGNOSTIC_SPLITS:
        tables = _load_diagnostic_tables(split_name)
        prelabel_features, candidate_features = load_box_features(split_name)
        groups = _groups(tables)
        labels = tables["prelabel_errors"].drop(columns=["class_id", "confidence"])
        prelabel_parts.append(
            prelabel_features[prelabel_features["image_id"].isin(part.index)]
            .merge(labels, on=keys, validate="one_to_one")
            .join(groups, on="image_id")
        )
        candidate_labels = tables["candidates"][keys + ["is_missing_object", "size_bucket", *BOX]]
        candidate_parts.append(
            candidate_features[candidate_features["image_id"].isin(part.index)]
            .merge(candidate_labels, on=keys, validate="one_to_one")
            .join(groups, on="image_id")
        )
        missing = tables["missing_objects"]
        missing_parts.append(
            missing[
                missing["image_id"].isin(part.index) & missing["is_region_estimator_target"]
            ].join(groups, on="image_id")
        )
    prelabels = pd.concat(prelabel_parts, ignore_index=True)
    candidates = pd.concat(candidate_parts, ignore_index=True)
    region_targets = pd.concat(missing_parts, ignore_index=True)
    prelabel_columns = b.feature_columns(load_box_features(DIAGNOSTIC_SPLITS[0])[0])
    candidate_columns = b.feature_columns(load_box_features(DIAGNOSTIC_SPLITS[0])[1])
    prelabel_train = (prelabels["image_id"].map(part) == PILOT_TRAIN).to_numpy()
    candidate_train = (candidates["image_id"].map(part) == PILOT_TRAIN).to_numpy()
    validation_images = images[images["pilot_part"] == PILOT_VALIDATION]
    training_images = images[images["pilot_part"] == PILOT_TRAIN]
    validation_targets = region_targets[
        region_targets["image_id"].map(part) == PILOT_VALIDATION
    ].reset_index(drop=True)
    small_prelabel_rows = np.flatnonzero(
        ~prelabel_train & (prelabels["size_bucket"] == "small").to_numpy()
    )
    small_candidate_rows = np.flatnonzero(
        ~candidate_train & (candidates["size_bucket"] == "small").to_numpy()
    )
    small_target_rows = np.flatnonzero((validation_targets["size_bucket"] == "small").to_numpy())

    return {
        "images": images,
        "part": part,
        "prelabels": prelabels,
        "candidates": candidates,
        "region_targets": region_targets,
        "validation_targets": validation_targets,
        "prelabel_columns": prelabel_columns,
        "candidate_columns": candidate_columns,
        "prelabel_train": prelabel_train,
        "candidate_train": candidate_train,
        "training_images": training_images,
        "validation_images": validation_images,
        "small_prelabel_rows": small_prelabel_rows,
        "small_candidate_rows": small_candidate_rows,
        "small_target_rows": small_target_rows,
    }


def run_pilot_evaluate() -> dict:
    """Small-object metrics per resolution and the pre-declared resolution decision."""
    from alce.object_errors import baselines as b
    from alce.object_errors.resolution_pilot import (
        PRELABEL_PILOT_TARGETS,
        box_dino_features,
        load_extraction,
        patch_table,
        top_area_hits,
    )

    values = load_configuration("v5/pilot")
    seed = int(values["seed"])
    frames = _pilot_frames()
    prelabels, candidates = frames["prelabels"], frames["candidates"]
    region_targets, validation_targets = frames["region_targets"], frames["validation_targets"]
    prelabel_columns, candidate_columns = frames["prelabel_columns"], frames["candidate_columns"]
    prelabel_train, candidate_train = frames["prelabel_train"], frames["candidate_train"]
    training_images, validation_images = frames["training_images"], frames["validation_images"]
    small_prelabel_rows = frames["small_prelabel_rows"]
    small_candidate_rows = frames["small_candidate_rows"]
    small_target_rows = frames["small_target_rows"]

    def prelabel_scores(features: pd.DataFrame) -> dict[str, np.ndarray]:
        return {
            name: b.fit_classifier(
                features[prelabel_train], prelabels.loc[prelabel_train, column], seed
            ).predict_proba(features)[:, 1]
            for name, column in PRELABEL_PILOT_TARGETS.items()
        }

    def candidate_scores(features: pd.DataFrame) -> np.ndarray:
        model = b.fit_classifier(
            features[candidate_train], candidates.loc[candidate_train, "is_missing_object"], seed
        )
        return model.predict_proba(features)[:, 1]

    prelabel_labels = {
        name: prelabels[column].to_numpy(bool) for name, column in PRELABEL_PILOT_TARGETS.items()
    }
    candidate_labels = candidates["is_missing_object"].to_numpy(bool)
    reference_prelabel = prelabel_scores(prelabels[prelabel_columns])
    reference_candidate = candidate_scores(candidates[candidate_columns])

    def macro(scores, rows):
        return b.macro_average_precision(
            {name: label[rows] for name, label in prelabel_labels.items()},
            {name: score[rows] for name, score in scores.items()},
        )(np.arange(len(rows)))

    report: dict = {
        "version": values["version"],
        "pilot_images": {
            "train": len(training_images),
            "validation": len(validation_images),
            "seed": seed,
        },
        "validation_counts": {
            "small_prelabels": len(small_prelabel_rows),
            "small_kept_candidates": len(small_candidate_rows),
            "small_region_targets": len(small_target_rows),
        },
        "reference_without_dinov3": {
            "a_small_macro_auprc": _round(macro(reference_prelabel, small_prelabel_rows)),
            "b1_small_auprc": _round(
                b.safe_average_precision(
                    candidate_labels[small_candidate_rows],
                    reference_candidate[small_candidate_rows],
                )
            ),
        },
        "resolutions": {},
    }
    scores_by_resolution = {}
    budget = float(values["area_budget"])
    for entry in values["resolutions"]:
        name = entry["name"]
        extraction = load_extraction(pilot_directory(name))
        prelabel_dino = box_dino_features(extraction, prelabels, "prelabel", prelabel_train, values)
        candidate_dino = box_dino_features(
            extraction, candidates, "candidate", candidate_train, values
        )
        a_scores = prelabel_scores(pd.concat([prelabels[prelabel_columns], prelabel_dino], axis=1))
        b1_scores = candidate_scores(
            pd.concat([candidates[candidate_columns], candidate_dino], axis=1)
        )
        boxes_prelabel = prelabels[["image_id", *BOX, "confidence"]]
        boxes_candidate = candidates[["image_id", *BOX, "confidence"]]
        train_table, dino_columns, other_columns = patch_table(
            extraction,
            training_images,
            boxes_prelabel,
            boxes_candidate,
            region_targets,
            int(values["negative_patches_per_image"]),
            seed,
        )
        validation_table, _, _ = patch_table(
            extraction,
            validation_images,
            boxes_prelabel,
            boxes_candidate,
            region_targets,
            None,
            seed,
        )
        grid = extraction["maps"].shape[1:3]
        b2_hits = {}
        for variant, columns in (
            ("with_dinov3", dino_columns + other_columns),
            ("without_dinov3", other_columns),
        ):
            model = b.fit_classifier(train_table[columns], train_table["label"], seed)
            scored = validation_table[["image_id", "cell"]].assign(
                score=model.predict_proba(validation_table[columns])[:, 1]
            )
            b2_hits[variant] = top_area_hits(
                scored, validation_targets, validation_images, grid, budget
            )
        scores_by_resolution[name] = {"a": a_scores, "b2": b2_hits["with_dinov3"]}
        report["resolutions"][name] = {
            "a_small_macro_auprc": _round(macro(a_scores, small_prelabel_rows)),
            "a_small_auprc_per_target": {
                target: _round(
                    b.safe_average_precision(
                        prelabel_labels[target][small_prelabel_rows],
                        a_scores[target][small_prelabel_rows],
                    )
                )
                for target in PRELABEL_PILOT_TARGETS
            },
            "b1_small_auprc": _round(
                b.safe_average_precision(
                    candidate_labels[small_candidate_rows], b1_scores[small_candidate_rows]
                )
            ),
            "b2_small_recall_at_area_budget": {
                variant: round(float(hits[small_target_rows].mean()), 4)
                for variant, hits in b2_hits.items()
            },
            "b2_all_sizes_recall_at_area_budget": {
                variant: round(float(hits.mean()), 4) for variant, hits in b2_hits.items()
            },
            "patch_grid": list(grid),
            "train_patches": len(train_table),
            "train_positive_patches": int(train_table["label"].sum()),
        }

    low, high = (entry["name"] for entry in values["resolutions"])
    resamples = int(values["bootstrap"]["resamples"])
    bootstrap_seed = int(values["bootstrap"]["seed"])
    a_bootstrap = b.GroupBootstrap(
        prelabels["group_id"].to_numpy()[small_prelabel_rows], resamples, bootstrap_seed
    )

    def a_metric(resolution):
        labels_small = {k: v[small_prelabel_rows] for k, v in prelabel_labels.items()}
        scores_small = {
            k: v[small_prelabel_rows] for k, v in scores_by_resolution[resolution]["a"].items()
        }
        return b.macro_average_precision(labels_small, scores_small)

    b2_bootstrap = b.GroupBootstrap(
        validation_targets["group_id"].to_numpy()[small_target_rows], resamples, bootstrap_seed
    )
    comparison = {
        "a_small_macro_auprc": b.paired_difference(
            a_bootstrap, a_metric(high), a_metric(low), len(small_prelabel_rows)
        ),
        "b2_small_recall_at_area_budget": b.paired_difference(
            b2_bootstrap,
            lambda index, h=scores_by_resolution[high]["b2"][small_target_rows]: float(
                h[index].mean()
            ),
            lambda index, h=scores_by_resolution[low]["b2"][small_target_rows]: float(
                h[index].mean()
            ),
            len(small_target_rows),
        ),
    }
    report["comparison"] = {f"{high}_minus_{low}": comparison}
    report["decision"] = _resolution_decision(comparison, values, low, high)
    write_json(report, v5_experiment_path("p2", "resolution_pilot.json"))
    return report


def _resolution_decision(comparison: dict, values: dict, low: str, high: str) -> dict:
    """Apply the rule declared in configs/v5/pilot.yaml (before the pilot ran)."""
    measurements_path = v5_experiment_path("p2", "resolution_pilot_measurements.json")
    measurements = json.loads(measurements_path.read_text(encoding="utf-8"))
    budget = values["budget"]
    images = float(budget["full_extraction_images"])
    feasibility = {}
    for name, measured in measurements.items():
        hours = images / measured["throughput_images_per_second_end_to_end"] / 3600
        gigabytes = images * measured["bytes_per_image"]["patch_map_pca_float16"] / 1e9
        feasibility[name] = {
            "full_extraction_gpu_hours_on_pilot_device": round(hours, 2),
            "dense_cache_gigabytes": round(gigabytes, 2),
            "fits_budget": hours <= budget["maximum_gpu_hours"]
            and gigabytes <= budget["maximum_dense_cache_gigabytes"],
        }
    intervals = [comparison[key]["ci95"] for key in comparison]
    improves = [low_bound is not None and low_bound > 0 for low_bound, _ in intervals]
    harms = [high_bound is not None and high_bound < 0 for _, high_bound in intervals]
    choose_high = any(improves) and not any(harms) and feasibility[high]["fits_budget"]
    return {
        "rule": "high resolution if CI > 0 on at least one primary metric, no primary CI "
        "entirely < 0, and the full extraction fits the budget",
        "primary_ci_above_zero": dict(zip(comparison, improves, strict=True)),
        "primary_ci_below_zero": dict(zip(comparison, harms, strict=True)),
        "feasibility": feasibility,
        "chosen_resolution": high if choose_high else low,
        "device_note": "throughput measured on the pilot device; Kaggle T4 not measured",
    }


def run_pilot_diagnose() -> dict:
    """Diagnostics on the pilot (do not change the primary metric or the decision): recall at
    several area budgets, spatial-prior / coordinate-only baselines, checks of the region
    area, cell matching and recall denominator, and the prevalence behind each AUPRC."""
    from alce.object_errors import baselines as b
    from alce.object_errors.patch_features import cell_centers_hit, coverage_maps
    from alce.object_errors.resolution_pilot import (
        PRELABEL_PILOT_TARGETS,
        load_extraction,
        patch_table,
        ranked_hits,
        spatial_prior_scores,
        top_area_hits,
    )

    values = load_configuration("v5/pilot")
    seed = int(values["seed"])
    budgets = [float(value) for value in values["diagnostic_area_budgets"]]
    frames = _pilot_frames()
    prelabels, candidates = frames["prelabels"], frames["candidates"]
    validation_images, training_images = frames["validation_images"], frames["training_images"]
    targets = frames["validation_targets"]
    small = frames["small_target_rows"]
    report: dict = {
        "note": "Diagnostics only: the primary metric (recall at area_budget) and the decision "
        "in resolution_pilot.json are unchanged.",
        "denominator": {
            "validation_images": len(validation_images),
            "region_targets_all_sizes": len(targets),
            "region_targets_small": len(small),
            "images_with_small_region_target": int(targets.iloc[small]["image_id"].nunique()),
            "region_target_groups": targets["missing_group"].value_counts().to_dict(),
        },
        "prevalence_small_validation_prelabels": {},
        "resolutions": {},
    }
    validation_prelabels = np.flatnonzero(~frames["prelabel_train"])
    small_prelabels = frames["small_prelabel_rows"]
    for target, column in PRELABEL_PILOT_TARGETS.items():
        report["prevalence_small_validation_prelabels"][target] = {
            "positives": int(prelabels[column].to_numpy()[small_prelabels].sum()),
            "prevalence_small": round(
                float(prelabels[column].to_numpy()[small_prelabels].mean()), 4
            ),
            "prevalence_all_sizes": round(
                float(prelabels[column].to_numpy()[validation_prelabels].mean()), 4
            ),
            "note": "AUPRC of a random ranking equals the prevalence",
        }
    boxes_prelabel = prelabels[["image_id", *BOX, "confidence"]]
    boxes_candidate = candidates[["image_id", *BOX, "confidence"]]
    for entry in values["resolutions"]:
        name = entry["name"]
        extraction = load_extraction(pilot_directory(name))
        grid = tuple(extraction["maps"].shape[1:3])
        rows_count, columns_count = grid
        train_table, dino_columns, other_columns = patch_table(
            extraction,
            training_images,
            boxes_prelabel,
            boxes_candidate,
            frames["region_targets"],
            int(values["negative_patches_per_image"]),
            seed,
        )
        validation_table, _, _ = patch_table(
            extraction,
            validation_images,
            boxes_prelabel,
            boxes_candidate,
            frames["region_targets"],
            None,
            seed,
        )
        cells = validation_table[["image_id", "cell"]]
        scores = {}
        for variant, columns in (
            ("with_dinov3", dino_columns + other_columns),
            ("without_dinov3_position_and_box_coverage", other_columns),
            ("coordinate_only", ["row_share", "column_share"]),
            ("dinov3_only", dino_columns),
        ):
            model = b.fit_classifier(train_table[columns], train_table["label"], seed)
            scores[variant] = model.predict_proba(validation_table[columns])[:, 1]
        # the training table keeps every positive cell but only sampled negatives: rebuild a
        # full-grid table on pilot-train for the frequency prior
        full_train, _, _ = patch_table(
            extraction,
            training_images,
            boxes_prelabel,
            boxes_candidate,
            frames["region_targets"],
            None,
            seed,
        )
        scores["spatial_prior_frequency"] = spatial_prior_scores(full_train, cells)
        recall = {}
        verification = {}
        for variant, variant_scores in scores.items():
            scored = cells.assign(score=variant_scores)
            recall[variant] = {}
            for budget in budgets:
                hits = top_area_hits(scored, targets, validation_images, grid, budget)
                if variant == "with_dinov3":
                    check = ranked_hits(scored, targets, validation_images, grid, budget)
                    verification[str(budget)] = int((hits != check).sum())
                recall[variant][str(budget)] = {
                    "small": round(float(hits[small].mean()), 4),
                    "all_sizes": round(float(hits.mean()), 4),
                }
        selected = {
            str(budget): {
                "cells_per_image": int(np.ceil(budget * rows_count * columns_count)),
                "inspected_area_share": round(
                    np.ceil(budget * rows_count * columns_count) / (rows_count * columns_count), 4
                ),
            }
            for budget in budgets
        }
        # where do small region targets sit relative to the boxes the model sees?
        sizes = validation_images.set_index("image_id")
        covered_candidate, covered_prelabel, shared_cell = [], [], []
        candidates_by_image = dict(tuple(boxes_candidate.groupby("image_id")))
        prelabels_by_image = dict(tuple(boxes_prelabel.groupby("image_id")))
        empty = boxes_candidate.iloc[:0]
        for image_id, image_targets in targets.iloc[small].groupby("image_id"):
            width, height = int(sizes.at[image_id, "width"]), int(sizes.at[image_id, "height"])
            row, column = cell_centers_hit(
                image_targets[["center_x", "center_y"]].to_numpy(float),
                width,
                height,
                rows_count,
                columns_count,
            )
            for boxes, store in (
                (candidates_by_image.get(image_id, empty), covered_candidate),
                (prelabels_by_image.get(image_id, empty), covered_prelabel),
            ):
                covered, _ = coverage_maps(
                    boxes[BOX].to_numpy(float),
                    boxes["confidence"].to_numpy(float),
                    width,
                    height,
                    rows_count,
                    columns_count,
                )
                store.extend(covered[row, column].tolist())
            flat = row * columns_count + column
            counts = pd.Series(flat).value_counts()
            shared_cell.extend((pd.Series(flat).map(counts) > 1).tolist())
        target_rows = (
            targets.iloc[small]["center_y"]
            / sizes.loc[targets.iloc[small]["image_id"], "height"].to_numpy()
        )
        report["resolutions"][name] = {
            "grid": list(grid),
            "recall_by_area_budget": recall,
            "random_ranking_expected_recall": {
                str(budget): selected[str(budget)]["inspected_area_share"] for budget in budgets
            },
            "selected_cells": selected,
            "verification_mismatches_against_independent_ranking": verification,
            "small_targets_centre_cell": {
                "covered_by_kept_candidate": round(float(np.mean(covered_candidate)), 4),
                "covered_by_prelabel": round(float(np.mean(covered_prelabel)), 4),
                "shares_cell_with_another_target": round(float(np.mean(shared_cell)), 4),
                "vertical_position_quantiles": {
                    f"q{int(q * 100):02d}": round(float(target_rows.quantile(q)), 3)
                    for q in (0.1, 0.25, 0.5, 0.75, 0.9)
                },
            },
        }
    write_json(report, v5_experiment_path("p2", "resolution_pilot_diagnostics.json"))
    return report


# --- P3 feature source for Kaggle -------------------------------------------------------------


def run_prepare_feature_source(output: Path) -> dict:
    """Stage what the Kaggle extraction needs: code, work list, prediction boxes (no GT),
    patch PCA (fit on estimator_train in the pilot) and settings, with sha256 manifest."""
    import shutil
    import zipfile

    from alce.object_errors.box_features import prediction_boxes
    from alce.object_errors.candidate_preprocessing import CandidateFilterParameters
    from alce.pipeline import load_predictions

    values = load_configuration("v5/features")
    dinov3 = load_configuration("dinov3")
    resolution = values["resolution"]
    output.mkdir(parents=True, exist_ok=True)
    manifest = _read_manifest()
    splits = list(values["splits"])
    work_list = manifest[manifest["split"].isin(splits)].copy()
    work_list["split_order"] = work_list["split"].map({name: i for i, name in enumerate(splits)})
    work_list = work_list.sort_values(["split_order", "image_id"])[
        ["image_id", "split", "path", "width", "height"]
    ].reset_index(drop=True)
    work_list.to_parquet(output / "work_list.parquet", index=False)

    threshold = float(load_configuration("detector")["predict"]["prelabel_confidence_threshold"])
    filter_parameters = CandidateFilterParameters.from_mapping(
        load_configuration("v5/targets")["candidates"]
    )
    boxes = pd.concat(
        [prediction_boxes(load_predictions(name), threshold, filter_parameters) for name in splits],
        ignore_index=True,
    )
    boxes.to_parquet(output / "boxes.parquet", index=False)
    shutil.copy(
        pilot_directory(values["patch_pca_from_pilot"]) / "pca.npz", output / "patch_pca.npz"
    )
    settings = {
        "resolution_name": resolution["name"],
        "batch_size": int(values["batch_size"]),
        "part_size": int(values["part_size"]),
        "dinov3": {
            **{
                key: dinov3[key]
                for key in (
                    "model_name",
                    "revision",
                    "sha256",
                    "patch_size",
                    "register_token_count",
                    "rows_per_part",
                )
            },
            "input_width": int(resolution["width"]),
            "input_height": int(resolution["height"]),
            "batch_size": int(values["batch_size"]),
        },
    }
    (output / "extraction_settings.json").write_text(
        json.dumps(settings, indent=1), encoding="utf-8"
    )
    archive = output / "alce_v5_source.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as package:
        for folder, pattern in (("src", "*.py"), ("configs", "*.yaml")):
            for path in sorted(Path(folder).rglob(pattern)):
                if "__pycache__" not in path.parts:
                    package.write(path, path.as_posix())
    files = [
        "work_list.parquet",
        "boxes.parquet",
        "patch_pca.npz",
        "extraction_settings.json",
        "alce_v5_source.zip",
    ]
    source_manifest = {
        "version": values["version"],
        "git_commit": git_commit(),
        "images": len(work_list),
        "images_by_split": work_list["split"].value_counts().to_dict(),
        "boxes": len(boxes),
        "boxes_by_kind": boxes["kind"].value_counts().to_dict(),
        "contains_ground_truth": False,
        "sha256": {name: file_sha256(output / name) for name in files},
    }
    write_json(source_manifest, output / "v5_feature_source_manifest.json")
    return source_manifest
