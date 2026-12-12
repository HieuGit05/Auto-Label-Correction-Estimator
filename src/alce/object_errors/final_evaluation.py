"""V5 P5: one locked evaluation on final_test.

Runs the final protocol (models/v5/final/final_protocol.json) unchanged on final_test, a
historical reused holdout (the V3 / V4 test images). Nothing is trained, tuned or selected here:
heads, calibration maps, technical settings, count source, Duplicate Rule, severity weighting,
effort cut points, lambda, anchor and cost profile all come from the lock, and every locked
artifact hash is verified before final_test is opened. GT is read only to build the offline
targets and the evaluation (challenge groups, realized costs), never as an inference input.

Outputs (experiments/v5/p5): final_evaluation_report.json, per-image / per-box / per-region
tables for P6, the corruption variants, the weak-detector test and the demo cases. All costs are
simulated seconds of the workflow model, not measured annotation time.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd

from alce.configuration import load_configuration, resolve_path
from alce.object_errors import aggregation_engine as engine
from alce.object_errors import decision_policy as policy
from alce.object_errors.aggregation_experiment import (
    WORKFLOWS,
    Statistics,
    _round,
    aggregation_settings,
    area_budget_report,
    challenge_report,
    compare_count_sources,
    decision_report,
    equal_risk_report,
    estimation_report,
    flag_summary,
    lambda_sweep,
    make_context,
    p1_protocol,
    per_image_frame,
    run_configuration,
    v4_comparison,
)
from alce.object_errors.box_rules import apply_box_rules
from alce.object_errors.commands import (
    FINAL_TEST,
    _read_ground_truth,
    _read_manifest,
    final_test_access,
    git_commit,
    load_supervision_tables,
    v5_experiment_path,
    write_json,
)
from alce.object_errors.head_calibration import (
    HeadCalibration,
    calibration_report,
    cell_target_counts,
)
from alce.object_errors.protocol_provenance import working_tree_changes
from alce.object_errors.workflow_cost import WorkflowParameters

OUTPUT_NAME = "p5"
GROUPS = [
    "natural_good",
    "natural_bad",
    "dense_good",
    "sparse_good",
    "dense_bad",
    "sparse_bad",
    "empty_predictions",
]
COMPONENT_COLUMNS = {
    "expected_add": "observed_add_count",
    "expected_delete": "observed_delete_count",
    "expected_duplicate": "observed_duplicate_count",
    "expected_resize": "observed_resize_count",
    "expected_relabel": "observed_relabel_count",
    "expected_ground_truth": "observed_ground_truth_count",
}
EVIDENCE = (
    "final_test (historical reused holdout: the V3 / V4 test images, first read by V5 in P5); "
    "one locked run, nothing tuned on it"
)


def _log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), f"[p5] {message}", flush=True)


def _json_equal(values, path: Path) -> bool:
    """Equality after a JSON round trip (tuples vs lists), as the locked file was written."""
    return json.loads(json.dumps(values)) == json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


# --- 0. lock verification ---


def verify_locked_artifacts() -> dict:
    """Every hash of the final protocol must match the files on disk; raises otherwise."""
    models = resolve_path("models")
    configs = _project_root() / "configs"
    protocol_path = models / "v5" / "final" / "final_protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    expected = {}
    for key, value in protocol["checkpoints"]["locked_checkpoints"].items():
        expected[models / key] = value
    for key, value in protocol["checkpoints"]["retained_not_in_protocol"]["files"].items():
        expected[models / key] = value
    for key, value in protocol["severity_artifact_sha256"].items():
        expected[models / key] = value
    for key, value in protocol["provenance"]["configuration_sha256"].items():
        expected[configs / key] = value
    pipeline = protocol["scoring_pipeline"]
    for key in ("locked_protocol", "acceptance_protocol"):
        expected[models / "v5" / pipeline[key]] = pipeline[f"{key}_sha256"]
    mismatches = [
        str(path)
        for path, value in expected.items()
        if not path.is_file() or _sha256(path) != value
    ]
    if mismatches:
        raise RuntimeError(f"locked artifacts changed since the S5 lock: {mismatches}")
    amendments = configs / "v5" / "p5_amendments.yaml"
    amendment_values = load_configuration("v5/p5_amendments")
    source_mismatches = []
    for entry in amendment_values["amendments"].values():
        files = dict(entry.get("files", {}))
        if "file" in entry:
            files[entry["file"]] = entry["sha256"]
        for relative, value in files.items():
            if _sha256(_project_root() / relative) != value:
                source_mismatches.append(relative)
    if source_mismatches:
        raise RuntimeError(f"amendment source files changed: {source_mismatches}")
    return {
        "verified_files": len(expected),
        "mismatches": [],
        "final_protocol_sha256": _sha256(protocol_path),
        "p5_evaluation_sha256": _sha256(configs / "v5" / "p5_evaluation.yaml"),
        "p5_amendments_sha256": _sha256(amendments),
        "amendment_source_files_verified": True,
    }


@contextmanager
def _no_access() -> Iterator[None]:
    yield


# --- 1. scoring (locked heads, no refit) ---


def scores_directory() -> Path:
    return resolve_path("data") / "derived" / "v5" / "p5" / FINAL_TEST


def score_final_test(locked: dict, device: str) -> Path:
    """A / B1 raw scores, the P2 count baseline (saved model, not refit) and B2, written once
    (atomic per file); a complete directory is reused (resume)."""
    import joblib

    from alce.object_errors.head_scoring import image_scores, score_object_heads, score_region_head

    directory = scores_directory()
    marker = directory / "score_run.json"
    if marker.is_file():
        _log("final_test scores found, reused")
        return directory
    directory.mkdir(parents=True, exist_ok=True)
    settings = {"selected_heads": locked["selected_heads"]}
    prelabels, candidates = score_object_heads(FINAL_TEST, settings)
    for name, frame in (("prelabel_scores", prelabels), ("candidate_scores", candidates)):
        temporary = directory / f"{name}.tmp"
        frame.to_parquet(temporary, index=False)
        temporary.replace(directory / f"{name}.parquet")
    count_path = resolve_path("models") / "v5" / "p4" / "count_baseline_lightgbm.joblib"
    images = image_scores(FINAL_TEST, joblib.load(count_path))
    images.to_parquet(directory / "image_scores.tmp", index=False)
    (directory / "image_scores.tmp").replace(directory / "image_scores.parquet")
    _log("A / B1 / count baseline scored")
    region = score_region_head(FINAL_TEST, settings, device)
    np.savez_compressed(directory / "region_scores.npz", **region)
    _log("B2 scored")
    write_json(
        {
            "prelabels": len(prelabels),
            "candidates": len(candidates),
            "images": len(region["image_id"]),
            "git_commit": git_commit(),
            "selected_heads": locked["selected_heads"],
            "count_baseline_sha256": _sha256(count_path),
        },
        marker,
    )
    return directory


# --- 2. group table ---


def _pick(frame: pd.DataFrame, routes, quantity: str) -> np.ndarray:
    return policy.picked(frame, np.asarray(routes), quantity)


def _prefixed(per_image: pd.DataFrame, prefix: str) -> pd.DataFrame:
    columns = [c for c in per_image.columns if c.startswith(prefix)]
    return per_image[columns].rename(columns=lambda c: c[len(prefix) :])


def group_table(
    per_image: pd.DataFrame,
    effort: pd.DataFrame,
    masks: dict,
    groups: np.ndarray,
    stats: Statistics,
    decisions: dict,
    cut_points: dict,
) -> dict:
    """The team-lead per-group report: counts, true / predicted effort and correction cost,
    AI-assisted vs manual workload, estimated and realized saving, residual risk, J, routes.
    Correction Cost = seconds of the correction actions only; Annotation Workload = search +
    verification + correction of the chosen workflow (simulated seconds)."""
    from alce.object_errors.effort_score import level_metrics
    from alce.object_errors.retake_diagnostics import classify_levels

    realized = _prefixed(per_image, "realized__")
    predicted = _prefixed(per_image, "predicted__")
    route = per_image["route__cost_sensitive"].to_numpy()
    oracle = per_image["route__oracle"].to_numpy()
    quick = np.full(len(route), "quick_review")
    values = {
        "realized_ai_assisted_workload": _pick(realized, route, "annotation_workload"),
        "realized_manual_workload": realized["manual__annotation_workload"].to_numpy(float),
        "estimated_ai_assisted_workload": _pick(predicted, route, "annotation_workload"),
        "estimated_manual_workload": predicted["manual__annotation_workload"].to_numpy(float),
        "realized_always_quick_review_workload": realized[
            "quick_review__annotation_workload"
        ].to_numpy(float),
        "realized_residual_errors": _pick(realized, route, "residual_errors"),
        "realized_residual_critical_errors": _pick(realized, route, "residual_critical_errors"),
        "realized_quick_review_residual_errors": _pick(realized, quick, "residual_errors"),
        "realized_decision_objective": _pick(realized, route, "decision_objective"),
        "realized_quick_review_decision_objective": _pick(realized, quick, "decision_objective"),
        "realized_oracle_decision_objective": _pick(realized, oracle, "decision_objective"),
    }
    observed_level = classify_levels(effort["observed_effort_score"], 0.2, 0.6)
    report = {
        "definitions": {
            "correction_cost": "seconds of the correction actions (create / delete / resize / "
            "relabel), true = GT operations, predicted = expected operations",
            "ai_assisted_workload": "annotation workload of the workflow chosen by the "
            "cost-sensitive policy (search + verification + correction)",
            "manual_workload": "annotation workload of Manual Annotation (draw everything)",
            "saving": "manual workload - AI-assisted workload; estimated = predicted frames, "
            "realized = GT frames; saving rate = total saving / total manual workload",
            "residual_risk": "errors left after the chosen workflow (and critical-class ones)",
            "decision_objective_j": "annotation workload + lambda x residual cost (lambda 2)",
            "units": "simulated seconds of the workflow model, not measured annotation time",
        },
        "groups": {},
    }
    for name, mask in masks.items():
        if not mask.any():
            report["groups"][name] = {"images": 0}
            continue
        group_ids = groups[mask]
        entry = {
            "images": int(mask.sum()),
            "ground_truth_object_count_mean": _round(
                per_image["observed__ground_truth_count"].to_numpy(float)[mask].mean()
            ),
            "prelabel_count_mean": _round(per_image["prelabel_count"].to_numpy(float)[mask].mean()),
            "effort_score": stats.estimate(
                group_ids,
                effort["predicted_effort_score"].to_numpy()[mask],
                effort["observed_effort_score"].to_numpy()[mask],
            ),
            "correction_cost": stats.estimate(
                group_ids,
                per_image["predicted_correction_cost"].to_numpy(float)[mask],
                per_image["realized__correction_cost"].to_numpy(float)[mask],
            ),
        }
        for key, array in values.items():
            entry[f"{key}_mean"] = _round(float(np.mean(array[mask])))
        for kind in ("estimated", "realized"):
            manual = values[f"{kind}_manual_workload"][mask]
            assisted = values[f"{kind}_ai_assisted_workload"][mask]
            entry[f"{kind}_saving_mean"] = _round(float(np.mean(manual - assisted)))
            entry[f"{kind}_saving_rate"] = _round(
                float((manual - assisted).sum() / manual.sum()) if manual.sum() > 0 else None
            )
        entry["realized_saving_ci95"] = stats.difference(
            group_ids,
            values["realized_manual_workload"][mask],
            values["realized_ai_assisted_workload"][mask],
        )["ci95"]
        entry["realized_j_cost_sensitive_minus_quick_review"] = stats.difference(
            group_ids,
            values["realized_decision_objective"][mask],
            values["realized_quick_review_decision_objective"][mask],
        )
        entry["route_share"] = {
            workflow: _round(float(np.mean(route[mask] == workflow))) for workflow in WORKFLOWS
        }
        decision = np.vectorize(decisions.get)(route[mask])
        entry["decision_share"] = {
            label: _round(float(np.mean(decision == label)))
            for label in ("quick_review", "correction", "manual_annotation")
        }
        entry["effort_levels"] = {
            name_cut: level_metrics(
                observed_level[mask],
                classify_levels(
                    effort["predicted_effort_score"].to_numpy()[mask],
                    cuts["medium_from"],
                    cuts["high_from"],
                ),
            )
            for name_cut, cuts in cut_points.items()
        }
        report["groups"][name] = entry
    return report


# --- 3. controlled corruption on final_test ---


def corruption_report(locked, calibrator, settings, parameters, per_image, device, split):
    """The P4.1 generator on 600 final_test images (seeded P4.1 rule): effort score and the
    response of every error component, with the G-fixed (numerator-only) score."""
    from alce.object_errors.corruption_experiment import (
        PREDICTION_FIELDS,
        build_variants,
        development_sample,
        expectation_frame,
        observed_targets,
        synthetic_tests,
    )
    from alce.object_errors.effort_score import correction_ratio, effort_score
    from alce.object_errors.followup_analysis import followup_settings
    from alce.object_errors.limit_analyses import _responses
    from alce.object_errors.object_targets import ErrorSupervisionParameters
    from alce.object_errors.severity import (
        RelabelConfusion,
        SeverityPriors,
        SeveritySettings,
        predicted_quality_parts,
    )
    from alce.object_errors.weak_detector import calibrated_scores

    followup = followup_settings()
    threshold = float(load_configuration("detector")["predict"]["prelabel_confidence_threshold"])
    minimum_iou = ErrorSupervisionParameters.from_configuration().matching_minimum_iou
    summary = load_supervision_tables(split)["image_summary"]
    corruption = followup["controlled_corruption"]
    image_ids = development_sample(
        summary, int(corruption["development_images"]), int(followup["seed"])
    )
    predictions, variants, variant_sizes, truth_by_image = build_variants(
        image_ids, followup, threshold, minimum_iou, split=split
    )
    _log(f"corruption: {len(image_ids)} images, {len(variants)} variants")
    observed = observed_targets(predictions, variants, truth_by_image, parameters)
    holder = SimpleNamespace(device=device, locked_calibrator=calibrator, aggregation=settings)
    calibrated = calibrated_scores(holder, predictions[PREDICTION_FIELDS], variant_sizes, locked)
    counts = engine.missing_count_split(calibrated, locked["missing_count_source"])
    targets = load_configuration("v5/targets")
    tolerance = float(targets["localization"]["severity_tolerance_iou"])
    minimum = float(targets["localization"]["severity_minimum_iou"])
    expectations = engine.image_expectations(
        calibrated,
        counts,
        parameters,
        float(targets["quality_score"]["false_positive_weight"]),
        tolerance,
        minimum,
    )
    frame = observed.join(expectation_frame(expectations, parameters))
    for column in ("expected_duplicate", "expected_resize", "expected_relabel"):
        frame[column] = expectations[column].reindex(frame.index).to_numpy()
    data = variants.set_index("variant_id").join(frame)
    natural_g = data[data["operation"] == "natural"].set_index("image_id")["expected_ground_truth"]
    data["predicted_effort_score_fixed_count"] = effort_score(
        correction_ratio(
            data["predicted_correction_cost"],
            natural_g.reindex(data["image_id"]).to_numpy(),
            parameters.create,
        )
    )
    severity_settings = SeveritySettings.from_configuration()
    train_tables = load_supervision_tables("estimator_train")
    ground_truth = _read_ground_truth()
    train_truth = ground_truth[
        ground_truth["image_id"].isin(set(train_tables["image_summary"]["image_id"]))
    ]
    priors = SeverityPriors.fit(
        train_tables, train_truth, severity_settings, targets["size_buckets"]
    )
    confusion = RelabelConfusion.from_configuration(train_tables["prelabel_errors"])
    for name, extra in (("assigned_class", None), ("expected_true_class", confusion)):
        parts = predicted_quality_parts(
            calibrated, counts, priors, severity_settings, tolerance, minimum, extra
        ).reindex(data.index)
        objects = parts["weighted_objects"].to_numpy(float)
        errors = parts["weighted_errors"].to_numpy(float)
        data[f"predicted_{name}_numerator"] = errors
        data[f"predicted_{name}_denominator"] = objects
        data[f"predicted_{name}_error"] = np.where(
            objects > 0, errors / np.where(objects > 0, objects, 1.0), 0.0
        )
    data = data.reset_index()
    natural_rows = data[data["operation"] == "natural"].set_index("image_id")
    reference = per_image.set_index("image_id")
    parity = float(
        np.abs(
            natural_rows["predicted_normalized_error"].to_numpy()
            - reference.loc[natural_rows.index, "predicted_normalized_error"].to_numpy()
        ).max()
    )
    component_columns = [
        *COMPONENT_COLUMNS,
        *COMPONENT_COLUMNS.values(),
        "predicted_effort_score",
        "predicted_effort_score_fixed_count",
        "observed_effort_score",
        *[
            f"predicted_{name}_{part}"
            for name in ("assigned_class", "expected_true_class")
            for part in ("numerator", "denominator", "error")
        ],
    ]
    synthetic = synthetic_tests(frame, variants)
    return {
        "data": data,
        "synthetic": synthetic,
        "responses": _responses(data, component_columns),
        "parity_natural_variants_vs_final_test_prediction_max_abs": _round(parity),
        "rule_marked_boxes": calibrated.get("rule_marked_boxes"),
        "images": len(image_ids),
        "variants": len(variants),
        "unchanged_variants": int(
            ((variants["operation"] != "natural") & (variants["applied_count"] == 0)).sum()
        ),
        "severity_artifacts": {"priors": priors.to_dict(), "confusion": confusion.to_dict()},
    }


# --- 4. P6 export and demo cases ---


def export_for_p6(output: Path, per_image, effort, calibrated, result, decisions, cut_points):
    frame = per_image.set_index("image_id").join(effort)
    route = frame["route__cost_sensitive"]
    frame["decision"] = route.map(decisions)
    frame["correction_sub_mode"] = route.map(
        {"targeted_model": "targeted", "full_review": "full_review"}
    )
    for name, cuts in cut_points.items():
        frame[f"predicted_effort_level_{name}"] = np.where(
            frame["predicted_effort_score"] >= cuts["high_from"],
            "high",
            np.where(frame["predicted_effort_score"] >= cuts["medium_from"], "medium", "low"),
        )
    realized = _prefixed(frame, "realized__")
    predicted = _prefixed(frame, "predicted__")
    chosen = route.to_numpy()
    for kind, source in (("realized", realized), ("estimated", predicted)):
        manual = source["manual__annotation_workload"].to_numpy(float)
        assisted = _pick(source, chosen, "annotation_workload")
        frame[f"{kind}_ai_assisted_workload"] = assisted
        frame[f"{kind}_saving"] = manual - assisted
        frame[f"{kind}_saving_rate"] = np.where(manual > 0, (manual - assisted) / manual, np.nan)
    frame["realized_residual_errors_chosen"] = _pick(realized, chosen, "residual_errors")
    frame["realized_residual_critical_errors_chosen"] = _pick(
        realized, chosen, "residual_critical_errors"
    )
    frame["predicted_residual_errors_chosen"] = _pick(predicted, chosen, "residual_errors")
    frame.reset_index().to_parquet(output / "per_image_final_test.parquet", index=False)
    boxes = calibrated["prelabels"].copy()
    boxes.to_parquet(output / "boxes_final_test.parquet", index=False)
    for name in ("kept_regions", "merged", "unlocated"):
        value = result.get(name)
        if isinstance(value, pd.DataFrame):
            value.to_parquet(output / f"missing_{name}_final_test.parquet", index=False)
    return frame


def demo_cases(frame: pd.DataFrame, masks: dict, rules: dict) -> dict:
    """Representative cases by the declared rules (amendment additional_reporting)."""
    count = int(rules["per_group_cases"])
    error = (frame["predicted_effort_score"] - frame["observed_effort_score"]).abs()
    columns = [
        "observed_effort_score",
        "predicted_effort_score",
        "decision",
        "route__cost_sensitive",
        "route__oracle",
        "observed__ground_truth_count",
        "prelabel_count",
        "realized__correction_cost",
        "predicted_correction_cost",
    ]
    cases = {"rules": rules, "groups": {}}
    for name in ("natural_good", "natural_bad", "dense_good", "sparse_bad", "dense_bad"):
        cases["groups"][name] = _cases_of(frame, masks[name], error, count, columns)
    cases["groups"]["empty_predictions"] = _cases_of(
        frame, masks["empty_predictions"], error, count, columns
    )
    realized = _prefixed(frame, "realized__")
    regret = _pick(realized, frame["route__cost_sensitive"], "decision_objective") - _pick(
        realized, frame["route__oracle"], "decision_objective"
    )
    regret = pd.Series(regret, index=frame.index)
    top = regret.sort_values(ascending=False, kind="mergesort").head(2).index
    cases["largest_route_regret"] = [
        {"image_id": i, "regret_seconds": _round(float(regret[i])), **_row(frame, i, columns)}
        for i in top
    ]
    cases["note"] = (
        "Illustrations chosen by fixed rules; the evaluation is the full-set report, not these "
        "cases."
    )
    return cases


def _row(frame, image_id, columns) -> dict:
    values = frame.loc[image_id, columns].items()
    return {
        column: _round(float(value)) if isinstance(value, int | float | np.number) else value
        for column, value in values
    }


def _cases_of(frame, mask, error, count, columns) -> dict:
    ids = frame.index[mask]
    if len(ids) == 0:
        return {"success": [], "failure": []}
    order = error.loc[ids].sort_index().sort_values(kind="mergesort")
    success = list(order.index[:count])
    failure = list(order.index[::-1][:count])
    return {
        "success": [{"image_id": i, **_row(frame, i, columns)} for i in success],
        "failure": [{"image_id": i, **_row(frame, i, columns)} for i in failure],
    }


# --- run ---


def run_final_evaluation(
    device: str = "cuda",
    run_weak_detector_test: bool = True,
    rehearsal: bool = False,
    resume: bool = False,
) -> dict:
    """The locked P5 run on final_test. `resume` reuses the checkpoint written after the
    corruption stage (same code and inputs; for a crash in the later stages). `rehearsal` runs
    the identical code on estimator_val (scores, membership and V4 table of P4) into
    experiments/v5/p5_rehearsal, to check the code path and its parity with the S5 lock
    before final_test is opened once."""
    from alce.object_errors.corruption_experiment import acceptance_verdicts, natural_tests
    from alce.object_errors.followup_analysis import (
        FollowupData,
        effort_score_report,
        quality_constrained_report,
    )
    from alce.object_errors.head_scoring import load_scores
    from alce.object_errors.protocol_lock import acceptance_table

    started = time.time()
    split = "estimator_val" if rehearsal else FINAL_TEST
    changes = working_tree_changes()
    if changes and not rehearsal:
        raise RuntimeError(f"P5 needs a clean src/configs tree (provenance): {changes}")
    verification = verify_locked_artifacts()
    _log(f"locked artifacts verified ({verification['verified_files']} files)")
    models = resolve_path("models")
    protocol = json.loads((models / "v5" / "final" / "final_protocol.json").read_text("utf-8"))
    locked = json.loads((models / "v5" / "final" / "locked_protocol.json").read_text("utf-8"))
    evaluation = load_configuration("v5/p5_evaluation")
    amendments = load_configuration("v5/p5_amendments")["amendments"]
    settings = aggregation_settings()
    workflow_values = load_configuration("v5/workflow")
    parameters = WorkflowParameters.from_configuration(None, workflow_values)
    p1 = p1_protocol(workflow_values["version"])
    if asdict(p1["efforts"]) != locked["constant_workflow_efforts_p1"]:
        raise RuntimeError("constant workflow efforts differ from the locked protocol")
    stats = Statistics(int(settings["bootstrap"]["resamples"]), int(settings["bootstrap"]["seed"]))
    buckets = load_configuration("v5/targets")["size_buckets"]
    manifest = _read_manifest()
    sizes = manifest[["image_id", "width", "height"]]
    ground_truth = _read_ground_truth()
    decisions = protocol["architecture"]["decision_outputs"]
    cut_points = protocol["architecture"]["effort_levels"]
    side = int(locked["region_side_cells"])
    glance = float(locked["targeted_glance_seconds"])
    verify = float(locked["targeted_verify_seconds"])
    source = locked["missing_count_source"]
    quality_main = float(locked["quality_level_main"])
    best_constant = locked["best_constant_policy_p1"]
    output = v5_experiment_path("p5_rehearsal" if rehearsal else OUTPUT_NAME)
    output.mkdir(parents=True, exist_ok=True)
    calibrator = HeadCalibration.from_dict(locked["calibration_maps"])
    if rehearsal:
        membership = pd.read_parquet(
            _project_root() / settings["evaluation"]["challenge_membership"]
        )
        v4_table = pd.read_parquet(_project_root() / settings["evaluation"]["v4_predictions"])
    else:
        membership = pd.read_parquet(
            _project_root() / amendments["challenge_membership_source"]["file"]
        )
        v4_table = pd.read_parquet(_project_root() / "experiments/v4/p6/final_predictions.parquet")
        v4_targets = pd.read_parquet(
            _project_root() / "experiments/v4/p6/evaluation_targets.parquet"
        )
        v4_table = v4_table.join(v4_targets[["T2"]])
    access = (
        _no_access()
        if rehearsal
        else final_test_access("P5 locked final evaluation (team-lead approval 2026-12-12)")
    )

    def _main_stage() -> dict:
        with access:
            directory = None if rehearsal else score_final_test(locked, device)
            tables = load_supervision_tables(split)
            scores = load_scores(split, directory)
            locked["region_grid"] = list(scores["region"]["probabilities"].shape[1:])
            calibrated = apply_box_rules(calibrator.apply(scores), settings)
            context = make_context(
                split, calibrated, tables, sizes, ground_truth, buckets, parameters
            )
            groups_series = context.summary.set_index("image_id")["group_id"]
            results = {
                name: run_configuration(
                    context, settings, parameters, p1, side, glance, verify, name, True
                )
                for name in settings["missing_count"]["sources"]
            }
            _log("configurations done")
            result = results[source]
            image_ids = result["predicted"].index
            groups = groups_series.reindex(image_ids).to_numpy()
            report = {
                "version": "v5-p5-final-evaluation-1",
                "git_commit": git_commit(),
                "working_tree_clean": True,
                "split": split,
                "rehearsal": rehearsal,
                "final_test_nature": evaluation["final_test"]["nature"],
                "lock_verification": verification,
                "locked_settings_used": {
                    "region_side_cells": side,
                    "targeted_glance_seconds": glance,
                    "targeted_verify_seconds": verify,
                    "missing_count_source": source,
                    "quality_level_main": quality_main,
                    "best_constant_policy_p1": best_constant,
                    "effort_cut_points": cut_points,
                    "penalty_factor": parameters.penalty_factor,
                    "cost_profile": parameters.profile_name,
                    "severity_weighting": protocol["architecture"]["severity_weighting"]["method"],
                },
                "images": len(image_ids),
                "rule_marked_boxes": calibrated.get("rule_marked_boxes"),
            }
            region_targets = tables["missing_objects"][
                tables["missing_objects"]["is_region_estimator_target"].astype(bool)
            ]
            report["calibration"] = calibration_report(
                calibrated,
                cell_target_counts(
                    np.asarray(calibrated["region"]["image_id"]),
                    sizes,
                    region_targets,
                    calibrated["region"]["probabilities"].shape[1:],
                ),
                int(settings["calibration_halves"]["bins"]),
            )
            report["missing_count_sources_ablation"], _ = compare_count_sources(
                results, context, groups_series, stats, settings
            )
            report["missing_count_sources_ablation"]["note"] = (
                f"locked source used: {source}; this comparison does not select anything"
            )
            report["area_budget_recall"] = area_budget_report(
                context, calibrated, scores, result, groups, stats, settings, sizes
            )
            report["estimation"] = estimation_report(context, result, groups, stats)
            report["decision"], per_image_policies = decision_report(
                context, result, groups, stats, settings, quality_main, best_constant
            )
            _log("estimation / decision done")
            report["lambda_sweep"] = lambda_sweep(
                context,
                settings,
                parameters,
                p1,
                side,
                glance,
                verify,
                source,
                workflow_values["penalty_factor_grid"],
            )
            report["equal_residual_risk"] = equal_risk_report(
                context, result, settings, parameters, p1, workflow_values, quality_main
            )
            v4 = v4_comparison(
                context, result, groups_series, stats, settings, per_image_policies, v4_table
            )
            report["v4_comparison_same_images_same_definitions"] = v4["report"]
            report["v4_historical_p6_metrics_not_compared"] = (
                "experiments/v4/p6/final_metrics.json (V4 targets T2 / V4 cost model; not "
                "comparable with V5 metrics, see the direct comparison above)"
            )
            report["challenge_groups"] = challenge_report(
                context,
                result,
                groups_series,
                stats,
                settings,
                v4["frame"],
                membership,
                evaluation["analyses"]["challenge_groups"] + ["empty_predictions"],
            )
            report["flags"] = flag_summary(result)
            per_image = per_image_frame(context, result, per_image_policies, v4["frame"])
            _log("baselines / challenge done")

            # ablation: without the Duplicate Rule (same locked settings)
            plain = calibrator.apply(scores)
            context_plain = make_context(
                split, plain, tables, sizes, ground_truth, buckets, parameters
            )
            result_plain = run_configuration(
                context_plain, settings, parameters, p1, side, glance, verify, source
            )
            routes_plain = policy.route_cost_sensitive(result_plain["predicted"], WORKFLOWS)
            routes_rule = policy.route_cost_sensitive(result["predicted"], WORKFLOWS)
            objective_plain = policy.picked(
                result_plain["realized"], routes_plain, "decision_objective"
            )
            objective_rule = policy.picked(result["realized"], routes_rule, "decision_objective")
            report["duplicate_rule_ablation"] = {
                "marked_boxes": calibrated.get("rule_marked_boxes"),
                "images_with_marked_boxes": int(
                    (
                        result["expectations"]["expected_duplicate"]
                        - result_plain["expectations"]["expected_duplicate"].reindex(image_ids)
                    )
                    .abs()
                    .gt(1e-12)
                    .sum()
                ),
                "j_with_rule_minus_without": stats.difference(
                    groups, objective_rule, objective_plain
                ),
                "expected_duplicate_with_rule": stats.estimate(
                    groups,
                    result["expectations"]["expected_duplicate"].to_numpy(),
                    context.summary.set_index("image_id")
                    .loc[image_ids, "duplicate_count"]
                    .to_numpy(float),
                ),
                "expected_duplicate_without_rule": stats.estimate(
                    groups,
                    result_plain["expectations"]["expected_duplicate"]
                    .reindex(image_ids)
                    .to_numpy(),
                    context.summary.set_index("image_id")
                    .loc[image_ids, "duplicate_count"]
                    .to_numpy(float),
                ),
            }
            _log("rule ablation done")

            # effort score, levels, quality-constrained
            data = FollowupData(
                per_image=per_image.set_index("image_id"),
                tables=tables,
                membership=membership,
                locked=locked,
            )
            report["effort_score"], effort = effort_score_report(data)
            report["quality_constrained"] = quality_constrained_report(data)
            masks = {"overall": data.mask("overall")}
            masks.update({name: data.mask(name) for name in GROUPS})
            report["group_table"] = group_table(
                per_image.set_index("image_id"),
                effort,
                masks,
                data.groups,
                stats,
                decisions,
                cut_points,
            )
            good = data.mask(data.settings["acceptance_tests"]["good_bad_groups"]["good"])
            low_share = {}
            for name, cuts in cut_points.items():
                score = effort["predicted_effort_score"].to_numpy()[good]
                low = score < cuts["medium_from"]
                observed_low = effort["observed_effort_score"].to_numpy()[good] < 0.2
                low_share[name] = {
                    "good_images": int(good.sum()),
                    "predicted_low_share": _round(float(low.mean())),
                    "predicted_low_share_of_gt_low_good_images": _round(
                        float(low[observed_low].mean()) if observed_low.any() else None
                    ),
                }
            report["good_images_predicted_low"] = low_share

            # severity quality score (both weightings) on natural errors
            report["severity_quality_score"] = severity_natural_report(
                calibrated, tables, ground_truth, per_image, data, stats, locked
            )
            _log("effort / quality / severity done")

            corruption = corruption_report(
                locked, calibrator, settings, parameters, per_image, device, split
            )
            corruption["data"].to_parquet(output / "corruption_final_test_variants.parquet")
            natural = natural_tests(
                effort,
                per_image.set_index("image_id"),
                data.settings,
                settings,
                membership,
            )
            report["controlled_corruption"] = {
                "images": corruption["images"],
                "variants": corruption["variants"],
                "unchanged_variants": corruption["unchanged_variants"],
                "rule_marked_boxes": corruption["rule_marked_boxes"],
                "parity_natural_variants_vs_final_test_prediction_max_abs": corruption[
                    "parity_natural_variants_vs_final_test_prediction_max_abs"
                ],
                "effort_score": corruption["synthetic"],
                "component_responses": corruption["responses"],
                "note": (
                    "Effort-score changes can come from the denominator G-hat alone; the component "
                    "responses (E[ADD], E[DELETE], E[DUPLICATE], E[RESIZE], E[RELABEL] against the "
                    "observed counts) and the G-fixed score show what is actually recognised."
                ),
            }
            severity_priors_match = _json_equal(
                corruption["severity_artifacts"]["priors"],
                models / "v5" / "final" / "severity_priors.json",
            ) and _json_equal(
                corruption["severity_artifacts"]["confusion"],
                models / "v5" / "final" / "severity_relabel_confusion.json",
            )
            report["severity_artifacts_refit_equal_locked"] = bool(severity_priors_match)
            _log("corruption done")
        return {
            "report": report,
            "natural": natural,
            "corruption": corruption,
            "data": data,
            "per_image": per_image,
            "tables": tables,
            "scores": scores,
            "effort": effort,
            "calibrated": calibrated,
            "result": result,
            "masks": masks,
            "low_share": low_share,
        }

    checkpoint = output / "checkpoint_after_corruption.joblib"
    if resume and checkpoint.is_file():
        state = joblib.load(checkpoint)
        _log("resumed from the checkpoint after the corruption stage")
    else:
        state = _main_stage()
        temporary = checkpoint.with_suffix(".tmp")
        joblib.dump(state, temporary)
        temporary.replace(checkpoint)
    report, natural, corruption, data = (
        state["report"],
        state["natural"],
        state["corruption"],
        state["data"],
    )
    per_image, tables, scores, effort = (
        state["per_image"],
        state["tables"],
        state["scores"],
        state["effort"],
    )
    calibrated, result, masks, low_share = (
        state["calibrated"],
        state["result"],
        state["masks"],
        state["low_share"],
    )
    weak = None
    if run_weak_detector_test:
        with (
            _no_access()
            if rehearsal
            else final_test_access("P5 weak-detector test (team-lead approval 2026-12-12)")
        ):
            weak = weak_detector_report(
                device, manifest, per_image, tables, output, split, scores, rehearsal
            )
        report["weak_detector"] = weak
        _log("weak detector done")

    corruption_like = {
        "natural_errors": natural,
        "synthetic_errors": corruption["synthetic"],
        "acceptance": acceptance_verdicts(
            natural,
            corruption["synthetic"],
            data.settings["acceptance_tests"]["proposed_thresholds"],
        ),
    }
    severity_like = {
        "decision": {
            "protocol_weighting": protocol["architecture"]["severity_weighting"]["method"]
        },
        "corruption": {"responses": corruption["responses"]},
    }
    report["natural_errors_acceptance_inputs"] = natural
    report["acceptance_final_test"] = acceptance_table(
        evaluation["acceptance"],
        corruption_like,
        {"good_images_predicted_low": low_share},
        severity_like,
        weak,
        EVIDENCE,
    )
    report["acceptance_development_reference"] = {
        name: row["status"] for name, row in protocol["acceptance_development"]["criteria"].items()
    }
    frame = export_for_p6(output, per_image, effort, calibrated, result, decisions, cut_points)
    report["demo_cases"] = demo_cases(
        frame, masks, amendments["additional_reporting"]["demo_case_rules"]
    )
    write_json(report["demo_cases"], output / "demo_cases.json")
    report["seconds"] = round(time.time() - started, 1)
    report["note"] = (
        "One locked run on final_test (historical reused holdout). Nothing tuned on it. Costs are "
        "simulated seconds of the workflow model, not measured annotation time."
    )
    write_json(report, output / "final_evaluation_report.json")
    return report


def severity_natural_report(calibrated, tables, ground_truth, per_image, data, stats, locked):
    from alce.object_errors.severity import (
        RelabelConfusion,
        SeverityPriors,
        SeveritySettings,
        observed_quality,
        predicted_quality_parts,
    )

    targets = load_configuration("v5/targets")
    settings = SeveritySettings.from_configuration()
    train_tables = load_supervision_tables("estimator_train")
    train_truth = ground_truth[
        ground_truth["image_id"].isin(set(train_tables["image_summary"]["image_id"]))
    ]
    priors = SeverityPriors.fit(train_tables, train_truth, settings, targets["size_buckets"])
    confusion = RelabelConfusion.from_configuration(train_tables["prelabel_errors"])
    tolerance = float(targets["localization"]["severity_tolerance_iou"])
    minimum = float(targets["localization"]["severity_minimum_iou"])
    counts = engine.missing_count_split(calibrated, locked["missing_count_source"])
    index = data.per_image.index
    truth = ground_truth[ground_truth["image_id"].isin(set(index))]
    observed = observed_quality(
        tables["prelabel_errors"],
        tables["missing_objects"],
        truth,
        index,
        settings,
        targets["size_buckets"],
    )
    observed_score = observed["severity_quality_score"].to_numpy()
    report = {}
    scores = {}
    for name, extra in (("assigned_class", None), ("expected_true_class", confusion)):
        parts = predicted_quality_parts(
            calibrated, counts, priors, settings, tolerance, minimum, extra
        ).loc[index]
        scores[name] = parts["severity_quality_score"].to_numpy()
        report[name] = {
            "severity_quality_score": stats.estimate(data.groups, scores[name], observed_score),
            "groups_bias": {
                group: _round(float((scores[name] - observed_score)[data.mask(group)].mean()))
                for group in GROUPS
                if data.mask(group).any()
            },
        }
    report["mae_difference_expected_true_minus_assigned"] = stats.difference(
        data.groups,
        np.abs(scores["expected_true_class"] - observed_score),
        np.abs(scores["assigned_class"] - observed_score),
    )
    report["protocol_weighting"] = "assigned_class (expected_true_class = ablation)"
    return report


def weak_detector_report(
    device, manifest, per_image, tables, output, split, scores, rehearsal=False
) -> dict:
    """S3 design on 500 images of the split (amendment: sorted ids, default_rng(42)). In the
    rehearsal only locally stored estimator_val images are eligible (final_test is all local)."""
    from alce.object_errors.commands import local_image_path
    from alce.object_errors.weak_detector import run_weak_detector

    rows = manifest[manifest["split"] == split].sort_values("image_id").reset_index(drop=True)
    if rehearsal:
        local = rows["path"].map(lambda path: local_image_path(path).is_file())
        rows = rows[local].reset_index(drop=True)
    chosen = np.sort(np.random.default_rng(42).choice(len(rows), size=500, replace=False))
    images = rows.iloc[chosen][["image_id", "path", "split", "group_id"]].reset_index(drop=True)
    grid = list(scores["region"]["probabilities"].shape[1:])
    return run_weak_detector(
        device,
        split=split,
        images=images,
        region_grid=grid,
        reference=per_image,
        stored_summary=tables["image_summary"],
        output=output / "weak_detector",
        cache_name=f"predictions_pretrained_{split}_p5_sample.parquet",
        protocol_note=(
            "500 final_test images (seeded sample declared in configs/v5/p5_amendments.yaml), "
            "two detectors, locked V5 pipeline with the Duplicate Rule; GT for detector "
            "quality and true targets only. Simulated seconds."
        ),
    )
