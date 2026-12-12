"""P4.2 S3: Weak Detector Test (configs/v5/weak_detector.yaml).

The same images are pre-labelled by the locked fine-tuned YOLO26s and by the original COCO
yolo26s.pt (class names mapped to BDD). Both prediction sets go through the locked pipeline
unchanged (P3 heads, cal-A maps, cal-B technical settings, Duplicate Rule, cost-sensitive policy).
GT is used only to measure detector quality and the true targets. Reported per detector and as
paired differences (pretrained - fine-tuned) with group-bootstrap CIs on the same images.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from alce.configuration import load_configuration, resolve_path
from alce.object_errors import decision_policy as policy
from alce.object_errors.aggregation_experiment import (
    VALIDATION,
    WORKFLOWS,
    _round,
    make_context,
    p1_protocol,
    run_configuration,
)
from alce.object_errors.box_rules import apply_box_rules
from alce.object_errors.commands import (
    git_commit,
    load_supervision_tables,
    local_image_path,
    pilot_images,
    v5_experiment_path,
    write_json,
)
from alce.object_errors.effort_score import correction_ratio, effort_score
from alce.object_errors.retake_alignment import BOX, CONTEXT, Context, _log

PREDICTION_FIELDS = ["image_id", "pred_id", "x1", "y1", "x2", "y2", "class_id", "confidence"]
COUNTS = {
    "prelabel": "prelabel_count",
    "ground_truth": "ground_truth_count",
    "add": "add_count",
    "delete": "delete_count",
    "duplicate": "duplicate_count",
    "resize": "resize_count",
    "relabel": "relabel_count",
}
EXPECTED = {
    "add": "expected_add",
    "delete": "expected_delete",
    "duplicate": "expected_duplicate",
    "resize": "expected_resize",
    "relabel": "expected_relabel",
    "ground_truth": "expected_ground_truth",
}


def weak_detector_settings() -> dict:
    return load_configuration("v5/weak_detector")


def weak_detector_images(settings: dict) -> pd.DataFrame:
    rows = pilot_images()
    rows = rows[rows["split"] == settings["images"]["pilot_part"]].sort_values("image_id")
    if rows["split"].ne(VALIDATION).any():
        raise ValueError("the weak detector test reads estimator_val only")
    missing = [path for path in rows["path"] if not local_image_path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} test images are not stored locally")
    return rows.reset_index(drop=True)


def pretrained_predictions(
    images: pd.DataFrame,
    settings: dict,
    device: str,
    cache_name: str = "predictions_pretrained.parquet",
) -> pd.DataFrame:
    """Original COCO yolo26s.pt predictions mapped to BDD classes (cached, atomic write)."""
    from alce.data.schema import CLASS_ID_BY_NAME
    from alce.detectors.infer import (
        PredictionSettings,
        detector_version_of,
        prediction_rows,
        verify_weight_checksum,
    )

    cache = resolve_path("data") / "derived" / "v5" / "p4_2" / "weak_detector"
    path = cache / cache_name
    if path.is_file():
        return pd.read_parquet(path)
    from ultralytics import YOLO

    weights = resolve_path("pretrained_weights") / settings["pretrained"]["weights_file"]
    verify_weight_checksum(weights, load_configuration("detector")["pretrained_sha256"])
    predict = PredictionSettings.from_configuration()
    model = YOLO(str(weights))
    mapping = {
        coco_id: CLASS_ID_BY_NAME[settings["pretrained"]["coco_to_bdd"][name]]
        for coco_id, name in model.names.items()
        if name in settings["pretrained"]["coco_to_bdd"]
    }
    lookup = np.full(max(model.names) + 1, -1, int)
    for coco_id, bdd_id in mapping.items():
        lookup[coco_id] = bdd_id
    version = "pretrained-" + detector_version_of(weights)
    frames = []
    paths = [local_image_path(p) for p in images["path"]]
    for start in range(0, len(paths), predict.batch_size):
        batch = paths[start : start + predict.batch_size]
        results = model.predict(
            [str(p) for p in batch],
            imgsz=predict.image_size,
            conf=predict.store_confidence_threshold,
            max_det=predict.maximum_detections,
            classes=sorted(mapping),
            device=device,
            verbose=False,
        )
        for image_id, result in zip(
            images["image_id"][start : start + len(batch)], results, strict=True
        ):
            height, width = result.orig_shape
            frames.append(
                prediction_rows(
                    image_id,
                    result.boxes.xyxy.cpu().numpy(),
                    result.boxes.conf.cpu().numpy(),
                    lookup[result.boxes.cls.cpu().numpy().astype(int)],
                    predict.prelabel_confidence_threshold,
                    version,
                    width,
                    height,
                )
            )
    frame = pd.concat(frames, ignore_index=True)
    cache.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)
    return frame


# --- locked pipeline on one prediction set -----------------------------------------------------


def calibrated_scores(context: Context, predictions, sizes, locked) -> dict:
    """Raw locked-head scores of arbitrary predictions, calibrated, with the box rules."""
    from alce.object_errors.corruption_experiment import locked_prelabel_scores
    from alce.object_errors.retake_alignment import variant_raw_scores_with_context

    raw = variant_raw_scores_with_context(
        predictions[PREDICTION_FIELDS], sizes, locked, context.device
    )
    prelabels = locked_prelabel_scores(raw["prelabel_features"], locked).merge(
        raw["prelabel_boxes"][["image_id", "pred_id", *CONTEXT]], on=["image_id", "pred_id"]
    )
    boxes = raw["kept_boxes"]
    candidates = raw["candidates"].merge(
        boxes[boxes["kind"] == "candidate"][["image_id", "pred_id", "confidence", *BOX]],
        on=["image_id", "pred_id"],
        how="left",
        validate="one_to_one",
    )
    calibrated = context.locked_calibrator.apply(
        {
            "prelabels": prelabels,
            "candidates": candidates,
            "images": raw["images"],
            "region": raw["region"],
        }
    )
    return apply_box_rules(calibrated, context.aggregation)


def evaluate_detector(context: Context, name: str, predictions, images, locked) -> dict:
    from alce.object_errors.object_targets import ErrorSupervisionParameters
    from alce.object_errors.supervision_dataset import build_split_error_supervision

    manifest = context.manifest.set_index("image_id").loc[images["image_id"]].reset_index()
    truth = context.ground_truth[context.ground_truth["image_id"].isin(set(images["image_id"]))]
    tables, violations = build_split_error_supervision(
        manifest, predictions, truth, ErrorSupervisionParameters.from_configuration()
    )
    sizes = manifest[["image_id", "width", "height"]]
    calibrated = calibrated_scores(context, predictions, sizes, locked)
    split_context = make_context(
        name,
        calibrated,
        tables,
        context.sizes,
        context.ground_truth,
        context.buckets,
        context.parameters,
    )
    result = run_configuration(
        split_context,
        context.aggregation,
        context.parameters,
        p1_protocol(context.workflow_values["version"]),
        int(locked["region_side_cells"]),
        float(locked["targeted_glance_seconds"]),
        float(locked["targeted_verify_seconds"]),
        locked["missing_count_source"],
    )
    summary = tables["image_summary"].set_index("image_id").loc[result["predicted"].index]
    expectations = result["expectations"].loc[summary.index]
    realized = result["realized"]
    routes = policy.route_cost_sensitive(result["predicted"], WORKFLOWS)
    frame = pd.DataFrame(index=summary.index)
    frame["group_id"] = summary["group_id"]
    frame["observed_effort_score"] = effort_score(
        correction_ratio(
            realized["correction_cost"], summary["ground_truth_count"], context.parameters.create
        )
    )
    frame["predicted_effort_score"] = effort_score(
        correction_ratio(
            expectations["predicted_correction_cost"],
            expectations["expected_ground_truth"],
            context.parameters.create,
        )
    )
    frame["observed_correction_cost"] = realized["correction_cost"].to_numpy(float)
    frame["predicted_correction_cost"] = expectations["predicted_correction_cost"].to_numpy()
    for key, column in COUNTS.items():
        frame[f"observed_{key}"] = summary[column].astype(float)
    for key, column in EXPECTED.items():
        frame[f"predicted_{key}"] = expectations[column].to_numpy()
    frame["correct_matches"] = (summary["matched_count"] - summary["relabel_count"]).astype(float)
    frame["route"] = routes
    for quantity in ("decision_objective", "residual_errors", "residual_critical_errors"):
        frame[f"route_{quantity}"] = policy.picked(realized, routes, quantity)
        frame[f"quick_review_{quantity}"] = realized[f"quick_review__{quantity}"].to_numpy()
    frame["predicted_normalized_error"] = expectations["predicted_normalized_error"].to_numpy()
    return {
        "frame": frame,
        "tables": tables,
        "identity_violations": len(violations),
        "rule_marked_boxes": calibrated.get("rule_marked_boxes"),
    }


def detector_quality(tables: dict, frame: pd.DataFrame) -> dict:
    """Pooled precision / recall / F1 of the pre-labels against GT (class-correct match at the
    supervision matching IoU), class-agnostic recall and per-class recall."""
    from alce.data.schema import BDD_CLASSES

    correct = frame["correct_matches"].sum()
    prelabels = frame["observed_prelabel"].sum()
    truth = frame["observed_ground_truth"].sum()
    precision = correct / prelabels if prelabels else None
    recall = correct / truth if truth else None
    errors = tables["prelabel_errors"]
    hits = errors[errors["is_matched"].astype(bool) & ~errors["needs_relabel"].astype(bool)]
    missing = tables["missing_objects"]
    per_class = {}
    for class_id, class_name in enumerate(BDD_CLASSES):
        found = int((hits["gt_class_id"] == class_id).sum())
        total = (
            found
            + int((missing["class_id"] == class_id).sum())
            + int(
                (
                    errors["is_matched"].astype(bool)
                    & errors["needs_relabel"].astype(bool)
                    & (errors["gt_class_id"] == class_id)
                ).sum()
            )
        )
        per_class[class_name] = {
            "ground_truth": total,
            "recall": _round(found / total) if total else None,
        }
    return {
        "prelabels": int(prelabels),
        "ground_truth_objects": int(truth),
        "precision": _round(precision),
        "recall": _round(recall),
        "f1": _round(2 * precision * recall / (precision + recall))
        if precision and recall
        else None,
        "class_agnostic_recall": _round(
            float(errors["is_matched"].astype(bool).sum()) / truth if truth else np.nan
        ),
        "recall_by_class": per_class,
    }


def detector_summary(context: Context, frame: pd.DataFrame) -> dict:
    groups = frame["group_id"].to_numpy()
    return {
        "effort_score": context.stats.estimate(
            groups, frame["predicted_effort_score"], frame["observed_effort_score"]
        ),
        "counts_mean": {
            key: {
                "observed": _round(frame[f"observed_{key}"].mean()),
                "predicted": _round(frame[f"predicted_{key}"].mean())
                if f"predicted_{key}" in frame
                else None,
            }
            for key in COUNTS
        },
        "correction_cost_mean": {
            "observed": _round(frame["observed_correction_cost"].mean()),
            "predicted": _round(frame["predicted_correction_cost"].mean()),
        },
        "cost_sensitive_route": {
            "share": {k: _round(v) for k, v in frame["route"].value_counts(normalize=True).items()},
            "decision_objective_mean": _round(frame["route_decision_objective"].mean()),
            "residual_errors_mean": _round(frame["route_residual_errors"].mean()),
            "residual_critical_errors_mean": _round(frame["route_residual_critical_errors"].mean()),
        },
        "quick_review": {
            "decision_objective_mean": _round(frame["quick_review_decision_objective"].mean()),
            "residual_errors_mean": _round(frame["quick_review_residual_errors"].mean()),
        },
    }


PAIRED = [
    "observed_effort_score",
    "predicted_effort_score",
    "observed_correction_cost",
    "predicted_correction_cost",
    "observed_add",
    "predicted_add",
    "observed_delete",
    "predicted_delete",
    "observed_resize",
    "predicted_resize",
    "observed_relabel",
    "predicted_relabel",
    "route_decision_objective",
    "route_residual_errors",
    "route_residual_critical_errors",
    "quick_review_decision_objective",
]


def run_weak_detector(
    device: str = "cuda",
    split: str = VALIDATION,
    images: pd.DataFrame | None = None,
    region_grid: list[int] | None = None,
    reference: pd.DataFrame | None = None,
    stored_summary: pd.DataFrame | None = None,
    output=None,
    cache_name: str = "predictions_pretrained.parquet",
    protocol_note: str | None = None,
) -> dict:
    """S3 on estimator_val by default. P5 passes the final_test images (seeded sample), the
    final_test region grid, the final_test per-image table (`reference`, parity of the
    fine-tuned path), the final_test image summary and its own output directory / cache."""
    started = time.time()
    context = Context(device)
    settings = weak_detector_settings()
    locked = dict(context.locked)
    from alce.object_errors.head_scoring import load_scores
    from alce.pipeline import load_predictions

    if region_grid is None:
        region_grid = list(load_scores(VALIDATION)["region"]["probabilities"].shape[1:])
    locked["region_grid"] = list(region_grid)
    if images is None:
        images = weak_detector_images(settings)
    ids = set(images["image_id"])
    fine_tuned = load_predictions(split)
    fine_tuned = fine_tuned[fine_tuned["image_id"].isin(ids)].reset_index(drop=True)
    pretrained = pretrained_predictions(images, settings, device, cache_name)
    _log(f"predictions: fine-tuned {len(fine_tuned)}, pretrained {len(pretrained)}")
    results = {
        "fine_tuned": evaluate_detector(context, "fine_tuned", fine_tuned, images, locked),
        "pretrained": evaluate_detector(context, "pretrained", pretrained, images, locked),
    }
    _log("both detectors scored")
    frames = {name: result["frame"] for name, result in results.items()}
    index = frames["fine_tuned"].index
    weak, strong = frames["pretrained"].loc[index], frames["fine_tuned"]
    groups = strong["group_id"].to_numpy()
    if stored_summary is None:
        stored_summary = load_supervision_tables(VALIDATION)["image_summary"]
    stored = stored_summary.set_index("image_id").loc[index]
    if reference is None:
        reference = pd.read_parquet(v5_experiment_path("p4", "per_image_estimator_val.parquet"))
    p4 = reference.set_index("image_id")
    route_change = pd.crosstab(strong["route"], weak["route"], normalize="index")
    report = {
        "version": settings["version"],
        "git_commit": git_commit(),
        "protocol": protocol_note
        or (
            "Same 500 estimator_val images (P2 pilot sample), two detectors, locked V5 pipeline "
            "with the Duplicate Rule; GT used for detector quality and true targets only. "
            "estimator_val is a development split. Costs are simulated seconds. final_test not "
            "read."
        ),
        "images": len(index),
        "parity_fine_tuned": {
            "rebuilt_vs_stored_add_count_max_abs": _round(
                float(np.abs(strong["observed_add"] - stored["add_count"]).max())
            ),
            "predicted_normalized_error_vs_p4_max_abs": _round(
                float(
                    np.abs(
                        strong["predicted_normalized_error"]
                        - p4.loc[index, "predicted_normalized_error"]
                    ).max()
                )
            ),
        },
        "detectors": {
            name: {
                "quality": detector_quality(result["tables"], result["frame"]),
                "rule_marked_boxes": result["rule_marked_boxes"],
                "identity_violations": result["identity_violations"],
                **detector_summary(context, result["frame"]),
            }
            for name, result in results.items()
        },
        "paired_pretrained_minus_fine_tuned": {
            column: context.stats.difference(groups, weak[column], strong[column])
            for column in PAIRED
        },
        "image_share_pretrained_higher": {
            "observed_effort_score": _round(
                (weak["observed_effort_score"] > strong["observed_effort_score"]).mean()
            ),
            "predicted_effort_score": _round(
                (weak["predicted_effort_score"] > strong["predicted_effort_score"]).mean()
            ),
            "direction_agreement": _round(
                (
                    np.sign(weak["observed_effort_score"] - strong["observed_effort_score"])
                    == np.sign(weak["predicted_effort_score"] - strong["predicted_effort_score"])
                ).mean()
            ),
            "spearman_of_differences": _round(
                pd.Series(
                    weak["predicted_effort_score"].to_numpy()
                    - strong["predicted_effort_score"].to_numpy()
                ).corr(
                    pd.Series(
                        weak["observed_effort_score"].to_numpy()
                        - strong["observed_effort_score"].to_numpy()
                    ),
                    method="spearman",
                )
            ),
        },
        "route_transition_fine_tuned_rows_pretrained_columns": {
            row: {column: _round(value) for column, value in values.items()}
            for row, values in route_change.to_dict(orient="index").items()
        },
        "seconds": round(time.time() - started, 1),
    }
    output = output or v5_experiment_path("p4_2")
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(
        [frame.assign(detector=name) for name, frame in frames.items()]
    ).reset_index().to_parquet(output / "weak_detector_per_image.parquet", index=False)
    write_json(report, output / "weak_detector_report.json")
    return report
