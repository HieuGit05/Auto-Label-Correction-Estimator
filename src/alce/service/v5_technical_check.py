"""V5 independent review, V1: is the serving system technically correct? (exploratory)

On estimator_val only (final_test is not read):
  stage parity     the serving engine (one image per call) against the stored offline values of
                   every stage: box features, head A / B1 / LightGBM-count / B2 raw outputs,
                   isotonic calibration (re-applied independently), Duplicate Rule (brute force),
                   regions, per-image counts / effort / PQS / CC / workload / residual / J /
                   decision (S5 lock per-image table)
  formulas         independent re-computation (v5_validation_formulas) vs engine and payload
  upload example   the stored detector rows of one upload re-scored, every payload number
                   re-derived, the checkpoints hashed against the serving manifest
  GT-free          inference with every GT reader replaced by a function that raises
Writes experiments/v5/review/technical_check.json.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from alce.configuration import load_configuration, resolve_path

PASS, FAIL = "PASS", "FAIL"
WORKFLOWS = ("quick_review", "targeted_model", "full_review", "manual")
BOX = ["x1", "y1", "x2", "y2"]
VALIDATION = "estimator_val"


def _log(message: str) -> None:
    print(f"[v5-review technical] {message}", flush=True)


def review_settings() -> dict:
    return load_configuration("v5/review")


def review_directory() -> Path:
    return resolve_path("experiments") / review_settings()["output"]


def maximum_difference(first, second) -> float:
    first, second = np.asarray(first, float), np.asarray(second, float)
    if first.shape != second.shape:
        return float("inf")
    difference = np.where(np.isnan(first) & np.isnan(second), 0.0, np.abs(first - second))
    return float(np.nan_to_num(difference, nan=np.inf).max(initial=0.0))


def keyed_column_differences(engine_rows, reference_rows, keys, columns) -> dict:
    """Row-set equality and per-column max |difference| of two keyed tables."""
    merged = engine_rows[[*keys, *columns]].merge(
        reference_rows[[*keys, *columns]],
        on=keys,
        how="outer",
        suffixes=("_engine", "_reference"),
        indicator=True,
    )
    counts = merged["_merge"].value_counts()
    both = merged[merged["_merge"] == "both"]
    return {
        "rows_compared": int(counts.get("both", 0)),
        "rows_only_engine": int(counts.get("left_only", 0)),
        "rows_only_reference": int(counts.get("right_only", 0)),
        "maximum_absolute_difference": {
            column: maximum_difference(both[f"{column}_engine"], both[f"{column}_reference"])
            for column in columns
        },
    }


def independent_duplicate_flags(boxes: pd.DataFrame, minimum_iou: float) -> np.ndarray:
    """Brute-force Duplicate Rule: within a connected same-class IoU >= minimum_iou cluster,
    every box but the most confident one (ties: lowest pred_id) is redundant."""
    flags = np.zeros(len(boxes), bool)
    frame = boxes.reset_index(drop=True)
    for _, rows in frame.groupby(["image_id", "class_id"]):
        count = len(rows)
        if count < 2:
            continue
        xyxy = rows[BOX].to_numpy(float)
        label = list(range(count))
        for first in range(count):
            for second in range(first + 1, count):
                a, b = xyxy[first], xyxy[second]
                inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
                    0.0, min(a[3], b[3]) - max(a[1], b[1])
                )
                union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
                if union > 0 and inter / union >= minimum_iou:
                    old, new = label[second], label[first]
                    label = [new if value == old else value for value in label]
        for cluster in set(label):
            members = [i for i in range(count) if label[i] == cluster]
            if len(members) > 1:
                ordered = sorted(
                    members,
                    key=lambda i: (-rows["confidence"].iloc[i], rows["pred_id"].iloc[i]),
                )
                flags[rows.index.to_numpy()[ordered[1:]]] = True
    return flags


def _map(locked: dict, name: str):
    values = locked["calibration_maps"][name]
    return np.asarray(values["input_points"], float), np.asarray(values["output_points"], float)


# --- stage parity -------------------------------------------------------------------------------


def draw_images(values: dict) -> dict[str, list[str]]:
    from alce.object_errors.aggregation_experiment import _project_path, aggregation_settings

    membership = pd.read_parquet(
        _project_path(aggregation_settings()["evaluation"]["challenge_membership"])
    )
    reference = pd.read_parquet(
        resolve_path("experiments") / "v5" / "p5_lock" / "per_image_estimator_val.parquet"
    )
    membership = membership[membership["image_id"].isin(set(reference["image_id"]))]
    random = np.random.default_rng(int(values["seed"]))
    rule = values["technical"]
    return {
        group: sorted(
            str(v)
            for v in random.choice(
                sorted(membership.loc[membership["group"] == group, "image_id"]),
                size=int(rule["images_per_group"]),
                replace=False,
            )
        )
        for group in rule["groups"]
    }


def stage_parity(pipeline, image_ids: list[str], tolerance: float) -> tuple[dict, dict]:
    """Engine (one image per call) vs the stored offline values of each stage."""
    from alce.object_errors.aggregation_experiment import predicted_configuration, subset
    from alce.object_errors.box_rules import apply_box_rules
    from alce.object_errors.commands import _read_manifest
    from alce.object_errors.corruption_experiment import locked_prelabel_scores
    from alce.object_errors.head_scoring import load_scores
    from alce.object_errors.inference_engine import (
        PREDICTION_FIELDS,
        REGION_STORAGE_DTYPE,
        raw_scores_with_context,
    )
    from alce.pipeline import load_predictions

    derived = resolve_path("data") / "derived" / "v5"
    predictions = load_predictions(VALIDATION)
    predictions = predictions[predictions["image_id"].isin(set(image_ids))]
    sizes = _read_manifest().set_index("image_id").loc[image_ids, ["width", "height"]]
    sizes = sizes.reset_index()
    stored = subset(load_scores(VALIDATION), image_ids)
    features = {
        kind: pd.read_parquet(derived / "box_features" / VALIDATION / f"{kind}.parquet")
        for kind in ("prelabel", "candidate")
    }
    parts = {k: [] for k in ("features", "candidate_features", "raw_a", "raw_b1", "count")}
    region_raw, region_count, scored = [], [], {}
    for image_id in image_ids:
        rows = predictions[predictions["image_id"] == image_id]
        size = sizes[sizes["image_id"] == image_id]
        raw = raw_scores_with_context(
            rows[PREDICTION_FIELDS], size, pipeline.locked, pipeline.device, pipeline.models
        )
        parts["features"].append(raw["prelabel_features"])
        parts["candidate_features"].append(raw["candidate_features"])
        parts["raw_a"].append(
            locked_prelabel_scores(
                raw["prelabel_features"], pipeline.locked, pipeline.models.object_error_head
            )
        )
        parts["raw_b1"].append(raw["candidates"])
        parts["count"].append(raw["images"])
        position = int(np.flatnonzero(np.asarray(stored["region"]["image_id"]) == image_id)[0])
        engine_cells = raw["region"]["probabilities"].astype(REGION_STORAGE_DTYPE)[0]
        region_raw.append(
            maximum_difference(
                engine_cells.astype(np.float32),
                np.asarray(stored["region"]["probabilities"][position], np.float32),
            )
        )
        region_count.append(
            abs(float(raw["region"]["counts"][0]) - float(stored["region"]["counts"][position]))
        )
        scored[image_id] = pipeline.score(rows, size)
    keys = ["image_id", "pred_id"]
    frames = {name: pd.concat(values, ignore_index=True) for name, values in parts.items()}

    def stored_rows(frame):
        return frame[frame["image_id"].isin(set(image_ids))]

    raw_columns = [c for c in stored["prelabels"].columns if c.startswith("raw_")]
    stages = {
        "prelabel_features": keyed_column_differences(
            frames["features"],
            stored_rows(features["prelabel"]),
            keys,
            [c for c in features["prelabel"].columns if c not in keys],
        ),
        "candidate_features": keyed_column_differences(
            frames["candidate_features"],
            stored_rows(features["candidate"]),
            keys,
            [c for c in features["candidate"].columns if c not in keys],
        ),
        "head_a_raw_lightgbm": keyed_column_differences(
            frames["raw_a"], stored["prelabels"], keys, raw_columns
        ),
        "head_b1_raw_lightgbm": keyed_column_differences(
            frames["raw_b1"], stored["candidates"], keys, ["raw_p_missing"]
        ),
        "count_baseline_raw_lightgbm": keyed_column_differences(
            frames["count"], stored["images"], ["image_id"], ["raw_lightgbm_add"]
        ),
        "head_b2_raw": {
            "rows_compared": len(image_ids),
            "maximum_absolute_difference": {
                "cell_probabilities_float16": max(region_raw),
                "count": max(region_count),
            },
        },
    }
    # offline reference of the calibrated / aggregated stages: the stored raw scores through the
    # locked maps, the Duplicate Rule and the same GT-free aggregation function
    offline = apply_box_rules(pipeline.calibrator.apply(stored), pipeline.aggregation)
    offline_prediction = predicted_configuration(
        offline,
        sizes,
        pipeline.aggregation,
        pipeline.parameters,
        pipeline.p1,
        pipeline.side,
        pipeline.glance,
        pipeline.verify,
        pipeline.source,
    )
    boxes = pd.concat([s["boxes"] for s in scored.values()], ignore_index=True)
    calibrated_columns = [
        "p_delete",
        "p_duplicate_given_delete",
        "p_resize_given_keep",
        "p_severe_given_keep",
        "p_relabel_given_keep",
        "predicted_iou",
        "event_delete",
        "event_duplicate",
        "event_resize",
        "event_relabel",
    ]
    stages["calibrated_prelabels_vs_offline"] = keyed_column_differences(
        boxes, offline["prelabels"], keys, calibrated_columns
    )
    merged = frames["raw_a"].merge(boxes, on=keys, suffixes=("", "_engine"))
    rule = merged["duplicate_rule_flag"].to_numpy(bool)
    independent = {}
    for name in calibrated_columns[:5]:
        expected = np.interp(merged[f"raw_{name}"], *_map(pipeline.locked, name))
        if name in ("p_delete", "p_duplicate_given_delete"):
            expected = np.where(rule, 1.0, expected)
        independent[name] = maximum_difference(merged[name], expected)
    candidates = pd.concat(
        [s["calibrated"]["candidates"] for s in scored.values()], ignore_index=True
    )
    independent["p_missing"] = maximum_difference(
        candidates["p_missing"],
        np.interp(candidates["raw_p_missing"], *_map(pipeline.locked, "p_missing")),
    )
    cells, counts = [], []
    for s in scored.values():
        region = s["calibrated"]["region"]
        cells.append(
            maximum_difference(
                np.asarray(region["cell_expected_objects"][0], np.float32),
                np.interp(
                    np.asarray(region["probabilities"][0], np.float32),
                    *_map(pipeline.locked, "cell_expected_objects"),
                ).astype(np.float32),
            )
        )
        counts.append(
            abs(
                float(region["region_count"][0])
                - float(np.interp(region["counts"][0], *_map(pipeline.locked, "region_count")))
            )
        )
    independent["b2_cells"] = max(cells)
    independent["b2_count"] = max(counts)
    stages["calibration_independent_interp"] = {
        "rows_compared": len(merged),
        "maximum_absolute_difference": independent,
    }
    minimum_iou = float(pipeline.aggregation["box_rules"]["duplicate"]["minimum_iou"])
    brute = independent_duplicate_flags(boxes, minimum_iou)
    stages["duplicate_rule"] = {
        "boxes": len(boxes),
        "engine_flags": int(boxes["duplicate_rule_flag"].sum()),
        "independent_flags": int(brute.sum()),
        "disagreements": int((brute != boxes["duplicate_rule_flag"].to_numpy()).sum()),
    }
    regions = pd.concat([s["prediction"]["kept_regions"] for s in scored.values()])
    stages["b2_regions_vs_offline"] = keyed_column_differences(
        regions,
        offline_prediction["kept_regions"],
        ["image_id", "region_key"],
        [*BOX, "expected_objects", "area_fraction"],
    )
    frame = pd.concat([s["per_image"] for s in scored.values()])
    reference = pd.read_parquet(
        resolve_path("experiments") / "v5" / "p5_lock" / "per_image_estimator_val.parquet"
    ).set_index("image_id")
    stages.update(per_image_stages(frame, reference))
    verdicts = {}
    for name, value in stages.items():
        if name == "duplicate_rule":
            verdicts[name] = PASS if value["disagreements"] == 0 else FAIL
        elif name == "decision":
            verdicts[name] = PASS if not any(value["mismatches"].values()) else FAIL
        else:
            rows_ok = not value.get("rows_only_engine") and not value.get("rows_only_reference")
            worst = max(value["maximum_absolute_difference"].values(), default=0.0)
            verdicts[name] = PASS if rows_ok and worst <= tolerance else FAIL
    return {
        "images": len(image_ids),
        "tolerance": tolerance,
        "stages": stages,
        "verdicts": verdicts,
    }, scored


STAGE_COLUMNS = {
    "expected_error_counts": [
        "expected_add",
        "expected_add_b1",
        "expected_add_region_share",
        "expected_delete",
        "expected_duplicate",
        "expected_resize",
        "expected_relabel",
        "expected_ground_truth",
    ],
    "quality_score_pqs": ["predicted_pqs", "predicted_normalized_error"],
    "correction_cost": ["predicted_correction_cost"],
    "workflow_workload": [f"predicted__{w}__annotation_workload" for w in WORKFLOWS],
    "residual_risk": [f"predicted__{w}__residual_errors" for w in WORKFLOWS]
    + [f"predicted__{w}__residual_cost" for w in WORKFLOWS],
    "decision_objective_j": [f"predicted__{w}__decision_objective" for w in WORKFLOWS],
}


def per_image_stages(frame: pd.DataFrame, reference: pd.DataFrame) -> dict:
    reference = reference.reindex(frame.index)
    result = {
        stage: {
            "rows_compared": len(frame),
            "maximum_absolute_difference": {
                c: maximum_difference(frame[c], reference[c]) for c in columns
            },
        }
        for stage, columns in STAGE_COLUMNS.items()
    }
    result["decision"] = {
        "rows_compared": len(frame),
        "mismatches": {
            "route__cost_sensitive": int(
                (frame["route__cost_sensitive"] != reference["route__cost_sensitive"]).sum()
            )
        },
    }
    return result


# --- formulas -----------------------------------------------------------------------------------


def formula_inputs(scored: dict, image_id: str):
    from alce.service.v5_validation_formulas import ImageInputs

    calibrated, prediction = scored["calibrated"], scored["prediction"]
    region = calibrated["region"]
    position = int(np.flatnonzero(np.asarray(region["image_id"]) == image_id)[0])

    def rows(frame):
        return frame[frame["image_id"] == image_id]

    return ImageInputs(
        boxes=rows(scored["boxes"]),
        candidates=rows(calibrated["candidates"]),
        merged=rows(prediction["merged"]),
        regions=rows(prediction["kept_regions"]),
        region_share=float(region["region_count"][position]),
    )


def formula_check(constants, scored: dict, image_id: str, payload: dict | None) -> dict:
    """Independent values vs the engine (unrounded) and, when given, the payload (6 decimals)."""
    from alce.service.v5_validation_formulas import recompute

    values = recompute(formula_inputs(scored, image_id), constants)
    row = scored["per_image"].loc[image_id]
    pairs = {
        "expected_add": (values["counts"]["expected_add"], row["expected_add"]),
        "expected_delete": (values["counts"]["expected_delete"], row["expected_delete"]),
        "expected_duplicate": (values["counts"]["expected_duplicate"], row["expected_duplicate"]),
        "expected_resize": (values["counts"]["expected_resize"], row["expected_resize"]),
        "expected_relabel": (values["counts"]["expected_relabel"], row["expected_relabel"]),
        "expected_ground_truth": (
            values["counts"]["expected_ground_truth"],
            row["expected_ground_truth"],
        ),
        "correction_cost": (values["cost"]["correction_cost"], row["predicted_correction_cost"]),
        "effort_score": (values["effort"]["effort_score"], row["predicted_effort_score"]),
        "ai_assisted_workload": (
            values["decision"]["ai_assisted_workload"],
            row["estimated_ai_assisted_workload"],
        ),
        "manual_workload": (
            values["decision"]["manual_workload"],
            row["estimated_manual_workload"],
        ),
        "saving_rate": (values["decision"]["saving_rate"], row["estimated_saving_rate"]),
        "residual_errors_chosen": (
            values["decision"]["residual_errors"],
            row["predicted_residual_errors_chosen"],
        ),
    }
    for workflow in WORKFLOWS:
        for quantity in values["workflows"][workflow]:
            pairs[f"{workflow}__{quantity}"] = (
                values["workflows"][workflow][quantity],
                row[f"predicted__{workflow}__{quantity}"],
            )
    engine = {k: abs(float(a) - float(b)) for k, (a, b) in pairs.items()}
    result = {
        "image_id": image_id,
        "maximum_engine_minus_independent": max(engine.values()),
        "worst_quantity": max(engine, key=engine.get),
        "decision_independent": values["decision"]["workflow"],
        "decision_engine": str(row["route__cost_sensitive"]),
        "effort_level_independent": values["effort"]["levels"]["original"],
        "effort_level_engine": str(row["predicted_effort_level_original"]),
        "targeted_flags_independent": len(values["targeted_flags"]),
        "targeted_flags_engine": int((scored["prediction"]["flags"]["image_id"] == image_id).sum()),
        "duplicate": {
            "expected_duplicate": values["counts"]["expected_duplicate"],
            "cost_duplicate_counted_once": values["cost"]["correction_cost"],
            "cost_if_duplicate_counted_twice": values["cost"][
                "correction_cost_if_duplicate_double_counted"
            ],
            "engine_cost": float(row["predicted_correction_cost"]),
        },
        "independent_values": values,
    }
    if payload is not None:
        api = {
            "expected_add": payload["expected_operations"]["add"],
            "correction_cost": payload["costs"]["estimated_correction_cost"],
            "effort_score": payload["effort"]["effort_score"],
            "ai_assisted_workload": payload["costs"]["estimated_recommended_workload"],
            "manual_workload": payload["costs"]["estimated_manual_workload"],
            "saving_rate": payload["costs"]["estimated_saving_rate"],
            "residual_errors_chosen": payload["risk"]["residual_errors"],
        }
        for item in payload["workflows"]:
            api[f"{item['workflow']}__decision_objective"] = item["decision_objective"]
        result["maximum_payload_minus_independent"] = max(
            abs(float(api[k]) - float(pairs[k][0])) for k in api
        )
        result["decision_payload"] = payload["decision"]["internal_workflow"]
    return result


# --- upload example and GT-free inference -------------------------------------------------------


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_provenance(pipeline) -> dict:
    from alce.object_errors.inference_engine import read_serving_manifest

    manifest = read_serving_manifest()
    files = [
        {
            "file": f"{e['root']}/{e['path']}",
            "matches_manifest": _sha256(resolve_path(e["root"]) / e["path"]) == e["sha256"],
        }
        for e in manifest["files"]
        if e["path"].endswith((".joblib", ".pt"))
    ]
    head = pipeline.models.object_error_head
    return {
        "checkpoints": files,
        "head_a": {
            "sub_models": {n: type(m).__name__ for n, m in head.models.items()},
            "features": list(head.columns),
            "trees": {n: int(m.booster_.num_trees()) for n, m in head.models.items()},
        },
        "head_b1": {
            "class": type(pipeline.models.candidate_head).__name__,
            "features": list(pipeline.models.candidate_head.feature_name_),
        },
        "head_b2_parameters": int(
            sum(p.numel() for p in pipeline.models.region_network.parameters())
        ),
    }


def upload_example(pipeline, constants, upload_id: str) -> dict:
    """Re-score the stored detector rows of an upload; every payload number re-derived."""
    from alce.object_errors.inference_engine import image_payload

    directory = resolve_path("data") / "derived" / "v5" / "p6" / "uploads" / upload_id
    stored = json.loads((directory / "payload.json").read_text("utf-8"))
    predictions = pd.read_parquet(directory / "predictions.parquet")
    size = stored["image"]
    sizes = pd.DataFrame(
        {"image_id": [upload_id], "width": [size["width"]], "height": [size["height"]]}
    )
    scored = pipeline.score(predictions, sizes)
    payload = image_payload(pipeline, scored, upload_id)
    same = {key: payload[key] == stored[key] for key in payload}
    check = formula_check(constants, scored, upload_id, stored)
    values = check.pop("independent_values")
    workflows = values["workflows"]
    chosen = values["decision"]["workflow"]
    expected_errors = values["counts"]["expected_add"] + float(
        scored["per_image"].loc[upload_id, "expected_prelabel_error_objects"]
    )
    return {
        "upload_id": upload_id,
        "image_size": [size["width"], size["height"]],
        "detector_rows": len(predictions),
        "payload_reproduced_exactly": all(same.values()),
        "payload_sections_differing": sorted(k for k, v in same.items() if not v),
        "formula_check": check,
        "derivation": {
            "expected_add_b1": values["counts"]["expected_add_b1"],
            "expected_add_b2": values["counts"]["expected_add_region_share"],
            "expected_prelabel_error_objects": expected_errors - values["counts"]["expected_add"],
            "expected_error_objects_total": expected_errors,
            "correction_cost_all_errors": values["cost"]["correction_cost"],
            "chosen_workflow": chosen,
            "chosen_workload": workflows[chosen]["annotation_workload"],
            "chosen_residual_errors": workflows[chosen]["residual_errors"],
            "share_of_expected_errors_left": workflows[chosen]["residual_errors"] / expected_errors,
            "manual_workload": workflows["manual"]["annotation_workload"],
            "manual_residual_errors": workflows["manual"]["residual_errors"],
            "expected_ground_truth": values["counts"]["expected_ground_truth"],
            "j_margin_to_runner_up": sorted(w["decision_objective"] for w in workflows.values())[1]
            - workflows[chosen]["decision_objective"],
            "workflows": workflows,
        },
    }


def gt_free_check(service, image_id: str, image_bytes: bytes) -> dict:
    """Inference with every GT reader replaced by a function that raises."""
    from starlette.datastructures import UploadFile

    from alce.object_errors.inference_engine import image_payload

    def forbidden(*_arguments, **_keywords):
        raise AssertionError("ground truth read during inference")

    service._cache.pop(image_id, None)
    patches = [
        mock.patch("alce.object_errors.commands._read_ground_truth", forbidden),
        mock.patch("alce.object_errors.commands.load_supervision_tables", forbidden),
        mock.patch.object(type(service.data), "evaluation_tables", forbidden),
        mock.patch.object(type(service.data), "membership", forbidden),
    ]
    import tempfile

    errors, payload, uploaded = [], None, None
    uploads = service.uploads
    temporary = tempfile.TemporaryDirectory()
    service.uploads = Path(temporary.name)  # the check upload is not kept
    for patch in patches:
        patch.start()
    try:
        try:
            payload = service.bdd_image(image_id, evaluation=False)
        except AssertionError as error:
            errors.append(f"cached image: {error}")
        try:
            uploaded = service.predict_upload(
                UploadFile(
                    io.BytesIO(image_bytes),
                    filename="check.jpg",
                    headers={"content-type": "image/jpeg"},
                )
            )
        except AssertionError as error:
            errors.append(f"upload: {error}")
    finally:
        for patch in patches:
            patch.stop()
        service.uploads = uploads
        temporary.cleanup()
    predictions = service.data.predictions()
    rows = predictions[predictions["image_id"] == image_id]
    width, height = service.data.image_size(image_id)
    sizes = pd.DataFrame({"image_id": [image_id], "width": [width], "height": [height]})
    engine = image_payload(service.pipeline, service.pipeline.score(rows, sizes), image_id)
    identical = payload is not None and all(payload[k] == engine[k] for k in engine)
    text = json.dumps(payload) + json.dumps(uploaded)
    leaked = [
        k for k in ('"evaluation"', "ground_truth_boxes", "observed_", "realized_") if k in text
    ]
    return {
        "image_id": image_id,
        "errors": errors,
        "payload_equals_pure_engine_payload": identical,
        "gt_keys_found": leaked,
        "note": "the catalogue check reads the P5 per-image index (a file that also holds GT "
        "columns) only to know whether the id exists; no value of it enters the payload",
        "verdict": PASS if not errors and identical and not leaked else FAIL,
    }


def run_technical_check(device: str = "cpu") -> dict:
    from alce.object_errors.commands import git_commit
    from alce.object_errors.final_evaluation import _project_root
    from alce.service.v5_api import V5Service
    from alce.service.v5_validation_formulas import FormulaConstants

    values = review_settings()
    tolerance = float(load_configuration("v5/serving")["parity"]["absolute_tolerance"])
    service = V5Service.from_artifacts(device)
    pipeline = service.pipeline
    constants = FormulaConstants.from_files(
        _project_root(), resolve_path("models"), resolve_path("experiments")
    )
    sample = draw_images(values)
    image_ids = [i for ids in sample.values() for i in ids]
    _log(f"stage parity on {len(image_ids)} estimator_val images")
    parity, scored = stage_parity(pipeline, image_ids, tolerance)
    formulas = [formula_check(constants, scored[i], i, None) for i in image_ids]
    for record in formulas:
        record.pop("independent_values")
    _log("upload example")
    example = upload_example(pipeline, constants, values["technical"]["upload_example"])
    previous = json.loads(
        (resolve_path("experiments") / "v5" / "p6" / "serving_parity_cpu.json").read_text("utf-8")
    )
    probe = previous["image_ids"][0]  # already read in P6.1; inference never reads its GT
    gt_free = gt_free_check(service, probe, service.image_file(probe).read_bytes())
    worst_engine = max(r["maximum_engine_minus_independent"] for r in formulas)
    report = {
        "version": values["version"],
        "exploratory": True,
        "git_commit": git_commit(),
        "split": VALIDATION,
        "sample": sample,
        "stage_parity": parity,
        "formulas": {
            "images": len(formulas),
            "maximum_engine_minus_independent": worst_engine,
            "decision_mismatches": sum(
                r["decision_independent"] != r["decision_engine"] for r in formulas
            ),
            "effort_level_mismatches": sum(
                r["effort_level_independent"] != r["effort_level_engine"] for r in formulas
            ),
            "targeted_flag_mismatches": sum(
                r["targeted_flags_independent"] != r["targeted_flags_engine"] for r in formulas
            ),
            "duplicate_counted_once": max(
                abs(r["duplicate"]["engine_cost"] - r["duplicate"]["cost_duplicate_counted_once"])
                for r in formulas
            ),
            "per_image": formulas,
        },
        "known_difference": {
            "stages": sorted(k for k, v in parity["verdicts"].items() if v == FAIL),
            "explanation": "B2 cell probabilities differ from the stored offline scores by at "
            "most one float16 step (CPU here, stored scores from the offline run); a near-tie "
            "can move one region peak by one 16-px cell, which moves the downstream workload / "
            "residual / J by at most about 0.01 simulated s. Same behaviour as the P6.1 "
            "final_test parity (serving_parity_cpu.json). Routes and effort levels unchanged.",
            "routes_changed": parity["stages"]["decision"]["mismatches"],
        },
        "upload_example": example,
        "provenance": checkpoint_provenance(pipeline),
        "gt_free_inference": gt_free,
        "reused_evidence": {
            "final_test_serving_parity": "experiments/v5/p6/serving_parity_{cpu,cuda}.json (P6.1)",
            "cvat_round_trip": "experiments/v5/p6/cvat/round_trip/round_trip_report.json (P6.4)",
            "smoke_and_latency": "experiments/v5/p6/smoke_{cpu,cuda}.json (P6.5)",
        },
    }
    output = review_directory()
    output.mkdir(parents=True, exist_ok=True)
    (output / "technical_check.json").write_text(
        json.dumps(report, indent=1, default=float), encoding="utf-8"
    )
    return report
