"""P0 audit: the frozen V3 assets V5 reuses are intact and leak-free.

Integrity checks only (counts, hashes, ranges): nothing here is a method statistic, so it may
read every split, final_test included.
"""

from __future__ import annotations

import pandas as pd

from alce.data.schema import BDD_CLASSES, ESTIMATOR_SPLITS, SPLIT_NAMES

EXPECTED_DETECTOR_SHA256 = "44a4b2e005c95325f805329a8a80cb9973332a66ac31edb99e7e0a10af128fde"
COORDINATE_SLACK_PIXELS = 1.0


def audit_manifest(manifest: pd.DataFrame, expected_split_sha256: str | None) -> dict:
    from alce.data.splits import LeakError, check_split_integrity, split_assignment_sha256

    try:
        check_split_integrity(manifest)
        integrity = "ok"
    except (LeakError, ValueError) as error:
        integrity = f"FAILED: {error}"
    used = manifest[manifest["split"].isin(SPLIT_NAMES)]
    groups_across_all = manifest.groupby("group_id")["split"].nunique()
    crossing_groups = groups_across_all[groups_across_all > 1].index
    crossing = manifest[manifest["group_id"].isin(crossing_groups)]
    detector_rows = used["split"].isin(["detector_train", "detector_val"])
    estimator_rows = used["split"].isin(ESTIMATOR_SPLITS)
    split_sha256 = split_assignment_sha256(manifest)
    return {
        "split_sha256": split_sha256,
        "split_sha256_matches_configuration": split_sha256 == expected_split_sha256,
        "split_integrity": integrity,
        "images_per_split": manifest["split"].value_counts().sort_index().to_dict(),
        "groups_per_split": manifest.groupby("split")["group_id"].nunique().to_dict(),
        "groups_spanning_several_splits_including_excluded": {
            str(group): sorted(crossing.loc[crossing["group_id"] == group, "split"].unique())
            for group in crossing_groups
        },
        "detector_estimator_shared_images": int(
            len(
                set(used.loc[detector_rows, "image_id"]) & set(used.loc[estimator_rows, "image_id"])
            )
        ),
        "detector_estimator_shared_groups": int(
            len(
                set(used.loc[detector_rows, "group_id"]) & set(used.loc[estimator_rows, "group_id"])
            )
        ),
        "detector_estimator_shared_sha256": int(
            len(set(used.loc[detector_rows, "sha256"]) & set(used.loc[estimator_rows, "sha256"]))
        ),
    }


def audit_predictions(
    predictions: pd.DataFrame,
    split_manifest: pd.DataFrame,
    prelabel_threshold: float,
    store_threshold: float,
    expected_detector_version: str,
) -> dict:
    sizes = split_manifest.set_index("image_id")[["width", "height"]]
    joined = predictions.join(sizes, on="image_id")
    coordinates = joined[["x1", "y1", "x2", "y2"]]
    finite = bool(pd.notna(coordinates).all().all())
    out_of_bounds = (
        (joined["x1"] < -COORDINATE_SLACK_PIXELS)
        | (joined["y1"] < -COORDINATE_SLACK_PIXELS)
        | (joined["x2"] > joined["width"] + COORDINATE_SLACK_PIXELS)
        | (joined["y2"] > joined["height"] + COORDINATE_SLACK_PIXELS)
        | (joined["x2"] <= joined["x1"])
        | (joined["y2"] <= joined["y1"])
    )
    prelabel_rule = (predictions["confidence"] >= prelabel_threshold) == predictions["is_prelabel"]
    manifest_ids = set(split_manifest["image_id"])
    prediction_ids = set(predictions["image_id"])
    return {
        "rows": int(len(predictions)),
        "prelabel_rows": int(predictions["is_prelabel"].sum()),
        "candidate_rows": int((~predictions["is_prelabel"]).sum()),
        "images_in_split": len(manifest_ids),
        "images_with_predictions": len(prediction_ids & manifest_ids),
        "images_without_any_prediction": len(manifest_ids - prediction_ids),
        "prediction_images_outside_split": len(prediction_ids - manifest_ids),
        "detector_versions": sorted(predictions["detector_version"].unique().tolist()),
        "detector_version_matches_weights": set(predictions["detector_version"])
        == {expected_detector_version},
        "coordinates_finite": finite,
        # pre-labels must be valid; a degenerate candidate is only a warning because the
        # candidate filter drops zero-area boxes
        "prelabel_boxes_out_of_image_or_degenerate": int(
            (out_of_bounds & predictions["is_prelabel"]).sum()
        ),
        "candidate_boxes_out_of_image_or_degenerate_warning": int(
            (out_of_bounds & ~predictions["is_prelabel"]).sum()
        ),
        "class_ids_valid": bool(predictions["class_id"].between(0, len(BDD_CLASSES) - 1).all()),
        "prelabel_flag_matches_threshold": bool(prelabel_rule.all()),
        "minimum_confidence_at_least_store_threshold": bool(
            predictions["confidence"].min() >= store_threshold - 1e-6
        ),
        "duplicated_prediction_ids": int(predictions.duplicated(["image_id", "pred_id"]).sum()),
    }


def audit_ground_truth(ground_truth: pd.DataFrame, split_manifest: pd.DataFrame) -> dict:
    manifest_ids = set(split_manifest["image_id"])
    rows = ground_truth[ground_truth["image_id"].isin(manifest_ids)]
    sizes = split_manifest.set_index("image_id")[["width", "height"]]
    joined = rows.join(sizes, on="image_id")
    invalid = (
        (joined["x2"] <= joined["x1"])
        | (joined["y2"] <= joined["y1"])
        | (joined["x1"] < -COORDINATE_SLACK_PIXELS)
        | (joined["y2"] > joined["height"] + COORDINATE_SLACK_PIXELS)
        | (joined["x2"] > joined["width"] + COORDINATE_SLACK_PIXELS)
    )
    return {
        "rows": int(len(rows)),
        "images_with_ground_truth": int(rows["image_id"].nunique()),
        "images_without_ground_truth": len(manifest_ids - set(rows["image_id"])),
        "invalid_boxes": int(invalid.sum()),
        "class_ids_valid": bool(rows["class_id"].between(0, len(BDD_CLASSES) - 1).all()),
        "duplicated_box_indices": int(rows.duplicated(["image_id", "box_index"]).sum()),
    }


def audit_detector_exposure() -> dict:
    from alce.detectors.train import DETECTOR_SPLITS

    return {
        "detector_training_splits_in_code": list(DETECTOR_SPLITS),
        "detector_sees_only_detector_splits": set(DETECTOR_SPLITS)
        == {"detector_train", "detector_val"},
    }


def audit_failures(report: dict) -> list[str]:
    """Human-readable list of failed checks (empty = audit passed)."""
    failures = []
    manifest = report["manifest"]
    if not manifest["split_sha256_matches_configuration"]:
        failures.append("split sha256 differs from configs/dataset.yaml")
    if manifest["split_integrity"] != "ok":
        failures.append(manifest["split_integrity"])
    for key in (
        "detector_estimator_shared_images",
        "detector_estimator_shared_groups",
        "detector_estimator_shared_sha256",
    ):
        if manifest[key]:
            failures.append(f"{key} = {manifest[key]}")
    for group, splits in manifest["groups_spanning_several_splits_including_excluded"].items():
        if len(set(splits) - {"excluded"}) > 1:
            failures.append(f"group {group} spans {splits}")
    if not report["detector"]["weights_sha256_matches"]:
        failures.append("detector weights sha256 mismatch")
    if not report["detector_exposure"]["detector_sees_only_detector_splits"]:
        failures.append("detector training splits changed")
    for split_name, values in report["predictions"].items():
        for key in (
            "detector_version_matches_weights",
            "coordinates_finite",
            "class_ids_valid",
            "prelabel_flag_matches_threshold",
            "minimum_confidence_at_least_store_threshold",
        ):
            if not values[key]:
                failures.append(f"predictions {split_name}: {key} failed")
        for key in (
            "prediction_images_outside_split",
            "prelabel_boxes_out_of_image_or_degenerate",
            "duplicated_prediction_ids",
        ):
            if values[key]:
                failures.append(f"predictions {split_name}: {key} = {values[key]}")
    for split_name, values in report["ground_truth"].items():
        if values["invalid_boxes"] or values["duplicated_box_indices"]:
            failures.append(f"ground truth {split_name}: invalid or duplicated boxes")
        if not values["class_ids_valid"]:
            failures.append(f"ground truth {split_name}: invalid class id")
    return failures
