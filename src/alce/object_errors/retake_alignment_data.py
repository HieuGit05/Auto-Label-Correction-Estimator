"""P4.2 S2 / S2B inputs: pooled box features for the visual verifier and image-level visual
features for the hurdle count model, from the cached DINOv3 PCA-64 patch maps (one pass per
split), plus the pre-training data check (IoU distribution, background supervision quality).

Outputs (data/derived/v5/p4_2, atomic per split):
  verifier/<split>.index.parquet   one row per box: image_id, kind (ground_truth / prelabel /
                                   candidate), key (box_index or pred_id), class_id, confidence,
                                   best_iou, content_label, iou_target (labels offline only)
  verifier/<split>.features.npy    float16 (rows, 6k + 5)
  hurdle/<split>.parquet           image_id + uncovered / image visual features
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from alce.configuration import load_configuration, resolve_path
from alce.object_errors.aggregation_experiment import _round
from alce.object_errors.commands import (
    _read_ground_truth,
    _read_manifest,
    git_commit,
    v5_experiment_path,
    write_json,
)
from alce.object_errors.hurdle_count import uncovered_visual_features, visual_columns
from alce.object_errors.visual_verifier import (
    BACKGROUND,
    NO_LABEL,
    SupervisionRules,
    natural_box_labels,
    pooled_box_features,
)

BOX = ["x1", "y1", "x2", "y2"]


def _log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


def verifier_settings() -> dict:
    return load_configuration("v5/verifier")


def p4_2_data_directory(*parts: str):
    return resolve_path("data").joinpath("derived", "v5", "p4_2", *parts)


def supervision_rules(settings: dict) -> SupervisionRules:
    values = settings["supervision"]
    return SupervisionRules(
        float(values["content_minimum_iou"]),
        float(values["background_maximum_iou"]),
        float(values["exclude_prelabel_confidence_from"]),
    )


def kept_boxes(predictions: pd.DataFrame) -> pd.DataFrame:
    """Pre-labels and kept candidates (GT-free), as seen by B2."""
    from alce.object_errors.box_features import prediction_boxes
    from alce.object_errors.candidate_preprocessing import CandidateFilterParameters

    threshold = float(load_configuration("detector")["predict"]["prelabel_confidence_threshold"])
    filter_parameters = CandidateFilterParameters.from_mapping(
        load_configuration("v5/targets")["candidates"]
    )
    return prediction_boxes(predictions, threshold, filter_parameters)


def build_split(split: str, settings: dict, overwrite: bool = False) -> dict:
    from alce.object_errors.heads_experiment import feature_store
    from alce.pipeline import load_predictions

    verifier_directory = p4_2_data_directory("verifier")
    hurdle_directory = p4_2_data_directory("hurdle")
    index_path = verifier_directory / f"{split}.index.parquet"
    features_path = verifier_directory / f"{split}.features.npy"
    hurdle_path = hurdle_directory / f"{split}.parquet"
    if not overwrite and index_path.is_file() and features_path.is_file() and hurdle_path.is_file():
        return {"split": split, "cached": True}
    rules = supervision_rules(settings)
    store = feature_store()
    images = store.split_images(split)
    sizes = _read_manifest().set_index("image_id")[["width", "height"]]
    predictions = load_predictions(split)
    threshold = float(load_configuration("detector")["predict"]["prelabel_confidence_threshold"])
    predictions_by_image = dict(tuple(predictions.groupby("image_id")))
    kept = kept_boxes(predictions)
    kept_by_image = dict(tuple(kept.groupby("image_id")))
    truth = _read_ground_truth()
    truth_by_image = dict(
        tuple(truth[truth["image_id"].isin(set(images["image_id"]))].groupby("image_id"))
    )
    gt_target = float(settings["supervision"]["ground_truth_iou_target"])
    index_parts, feature_parts, hurdle_rows = [], [], []
    started = time.time()
    for part, part_images in images.groupby("part", sort=True):
        maps = store.maps(part_images["image_id"])
        for position, image_id in enumerate(part_images["image_id"]):
            patches = maps[position]
            width, height = float(sizes.at[image_id, "width"]), float(sizes.at[image_id, "height"])
            image_truth = truth_by_image.get(image_id)
            truth_boxes = (
                image_truth[BOX].to_numpy(float) if image_truth is not None else np.zeros((0, 4))
            )
            truth_classes = (
                image_truth["class_id"].to_numpy(int) if image_truth is not None else np.zeros(0)
            )
            rows = predictions_by_image.get(image_id)
            if rows is not None and len(rows):
                boxes = rows[BOX].to_numpy(float)
                is_prelabel = rows["confidence"].to_numpy(float) >= threshold
                content, target, best = natural_box_labels(
                    boxes,
                    is_prelabel,
                    rows["confidence"].to_numpy(float),
                    truth_boxes,
                    truth_classes,
                    rules,
                )
                index_parts.append(
                    pd.DataFrame(
                        {
                            "image_id": image_id,
                            "kind": np.where(is_prelabel, "prelabel", "candidate"),
                            "key": rows["pred_id"].to_numpy(np.int64),
                            "class_id": rows["class_id"].to_numpy(int),
                            "confidence": rows["confidence"].to_numpy(float),
                            "best_iou": best,
                            "content_label": content,
                            "iou_target": target,
                        }
                    )
                )
                feature_parts.append(pooled_box_features(patches, boxes, width, height))
            if len(truth_boxes):
                index_parts.append(
                    pd.DataFrame(
                        {
                            "image_id": image_id,
                            "kind": "ground_truth",
                            "key": image_truth["box_index"].to_numpy(np.int64),
                            "class_id": truth_classes,
                            "confidence": np.nan,
                            "best_iou": 1.0,
                            "content_label": truth_classes,
                            "iou_target": gt_target,
                        }
                    )
                )
                feature_parts.append(pooled_box_features(patches, truth_boxes, width, height))
            covering = kept_by_image.get(image_id)
            hurdle_rows.append(
                uncovered_visual_features(
                    patches,
                    covering[BOX].to_numpy(float) if covering is not None else np.zeros((0, 4)),
                    width,
                    height,
                )
            )
        _log(f"{split} {part}: {len(part_images)} images ({time.time() - started:.0f} s)")
    index = pd.concat(index_parts, ignore_index=True)
    features = np.concatenate(feature_parts).astype(np.float16)
    if len(index) != len(features):
        raise ValueError("verifier index and features do not align")
    component_count = store.maps(images["image_id"][:1]).shape[-1]
    hurdle = pd.DataFrame(np.vstack(hurdle_rows), columns=visual_columns(component_count))
    hurdle.insert(0, "image_id", images["image_id"].to_numpy())
    verifier_directory.mkdir(parents=True, exist_ok=True)
    hurdle_directory.mkdir(parents=True, exist_ok=True)
    for frame, path in ((index, index_path), (hurdle, hurdle_path)):
        temporary = path.with_suffix(".tmp")
        frame.to_parquet(temporary, index=False)
        temporary.replace(path)
    temporary = features_path.with_name(features_path.stem + ".tmp.npy")
    np.save(temporary, features)
    temporary.replace(features_path)
    return {
        "split": split,
        "boxes": int(len(index)),
        "images": int(len(images)),
        "seconds": round(time.time() - started, 1),
    }


def load_split(split: str) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    directory = p4_2_data_directory("verifier")
    return (
        pd.read_parquet(directory / f"{split}.index.parquet"),
        np.load(directory / f"{split}.features.npy", mmap_mode="r"),
        pd.read_parquet(p4_2_data_directory("hurdle", f"{split}.parquet")),
    )


# --- pre-training data check ----------------------------------------------------------------------


def data_check(settings: dict) -> dict:
    """IoU distribution and background supervision of the training rows (before any fit)."""
    from alce.data.schema import BDD_CLASSES

    index, _, _ = load_split("estimator_train")
    rules = supervision_rules(settings)
    natural = index[index["kind"] != "ground_truth"]
    report = {"split": "estimator_train", "rows_by_kind": index["kind"].value_counts().to_dict()}
    iou_edges = [0.0, 0.1, 0.3, 0.5, 0.7, 0.85, 1.01]
    report["best_iou_distribution"] = {
        kind: {
            f"[{low}, {high})": _round(
                ((rows["best_iou"] >= low) & (rows["best_iou"] < high)).mean()
            )
            for low, high in zip(iou_edges[:-1], iou_edges[1:], strict=True)
        }
        for kind, rows in natural.groupby("kind")
    }
    with_target = natural[natural["iou_target"].notna()]
    report["iou_target_rows"] = {
        "natural": int(len(with_target)),
        "share_below_0.5": _round((with_target["iou_target"] < 0.5).mean()),
        "share_0.1_to_0.5": _round(
            ((with_target["iou_target"] >= 0.1) & (with_target["iou_target"] < 0.5)).mean()
        ),
        "ground_truth_rows_target_1": int((index["kind"] == "ground_truth").sum()),
    }
    labels = index["content_label"]
    report["content_labels"] = {
        **{BDD_CLASSES[c]: int((labels == c).sum()) for c in range(BACKGROUND)},
        "background": int((labels == BACKGROUND).sum()),
        "unlabelled": int((labels == NO_LABEL).sum()),
    }
    background = natural[natural["content_label"] == BACKGROUND]
    confidence_edges = [0.05, 0.1, 0.15, 0.25, 0.5, 1.01]
    report["background_by_kind_and_confidence"] = {
        kind: {
            f"[{low}, {high})": int(
                ((rows["confidence"] >= low) & (rows["confidence"] < high)).sum()
            )
            for low, high in zip(confidence_edges[:-1], confidence_edges[1:], strict=True)
        }
        for kind, rows in background.groupby("kind")
    }
    excluded = natural[
        (natural["kind"] == "prelabel")
        & (natural["confidence"] >= rules.exclude_prelabel_confidence_from)
        & (natural["best_iou"] < rules.background_maximum_iou)
    ]
    report["excluded_confident_unmatched_prelabels"] = int(len(excluded))
    report["delete_audit_reference"] = _audit_reference()
    report["note"] = (
        "Computed before the verifier is fit. Background = natural detector boxes with IoU < "
        f"{rules.background_maximum_iou} to every GT box, excluding pre-labels with confidence >= "
        f"{rules.exclude_prelabel_confidence_from}. The audit reference is the P4 AI visual review "
        "of 40 DELETE boxes (not a human audit; GT unchanged): it estimates how often unmatched "
        "boxes are unlabelled objects, per sampling stratum."
    )
    return report


def _audit_reference() -> dict:
    path = v5_experiment_path("p4", "delete_audit", "delete_audit_sample.csv")
    if not path.is_file():
        return {"available": False}
    sample = pd.read_csv(path)
    stratum = next((c for c in ("sample_kind", "stratum") if c in sample.columns), None)
    category = "ai_review_category"
    if category not in sample.columns:
        return {"available": False, "columns": list(sample.columns)}
    if stratum is None:
        return {"available": True, "categories": sample[category].value_counts().to_dict()}
    return {
        "available": True,
        "categories_by_stratum": {
            str(name): rows[category].value_counts().to_dict()
            for name, rows in sample.groupby(stratum)
        },
        "confidence_by_stratum": {
            str(name): _round(rows["confidence"].mean())
            for name, rows in sample.groupby(stratum)
            if "confidence" in rows
        },
    }


def run_build_features(overwrite: bool = False) -> dict:
    settings = verifier_settings()
    results = [build_split(split, settings, overwrite) for split in settings["splits"]]
    report = {
        "version": settings["version"],
        "git_commit": git_commit(),
        "splits": results,
        "data_check": data_check(settings),
    }
    write_json(report, v5_experiment_path("p4_2", "verifier_data_check.json"))
    return report
