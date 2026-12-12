"""P4 visual audit of pre-labels the supervision marks DELETE (estimator_val).

Two samples, drawn with a fixed seed: boxes with high detector confidence (the suspicious case:
a confident detection that the matching calls false) and a random sample of all DELETE boxes
(guards against selection bias). Each picture shows a crop around the audited box (red) with
every GT box (green, class) and every other pre-label (yellow), plus the whole image. The review
categories are filled in by an AI reviewer looking at the pictures; this is NOT a human
annotation and the GT is never changed here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from alce.data.schema import BDD_CLASSES
from alce.object_errors.commands import (
    _read_ground_truth,
    _read_manifest,
    load_supervision_tables,
    local_image_path,
    v5_experiment_path,
)

REVIEW_CATEGORIES = (
    "ground_truth_missing",  # a real object the GT does not label -> the DELETE label is wrong
    "matching_error",  # the object is labelled, but the matching failed to pair it
    "true_false_positive",  # nothing (or no object of a labelled class) there
    "duplicate",  # a second box on an object that already has a matched pre-label
    "ambiguous",  # cannot be decided from the picture
)


def sample_delete_boxes(prelabel_errors: pd.DataFrame, settings: dict, seed: int) -> pd.DataFrame:
    deleted = prelabel_errors[prelabel_errors["needs_delete"].astype(bool)].reset_index(drop=True)
    generator = np.random.default_rng(seed)
    high = deleted[deleted["confidence"] >= float(settings["high_confidence_minimum"])]
    high_rows = generator.choice(
        high.index.to_numpy(),
        size=min(int(settings["high_confidence_boxes"]), len(high)),
        replace=False,
    )
    rest = deleted.index.difference(high_rows).to_numpy()
    random_rows = generator.choice(
        rest, size=min(int(settings["random_boxes"]), len(rest)), replace=False
    )
    chosen = pd.concat(
        [
            deleted.loc[np.sort(high_rows)].assign(sample_kind="high_confidence"),
            deleted.loc[np.sort(random_rows)].assign(sample_kind="random"),
        ],
        ignore_index=True,
    )
    chosen["high_confidence_pool"] = len(high)
    chosen["delete_pool"] = len(deleted)
    return chosen


def draw_audit_picture(
    image_path: Path,
    audited: pd.Series,
    prelabels: pd.DataFrame,
    ground_truth: pd.DataFrame,
    margin: int,
    output_path: Path,
) -> None:
    from PIL import Image, ImageDraw

    image = Image.open(image_path).convert("RGB")
    left = max(0, int(audited["x1"]) - margin)
    top = max(0, int(audited["y1"]) - margin)
    right = min(image.width, int(audited["x2"]) + margin)
    bottom = min(image.height, int(audited["y2"]) + margin)

    def draw_boxes(canvas, offset_x, offset_y, scale, label=True):
        draw = ImageDraw.Draw(canvas)
        for row in ground_truth.itertuples():
            box = [(row.x1 - offset_x) * scale, (row.y1 - offset_y) * scale,
                   (row.x2 - offset_x) * scale, (row.y2 - offset_y) * scale]  # fmt: skip
            draw.rectangle(box, outline=(0, 230, 0), width=2)
            if label:
                draw.text(
                    (box[0], max(0, box[1] - 11)), BDD_CLASSES[row.class_id], fill=(0, 230, 0)
                )
        for row in prelabels.itertuples():
            if row.pred_id == audited["pred_id"]:
                continue
            box = [(row.x1 - offset_x) * scale, (row.y1 - offset_y) * scale,
                   (row.x2 - offset_x) * scale, (row.y2 - offset_y) * scale]  # fmt: skip
            draw.rectangle(box, outline=(255, 220, 0), width=1)
        box = [(audited["x1"] - offset_x) * scale, (audited["y1"] - offset_y) * scale,
               (audited["x2"] - offset_x) * scale, (audited["y2"] - offset_y) * scale]  # fmt: skip
        draw.rectangle(box, outline=(255, 0, 0), width=3)

    crop = image.crop((left, top, right, bottom))
    crop_scale = 480 / max(crop.height, 1)
    crop = crop.resize((max(1, round(crop.width * crop_scale)), 480))
    draw_boxes(crop, left, top, crop_scale)
    whole_scale = 854 / image.width
    whole = image.resize((854, round(image.height * whole_scale)))
    draw_boxes(whole, 0, 0, whole_scale, label=False)
    header = 40
    canvas = Image.new(
        "RGB", (crop.width + whole.width + 10, max(crop.height, whole.height) + header), (20,) * 3
    )
    canvas.paste(crop, (0, header))
    canvas.paste(whole, (crop.width + 10, header))
    text = ImageDraw.Draw(canvas)
    text.text(
        (6, 4),
        f"{audited['image_id']} pred {audited['pred_id']}  {BDD_CLASSES[audited['class_id']]} "
        f"conf {audited['confidence']:.2f}  reason {audited['delete_reason']}  max IoU GT "
        f"{audited['maximum_iou_with_ground_truth']:.2f}  sample {audited['sample_kind']}",
        fill=(255, 255, 255),
    )
    text.text(
        (6, 22),
        "red = audited DELETE box, green = GT (class), yellow = other pre-labels",
        fill=(200, 200, 200),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=92)


def run_delete_audit(fetch_missing: bool) -> pd.DataFrame:
    from alce.configuration import resolve_path
    from alce.object_errors.head_scoring import aggregation_settings
    from alce.object_errors.visualization import fetch_images_from_kaggle

    settings = aggregation_settings()
    values = settings["delete_audit"]
    split = values["split"]
    if split != "estimator_val":
        raise ValueError("the DELETE audit is defined on estimator_val only")
    tables = load_supervision_tables(split)
    chosen = sample_delete_boxes(tables["prelabel_errors"], values, int(settings["seed"]))
    manifest = _read_manifest().set_index("image_id")
    rows = manifest.loc[chosen["image_id"].unique()].reset_index()
    if fetch_missing:
        fetch_images_from_kaggle(rows, resolve_path("bdd_images_train"))
    ground_truth = _read_ground_truth()
    output = v5_experiment_path("p4", "delete_audit")
    pictures = []
    for position, audited in chosen.iterrows():
        image_path = local_image_path(manifest.at[audited["image_id"], "path"])
        if not image_path.is_file():
            raise FileNotFoundError(f"{image_path} missing: use --fetch-missing")
        name = (
            f"{position:02d}_{audited['sample_kind']}_{audited['image_id']}_"
            f"{audited['pred_id']}.jpg"
        )
        draw_audit_picture(
            image_path,
            audited,
            tables["prelabel_errors"][tables["prelabel_errors"]["image_id"] == audited["image_id"]],
            ground_truth[ground_truth["image_id"] == audited["image_id"]],
            int(values["crop_margin_pixels"]),
            output / name,
        )
        pictures.append(name)
    sample = chosen[
        [
            "sample_kind",
            "image_id",
            "pred_id",
            "class_id",
            "confidence",
            "size_bucket",
            "delete_reason",
            "is_duplicate",
            "duplicate_kind",
            "maximum_iou_with_ground_truth",
            "high_confidence_pool",
            "delete_pool",
        ]
    ].assign(
        class_name=lambda frame: [BDD_CLASSES[c] for c in frame["class_id"]],
        picture=pictures,
        ai_review_category="",
        ai_review_note="",
    )
    path = output / "delete_audit_sample.csv"
    if path.is_file():
        raise FileExistsError(f"{path} exists: it may hold review results, not overwritten")
    sample.to_csv(path, index=False)
    return sample
