"""Pictures that let a person check the error supervision by eye (estimator_val only).

Left panel: pre-labels coloured by operation, missed GT objects by group.
Right panel: low-confidence candidates before / after filtering, positives, missed GT objects.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path, PurePosixPath

import pandas as pd

from alce.data.schema import BDD_CLASSES
from alce.object_errors.object_targets import (
    BOX_COLUMNS,
    DELETE_DUPLICATE,
    DELETE_OVERLAPS_GROUND_TRUTH,
    DUPLICATE_CROSS_CLASS,
    MISSING_CANDIDATE,
    MISSING_CONTESTED,
    MISSING_INTERMEDIATE,
    MISSING_NO_CANDIDATE,
    OPERATION_KEEP,
    OPERATION_RELABEL,
    OPERATION_RESIZE,
    OPERATION_RESIZE_RELABEL,
)

KAGGLE_BDD_DATASET = "solesensei/solesensei_bdd100k"
KAGGLE_DATASET_FOLDER = "solesensei_bdd100k"

PRELABEL_COLOURS = {
    OPERATION_KEEP: (0, 200, 0),
    OPERATION_RESIZE: (255, 150, 0),
    OPERATION_RELABEL: (40, 120, 255),
    OPERATION_RESIZE_RELABEL: (170, 60, 255),
}
DELETE_COLOURS = {
    DELETE_DUPLICATE: (255, 0, 255),
    DELETE_OVERLAPS_GROUND_TRUTH: (255, 80, 80),
    "background": (220, 0, 0),
}
MISSING_COLOURS = {
    MISSING_CANDIDATE: (255, 255, 0),
    MISSING_CONTESTED: (255, 200, 0),
    MISSING_INTERMEDIATE: (0, 255, 255),
    MISSING_NO_CANDIDATE: (255, 255, 255),
}
CANDIDATE_COLOURS = {
    "overlaps_prelabel": (130, 0, 0),
    "zero_area": (60, 60, 60),
    "suppressed_by_nms": (120, 120, 120),
    "kept": (140, 255, 140),
}
SHORT_CLASS = {
    "pedestrian": "ped",
    "rider": "rid",
    "car": "car",
    "truck": "trk",
    "bus": "bus",
    "train": "trn",
    "motorcycle": "mot",
    "bicycle": "bic",
    "traffic light": "lgt",
    "traffic sign": "sgn",
}


def kaggle_relative_path(manifest_path: str) -> str:
    """'/kaggle/input/datasets/solesensei/solesensei_bdd100k/bdd100k/.../x.jpg' ->
    'bdd100k/.../x.jpg' (path inside the Kaggle dataset)."""
    parts = PurePosixPath(manifest_path).parts
    if KAGGLE_DATASET_FOLDER not in parts:
        raise ValueError(f"not a path of {KAGGLE_BDD_DATASET}: {manifest_path}")
    return str(PurePosixPath(*parts[parts.index(KAGGLE_DATASET_FOLDER) + 1 :]))


def fetch_images_from_kaggle(manifest_rows: pd.DataFrame, destination: Path) -> list[Path]:
    """Download the listed images (only those not yet in `destination`) with the Kaggle CLI.
    Each file goes to a fresh temporary folder first, then is moved by its plain file name."""
    destination.mkdir(parents=True, exist_ok=True)
    paths = []
    for row in manifest_rows.itertuples(index=False):
        name = PurePosixPath(row.path).name
        target = destination / name
        if not target.is_file():
            with tempfile.TemporaryDirectory() as temporary:
                subprocess.run(
                    [
                        "kaggle",
                        "datasets",
                        "download",
                        KAGGLE_BDD_DATASET,
                        "-f",
                        kaggle_relative_path(row.path),
                        "-p",
                        temporary,
                        "--quiet",
                    ],
                    check=True,
                    capture_output=True,
                )
                found = list(Path(temporary).rglob(name))
                if not found:
                    raise FileNotFoundError(f"Kaggle download did not produce {name}")
                shutil.move(str(found[0]), target)
        paths.append(target)
    return paths


def select_images(summary: pd.DataFrame, count: int, seed: int) -> pd.DataFrame:
    """`count` images spread over prediction-quality quintiles (same number per quintile)."""
    frame = summary.copy()
    frame["quality_quintile"] = pd.qcut(
        frame["prediction_quality_score"].rank(method="first"), 5, labels=False
    )
    per_quintile = max(1, count // 5)
    return (
        frame.groupby("quality_quintile", group_keys=False)
        .apply(lambda rows: rows.sample(min(per_quintile, len(rows)), random_state=seed))
        .sort_values("prediction_quality_score")
    )


def draw_error_supervision(
    image_path: Path,
    summary_row: pd.Series,
    prelabels: pd.DataFrame,
    candidates: pd.DataFrame,
    missing: pd.DataFrame,
    output_path: Path,
    panel_width: int = 960,
) -> None:
    from PIL import Image, ImageDraw

    image = Image.open(image_path).convert("RGB")
    scale = panel_width / image.width
    panel_height = round(image.height * scale)
    base = image.resize((panel_width, panel_height))
    left, right = base.copy(), base.copy()
    left_draw, right_draw = ImageDraw.Draw(left), ImageDraw.Draw(right)

    def scaled(row) -> list[float]:
        return [float(getattr(row, column)) * scale for column in BOX_COLUMNS]

    for row in missing.itertuples():
        colour = MISSING_COLOURS[row.missing_group]
        for draw in (left_draw, right_draw):
            draw.rectangle(scaled(row), outline=colour, width=3)
        left_draw.text(
            (row.x1 * scale, max(0, row.y1 * scale - 11)),
            f"ADD {SHORT_CLASS[BDD_CLASSES[row.class_id]]}",
            fill=colour,
        )
    for row in prelabels.itertuples():
        if row.needs_delete:
            colour, label = DELETE_COLOURS[row.delete_reason], f"DEL {row.delete_reason[:3]}"
            if row.is_duplicate:
                label = (
                    f"DEL dup-{'cross' if row.duplicate_kind == DUPLICATE_CROSS_CLASS else 'same'}"
                )
        else:
            colour = PRELABEL_COLOURS[row.operation]
            label = "" if row.operation == OPERATION_KEEP else f"{row.operation} {row.iou:.2f}"
        left_draw.rectangle(scaled(row), outline=colour, width=2)
        if label:
            left_draw.text((row.x1 * scale, row.y2 * scale + 1), label, fill=colour)
    for row in candidates.itertuples():
        colour = CANDIDATE_COLOURS[row.filter_status]
        width = 3 if row.is_missing_object else 1
        right_draw.rectangle(
            scaled(row), outline=(255, 255, 0) if row.is_missing_object else colour, width=width
        )

    header_height = 58
    canvas = Image.new("RGB", (panel_width * 2, panel_height + header_height), (20, 20, 20))
    canvas.paste(left, (0, header_height))
    canvas.paste(right, (panel_width, header_height))
    header = ImageDraw.Draw(canvas)
    s = summary_row
    header.text(
        (6, 4),
        f"{s['image_id']}  P={s['prelabel_count']} G={s['ground_truth_count']}  "
        f"DEL={s['delete_count']} (dup {s['duplicate_count']})  RESIZE={s['resize_count']}  "
        f"RELABEL={s['relabel_count']}  ADD={s['add_count']}  error objects="
        f"{s['error_object_count']}  actions={s['correction_action_count']}  "
        f"PQS={s['prediction_quality_score']:.3f}",
        fill=(255, 255, 255),
    )
    header.text(
        (6, 22),
        "LEFT pre-labels: green KEEP, orange RESIZE, blue RELABEL, purple RESIZE+RELABEL, "
        "red DEL background, light red DEL overlaps GT, magenta DEL duplicate",
        fill=(200, 200, 200),
    )
    header.text(
        (6, 40),
        "Missed GT (both panels): yellow candidate, gold contested, cyan intermediate, white no "
        "candidate | RIGHT candidates: dark red dropped (overlaps pre-label), grey NMS, light "
        "green kept, thick yellow = positive",
        fill=(200, 200, 200),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=90)
