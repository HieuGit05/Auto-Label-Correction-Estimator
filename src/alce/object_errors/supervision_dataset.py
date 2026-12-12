"""Build the V5 error supervision dataset for one split (offline: reads GT).

Writes under <data>/derived/v5/error_supervision/<split>/:
  prelabel_errors.parquet  candidates.parquet  missing_objects.parquet  image_summary.parquet
  build_manifest.json      (config hash, source row counts, identity check result)
Every image of the split gets a summary row, also images without any prediction.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as parquet

from alce.object_errors.object_targets import (
    ErrorSupervisionParameters,
    build_image_error_supervision,
    check_summary_identities,
)

TABLE_NAMES = ("prelabel_errors", "candidates", "missing_objects", "image_summary")
PREDICTION_COLUMNS = ["pred_id", "x1", "y1", "x2", "y2", "class_id", "confidence", "is_prelabel"]
GROUND_TRUTH_COLUMNS = ["box_index", "x1", "y1", "x2", "y2", "class_id", "occluded", "truncated"]

NULLABLE_INTEGER_COLUMNS = {
    "prelabel_errors": ("gt_box_index", "gt_class_id"),
    "candidates": ("suppressed_by_pred_id", "assigned_gt_box_index"),
    "missing_objects": ("assigned_candidate_pred_id",),
}
NULLABLE_BOOLEAN_COLUMNS = {"missing_objects": ("assigned_candidate_same_class",)}


def parameters_hash(parameters: ErrorSupervisionParameters) -> str:
    text = json.dumps(asdict(parameters), sort_keys=True, default=_sorted_list)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _sorted_list(value):
    if isinstance(value, frozenset | set):
        return sorted(value)
    return str(value)


def build_split_error_supervision(
    split_manifest: pd.DataFrame,
    predictions: pd.DataFrame,
    ground_truth: pd.DataFrame,
    parameters: ErrorSupervisionParameters,
) -> tuple[dict[str, pd.DataFrame], list[tuple[str, list[str]]]]:
    """Tables for the images of `split_manifest` and the identity violations found."""
    prediction_rows = predictions.groupby("image_id").indices
    ground_truth_rows = ground_truth.groupby("image_id").indices
    empty_predictions = predictions.iloc[:0][PREDICTION_COLUMNS]
    empty_ground_truth = ground_truth.iloc[:0][GROUND_TRUTH_COLUMNS]
    collected = {name: [] for name in TABLE_NAMES}
    violations = []
    for image in split_manifest.itertuples(index=False):
        image_predictions = (
            predictions.iloc[prediction_rows[image.image_id]][PREDICTION_COLUMNS]
            if image.image_id in prediction_rows
            else empty_predictions
        )
        image_ground_truth = (
            ground_truth.iloc[ground_truth_rows[image.image_id]][GROUND_TRUTH_COLUMNS]
            if image.image_id in ground_truth_rows
            else empty_ground_truth
        )
        result = build_image_error_supervision(
            image.image_id, image_predictions, image_ground_truth, parameters
        )
        problems = check_summary_identities(result.summary)
        if problems:
            violations.append((image.image_id, problems))
        collected["prelabel_errors"].extend(result.prelabel_rows)
        collected["candidates"].extend(result.candidate_rows)
        collected["missing_objects"].extend(result.missing_rows)
        collected["image_summary"].append(
            {
                **result.summary,
                "split": image.split,
                "group_id": image.group_id,
                "time_of_day": image.time_of_day,
                "weather": image.weather,
                "scene": image.scene,
            }
        )
    tables = {name: _typed(name, pd.DataFrame(rows)) for name, rows in collected.items()}
    return tables, violations


def _typed(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    for column in NULLABLE_INTEGER_COLUMNS.get(name, ()):
        if column in frame:
            frame[column] = frame[column].astype("Int64")
    for column in NULLABLE_BOOLEAN_COLUMNS.get(name, ()):
        if column in frame:
            frame[column] = frame[column].astype("boolean")
    return frame


def write_split_tables(
    tables: dict[str, pd.DataFrame], directory: Path, build_manifest: dict
) -> None:
    """Atomic writes: each table goes to a temporary file first; the manifest comes last, so
    a complete manifest means a complete split."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        path = directory / f"{name}.parquet"
        temporary = path.with_suffix(".tmp")
        parquet.write_table(pa.Table.from_pandas(frame, preserve_index=False), temporary)
        temporary.replace(path)
    manifest_path = directory / "build_manifest.json"
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(build_manifest, indent=1, default=str), encoding="utf-8")
    temporary.replace(manifest_path)


def split_is_built(directory: Path, configuration_hash: str) -> bool:
    manifest_path = directory / "build_manifest.json"
    if not manifest_path.is_file():
        return False
    stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    return stored.get("parameters_hash") == configuration_hash and all(
        (directory / f"{name}.parquet").is_file() for name in TABLE_NAMES
    )


def read_split_tables(directory: Path, names=TABLE_NAMES) -> dict[str, pd.DataFrame]:
    return {name: parquet.read_table(directory / f"{name}.parquet").to_pandas() for name in names}
