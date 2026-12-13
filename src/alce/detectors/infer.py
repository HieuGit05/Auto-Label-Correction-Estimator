"""Batch pre-labels from the fine-tuned YOLO26s -> predictions.parquet (PROJECT_PLAN §6.1, §7.1).

Boxes are in original-image pixels (Ultralytics rescales them). Every box with confidence
>= store threshold is stored; `is_prelabel` marks the locked pre-label threshold. Only the
public results API is used (boxes, confidence, class); no logits or raw proposals.

Resumable: images are processed in parts of `rows_per_part` images, one parquet file per
part; finished parts are skipped on restart (`--shard i/N` splits the image list).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as parquet

from alce.data.schema import BDD_CLASSES, PREDICTIONS_SCHEMA


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_weight_checksum(weights_path: Path, expected_sha256: str) -> None:
    actual = file_sha256(weights_path)
    if actual != expected_sha256:
        raise ValueError(f"{weights_path}: sha256 {actual} != expected {expected_sha256}")


def detector_version_of(weights_path: Path) -> str:
    """Short, stable id of a checkpoint: first 16 hex digits of its sha256."""
    return file_sha256(weights_path)[:16]


def prediction_rows(
    image_id: str,
    boxes_xyxy: np.ndarray,
    confidences: np.ndarray,
    class_ids: np.ndarray,
    prelabel_confidence_threshold: float,
    detector_version: str,
    image_width: int,
    image_height: int,
) -> pd.DataFrame:
    """Rows for one image, sorted by descending confidence, boxes clipped to the image."""
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4).copy()
    confidences = np.asarray(confidences, dtype=np.float64)
    class_ids = np.asarray(class_ids, dtype=np.float64)
    if confidences.shape != (len(boxes),) or class_ids.shape != (len(boxes),):
        raise ValueError("box, confidence and class vectors must align")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    if not (np.isfinite(confidences).all() and np.all((confidences >= 0) & (confidences <= 1))):
        raise ValueError("invalid detector confidence")
    if not np.all(
        (class_ids >= 0) & (class_ids < len(BDD_CLASSES)) & (class_ids == np.floor(class_ids))
    ):
        raise ValueError(f"class id out of range or noninteger for {len(BDD_CLASSES)} BDD classes")
    finite = np.isfinite(boxes).all(axis=1)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, image_width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, image_height)
    valid = finite & (boxes[:, 0] < boxes[:, 2]) & (boxes[:, 1] < boxes[:, 3])
    boxes, confidences, class_ids = boxes[valid], confidences[valid], class_ids[valid]
    order = np.argsort(-confidences, kind="stable")
    return pd.DataFrame(
        {
            "image_id": image_id,
            "pred_id": np.arange(len(order), dtype=np.int32),
            "x1": boxes[order, 0],
            "y1": boxes[order, 1],
            "x2": boxes[order, 2],
            "y2": boxes[order, 3],
            "class_id": class_ids[order].astype(np.int8),
            "confidence": confidences[order],
            "is_prelabel": confidences[order] >= prelabel_confidence_threshold,
            "detector_version": detector_version,
        }
    )


def to_predictions_table(frame: pd.DataFrame) -> pa.Table:
    frame = frame.reindex(columns=PREDICTIONS_SCHEMA.names)
    return pa.Table.from_pandas(frame, schema=PREDICTIONS_SCHEMA, preserve_index=False)


@dataclass(frozen=True)
class PredictionSettings:
    image_size: int
    batch_size: int
    maximum_detections: int
    store_confidence_threshold: float
    prelabel_confidence_threshold: float
    rows_per_part: int

    @classmethod
    def from_configuration(cls) -> PredictionSettings:
        from alce.configuration import load_configuration

        values = load_configuration("detector")["predict"]
        return cls(
            image_size=int(values["image_size"]),
            batch_size=int(values["batch_size"]),
            maximum_detections=int(values["maximum_detections"]),
            store_confidence_threshold=float(values["store_confidence_threshold"]),
            prelabel_confidence_threshold=float(values["prelabel_confidence_threshold"]),
            rows_per_part=int(values["rows_per_part"]),
        )


def yolo_device_of(device: str) -> str:
    """Torch-style device ("cpu", "cuda", "cuda:1") -> Ultralytics device ("cpu", "0", "1")."""
    if not device.startswith("cuda"):
        return device
    return device.split(":", 1)[1] if ":" in device else "0"


class YoloDetector:
    """Fine-tuned YOLO26s -> prediction rows, with the stored settings of `predict-detector`.
    `run_detector` and the serving API both call it, so served pre-labels match stored ones."""

    def __init__(self, weights_path: Path, settings: PredictionSettings, device: str = "0"):
        from ultralytics import YOLO

        self.settings = settings
        self.device = device
        self.detector_version = detector_version_of(weights_path)
        self.model = YOLO(str(weights_path))

    def __call__(self, image_paths: Sequence[Path], image_ids: Sequence[str]) -> list[pd.DataFrame]:
        settings = self.settings
        results = self.model.predict(
            [str(path) for path in image_paths],
            imgsz=settings.image_size,
            conf=settings.store_confidence_threshold,
            max_det=settings.maximum_detections,
            device=self.device,
            verbose=False,
        )
        frames = []
        for image_id, result in zip(image_ids, results, strict=True):
            height, width = result.orig_shape
            frames.append(
                prediction_rows(
                    image_id,
                    result.boxes.xyxy.cpu().numpy(),
                    result.boxes.conf.cpu().numpy(),
                    result.boxes.cls.cpu().numpy(),
                    settings.prelabel_confidence_threshold,
                    self.detector_version,
                    width,
                    height,
                )
            )
        return frames


def run_detector(
    weights_path: Path,
    image_paths: Sequence[Path],
    settings: PredictionSettings,
    output_directory: Path,
    device: str = "0",
    part_prefix: str = "part",
    show_progress: bool = False,
) -> list[Path]:
    """Predict in parts; returns all part files (existing ones are kept, not recomputed)."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    detector = YoloDetector(weights_path, settings, device)
    paths = [Path(path) for path in image_paths]
    part_files = []
    for part_index, start in enumerate(range(0, len(paths), settings.rows_per_part)):
        part_file = output_directory / f"{part_prefix}-{part_index:05d}.parquet"
        part_files.append(part_file)
        if part_file.exists():
            continue
        frames = []
        part_paths = paths[start : start + settings.rows_per_part]
        for batch_start in range(0, len(part_paths), settings.batch_size):
            batch = part_paths[batch_start : batch_start + settings.batch_size]
            frames += detector(batch, [path.stem for path in batch])
        frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        temporary = part_file.with_suffix(".tmp")
        parquet.write_table(to_predictions_table(frame), temporary)
        temporary.replace(part_file)  # a crash never leaves a half-written part
        if show_progress:
            print(f"predicted {min(start + settings.rows_per_part, len(paths))}/{len(paths)}")
    return part_files


def read_parts(directory: Path, pattern: str = "*.parquet") -> pd.DataFrame:
    files = sorted(Path(directory).glob(pattern))
    if not files:
        raise FileNotFoundError(f"no parquet parts in {directory}")
    return pd.concat([parquet.read_table(file).to_pandas() for file in files], ignore_index=True)


def prelabels_only(predictions: pd.DataFrame) -> pd.DataFrame:
    return predictions[predictions["is_prelabel"]].reset_index(drop=True)
