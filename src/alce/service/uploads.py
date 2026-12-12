"""Validation and normalization of one uploaded image, shared by the V3 and V5 APIs.

Size limit, JPEG / PNG only, readable by PIL. EXIF-oriented images are transposed once so that
the detector, the browser and CVAT share the same pixel axes; other files stay byte-for-byte.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

MAXIMUM_UPLOAD_BYTES = 25 * 1024 * 1024
IMAGE_FORMATS = {"JPEG": ".jpg", "PNG": ".png"}
EXIF_ORIENTATION_TAG = 274
TRANSPOSED_ORIENTATIONS = (2, 3, 4, 5, 6, 7, 8)


@dataclass(frozen=True)
class ValidatedImage:
    content: bytes
    image_format: str
    size: tuple[int, int]


def safe_image_id(file_name: str | None, fallback: str) -> str:
    stem = Path(file_name or "").stem
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", stem)[:80]
    return cleaned or fallback


def read_uploaded_image(image: UploadFile) -> ValidatedImage:
    """Raise HTTP 413 / 400 / 415 for a too large, unreadable or unsupported file."""
    content = image.file.read(MAXIMUM_UPLOAD_BYTES + 1)
    if len(content) > MAXIMUM_UPLOAD_BYTES:
        raise HTTPException(413, "image larger than 25 MB")
    try:
        with Image.open(io.BytesIO(content)) as opened:
            image_format = opened.format
            size = opened.size
            opened.verify()
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(400, "not a readable image") from error
    if image_format not in IMAGE_FORMATS:
        raise HTTPException(415, f"only JPEG or PNG, got {image_format}")
    return ValidatedImage(content, image_format, size)


def write_normalized_image(image: ValidatedImage, directory: Path, stem: str = "image"):
    """Write the image into `directory`; returns (path, (width, height)) after orientation."""
    with Image.open(io.BytesIO(image.content)) as decoded:
        if decoded.getexif().get(EXIF_ORIENTATION_TAG, 1) in TRANSPOSED_ORIENTATIONS:
            normalized = ImageOps.exif_transpose(decoded).convert("RGB")
            path = Path(directory) / f"{stem}.png"
            normalized.save(path)
            return path, normalized.size
    path = Path(directory) / (stem + IMAGE_FORMATS[image.image_format])
    path.write_bytes(image.content)
    return path, image.size
