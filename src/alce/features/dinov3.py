"""Frozen DINOv3 ViT-S/16 branch (PROJECT_PLAN §6.2): independent visual features, no boxes.

One preprocessing for training and inference: decoded RGB image -> bilinear resize of the whole
image to input_width x input_height (no crop, no padding, so no padding mask is needed) ->
ImageNet normalisation. last_hidden_state = [CLS, registers, patches]; registers are dropped,
patches are row-major over a (input_height / 16) x (input_width / 16) grid.

Global features (stored): CLS embedding, mean of patch tokens, CLS norm, patch-norm mean and
standard deviation, mean per-dimension patch variance. PCA happens later, inside each
estimator fit, on training rows only. Dense maps are pooled immediately (dense_pooling.py) and
never stored. The cache key is image sha256 + model revision + preprocessing (DINOV3_FEATURE
_VERSION and the configured size).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from alce.features.handcrafted import GROUP_SEPARATOR

DINOV3_FEATURE_VERSION = "dinov3-v1"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STANDARD_DEVIATION = np.array([0.229, 0.224, 0.225], dtype=np.float32)
GLOBAL_STATISTIC_NAMES = (
    "cls_norm",
    "patch_norm_mean",
    "patch_norm_standard_deviation",
    "patch_variance_mean",
)


def preprocess_for_dinov3(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """RGB uint8 (H, W, 3) -> (3, height, width) float32 normalised."""
    resized = Image.fromarray(np.ascontiguousarray(rgb)).resize(
        (width, height), Image.Resampling.BILINEAR
    )
    normalized = (np.asarray(resized, np.float32) / 255.0 - IMAGENET_MEAN) / (
        IMAGENET_STANDARD_DEVIATION
    )
    return np.ascontiguousarray(normalized.transpose(2, 0, 1))


def global_column_names(embedding_size: int) -> list[str]:
    prefix = f"dinov3_global{GROUP_SEPARATOR}"
    return (
        [f"{prefix}cls_{index:03d}" for index in range(embedding_size)]
        + [f"{prefix}patch_mean_{index:03d}" for index in range(embedding_size)]
        + [f"{prefix}{name}" for name in GLOBAL_STATISTIC_NAMES]
    )


def global_features(cls_token: np.ndarray, patch_tokens: np.ndarray) -> np.ndarray:
    """cls_token (D,), patch_tokens (N, D) -> 2D + 4 values."""
    patch_norms = np.linalg.norm(patch_tokens, axis=1)
    return np.concatenate(
        [
            cls_token,
            patch_tokens.mean(axis=0),
            [
                np.linalg.norm(cls_token),
                patch_norms.mean(),
                patch_norms.std(),
                patch_tokens.var(axis=0).mean(),
            ],
        ]
    ).astype(np.float32)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class DinoSettings:
    model_name: str
    revision: str
    sha256: str
    patch_size: int
    register_token_count: int
    input_width: int
    input_height: int
    batch_size: int
    rows_per_part: int

    @classmethod
    def from_configuration(cls) -> DinoSettings:
        from alce.configuration import load_configuration

        values = load_configuration("dinov3")
        return cls(**{name: values[name] for name in cls.__dataclass_fields__})

    @property
    def grid_shape(self) -> tuple[int, int]:  # (rows, columns)
        return self.input_height // self.patch_size, self.input_width // self.patch_size

    @property
    def cache_key(self) -> str:
        return (
            f"{DINOV3_FEATURE_VERSION}:{self.model_name}@{self.revision}:"
            f"{self.input_width}x{self.input_height}"
        )


class DinoRunner:
    """Frozen DINOv3 at a pinned revision; weights checked against configs/dinov3.yaml."""

    def __init__(
        self, settings: DinoSettings, device: str = "cuda", weights_directory: Path | None = None
    ) -> None:
        """weights_directory: a local copy (model.safetensors + config.json, e.g. a Kaggle
        dataset) used instead of the Hugging Face hub; the same sha256 check applies."""
        import torch
        from transformers import AutoModel

        if (
            settings.input_width % settings.patch_size
            or settings.input_height % settings.patch_size
        ):
            raise ValueError("input size must be divisible by the patch size")
        if weights_directory is None:
            from huggingface_hub import hf_hub_download

            weights_path = Path(
                hf_hub_download(
                    settings.model_name, "model.safetensors", revision=settings.revision
                )
            )
        else:
            weights_path = Path(weights_directory) / "model.safetensors"
        actual = file_sha256(weights_path)
        if actual != settings.sha256:
            raise ValueError(f"DINOv3 weights sha256 {actual} != configured {settings.sha256}")
        self.torch = torch
        self.settings = settings
        self.device = device
        if weights_directory is None:
            model = AutoModel.from_pretrained(settings.model_name, revision=settings.revision)
        else:
            model = AutoModel.from_pretrained(weights_path.parent)
        self.model = model.to(device).float().eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def __call__(self, images_rgb: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Images -> (cls (B, D), patches (B, rows, columns, D)) float32."""
        settings = self.settings
        batch = np.stack(
            [
                preprocess_for_dinov3(image, settings.input_width, settings.input_height)
                for image in images_rgb
            ]
        )
        with self.torch.inference_mode():
            output = self.model(pixel_values=self.torch.from_numpy(batch).to(self.device))
        tokens = output.last_hidden_state.float().cpu().numpy()
        rows, columns = settings.grid_shape
        first_patch = 1 + settings.register_token_count
        patches = tokens[:, first_patch:]
        if patches.shape[1] != rows * columns:
            raise ValueError(f"expected {rows * columns} patch tokens, got {patches.shape[1]}")
        return tokens[:, 0], patches.reshape(len(batch), rows, columns, -1)
