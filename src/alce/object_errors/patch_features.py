"""DINOv3 patch features per box and per image (V5), shared by the pilot and later extraction.

Per box (pre-labels and kept candidates, no GT): mean patch token inside the box cells and
mean over a one-cell ring around them (box_to_cells: a box smaller than a cell keeps the cell
holding its centre). Per image: the patch map projected with a PCA fit on training images
only, stored as float16 for the region estimator (B2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from alce.features.dense_pooling import box_to_cells

FLOAT_BYTES = 2  # stored as float16


def box_embeddings(
    patches: np.ndarray,
    boxes_xyxy: np.ndarray,
    image_width: int,
    image_height: int,
    ring_cells: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """patches (rows, columns, D), boxes (N, 4) -> (inside (N, D), ring (N, D)). An empty ring
    (box covering the whole grid) repeats the inside embedding."""
    rows, columns, size = patches.shape
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    inside = np.zeros((len(boxes), size), dtype=np.float32)
    ring = np.zeros((len(boxes), size), dtype=np.float32)
    for index, box in enumerate(boxes):
        row_start, row_end, column_start, column_end = box_to_cells(
            box, image_width, image_height, rows, columns
        )
        inside[index] = patches[row_start:row_end, column_start:column_end].mean(axis=(0, 1))
        mask = np.zeros((rows, columns), dtype=bool)
        mask[
            max(row_start - ring_cells, 0) : row_end + ring_cells,
            max(column_start - ring_cells, 0) : column_end + ring_cells,
        ] = True
        mask[row_start:row_end, column_start:column_end] = False
        ring[index] = patches[mask].mean(axis=0) if mask.any() else inside[index]
    return inside, ring


@dataclass(frozen=True)
class PatchProjection:
    """PCA of patch tokens (fit on training patches only)."""

    mean: np.ndarray
    components: np.ndarray  # (k, D)

    @classmethod
    def fit(cls, tokens: np.ndarray, component_count: int, seed: int) -> PatchProjection:
        from sklearn.decomposition import PCA

        pca = PCA(n_components=component_count, random_state=seed).fit(tokens)
        return cls(pca.mean_.astype(np.float32), pca.components_.astype(np.float32))

    def transform(self, patches: np.ndarray) -> np.ndarray:
        """(..., D) -> (..., k)."""
        return (patches - self.mean) @ self.components.T

    def explained_share(self, tokens: np.ndarray) -> float:
        centered = tokens - self.mean
        projected = centered @ self.components.T
        return float((projected**2).sum() / max((centered**2).sum(), 1e-12))


def cell_centers_hit(
    centers_xy: np.ndarray, image_width: int, image_height: int, rows: int, columns: int
) -> tuple[np.ndarray, np.ndarray]:
    """Row / column of the cell holding each point."""
    centers = np.asarray(centers_xy, dtype=np.float64).reshape(-1, 2)
    column = np.clip((centers[:, 0] / (image_width / columns)).astype(int), 0, columns - 1)
    row = np.clip((centers[:, 1] / (image_height / rows)).astype(int), 0, rows - 1)
    return row, column


def coverage_maps(
    boxes_xyxy: np.ndarray,
    box_scores: np.ndarray,
    image_width: int,
    image_height: int,
    rows: int,
    columns: int,
) -> tuple[np.ndarray, np.ndarray]:
    """(covered by any box, highest box score covering the cell) on the patch grid."""
    covered = np.zeros((rows, columns), dtype=bool)
    best = np.zeros((rows, columns), dtype=np.float32)
    for box, score in zip(
        np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4), box_scores, strict=True
    ):
        row_start, row_end, column_start, column_end = box_to_cells(
            box, image_width, image_height, rows, columns
        )
        covered[row_start:row_end, column_start:column_end] = True
        region = best[row_start:row_end, column_start:column_end]
        np.maximum(region, score, out=region)
    return covered, best
