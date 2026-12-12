"""P2 resolution pilot: DINOv3 features at several input sizes on the same pilot images.

Extraction (GPU): box embeddings of pre-labels and kept candidates, PCA-k patch maps (PCA fit
on pilot-train images only), and measurements: end-to-end and forward-only throughput, peak
VRAM, bytes per image. Evaluation (CPU): small-object metrics fixed in configs/v5/pilot.yaml,
heads fit on pilot-train, reported on pilot-validation, paired bootstrap between resolutions.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from alce.features.dinov3 import DinoSettings, preprocess_for_dinov3
from alce.object_errors.patch_features import (
    FLOAT_BYTES,
    PatchProjection,
    box_embeddings,
)
from alce.object_errors.pilot_selection import PILOT_TRAIN

BOX_COLUMNS = ["x1", "y1", "x2", "y2"]
KIND_PRELABEL, KIND_CANDIDATE = "prelabel", "candidate"


@dataclass(frozen=True)
class PilotResolution:
    name: str
    width: int
    height: int


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


class PilotExtractor:
    """Frozen DINOv3 at one input size, float16 autocast on CUDA."""

    def __init__(
        self,
        base_settings: DinoSettings,
        resolution: PilotResolution,
        weights_directory: Path | None = None,
    ) -> None:
        import torch

        from alce.features.dinov3 import DinoRunner

        self.torch = torch
        self.settings = replace(
            base_settings, input_width=resolution.width, input_height=resolution.height
        )
        self.runner = DinoRunner(self.settings, device="cuda", weights_directory=weights_directory)

    def tokens(self, batch: np.ndarray) -> np.ndarray:
        """Preprocessed batch (B, 3, H, W) -> patch tokens (B, rows, columns, D) float32."""
        torch = self.torch
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            output = self.runner.model(pixel_values=torch.from_numpy(batch).to("cuda"))
        tokens = output.last_hidden_state.float()
        rows, columns = self.settings.grid_shape
        patches = tokens[:, 1 + self.settings.register_token_count :]
        if patches.shape[1] != rows * columns:
            raise ValueError(f"expected {rows * columns} patch tokens, got {patches.shape[1]}")
        return patches.reshape(len(batch), rows, columns, -1).cpu().numpy()

    def preprocess(self, images: list[np.ndarray]) -> np.ndarray:
        return np.stack(
            [
                preprocess_for_dinov3(image, self.settings.input_width, self.settings.input_height)
                for image in images
            ]
        )


def extract_resolution(
    extractor: PilotExtractor,
    images: pd.DataFrame,
    boxes: pd.DataFrame,
    output: Path,
    values: dict,
) -> dict:
    """images: image_id, local_path, width, height, pilot_part (pilot order). boxes: image_id,
    pred_id, kind, x1..y2 (predictions only). Writes boxes.npz, patch_maps.npy, pca.npz,
    measurements.json into `output`."""
    torch = extractor.torch
    batch_size = int(values["batch_size"])
    seed = int(values["seed"])
    generator = np.random.default_rng(seed)
    output.mkdir(parents=True, exist_ok=True)

    # pass 1: fit the patch PCA on the first pilot-train images only
    fit_rows = images[images["pilot_part"] == PILOT_TRAIN].head(int(values["patch_pca_fit_images"]))
    samples = []
    for start in range(0, len(fit_rows), batch_size):
        chunk = fit_rows.iloc[start : start + batch_size]
        patches = extractor.tokens(extractor.preprocess([load_rgb(p) for p in chunk["local_path"]]))
        flat = patches.reshape(len(chunk), -1, patches.shape[-1])
        for tokens in flat:
            samples.append(tokens[generator.choice(len(tokens), 200, replace=False)])
    sample_tokens = np.concatenate(samples)
    projection = PatchProjection.fit(sample_tokens, int(values["patch_pca_components"]), seed)

    # pass 2: every pilot image, timed
    boxes_by_image = dict(tuple(boxes.groupby("image_id")))
    rows, columns = extractor.settings.grid_shape
    maps = np.zeros((len(images), rows, columns, projection.components.shape[0]), np.float16)
    box_parts = []
    decode_seconds = forward_seconds = pooling_seconds = 0.0
    warmup = int(values["timing_warmup_batches"])
    timed_images = 0
    torch.cuda.reset_peak_memory_stats()
    wall_start = None
    for batch_index, start in enumerate(range(0, len(images), batch_size)):
        if batch_index == warmup:
            torch.cuda.synchronize()
            wall_start = time.perf_counter()
            decode_seconds = forward_seconds = pooling_seconds = 0.0
            timed_images = 0
        chunk = images.iloc[start : start + batch_size]
        moment = time.perf_counter()
        batch = extractor.preprocess([load_rgb(path) for path in chunk["local_path"]])
        decode_seconds += time.perf_counter() - moment
        moment = time.perf_counter()
        patches = extractor.tokens(batch)
        torch.cuda.synchronize()
        forward_seconds += time.perf_counter() - moment
        moment = time.perf_counter()
        for offset, row in enumerate(chunk.itertuples(index=False)):
            maps[start + offset] = projection.transform(patches[offset]).astype(np.float16)
            image_boxes = boxes_by_image.get(row.image_id)
            if image_boxes is None:
                continue
            inside, ring = box_embeddings(
                patches[offset],
                image_boxes[BOX_COLUMNS].to_numpy(float),
                int(row.width),
                int(row.height),
            )
            box_parts.append(
                (
                    image_boxes[["image_id", "pred_id", "kind"]],
                    inside.astype(np.float16),
                    ring.astype(np.float16),
                )
            )
        pooling_seconds += time.perf_counter() - moment
        timed_images += len(chunk)
    torch.cuda.synchronize()
    wall_seconds = time.perf_counter() - wall_start if wall_start is not None else float("nan")

    index = pd.concat([part[0] for part in box_parts], ignore_index=True)
    inside = np.concatenate([part[1] for part in box_parts])
    ring = np.concatenate([part[2] for part in box_parts])
    np.savez(
        output / "boxes.npz",
        image_id=index["image_id"].to_numpy(str),
        pred_id=index["pred_id"].to_numpy(np.int64),
        kind=index["kind"].to_numpy(str),
        inside=inside,
        ring=ring,
    )
    np.save(output / "patch_maps.npy", maps)
    np.savez(output / "pca.npz", mean=projection.mean, components=projection.components)
    pd.Series(images["image_id"].to_numpy()).to_csv(output / "image_order.csv", index=False)

    embedding_size = int(inside.shape[1])
    measurements = {
        "resolution": {
            "width": extractor.settings.input_width,
            "height": extractor.settings.input_height,
        },
        "grid": {"rows": rows, "columns": columns, "tokens": rows * columns},
        "precision": "float16 autocast",
        "batch_size": batch_size,
        "device": torch.cuda.get_device_name(0),
        "images": len(images),
        "timed_images_after_warmup": timed_images,
        "throughput_images_per_second_end_to_end": round(timed_images / wall_seconds, 2),
        "throughput_images_per_second_forward_only": round(timed_images / forward_seconds, 2),
        "seconds_per_image": {
            "decode_and_preprocess": round(decode_seconds / timed_images, 4),
            "forward": round(forward_seconds / timed_images, 4),
            "pooling_and_projection": round(pooling_seconds / timed_images, 4),
        },
        "peak_vram_allocated_megabytes": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "peak_vram_reserved_megabytes": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        "patch_pca": {
            "components": int(projection.components.shape[0]),
            "fit_images": len(fit_rows),
            "explained_share_on_fit_sample": round(projection.explained_share(sample_tokens), 4),
        },
        "bytes_per_image": {
            "box_embeddings_float16": round(inside.nbytes * 2 / len(images)),
            "patch_map_pca_float16": int(maps[0].nbytes),
            "patch_map_full_float16": rows * columns * embedding_size * FLOAT_BYTES,
        },
        "boxes": int(len(index)),
    }
    (output / "measurements.json").write_text(json.dumps(measurements, indent=1), encoding="utf-8")
    return measurements


# --- evaluation (CPU) -------------------------------------------------------------------------

PRELABEL_PILOT_TARGETS = {
    "delete": "needs_delete",
    "resize": "needs_resize",
    "relabel": "needs_relabel",
}


def load_extraction(directory: Path) -> dict:
    boxes = np.load(directory / "boxes.npz")
    order = pd.read_csv(directory / "image_order.csv").iloc[:, 0].astype(str).tolist()
    return {
        "index": pd.DataFrame(
            {"image_id": boxes["image_id"], "pred_id": boxes["pred_id"], "kind": boxes["kind"]}
        ),
        "inside": boxes["inside"].astype(np.float32),
        "ring": boxes["ring"].astype(np.float32),
        "maps": np.load(directory / "patch_maps.npy", mmap_mode="r"),
        "order": {image_id: position for position, image_id in enumerate(order)},
    }


def _cosine_rows(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    return np.divide((first * second).sum(axis=1), norms, out=np.zeros(len(first)), where=norms > 0)


def box_dino_features(
    extraction: dict, frame: pd.DataFrame, kind: str, train_mask: np.ndarray, values: dict
) -> pd.DataFrame:
    """PCA (fit on pilot-train rows) of inside / ring embeddings + their cosine, aligned to
    frame rows (image_id, pred_id)."""
    from sklearn.decomposition import PCA

    index = extraction["index"].reset_index().rename(columns={"index": "row"})
    index = index[index["kind"] == kind]
    rows = frame[["image_id", "pred_id"]].merge(index, on=["image_id", "pred_id"], how="left")
    if rows["row"].isna().any():
        raise ValueError(f"{int(rows['row'].isna().sum())} {kind} boxes without embeddings")
    positions = rows["row"].to_numpy(int)
    inside, ring = extraction["inside"][positions], extraction["ring"][positions]
    count = int(values["box_pca_components"])
    seed = int(values["seed"])
    columns = {}
    for name, embedding in (("inside", inside), ("ring", ring)):
        pca = PCA(n_components=count, random_state=seed).fit(embedding[train_mask])
        projected = pca.transform(embedding)
        for component in range(count):
            columns[f"dino_{name}_{component:02d}"] = projected[:, component]
    columns["dino_inside_ring_cosine"] = _cosine_rows(inside, ring)
    return pd.DataFrame(columns, index=frame.index)


def patch_table(
    extraction: dict,
    images: pd.DataFrame,
    prelabels: pd.DataFrame,
    candidates: pd.DataFrame,
    missing: pd.DataFrame,
    negatives_per_image: int | None,
    seed: int,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """One row per patch cell (all cells, or positives + sampled negatives when
    negatives_per_image is set): PCA map values, position, coverage by boxes, label = holds
    the centre of a region-estimator target. Returns (table, dino columns, other columns)."""
    from alce.object_errors.patch_features import cell_centers_hit, coverage_maps

    generator = np.random.default_rng(seed)
    prelabels_by_image = dict(tuple(prelabels.groupby("image_id")))
    candidates_by_image = dict(tuple(candidates.groupby("image_id")))
    missing_by_image = dict(tuple(missing.groupby("image_id")))
    empty = pd.DataFrame(columns=[*BOX_COLUMNS, "confidence"])
    parts = []
    for image in images.itertuples(index=False):
        patch_map = np.asarray(extraction["maps"][extraction["order"][image.image_id]], np.float32)
        rows, columns, size = patch_map.shape
        width, height = int(image.width), int(image.height)
        image_prelabels = prelabels_by_image.get(image.image_id, empty)
        image_candidates = candidates_by_image.get(image.image_id, empty)
        prelabel_covered, prelabel_score = coverage_maps(
            image_prelabels[BOX_COLUMNS].to_numpy(float),
            image_prelabels["confidence"].to_numpy(float),
            width,
            height,
            rows,
            columns,
        )
        candidate_covered, candidate_score = coverage_maps(
            image_candidates[BOX_COLUMNS].to_numpy(float),
            image_candidates["confidence"].to_numpy(float),
            width,
            height,
            rows,
            columns,
        )
        label = np.zeros((rows, columns), dtype=bool)
        image_missing = missing_by_image.get(image.image_id)
        if image_missing is not None:
            row, column = cell_centers_hit(
                image_missing[["center_x", "center_y"]].to_numpy(float),
                width,
                height,
                rows,
                columns,
            )
            label[row, column] = True
        grid_row, grid_column = np.meshgrid(np.arange(rows), np.arange(columns), indexing="ij")
        cells = np.arange(rows * columns)
        if negatives_per_image is not None:
            positives = cells[label.ravel()]
            negatives = cells[~label.ravel()]
            take = min(negatives_per_image, len(negatives))
            cells = np.concatenate([positives, generator.choice(negatives, take, replace=False)])
        frame = pd.DataFrame(
            patch_map.reshape(-1, size)[cells], columns=[f"map_{k:02d}" for k in range(size)]
        )
        frame["image_id"] = image.image_id
        frame["cell"] = cells
        frame["cell_count"] = rows * columns
        frame["row_share"] = (grid_row.ravel()[cells] + 0.5) / rows
        frame["column_share"] = (grid_column.ravel()[cells] + 0.5) / columns
        frame["covered_by_prelabel"] = prelabel_covered.ravel()[cells].astype(float)
        frame["prelabel_confidence"] = prelabel_score.ravel()[cells]
        frame["covered_by_candidate"] = candidate_covered.ravel()[cells].astype(float)
        frame["candidate_confidence"] = candidate_score.ravel()[cells]
        frame["label"] = label.ravel()[cells]
        parts.append(frame)
    table = pd.concat(parts, ignore_index=True)
    dino = [c for c in table.columns if c.startswith("map_")]
    other = [
        "row_share",
        "column_share",
        "covered_by_prelabel",
        "prelabel_confidence",
        "covered_by_candidate",
        "candidate_confidence",
    ]
    return table, dino, other


def top_area_hits(
    scored_cells: pd.DataFrame,
    missing: pd.DataFrame,
    images: pd.DataFrame,
    grid: tuple[int, int],
    budget: float,
) -> np.ndarray:
    """Per missed object: is its centre cell among the top `budget` share of its image's cells
    by score? scored_cells: image_id, cell, score for every cell; grid: (rows, columns)."""
    from alce.object_errors.patch_features import cell_centers_hit

    rows, columns = grid
    take = int(np.ceil(budget * rows * columns))
    selected = {
        image_id: set(cells.nlargest(take, "score")["cell"].tolist())
        for image_id, cells in scored_cells.groupby("image_id")
    }
    sizes = images.set_index("image_id")
    widths = sizes.loc[missing["image_id"], "width"].to_numpy(float)
    heights = sizes.loc[missing["image_id"], "height"].to_numpy(float)
    hits = np.zeros(len(missing), dtype=bool)
    for position, row in enumerate(missing.itertuples(index=False)):
        cell_row, cell_column = cell_centers_hit(
            np.array([[row.center_x, row.center_y]]),
            int(widths[position]),
            int(heights[position]),
            rows,
            columns,
        )
        cell = int(cell_row[0] * columns + cell_column[0])
        hits[position] = cell in selected.get(row.image_id, set())
    return hits


def spatial_prior_scores(train_table: pd.DataFrame, validation_cells: pd.DataFrame) -> np.ndarray:
    """Share of pilot-train images whose cell holds a region-target centre (no image content)."""
    positives = train_table[train_table["label"]].groupby("cell")["image_id"].nunique()
    images = train_table["image_id"].nunique()
    return validation_cells["cell"].map(positives / images).fillna(0.0).to_numpy()


def ranked_hits(
    scored_cells: pd.DataFrame,
    missing: pd.DataFrame,
    images: pd.DataFrame,
    grid: tuple[int, int],
    budget: float,
) -> np.ndarray:
    """Independent re-implementation of top_area_hits (rank of the target cell inside its
    image, ties broken by cell order as pandas.nlargest does), for verification."""
    from alce.object_errors.patch_features import cell_centers_hit

    rows, columns = grid
    take = int(np.ceil(budget * rows * columns))
    ordered = scored_cells.sort_values(["image_id", "score", "cell"], ascending=[True, False, True])
    ordered = ordered.assign(rank=ordered.groupby("image_id").cumcount())
    rank = ordered.set_index(["image_id", "cell"])["rank"]
    sizes = images.set_index("image_id").loc[missing["image_id"]]
    row, column = cell_centers_hit(
        missing[["center_x", "center_y"]].to_numpy(float),
        int(sizes["width"].iloc[0]),
        int(sizes["height"].iloc[0]),
        rows,
        columns,
    )
    keys = pd.MultiIndex.from_arrays([missing["image_id"].to_numpy(), row * columns + column])
    return rank.reindex(keys).to_numpy() < take
