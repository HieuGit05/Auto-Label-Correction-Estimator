"""Full DINOv3 feature extraction for V5 (runs on Kaggle; no GT is read).

Inputs (prepared locally by `alce v5-prepare-feature-source`):
  work_list.parquet   image_id, split, path (Kaggle path), width, height, in a fixed order
  boxes.parquet       image_id, pred_id, kind (prelabel / candidate), x1..y2: predictions only
  patch_pca.npz       PCA of patch tokens fit on estimator_train images (resolution pilot)
Outputs, per part of `part_size` images (written atomically, skipped when present, so a run
can resume; stops cleanly at --time-limit-hours):
  part_<shard>_<index>.maps.npy      (N, rows, columns, k) float16 patch maps
  part_<shard>_<index>.boxes.npz     image_id, pred_id, kind, inside / ring (float16, D)
  part_<shard>_<index>.images.csv    image order of the part
  part_<shard>_<index>.timing.json   decode / forward / pooling / write seconds, bytes
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from alce.object_errors.patch_features import PatchProjection, box_embeddings

BOX_COLUMNS = ["x1", "y1", "x2", "y2"]


def shard_rows(work_list: pd.DataFrame, shard: str) -> pd.DataFrame:
    """'i/N' (1-based) -> the i-th of N contiguous slices of the work list."""
    index, count = (int(value) for value in shard.split("/"))
    if not 1 <= index <= count:
        raise ValueError(f"bad shard {shard}")
    bounds = np.linspace(0, len(work_list), count + 1).round().astype(int)
    return work_list.iloc[bounds[index - 1] : bounds[index]]


def _atomic_save(path: Path, writer) -> None:
    """writer(binary file) fills a temporary file that then replaces `path`."""
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as handle:
        writer(handle)
    os.replace(temporary, path)


def extract_part(
    extractor,
    images: pd.DataFrame,
    boxes_by_image: dict,
    projection: PatchProjection,
    output: Path,
    part_name: str,
    batch_size: int,
    path_resolver=None,
) -> dict:
    """Features of one part; returns its timing record. path_resolver maps a work-list path
    to the file to read (default: the path itself)."""
    from alce.object_errors.resolution_pilot import load_rgb

    torch = extractor.torch
    rows, columns = extractor.settings.grid_shape
    maps = np.zeros((len(images), rows, columns, projection.components.shape[0]), np.float16)
    box_parts = []
    timing = {"decode_and_preprocess": 0.0, "forward": 0.0, "pooling_and_projection": 0.0}
    for start in range(0, len(images), batch_size):
        chunk = images.iloc[start : start + batch_size]
        moment = time.perf_counter()
        paths = [
            Path(path) if path_resolver is None else path_resolver(path) for path in chunk["path"]
        ]
        batch = extractor.preprocess([load_rgb(path) for path in paths])
        timing["decode_and_preprocess"] += time.perf_counter() - moment
        moment = time.perf_counter()
        patches = extractor.tokens(batch)
        torch.cuda.synchronize()
        timing["forward"] += time.perf_counter() - moment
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
        timing["pooling_and_projection"] += time.perf_counter() - moment

    moment = time.perf_counter()
    index = (
        pd.concat([part[0] for part in box_parts], ignore_index=True)
        if box_parts
        else pd.DataFrame(columns=["image_id", "pred_id", "kind"])
    )
    embedding_size = int(extractor.runner.model.config.hidden_size)
    inside = (
        np.concatenate([p[1] for p in box_parts])
        if box_parts
        else np.zeros((0, embedding_size), np.float16)
    )
    ring = (
        np.concatenate([p[2] for p in box_parts])
        if box_parts
        else np.zeros((0, embedding_size), np.float16)
    )
    _atomic_save(output / f"{part_name}.maps.npy", lambda handle: np.save(handle, maps))
    _atomic_save(
        output / f"{part_name}.boxes.npz",
        lambda handle: np.savez(
            handle,
            image_id=index["image_id"].to_numpy(str),
            pred_id=index["pred_id"].to_numpy(np.int64),
            kind=index["kind"].to_numpy(str),
            inside=inside,
            ring=ring,
        ),
    )
    timing["write"] = time.perf_counter() - moment
    record = {
        "part": part_name,
        "images": len(images),
        "boxes": len(index),
        "seconds": {key: round(value, 3) for key, value in timing.items()},
        "bytes": {
            "maps": (output / f"{part_name}.maps.npy").stat().st_size,
            "boxes": (output / f"{part_name}.boxes.npz").stat().st_size,
        },
        "peak_vram_allocated_megabytes": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "peak_vram_reserved_megabytes": round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }
    # the image list is written last: its presence marks the part as complete
    _atomic_save(
        output / f"{part_name}.timing.json",
        lambda handle: handle.write(json.dumps(record).encode()),
    )
    _atomic_save(
        output / f"{part_name}.images.csv",
        lambda handle: handle.write(images[["image_id", "split"]].to_csv(index=False).encode()),
    )
    return record


def run(arguments: argparse.Namespace) -> dict:
    from alce.features.dinov3 import DinoSettings
    from alce.object_errors.resolution_pilot import PilotExtractor, PilotResolution

    started = time.perf_counter()
    source = Path(arguments.source)
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    settings_values = json.loads((source / "extraction_settings.json").read_text())
    work_list = pd.read_parquet(source / "work_list.parquet")
    work_list = shard_rows(work_list, arguments.shard)
    if arguments.limit:
        work_list = work_list.head(arguments.limit)
    boxes = pd.read_parquet(source / "boxes.parquet")
    boxes = boxes[boxes["image_id"].isin(work_list["image_id"])]
    boxes_by_image = dict(tuple(boxes.groupby("image_id")))
    pca = np.load(source / "patch_pca.npz")
    projection = PatchProjection(pca["mean"], pca["components"])
    settings = DinoSettings(**settings_values["dinov3"])
    resolution = PilotResolution(
        settings_values["resolution_name"], settings.input_width, settings.input_height
    )
    extractor = PilotExtractor(settings, resolution, Path(arguments.weights_directory))

    def path_resolver(path: str) -> Path:
        if arguments.image_root:  # local run: images stored flat
            return Path(arguments.image_root) / Path(path).name
        if arguments.path_prefix_from and path.startswith(arguments.path_prefix_from):
            return Path(arguments.path_prefix_to + path[len(arguments.path_prefix_from) :])
        return Path(path)

    part_size = int(settings_values["part_size"])
    shard_label = arguments.shard.replace("/", "of")
    records, skipped = [], 0
    for part_index, start in enumerate(range(0, len(work_list), part_size)):
        part_name = f"part_{shard_label}_{part_index:03d}"
        if (output / f"{part_name}.images.csv").is_file():
            skipped += 1
            continue
        if (
            arguments.time_limit_hours
            and (time.perf_counter() - started) / 3600 > arguments.time_limit_hours
        ):
            break
        records.append(
            extract_part(
                extractor,
                work_list.iloc[start : start + part_size],
                boxes_by_image,
                projection,
                output,
                part_name,
                int(settings_values["batch_size"]),
                path_resolver,
            )
        )
    summary = {
        "shard": arguments.shard,
        "images_in_shard": len(work_list),
        "parts_written": len(records),
        "parts_skipped_existing": skipped,
        "wall_seconds": round(time.perf_counter() - started, 1),
        "device": extractor.torch.cuda.get_device_name(0),
        "records": records,
    }
    (output / f"run_{shard_label}.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="V5 DINOv3 feature extraction")
    parser.add_argument("--source", required=True, help="unpacked feature source directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--weights-directory", required=True)
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--limit", type=int, default=0, help="first N images only (benchmark)")
    parser.add_argument("--time-limit-hours", type=float, default=0.0)
    parser.add_argument("--image-root", default="", help="local image folder (not on Kaggle)")
    parser.add_argument("--path-prefix-from", default="", help="rewrite work-list paths ...")
    parser.add_argument("--path-prefix-to", default="", help="... to this prefix")
    print(json.dumps(run(parser.parse_args()), indent=1)[:4000])


if __name__ == "__main__":
    main()
