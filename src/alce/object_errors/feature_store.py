"""Read the V5 DINOv3 feature parts (written by feature_extraction.py) for training.

A feature directory holds part_*.images.csv (image_id, split), part_*.maps.npy
(N, rows, columns, k) float16 and part_*.boxes.npz (image_id, pred_id, kind, inside, ring).
A part counts only when its images.csv exists (written last).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class FeatureStore:
    directory: Path
    images: pd.DataFrame  # image_id, split, part, row

    @classmethod
    def open(cls, directory: Path) -> FeatureStore:
        directory = Path(directory)
        parts = []
        for listing in sorted(directory.glob("part_*.images.csv")):
            part = listing.name.removesuffix(".images.csv")
            frame = pd.read_csv(listing, dtype={"image_id": str})
            frame["part"] = part
            frame["row"] = np.arange(len(frame))
            parts.append(frame)
        if not parts:
            raise FileNotFoundError(f"no complete feature parts in {directory}")
        images = pd.concat(parts, ignore_index=True)
        if images["image_id"].duplicated().any():
            raise ValueError("an image appears in two feature parts")
        return cls(directory, images)

    def split_images(self, split_name: str) -> pd.DataFrame:
        return self.images[self.images["split"] == split_name].reset_index(drop=True)

    def maps(self, image_ids) -> np.ndarray:
        """Patch maps (len, rows, columns, k) float16 for the given images, in that order."""
        located = self.images.set_index("image_id").loc[list(image_ids)]
        result = None
        for part, rows in located.groupby("part", sort=False):
            array = np.load(self.directory / f"{part}.maps.npy", mmap_mode="r")
            if result is None:
                result = np.zeros((len(located), *array.shape[1:]), np.float16)
            positions = np.flatnonzero(located["part"].to_numpy() == part)
            result[positions] = array[rows["row"].to_numpy()]
        return result

    def box_embeddings(self, split_name: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """(index image_id / pred_id / kind, inside, ring) of every box of a split."""
        parts = self.split_images(split_name)["part"].unique()
        indexes, insides, rings = [], [], []
        for part in parts:
            boxes = np.load(self.directory / f"{part}.boxes.npz")
            index = pd.DataFrame(
                {"image_id": boxes["image_id"], "pred_id": boxes["pred_id"], "kind": boxes["kind"]}
            )
            keep = index["image_id"].isin(set(self.split_images(split_name)["image_id"])).to_numpy()
            indexes.append(index[keep])
            insides.append(boxes["inside"][keep])
            rings.append(boxes["ring"][keep])
        return (
            pd.concat(indexes, ignore_index=True),
            np.concatenate(insides),
            np.concatenate(rings),
        )
