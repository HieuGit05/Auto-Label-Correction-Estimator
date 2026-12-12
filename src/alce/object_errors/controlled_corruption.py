"""Controlled corruption of one image's pre-labels (generator corruption-v1, ported from V4).

Ported from the V4 retake generator (alce.targets_v4.corruption in the V4 backup) without
changing its rules, so V5 and V4 synthetic results use the same corruptions:

  delete                drop the first f x N correct boxes
  add                   add round(f x G) false boxes that overlap no object (IoU < matching minimum)
  duplicate             add copies of the first f x N correct boxes
  shift                 move every correct box sideways by f x maximum_shift x its width
  relabel_same_group    wrong class inside the semantic group (classes alone in a group skipped)
  relabel_cross_group   wrong class from another group
  mixed                 the first f x N correct boxes: in turn deleted, shifted fully, relabelled
                        across groups, and one false box added per deleted one

One plan fixes every random choice of an image and operation; a level only takes a longer prefix
(or a larger shift), so each level contains the previous one. Seeds depend on the image id and
the operation, not on the processing order. Only boxes change: the caller matches the result
against GT again and reads the real error from it.

V5 additions (the V5 estimator reads confidences): every box keeps a confidence. A duplicate
keeps its source's confidence; a false box takes the confidence of a random pre-label of the same
image (drawn with the plan's generator). New boxes get pred_ids above `first_new_pred_id` so they
never collide with the image's low-confidence candidates.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alce.data.schema import BDD_CLASSES, CLASS_ID_BY_NAME
from alce.matching.iou import pairwise_iou

GENERATOR_VERSION = "corruption-v1"
OPERATIONS = (
    "delete",
    "add",
    "duplicate",
    "shift",
    "relabel_same_group",
    "relabel_cross_group",
    "mixed",
)
BOX_COLUMNS = ["x1", "y1", "x2", "y2"]
FRAME_COLUMNS = ["pred_id", "class_id", *BOX_COLUMNS, "confidence"]
PLACEMENT_ATTEMPTS = 200


def stable_seed(*parts) -> int:
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def rounded_count(fraction: float, total: int) -> int:
    """Half rounds up, so the count never depends on banker's rounding."""
    return int(np.floor(fraction * total + 0.5))


def class_groups(groups: dict[str, list[str]]) -> dict[int, tuple[int, ...]]:
    """class id -> ids of its semantic group (itself included)."""
    result = {}
    for names in groups.values():
        ids = tuple(CLASS_ID_BY_NAME[name] for name in names)
        result.update(dict.fromkeys(ids, ids))
    return result


@dataclass(frozen=True)
class Corruption:
    predictions: pd.DataFrame
    applied_count: int  # boxes actually changed: rounding or lack of space can lower it


class CorruptionPlan:
    """All levels of one operation on one image. `correct_rows` are positions in `predictions`
    (pre-labels only) of boxes that match an object well; only those are damaged."""

    def __init__(
        self,
        image_id: str,
        operation: str,
        predictions: pd.DataFrame,
        correct_rows: np.ndarray,
        matched_ground_truth: np.ndarray,
        ground_truth: pd.DataFrame,
        image_size: tuple[int, int],
        groups: dict[int, tuple[int, ...]],
        seed: int,
        maximum_shift_fraction: float,
        minimum_iou: float,
        first_new_pred_id: int,
    ):
        if operation not in OPERATIONS:
            raise ValueError(f"operation must be one of {OPERATIONS}")
        self.operation = operation
        self.predictions = predictions.reset_index(drop=True)[FRAME_COLUMNS].astype(
            {"pred_id": np.int64, "class_id": np.int64, **dict.fromkeys(BOX_COLUMNS, np.float64)}
        )
        self.maximum_shift_fraction = maximum_shift_fraction
        self.image_size = image_size
        self.first_new_pred_id = int(first_new_pred_id)
        random_generator = np.random.default_rng(
            stable_seed(GENERATOR_VERSION, seed, image_id, operation)
        )
        order = random_generator.permutation(len(correct_rows))
        self.rows = np.asarray(correct_rows, dtype=int)[order]
        partners = np.asarray(matched_ground_truth, dtype=int)[order]
        self.ground_truth_boxes = ground_truth[BOX_COLUMNS].to_numpy(np.float64)
        classes = self.predictions["class_id"].to_numpy(int)
        if operation.startswith("relabel") or operation == "mixed":
            new_classes = []
            for row in self.rows:
                group = groups[classes[row]]
                choices = (
                    [value for value in group if value != classes[row]]
                    if operation == "relabel_same_group"
                    else [value for value in range(len(BDD_CLASSES)) if value not in group]
                )
                new_classes.append(int(random_generator.choice(choices)) if choices else -1)
            self.new_classes = np.array(new_classes, dtype=int)
            if operation == "relabel_same_group":
                usable = self.new_classes >= 0
                self.rows, partners = self.rows[usable], partners[usable]
                self.new_classes = self.new_classes[usable]
        self.shifts = self._shifts(partners, random_generator)
        self.false_boxes = (
            self._false_boxes(random_generator, minimum_iou)
            if operation in ("add", "mixed")
            else None
        )

    def _shifts(self, partners: np.ndarray, random_generator: np.random.Generator) -> np.ndarray:
        """Full signed displacement per correct row: away from its object, and turned around
        only when the image border would cut the moved box."""
        boxes = self.predictions[BOX_COLUMNS].to_numpy(np.float64)[self.rows]
        targets = self.ground_truth_boxes[partners]
        offset = (boxes[:, 0] + boxes[:, 2] - targets[:, 0] - targets[:, 2]) / 2
        random_sign = random_generator.choice([-1.0, 1.0], size=len(boxes))
        sign = np.where(np.abs(offset) > 1e-6, np.sign(offset), random_sign)
        distance = self.maximum_shift_fraction * (boxes[:, 2] - boxes[:, 0])

        def outside(direction):
            return (boxes[:, 0] + direction * distance < 0) | (
                boxes[:, 2] + direction * distance > self.image_size[0]
            )

        sign = np.where(outside(sign) & ~outside(-sign), -sign, sign)
        return sign * distance

    def _false_boxes(self, random_generator: np.random.Generator, minimum_iou: float):
        """Up to G boxes with the size and class of an object of this image, placed where they
        cannot be matched to any object; confidence of a random pre-label of the image."""
        truth = self.ground_truth_boxes
        width, height = self.image_size
        confidences = self.predictions["confidence"].to_numpy(float)
        chosen = []
        for _ in range(len(truth)):
            for _ in range(PLACEMENT_ATTEMPTS):
                source = int(random_generator.integers(len(truth)))
                box_width, box_height = truth[source, 2:] - truth[source, :2]
                x = random_generator.uniform(0, max(width - box_width, 0))
                y = random_generator.uniform(0, max(height - box_height, 0))
                box = np.array([x, y, x + box_width, y + box_height])
                if pairwise_iou(box, truth).max() < minimum_iou:
                    confidence = (
                        float(random_generator.choice(confidences)) if len(confidences) else 0.5
                    )
                    chosen.append((*box, source, confidence))
                    break
        return pd.DataFrame(chosen, columns=[*BOX_COLUMNS, "source", "confidence"], dtype=float)

    def _append(self, frame: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
        if extra.empty:
            return frame
        first = self.first_new_pred_id
        extra = extra.assign(pred_id=np.arange(first, first + len(extra)))
        return pd.concat([frame, extra[frame.columns]], ignore_index=True)

    def _shifted(self, frame: pd.DataFrame, positions, fraction: float) -> pd.DataFrame:
        frame = frame.copy()
        rows = self.rows[positions]
        moved = frame.loc[rows, ["x1", "x2"]].to_numpy(np.float64)
        moved = moved + fraction * self.shifts[positions][:, None]
        frame.loc[rows, ["x1", "x2"]] = moved.clip(0, self.image_size[0])
        return frame

    def _relabelled(self, frame: pd.DataFrame, positions) -> pd.DataFrame:
        frame = frame.copy()
        frame.loc[self.rows[positions], "class_id"] = self.new_classes[positions]
        return frame

    def _with_false_boxes(
        self, frame: pd.DataFrame, count: int, class_source: np.ndarray
    ) -> tuple[pd.DataFrame, int]:
        extra = self.false_boxes.iloc[:count]
        classes = class_source[extra["source"].to_numpy(int)] if len(extra) else []
        return self._append(frame, extra.assign(class_id=classes)), len(extra)

    def at(self, fraction: float, ground_truth_classes: np.ndarray) -> Corruption:
        if not 0 <= fraction <= 1:
            raise ValueError("fraction must be in [0, 1]")
        frame = self.predictions[FRAME_COLUMNS]
        if fraction == 0:
            return Corruption(frame, 0)
        count = rounded_count(fraction, len(self.rows))
        positions = np.arange(count)
        if self.operation == "delete":
            return Corruption(frame.drop(index=self.rows[:count]), count)
        if self.operation == "duplicate":
            return Corruption(self._append(frame, frame.loc[self.rows[:count]]), count)
        if self.operation == "shift":
            everything = np.arange(len(self.rows))
            return Corruption(self._shifted(frame, everything, fraction), len(self.rows))
        if self.operation.startswith("relabel"):
            return Corruption(self._relabelled(frame, positions), count)
        if self.operation == "add":
            wanted = rounded_count(fraction, len(self.ground_truth_boxes))
            return Corruption(*self._with_false_boxes(frame, wanted, ground_truth_classes))
        deleted, shifted, relabelled = (positions[positions % 3 == kind] for kind in range(3))
        frame = self._relabelled(self._shifted(frame, shifted, 1.0), relabelled)
        frame = frame.drop(index=self.rows[deleted]).reset_index(drop=True)
        frame, added = self._with_false_boxes(frame, len(deleted), ground_truth_classes)
        return Corruption(frame, count + added)
