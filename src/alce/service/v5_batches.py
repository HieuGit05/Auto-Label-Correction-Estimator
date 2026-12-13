"""Batch-first product layer on the locked v5-qc decision.

A batch is a list of analysed images (uploads or final_test images). Its plan for a quality
target is the protocol's pooled aggregation of the per-image predictions
(`quality_constrained_protocol.batch_plan`): nothing is re-decided at batch level, so the batch
plan is exactly the sum of the per-image decisions. Representative / mispredicted cases follow
the declared rules of configs/v5/product.yaml. Seconds are simulated, never measured.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

BATCH_ID_PREFIX = "batch-"


def product_settings() -> dict:
    from alce.configuration import load_configuration

    return load_configuration("v5/product")


@dataclass
class Batch:
    batch_id: str
    name: str
    created_at: float
    image_ids: list[str] = field(default_factory=list)
    source: str = "upload"  # upload | final_test_sample | final_test_selection


class BatchStore:
    """Batches as small JSON files (atomic writes); images and payloads live elsewhere."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self._lock = threading.Lock()

    def create(self, name: str, image_ids: list[str], source: str) -> Batch:
        if not image_ids:
            raise ValueError("a batch needs at least one image")
        if len(set(image_ids)) != len(image_ids):
            raise ValueError("duplicate images in a batch")
        batch = Batch(BATCH_ID_PREFIX + uuid4().hex[:12], name, time.time(), image_ids, source)
        self._write(batch)
        return batch

    def _write(self, batch: Batch) -> None:
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / f"{batch.batch_id}.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(asdict(batch)), encoding="utf-8")
            temporary.replace(path)

    def get(self, batch_id: str) -> Batch:
        path = self.directory / f"{batch_id}.json"
        if not batch_id.startswith(BATCH_ID_PREFIX) or not path.is_file():
            raise KeyError(batch_id)
        return Batch(**json.loads(path.read_text(encoding="utf-8")))

    def all(self) -> list[Batch]:
        if not self.directory.is_dir():
            return []
        batches = [
            Batch(**json.loads(path.read_text(encoding="utf-8")))
            for path in self.directory.glob(f"{BATCH_ID_PREFIX}*.json")
        ]
        return sorted(batches, key=lambda batch: batch.created_at, reverse=True)


def demo_sample(image_ids: list[str], size: int, seed: int) -> list[str]:
    """The declared demo sample: seeded choice over the sorted ids, returned sorted."""
    ordered = sorted(image_ids)
    random = np.random.default_rng(seed)
    return sorted(random.choice(ordered, min(size, len(ordered)), replace=False).tolist())


def image_row(payload: dict, target: str) -> dict:
    """One image of a batch plan: the v5-qc decision at `target` and a few headline numbers."""
    from alce.annotation.v5_cvat_batch import option_text, target_item

    item = target_item(payload, target)
    operations = payload["expected_operations"]
    return {
        "image_id": payload["image_id"],
        "source": payload.get("source", {}).get("kind"),
        "width": payload["image"]["width"],
        "height": payload["image"]["height"],
        "size_warning": payload.get("input_note"),
        "prelabels": operations["prelabel_count"],
        "expected_missing": operations["add"],
        "expected_wrong_boxes": operations["delete"] + operations["resize"] + operations["relabel"],
        "decision": item["decision"],
        "option": item["option"],
        "option_text": option_text(item["option"]),
        "regions_to_check": item["region_keys_to_check"],
        "predicted_workload": item["predicted_workload"],
        "predicted_weighted_error_rate": item["predicted_weighted_error_rate"],
    }


def batch_view(batch: Batch, payloads: list[dict], protocol: dict, target: str) -> dict:
    from alce.object_errors.quality_constrained_protocol import (
        batch_plan,
        frame_from_payload_blocks,
    )

    blocks = {payload["image_id"]: payload["quality_constrained"] for payload in payloads}
    frame = frame_from_payload_blocks(blocks)
    plan = batch_plan(frame, protocol, target)
    rows = [image_row(payload, target) for payload in payloads]
    unreviewed = sum(
        float(p["quality_constrained"]["predicted_unreviewed_weighted_errors"]) for p in payloads
    )
    objects = plan["predicted_weighted_objects"]
    plan["unreviewed_weighted_error_rate"] = unreviewed / objects if objects > 0 else 0.0
    return {
        "batch": asdict(batch),
        "targets": [str(item["target_weighted_error_rate"]) for item in blocks_targets(blocks)],
        "plan": plan,
        "images": rows,
    }


def blocks_targets(blocks: dict) -> list[dict]:
    first = next(iter(blocks.values()))
    return first["targets"]


# --- declared case rules (configs/v5/product.yaml) ---------------------------------------------


def representative_cases(frame: pd.DataFrame, settings: dict) -> list[dict]:
    """GT-free: per decision group at the rule's target, the images nearest to the declared
    quantiles of predicted simulated workload."""
    rule = settings["cases"]["representative"]
    prefix = f"qc__{rule['target']}__"
    cases = []
    for decision, group in frame.groupby(prefix + "decision"):
        workload = group[prefix + "predicted_workload"]
        for quantile in rule["predicted_workload_quantiles"]:
            value = float(workload.quantile(float(quantile)))
            image_id = str((workload - value).abs().sort_index().idxmin())
            cases.append(
                {
                    "image_id": image_id,
                    "decision": str(decision),
                    "rule": f"predicted simulated workload near the {float(quantile):g} quantile",
                    "predicted_workload": float(workload[image_id]),
                    "group_images": int(len(group)),
                }
            )
    return cases


def mispredicted_cases(frame: pd.DataFrame, menu: pd.DataFrame, settings: dict) -> list[dict]:
    """GT-derived (Evaluation Mode): the largest |predicted - realized| weighted error rates and
    the images whose decision differs from the GT oracle's, both unfiltered."""
    rule = settings["cases"]["mispredicted"]
    prefix = f"qc__{rule['target']}__"
    objects = frame["realized_weighted_objects"].to_numpy(float)
    realized = np.where(
        objects > 0, frame[prefix + "realized_weighted_residual"] / np.maximum(objects, 1e-12), 0
    )
    predicted = frame[prefix + "predicted_weighted_error_rate"].to_numpy(float)
    error = pd.Series(np.abs(predicted - realized), index=frame.index)
    oracle = menu["decision"].to_numpy()[frame[prefix + "oracle_option"].to_numpy(int)]
    wrong = pd.Series(oracle != frame[prefix + "decision"].to_numpy(), index=frame.index)
    count = int(rule["count"])
    half = max(1, count // 2)
    chosen = list(error.sort_values(ascending=False).index[:half])
    workload = frame[prefix + "realized_workload"]
    chosen += [i for i in workload[wrong].sort_values(ascending=False).index if i not in chosen][
        : count - len(chosen)
    ]
    by_id = dict(zip(frame.index, oracle, strict=True))
    return [
        {
            "image_id": str(image_id),
            "decision": str(frame.loc[image_id, prefix + "decision"]),
            "oracle_decision": str(by_id[image_id]),
            "predicted_weighted_error_rate": float(
                frame.loc[image_id, prefix + "predicted_weighted_error_rate"]
            ),
            "realized_weighted_error_rate": float(realized[frame.index.get_loc(image_id)]),
            "rule": "largest |predicted - realized| error rate"
            if image_id in chosen[:half]
            else "decision differs from the GT oracle (largest realized workload)",
        }
        for image_id in chosen
    ]


def evaluation_quality_constrained(frame_row: pd.Series, menu: pd.DataFrame, targets) -> dict:
    """GT-derived v5-qc block of one final_test image, read from the one locked final run."""
    objects = float(frame_row["realized_weighted_objects"])
    result = {
        "source": "v5-qc final evaluation on final_test (experiments/v5/qc_final, read-only)",
        "realized_weighted_objects": objects,
        "targets": [],
    }
    for target in targets:
        prefix = f"qc__{target}__"
        oracle = menu.iloc[int(frame_row[prefix + "oracle_option"])]
        residual = float(frame_row[prefix + "realized_weighted_residual"])
        result["targets"].append(
            {
                "target_weighted_error_rate": float(target),
                "decision": str(frame_row[prefix + "decision"]),
                "realized_workload": float(frame_row[prefix + "realized_workload"]),
                "realized_weighted_residual_errors": residual,
                "realized_weighted_error_rate": residual / objects if objects > 0 else 0.0,
                "predicted_weighted_error_rate": float(
                    frame_row[prefix + "predicted_weighted_error_rate"]
                ),
                "oracle_decision": str(oracle["decision"]),
                "oracle_family": str(oracle["family"]),
            }
        )
    return result
