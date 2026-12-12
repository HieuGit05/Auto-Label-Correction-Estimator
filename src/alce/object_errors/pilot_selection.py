"""P2 resolution pilot: which images take part (random, seeded, estimator_train / _val only)."""

from __future__ import annotations

import pandas as pd

PILOT_TRAIN, PILOT_VALIDATION = "pilot_train", "pilot_validation"


def select_pilot_images(
    manifest: pd.DataFrame, train_count: int, validation_count: int, seed: int
) -> pd.DataFrame:
    """Manifest rows of the pilot with a `pilot_part` column; never calibration / final_test."""
    parts = []
    for split_name, count, part in (
        ("estimator_train", train_count, PILOT_TRAIN),
        ("estimator_val", validation_count, PILOT_VALIDATION),
    ):
        rows = manifest[manifest["split"] == split_name].sort_values("image_id")
        if len(rows) < count:
            raise ValueError(f"{split_name} has {len(rows)} images, pilot asks for {count}")
        chosen = rows.sample(count, random_state=seed).copy()
        chosen["pilot_part"] = part
        parts.append(chosen)
    return pd.concat(parts, ignore_index=True)
