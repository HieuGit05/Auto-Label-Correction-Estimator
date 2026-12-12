"""B2 check: the selected region head against a spatial-prior baseline (exploratory, P3).

The baseline ranks the cells of every image identically, by how many estimator_train images
have a region target (missed object of group R) centred in that cell. If B2 only learned where
missed objects usually are (the horizon band), it would not beat this baseline. Evaluated on
estimator_val with the same cell-recall metric and group bootstrap as P3.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alce.object_errors.commands import (
    _read_manifest,
    load_supervision_tables,
    v5_experiment_path,
    write_json,
)
from alce.object_errors.heads_experiment import TRAIN
from alce.object_errors.region_estimator import region_targets, top_cell_hits


def spatial_prior_map(images: pd.DataFrame, missing: pd.DataFrame, grid: tuple[int, int]):
    """(rows, columns) number of images whose region-target heatmap is set in each cell."""
    heatmaps, _ = region_targets(images, missing, grid)
    return heatmaps.astype(np.float64).sum(axis=0)


def run_spatial_prior_check(variant: str = "without_dinov3") -> dict:
    from alce.object_errors import baselines as b
    from alce.object_errors.heads_report import Reporter

    reporter = Reporter()
    model = reporter.region[variant]["probabilities"]
    grid = model.shape[1:]
    manifest = _read_manifest()
    train_images = manifest.loc[manifest["split"] == TRAIN, ["image_id", "width", "height"]]
    prior = spatial_prior_map(
        train_images.reset_index(drop=True),
        load_supervision_tables(TRAIN)["missing_objects"],
        grid,
    )
    targets = reporter.missing[reporter.missing["is_region_estimator_target"].astype(bool)]
    targets = targets.reset_index(drop=True)
    images = reporter.region_images(variant)
    prior_maps = np.broadcast_to(prior[None].astype(np.float32), model.shape)
    groups = targets["group_id"].to_numpy()
    small = (targets["size_bucket"] == "small").to_numpy()
    primary = float(reporter.values["evaluation"]["area_budget"])
    report = {
        "variant": variant,
        "fit_split": TRAIN,
        "report_split": "estimator_val",
        "train_target_cells": int(prior.sum()),
        "note": "Exploratory check, not a pre-declared comparison.",
        "results": {},
    }
    for budget in [float(v) for v in reporter.values["evaluation"]["diagnostic_area_budgets"]]:
        model_hits = top_cell_hits(model, images, targets, budget)
        prior_hits = top_cell_hits(prior_maps, images, targets, budget)
        entry = {
            "b2": round(float(model_hits.mean()), 4),
            "spatial_prior": round(float(prior_hits.mean()), 4),
            "b2_small": round(float(model_hits[small].mean()), 4),
            "spatial_prior_small": round(float(prior_hits[small].mean()), 4),
        }
        if budget == primary:
            entry["difference"] = b.paired_difference(
                reporter.bootstrap(groups),
                lambda i, hits=model_hits: float(hits[i].mean()),
                lambda i, hits=prior_hits: float(hits[i].mean()),
                len(targets),
            )
        report["results"][str(budget)] = entry
    write_json(report, v5_experiment_path("p3", "b2_spatial_prior_check.json"))
    return report
