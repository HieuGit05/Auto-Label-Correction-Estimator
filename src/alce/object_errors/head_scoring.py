"""P4 step 1: score estimator_val and calibration with the heads locked in P3.

No model is refit here except the P2 image-level count baseline (LightGBM Poisson on
estimator_train, same features and parameters as P2), which P4 compares as an alternative
missing-count source. Ground-truth columns are copied next to the scores for offline
calibration and evaluation only; the models read GT-free features. final_test is refused.
Outputs: data/derived/v5/p4/<split>/{prelabel_scores,candidate_scores,image_scores}.parquet and
region_scores.npz, plus a parity check of estimator_val against the P3 scores.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from alce.configuration import load_configuration, resolve_path
from alce.object_errors import baselines as b
from alce.object_errors.commands import (
    BOX,
    candidate_training_frame,
    git_commit,
    load_box_features,
    load_supervision_tables,
    prelabel_training_frame,
    require_scoring_split,
    write_json,
)
from alce.object_errors.heads_experiment import (
    TRAIN,
    feature_store,
    heads_directory,
    heads_settings,
    model_directory,
    region_split,
)

PRELABEL_LABELS = [
    "is_matched",
    "iou",
    "gt_size_bucket",
    "needs_delete",
    "is_duplicate",
    "needs_resize",
    "severe_localization",
    "needs_relabel",
    "needs_resize_iou_085",
    "is_error_object",
    "is_critical_class",
]
PRELABEL_CONTEXT = ["image_id", "pred_id", "class_id", "confidence", "size_bucket", *BOX]


def aggregation_settings() -> dict:
    return load_configuration("v5/aggregation")


def p4_directory(*parts: str) -> Path:
    return resolve_path("data").joinpath("derived", "v5", "p4", *parts)


def _log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


def score_object_heads(split: str, settings: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Raw (uncalibrated) A and B1 scores of every pre-label and kept candidate of a split."""
    import joblib

    require_scoring_split(split)
    heads = settings["selected_heads"]
    tables = load_supervision_tables(split)
    prelabel_features, candidate_features = load_box_features(split)
    prelabels = prelabel_training_frame(split, tables, prelabel_features)
    candidates = candidate_training_frame(split, tables, candidate_features)
    head = joblib.load(model_directory() / f"object_error_head_{heads['object_error_head']}.joblib")
    predicted = head.predict(prelabels)
    prelabel_scores = prelabels[PRELABEL_CONTEXT + PRELABEL_LABELS].copy()
    for column in (
        "p_delete",
        "p_duplicate_given_delete",
        "p_resize_given_keep",
        "p_severe_given_keep",
        "p_relabel_given_keep",
        "predicted_iou",
    ):
        prelabel_scores[f"raw_{column}"] = predicted[column].to_numpy()
    candidate_model = joblib.load(
        model_directory() / f"candidate_head_{heads['candidate_head']}.joblib"
    )
    candidate_scores = candidates[
        ["image_id", "pred_id", "class_id", "confidence", "size_bucket", *BOX, "is_missing_object"]
    ].copy()
    candidate_scores["raw_p_missing"] = candidate_model.predict_proba(
        candidates[candidate_model.feature_name_]
    )[:, 1]
    return prelabel_scores, candidate_scores


def fit_count_baseline(seed: int):
    """P2 image-level LightGBM Poisson for E[ADD], fit on estimator_train (as in P2 / P3)."""
    summary = load_supervision_tables(TRAIN)["image_summary"].set_index("image_id")
    aggregates = b.image_aggregate_features(*load_box_features(TRAIN), summary.index)
    return b.fit_count_regressor(aggregates, summary["add_count"], seed)


def score_region_head(split: str, settings: dict, device: str) -> dict[str, np.ndarray]:
    import torch

    from alce.object_errors import region_estimator as r

    variant = settings["selected_heads"]["region_head"]
    head_values = heads_settings()
    training = r.TrainingSettings.from_configuration(
        head_values["region_head"], int(head_values["seed"])
    )
    store = feature_store()
    data, components = region_split(store, split)
    network = r.build_network(
        r.channel_count(variant, components), training.width, training.dilations
    )
    state = torch.load(
        model_directory() / f"region_head_{variant}.pt", map_location="cpu", weights_only=True
    )
    network.load_state_dict(state)
    network.to(device)
    probabilities, counts = r.predict(network, data, variant, training.batch_size, device)
    return {
        "image_id": data.images["image_id"].to_numpy(),
        "probabilities": probabilities.astype(np.float16),
        "counts": counts.astype(np.float64),
        "target_heatmaps": data.heatmaps,
        "target_counts": data.counts,
    }


def image_scores(split: str, count_model) -> pd.DataFrame:
    """Image-level GT-free count baseline plus the image context and GT summary (offline)."""
    tables = load_supervision_tables(split)
    summary = tables["image_summary"].set_index("image_id")
    aggregates = b.image_aggregate_features(*load_box_features(split), summary.index)
    frame = summary.copy()
    frame["raw_lightgbm_add"] = count_model.predict(aggregates.loc[summary.index])
    return frame.reset_index()


def run_score_splits(splits: list[str], device: str) -> dict:
    import joblib

    settings = aggregation_settings()
    seed = int(settings["seed"])
    count_model = fit_count_baseline(seed)
    models = resolve_path("models") / "v5" / "p4"
    models.mkdir(parents=True, exist_ok=True)
    joblib.dump(count_model, models / "count_baseline_lightgbm.joblib")
    report = {
        "splits": {},
        "git_commit": git_commit(),
        "selected_heads": settings["selected_heads"],
    }
    for split in splits:
        require_scoring_split(split)
        output = p4_directory(split)
        output.mkdir(parents=True, exist_ok=True)
        prelabels, candidates = score_object_heads(split, settings)
        prelabels.to_parquet(output / "prelabel_scores.parquet", index=False)
        candidates.to_parquet(output / "candidate_scores.parquet", index=False)
        image_scores(split, count_model).to_parquet(output / "image_scores.parquet", index=False)
        _log(f"{split}: A / B1 / count baseline scored")
        region = score_region_head(split, settings, device)
        np.savez_compressed(output / "region_scores.npz", **region)
        _log(f"{split}: B2 scored")
        report["splits"][split] = {
            "prelabels": len(prelabels),
            "candidates": len(candidates),
            "images": len(region["image_id"]),
        }
        if split == "estimator_val":
            report["splits"][split]["parity_with_p3"] = parity_with_p3(
                prelabels, candidates, region
            )
    write_json(report, p4_directory("score_run.json"))
    return report


def parity_with_p3(prelabels: pd.DataFrame, candidates: pd.DataFrame, region: dict) -> dict:
    """Re-scoring estimator_val from the saved models must reproduce the P3 scores."""
    heads = aggregation_settings()["selected_heads"]
    directory = heads_directory("estimator_val")
    p3_prelabels = pd.read_parquet(directory / "prelabel_scores.parquet")
    p3_candidates = pd.read_parquet(directory / "candidate_scores.parquet")
    merged = prelabels.merge(p3_prelabels, on=["image_id", "pred_id"], validate="one_to_one")
    variant = heads["object_error_head"]
    merged_candidates = candidates.merge(
        p3_candidates, on=["image_id", "pred_id"], validate="one_to_one"
    )
    p3_region = np.load(directory / f"region_{heads['region_head']}.npz", allow_pickle=True)
    order = pd.Series(np.arange(len(p3_region["image_id"])), index=p3_region["image_id"])
    aligned = order.loc[region["image_id"]].to_numpy()
    return {
        "p_delete_max_abs_difference": float(
            np.abs(merged["raw_p_delete"] - merged[f"hierarchical_{variant}_p_delete"]).max()
        ),
        "b1_max_abs_difference": float(
            np.abs(
                merged_candidates["raw_p_missing"]
                - merged_candidates[f"b1_{heads['candidate_head']}"]
            ).max()
        ),
        "b2_probability_max_abs_difference": float(
            np.abs(
                region["probabilities"].astype(np.float32)
                - p3_region["probabilities"][aligned].astype(np.float32)
            ).max()
        ),
        "b2_count_max_abs_difference": float(
            np.abs(region["counts"] - p3_region["counts"][aligned]).max()
        ),
    }


def load_scores(split: str, directory: Path | None = None) -> dict:
    directory = directory or p4_directory(split)
    region = np.load(directory / "region_scores.npz", allow_pickle=True)
    return {
        "prelabels": pd.read_parquet(directory / "prelabel_scores.parquet"),
        "candidates": pd.read_parquet(directory / "candidate_scores.parquet"),
        "images": pd.read_parquet(directory / "image_scores.parquet"),
        "region": {key: region[key] for key in region.files},
    }
