"""P3 experiment: fit heads A / B1 / B2 on estimator_train, report on estimator_val.

Three steps, each resumable from its saved outputs:
  run_object_heads   A (flat and hierarchical) and B1, each with / without DINOv3 box features
  run_region_heads   B2 variants (full, without_dinov3, dinov3_only)
  run_heads_report   RQ1-RQ3 with paired group bootstrap, subgroups, preliminary calibration,
                     failure cases -> experiments/v5/p3/ablation.json
calibration and final_test are never read here.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from alce.configuration import load_configuration, resolve_path
from alce.object_errors import baselines as b
from alce.object_errors.commands import (
    BOX,
    _load_diagnostic_tables,
    _read_manifest,
    candidate_training_frame,
    git_commit,
    load_box_features,
    load_supervision_tables,
    prelabel_training_frame,
    write_json,
)

TRAIN, VALIDATION = "estimator_train", "estimator_val"
OBJECT_VARIANTS = ("handcrafted", "handcrafted_plus_dinov3", "dinov3_only")


def heads_settings() -> dict:
    return load_configuration("v5/heads")


def feature_store():
    from alce.object_errors.feature_store import FeatureStore

    return FeatureStore.open(resolve_path("data") / heads_settings()["feature_directory"])


def heads_directory(*parts: str) -> Path:
    return resolve_path("data").joinpath("derived", "v5", "heads", *parts)


def model_directory() -> Path:
    return resolve_path("models") / "v5" / "heads"


def _log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


# --- A and B1 ---------------------------------------------------------------------------------


def _dino_frames(store, split: str, prelabels, candidates, projections=None, components=32):
    """DINOv3 box columns for pre-label and candidate rows; projections fit on train only."""
    from alce.object_errors.object_heads import DinoProjection, align_embeddings

    index, inside, ring = store.box_embeddings(split)
    fitted = {} if projections is None else projections
    frames = {}
    for kind, rows in (("prelabel", prelabels), ("candidate", candidates)):
        kind_inside, kind_ring = align_embeddings(rows, index, inside, ring, kind)
        if projections is None:
            fitted[kind] = DinoProjection.fit(kind_inside, kind_ring, components, seed=0)
        frames[kind] = fitted[kind].features(kind_inside, kind_ring, rows.index)
        del kind_inside, kind_ring
    return frames, fitted


def _variant_columns(handcrafted: list[str], dino: list[str]) -> dict[str, list[str]]:
    return {
        "handcrafted": handcrafted,
        "handcrafted_plus_dinov3": handcrafted + dino,
        "dinov3_only": dino,
    }


def run_object_heads() -> dict:
    """Fit A (flat per target and hierarchical) and B1 for each feature variant."""
    import joblib

    from alce.object_errors.object_heads import ObjectErrorHead, fit_candidate_head

    values = heads_settings()
    seed = int(values["seed"])
    store = feature_store()
    frames, projections = {}, None
    for split in (TRAIN, VALIDATION):
        tables = _load_diagnostic_tables(split)
        prelabel_features, candidate_features = load_box_features(split)
        prelabels = prelabel_training_frame(split, tables, prelabel_features)
        candidates = candidate_training_frame(split, tables, candidate_features)
        dino, projections = _dino_frames(
            store,
            split,
            prelabels,
            candidates,
            projections,
            int(values["object_heads"]["dino_box_components"]),
        )
        frames[split] = (
            prelabels.join(dino["prelabel"]),
            candidates.join(dino["candidate"]),
        )
        _log(f"{split}: {len(prelabels)} pre-labels, {len(candidates)} candidates with DINOv3")
    train_prelabels, train_candidates = frames[TRAIN]
    validation_prelabels, validation_candidates = frames[VALIDATION]
    dino_columns = [c for c in train_prelabels.columns if c.startswith("dino_")]
    prelabel_variants = _variant_columns(
        b.feature_columns(load_box_features(TRAIN)[0]), dino_columns
    )
    candidate_variants = _variant_columns(
        b.feature_columns(load_box_features(TRAIN)[1]), dino_columns
    )
    targets = {**b.PRELABEL_TARGETS, **b.SECONDARY_PRELABEL_TARGETS}
    prelabel_scores = validation_prelabels[
        [
            "image_id",
            "pred_id",
            "class_id",
            "confidence",
            "size_bucket",
            "group_id",
            "time_of_day",
            "weather",
            "is_matched",
            "iou",
            *BOX,
        ]
    ].copy()
    for name, target in targets.items():
        prelabel_scores[f"label_{name}"] = target(validation_prelabels).to_numpy(bool)
    candidate_scores = validation_candidates[
        [
            "image_id",
            "pred_id",
            "class_id",
            "confidence",
            "size_bucket",
            "group_id",
            "time_of_day",
            "weather",
            "is_missing_object",
            *BOX,
        ]
    ].copy()
    models = model_directory()
    models.mkdir(parents=True, exist_ok=True)
    joblib.dump(projections, models / "dino_box_projections.joblib")
    for variant in values["object_heads"]["variants"]:
        columns = prelabel_variants[variant]
        for name, target in targets.items():
            model = b.fit_classifier(train_prelabels[columns], target(train_prelabels), seed)
            prelabel_scores[f"flat_{variant}_{name}"] = model.predict_proba(
                validation_prelabels[columns]
            )[:, 1]
        _log(f"A flat {variant} done")
        head = ObjectErrorHead.fit(train_prelabels, columns, seed)
        predicted = head.predict(validation_prelabels)
        for column in predicted.columns:
            prelabel_scores[f"hierarchical_{variant}_{column}"] = predicted[column].to_numpy()
        joblib.dump(head, models / f"object_error_head_{variant}.joblib")
        _log(f"A hierarchical {variant} done")
        candidate_model = fit_candidate_head(train_candidates, candidate_variants[variant], seed)
        candidate_scores[f"b1_{variant}"] = candidate_model.predict_proba(
            validation_candidates[candidate_variants[variant]]
        )[:, 1]
        joblib.dump(candidate_model, models / f"candidate_head_{variant}.joblib")
        _log(f"B1 {variant} done")
    output = heads_directory(VALIDATION)
    output.mkdir(parents=True, exist_ok=True)
    prelabel_scores.to_parquet(output / "prelabel_scores.parquet", index=False)
    candidate_scores.to_parquet(output / "candidate_scores.parquet", index=False)
    summary = {
        "fit_split": TRAIN,
        "prediction_split": VALIDATION,
        "prelabel_rows": len(prelabel_scores),
        "candidate_rows": len(candidate_scores),
        "dino_columns": len(dino_columns),
        "git_commit": git_commit(),
    }
    write_json(summary, output / "object_heads_run.json")
    return summary


# --- B2 ----------------------------------------------------------------------------------------


def region_split(store, split: str):
    """SplitData for B2: images of the split in feature-store order, box channels from
    predictions, targets from the supervision tables (targets only)."""
    from alce.object_errors import region_estimator as r

    tables = load_supervision_tables(split)
    manifest = _read_manifest().set_index("image_id")
    images = store.split_images(split)[["image_id"]].copy()
    images["width"] = manifest.loc[images["image_id"], "width"].to_numpy()
    images["height"] = manifest.loc[images["image_id"], "height"].to_numpy()
    sample = store.maps(images["image_id"].iloc[:1])
    grid = tuple(int(v) for v in sample.shape[1:3])
    prelabels = tables["prelabel_errors"][["image_id", *BOX, "confidence"]]
    candidates = tables["candidates"]
    candidates = candidates.loc[candidates["is_kept"], ["image_id", *BOX, "confidence"]]
    boxes = r.box_channels(images, prelabels, candidates, grid)
    heatmaps, counts = r.region_targets(images, tables["missing_objects"], grid)
    return r.SplitData(store, images, boxes, heatmaps, counts, grid), int(sample.shape[-1])


def run_region_heads(variants: list[str] | None, device: str = "cuda") -> dict:
    import torch

    from alce.object_errors import region_estimator as r

    values = heads_settings()
    seed = int(values["seed"])
    settings = r.TrainingSettings.from_configuration(values["region_head"], seed)
    store = feature_store()
    train, components = region_split(store, TRAIN)
    validation, _ = region_split(store, VALIDATION)
    _log(f"B2 data: train {len(train.images)}, validation {len(validation.images)}")
    output, models = heads_directory(VALIDATION), model_directory()
    output.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    report = {}
    for variant in variants or values["region_head"]["variants"]:
        started = time.perf_counter()
        network, history = r.train_region_estimator(
            train, validation, variant, components, settings, device, log=_log
        )
        probabilities, counts = r.predict(network, validation, variant, settings.batch_size, device)
        torch.save(network.state_dict(), models / f"region_head_{variant}.pt")
        np.savez_compressed(
            output / f"region_{variant}.npz",
            image_id=validation.images["image_id"].to_numpy(),
            probabilities=probabilities.astype(np.float16),
            counts=counts,
        )
        report[variant] = {
            "history": history,
            "best_epoch": int(np.argmin([h["validation_total_loss"] for h in history]) + 1),
            "seconds": round(time.perf_counter() - started, 1),
        }
    write_json(
        {"settings": values["region_head"], "variants": report, "git_commit": git_commit()},
        output / "region_heads_run.json",
    )
    return report
