"""V5 P6: serving manifest (checksums of every run-time artifact) and the parity check between
the serving engine and the locked offline P5 outputs (configs/v5/serving.yaml).

Parity levels on final_test images (read-only comparison with experiments/v5/p5; nothing is
tuned on the result):
  (a) cached detector predictions -> engine, one image per call and all images in one batch,
      against per_image_final_test / boxes_final_test / missing regions of P5;
  (b) YOLO26s re-run from the image files -> engine, against the cached predictions (detector
      determinism) and against P5 (end-to-end).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from alce.configuration import load_configuration, resolve_path
from alce.object_errors.commands import git_commit, write_json

ROOTS = {"models": "models", "experiments": "experiments", "configs": None}


def serving_settings() -> dict:
    return load_configuration("v5/serving")


def _project_root() -> Path:
    from alce.object_errors.final_evaluation import _project_root as root

    return root()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _root(name: str) -> Path:
    return _project_root() / "configs" if ROOTS[name] is None else resolve_path(ROOTS[name])


def manifest_entries(settings: dict) -> list[dict]:
    entries = []
    for root_name, files in settings["manifest_files"].items():
        for relative in files:
            path = _root(root_name) / relative
            if not path.is_file():
                raise FileNotFoundError(f"serving artifact missing: {root_name}/{relative}")
            entries.append(
                {
                    "root": root_name,
                    "path": relative,
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    return entries


def region_grid_of(path: Path) -> list[int]:
    with np.load(path, allow_pickle=True) as values:
        return [int(v) for v in values["probabilities"].shape[1:]]


def build_serving_manifest() -> dict:
    """Write models/v5/serving/manifest.json after checking the locked artifacts."""
    from alce.object_errors.final_evaluation import verify_locked_artifacts
    from alce.object_errors.inference_engine import serving_directory

    verification = verify_locked_artifacts()
    settings = serving_settings()
    grid_path = _project_root() / settings["region_grid_source"]
    manifest = {
        "version": settings["version"],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_commit": git_commit(),
        "final_protocol_sha256": verification["final_protocol_sha256"],
        "locked_artifacts_verified": verification["verified_files"],
        "region_grid": region_grid_of(grid_path),
        "region_grid_source": settings["region_grid_source"],
        "files": manifest_entries(settings),
        "note": (
            "Run-time artifacts of the P6 serving engine (not in Git). The engine refuses to "
            "start when a hash differs. Costs are a simulated annotation cost estimate."
        ),
    }
    write_json(manifest, serving_directory() / "manifest.json")
    return manifest


def verify_serving_manifest(manifest: dict) -> dict:
    """Raise when a listed file is missing or changed; returns a short summary."""
    mismatches = []
    for entry in manifest["files"]:
        path = _root(entry["root"]) / entry["path"]
        if not path.is_file() or _sha256(path) != entry["sha256"]:
            mismatches.append(f"{entry['root']}/{entry['path']}")
    if mismatches:
        raise RuntimeError(f"serving artifacts changed since the manifest: {mismatches}")
    return {"verified_files": len(manifest["files"]), "mismatches": []}


# --- parity -------------------------------------------------------------------------------------

CATEGORICAL_COLUMNS = (
    "route__cost_sensitive",
    "decision",
    "correction_sub_mode",
    "predicted_effort_level_original",
    "predicted_effort_level_cal_b_tuned",
)
BOX_COLUMNS = (
    "p_delete",
    "p_duplicate_given_delete",
    "p_resize_given_keep",
    "p_severe_given_keep",
    "p_relabel_given_keep",
    "predicted_iou",
    "event_delete",
    "event_duplicate",
    "event_resize",
    "event_severe_resize",
    "event_relabel",
)
BOX_COORDINATES = ["x1", "y1", "x2", "y2"]
REGION_COLUMNS = ("x1", "y1", "x2", "y2", "peak_x", "peak_y", "expected_objects", "area_fraction")


def numeric_parity_columns(engine_frame: pd.DataFrame, reference: pd.DataFrame) -> list[str]:
    """Shared GT-free numeric columns (predicted / expected / estimated quantities)."""
    prefixes = ("predicted", "expected", "estimated", "prelabel_count")
    return [
        column
        for column in engine_frame.columns
        if column in reference.columns
        and column.startswith(prefixes)
        and pd.api.types.is_numeric_dtype(engine_frame[column])
        and pd.api.types.is_numeric_dtype(reference[column])
    ]


def frame_differences(engine_frame: pd.DataFrame, reference: pd.DataFrame, tolerance: float):
    """Per-column max |difference| on shared numeric columns and exact equality of the
    categorical outputs; both frames indexed by image_id."""
    reference = reference.reindex(engine_frame.index)
    numeric = {}
    for column in numeric_parity_columns(engine_frame, reference):
        first = engine_frame[column].to_numpy(float)
        second = reference[column].to_numpy(float)
        both_missing = np.isnan(first) & np.isnan(second)
        difference = np.where(both_missing, 0.0, np.abs(first - second))
        numeric[column] = float(np.nan_to_num(difference, nan=np.inf).max(initial=0.0))
    categorical = {}
    for column in CATEGORICAL_COLUMNS:
        if column in engine_frame and column in reference:
            first = engine_frame[column].astype(object).where(engine_frame[column].notna(), None)
            second = reference[column].astype(object).where(reference[column].notna(), None)
            categorical[column] = int((first.to_numpy() != second.to_numpy()).sum())
    worst = max(numeric.values(), default=0.0)
    return {
        "images": len(engine_frame),
        "numeric_columns": len(numeric),
        "maximum_absolute_difference": worst,
        "worst_columns": dict(sorted(numeric.items(), key=lambda item: -item[1])[:5]),
        "categorical_mismatches": categorical,
        "passes": worst <= tolerance and not any(categorical.values()),
    }


def keyed_differences(engine_rows, reference_rows, keys, columns, tolerance: float) -> dict:
    merged = engine_rows.merge(
        reference_rows, on=keys, how="outer", suffixes=("_engine", "_p5"), indicator=True
    )
    only = merged["_merge"].value_counts().to_dict()
    both = merged[merged["_merge"] == "both"]
    differences = {
        column: float(
            np.abs(
                both[f"{column}_engine"].to_numpy(float) - both[f"{column}_p5"].to_numpy(float)
            ).max(initial=0.0)
        )
        for column in columns
    }
    worst = max(differences.values(), default=0.0)
    return {
        "rows_matched": int(only.get("both", 0)),
        "rows_engine_only": int(only.get("left_only", 0)),
        "rows_p5_only": int(only.get("right_only", 0)),
        "maximum_absolute_difference": worst,
        "worst_columns": dict(sorted(differences.items(), key=lambda item: -item[1])[:5]),
        "passes": worst <= tolerance and not only.get("left_only") and not only.get("right_only"),
    }


def parity_sample(per_image: pd.DataFrame, demo: dict, count: int, seed: int) -> list[str]:
    """Every demo-case image plus `count` other final_test images (seeded draw)."""
    chosen = []
    for group in demo["groups"].values():
        for kind in ("success", "failure"):
            chosen += [case["image_id"] for case in group.get(kind, [])]
    chosen += [case["image_id"] for case in demo.get("largest_route_regret", [])]
    chosen = list(dict.fromkeys(chosen))
    remaining = sorted(set(per_image["image_id"]) - set(chosen))
    random = np.random.default_rng(seed).choice(remaining, size=count, replace=False)
    return chosen + sorted(str(value) for value in random)


def compare_with_p5(pipeline, predictions, sizes, image_ids, p5: dict, tolerance) -> dict:
    """Engine run one image at a time and all images in one batch, against the P5 outputs."""
    single_frames, single_boxes, single_regions = [], [], []
    seconds = []
    for image_id in image_ids:
        started = time.perf_counter()
        scored = pipeline.score(
            predictions[predictions["image_id"] == image_id], sizes[sizes["image_id"] == image_id]
        )
        seconds.append(time.perf_counter() - started)
        single_frames.append(scored["per_image"])
        single_boxes.append(scored["boxes"])
        single_regions.append(scored["prediction"]["kept_regions"])
    batch = pipeline.score(
        predictions[predictions["image_id"].isin(set(image_ids))],
        sizes[sizes["image_id"].isin(set(image_ids))],
    )
    single = pd.concat(single_frames)
    reference = p5["per_image"].set_index("image_id")
    box_keys = ["image_id", "pred_id"]
    region_keys = ["image_id", "region_key"]
    boxes = pd.concat(single_boxes, ignore_index=True)
    regions = pd.concat(single_regions, ignore_index=True)
    p5_boxes = p5["boxes"][p5["boxes"]["image_id"].isin(set(image_ids))]
    p5_regions = p5["regions"][p5["regions"]["image_id"].isin(set(image_ids))]
    return {
        "single_image_vs_p5": frame_differences(single, reference, tolerance),
        "batch_vs_p5": frame_differences(batch["per_image"], reference, tolerance),
        "single_image_vs_batch": frame_differences(single, batch["per_image"], tolerance),
        "boxes_single_image_vs_p5": keyed_differences(
            boxes[[*box_keys, *BOX_COLUMNS]],
            p5_boxes[[*box_keys, *BOX_COLUMNS]],
            box_keys,
            BOX_COLUMNS,
            tolerance,
        ),
        "regions_single_image_vs_p5": keyed_differences(
            regions[[*region_keys, *REGION_COLUMNS]],
            p5_regions[[*region_keys, *REGION_COLUMNS]],
            region_keys,
            REGION_COLUMNS,
            tolerance,
        ),
        "seconds_per_image_engine_only": {
            "mean": float(np.mean(seconds)),
            "maximum": float(np.max(seconds)),
        },
        "single_frame": single,
    }


def detector_rerun(images: pd.DataFrame, device: str) -> tuple[pd.DataFrame, list[float]]:
    """YOLO26s re-run one image per call (the serving path) with the stored predict settings."""
    from alce.detectors.infer import PredictionSettings, YoloDetector
    from alce.object_errors.commands import local_image_path
    from alce.service.inference import yolo_device_of

    weights = resolve_path("models") / "detector" / "yolo26s_bdd" / "weights" / "best.pt"
    settings = PredictionSettings.from_configuration()
    detector = YoloDetector(weights, settings, yolo_device_of(device))
    frames, seconds = [], []
    for image_id, manifest_path in zip(images["image_id"], images["path"], strict=True):
        path = local_image_path(manifest_path)
        if not path.is_file():
            raise FileNotFoundError(f"final_test image not available locally: {path.name}")
        started = time.perf_counter()
        frames += detector([path], [image_id])
        seconds.append(time.perf_counter() - started)
    return pd.concat(frames, ignore_index=True), seconds


def matched_detections(first: pd.DataFrame, second: pd.DataFrame) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matching of two detection sets of one image by IoU (> 0)."""
    from alce.matching.iou import pairwise_iou

    if first.empty or second.empty:
        return []
    iou = pairwise_iou(
        first[BOX_COORDINATES].to_numpy(float), second[BOX_COORDINATES].to_numpy(float)
    )
    pairs = []
    used_first, used_second = set(), set()
    for flat in np.argsort(-iou, axis=None, kind="stable"):
        row, column = divmod(int(flat), iou.shape[1])
        if iou[row, column] <= 0:
            break
        if row in used_first or column in used_second:
            continue
        used_first.add(row)
        used_second.add(column)
        pairs.append((row, column, float(iou[row, column])))
    return pairs


def detector_differences(rerun: pd.DataFrame, cached: pd.DataFrame) -> dict:
    """Detector determinism per image: box / pre-label counts, and for boxes matched by IoU the
    coordinate, confidence and class differences."""
    per_image = []
    for image_id, cached_rows in cached.groupby("image_id"):
        cached_rows = cached_rows.reset_index(drop=True)
        new_rows = rerun[rerun["image_id"] == image_id].reset_index(drop=True)
        pairs = matched_detections(cached_rows, new_rows)
        first = cached_rows.loc[[pair[0] for pair in pairs]]
        second = new_rows.loc[[pair[1] for pair in pairs]]
        coordinate = np.abs(
            first[BOX_COORDINATES].to_numpy(float) - second[BOX_COORDINATES].to_numpy(float)
        )
        per_image.append(
            {
                "image_id": image_id,
                "cached_boxes": len(cached_rows),
                "rerun_boxes": len(new_rows),
                "prelabels_cached": int(cached_rows["is_prelabel"].sum()),
                "prelabels_rerun": int(new_rows["is_prelabel"].sum()),
                "matched_boxes": len(pairs),
                "minimum_matched_iou": min((pair[2] for pair in pairs), default=None),
                "maximum_coordinate_difference": float(coordinate.max(initial=0.0)),
                "maximum_confidence_difference": float(
                    np.abs(first["confidence"].to_numpy() - second["confidence"].to_numpy()).max(
                        initial=0.0
                    )
                ),
                "class_mismatches": int(
                    (first["class_id"].to_numpy() != second["class_id"].to_numpy()).sum()
                ),
            }
        )
    frame = pd.DataFrame(per_image)
    return {
        "images": len(frame),
        "images_with_same_box_count": int((frame["cached_boxes"] == frame["rerun_boxes"]).sum()),
        "images_with_same_prelabel_count": int(
            (frame["prelabels_cached"] == frame["prelabels_rerun"]).sum()
        ),
        "unmatched_boxes": int(
            (frame["cached_boxes"] + frame["rerun_boxes"] - 2 * frame["matched_boxes"]).sum()
        ),
        "minimum_matched_iou": float(frame["minimum_matched_iou"].dropna().min()),
        "maximum_coordinate_difference": float(frame["maximum_coordinate_difference"].max()),
        "maximum_confidence_difference": float(frame["maximum_confidence_difference"].max()),
        "class_mismatches": int(frame["class_mismatches"].sum()),
        "per_image": frame.to_dict(orient="records"),
    }


def run_serving_parity(device: str = "cuda") -> dict:
    """Parity of the serving engine with the locked P5 offline outputs (final_test)."""
    from alce.object_errors.commands import FINAL_TEST, _read_manifest, final_test_access
    from alce.object_errors.inference_engine import LockedPipeline, read_serving_manifest
    from alce.pipeline import load_predictions

    started = time.time()
    settings = serving_settings()
    parity = settings["parity"]
    tolerance = float(parity["absolute_tolerance"])
    manifest = read_serving_manifest()
    manifest_check = verify_serving_manifest(manifest)
    pipeline = LockedPipeline.from_artifacts(device, manifest["region_grid"])
    p5_directory = resolve_path("experiments") / "v5" / "p5"
    reason = "P6 serving parity: read-only comparison with the locked P5 outputs; nothing tuned"
    with final_test_access(reason):
        p5 = {
            "per_image": pd.read_parquet(p5_directory / "per_image_final_test.parquet"),
            "boxes": pd.read_parquet(p5_directory / "boxes_final_test.parquet"),
            "regions": pd.read_parquet(p5_directory / "missing_kept_regions_final_test.parquet"),
        }
        demo = json.loads((p5_directory / "demo_cases.json").read_text(encoding="utf-8"))
        image_ids = parity_sample(
            p5["per_image"], demo, int(parity["random_images"]), int(parity["seed"])
        )
        manifest_frame = _read_manifest().set_index("image_id").loc[image_ids].reset_index()
        sizes = manifest_frame[["image_id", "width", "height"]]
        predictions = load_predictions(FINAL_TEST)
        predictions = predictions[predictions["image_id"].isin(set(image_ids))]
        cached = compare_with_p5(pipeline, predictions, sizes, image_ids, p5, tolerance)
        report = {
            "version": settings["version"],
            "git_commit": git_commit(),
            "device": device,
            "manifest": manifest_check,
            "images": len(image_ids),
            "image_ids": image_ids,
            "tolerance": tolerance,
            "level_a_cached_predictions": {k: v for k, v in cached.items() if k != "single_frame"},
        }
        if parity["detector_rerun"]:
            rerun, seconds = detector_rerun(manifest_frame, device)
            rerun_scored = pipeline.score(rerun, sizes)["per_image"]
            report["level_b_detector_rerun"] = {
                "detector": detector_differences(rerun, predictions),
                "end_to_end_vs_p5": frame_differences(
                    rerun_scored, p5["per_image"].set_index("image_id"), tolerance
                ),
                "seconds_per_image_detector": {
                    "mean": float(np.mean(seconds)),
                    "maximum": float(np.max(seconds)),
                    "note": "first call includes model warm-up",
                },
            }
    report["seconds"] = round(time.time() - started, 1)
    output = resolve_path("experiments") / parity["output"]
    write_json(report, output / f"serving_parity_{device.split(':')[0]}.json")
    return report
