"""Small, self-contained copy of the V3 artifacts for a hosted demo (`alce build-demo-bundle`).

The bundle mirrors the repository layout (data/, models/, experiments/), so a server only sets
ALCE_ROOT to it. Evaluation files are copied whole and unchanged (the web layer checks their
sha256 against report.json); BDD images are copied only for a chosen subset, and the server
lists only those (`alce serve --available-images-only`).

Image choice (fixed seed): every final_test image where drawing from scratch was at least as
cheap (oracle MANUAL) or the model chose MANUAL, then images where a Jev review is recommended,
then a random fill. BDD100K images stay under the BDD100K license: keep a hosted demo private
or password-protected unless the license allows sharing them.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from alce.configuration import resolve_path

SPLIT = "final_test"


def select_demo_images(
    decisions: pd.DataFrame, image_count: int, seed: int = 20261210, recommended_share=0.2
) -> list[str]:
    """Image ids for the demo: hard cases first, then Jev-recommended, then random."""
    from alce.service.jev import jev_recommendation

    if image_count <= 0:
        raise ValueError("image_count must be positive")
    random = np.random.default_rng(seed)
    ordered = decisions.sort_values("image_id")
    chosen: list[str] = []

    def take(candidates: pd.Series, limit: int) -> None:
        pool = [key for key in candidates if key not in set(chosen)]
        if len(pool) > limit:
            pool = list(random.choice(pool, size=limit, replace=False))
        chosen.extend(sorted(pool))

    hard = ordered["route"].eq("MANUAL")
    if "oracle_route_v3" in ordered:
        hard |= ordered["oracle_route_v3"].eq("MANUAL")
    take(ordered.loc[hard, "image_id"], image_count)
    recommended = pd.Series(
        [
            jev_recommendation(*values)[0]
            for values in ordered[
                ["cost_correction", "cost_manual", "delta_low", "delta_high"]
            ].itertuples(index=False)
        ],
        index=ordered.index,
    )
    take(
        ordered.loc[recommended, "image_id"],
        max(min(int(image_count * recommended_share), image_count - len(chosen)), 0),
    )
    take(ordered["image_id"], max(image_count - len(chosen), 0))
    return chosen[:image_count]


def copy_file(source: Path, target: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"{source} is missing: build the V3 artifacts first")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def build_demo_bundle(output: Path, image_count: int = 300) -> dict:
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty")
    data, models, experiments = (resolve_path(key) for key in ("data", "models", "experiments"))
    policy = json.loads((models / "policy" / "binary_v3.json").read_text(encoding="utf-8"))
    variant = policy["variant"]

    decisions_path = experiments / "v3" / f"decisions_{SPLIT}.parquet"
    decisions = pd.read_parquet(decisions_path)
    selected = select_demo_images(decisions, image_count)

    copies = {
        data / "manifests" / "manifest.parquet": output / "data/manifests/manifest.parquet",
        decisions_path: output / f"experiments/v3/decisions_{SPLIT}.parquet",
        experiments / "v3" / f"oracle_{SPLIT}.parquet": output
        / f"experiments/v3/oracle_{SPLIT}.parquet",
        experiments / "v3" / SPLIT / "report.json": output / f"experiments/v3/{SPLIT}/report.json",
        models / "policy" / "binary_v3.json": output / "models/policy/binary_v3.json",
        models / "estimator" / variant / "estimator.pkl": output
        / f"models/estimator/{variant}/estimator.pkl",
        resolve_path("detector_weights"): output / "models/detector/yolo26s_bdd/weights/best.pt",
    }
    benchmark = experiments / "v3" / "inference_benchmark.json"
    if benchmark.is_file():
        copies[benchmark] = output / "experiments/v3/inference_benchmark.json"
    for source, target in copies.items():
        copy_file(source, target)

    for part in sorted((data / "predictions" / SPLIT).glob("*.parquet")):
        copy_file(part, output / "data/predictions" / SPLIT / part.name)
    truth = pd.read_parquet(data / "targets" / "ground_truth.parquet")
    truth_path = output / "data/targets/ground_truth.parquet"
    truth_path.parent.mkdir(parents=True, exist_ok=True)
    truth[truth["image_id"].isin(selected)].to_parquet(truth_path, index=False)

    manifest = pd.read_parquet(data / "manifests" / "manifest.parquet")
    manifest = manifest[manifest["image_id"].isin(selected)]
    images = output / "data/bdd100k/images/100k"
    copied_images = 0
    for row in manifest.itertuples():
        source = resolve_path(f"bdd_images_{row.official_split}") / Path(row.path).name
        copy_file(source, images / row.official_split / source.name)
        copied_images += 1

    summary = {
        "variant": variant,
        "model_version": f"{variant}@{policy['experiment_version']}",
        "selected_images": copied_images,
        "image_ids": selected,
        "license_note": "BDD100K images: follow the BDD100K license before sharing the demo.",
    }
    (output / "BUNDLE.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
