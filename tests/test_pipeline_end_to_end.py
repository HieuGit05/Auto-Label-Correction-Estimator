"""End-to-end run of the CLI stages on the 20 fixture images (PROJECT_PLAN §10.4).

The detector and DINOv3 are replaced by perturbed GT pre-labels and handcrafted features only,
so it runs on CPU in CI. Each fixture image is reused under several ids to reach 60 images.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as parquet
import pytest
from typer.testing import CliRunner

from alce.data.bdd_labels import load_bdd_labels
from alce.data.prepare import build_manifest_and_ground_truth
from alce.data.schema import ESTIMATOR_SPLITS, GROUND_TRUTH_SCHEMA, MANIFEST_SCHEMA
from alce.detectors.infer import prediction_rows, to_predictions_table
from alce.pipeline import app

FIXTURE_DIRECTORY = Path(__file__).parent / "fixtures" / "bdd"
SPLIT_PLAN = (
    ["estimator_train"] * 36 + ["estimator_val"] * 8 + ["calibration"] * 8 + ["final_test"] * 8
)


def perturbed_predictions(ground_truth: pd.DataFrame, image_id: str, seed: int) -> pd.DataFrame:
    random_generator = np.random.default_rng(seed)
    boxes = ground_truth[["x1", "y1", "x2", "y2"]].to_numpy(float)
    classes = ground_truth["class_id"].to_numpy(int)
    keep = random_generator.random(len(boxes)) > 0.2 * (seed % 3)  # ADD on some images
    boxes = boxes[keep] + random_generator.normal(0, 2 + 3 * (seed % 2), size=(keep.sum(), 4))
    classes = classes[keep].copy()
    if len(classes) and seed % 4 == 0:
        classes[0] = (classes[0] + 1) % 10  # RELABEL
    if seed % 5 == 0:
        boxes = np.vstack([boxes, [[600, 300, 700, 400]]])  # DELETE
        classes = np.append(classes, 2)
    confidences = random_generator.uniform(0.3, 0.95, len(classes))
    below = np.array([[50, 50, 80, 90]]), np.array([0.1]), np.array([0])
    return prediction_rows(
        image_id,
        np.vstack([boxes, below[0]]),
        np.concatenate([confidences, below[1]]),
        np.concatenate([classes, below[2]]),
        0.25,
        "test-detector",
        1280,
        720,
    )


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("alce")
    images = load_bdd_labels(FIXTURE_DIRECTORY / "labels.json")
    manifest, ground_truth, _ = build_manifest_and_ground_truth(
        {"val": images}, {"val": FIXTURE_DIRECTORY / "images"}
    )
    manifest_rows, ground_truth_rows, prediction_frames = [], [], {}
    for index, split_name in enumerate(SPLIT_PLAN):
        source = manifest.iloc[index % len(manifest)]
        image_id = f"session{index // 2:03d}-{index:04d}"
        manifest_rows.append(
            source.to_dict()
            | {"image_id": image_id, "split": split_name, "group_id": f"session{index // 2:03d}",
               "sha256": f"{source['sha256'][:56]}{index:08d}"}
        )  # fmt: skip
        source_boxes = ground_truth[ground_truth["image_id"] == source["image_id"]]
        ground_truth_rows.append(source_boxes.assign(image_id=image_id))
        prediction_frames.setdefault(split_name, []).append(
            perturbed_predictions(source_boxes, image_id, seed=index)
        )
    data = root / "data"
    (data / "manifests").mkdir(parents=True)
    (data / "targets").mkdir(parents=True)
    parquet.write_table(
        pa.Table.from_pandas(
            pd.DataFrame(manifest_rows)[MANIFEST_SCHEMA.names], MANIFEST_SCHEMA,
            preserve_index=False,
        ),
        data / "manifests" / "manifest.parquet",
    )  # fmt: skip
    parquet.write_table(
        pa.Table.from_pandas(
            pd.concat(ground_truth_rows), GROUND_TRUTH_SCHEMA, preserve_index=False
        ),
        data / "targets" / "ground_truth.parquet",
    )
    for split_name, frames in prediction_frames.items():
        directory = data / "predictions" / split_name
        directory.mkdir(parents=True)
        parquet.write_table(
            to_predictions_table(pd.concat(frames, ignore_index=True)),
            directory / "part-00000.parquet",
        )
    return root


def run(arguments, root, monkeypatch):
    monkeypatch.setenv("ALCE_PATH_DATA", str(root / "data"))
    monkeypatch.setenv("ALCE_PATH_MODELS", str(root / "models"))
    monkeypatch.setenv("ALCE_PATH_EXPERIMENTS", str(root / "experiments"))
    result = CliRunner().invoke(app, arguments, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result.output


def test_targets_and_features_stages_run_end_to_end(workspace, monkeypatch):
    root = workspace
    output = run(["build-targets"], root, monkeypatch)
    assert "oracle routes" in output
    targets = parquet.read_table(root / "data" / "targets" / "targets.parquet").to_pandas()
    assert len(targets) == 60
    assert "bad (severe)" in output
    # severe errors are a subset of all errors
    assert (targets["bad"] <= targets["bad_any"]).all()
    assert (targets["critical_miss"] <= targets["bad"]).all()
    np.testing.assert_array_equal(
        targets["n_gt"], targets["n_pred"] - targets["n_delete"] + targets["n_add"]
    )

    run(["extract-features", "--no-with-dinov3"], root, monkeypatch)
    from alce.pipeline import load_split_features

    for split_name in ESTIMATOR_SPLITS:
        features = load_split_features(split_name)
        assert len(features) == SPLIT_PLAN.count(split_name)
        assert features["image_id"].is_unique
