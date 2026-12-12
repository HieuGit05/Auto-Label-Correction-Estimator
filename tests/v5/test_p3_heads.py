"""P3 heads: hierarchical object-error head, ECE, B2 inputs / targets / ranking."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alce.object_errors import object_heads, region_estimator
from alce.object_errors.feature_store import FeatureStore

GRID = (4, 8)


def _images():
    return pd.DataFrame({"image_id": ["a", "b"], "width": [80, 80], "height": [40, 40]})


def test_region_targets_use_only_region_group_and_count_objects():
    missing = pd.DataFrame(
        {
            "image_id": ["a", "a", "a", "b"],
            "center_x": [5.0, 5.0, 75.0, 30.0],
            "center_y": [5.0, 6.0, 35.0, 20.0],
            "is_region_estimator_target": [True, True, True, False],
        }
    )
    heatmaps, counts = region_estimator.region_targets(_images(), missing, GRID)
    assert counts.tolist() == [3.0, 0.0]  # two objects in one cell still count twice
    assert heatmaps[0].sum() == 2 and heatmaps[0, 0, 0] and heatmaps[0, 3, 7]
    assert not heatmaps[1].any()  # group-C object is not a B2 target


def test_box_channels_mark_cells_from_predictions_only():
    prelabels = pd.DataFrame(
        {
            "image_id": ["a"],
            "x1": [0.0],
            "y1": [0.0],
            "x2": [20.0],
            "y2": [10.0],
            "confidence": [0.9],
        }
    )
    candidates = pd.DataFrame(columns=["image_id", "x1", "y1", "x2", "y2", "confidence"])
    channels = region_estimator.box_channels(_images(), prelabels, candidates, GRID)
    assert channels.shape == (2, 4, *GRID)
    assert channels[0, 0, 0, :2].all() and channels[0, 0].sum() == 2
    assert np.isclose(float(channels[0, 1, 0, 0]), 0.9, atol=1e-3)
    assert not channels[0, 2:].any() and not channels[1].any()


@pytest.mark.parametrize(
    ("variant", "expected"),
    [("full", 3 + 4 + 2), ("without_dinov3", 4 + 2), ("dinov3_only", 3 + 2)],
)
def test_assemble_inputs_channel_layout(variant, expected):
    maps = np.random.default_rng(0).normal(size=(2, *GRID, 3)).astype(np.float16)
    boxes = np.ones((2, 4, *GRID), np.float16)
    inputs = region_estimator.assemble_inputs(
        None if variant == "without_dinov3" else maps, boxes, GRID, variant
    )
    assert inputs.shape == (2, expected, *GRID)
    assert region_estimator.channel_count(variant, 3) == expected
    if variant != "without_dinov3":
        assert np.allclose(inputs[:, 0], maps[..., 0].astype(np.float32))


def test_top_cell_hits_matches_bruteforce_ranking():
    generator = np.random.default_rng(1)
    probabilities = generator.random((2, *GRID)).astype(np.float32)
    targets = pd.DataFrame(
        {"image_id": ["a", "a", "b"], "center_x": [3.0, 77.0, 41.0], "center_y": [2.0, 39.0, 21.0]}
    )
    for budget in (0.05, 0.25, 0.5):
        hits = region_estimator.top_cell_hits(probabilities, _images(), targets, budget)
        take = int(np.ceil(budget * 32))
        expected = []
        for target in targets.itertuples():
            image = 0 if target.image_id == "a" else 1
            cell = int(target.center_y // 10) * 8 + int(target.center_x // 10)
            top = np.argsort(-probabilities[image].ravel(), kind="stable")[:take]
            expected.append(cell in top)
        assert hits.tolist() == expected


def test_cell_items_are_cell_boxes_in_image_pixels():
    probabilities = np.zeros((2, *GRID), np.float32)
    probabilities[0, 1, 2] = 0.8
    items = region_estimator.cell_items(probabilities, _images(), keep_top=1)
    first = items.iloc[0]
    assert (first.x1, first.y1, first.x2, first.y2) == (20.0, 10.0, 30.0, 20.0)
    assert first.score == pytest.approx(0.8)
    assert len(items) == 2


def test_hierarchical_head_events_are_consistent():
    pytest.importorskip("lightgbm")
    generator = np.random.default_rng(3)
    count = 600
    rows = pd.DataFrame({"feature": generator.normal(size=count), "other": generator.random(count)})
    rows["needs_delete"] = rows["feature"] > 0.8
    rows["is_matched"] = ~rows["needs_delete"]
    rows["is_duplicate"] = rows["needs_delete"] & (rows["other"] > 0.5)
    rows["needs_resize"] = rows["is_matched"] & (rows["other"] > 0.7)
    rows["severe_localization"] = rows["is_matched"] & (rows["other"] > 0.9)
    rows["needs_relabel"] = rows["is_matched"] & (rows["other"] < 0.1)
    rows["iou"] = np.where(rows["is_matched"], 1 - rows["other"] * 0.5, 0.0)
    head = object_heads.ObjectErrorHead.fit(rows, ["feature", "other"], seed=0)
    scores = head.predict(rows)
    assert (scores["duplicate"] <= scores["delete"] + 1e-12).all()
    keep = 1 - scores["delete"]
    assert np.allclose(scores["relabel"], keep * scores["p_relabel_given_keep"])
    assert (scores["severe_resize_iou_below_050"] <= keep + 1e-12).all()
    for column in object_heads.PRIMARY_EVENTS:
        assert scores[column].between(0, 1).all()


def test_expected_calibration_error_perfect_and_biased():
    labels = np.array([0, 1] * 50)
    assert object_heads.expected_calibration_error(labels, np.full(100, 0.5))["ece"] == 0.0
    biased = object_heads.expected_calibration_error(labels, np.full(100, 0.9))
    assert biased["ece"] == pytest.approx(0.4, abs=1e-6)
    assert biased["reliability"][0]["count"] == 100


def test_align_embeddings_follows_row_order_and_rejects_missing():
    index = pd.DataFrame(
        {
            "image_id": ["a", "a", "a"],
            "pred_id": [0, 1, 0],
            "kind": ["prelabel", "prelabel", "candidate"],
        }
    )
    inside = np.arange(6, dtype=np.float32).reshape(3, 2)
    rows = pd.DataFrame({"image_id": ["a", "a"], "pred_id": [1, 0]})
    aligned, _ = object_heads.align_embeddings(rows, index, inside, inside, "prelabel")
    assert aligned.tolist() == [[2, 3], [0, 1]]
    with pytest.raises(ValueError):
        object_heads.align_embeddings(
            pd.DataFrame({"image_id": ["a"], "pred_id": [5]}), index, inside, inside, "prelabel"
        )


def test_feature_store_reads_maps_across_parts(tmp_path):
    for part, ids in (("part_1of1_0000", ["a", "b"]), ("part_1of1_0001", ["c"])):
        maps = np.stack([np.full((*GRID, 2), ord(i), np.float16) for i in ids])
        np.save(tmp_path / f"{part}.maps.npy", maps)
        np.savez(
            tmp_path / f"{part}.boxes.npz",
            image_id=np.array(ids),
            pred_id=np.zeros(len(ids), int),
            kind=np.array(["prelabel"] * len(ids)),
            inside=np.ones((len(ids), 3), np.float16),
            ring=np.ones((len(ids), 3), np.float16),
        )
        pd.DataFrame({"image_id": ids, "split": "estimator_train"}).to_csv(
            tmp_path / f"{part}.images.csv", index=False
        )
    store = FeatureStore.open(tmp_path)
    maps = store.maps(["c", "a"])
    assert maps[:, 0, 0, 0].tolist() == [ord("c"), ord("a")]
    index, inside, _ = store.box_embeddings("estimator_train")
    assert sorted(index["image_id"]) == ["a", "b", "c"] and inside.shape == (3, 3)


@pytest.mark.slow
def test_region_network_shapes():
    torch = pytest.importorskip("torch")
    network = region_estimator.build_network(9, width=8, dilations=[1, 2])
    logits, log_rate = network(torch.zeros(2, 9, *GRID))
    assert logits.shape == (2, *GRID) and log_rate.shape == (2,)
