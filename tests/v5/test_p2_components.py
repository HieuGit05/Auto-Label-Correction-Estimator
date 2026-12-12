"""P2 components: GT-free box features, patch pooling, area-budget recall, pilot selection."""

import numpy as np
import pandas as pd
import pytest

from alce.object_errors.baselines import (
    GroupBootstrap,
    area_budget_recall,
    paired_difference,
)
from alce.object_errors.box_features import PREDICTION_COLUMNS, image_box_features
from alce.object_errors.candidate_preprocessing import CandidateFilterParameters
from alce.object_errors.patch_features import (
    box_embeddings,
    cell_centers_hit,
    coverage_maps,
)
from alce.object_errors.pilot_selection import (
    PILOT_TRAIN,
    PILOT_VALIDATION,
    select_pilot_images,
)
from alce.object_errors.resolution_pilot import top_area_hits

CAR, TRUCK = 2, 3


def predictions():
    rows = [
        # pred_id, box, class, confidence
        (0, (0, 0, 100, 100), CAR, 0.9),
        (1, (5, 0, 105, 100), TRUCK, 0.4),  # same object, other class -> disagreement
        (2, (500, 300, 520, 320), CAR, 0.6),
        (3, (2, 0, 102, 100), CAR, 0.1),  # candidate overlapping a pre-label -> dropped
        (4, (800, 400, 830, 430), CAR, 0.2),  # kept candidate
    ]
    return pd.DataFrame(
        [
            {
                "image_id": "a",
                "pred_id": p,
                "x1": b[0],
                "y1": b[1],
                "x2": b[2],
                "y2": b[3],
                "class_id": c,
                "confidence": s,
            }
            for p, b, c, s in rows
        ]
    )


def test_box_features_read_predictions_only():
    frame = predictions()
    parameters = CandidateFilterParameters()
    prelabels, candidates = image_box_features(frame, 1280, 720, 0.25, parameters)
    # extra (GT-like) columns are ignored: identical output
    poisoned = frame.assign(gt_class_id=9, needs_delete=True, iou=0.1)
    again, again_candidates = image_box_features(poisoned, 1280, 720, 0.25, parameters)
    pd.testing.assert_frame_equal(prelabels, again)
    pd.testing.assert_frame_equal(candidates, again_candidates)
    # missing prediction column -> error, no silent fallback
    with pytest.raises(KeyError):
        image_box_features(frame.drop(columns=["confidence"]), 1280, 720, 0.25, parameters)
    assert set(PREDICTION_COLUMNS) <= set(frame.columns)


def test_box_features_values():
    prelabels, candidates = image_box_features(
        predictions(), 1280, 720, 0.25, CandidateFilterParameters()
    )
    first = prelabels.set_index("pred_id").loc[0]
    assert first["prelabel_maximum_iou_other_class"] == pytest.approx(95 * 100 / (105 * 100))
    assert first["prelabel_same_object_other_class_maximum_confidence"] == pytest.approx(0.4)
    assert first["candidate_same_object_count"] == 1
    assert first["touches_border"] == 1.0
    assert candidates["pred_id"].tolist() == [4]  # pred 3 overlaps a pre-label
    assert candidates.iloc[0]["prelabel_maximum_iou"] == 0.0


def test_box_embeddings_inside_and_ring():
    patches = np.arange(4 * 4 * 2, dtype=np.float32).reshape(4, 4, 2)
    # image 64 x 64, 16 px cells; box covers cells rows 1-2, columns 1-2
    inside, ring = box_embeddings(patches, np.array([[16, 16, 48, 48]]), 64, 64)
    assert inside[0] == pytest.approx(patches[1:3, 1:3].mean(axis=(0, 1)))
    mask = np.ones((4, 4), bool)
    mask[1:3, 1:3] = False
    assert ring[0] == pytest.approx(patches[mask].mean(axis=0))
    # a box covering everything has no ring: ring repeats inside
    inside, ring = box_embeddings(patches, np.array([[0, 0, 64, 64]]), 64, 64)
    assert ring[0] == pytest.approx(inside[0])


def test_coverage_and_cell_centres():
    covered, best = coverage_maps(
        np.array([[0, 0, 16, 16], [0, 0, 32, 16]]), [0.3, 0.7], 64, 64, 4, 4
    )
    assert covered[0, :2].all() and not covered[1].any()
    assert best[0, 0] == pytest.approx(0.7)
    row, column = cell_centers_hit(np.array([[63.9, 0.0], [20, 40]]), 64, 64, 4, 4)
    assert row.tolist() == [0, 2] and column.tolist() == [3, 1]


def test_top_area_hits_selects_best_cells():
    scored = pd.DataFrame({"image_id": "a", "cell": np.arange(16), "score": np.linspace(0, 1, 16)})
    images = pd.DataFrame({"image_id": ["a"], "width": [64], "height": [64]})
    missing = pd.DataFrame(
        {"image_id": ["a", "a"], "center_x": [56.0, 8.0], "center_y": [56.0, 8.0]}
    )
    # budget 1/8 of 16 cells -> 2 best cells (15, 14); centre (56, 56) is cell 15
    hits = top_area_hits(scored, missing, images, (4, 4), 0.125)
    assert hits.tolist() == [True, False]


def test_area_budget_recall_respects_budget():
    items = pd.DataFrame(
        {
            "image_id": ["a", "a"],
            "x1": [0, 400],
            "y1": [0, 0],
            "x2": [80, 1280],
            "y2": [80, 720],
            "score": [0.9, 0.8],
        }
    )
    missing = pd.DataFrame(
        {"image_id": ["a", "a"], "center_x": [40.0, 600.0], "center_y": [40.0, 300.0]}
    )
    sizes = pd.DataFrame({"image_id": ["a"], "width": [1280], "height": [720]})
    # the second box covers ~70% of the image: over a 10% budget, so it is not inspected
    hits = area_budget_recall(items, missing, sizes, 0.10)["hit"].tolist()
    assert hits == [True, False]


def test_paired_bootstrap_identical_scores_give_zero():
    bootstrap = GroupBootstrap(np.repeat(np.arange(20), 3), resamples=50, seed=0)
    values = np.random.default_rng(0).random(60)
    result = paired_difference(
        bootstrap, lambda i: float(values[i].mean()), lambda i: float(values[i].mean()), 60
    )
    assert result["difference"] == 0 and result["ci95"] == [0.0, 0.0]


def test_pilot_selection_uses_estimator_splits_only():
    manifest = pd.DataFrame(
        {
            "image_id": [f"i{index:03d}" for index in range(60)],
            "split": ["estimator_train"] * 20 + ["estimator_val"] * 20 + ["final_test"] * 20,
        }
    )
    first = select_pilot_images(manifest, 10, 5, seed=1)
    second = select_pilot_images(manifest, 10, 5, seed=1)
    pd.testing.assert_frame_equal(first, second)
    assert set(first["split"]) == {"estimator_train", "estimator_val"}
    assert (first["pilot_part"] == PILOT_TRAIN).sum() == 10
    assert (first["pilot_part"] == PILOT_VALIDATION).sum() == 5
    with pytest.raises(ValueError):
        select_pilot_images(manifest, 30, 5, seed=1)
