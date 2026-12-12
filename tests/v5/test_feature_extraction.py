"""Sharding and GT-free box list of the V5 feature extraction (no torch needed)."""

import pandas as pd
import pytest

from alce.object_errors.box_features import prediction_boxes
from alce.object_errors.candidate_preprocessing import CandidateFilterParameters
from alce.object_errors.feature_extraction import shard_rows


def test_shards_partition_the_work_list():
    work = pd.DataFrame({"image_id": [f"i{index}" for index in range(10)]})
    pieces = [shard_rows(work, f"{index}/3") for index in (1, 2, 3)]
    assert pd.concat(pieces)["image_id"].tolist() == work["image_id"].tolist()
    assert [len(piece) for piece in pieces] == [3, 4, 3]
    with pytest.raises(ValueError):
        shard_rows(work, "4/3")


def test_prediction_boxes_keep_prelabels_and_filtered_candidates():
    predictions = pd.DataFrame(
        {
            "image_id": "a",
            "pred_id": [0, 1, 2],
            "x1": [0, 2, 500],
            "y1": [0, 0, 500],
            "x2": [100, 102, 540],
            "y2": [100, 100, 540],
            "class_id": 2,
            "confidence": [0.9, 0.1, 0.2],
            "gt_class_id": 5,  # ignored
        }
    )
    boxes = prediction_boxes(predictions, 0.25, CandidateFilterParameters())
    assert boxes[["pred_id", "kind"]].values.tolist() == [[0, "prelabel"], [2, "candidate"]]
    assert "gt_class_id" not in boxes.columns
