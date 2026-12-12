"""Split-level error supervision, sealed splits, GT-free baselines and the P0 audit."""

import inspect

import pandas as pd
import pytest

from alce.object_errors import candidate_preprocessing
from alce.object_errors.audit import audit_manifest
from alce.object_errors.diagnostics import require_diagnostic_split
from alce.object_errors.object_targets import ErrorSupervisionParameters
from alce.object_errors.supervision_dataset import (
    TABLE_NAMES,
    build_split_error_supervision,
    parameters_hash,
    read_split_tables,
    split_is_built,
    write_split_tables,
)
from alce.object_errors.workflow_cost import WorkflowParameters, confidence_flags

PARAMETERS = ErrorSupervisionParameters()


def split_inputs():
    manifest = pd.DataFrame(
        {
            "image_id": ["a", "b"],
            "split": "estimator_val",
            "group_id": ["a", "b"],
            "time_of_day": ["daytime", "night"],
            "weather": "clear",
            "scene": "highway",
        }
    )
    predictions = pd.DataFrame(
        {
            "image_id": ["a", "a", "a"],
            "pred_id": [0, 1, 2],
            "x1": [0.0, 200.0, 400.0],
            "y1": [0.0, 0.0, 0.0],
            "x2": [100.0, 260.0, 450.0],
            "y2": [100.0, 60.0, 50.0],
            "class_id": [2, 2, 0],
            "confidence": [0.9, 0.4, 0.1],
            "is_prelabel": [True, True, False],
            "detector_version": "test",
        }
    )
    ground_truth = pd.DataFrame(
        {
            "image_id": ["a", "a", "b"],
            "box_index": [0, 1, 0],
            "x1": [0.0, 400.0, 10.0],
            "y1": [0.0, 0.0, 10.0],
            "x2": [100.0, 450.0, 60.0],
            "y2": [100.0, 50.0, 60.0],
            "class_id": [2, 0, 2],
            "occluded": False,
            "truncated": False,
        }
    )
    return manifest, predictions, ground_truth


def test_split_tables_cover_every_image(tmp_path):
    manifest, predictions, ground_truth = split_inputs()
    tables, violations = build_split_error_supervision(
        manifest, predictions, ground_truth, PARAMETERS
    )
    assert violations == []
    summary = tables["image_summary"].set_index("image_id")
    assert list(summary.index) == ["a", "b"]
    # image a: pred 0 correct, pred 1 false box, GT 1 missed but found by candidate 2
    assert summary.at["a", "delete_count"] == 1
    assert summary.at["a", "missing_candidate_count"] == 1
    # image b has no prediction at all: its GT object is missed without candidate
    assert summary.at["b", "add_count"] == 1
    assert summary.at["b", "missing_no_candidate_count"] == 1
    assert str(tables["missing_objects"]["assigned_candidate_pred_id"].dtype) == "Int64"

    configuration_hash = parameters_hash(PARAMETERS)
    write_split_tables(tables, tmp_path, {"parameters_hash": configuration_hash})
    assert split_is_built(tmp_path, configuration_hash)
    assert not split_is_built(tmp_path, "other")
    restored = read_split_tables(tmp_path)
    assert set(restored) == set(TABLE_NAMES)
    assert len(restored["prelabel_errors"]) == 2


def test_diagnostics_refuse_sealed_splits():
    require_diagnostic_split("estimator_train")
    for sealed in ("calibration", "final_test"):
        with pytest.raises(ValueError):
            require_diagnostic_split(sealed)


def test_candidate_filter_takes_no_ground_truth():
    parameters = inspect.signature(candidate_preprocessing.filter_candidates).parameters
    assert not any("truth" in name for name in parameters)
    source = inspect.getsource(candidate_preprocessing)
    assert "ground_truth" not in source


def test_confidence_flags_read_only_prediction_columns():
    prelabels = pd.DataFrame({"image_id": ["a", "a"], "pred_id": [0, 1], "confidence": [0.9, 0.3]})
    candidates = pd.DataFrame(
        {"image_id": ["a"], "pred_id": [2], "confidence": [0.2], "is_kept": [True]}
    )
    flags = confidence_flags(prelabels, candidates, 0.5, 0.15, WorkflowParameters())
    assert sorted(zip(flags["item_kind"], flags["item_key"], strict=True)) == [
        ("candidate", 2),
        ("prelabel", 1),
    ]


def test_audit_reports_a_group_crossing_splits():
    manifest = pd.DataFrame(
        {
            "image_id": ["g-1", "g-2", "h-1"],
            "split": ["estimator_train", "estimator_val", "detector_train"],
            "group_id": ["g", "g", "h"],
            "sha256": ["x", "y", "z"],
        }
    )
    report = audit_manifest(manifest, expected_split_sha256=None)
    assert report["split_integrity"].startswith("FAILED")
    assert report["groups_spanning_several_splits_including_excluded"] == {
        "g": ["estimator_train", "estimator_val"]
    }
