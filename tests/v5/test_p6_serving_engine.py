"""P6.1: shared serving engine, empty-image scoring, severity priors, parity helpers, manifest."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alce.configuration import load_configuration, resolve_path
from alce.object_errors import inference_engine, serving_artifacts
from alce.object_errors.corruption_experiment import RAW_PRELABEL_COLUMNS, locked_prelabel_scores
from alce.object_errors.inference_engine import (
    decision_reason,
    level_of,
    suggested_box_action,
)
from alce.object_errors.serving_artifacts import (
    frame_differences,
    keyed_differences,
    matched_detections,
    parity_sample,
)
from alce.object_errors.severity import SeverityPriors


def test_engine_reads_no_ground_truth() -> None:
    source = inspect.getsource(inference_engine)
    for name in (
        "_read_ground_truth",
        "load_supervision_tables",
        "ground_truth_entries",
        "make_context",
    ):
        assert name not in source


def test_empty_prelabels_give_empty_raw_scores_without_calling_the_head() -> None:
    class FailingHead:
        def predict(self, rows):
            raise AssertionError("head A must not run on an empty frame")

    features = pd.DataFrame({"image_id": pd.Series(dtype=object), "pred_id": pd.Series(dtype=int)})
    scores = locked_prelabel_scores(features, {"selected_heads": {}}, FailingHead())
    assert scores.empty
    assert {f"raw_{c}" for c in RAW_PRELABEL_COLUMNS} <= set(scores.columns)


def test_severity_priors_round_trip() -> None:
    priors = SeverityPriors(
        weight_by_class_size={(0, "small"): 1.5, (2, "large"): 0.7},
        default_weight=0.68,
        region_target_weight=0.66,
        same_group_share_by_class={2: 0.79},
        default_same_group_share=0.78,
    )
    restored = SeverityPriors.from_dict(json.loads(json.dumps(priors.to_dict())))
    assert restored == priors


def test_locked_severity_priors_file_loads() -> None:
    path = resolve_path("models") / "v5" / "final" / "severity_priors.json"
    if not path.is_file():
        pytest.skip("locked severity priors not available")
    values = json.loads(path.read_text(encoding="utf-8"))
    assert json.loads(json.dumps(SeverityPriors.from_dict(values).to_dict())) == values


def test_levels_use_both_cut_point_sets() -> None:
    scores = np.array([0.0, 0.19, 0.2, 0.59, 0.6, 1.0])
    original = level_of(scores, {"medium_from": 0.2, "high_from": 0.6})
    assert original.tolist() == ["low", "low", "medium", "medium", "high", "high"]
    tuned = level_of(scores, {"medium_from": 0.2821, "high_from": 0.5882})
    assert tuned.tolist() == ["low", "low", "low", "high", "high", "high"]


def _box(**values) -> pd.Series:
    base = {
        "duplicate_rule_flag": False,
        "p_delete": 0.1,
        "p_resize_given_keep": 0.1,
        "p_relabel_given_keep": 0.1,
    }
    return pd.Series({**base, **values})


def test_suggested_box_action() -> None:
    assert suggested_box_action(_box()) == "keep"
    assert suggested_box_action(_box(duplicate_rule_flag=True)) == "delete_duplicate"
    assert suggested_box_action(_box(p_delete=0.8)) == "check_delete"
    # conditional on keep: (1 - 0.45) x 0.9 < 0.5 -> keep; 0.9 x 0.9 -> resize
    assert suggested_box_action(_box(p_delete=0.45, p_resize_given_keep=0.9)) == "keep"
    assert suggested_box_action(_box(p_resize_given_keep=0.9)) == "check_resize"
    assert suggested_box_action(_box(p_relabel_given_keep=0.95)) == "check_relabel"


def test_decision_reason_names_the_runner_up() -> None:
    row = pd.Series(
        {
            "predicted__quick_review__decision_objective": 30.0,
            "predicted__targeted_model__decision_objective": 25.0,
            "predicted__full_review__decision_objective": 40.0,
            "predicted__manual__decision_objective": 90.0,
            "expected_add": 1.2,
            "expected_prelabel_error_objects": 0.8,
            "prelabel_count": 7,
        }
    )
    reason = decision_reason(row, "targeted_model")
    assert reason["runner_up_workflow"] == "quick_review"
    assert reason["margin_to_runner_up"] == pytest.approx(5.0)


def test_frame_differences_flags_numeric_and_categorical_changes() -> None:
    index = pd.Index(["a", "b"], name="image_id")
    first = pd.DataFrame(
        {"predicted_correction_cost": [1.0, 2.0], "decision": ["quick_review", "correction"]},
        index=index,
    )
    same = frame_differences(first, first.copy(), 1e-6)
    assert same["passes"] and same["maximum_absolute_difference"] == 0.0
    changed = first.copy()
    changed.loc["b", "predicted_correction_cost"] = 2.5
    changed.loc["a", "decision"] = "manual_annotation"
    result = frame_differences(first, changed, 1e-6)
    assert not result["passes"]
    assert result["maximum_absolute_difference"] == pytest.approx(0.5)
    assert result["categorical_mismatches"]["decision"] == 1


def test_keyed_differences_reports_unmatched_rows() -> None:
    first = pd.DataFrame({"image_id": ["a", "a"], "pred_id": [0, 1], "p_delete": [0.1, 0.2]})
    second = pd.DataFrame({"image_id": ["a"], "pred_id": [0], "p_delete": [0.1]})
    result = keyed_differences(first, second, ["image_id", "pred_id"], ["p_delete"], 1e-6)
    assert result["rows_engine_only"] == 1 and not result["passes"]


def test_detections_are_matched_by_iou_not_by_order() -> None:
    first = pd.DataFrame(
        {"x1": [0.0, 100.0], "y1": [0.0, 0.0], "x2": [10.0, 110.0], "y2": [10, 10]}
    )
    second = first.iloc[::-1].reset_index(drop=True)
    pairs = matched_detections(first, second)
    assert sorted((a, b) for a, b, _ in pairs) == [(0, 1), (1, 0)]
    assert all(iou == pytest.approx(1.0) for _, _, iou in pairs)


def test_parity_sample_keeps_every_demo_case_and_is_seeded() -> None:
    per_image = pd.DataFrame({"image_id": [f"i{n}" for n in range(30)]})
    demo = {
        "groups": {
            "natural_good": {"success": [{"image_id": "i1"}], "failure": [{"image_id": "i2"}]}
        },
        "largest_route_regret": [{"image_id": "i2"}, {"image_id": "i3"}],
    }
    first = parity_sample(per_image, demo, 5, 42)
    assert first[:3] == ["i1", "i2", "i3"] and len(first) == 8
    assert first == parity_sample(per_image, demo, 5, 42)


def test_serving_manifest_detects_a_changed_file(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(serving_artifacts, "_root", lambda name: tmp_path)
    (tmp_path / "model.bin").write_bytes(b"locked")
    manifest = {
        "files": serving_artifacts.manifest_entries({"manifest_files": {"models": ["model.bin"]}})
    }
    assert serving_artifacts.verify_serving_manifest(manifest)["verified_files"] == 1
    (tmp_path / "model.bin").write_bytes(b"changed")
    with pytest.raises(RuntimeError):
        serving_artifacts.verify_serving_manifest(manifest)


def test_serving_configuration_lists_the_locked_heads() -> None:
    values = load_configuration("v5/serving")
    models = values["manifest_files"]["models"]
    assert "v5/final/final_protocol.json" in models
    assert any("region_head_without_dinov3" in path for path in models)
    assert values["parity"]["seed"] == 42


@pytest.mark.slow
def test_engine_answers_one_fixture_image_without_ground_truth() -> None:
    """End-to-end on a fixture image (needs the locked artifacts and ultralytics)."""
    pytest.importorskip("ultralytics")
    pytest.importorskip("torch")
    try:
        manifest = inference_engine.read_serving_manifest()
    except FileNotFoundError:
        pytest.skip("serving manifest not built")
    from PIL import Image

    from alce.detectors.infer import PredictionSettings, YoloDetector

    image = sorted((Path(__file__).parents[1] / "fixtures" / "bdd" / "images").glob("*.jpg"))[0]
    pipeline = inference_engine.LockedPipeline.from_artifacts("cpu", manifest["region_grid"])
    weights = resolve_path("models") / "detector" / "yolo26s_bdd" / "weights" / "best.pt"
    detector = YoloDetector(weights, PredictionSettings.from_configuration(), "cpu")
    predictions = detector([image], [image.stem])[0]
    with Image.open(image) as opened:
        width, height = opened.size
    sizes = pd.DataFrame({"image_id": [image.stem], "width": [width], "height": [height]})
    payload = inference_engine.image_payload(
        pipeline, pipeline.score(predictions, sizes), image.stem
    )
    assert payload["uses_ground_truth"] is False and payload["mode"] == "inference"
    assert payload["decision"]["decision"] in {"quick_review", "correction", "manual_annotation"}
    assert len(payload["workflows"]) == 4
    assert sum(w["is_recommended"] for w in payload["workflows"]) == 1
    assert payload["missing"]["heatmap"]["rows"] == manifest["region_grid"][0]
    assert 0.0 <= payload["effort"]["effort_score"] <= 1.0
    assert payload["costs"]["label"] == "simulated annotation cost estimate"
    json.dumps(payload)  # serializable
