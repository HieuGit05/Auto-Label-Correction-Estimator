"""P6.2: V5 API with fake pipeline / detector / P5 data (no models, no real GT files)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from alce.service.v5_api import P5Data, V5Service, create_v5_app, evaluation_block  # noqa: E402

DECISIONS = {
    "quick_review": "quick_review",
    "targeted_model": "correction",
    "targeted_oracle": "correction",
    "full_review": "correction",
    "manual": "manual_annotation",
}
WORKFLOWS = ("quick_review", "targeted_model", "full_review", "manual", "targeted_oracle")


def _per_image() -> pd.DataFrame:
    rows = []
    for number, (predicted, observed) in enumerate([(0.1, 0.1), (0.2, 0.9), (0.5, 0.5)]):
        row = {
            "image_id": f"img-{number}",
            "prelabel_count": 3,
            "decision": "quick_review",
            "correction_sub_mode": None,
            "route__cost_sensitive": "quick_review",
            "route__oracle": "targeted_oracle",
            "predicted_effort_score": predicted,
            "predicted_effort_level_original": "low",
            "predicted_correction_cost": 10.0,
            "observed_effort_score": observed,
            "observed_effort_level": "high",
            "observed_correction_ratio": observed,
            "realized__correction_cost": 20.0,
            "observed__prediction_quality_score": 0.7,
            "observed__ground_truth_count": 4.0,
        }
        for operation in ("add", "delete", "resize", "relabel", "duplicate"):
            row[f"observed__{operation}_count"] = 1.0
        row["observed__ground_truth_count"] = 4.0
        for workflow in WORKFLOWS:
            for quantity, value in (
                ("annotation_workload", 30.0),
                ("residual_errors", 1.0),
                ("residual_critical_errors", 0.0),
                ("decision_objective", 50.0 if workflow == "quick_review" else 40.0),
            ):
                row[f"realized__{workflow}__{quantity}"] = value
        rows.append(row)
    return pd.DataFrame(rows).set_index("image_id")


class FakeData(P5Data):
    def __init__(self, image_path: Path) -> None:
        super().__init__(image_path.parent)
        self.path = image_path
        self._values = {
            "per_image": _per_image(),
            "demo": {
                "rules": {"per_group_cases": 1},
                "groups": {"natural_good": {"success": [], "failure": []}},
            },
            "report": {"version": "v5-p5-final-evaluation-1"},
            "membership": pd.DataFrame(
                {
                    "image_id": ["img-0", "img-1", "img-2"],
                    "variant_id": "natural",
                    "group": ["sparse_good", "sparse_good", "natural_bad"],
                }
            ),
            "predictions": pd.DataFrame(
                {"image_id": ["img-0"], "pred_id": [0], "detector_version": ["fake"]}
            ),
            "evaluation_tables": {
                "prelabel_errors": pd.DataFrame(
                    {
                        "image_id": ["img-1", "img-1"],
                        "pred_id": [0, 1],
                        "needs_delete": [True, False],
                        "is_duplicate": [False, False],
                        "needs_resize": [False, True],
                        "needs_relabel": [False, False],
                        "is_matched": [False, True],
                        "iou": [np.nan, 0.6],
                        "gt_class_id": [np.nan, 2],
                    }
                ),
                "missing_objects": pd.DataFrame({"image_id": ["img-1"], "gt_box_index": [1]}),
                "ground_truth": pd.DataFrame(
                    {
                        "image_id": ["img-1", "img-1"],
                        "box_index": [0, 1],
                        "class_id": [2, 0],
                        "x1": [0.0, 5.0],
                        "y1": [0.0, 5.0],
                        "x2": [4.0, 9.0],
                        "y2": [4.0, 9.0],
                    }
                ),
            },
        }

    def image_size(self, image_id: str) -> tuple[int, int]:
        return (1280, 720)

    def image_path(self, image_id: str) -> Path:
        return self.path


class FakeDetector:
    detector_version = "fake-detector"

    def __call__(self, paths, image_ids):
        return [pd.DataFrame({"image_id": list(image_ids), "pred_id": [0]})]


class FakeService(V5Service):
    analyzed: list

    def analyze(self, predictions, image_id, size):
        self.analyzed.append(image_id)
        if predictions.columns.tolist() and "is_matched" in predictions.columns:
            raise AssertionError("inference must not see GT columns")
        return {
            "schema_version": "v5-serving-1",
            "mode": "inference",
            "image_id": image_id,
            "uses_ground_truth": False,
            "image": {"width": size[0], "height": size[1]},
        }


@pytest.fixture
def client(tmp_path: Path):
    image_path = tmp_path / "bdd.jpg"
    Image.new("RGB", (8, 8)).save(image_path)
    service = FakeService(
        pipeline=None,
        detector=FakeDetector(),
        data=FakeData(image_path),
        uploads=tmp_path / "uploads",
        health={"schema_version": "v5-serving-1"},
    )
    service.pipeline = type("Pipeline", (), {"decisions": DECISIONS})()
    service.analyzed = []
    with TestClient(create_v5_app(lambda: service)) as test_client:
        test_client.service = service
        yield test_client


def _jpeg() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 9), "white").save(buffer, format="JPEG")
    return buffer.getvalue()


def test_health(client) -> None:
    assert client.get("/v5/health").json()["status"] == "ok"


def test_evaluation_is_appended_after_an_unchanged_inference_answer(client) -> None:
    inference = client.get("/v5/images/img-1").json()
    evaluation = client.get("/v5/images/img-1?evaluation=true").json()
    assert inference["mode"] == "inference" and "evaluation" not in inference
    assert evaluation["mode"] == "evaluation"
    assert {k: v for k, v in evaluation.items() if k not in ("mode", "evaluation")} == {
        k: v for k, v in inference.items() if k != "mode"
    }
    block = evaluation["evaluation"]
    assert block["ground_truth_derived"] is True
    assert block["decision"]["oracle_decision"] == "correction"
    assert block["decision"]["regret"] == pytest.approx(10.0)
    assert [box["true_kind"] for box in block["boxes"]] == ["delete", "resize"]
    assert [box["missed_by_prelabels"] for box in block["ground_truth_boxes"]] == [False, True]
    assert client.service.analyzed == ["img-1"]  # second request served from the cache


def test_cached_inference_is_not_mutated_by_evaluation(client) -> None:
    client.get("/v5/images/img-1?evaluation=true")
    again = client.get("/v5/images/img-1").json()
    assert "evaluation" not in again and again["mode"] == "inference"


def test_unknown_and_invalid_images(client) -> None:
    assert client.get("/v5/images/missing").status_code == 404
    assert client.get("/v5/images/bad id!").status_code in (400, 404)


def test_upload_is_scored_persisted_and_has_no_evaluation(client) -> None:
    response = client.post("/v5/predict", files={"image": ("a.jpg", _jpeg(), "image/jpeg")})
    assert response.status_code == 200
    payload = response.json()
    upload_id = payload["image_id"]
    assert upload_id.startswith("upload-")
    assert payload["source"]["detector_run"] == "live"
    assert "input_note" not in payload or "1280" in payload["input_note"]
    assert client.get(f"/v5/images/{upload_id}").json()["image_id"] == upload_id
    assert client.get(f"/v5/images/{upload_id}?evaluation=true").status_code == 400
    assert client.get(f"/v5/images/{upload_id}/file").status_code == 200


def test_upload_validation(client) -> None:
    response = client.post("/v5/predict", files={"image": ("a.txt", b"not an image", "text/plain")})
    assert response.status_code == 400
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buffer, format="GIF")
    gif = client.post("/v5/predict", files={"image": ("a.gif", buffer.getvalue(), "image/gif")})
    assert gif.status_code == 415


def test_demo_cases_add_missing_groups_with_the_p5_rule(client) -> None:
    demo = client.get("/v5/demo-cases").json()
    assert demo["added_in_p6"]["groups"] == {"sparse_good": 2}
    sparse = demo["groups"]["sparse_good"]
    assert sparse["success"][0]["image_id"] == "img-0"  # |0.1 - 0.1| smallest
    assert sparse["failure"][0]["image_id"] == "img-1"  # |0.2 - 0.9| largest


def test_catalog_pages_and_filters(client) -> None:
    body = client.get("/v5/images?limit=2").json()
    assert body["total"] == 3 and len(body["items"]) == 2
    assert "observed_effort_score" not in body["items"][0]  # GT-free columns only
    assert client.get("/v5/images?decision=manual_annotation").json()["total"] == 0


def test_report_is_served_unchanged(client) -> None:
    assert client.get("/v5/report").json() == {"version": "v5-p5-final-evaluation-1"}


def test_evaluation_block_reads_no_prediction_fields(tmp_path: Path) -> None:
    data = FakeData(tmp_path / "x.jpg")
    block = evaluation_block(data, "img-1", DECISIONS)
    assert block["effort"]["effort_score"] == pytest.approx(0.9)
    assert json.dumps(block)
