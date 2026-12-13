"""Batch-first product layer: CVAT group tasks, batch store, declared case rules (no data)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from alce.annotation.v5_cvat import V5CvatSettings, contains_alce_metadata, strip_alce_metadata
from alce.annotation.v5_cvat_batch import (
    batch_key,
    compare_group,
    create_group_task,
    frame_shapes,
    option_text,
    plan_batch_tasks,
)
from alce.data.schema import BDD_CLASSES
from alce.service.v5_batches import (
    BatchStore,
    demo_sample,
    mispredicted_cases,
    representative_cases,
)

TARGET = "0.05"
PROTOCOL_VERSION = "v5-qc-protocol-1"


@pytest.fixture
def settings() -> V5CvatSettings:
    return V5CvatSettings.from_configuration()


def _option(family: str, search: float, check: float, regions: int) -> dict:
    return {
        "family": family,
        "search_seconds": search,
        "box_check_seconds": check,
        "regions_checked": regions,
        "seconds_per_region": 3.0 if regions else 0.0,
    }


def _payload(image_id: str, decision: str, option: dict, region_keys: list[int]) -> dict:
    box = {
        "pred_id": 0,
        "class_name": "car",
        "xyxy": [10.0, 10.0, 50.0, 40.0],
        "p_delete": 0.1,
        "p_resize_given_keep": 0.5,
        "p_relabel_given_keep": 0.0,
    }
    regions = [
        {
            "region_key": key,
            "xyxy": [100.0 + 50 * key, 100.0, 140.0 + 50 * key, 140.0],
            "expected_objects": 1.0 / (rank + 1),
        }
        for rank, key in enumerate([4, 2, 7])
    ]
    return {
        "image_id": image_id,
        "image": {"width": 1280, "height": 720},
        "boxes": [box],
        "missing": {"regions": regions, "candidates": []},
        "quality_constrained": {
            "targets": [
                {
                    "target_weighted_error_rate": 0.05,
                    "decision": decision,
                    "option": option,
                    "region_keys_to_check": region_keys,
                    "predicted_workload": 123.4,
                    "predicted_weighted_error_rate": 0.0412,
                }
            ]
        },
    }


def _batch() -> list[dict]:
    return [
        _payload("img-a", "correction", _option("region_guided_review", 45, 4, 2), [4, 2]),
        _payload("img-b", "manual_annotation", _option("manual", 90, 0, 0), []),
        _payload("img-c", "correction", _option("uniform_review", 30, 2, 0), []),
        _payload("img-d", "quick_review", _option("uniform_review", 8, 1, 0), []),
    ]


def _plans(settings):
    suffixes = {p["image_id"]: ".jpg" for p in _batch()}
    return plan_batch_tasks(_batch(), suffixes, TARGET, settings, PROTOCOL_VERSION)


def test_group_tasks_follow_the_decision_and_keep_each_image_configuration(settings) -> None:
    plans = _plans(settings)
    assert [p.decision for p in plans] == ["quick_review", "correction", "manual_annotation"]
    correction = plans[1]
    assert [f.image_id for f in correction.frames] == ["img-a", "img-c"]
    guided, uniform = correction.frames
    # exactly the regions the chosen option checks, in the method's order
    assert [r["key"] for r in guided.regions] == [4, 2]
    assert uniform.regions == []
    assert "45 s" in guided.guidance["alce_option"] and "2 vùng" in guided.guidance["alce_option"]
    assert guided.guidance["alce_option"] != uniform.guidance["alce_option"]
    assert set(guided.guidance) == set(settings.guidance_attributes)
    manual = plans[2].frames[0]
    assert manual.boxes == [] and manual.regions == []
    assert manual.guidance["alce_decision"] == "manual_annotation"
    # the task name is stable for the same set of images, whatever the order
    again = plan_batch_tasks(
        list(reversed(_batch())),
        {p["image_id"]: ".jpg" for p in _batch()},
        TARGET,
        settings,
        PROTOCOL_VERSION,
    )
    assert [p.name for p in again] == [p.name for p in plans]
    assert batch_key(["b", "a"]) == batch_key(["a", "b"])
    assert TARGET in plans[0].name and PROTOCOL_VERSION in plans[0].name


def test_option_text_is_plain_language() -> None:
    assert option_text(_option("manual", 90, 0, 0)).startswith("Gán từ đầu")
    assert "vùng" not in option_text(_option("uniform_review", 30, 2, 0))


def _export(plan, settings, drop_tag: bool = False) -> str:
    images = []
    for position, frame in enumerate(plan.frames):
        boxes = ""
        for shape in frame_shapes(frame, settings):
            x1, y1, x2, y2 = shape["points"]
            attributes = "".join(
                f'<attribute name="{k}">{v}</attribute>' for k, v in shape["attributes"].items()
            )
            boxes += (
                f'<box label="{shape["label"]}" xtl="{x1}" ytl="{y1}" xbr="{x2}" ybr="{y2}">'
                f"{attributes}</box>"
            )
        if not (drop_tag and position == 0):
            attributes = "".join(
                f'<attribute name="{k}">{v}</attribute>' for k, v in frame.guidance.items()
            )
            boxes += f'<tag label="{settings.guidance_label}">{attributes}</tag>'
        images.append(f'<image id="{position}" name="{frame.file_name}">{boxes}</image>')
    labels = (
        f"<label><name>{settings.guidance_label}</name><attributes><attribute>"
        f"<name>{settings.guidance_attributes[0]}</name></attribute></attributes></label>"
    )
    return (
        f"<annotations><meta><task><labels>{labels}</labels></task></meta>"
        f"{''.join(images)}</annotations>"
    )


def test_round_trip_check_and_final_export_of_a_group_task(settings) -> None:
    correction = _plans(settings)[1]
    raw = _export(correction, settings)
    assert compare_group(correction, raw, settings)["passed"]
    assert not compare_group(correction, _export(correction, settings, True), settings)["passed"]
    assert contains_alce_metadata(raw, settings)
    final = strip_alce_metadata(raw, settings)
    assert not contains_alce_metadata(final, settings)
    assert "<tag" not in final and settings.region_label not in final
    assert final.count('label="car"') == 2  # the pre-labels of both frames stay


class FakeTask:
    def __init__(self, task_id: int, name: str, project_id: int) -> None:
        self.id, self.name, self.size, self.project_id = task_id, name, 0, project_id
        self.shapes, self.tags, self.frame_names = [], [], []

    def upload_data(self, paths, resource_type, params) -> None:
        self.frame_names = sorted(Path(p).name for p in paths)  # CVAT sorts by name
        self.size = len(paths)

    def get_meta(self):
        return SimpleNamespace(frames=[SimpleNamespace(name=n) for n in self.frame_names])

    def get_annotations(self):
        return SimpleNamespace(shapes=self.shapes, tags=self.tags, tracks=[])

    def update_annotations(self, request) -> None:
        self.shapes += list(request.shapes)
        self.tags += list(request.tags)

    def get_labels(self):
        return LABELS


def _label(index: int, name: str, attributes) -> SimpleNamespace:
    return SimpleNamespace(
        id=index,
        name=name,
        attributes=[SimpleNamespace(id=index * 10 + k, name=a) for k, a in enumerate(attributes)],
    )


LABELS: list = []


def test_group_task_creation_is_idempotent_and_maps_frames_by_name(settings, tmp_path) -> None:
    pytest.importorskip("cvat_sdk")
    LABELS[:] = [
        _label(i + 1, n, [settings.box_flag_attribute, settings.error_probability_attribute])
        for i, n in enumerate(BDD_CLASSES)
    ] + [
        _label(
            90,
            settings.region_label,
            [settings.region_source_attribute, settings.expected_objects_attribute],
        ),
        _label(91, settings.guidance_label, settings.guidance_attributes),
    ]
    project = SimpleNamespace(id=6, name=settings.sandbox_project_name, tasks=[])
    project.get_labels = lambda: LABELS
    project.get_tasks = lambda: project.tasks

    def create(spec):
        task = FakeTask(100 + len(project.tasks), spec.name, spec.project_id)
        project.tasks.append(task)
        return task

    client = SimpleNamespace(
        projects=SimpleNamespace(list=lambda: [project]),
        tasks=SimpleNamespace(
            create=create, retrieve=lambda i: next(t for t in project.tasks if t.id == i)
        ),
        api_map=SimpleNamespace(host="http://localhost:8080"),
    )
    from alce.annotation.v5_cvat import SandboxCvat

    sandbox = SandboxCvat(client, settings)
    correction = _plans(settings)[1]
    paths = {}
    for frame in correction.frames:
        paths[frame.image_id] = tmp_path / f"{frame.image_id}-image.jpg"
        paths[frame.image_id].write_bytes(b"x")
    first = create_group_task(sandbox, correction, paths)
    second = create_group_task(sandbox, correction, paths)
    assert first["created"] and first["frames"] == 2 and first["guidance_tags_imported"] == 2
    assert first["shapes_imported"] == 1 + 2 + 1  # img-a: box + 2 regions; img-c: box
    assert not second["created"] and second["shapes_imported"] == 0 and len(project.tasks) == 1
    task = project.tasks[0]
    frames = {t.frame for t in task.tags}
    assert frames == {0, 1}
    region_frames = {s.frame for s in task.shapes if s.label_id == 90}
    assert region_frames == {task.frame_names.index("img-a.jpg")}
    project.name = "my-real-project"
    with pytest.raises(PermissionError):
        create_group_task(sandbox, correction, paths)


def test_batch_store_and_declared_demo_sample(tmp_path) -> None:
    store = BatchStore(tmp_path)
    batch = store.create("Lô thử", ["a", "b"], "upload")
    assert store.get(batch.batch_id).image_ids == ["a", "b"]
    assert [b.batch_id for b in store.all()] == [batch.batch_id]
    with pytest.raises(ValueError):
        store.create("x", ["a", "a"], "upload")
    with pytest.raises(KeyError):
        store.get("../etc")
    ids = [f"id-{n:03d}" for n in range(50)]
    assert demo_sample(ids, 10, 42) == demo_sample(list(reversed(ids)), 10, 42)
    assert len(demo_sample(ids, 10, 42)) == 10


def _qc_frame() -> pd.DataFrame:
    prefix = "qc__0.05__"
    count = 12
    frame = pd.DataFrame(index=pd.Index([f"i{n:02d}" for n in range(count)], name="image_id"))
    frame[prefix + "decision"] = ["correction"] * 8 + ["manual_annotation"] * 4
    frame[prefix + "predicted_workload"] = np.arange(count, dtype=float) * 10
    frame[prefix + "predicted_weighted_error_rate"] = 0.05
    frame["realized_weighted_objects"] = 10.0
    frame[prefix + "realized_weighted_residual"] = [0.5] * 11 + [4.0]
    frame[prefix + "realized_workload"] = 100.0 + np.arange(count)
    frame[prefix + "oracle_option"] = [0] * 6 + [1] * 6
    return frame


def test_declared_case_rules() -> None:
    settings = {
        "cases": {
            "representative": {"target": "0.05", "predicted_workload_quantiles": [0.5, 0.9]},
            "mispredicted": {"target": "0.05", "count": 4},
        }
    }
    frame = _qc_frame()
    cases = representative_cases(frame, settings)
    assert {c["decision"] for c in cases} == {"correction", "manual_annotation"}
    assert len(cases) == 4
    menu = pd.DataFrame({"decision": ["correction", "manual_annotation"]})
    wrong = mispredicted_cases(frame, menu, settings)
    assert wrong[0]["image_id"] == "i11"  # realized 40% vs predicted 5%
    assert len(wrong) == 4
    assert all(c["decision"] != c["oracle_decision"] for c in wrong if "oracle" in c["rule"])
