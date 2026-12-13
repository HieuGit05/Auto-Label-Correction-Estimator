"""P6.4: V5 CVAT task plans, sandbox schema, metadata stripping and idempotency (mock client)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from alce.annotation.formats import read_cvat_image_annotations
from alce.annotation.v5_cvat import (
    SandboxCvat,
    V5CvatSettings,
    contains_alce_metadata,
    plan_task,
    schema_changes,
    schema_is_ready,
    strip_alce_metadata,
    task_name,
    version_compatible,
)
from alce.data.schema import BDD_CLASSES


@pytest.fixture
def settings() -> V5CvatSettings:
    return V5CvatSettings.from_configuration()


def _payload(workflow: str) -> dict:
    decision = {
        "quick_review": ("quick_review", None),
        "targeted_model": ("correction", "targeted"),
        "full_review": ("correction", "full_review"),
        "manual": ("manual_annotation", None),
    }[workflow]
    box = {
        "pred_id": 0,
        "class_name": "car",
        "xyxy": [10.0, 10.0, 50.0, 40.0],
        "p_delete": 0.1,
        "p_resize_given_keep": 0.8,
        "p_relabel_given_keep": 0.0,
        "targeted_flag": True,
        "suggested_action": "check_resize",
    }
    quiet = {**box, "pred_id": 1, "targeted_flag": False, "suggested_action": "keep"}
    return {
        "image_id": "img-1",
        "image": {"width": 1280, "height": 720},
        "decision": {
            "internal_workflow": workflow,
            "decision": decision[0],
            "correction_sub_mode": decision[1],
        },
        "boxes": [box, quiet],
        "missing": {
            "regions": [
                {
                    "region_key": 0,
                    "xyxy": [0, 0, 64, 64],
                    "expected_objects": 0.4,
                    "targeted_flag": True,
                },
                {
                    "region_key": 1,
                    "xyxy": [100, 0, 164, 64],
                    "expected_objects": 0.1,
                    "targeted_flag": False,
                },
            ],
            "candidates": [
                {"pred_id": 7, "xyxy": [5, 5, 9, 9], "p_missing": 0.6, "targeted_flag": False}
            ],
        },
    }


def test_configured_project_is_the_simulated_sandbox(settings) -> None:
    assert settings.sandbox_project_name.endswith("SIMULATED")
    assert settings.region_label.startswith("alce_")
    assert all(name.startswith("alce_") for name in settings.metadata_attributes)


def test_task_content_follows_the_locked_workflow(settings) -> None:
    quick = plan_task(_payload("quick_review"), settings, "m", 0.5)
    assert len(quick.boxes) == 2 and not quick.regions
    assert {box["flag"] for box in quick.boxes} == {"none"}
    targeted = plan_task(_payload("targeted_model"), settings, "m", 0.5)
    assert [box["flag"] for box in targeted.boxes] == ["check_resize", "none"]
    assert [region["key"] for region in targeted.regions] == [0]  # targeted-flagged only
    full = plan_task(_payload("full_review"), settings, "m", 0.5)
    assert [box["flag"] for box in full.boxes] == ["check_resize", "none"]
    assert {(r["source"], r["key"]) for r in full.regions} == {
        ("missing_region", 0),
        ("missing_region", 1),
        ("missing_candidate", 7),
    }
    manual = plan_task(_payload("manual"), settings, "m", 0.5)
    assert manual.preview()["empty_task"] and manual.decision == "manual_annotation"


def test_task_name_is_stable_per_image_workflow_and_model(settings) -> None:
    first = task_name(settings, "b1/x y", "full_review", "24aafedd")
    assert first == task_name(settings, "b1/x y", "full_review", "24aafedd")
    assert "/" not in first and " " not in first
    with pytest.raises(ValueError):
        task_name(settings, "a", "accept", "m")


def test_schema_changes(settings) -> None:
    bare = {name: [] for name in BDD_CLASSES}
    changes = schema_changes(bare, settings)
    assert not schema_is_ready(changes) and changes["region_label_to_add"]
    assert len(changes["box_attributes_to_add"]) == len(BDD_CLASSES)
    ready = {
        name: [settings.box_flag_attribute, settings.error_probability_attribute]
        for name in BDD_CLASSES
    }
    ready[settings.region_label] = [
        settings.region_source_attribute,
        settings.expected_objects_attribute,
    ]
    # v5-qc batches add one image-level guidance tag label
    assert schema_changes(ready, settings)["guidance_label_to_add"]
    ready[settings.guidance_label] = list(settings.guidance_attributes[:-1])
    assert schema_changes(ready, settings)["guidance_attributes_to_add"] == [
        settings.guidance_attributes[-1]
    ]
    ready[settings.guidance_label] = list(settings.guidance_attributes)
    assert schema_is_ready(schema_changes(ready, settings))
    assert schema_changes({**ready, "dog": []}, settings)["unexpected_labels"] == ["dog"]


EXPORT = """<annotations><version>1.1</version><meta><project><labels>
<label><name>car</name><attributes><attribute><name>alce_flag</name></attribute>
<attribute><name>alce_error_probability</name></attribute></attributes></label>
<label><name>alce_check_region</name><attributes><attribute><name>alce_source</name></attribute>
</attributes></label></labels></project></meta>
<image id="0" name="img-1.jpg" width="1280" height="720">
<box label="car" xtl="10.00" ytl="10.00" xbr="50.00" ybr="40.00" occluded="0">
<attribute name="alce_flag">check_resize</attribute>
<attribute name="alce_error_probability">0.7200</attribute></box>
<box label="alce_check_region" xtl="0" ytl="0" xbr="64" ybr="64" occluded="0">
<attribute name="alce_source">missing_region</attribute></box>
</image></annotations>"""


def test_final_export_has_no_alce_metadata(settings) -> None:
    assert contains_alce_metadata(EXPORT, settings)
    final = strip_alce_metadata(EXPORT, settings)
    assert not contains_alce_metadata(final, settings)
    boxes = read_cvat_image_annotations(final)
    assert boxes["class_name"].tolist() == ["car"]
    assert boxes[["x1", "y1", "x2", "y2"]].iloc[0].tolist() == [10.0, 10.0, 50.0, 40.0]


def test_version_compatibility() -> None:
    assert version_compatible("2.74.1", "2.74.1")
    assert version_compatible("2.74.1", "2.74.0")
    assert not version_compatible("2.74.1", "2.40.0")


class FakeTask:
    def __init__(self, task_id: int, name: str) -> None:
        self.id, self.name, self.size, self.status = task_id, name, 0, "annotation"
        self.project_id = 6
        self.shapes: list = []
        self.frame_names: list[str] = []

    def upload_data(self, paths, resource_type, params) -> None:
        self.frame_names = [Path(p).name for p in paths]
        self.size = len(paths)

    def get_meta(self):
        return SimpleNamespace(frames=[SimpleNamespace(name=n) for n in self.frame_names])

    def get_annotations(self):
        return SimpleNamespace(shapes=self.shapes, tags=[], tracks=[])

    def update_annotations(self, request) -> None:
        self.shapes += list(request.shapes)

    def get_labels(self):
        return FakeProject.LABELS

    def get_jobs(self):
        return [SimpleNamespace(id=1, stage="annotation", state="new")]


def _label(index: int, name: str, attributes: list[str]):
    return SimpleNamespace(
        id=index,
        name=name,
        attributes=[SimpleNamespace(id=index * 10 + k, name=a) for k, a in enumerate(attributes)],
    )


class FakeProject:
    LABELS: list = []

    def __init__(self, name: str) -> None:
        self.id, self.name, self.tasks = 6, name, []

    def get_labels(self):
        return FakeProject.LABELS

    def get_tasks(self):
        return self.tasks


class FakeClient:
    def __init__(self, project: FakeProject) -> None:
        self.project = project
        self.projects = SimpleNamespace(list=lambda: [project])
        self.tasks = SimpleNamespace(create=self._create, retrieve=self._retrieve)
        self.api_map = SimpleNamespace(host="http://localhost:8080")

    def _create(self, spec):
        task = FakeTask(100 + len(self.project.tasks), spec.name)
        task.project_id = spec.project_id
        self.project.tasks.append(task)
        return task

    def _retrieve(self, task_id):
        return next(task for task in self.project.tasks if task.id == task_id)


def test_task_creation_is_idempotent_and_refuses_other_projects(settings, tmp_path) -> None:
    pytest.importorskip("cvat_sdk")
    FakeProject.LABELS = [
        _label(i + 1, name, [settings.box_flag_attribute, settings.error_probability_attribute])
        for i, name in enumerate(BDD_CLASSES)
    ] + [
        _label(
            99,
            settings.region_label,
            [settings.region_source_attribute, settings.expected_objects_attribute],
        )
    ]
    image = tmp_path / "img-1.jpg"
    image.write_bytes(b"x")
    project = FakeProject(settings.sandbox_project_name)
    sandbox = SandboxCvat(FakeClient(project), settings)
    plan = plan_task(_payload("targeted_model"), settings, "m", 0.5)
    first = sandbox.create_task(plan, image)
    second = sandbox.create_task(plan, image)
    assert first["created"] and first["shapes_imported"] == 3  # 2 boxes + 1 region
    assert not second["created"] and second["shapes_imported"] == 0
    assert second["task_id"] == first["task_id"] and len(project.tasks) == 1
    assert len(project.tasks[0].shapes) == 3
    other = SandboxCvat(FakeClient(FakeProject("my-real-project")), settings)
    with pytest.raises(PermissionError):
        other.create_task(plan, image)


def test_writes_require_the_configured_sandbox_id(settings, tmp_path) -> None:
    pytest.importorskip("cvat_sdk")
    image = tmp_path / "img-1.jpg"
    image.write_bytes(b"x")
    project = FakeProject(settings.sandbox_project_name)
    project.id = settings.sandbox_project_id + 1  # right name, wrong id
    sandbox = SandboxCvat(FakeClient(project), settings)
    with pytest.raises(PermissionError):
        sandbox.create_task(plan_task(_payload("quick_review"), settings, "m", 0.5), image)
    with pytest.raises(PermissionError):
        sandbox.apply_schema()


def test_shape_comparison_checks_counts_coordinates_and_attributes(settings) -> None:
    from alce.annotation.v5_cvat import compare_shapes, plan_shapes

    plan = plan_task(_payload("targeted_model"), settings, "m", 0.5)
    expected = plan_shapes(plan, settings)
    assert len(expected) == 3 and expected[2]["label"] == settings.region_label
    exported = [{**shape, "points": [p + 0.2 for p in shape["points"]]} for shape in expected]
    result = compare_shapes(expected, exported[::-1], 0.5)
    assert result["passed"] and result["matched"] == 3
    assert result["largest_corner_difference_pixels"] == pytest.approx(0.2)
    wrong = [dict(shape) for shape in expected]
    wrong[0] = {**wrong[0], "attributes": {**wrong[0]["attributes"], "alce_flag": "none"}}
    assert compare_shapes(expected, wrong, 0.5)["attribute_mismatches"]
    assert not compare_shapes(expected, expected[:2], 0.5)["passed"]
    assert not compare_shapes(expected[:2], expected, 0.5)["passed"]
    moved = [{**expected[0], "points": [p + 3 for p in expected[0]["points"]]}, *expected[1:]]
    assert not compare_shapes(expected, moved, 0.5)["passed"]


def test_exported_shapes_reads_rectangles_and_attributes(settings) -> None:
    from alce.annotation.v5_cvat import exported_shapes

    shapes = exported_shapes(EXPORT)
    labels = sorted(shape["label"] for shape in shapes)
    assert settings.region_label in labels and "car" in labels
    car = next(shape for shape in shapes if shape["label"] == "car")
    assert car["attributes"][settings.box_flag_attribute] == "check_resize"


def test_schema_preservation_detects_changed_existing_labels() -> None:
    from alce.annotation.v5_cvat_commands import schema_preserved

    before = [{"id": 1, "name": "car", "type": "rectangle", "attributes": []}]
    added = [
        {"id": 1, "name": "car", "type": "rectangle", "attributes": [{"id": 5, "name": "a"}]},
        {"id": 2, "name": "alce_check_region", "type": "rectangle", "attributes": []},
    ]
    report = schema_preserved(before, added)
    assert report["existing_unchanged"] and report["added_labels"] == ["alce_check_region"]
    assert report["added_attributes"] == 1
    renamed = [{"id": 1, "name": "truck", "type": "rectangle", "attributes": []}]
    assert not schema_preserved(before, renamed)["existing_unchanged"]
    with_attribute = [{**before[0], "attributes": [{"id": 5, "name": "a"}]}]
    assert not schema_preserved(with_attribute, before)["existing_unchanged"]


def test_locked_targeted_efforts_cannot_flag_a_prelabel_box() -> None:
    import pandas as pd

    from alce.configuration import load_configuration
    from alce.object_errors.aggregation_engine import targeted_parameters
    from alce.object_errors.targeted_flag_diagnostics import (
        prelabel_flag_benefit_bound,
        prelabel_flag_benefits,
        targeted_flag_report,
    )
    from alce.object_errors.workflow_cost import WorkflowParameters

    parameters = WorkflowParameters.from_configuration(None, load_configuration("v5/workflow"))
    locked = targeted_parameters(parameters, 8.0, 8.0)  # locked P4.1 / P5 efforts
    bound = prelabel_flag_benefit_bound(locked)
    assert bound["benefit_upper_bound_seconds"] == pytest.approx(
        parameters.resize + parameters.relabel - 8.0
    )
    assert not bound["a_box_can_be_flagged"]
    worst = pd.DataFrame(
        {
            "image_id": ["a", "a", "a"],
            "p_delete": [0.0, 1.0, 0.0],
            "p_resize_given_keep": [1.0, 0.0, 0.0],
            "p_relabel_given_keep": [1.0, 0.0, 0.0],
            "size_bucket": ["small", "large", "medium"],
        }
    )
    benefits = prelabel_flag_benefits(worst, locked)
    assert (benefits <= bound["benefit_upper_bound_seconds"] + 1e-9).all()
    cheap = targeted_parameters(parameters, 8.0, 1.0)  # a cheap check can pay for itself
    assert prelabel_flag_benefit_bound(cheap)["a_box_can_be_flagged"]
    report = targeted_flag_report(worst, parameters, 8.0, 8.0, 0.5)
    assert report["positive_benefit_boxes"] == 0
    assert report["estimated_error_at_hint_threshold"]["boxes"] == 2


def test_frame_count_of_a_task_without_data() -> None:
    from alce.annotation.v5_cvat import frame_count

    class NoSize:
        @property
        def size(self):
            raise AttributeError("TaskRead has no attribute 'size'")

    assert frame_count(NoSize()) == 0
    assert frame_count(SimpleNamespace(size=None)) == 0
    assert frame_count(SimpleNamespace(size=1)) == 1
