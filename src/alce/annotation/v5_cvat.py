"""V5 P6: CVAT tasks in the SIMULATED sandbox project from the locked workflow decision.

What goes into a task follows the locked internal workflow (configs/cvat.yaml, v5):
  quick_review    pre-labels only
  targeted_model  pre-labels, alce_flag on the boxes the locked targeted policy flags, and the
                  flagged missing regions / missing candidates as `alce_check_region` boxes
  full_review     pre-labels with support warnings: alce_flag from the visualization hint and
                  every missing region as a hint
  manual          an empty task (no pre-label, no warning)

ALCE warnings are an extra rectangle label and alce_* attributes; `strip_alce_metadata` removes
them from the exported dataset so the final annotations hold the 10 BDD100K classes only.
Writes go only to the project whose name ends in SIMULATED. Credentials come from the
environment / .env through `connect_to_cvat`; nothing here logs them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd

from alce.data.schema import BDD_CLASSES

SIMULATED_MARKER = "SIMULATED"
WORKFLOW_CONTENT = {
    "quick_review": {"prelabels": True, "box_flags": None, "regions": None},
    "targeted_model": {"prelabels": True, "box_flags": "targeted", "regions": "targeted"},
    "full_review": {"prelabels": True, "box_flags": "suggested", "regions": "all"},
    "manual": {"prelabels": False, "box_flags": None, "regions": None},
}


@dataclass(frozen=True)
class V5CvatSettings:
    sandbox_project_name: str
    task_name_prefix: str
    export_format: str
    import_format: str
    round_trip_tolerance_pixels: float
    region_label: str
    box_flag_attribute: str
    box_flag_values: tuple[str, ...]
    error_probability_attribute: str
    region_source_attribute: str
    region_source_values: tuple[str, ...]
    expected_objects_attribute: str
    segment_size: int
    image_quality: int

    @classmethod
    def from_configuration(cls) -> V5CvatSettings:
        from alce.configuration import load_configuration

        values = load_configuration("cvat")
        v5 = values["v5"]
        settings = cls(
            sandbox_project_name=values["sandbox_project_name"],
            task_name_prefix=v5["task_name_prefix"],
            export_format=v5["export_format"],
            import_format=v5["import_format"],
            round_trip_tolerance_pixels=float(v5["round_trip_tolerance_pixels"]),
            region_label=v5["region_label"],
            box_flag_attribute=v5["box_flag_attribute"],
            box_flag_values=tuple(v5["box_flag_values"]),
            error_probability_attribute=v5["error_probability_attribute"],
            region_source_attribute=v5["region_source_attribute"],
            region_source_values=tuple(v5["region_source_values"]),
            expected_objects_attribute=v5["expected_objects_attribute"],
            segment_size=int(values["segment_size"]),
            image_quality=int(values["image_quality"]),
        )
        if not settings.sandbox_project_name.endswith(SIMULATED_MARKER):
            raise ValueError("the V5 CVAT integration writes only to a SIMULATED project")
        return settings

    @property
    def metadata_attributes(self) -> tuple[str, ...]:
        return (
            self.box_flag_attribute,
            self.error_probability_attribute,
            self.region_source_attribute,
            self.expected_objects_attribute,
        )


# --- task plan (pure) ---------------------------------------------------------------------------


def task_name(settings: V5CvatSettings, image_id: str, workflow: str, model_version: str) -> str:
    """Idempotency key: one task per (image, workflow, model version)."""
    if workflow not in WORKFLOW_CONTENT:
        raise ValueError(f"unknown workflow {workflow}")
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", image_id)
    return f"{settings.task_name_prefix}-{safe}-{workflow}-{model_version}"


def _box_flag(box: dict, mode: str | None) -> str:
    if mode == "targeted":
        if not box["targeted_flag"]:
            return "none"
        return box["suggested_action"] if box["suggested_action"] != "keep" else "targeted"
    if mode == "suggested":
        return "none" if box["suggested_action"] == "keep" else box["suggested_action"]
    return "none"


def _error_probability(box: dict) -> float:
    keep = 1.0 - float(box["p_delete"])
    return max(
        float(box["p_delete"]),
        keep * float(box["p_resize_given_keep"]),
        keep * float(box["p_relabel_given_keep"]),
    )


@dataclass
class V5TaskPlan:
    name: str
    image_id: str
    workflow: str
    decision: str
    correction_sub_mode: str | None
    image_size: tuple[int, int]
    boxes: list[dict] = field(default_factory=list)
    regions: list[dict] = field(default_factory=list)

    def preview(self) -> dict:
        flagged = [box for box in self.boxes if box["flag"] != "none"]
        return {
            "task_name": self.name,
            "image_id": self.image_id,
            "workflow": self.workflow,
            "decision": self.decision,
            "correction_sub_mode": self.correction_sub_mode,
            "prelabel_count": len(self.boxes),
            "flagged_objects": len(flagged),
            "flag_counts": pd.Series([box["flag"] for box in flagged], dtype=object)
            .value_counts()
            .to_dict(),
            "missing_regions": len(self.regions),
            "empty_task": not self.boxes and not self.regions,
            "boxes": self.boxes,
            "regions": self.regions,
        }


def plan_task(
    payload: dict, settings: V5CvatSettings, model_version: str, hint_threshold: float
) -> V5TaskPlan:
    """Task content of one analysed image from its locked decision (no CVAT call).
    `hint_threshold` is the visualization threshold (configs/v5/serving.yaml): in Full Review a
    missing candidate becomes a hint when p_missing reaches it (display only)."""
    workflow = payload["decision"]["internal_workflow"]
    content = WORKFLOW_CONTENT[workflow]
    size = (int(payload["image"]["width"]), int(payload["image"]["height"]))
    plan = V5TaskPlan(
        name=task_name(settings, payload["image_id"], workflow, model_version),
        image_id=payload["image_id"],
        workflow=workflow,
        decision=payload["decision"]["decision"],
        correction_sub_mode=payload["decision"]["correction_sub_mode"],
        image_size=size,
    )
    if not content["prelabels"]:
        return plan
    for box in payload["boxes"]:
        plan.boxes.append(
            {
                "pred_id": box["pred_id"],
                "class_name": box["class_name"],
                "xyxy": box["xyxy"],
                "flag": _box_flag(box, content["box_flags"]),
                "error_probability": round(_error_probability(box), 4),
            }
        )
    mode = content["regions"]
    if mode is None:
        return plan
    missing = payload["missing"]
    for region in missing["regions"]:
        if mode == "all" or region["targeted_flag"]:
            plan.regions.append(
                {
                    "source": "missing_region",
                    "key": region["region_key"],
                    "xyxy": region["xyxy"],
                    "expected_objects": region["expected_objects"],
                }
            )
    for candidate in missing["candidates"]:
        if (mode == "all" and candidate["p_missing"] >= hint_threshold) or (
            mode == "targeted" and candidate["targeted_flag"]
        ):
            plan.regions.append(
                {
                    "source": "missing_candidate",
                    "key": candidate["pred_id"],
                    "xyxy": candidate["xyxy"],
                    "expected_objects": candidate["p_missing"],
                }
            )
    return plan


# --- project schema (pure) ----------------------------------------------------------------------


def schema_changes(labels: dict[str, list[str]], settings: V5CvatSettings) -> dict:
    """What the sandbox schema lacks. `labels`: label name -> attribute names."""
    missing_classes = sorted(set(BDD_CLASSES) - set(labels))
    unexpected = sorted(set(labels) - set(BDD_CLASSES) - {settings.region_label})
    box_attributes = (settings.box_flag_attribute, settings.error_probability_attribute)
    region_attributes = (settings.region_source_attribute, settings.expected_objects_attribute)
    return {
        "missing_bdd_classes": missing_classes,
        "unexpected_labels": unexpected,
        "box_attributes_to_add": {
            name: [a for a in box_attributes if a not in labels[name]]
            for name in BDD_CLASSES
            if name in labels and any(a not in labels[name] for a in box_attributes)
        },
        "region_label_to_add": settings.region_label not in labels,
        "region_attributes_to_add": []
        if settings.region_label not in labels
        else [a for a in region_attributes if a not in labels[settings.region_label]],
    }


def schema_is_ready(changes: dict) -> bool:
    return not (
        changes["missing_bdd_classes"]
        or changes["unexpected_labels"]
        or changes["box_attributes_to_add"]
        or changes["region_label_to_add"]
        or changes["region_attributes_to_add"]
    )


# --- final export (pure) ------------------------------------------------------------------------


def strip_alce_metadata(xml_text: str, settings: V5CvatSettings) -> str:
    """A "CVAT for images 1.1" annotations.xml without ALCE warnings: no `alce_check_region`
    box, no alce_* attribute, and neither of them in the label specification."""
    root = ElementTree.fromstring(xml_text)
    attributes = set(settings.metadata_attributes)
    for parent in root.iter():
        for child in list(parent):
            region_box = child.tag == "box" and child.get("label") == settings.region_label
            alce_value = child.tag == "attribute" and child.get("name") in attributes
            region_spec = child.tag == "label" and child.findtext("name") == settings.region_label
            if region_box or alce_value or region_spec:
                parent.remove(child)
    for spec in root.iter("attributes"):
        for attribute in list(spec):
            if attribute.findtext("name") in attributes:
                spec.remove(attribute)
    return ElementTree.tostring(root, encoding="unicode")


def contains_alce_metadata(xml_text: str, settings: V5CvatSettings) -> bool:
    root = ElementTree.fromstring(xml_text)
    names = set(settings.metadata_attributes)
    return any(
        (node.tag == "box" and node.get("label") == settings.region_label)
        or (node.tag == "attribute" and node.get("name") in names)
        or (node.tag == "name" and (node.text or "") in names | {settings.region_label})
        for node in root.iter()
    )


# --- CVAT client side (sandbox only) ------------------------------------------------------------


def version_compatible(server_version: str, sdk_version: str) -> bool:
    """CVAT SDK and server share the major.minor version (the SDK's documented rule)."""
    return server_version.split(".")[:2] == sdk_version.split(".")[:2]


class SandboxCvat:
    """Reads anything; writes only to the SIMULATED sandbox project and its ALCE tasks."""

    def __init__(self, client, settings: V5CvatSettings) -> None:
        self.client = client
        self.settings = settings

    # -- read-only --

    def project(self):
        for project in self.client.projects.list():
            if project.name == self.settings.sandbox_project_name:
                return project
        return None

    def label_attributes(self, project) -> dict[str, list[str]]:
        return {
            label.name: [attribute.name for attribute in label.attributes]
            for label in project.get_labels()
        }

    def preflight(self) -> dict:
        """Read-only checks before any write (GET requests only)."""
        import cvat_sdk

        server = str(self.client.get_server_version())
        user = self.client.users.retrieve_current_user()
        project = self.project()
        report = {
            "server_version": server,
            "sdk_version": cvat_sdk.__version__,
            "versions_compatible": version_compatible(server, cvat_sdk.__version__),
            "authenticated": True,
            "user_is_admin": bool(user.is_superuser),
            "sandbox_project": self.settings.sandbox_project_name,
            "sandbox_exists": project is not None,
        }
        formats = self.client.api_client.server_api.retrieve_annotation_formats()[0]
        report["export_format_available"] = self.settings.export_format in {
            item.name for item in formats.exporters
        }
        report["import_format_available"] = self.settings.import_format in {
            item.name for item in formats.importers
        }
        if project is not None:
            labels = self.label_attributes(project)
            changes = schema_changes(labels, self.settings)
            owner = getattr(project, "owner", None)
            report.update(
                {
                    "sandbox_id": project.id,
                    "sandbox_owner_is_user": bool(owner and owner.id == user.id),
                    "can_write_sandbox": bool(user.is_superuser or (owner and owner.id == user.id)),
                    "sandbox_labels": sorted(labels),
                    "sandbox_tasks": [task.name for task in project.get_tasks()],
                    "schema_changes": changes,
                    "schema_ready": schema_is_ready(changes),
                }
            )
        return report

    def find_task(self, name: str):
        project = self.project()
        if project is None:
            return None
        matches = [task for task in project.get_tasks() if task.name == name]
        if len(matches) > 1:
            raise RuntimeError(f"several sandbox tasks named {name}: resolve by hand")
        return matches[0] if matches else None

    def task_status(self, name: str) -> dict:
        task = self.find_task(name)
        if task is None:
            return {"task_name": name, "exists": False}
        annotations = task.get_annotations()
        return {
            "task_name": name,
            "exists": True,
            "task_id": task.id,
            "url": f"{self.client.api_map.host}/tasks/{task.id}",
            "status": task.status,
            "shapes": len(annotations.shapes),
            "jobs": [
                {"job_id": job.id, "stage": job.stage, "state": job.state}
                for job in task.get_jobs()
            ],
        }

    # -- writes (sandbox only) --

    def _require_sandbox(self, project) -> None:
        if project is None or not project.name.endswith(SIMULATED_MARKER):
            raise PermissionError("V5 CVAT writes are allowed in the SIMULATED sandbox only")

    def apply_schema(self) -> dict:
        """Add the alce_* attributes and the region label to the sandbox (labels are only
        added, never removed or renamed)."""
        from cvat_sdk.api_client import models

        project = self.project()
        self._require_sandbox(project)
        changes = schema_changes(self.label_attributes(project), self.settings)
        if changes["missing_bdd_classes"] or changes["unexpected_labels"]:
            raise RuntimeError(f"sandbox labels differ from BDD100K: {changes}")
        settings = self.settings

        def flag_attributes(names):
            specs = []
            for name in names:
                if name == settings.box_flag_attribute:
                    specs.append(
                        models.AttributeRequest(
                            name=name,
                            mutable=True,
                            input_type="select",
                            default_value="none",
                            values=list(settings.box_flag_values),
                        )
                    )
                elif name == settings.region_source_attribute:
                    specs.append(
                        models.AttributeRequest(
                            name=name,
                            mutable=False,
                            input_type="select",
                            default_value=settings.region_source_values[0],
                            values=list(settings.region_source_values),
                        )
                    )
                else:
                    specs.append(
                        models.AttributeRequest(
                            name=name, mutable=False, input_type="text", default_value="", values=[]
                        )
                    )
            return specs

        label_ids = {label.name: label.id for label in project.get_labels()}
        requests = [
            models.PatchedLabelRequest(id=label_ids[name], attributes=flag_attributes(names))
            for name, names in changes["box_attributes_to_add"].items()
        ]
        if changes["region_label_to_add"]:
            requests.append(
                models.PatchedLabelRequest(
                    name=settings.region_label,
                    type="rectangle",
                    attributes=flag_attributes(
                        (settings.region_source_attribute, settings.expected_objects_attribute)
                    ),
                )
            )
        elif changes["region_attributes_to_add"]:
            requests.append(
                models.PatchedLabelRequest(
                    id=label_ids[settings.region_label],
                    attributes=flag_attributes(changes["region_attributes_to_add"]),
                )
            )
        if requests:
            project.update(models.PatchedProjectWriteRequest(labels=requests))
        return changes

    def shape_requests(self, plan: V5TaskPlan, task) -> list:
        """CVAT rectangle shapes of a plan with the label / attribute ids of the task."""
        from cvat_sdk.api_client import models

        from alce.annotation.formats import rectangle_points

        labels = {label.name: label for label in task.get_labels()}
        specs = {
            (label.name, attribute.name): attribute.id
            for label in labels.values()
            for attribute in label.attributes
        }
        width, height = plan.image_size
        shapes = []
        for box in plan.boxes:
            name = box["class_name"]
            shapes.append(
                models.LabeledShapeRequest(
                    type="rectangle",
                    frame=0,
                    label_id=labels[name].id,
                    points=rectangle_points(box["xyxy"], width, height),
                    attributes=[
                        models.AttributeValRequest(
                            spec_id=specs[(name, self.settings.box_flag_attribute)],
                            value=box["flag"],
                        ),
                        models.AttributeValRequest(
                            spec_id=specs[(name, self.settings.error_probability_attribute)],
                            value=f"{box['error_probability']:.4f}",
                        ),
                    ],
                )
            )
        region = self.settings.region_label
        for item in plan.regions:
            shapes.append(
                models.LabeledShapeRequest(
                    type="rectangle",
                    frame=0,
                    label_id=labels[region].id,
                    points=rectangle_points(item["xyxy"], width, height),
                    attributes=[
                        models.AttributeValRequest(
                            spec_id=specs[(region, self.settings.region_source_attribute)],
                            value=item["source"],
                        ),
                        models.AttributeValRequest(
                            spec_id=specs[(region, self.settings.expected_objects_attribute)],
                            value=f"{float(item['expected_objects']):.4f}",
                        ),
                    ],
                )
            )
        return shapes

    def create_task(self, plan: V5TaskPlan, image_path: Path) -> dict:
        """Create or reuse the task of a plan; annotations are imported once (idempotent)."""
        from cvat_sdk.api_client import models
        from cvat_sdk.core.proxies.tasks import ResourceType

        project = self.project()
        self._require_sandbox(project)
        changes = schema_changes(self.label_attributes(project), self.settings)
        if not schema_is_ready(changes):
            raise RuntimeError("sandbox schema lacks the alce_* metadata: apply it first")
        task = self.find_task(plan.name)
        created = task is None
        if created:
            task = self.client.tasks.create(
                spec=models.TaskWriteRequest(
                    name=plan.name, project_id=project.id, segment_size=self.settings.segment_size
                ),
            )
        if task.size in (None, 0):
            task.upload_data(
                [str(image_path)],
                resource_type=ResourceType.LOCAL,
                params={"image_quality": self.settings.image_quality},
            )
            task = self.client.tasks.retrieve(task.id)
        frames = [Path(frame.name).name for frame in task.get_meta().frames]
        if frames != [Path(image_path).name]:
            raise RuntimeError(f"CVAT task {task.id} frames {frames} differ from the plan")
        existing = task.get_annotations()
        imported = 0
        if not (existing.shapes or existing.tags or existing.tracks):
            shapes = self.shape_requests(plan, task)
            if shapes:
                task.update_annotations(models.PatchedLabeledDataRequest(shapes=shapes))
            imported = len(shapes)
        return {
            "task_name": plan.name,
            "task_id": task.id,
            "created": created,
            "shapes_imported": imported,
            "url": f"{self.client.api_map.host}/tasks/{task.id}",
        }

    def export_xml(self, name: str, directory: Path) -> str:
        """The task's raw "CVAT for images 1.1" annotations.xml (with ALCE metadata)."""
        import zipfile

        task = self.find_task(name)
        if task is None:
            raise FileNotFoundError(f"no sandbox task {name}")
        directory.mkdir(parents=True, exist_ok=True)
        archive = directory / f"{name}.zip"
        task.export_dataset(self.settings.export_format, str(archive), include_images=False)
        with zipfile.ZipFile(archive) as opened:
            member = next(n for n in opened.namelist() if n.endswith("annotations.xml"))
            return opened.read(member).decode("utf-8")
