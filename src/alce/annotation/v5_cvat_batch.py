"""v5-qc batches in CVAT: one task per (batch, decision group, quality target).

A group task holds every image of the batch that the locked v5-qc decision puts in the same
group (quick review, correction, manual annotation) for the chosen target. Nothing of an
image's own processing configuration is lost: each frame carries

  an `alce_guidance` image tag   decision, chosen option (search / box check seconds, regions to
                                 check), predicted simulated seconds, expected error rate, target
  pre-labels                     quick review and correction only (manual starts from scratch),
                                 with the error probability of each box as an attribute
  `alce_check_region` boxes      exactly the top-R regions the chosen option checks (correction
                                 with region guidance only), in the order the method ranks them

Writes go only to the SIMULATED sandbox (`SandboxCvat._require_sandbox`); the final export
removes every alce_* label and attribute (`strip_alce_metadata`).
"""

from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

from alce.annotation.v5_cvat import (
    V5CvatSettings,
    V5TaskPlan,
    _error_probability,
    compare_shapes,
    frame_count,
    plan_shapes,
    schema_changes,
    schema_is_ready,
)

DECISION_ORDER = ("quick_review", "correction", "manual_annotation")
FAMILY_TEXT = {
    "uniform_review": "duyệt đều",
    "region_guided_review": "duyệt có dẫn hướng vùng",
    "manual": "gán từ đầu",
}


def batch_key(image_ids: list[str]) -> str:
    """Stable short id of a set of images (order-independent)."""
    joined = "\n".join(sorted(image_ids)).encode("utf-8")
    return hashlib.sha256(joined).hexdigest()[:10]


def frame_name(image_id: str, suffix: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", image_id) + suffix.lower()


def _seconds(value: float) -> str:
    return f"{float(value):g}".replace(".", ",")


def option_text(option: dict) -> str:
    """Plain-language processing configuration of one image (shown to the annotator)."""
    family = option["family"]
    if family == "manual":
        return f"Gán từ đầu: quét ảnh khoảng {_seconds(option['search_seconds'])} s, vẽ mọi vật"
    text = (
        f"{FAMILY_TEXT[family].capitalize()}: tìm vật thiếu khoảng"
        f" {_seconds(option['search_seconds'])} s,"
        f" kiểm {_seconds(option['box_check_seconds'])} s/box"
    )
    if option["regions_checked"]:
        text += (
            f", xem {option['regions_checked']} vùng ưu tiên"
            f" ({_seconds(option['seconds_per_region'])} s/vùng)"
        )
    return text


def target_item(payload: dict, target: str) -> dict:
    block = payload.get("quality_constrained")
    if not block:
        raise ValueError(f"{payload['image_id']}: no v5-qc decision in the payload")
    for item in block["targets"]:
        if str(item["target_weighted_error_rate"]) == target:
            return item
    raise KeyError(f"target {target} is not locked")


@dataclass
class FramePlan:
    image_id: str
    file_name: str
    image_size: tuple[int, int]
    guidance: dict
    boxes: list[dict] = field(default_factory=list)
    regions: list[dict] = field(default_factory=list)

    def as_task_plan(self) -> V5TaskPlan:
        """The single-image shape plan (reuses `plan_shapes`)."""
        return V5TaskPlan(
            name=self.file_name,
            image_id=self.image_id,
            workflow="v5_qc",
            decision=self.guidance["alce_decision"],
            correction_sub_mode=None,
            image_size=self.image_size,
            boxes=self.boxes,
            regions=self.regions,
        )


@dataclass
class GroupTaskPlan:
    name: str
    decision: str
    target: str
    frames: list[FramePlan] = field(default_factory=list)

    def preview(self) -> dict:
        return {
            "task_name": self.name,
            "decision": self.decision,
            "target_weighted_error_rate": float(self.target),
            "images": [
                {
                    "image_id": frame.image_id,
                    "frame_name": frame.file_name,
                    "guidance": frame.guidance,
                    "prelabels": len(frame.boxes),
                    "regions_to_check": len(frame.regions),
                }
                for frame in self.frames
            ],
            "empty_prelabels": self.decision == "manual_annotation",
        }


def plan_frame(payload: dict, target: str, suffix: str, protocol_version: str) -> FramePlan:
    item = target_item(payload, target)
    decision = item["decision"]
    guidance = {
        "alce_decision": decision,
        "alce_option": option_text(item["option"]),
        "alce_predicted_seconds": f"{item['predicted_workload']:.1f}",
        "alce_predicted_error_rate": f"{item['predicted_weighted_error_rate']:.4f}",
        "alce_target": f"{float(target):g} ({protocol_version})",
    }
    frame = FramePlan(
        image_id=payload["image_id"],
        file_name=frame_name(payload["image_id"], suffix),
        image_size=(int(payload["image"]["width"]), int(payload["image"]["height"])),
        guidance=guidance,
    )
    if decision == "manual_annotation":
        return frame
    for box in payload["boxes"]:
        frame.boxes.append(
            {
                "pred_id": box["pred_id"],
                "class_name": box["class_name"],
                "xyxy": box["xyxy"],
                "flag": "none",  # v5-qc checks every box for the same time: no per-box flag
                "error_probability": round(_error_probability(box), 4),
            }
        )
    regions = {region["region_key"]: region for region in payload["missing"]["regions"]}
    for key in item["region_keys_to_check"]:
        region = regions[key]
        frame.regions.append(
            {
                "source": "missing_region",
                "key": key,
                "xyxy": region["xyxy"],
                "expected_objects": region["expected_objects"],
            }
        )
    return frame


def plan_batch_tasks(
    payloads: list[dict],
    suffixes: dict[str, str],
    target: str,
    settings: V5CvatSettings,
    protocol_version: str,
) -> list[GroupTaskPlan]:
    """One task plan per non-empty decision group (pure, no CVAT call). `suffixes`: image id
    -> image file extension (frame names must be unique inside a task)."""
    if not payloads:
        raise ValueError("an empty batch has no task")
    key = batch_key([payload["image_id"] for payload in payloads])
    groups: dict[str, GroupTaskPlan] = {}
    for payload in payloads:
        frame = plan_frame(payload, target, suffixes[payload["image_id"]], protocol_version)
        decision = frame.guidance["alce_decision"]
        if decision not in groups:
            name = (
                f"{settings.batch_task_name_prefix}-{key}-{decision}-t{float(target):g}"
                f"-{protocol_version}"
            )
            groups[decision] = GroupTaskPlan(name=name, decision=decision, target=target)
        groups[decision].frames.append(frame)
    return [groups[d] for d in DECISION_ORDER if d in groups]


def frame_shapes(frame: FramePlan, settings: V5CvatSettings) -> list[dict]:
    return plan_shapes(frame.as_task_plan(), settings)


# --- export parsing (pure) ------------------------------------------------------------------------


def exported_frames(xml_text: str) -> dict[str, dict]:
    """Per frame file name: rectangles and image tags of a "CVAT for images 1.1" export."""
    root = ElementTree.fromstring(xml_text)
    frames = {}
    for image in root.iter("image"):
        name = Path(image.get("name", "")).name

        def attributes(node):
            return {a.get("name"): a.text or "" for a in node.iter("attribute")}

        frames[name] = {
            "shapes": [
                {
                    "label": box.get("label"),
                    "points": [float(box.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")],
                    "attributes": attributes(box),
                }
                for box in image.iter("box")
            ],
            "tags": [
                {"label": tag.get("label"), "attributes": attributes(tag)}
                for tag in image.iter("tag")
            ],
        }
    return frames


def compare_group(plan: GroupTaskPlan, xml_text: str, settings: V5CvatSettings) -> dict:
    """Round-trip check of a group task: every frame's rectangles and its guidance tag."""
    exported = exported_frames(xml_text)
    frames = {}
    for frame in plan.frames:
        found = exported.get(frame.file_name, {"shapes": [], "tags": []})
        shapes = compare_shapes(
            frame_shapes(frame, settings), found["shapes"], settings.round_trip_tolerance_pixels
        )
        tags = [t for t in found["tags"] if t["label"] == settings.guidance_label]
        guidance_ok = len(tags) == 1 and tags[0]["attributes"] == frame.guidance
        frames[frame.image_id] = {**shapes, "guidance_tag_matches": guidance_ok}
    unexpected = sorted(set(exported) - {frame.file_name for frame in plan.frames})
    return {
        "task_name": plan.name,
        "frames": frames,
        "unexpected_frames": unexpected,
        "passed": not unexpected
        and all(f["passed"] and f["guidance_tag_matches"] for f in frames.values()),
    }


# --- CVAT writes (sandbox only) -------------------------------------------------------------------


def create_group_task(sandbox, plan: GroupTaskPlan, image_paths: dict[str, Path]) -> dict:
    """Create or reuse the group task; data and annotations are sent once (idempotent)."""
    from cvat_sdk.api_client import models
    from cvat_sdk.core.proxies.tasks import ResourceType

    settings = sandbox.settings
    if len(plan.frames) > settings.batch_image_limit:
        raise ValueError(
            f"{len(plan.frames)} images exceed the configured batch limit "
            f"{settings.batch_image_limit}"
        )
    project = sandbox.project()
    sandbox._require_sandbox(project)
    if not schema_is_ready(schema_changes(sandbox.label_attributes(project), settings)):
        raise RuntimeError("sandbox schema lacks the alce_* metadata: apply it first")
    task = sandbox.find_task(plan.name)
    if task is not None and task.project_id != project.id:
        raise PermissionError(f"task {task.id} is not in the sandbox project")
    created = task is None
    if created:
        task = sandbox.client.tasks.create(
            spec=models.TaskWriteRequest(
                name=plan.name, project_id=project.id, segment_size=settings.segment_size
            ),
        )
    expected = {frame.file_name for frame in plan.frames}
    if frame_count(task) == 0:
        with tempfile.TemporaryDirectory() as staging:
            files = []
            for frame in plan.frames:
                target = Path(staging) / frame.file_name
                shutil.copyfile(image_paths[frame.image_id], target)
                files.append(str(target))
            task.upload_data(
                files,
                resource_type=ResourceType.LOCAL,
                params={"image_quality": settings.image_quality},
            )
        task = sandbox.client.tasks.retrieve(task.id)
    names = [Path(frame.name).name for frame in task.get_meta().frames]
    if set(names) != expected or len(names) != len(expected):
        raise RuntimeError(f"CVAT task {task.id} frames {names} differ from the plan")
    index = {name: position for position, name in enumerate(names)}
    existing = task.get_annotations()
    imported_shapes = imported_tags = 0
    if not (existing.shapes or existing.tags or existing.tracks):
        labels = {label.name: label for label in task.get_labels()}
        specs = {
            (label.name, attribute.name): attribute.id
            for label in labels.values()
            for attribute in label.attributes
        }

        def values(label: str, attributes: dict) -> list:
            return [
                models.AttributeValRequest(spec_id=specs[(label, name)], value=value)
                for name, value in attributes.items()
            ]

        shapes, tags = [], []
        for frame in plan.frames:
            position = index[frame.file_name]
            for shape in frame_shapes(frame, settings):
                shapes.append(
                    models.LabeledShapeRequest(
                        type="rectangle",
                        frame=position,
                        label_id=labels[shape["label"]].id,
                        points=shape["points"],
                        attributes=values(shape["label"], shape["attributes"]),
                    )
                )
            tags.append(
                models.LabeledImageRequest(
                    frame=position,
                    label_id=labels[settings.guidance_label].id,
                    attributes=values(settings.guidance_label, frame.guidance),
                )
            )
        task.update_annotations(models.PatchedLabeledDataRequest(shapes=shapes, tags=tags))
        imported_shapes, imported_tags = len(shapes), len(tags)
    return {
        "task_name": plan.name,
        "task_id": task.id,
        "decision": plan.decision,
        "created": created,
        "frames": len(names),
        "shapes_imported": imported_shapes,
        "guidance_tags_imported": imported_tags,
        "url": f"{sandbox.client.api_map.host}/tasks/{task.id}",
    }


# --- listing the group tasks of the sandbox (read-only) -----------------------------------------


def parse_group_task_name(name: str, settings: V5CvatSettings) -> dict | None:
    """Batch key, decision, target and protocol encoded in a group task name, or None when the
    name was not produced by `plan_batch_tasks` (such tasks are never listed as ALCE work)."""
    pattern = (
        rf"^{re.escape(settings.batch_task_name_prefix)}-(?P<batch_key>[0-9a-f]{{10}})"
        rf"-(?P<decision>{'|'.join(DECISION_ORDER)})-t(?P<target>[0-9.]+)-(?P<protocol>.+)$"
    )
    match = re.match(pattern, name)
    if match is None:
        return None
    return {
        "batch_key": match["batch_key"],
        "decision": match["decision"],
        "target": float(match["target"]),
        "protocol_version": match["protocol"],
    }


def _iso(value) -> str | None:
    return value.isoformat() if hasattr(value, "isoformat") else (str(value) if value else None)


def _username(user) -> str | None:
    return getattr(user, "username", None) if user is not None else None


def list_group_tasks(sandbox) -> list[dict]:
    """Every ALCE group task of the configured sandbox project with its live CVAT state
    (GET requests only). Tasks of other projects, and sandbox tasks whose name does not follow
    the group task scheme, are not returned. Newest first."""
    project = sandbox.project()
    if project is None or project.id != sandbox.settings.sandbox_project_id:
        return []
    rows = []
    for task in project.get_tasks():
        parsed = parse_group_task_name(task.name, sandbox.settings)
        if parsed is None:
            continue
        jobs = [
            {
                "job_id": job.id,
                "stage": job.stage,
                "state": job.state,
                "assignee": _username(getattr(job, "assignee", None)),
                "updated_date": _iso(getattr(job, "updated_date", None)),
            }
            for job in task.get_jobs()
        ]
        rows.append(
            {
                **parsed,
                "task_id": task.id,
                "task_name": task.name,
                "url": f"{sandbox.client.api_map.host}/tasks/{task.id}",
                "status": task.status,
                "frames": frame_count(task),
                "jobs": jobs,
                "jobs_completed": sum(job["state"] == "completed" for job in jobs),
                "assignee": _username(getattr(task, "assignee", None)),
                "created_date": _iso(getattr(task, "created_date", None)),
                "updated_date": _iso(getattr(task, "updated_date", None)),
            }
        )
    rows.sort(key=lambda row: row["task_id"], reverse=True)
    return rows
