"""V5 P6 CVAT commands: read-only preflight, sandbox schema, real round-trip (sandbox only).

Outputs go to experiments/v5/p6/cvat/. No credential is read here beyond `connect_to_cvat`
(environment / .env) and none is written to a report.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from alce.annotation.v5_cvat import (
    WORKFLOW_CONTENT,
    SandboxCvat,
    V5CvatSettings,
    contains_alce_metadata,
    plan_task,
    strip_alce_metadata,
)
from alce.configuration import load_configuration, resolve_path
from alce.object_errors.commands import git_commit, write_json


def output_directory() -> Path:
    return resolve_path("experiments") / "v5" / "p6" / "cvat"


def sandbox_client() -> SandboxCvat:
    from alce.annotation.cvat_adapter import connect_to_cvat

    values = load_configuration("cvat")
    return SandboxCvat(connect_to_cvat(values["default_url"]), V5CvatSettings.from_configuration())


def run_preflight() -> dict:
    """GET-only checks: server, SDK, authentication, sandbox permissions, labels, formats."""
    started = time.time()
    try:
        report = sandbox_client().preflight()
        report["connected"] = True
    except Exception as error:  # reported, never hidden: the page shows the reason
        report = {"connected": False, "error": f"{type(error).__name__}: {str(error)[:300]}"}
    report.update({"checked_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "read_only": True})
    report["seconds"] = round(time.time() - started, 2)
    write_json(report, output_directory() / "preflight.json")
    return report


def schema_preserved(before: list[dict], after: list[dict]) -> dict:
    """Every label and attribute of `before` is still in `after`, unchanged (ids included)."""
    after_by_id = {label["id"]: label for label in after}
    changed = []
    for label in before:
        now = after_by_id.get(label["id"])
        if now is None or now["name"] != label["name"] or now["type"] != label["type"]:
            changed.append({"label": label["name"], "problem": "label removed or renamed"})
            continue
        now_attributes = {attribute["id"]: attribute for attribute in now["attributes"]}
        for attribute in label["attributes"]:
            if now_attributes.get(attribute["id"]) != attribute:
                changed.append({"label": label["name"], "attribute": attribute["name"]})
    added_labels = sorted({label["name"] for label in after} - {label["name"] for label in before})
    added_attributes = sum(len(label["attributes"]) for label in after) - sum(
        len(label["attributes"]) for label in before
    )
    return {
        "existing_unchanged": not changed,
        "changed": changed,
        "added_labels": added_labels,
        "added_attributes": added_attributes,
    }


def run_apply_schema(apply: bool) -> dict:
    """Show (dry run) or add the alce_* attributes and the region label in the sandbox project
    (configured id and SIMULATED name, checked before writing). Saves the schema before and
    after, checks that nothing existing changed, and applies a second time to prove the step
    is idempotent."""
    sandbox = sandbox_client()
    directory = output_directory() / "schema"
    before_report = sandbox.preflight()
    before = sandbox.schema_snapshot()
    write_json(before, directory / "schema_before.json")
    if not apply:
        return {"applied": False, "changes": before_report.get("schema_changes")}
    first = sandbox.apply_schema()
    after = sandbox.schema_snapshot()
    write_json(after, directory / "schema_after.json")
    second = sandbox.apply_schema()
    after_second = sandbox.schema_snapshot()
    after_report = sandbox.preflight()
    report = {
        "applied_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "project": sandbox.settings.sandbox_project_name,
        "project_id": sandbox.settings.sandbox_project_id,
        "changes_requested": first,
        "schema_ready_before": before_report.get("schema_ready"),
        "schema_ready_after": after_report.get("schema_ready"),
        "preservation": schema_preserved(before, after),
        "second_apply_changes": second,
        "second_apply_left_schema_unchanged": after_second == after,
        "labels_after": after_report.get("sandbox_labels"),
    }
    write_json(report, directory / "schema_applied.json")
    return report


def round_trip_images(service, scan_limit: int = 200) -> dict[str, str]:
    """One final_test image per locked workflow the P5 run used, chosen so the round-trip
    exercises every kind of content: demo cases first, then images by id; the first image with
    pre-labels (Targeted / Full Review: a missing region; Full Review: a hinted box) wins,
    otherwise the first image routed to the workflow. Absent workflows had no routed image."""
    frame = service.data.per_image()
    demo = service.demo_cases()
    ordered = []
    for group in demo["groups"].values():
        for kind in ("success", "failure"):
            ordered += [case["image_id"] for case in group.get(kind, [])]
    ordered = list(dict.fromkeys(ordered)) + sorted(set(frame.index) - set(ordered))
    chosen = {}
    for workflow, content in WORKFLOW_CONTENT.items():
        routed = set(frame.index[frame["route__cost_sensitive"] == workflow])
        candidates = [image_id for image_id in ordered if image_id in routed][:scan_limit]
        if not candidates:
            continue
        chosen[workflow] = candidates[0]
        for image_id in candidates:
            preview = service.cvat_preview(image_id)
            complete = preview["prelabel_count"] > 0
            # the locked targeted policy flags no pre-label on final_test (P5 flags summary:
            # 0 per image), so a flagged box is required only for the Full Review hints
            if content["box_flags"] == "suggested":
                complete = complete and preview["flagged_objects"] > 0
            if content["regions"] is not None:
                complete = complete and preview["missing_regions"] > 0
            if complete:
                chosen[workflow] = image_id
                break
    return chosen


def url_reachable(url: str) -> bool:
    """The CVAT web page of a task answers (no credential is sent: the page itself loads)."""
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=20) as response:
            return response.status == 200
    except OSError:
        return False


def check_task(sandbox, plan, image_path: Path, directory: Path) -> dict:
    """Create (or reuse) the task of a plan, create again, export, compare, strip, sync."""
    from alce.annotation.v5_cvat import compare_shapes, exported_shapes, plan_shapes

    settings = sandbox.settings
    first = sandbox.create_task(plan, image_path)
    second = sandbox.create_task(plan, image_path)  # idempotency: reuse, import nothing
    raw = sandbox.export_xml(plan.name, directory)
    final = strip_alce_metadata(raw, settings)
    (directory / f"{plan.name}.final.xml").write_text(final, encoding="utf-8")
    expected = plan_shapes(plan, settings)
    final_expected = [
        {**shape, "attributes": {}} for shape in expected if shape["label"] != settings.region_label
    ]
    status = sandbox.task_status(plan.name)
    return {
        "task_name": plan.name,
        "workflow": plan.workflow,
        "first_call": first,
        "second_call": second,
        "idempotent": second["task_id"] == first["task_id"]
        and not second["created"]
        and second["shapes_imported"] == 0,
        "task_count_with_this_name": sum(
            task.name == plan.name for task in sandbox.project().get_tasks()
        ),
        "raw_export": compare_shapes(
            expected, exported_shapes(raw), settings.round_trip_tolerance_pixels
        ),
        "final_export": compare_shapes(
            final_expected, exported_shapes(final), settings.round_trip_tolerance_pixels
        ),
        "raw_export_has_alce_metadata": contains_alce_metadata(raw, settings),
        "final_export_has_alce_metadata": contains_alce_metadata(final, settings),
        "final_export_labels": sorted({shape["label"] for shape in exported_shapes(final)}),
        "status": status,
        "status_matches_task": status.get("exists") is True
        and status.get("task_id") == first["task_id"],
        "url_matches_task": first["url"].endswith(f"/tasks/{first['task_id']}")
        and status.get("url") == first["url"],
        "url_reachable": url_reachable(first["url"]),
    }


def task_passed(result: dict) -> bool:
    return (
        result["idempotent"]
        and result["task_count_with_this_name"] == 1
        and result["raw_export"]["passed"]
        and result["final_export"]["passed"]
        and not result["final_export_has_alce_metadata"]
        and result["status_matches_task"]
        and result["url_matches_task"]
        and result["url_reachable"]
    )


def run_round_trip(device: str = "cpu") -> dict:
    """Real sandbox round-trip, one task per workflow the locked P5 routes used, plus the
    technical Manual task (an image without annotations: a test fixture, not a model route)."""
    from alce.annotation.v5_cvat import V5TaskPlan
    from alce.object_errors.inference_engine import suggested_action_threshold
    from alce.service.v5_api import V5Service

    started = time.time()
    sandbox = sandbox_client()
    settings = sandbox.settings
    service = V5Service.from_artifacts(device)
    model_version = service.health["final_protocol_sha256"][:8]
    threshold = suggested_action_threshold()
    directory = output_directory() / "round_trip"
    directory.mkdir(parents=True, exist_ok=True)
    chosen = round_trip_images(service)
    results = {}
    for workflow, image_id in chosen.items():
        plan = plan_task(service.payload(image_id), settings, model_version, threshold)
        result = check_task(sandbox, plan, service.image_file(image_id), directory)
        result.update(
            {
                "image_id": image_id,
                "decision": plan.decision,
                "correction_sub_mode": plan.correction_sub_mode,
                "preview": {
                    k: v for k, v in plan.preview().items() if k not in ("boxes", "regions")
                },
            }
        )
        result["passed"] = task_passed(result)
        results[workflow] = result
    # technical Manual fixture: the quick-review image, empty task, never a model route
    fixture_image = chosen.get("quick_review") or next(iter(chosen.values()))
    width, height = service.data.image_size(fixture_image)
    fixture = V5TaskPlan(
        name=settings.technical_manual_task_name,
        image_id=fixture_image,
        workflow="manual",
        decision="technical_fixture",
        correction_sub_mode=None,
        image_size=(width, height),
    )
    manual = check_task(sandbox, fixture, service.image_file(fixture_image), directory)
    manual.update(
        {
            "image_id": fixture_image,
            "technical_fixture": True,
            "note": "test fixture for the empty Manual task mechanics; not a route predicted by "
            "the model and not part of any P5 result or model statistic",
        }
    )
    manual["passed"] = task_passed(manual) and manual["raw_export"]["exported_shapes"] == 0
    report = {
        "version": "v5-p6-cvat-round-trip-2",
        "git_commit": git_commit(),
        "project": settings.sandbox_project_name,
        "project_id": settings.sandbox_project_id,
        "model_version": model_version,
        "annotation_write_path": "CVAT annotations API (labeled shapes), one write per new task",
        "workflows_without_routed_image": sorted(set(WORKFLOW_CONTENT) - set(results)),
        "results": results,
        "technical_manual_task": manual,
        "passed": all(r["passed"] for r in results.values()) and manual["passed"],
        "seconds": round(time.time() - started, 1),
    }
    write_json(report, directory / "round_trip_report.json")
    return report


def run_targeted_flag_check(device: str = "cpu", image_limit: int = 40) -> dict:
    """Why Targeted tasks carry no box flag: the locked bound, every stored final_test box, and
    the engine -> API -> CVAT plan mapping on demo-case images routed to Targeted."""
    from alce.annotation.v5_cvat import V5CvatSettings
    from alce.object_errors.aggregation_engine import ITEM_CANDIDATE, ITEM_PRELABEL, ITEM_REGION
    from alce.object_errors.inference_engine import image_payload, suggested_action_threshold
    from alce.object_errors.targeted_flag_diagnostics import targeted_flag_report
    from alce.service.v5_api import V5Service

    service = V5Service.from_artifacts(device)
    pipeline = service.pipeline
    threshold = suggested_action_threshold()
    boxes = pd.read_parquet(
        resolve_path("experiments") / "v5" / "p5" / "boxes_final_test.parquet",
        columns=[
            "image_id",
            "p_delete",
            "p_resize_given_keep",
            "p_relabel_given_keep",
            "size_bucket",
        ],
    )
    report = targeted_flag_report(
        boxes, pipeline.parameters, pipeline.glance, pipeline.verify, threshold
    )
    frame = service.data.per_image()
    targeted = set(frame.index[frame["route__cost_sensitive"] == "targeted_model"])
    demo = service.demo_cases()
    ordered = [
        case["image_id"]
        for group in demo["groups"].values()
        for kind in ("success", "failure")
        for case in group.get(kind, [])
    ]
    images = [i for i in dict.fromkeys(ordered) if i in targeted]
    images += sorted(targeted - set(images))
    images = images[:image_limit]
    settings = V5CvatSettings.from_configuration()
    mapping = []
    predictions = service.data.predictions()
    for image_id in images:
        width, height = service.data.image_size(image_id)
        sizes = pd.DataFrame({"image_id": [image_id], "width": [width], "height": [height]})
        scored = pipeline.score(predictions[predictions["image_id"] == image_id], sizes)
        flags = scored["prediction"]["flags"]
        engine = {
            kind: sorted(flags.loc[flags["item_kind"] == kind, "item_key"].astype(int))
            for kind in (ITEM_PRELABEL, ITEM_CANDIDATE, ITEM_REGION)
        }
        payload = image_payload(pipeline, scored, image_id)
        payload["image"] = {"width": width, "height": height}  # as V5Service.analyze adds
        api = {
            ITEM_PRELABEL: sorted(b["pred_id"] for b in payload["boxes"] if b["targeted_flag"]),
            ITEM_CANDIDATE: sorted(
                c["pred_id"] for c in payload["missing"]["candidates"] if c["targeted_flag"]
            ),
            ITEM_REGION: sorted(
                r["region_key"] for r in payload["missing"]["regions"] if r["targeted_flag"]
            ),
        }
        plan = plan_task(payload, settings, "check", threshold)
        mapping.append(
            {
                "image_id": image_id,
                "engine_flags": engine,
                "api_flags_equal_engine": api == engine,
                "plan_flagged_boxes": sum(b["flag"] != "none" for b in plan.boxes),
                "plan_regions_equal_flagged_items": len(plan.regions)
                == len(engine[ITEM_CANDIDATE]) + len(engine[ITEM_REGION]),
                "boxes_with_estimated_error_hint": sum(
                    b["suggested_action"] != "keep" for b in payload["boxes"]
                ),
            }
        )
    report["mapping_images"] = len(mapping)
    report["mapping_all_equal"] = all(
        m["api_flags_equal_engine"] and m["plan_regions_equal_flagged_items"] for m in mapping
    )
    report["mapping_flagged_prelabels"] = sum(
        len(m["engine_flags"][ITEM_PRELABEL]) for m in mapping
    )
    report["mapping"] = mapping
    report["conclusion"] = (
        "no pre-label can be flagged under the locked targeted efforts (benefit upper bound "
        f"{report['bound']['benefit_upper_bound_seconds']} s); the API and the CVAT plan carry "
        "the engine flags unchanged"
        if not report["bound"]["a_box_can_be_flagged"] and report["mapping_all_equal"]
        else "check the mapping entries"
    )
    write_json(report, resolve_path("experiments") / "v5" / "p6" / "targeted_flag_check.json")
    return report


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
