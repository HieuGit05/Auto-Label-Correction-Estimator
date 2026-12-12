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


def run_apply_schema() -> dict:
    """Add alce_* attributes and the region label to the SIMULATED sandbox project only."""
    sandbox = sandbox_client()
    before = sandbox.preflight()
    changes = sandbox.apply_schema()
    after = sandbox.preflight()
    report = {
        "applied_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "project": sandbox.settings.sandbox_project_name,
        "changes_requested": changes,
        "schema_ready_before": before.get("schema_ready"),
        "schema_ready_after": after.get("schema_ready"),
        "labels_after": after.get("sandbox_labels"),
    }
    write_json(report, output_directory() / "schema_applied.json")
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


def expected_boxes(plan, file_name: str) -> pd.DataFrame:
    from alce.annotation.formats import rectangle_points

    width, height = plan.image_size
    rows = []
    for box in plan.boxes:
        x1, y1, x2, y2 = rectangle_points(box["xyxy"], width, height)
        rows.append(
            {
                "file_name": file_name,
                "class_name": box["class_name"],
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            }
        )
    return pd.DataFrame(rows, columns=["file_name", "class_name", "x1", "y1", "x2", "y2"])


def run_round_trip(device: str = "cpu") -> dict:
    """Real sandbox round-trip: create (or reuse) one task per routed workflow, export, compare
    coordinates and classes, re-run creation (idempotency), strip ALCE metadata."""
    from alce.annotation.formats import read_cvat_image_annotations
    from alce.object_errors.inference_engine import suggested_action_threshold
    from alce.service.v5_api import V5Service

    sandbox = sandbox_client()
    settings = sandbox.settings
    service = V5Service.from_artifacts(device)
    model_version = service.health["final_protocol_sha256"][:8]
    threshold = suggested_action_threshold()
    directory = output_directory() / "round_trip"
    results = {}
    for workflow, image_id in round_trip_images(service).items():
        payload = service.bdd_image(image_id, evaluation=False)
        plan = plan_task(payload, settings, model_version, threshold)
        image_path = service.image_file(image_id)
        first = sandbox.create_task(plan, image_path)
        second = sandbox.create_task(plan, image_path)  # idempotency: reuse, import nothing
        raw = sandbox.export_xml(plan.name, directory)
        final = strip_alce_metadata(raw, settings)
        (directory / f"{plan.name}.final.xml").write_text(final, encoding="utf-8")
        exported = read_cvat_image_annotations(final)
        from alce.annotation.formats import compare_round_trip

        comparison = compare_round_trip(
            expected_boxes(plan, image_path.name),
            exported,
            settings.round_trip_tolerance_pixels,
        )
        raw_boxes = read_cvat_image_annotations(raw)
        results[workflow] = {
            "image_id": image_id,
            "decision": plan.decision,
            "preview": {k: v for k, v in plan.preview().items() if k not in ("boxes", "regions")},
            "first_call": first,
            "second_call": second,
            "idempotent": second["task_id"] == first["task_id"]
            and not second["created"]
            and second["shapes_imported"] == 0,
            "raw_export_region_boxes": int(
                (raw_boxes["class_name"] == settings.region_label).sum()
            ),
            "raw_export_has_alce_metadata": contains_alce_metadata(raw, settings),
            "final_export_has_alce_metadata": contains_alce_metadata(final, settings),
            "final_export_classes": sorted(exported["class_name"].unique()),
            "coordinates_and_classes": comparison,
        }
    report = {
        "version": "v5-p6-cvat-round-trip-1",
        "git_commit": git_commit(),
        "project": settings.sandbox_project_name,
        "model_version": model_version,
        "workflows_without_routed_image": sorted(set(WORKFLOW_CONTENT) - set(results)),
        "results": results,
        "passed": all(
            r["idempotent"]
            and r["coordinates_and_classes"]["passed"]
            and not r["final_export_has_alce_metadata"]
            for r in results.values()
        ),
    }
    write_json(report, directory / "round_trip_report.json")
    return report


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
