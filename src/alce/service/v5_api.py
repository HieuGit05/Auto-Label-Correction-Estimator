"""V5 P6 API: the locked object-centric pipeline for one image (`alce v5-serve`).

    GET  /v5/health                     engine, manifest and artifact versions
    POST /v5/predict                    upload -> YOLO26s -> locked pipeline (Inference Mode)
    GET  /v5/images                     final_test images with GT-free P5 predictions (paged)
    GET  /v5/images/{id}?evaluation=    one final_test image (cached P5 detector output); with
                                        evaluation=true a GT-derived block is attached AFTER the
                                        inference answer is complete (Evaluation Mode)
    GET  /v5/images/{id}/file           the image file (final_test or an upload)
    GET  /v5/demo-cases                 P5 demo cases (success and failure, unfiltered)
    GET  /v5/report                     the P5 final evaluation report (met and unmet criteria)
    GET  /v5/research                   six research comparisons against baselines (read-only)
    POST /v5/batches                    upload images -> one analysed batch (batch-first flow)
    POST /v5/batches/sample             the declared final_test demo sample (or chosen ids)
    GET  /v5/batches                    batches, newest first
    GET  /v5/batches/{id}?target=       v5-qc plan of the batch (pooled as in the protocol)
    GET  /v5/batches/{id}/cvat?target=  CVAT group tasks of the plan (no write) + their status
    POST /v5/batches/{id}/cvat?target=  create / reuse the group tasks (--cvat-write only)
    POST /v5/batches/{id}/cvat/export?target=  final export without alce_* metadata
    GET  /v5/cases                      representative cases (GT-free) and, in Evaluation
                                        Mode, mispredicted cases (GT-derived)
    GET  /v5/cvat/status                read-only CVAT preflight (server, auth, sandbox schema)
    GET  /v5/cvat/group-tasks           ALCE group tasks of the sandbox, live state (read-only)
    GET  /v5/cvat/preview/{id}          legacy P5 single-image task (research baseline)
    POST /v5/cvat/tasks/{id}            create / reuse the sandbox task (--cvat-write only)
    GET  /v5/cvat/tasks/{id}/status     job stage / state
    POST /v5/cvat/tasks/{id}/export-final  export without alce_* metadata

Inference never reads ground truth. Evaluation Mode reads the P5 outputs and the final_test
supervision tables through `final_test_access` for display only; nothing is tuned. Every
second is a simulated annotation cost estimate, never a measured human annotation time.
"""

from __future__ import annotations

import copy
import json
import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from alce.service.uploads import read_uploaded_image, write_normalized_image

UPLOAD_PREFIX = "upload-"
IMAGE_ID_PATTERN = re.compile(r"[A-Za-z0-9_.-]{1,96}")
BDD_IMAGE_SIZE = (1280, 720)
CACHE_SIZE = 64
OPERATIONS = {
    "add": "observed__add_count",
    "delete": "observed__delete_count",
    "resize": "observed__resize_count",
    "relabel": "observed__relabel_count",
    "duplicate": "observed__duplicate_count",
    "ground_truth_objects": "observed__ground_truth_count",
}
WORKFLOW_QUANTITIES = (
    "annotation_workload",
    "residual_errors",
    "residual_critical_errors",
    "decision_objective",
)
CATALOG_COLUMNS = [
    "image_id",
    "prelabel_count",
    "decision",
    "correction_sub_mode",
    "route__cost_sensitive",
    "predicted_effort_score",
    "predicted_effort_level_original",
    "predicted_correction_cost",
]
DEMO_GROUPS_ADDED_IN_P6 = ("sparse_good",)


def _number(value) -> float | None:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    if isinstance(value, int | float | np.number):
        value = float(value)
        return round(value, 6) if np.isfinite(value) else None
    return None


def _text(value) -> str | None:
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


class P5Data:
    """Lazy, cached access to the P5 artifacts, the cached final_test detector output and (for
    Evaluation Mode only) the final_test GT tables."""

    def __init__(self, experiments: Path) -> None:
        self.directory = Path(experiments) / "v5" / "p5"
        self._lock = threading.RLock()  # loaders may read other cached tables
        self._values: dict = {}

    def _cached(self, name: str, loader: Callable):
        with self._lock:
            if name not in self._values:
                self._values[name] = loader()
            return self._values[name]

    def per_image(self) -> pd.DataFrame:
        return self._cached(
            "per_image",
            lambda: pd.read_parquet(self.directory / "per_image_final_test.parquet").set_index(
                "image_id"
            ),
        )

    def qc_final(self) -> pd.DataFrame:
        """Per-image results of the one v5-qc final run (predicted columns are GT-free;
        realized / oracle columns are GT-derived and shown in Evaluation Mode only)."""
        return self._cached(
            "qc_final",
            lambda: pd.read_parquet(
                self.directory.parent / "qc_final" / "per_image_final_test.parquet"
            ).set_index("image_id"),
        )

    def demo(self) -> dict:
        return self._cached(
            "demo",
            lambda: json.loads((self.directory / "demo_cases.json").read_text(encoding="utf-8")),
        )

    def report(self) -> dict:
        return self._cached(
            "report",
            lambda: json.loads(
                (self.directory / "final_evaluation_report.json").read_text(encoding="utf-8")
            ),
        )

    def manifest(self) -> pd.DataFrame:
        from alce.object_errors.commands import _read_manifest

        return self._cached("manifest", lambda: _read_manifest().set_index("image_id"))

    def predictions(self) -> pd.DataFrame:
        from alce.object_errors.commands import FINAL_TEST
        from alce.pipeline import load_predictions

        return self._cached("predictions", lambda: load_predictions(FINAL_TEST))

    def membership(self) -> pd.DataFrame:
        from alce.configuration import load_configuration
        from alce.object_errors.final_evaluation import _project_root

        source = load_configuration("v5/p5_amendments")["amendments"][
            "challenge_membership_source"
        ]["file"]
        return self._cached("membership", lambda: pd.read_parquet(_project_root() / source))

    def evaluation_tables(self) -> dict:
        """final_test supervision tables and GT boxes (offline evaluation display only)."""
        from alce.object_errors.commands import (
            FINAL_TEST,
            _read_ground_truth,
            final_test_access,
            load_supervision_tables,
        )

        def load() -> dict:
            with final_test_access("P6 Evaluation Mode display (read-only, nothing tuned)"):
                tables = load_supervision_tables(FINAL_TEST)
            ids = set(self.per_image().index)
            truth = _read_ground_truth()
            return {
                "prelabel_errors": tables["prelabel_errors"],
                "missing_objects": tables["missing_objects"],
                "ground_truth": truth[truth["image_id"].isin(ids)],
            }

        return self._cached("evaluation_tables", load)

    def has_image(self, image_id: str) -> bool:
        return image_id in self.per_image().index

    def image_path(self, image_id: str) -> Path:
        from alce.object_errors.commands import local_image_path

        return local_image_path(self.manifest().loc[image_id, "path"])

    def image_size(self, image_id: str) -> tuple[int, int]:
        row = self.manifest().loc[image_id]
        return int(row["width"]), int(row["height"])


def evaluation_block(data: P5Data, image_id: str, decisions: dict) -> dict:
    """GT-derived comparison of one final_test image, built from the locked P5 run."""
    from alce.data.schema import bdd_class_name

    row = data.per_image().loc[image_id]
    tables = data.evaluation_tables()
    errors = tables["prelabel_errors"]
    errors = errors[errors["image_id"] == image_id]
    missing = tables["missing_objects"]
    missing_keys = set(missing.loc[missing["image_id"] == image_id, "gt_box_index"].astype(int))
    truth = tables["ground_truth"]
    truth = truth[truth["image_id"] == image_id].sort_values("box_index")
    membership = data.membership()
    groups = sorted(
        membership.loc[
            (membership["image_id"] == image_id) & (membership["variant_id"] == "natural"),
            "group",
        ].unique()
    )
    route = str(row["route__cost_sensitive"])
    oracle = str(row["route__oracle"])

    def realized(workflow: str, quantity: str):
        column = f"realized__{workflow}__{quantity}"
        return _number(row[column]) if column in row.index else None

    def true_kind(box: pd.Series) -> str:
        if bool(box["needs_delete"]):
            return "duplicate" if bool(box["is_duplicate"]) else "delete"
        kinds = [k for k in ("resize", "relabel") if bool(box[f"needs_{k}"])]
        return "+".join(kinds) if kinds else "correct"

    return {
        "ground_truth_derived": True,
        "source": "locked P5 run on final_test (experiments/v5/p5) and final_test GT tables",
        "challenge_groups": groups,
        "operations": {
            name: _number(row[column]) for name, column in OPERATIONS.items() if column in row
        },
        "effort": {
            "effort_score": _number(row["observed_effort_score"]),
            "level": _text(row["observed_effort_level"]),
            "correction_ratio": _number(row["observed_correction_ratio"]),
        },
        "correction_cost": _number(row["realized__correction_cost"]),
        "prediction_quality_score": _number(row["observed__prediction_quality_score"]),
        "workflows": [
            {
                "workflow": workflow,
                **{quantity: realized(workflow, quantity) for quantity in WORKFLOW_QUANTITIES},
            }
            for workflow in ("quick_review", "targeted_model", "full_review", "manual")
        ],
        "decision": {
            "recommended_workflow": route,
            "oracle_workflow": oracle,
            "oracle_decision": decisions.get(oracle),
            "realized_objective_recommended": realized(route, "decision_objective"),
            "realized_objective_oracle": realized(oracle, "decision_objective"),
            "regret": _number(
                row[f"realized__{route}__decision_objective"]
                - row[f"realized__{oracle}__decision_objective"]
            ),
            "realized_residual_critical_errors_recommended": realized(
                route, "residual_critical_errors"
            ),
        },
        "boxes": [
            {
                "pred_id": int(box["pred_id"]),
                "true_kind": true_kind(box),
                "is_matched": bool(box["is_matched"]),
                "iou": _number(box["iou"]),
                "ground_truth_class": None
                if pd.isna(box["gt_class_id"])
                else bdd_class_name(int(box["gt_class_id"])),
            }
            for _, box in errors.sort_values("pred_id").iterrows()
        ],
        "ground_truth_boxes": [
            {
                "box_index": int(box["box_index"]),
                "class_name": bdd_class_name(int(box["class_id"])),
                "xyxy": [_number(box[c]) for c in ("x1", "y1", "x2", "y2")],
                "missed_by_prelabels": int(box["box_index"]) in missing_keys,
            }
            for _, box in truth.iterrows()
        ],
    }


class V5Service:
    """Pipeline, detector and data, shared by every request (one image at a time)."""

    def __init__(
        self,
        pipeline,
        detector,
        data: P5Data,
        uploads: Path,
        health: dict,
        cvat_factory: Callable | None = None,
        cvat_writes: bool = False,
    ) -> None:
        self.pipeline = pipeline
        self.detector = detector
        self.data = data
        self.uploads = Path(uploads)
        self.health = health
        self.cvat_factory = cvat_factory
        self.cvat_writes = cvat_writes
        self._lock = threading.Lock()
        self._cvat_lock = threading.Lock()
        self._cache: OrderedDict[str, dict] = OrderedDict()
        from alce.service.v5_batches import BatchStore

        self.batches = BatchStore(self.uploads.parent / "batches")

    @classmethod
    def from_artifacts(cls, device: str = "cpu", cvat_writes: bool = False) -> V5Service:
        from alce.configuration import resolve_path
        from alce.detectors.infer import PredictionSettings, YoloDetector
        from alce.object_errors.inference_engine import LockedPipeline, read_serving_manifest
        from alce.object_errors.serving_artifacts import verify_serving_manifest
        from alce.service.inference import yolo_device_of

        manifest = read_serving_manifest()
        verified = verify_serving_manifest(manifest)
        pipeline = LockedPipeline.from_artifacts(device, manifest["region_grid"])
        weights = resolve_path("models") / "detector" / "yolo26s_bdd" / "weights" / "best.pt"
        detector = YoloDetector(
            weights, PredictionSettings.from_configuration(), yolo_device_of(device)
        )
        health = {
            "schema_version": "v5-serving-1",
            "device": device,
            "detector_version": detector.detector_version,
            "manifest_git_commit": manifest["git_commit"],
            "final_protocol_sha256": manifest["final_protocol_sha256"],
            "verified_files": verified["verified_files"],
            "region_grid": manifest["region_grid"],
            "selected_heads": pipeline.locked["selected_heads"],
            "cost_profile": pipeline.parameters.profile_name,
            "penalty_factor_lambda": pipeline.parameters.penalty_factor,
            "decision_protocol": None
            if pipeline.quality_constrained is None
            else {
                "version": pipeline.quality_constrained["version"],
                "primary_target": pipeline.quality_constrained["primary_target"],
                "targets": sorted(pipeline.quality_constrained["targets"], key=float),
                "multiplier_mode": pipeline.quality_constrained["multiplier_mode"],
            },
        }

        def cvat_factory():
            from alce.annotation.v5_cvat_commands import sandbox_client

            return sandbox_client()

        return cls(
            pipeline,
            detector,
            P5Data(resolve_path("experiments")),
            resolve_path("data") / "derived" / "v5" / "p6" / "uploads",
            health,
            cvat_factory,
            cvat_writes,
        )

    # -- inference --

    def analyze(self, predictions: pd.DataFrame, image_id: str, size: tuple[int, int]) -> dict:
        from alce.object_errors.inference_engine import image_payload

        sizes = pd.DataFrame({"image_id": [image_id], "width": [size[0]], "height": [size[1]]})
        rows = predictions[predictions["image_id"] == image_id]
        with self._lock:
            scored = self.pipeline.score(rows, sizes)
            payload = image_payload(self.pipeline, scored, image_id)
        payload["image"] = {"width": size[0], "height": size[1]}
        if tuple(size) != BDD_IMAGE_SIZE:
            payload["input_note"] = (
                f"image size {size[0]} x {size[1]} differs from the BDD100K training size "
                "1280 x 720; the locked heads were not validated on other sizes"
            )
        return payload

    def predict_upload(self, image: UploadFile) -> dict:
        validated = read_uploaded_image(image)
        upload_id = UPLOAD_PREFIX + uuid4().hex
        directory = self.uploads / upload_id
        directory.mkdir(parents=True)
        path, size = write_normalized_image(validated, directory)
        with self._lock:
            predictions = self.detector([path], [upload_id])[0]
        payload = self.analyze(predictions, upload_id, size)
        payload["source"] = {
            "kind": "upload",
            "detector_version": self.detector.detector_version,
            "detector_run": "live",
        }
        predictions.to_parquet(directory / "predictions.parquet", index=False)
        (directory / "payload.json").write_text(json.dumps(payload), encoding="utf-8")
        return payload

    def bdd_image(self, image_id: str, evaluation: bool) -> dict:
        if not self.data.has_image(image_id):
            raise KeyError(image_id)
        payload = self._cache.get(image_id)
        if payload is None:
            payload = self.analyze(
                self.data.predictions(), image_id, self.data.image_size(image_id)
            )
            predictions = self.data.predictions()
            versions = predictions.loc[predictions["image_id"] == image_id, "detector_version"]
            payload["source"] = {
                "kind": "final_test",
                "detector_version": None if versions.empty else str(versions.iloc[0]),
                "detector_run": "cached P5 detector output (same rows the P5 evaluation used)",
            }
            self._cache[image_id] = payload
            while len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)
        payload = copy.deepcopy(payload)
        if evaluation:
            # appended after the inference answer is complete: nothing above reads GT
            payload["mode"] = "evaluation"
            payload["evaluation"] = evaluation_block(self.data, image_id, self.pipeline.decisions)
            protocol = getattr(self.pipeline, "quality_constrained", None)
            if protocol is not None:
                from alce.object_errors.quality_constrained_protocol import protocol_menu
                from alce.service.v5_batches import evaluation_quality_constrained

                payload["evaluation"]["quality_constrained"] = evaluation_quality_constrained(
                    self.data.qc_final().loc[image_id], protocol_menu(protocol), protocol["targets"]
                )
        return payload

    def upload(self, upload_id: str) -> dict:
        path = self.uploads / upload_id / "payload.json"
        if not path.is_file():
            raise KeyError(upload_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def image_file(self, image_id: str) -> Path:
        if image_id.startswith(UPLOAD_PREFIX):
            files = sorted((self.uploads / image_id).glob("image.*"))
            if not files:
                raise KeyError(image_id)
            return files[0]
        if not self.data.has_image(image_id):
            raise KeyError(image_id)
        path = self.data.image_path(image_id)
        if not path.is_file():
            raise FileNotFoundError(path.name)
        return path

    # -- CVAT (SIMULATED sandbox only; credentials stay on the server) --

    def payload(self, image_id: str) -> dict:
        if image_id.startswith(UPLOAD_PREFIX):
            return self.upload(image_id)
        return self.bdd_image(image_id, evaluation=False)

    def cvat(self):
        if self.cvat_factory is None:
            raise RuntimeError("CVAT is not configured for this server")
        return self.cvat_factory()

    def cvat_plan(self, image_id: str):
        from alce.annotation.v5_cvat import plan_task
        from alce.object_errors.inference_engine import suggested_action_threshold

        sandbox = self.cvat()
        model_version = str(self.health.get("final_protocol_sha256", "unknown"))[:8]
        plan = plan_task(
            self.payload(image_id), sandbox.settings, model_version, suggested_action_threshold()
        )
        return sandbox, plan

    def cvat_status(self) -> dict:
        try:
            report = self.cvat().preflight()
            report["connected"] = True
        except Exception as error:  # shown on the page, never hidden
            report = {"connected": False, "error": f"{type(error).__name__}: {str(error)[:200]}"}
        report["writes_enabled"] = self.cvat_writes
        return report

    def cvat_preview(self, image_id: str) -> dict:
        sandbox, plan = self.cvat_plan(image_id)
        return {**plan.preview(), "task": sandbox.task_status(plan.name)}

    def cvat_create(self, image_id: str) -> dict:
        if not self.cvat_writes:
            raise PermissionError("CVAT writes are disabled (start with --cvat-write)")
        sandbox, plan = self.cvat_plan(image_id)
        with self._cvat_lock:
            return sandbox.create_task(plan, self.image_file(image_id))

    def cvat_sync(self, image_id: str) -> dict:
        sandbox, plan = self.cvat_plan(image_id)
        return sandbox.task_status(plan.name)

    def cvat_export_final(self, image_id: str) -> dict:
        from alce.annotation.formats import read_cvat_image_annotations
        from alce.annotation.v5_cvat import contains_alce_metadata, strip_alce_metadata
        from alce.configuration import resolve_path

        sandbox, plan = self.cvat_plan(image_id)
        directory = resolve_path("experiments") / "v5" / "p6" / "cvat" / "exports"
        with self._cvat_lock:
            raw = sandbox.export_xml(plan.name, directory)
        final = strip_alce_metadata(raw, sandbox.settings)
        path = directory / f"{plan.name}.final.xml"
        path.write_text(final, encoding="utf-8")
        boxes = read_cvat_image_annotations(final)
        return {
            "task_name": plan.name,
            "final_file": str(path.relative_to(resolve_path("experiments"))),
            "boxes": len(boxes),
            "classes": sorted(boxes["class_name"].unique()),
            "alce_metadata_removed": not contains_alce_metadata(final, sandbox.settings),
        }

    def cvat_group_tasks(self) -> dict:
        """ALCE group tasks of the sandbox with their source batch (read-only)."""
        from datetime import UTC, datetime

        from alce.annotation.v5_cvat_batch import batch_key, list_group_tasks

        sandbox = self.cvat()
        batches: dict[str, object] = {}
        for batch in self.batches.all():  # newest first: the newest batch owns a shared key
            batches.setdefault(batch_key(batch.image_ids), batch)
        items = []
        for row in list_group_tasks(sandbox):
            batch = batches.get(row["batch_key"])
            items.append(
                {
                    **row,
                    "batch_id": getattr(batch, "batch_id", None),
                    "batch_name": getattr(batch, "name", None),
                }
            )
        return {
            "sandbox_project": sandbox.settings.sandbox_project_name,
            "sandbox_id": sandbox.settings.sandbox_project_id,
            "writes_enabled": self.cvat_writes,
            "synced_at": datetime.now(UTC).isoformat(),
            "items": items,
        }

    # -- batches (batch-first product flow) --

    def protocol(self) -> dict:
        if getattr(self.pipeline, "quality_constrained", None) is None:
            raise RuntimeError("the v5-qc protocol is not locked (alce v5-qc-lock)")
        return getattr(self.pipeline, "quality_constrained", None)

    def batch_limit(self) -> int:
        from alce.service.v5_batches import product_settings

        return int(product_settings()["batches"]["maximum_images"])

    def create_upload_batch(self, images: list[UploadFile], name: str) -> dict:
        if not images or len(images) > self.batch_limit():
            raise ValueError(f"a batch takes 1 to {self.batch_limit()} images")
        ids = [self.predict_upload(image)["image_id"] for image in images]
        batch = self.batches.create(name or f"Lô {len(ids)} ảnh tải lên", ids, "upload")
        return self.batch(batch.batch_id, None)

    def create_sample_batch(self, image_ids: list[str] | None, name: str) -> dict:
        from alce.service.v5_batches import demo_sample, product_settings

        if image_ids:
            if len(image_ids) > self.batch_limit():
                raise ValueError(f"a batch takes 1 to {self.batch_limit()} images")
            unknown = [i for i in image_ids if not self.data.has_image(i)]
            if unknown:
                raise KeyError(unknown[0])
            source = "final_test_selection"
        else:
            rule = product_settings()["batches"]["demo_sample"]
            image_ids = demo_sample(
                list(self.data.per_image().index), int(rule["size"]), int(rule["seed"])
            )
            source = "final_test_sample"
        batch = self.batches.create(name or "Lô mẫu BDD100K", list(image_ids), source)
        return self.batch(batch.batch_id, None)

    def batch_payloads(self, batch_id: str) -> tuple:
        batch = self.batches.get(batch_id)
        return batch, [self.payload(image_id) for image_id in batch.image_ids]

    def batch(self, batch_id: str, target: str | None) -> dict:
        from alce.service.v5_batches import batch_view

        protocol = self.protocol()
        target = target or str(protocol["primary_target"])
        batch, payloads = self.batch_payloads(batch_id)
        return batch_view(batch, payloads, protocol, target)

    def batch_list(self) -> dict:
        from dataclasses import asdict

        return {"items": [asdict(batch) for batch in self.batches.all()]}

    def batch_cvat_plans(self, batch_id: str, target: str | None):
        from alce.annotation.v5_cvat_batch import plan_batch_tasks

        protocol = self.protocol()
        target = target or str(protocol["primary_target"])
        sandbox = self.cvat()
        _, payloads = self.batch_payloads(batch_id)
        suffixes = {p["image_id"]: self.image_file(p["image_id"]).suffix for p in payloads}
        plans = plan_batch_tasks(payloads, suffixes, target, sandbox.settings, protocol["version"])
        return sandbox, plans

    def batch_cvat_preview(self, batch_id: str, target: str | None) -> dict:
        sandbox, plans = self.batch_cvat_plans(batch_id, target)
        return {
            "writes_enabled": self.cvat_writes,
            "tasks": [
                {**plan.preview(), "status": sandbox.task_status(plan.name)} for plan in plans
            ],
        }

    def batch_cvat_create(self, batch_id: str, target: str | None) -> dict:
        from alce.annotation.v5_cvat_batch import create_group_task

        if not self.cvat_writes:
            raise PermissionError("CVAT writes are disabled (start with --cvat-write)")
        sandbox, plans = self.batch_cvat_plans(batch_id, target)
        results = []
        with self._cvat_lock:
            for plan in plans:
                paths = {f.image_id: self.image_file(f.image_id) for f in plan.frames}
                results.append(create_group_task(sandbox, plan, paths))
        return {"tasks": results}

    def batch_cvat_export(self, batch_id: str, target: str | None) -> dict:
        from alce.annotation.formats import read_cvat_image_annotations
        from alce.annotation.v5_cvat import contains_alce_metadata, strip_alce_metadata
        from alce.annotation.v5_cvat_batch import compare_group
        from alce.configuration import resolve_path

        sandbox, plans = self.batch_cvat_plans(batch_id, target)
        directory = resolve_path("experiments") / "v5" / "p6" / "cvat" / "exports"
        results = []
        for plan in plans:
            with self._cvat_lock:
                raw = sandbox.export_xml(plan.name, directory)
            final = strip_alce_metadata(raw, sandbox.settings)
            path = directory / f"{plan.name}.final.xml"
            path.write_text(final, encoding="utf-8")
            check = compare_group(plan, raw, sandbox.settings)
            results.append(
                {
                    "task_name": plan.name,
                    "decision": plan.decision,
                    "final_file": str(path.relative_to(resolve_path("experiments"))),
                    "boxes": len(read_cvat_image_annotations(final)),
                    "alce_metadata_removed": not contains_alce_metadata(final, sandbox.settings),
                    "plan_matches_export_before_edits": check["passed"],
                }
            )
        return {"tasks": results}

    def cases(self, evaluation: bool) -> dict:
        from alce.object_errors.quality_constrained_protocol import protocol_menu
        from alce.service.v5_batches import (
            mispredicted_cases,
            product_settings,
            representative_cases,
        )

        settings = product_settings()
        frame = self.data.qc_final()
        result = {
            "rules": settings["cases"],
            "representative": representative_cases(frame, settings),
            "ground_truth_derived": False,
        }
        if evaluation:
            menu = protocol_menu(self.protocol())
            result["mispredicted"] = mispredicted_cases(frame, menu, settings)
            result["ground_truth_derived"] = True
        return result

    # -- research views --

    def catalog(self, decision: str | None, offset: int, limit: int) -> dict:
        frame = self.data.per_image().reset_index()[CATALOG_COLUMNS]
        if decision:
            frame = frame[frame["decision"] == decision]
        page = frame.sort_values("image_id").iloc[offset : offset + limit]
        return {
            "total": len(frame),
            "offset": offset,
            "items": json.loads(page.to_json(orient="records")),
            "note": "GT-free P5 predictions on final_test (locked run, cached detector output)",
        }

    def demo_cases(self) -> dict:
        from alce.object_errors.final_evaluation import _cases_of

        demo = copy.deepcopy(self.data.demo())
        frame = self.data.per_image()
        membership = self.data.membership()
        natural = membership[membership["variant_id"] == "natural"]
        error = (frame["predicted_effort_score"] - frame["observed_effort_score"]).abs()
        columns = [
            "observed_effort_score",
            "predicted_effort_score",
            "decision",
            "route__cost_sensitive",
            "route__oracle",
            "observed__ground_truth_count",
            "prelabel_count",
            "realized__correction_cost",
            "predicted_correction_cost",
        ]
        added = {}
        for group in DEMO_GROUPS_ADDED_IN_P6:
            if group in demo["groups"]:
                continue
            mask = frame.index.isin(set(natural.loc[natural["group"] == group, "image_id"]))
            demo["groups"][group] = _cases_of(
                frame, mask, error, int(demo["rules"]["per_group_cases"]), columns
            )
            added[group] = int(mask.sum())
        demo["added_in_p6"] = {
            "groups": added,
            "note": (
                "Groups missing from the P5 demo list, selected in P6 with the same P5 rule "
                "(smallest / largest |predicted - observed| effort score) on the P5 outputs."
            ),
        }
        demo["ground_truth_derived"] = True
        return demo


def create_v5_app(service_loader: Callable[[], V5Service]) -> FastAPI:
    """`service_loader` runs once at start-up (tests pass a service with fake parts)."""
    state: dict = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state["service"] = service_loader()
        yield
        state.clear()

    app = FastAPI(
        title="ALCE V5 annotation intelligence API",
        description="Object-centric pre-label error estimation, simulated annotation cost "
        "estimate and workflow decision for one image (locked P5 pipeline).",
        lifespan=lifespan,
    )

    def service() -> V5Service:
        return state["service"]

    def checked(image_id: str) -> str:
        if not IMAGE_ID_PATTERN.fullmatch(image_id):
            raise HTTPException(400, "invalid image_id")
        return image_id

    @app.get("/v5/health")
    def health() -> dict:
        return {"status": "ok", **service().health}

    @app.post("/v5/predict")
    def predict(image: Annotated[UploadFile, File(description="JPEG or PNG image")]) -> dict:
        return service().predict_upload(image)

    @app.get("/v5/images")
    def images(
        decision: str | None = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ) -> dict:
        return service().catalog(decision, offset, limit)

    @app.get("/v5/images/{image_id}")
    def image(image_id: str, evaluation: bool = False) -> dict:
        image_id = checked(image_id)
        try:
            if image_id.startswith(UPLOAD_PREFIX):
                if evaluation:
                    raise HTTPException(400, "uploads have no ground truth")
                return service().upload(image_id)
            return service().bdd_image(image_id, evaluation)
        except KeyError as error:
            raise HTTPException(404, "image not found") from error

    @app.get("/v5/images/{image_id}/file")
    def image_file(image_id: str):
        image_id = checked(image_id)
        try:
            return FileResponse(service().image_file(image_id))
        except KeyError as error:
            raise HTTPException(404, "image not found") from error
        except FileNotFoundError as error:
            raise HTTPException(404, "image file is not available locally") from error

    @app.get("/v5/demo-cases")
    def demo_cases() -> dict:
        return service().demo_cases()

    @app.get("/v5/report")
    def report() -> dict:
        return service().data.report()

    @app.get("/v5/research")
    def research() -> dict:
        from alce.configuration import resolve_path
        from alce.service.v5_research import research_evidence

        try:
            return research_evidence(resolve_path("experiments"), resolve_path("models"))
        except FileNotFoundError as error:
            raise HTTPException(404, str(error)) from error

    def cvat_call(action: Callable, image_id: str | None = None):
        try:
            return action(checked(image_id)) if image_id is not None else action()
        except KeyError as error:
            raise HTTPException(404, "image not found") from error
        except PermissionError as error:
            raise HTTPException(403, str(error)) from error
        except FileNotFoundError as error:
            raise HTTPException(404, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error

    def batch_call(action: Callable, *arguments):
        try:
            return action(*arguments)
        except KeyError as error:
            raise HTTPException(404, f"not found: {error}") from error
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        except PermissionError as error:
            raise HTTPException(403, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from error

    def checked_target(target: str | None) -> str | None:
        if target is None:
            return None
        try:
            return str(float(target))
        except ValueError as error:
            raise HTTPException(400, "invalid target") from error

    @app.post("/v5/batches")
    def create_batch(
        images: Annotated[list[UploadFile], File(description="JPEG or PNG images")],
        name: str = "",
    ) -> dict:
        return batch_call(service().create_upload_batch, images, name)

    @app.post("/v5/batches/sample")
    def create_sample_batch(body: dict | None = None) -> dict:
        body = body or {}
        ids = [checked(i) for i in body.get("image_ids") or []]
        return batch_call(service().create_sample_batch, ids or None, str(body.get("name", "")))

    @app.get("/v5/batches")
    def batches() -> dict:
        return service().batch_list()

    @app.get("/v5/batches/{batch_id}")
    def batch(batch_id: str, target: str | None = None) -> dict:
        return batch_call(service().batch, checked(batch_id), checked_target(target))

    @app.get("/v5/batches/{batch_id}/cvat")
    def batch_cvat(batch_id: str, target: str | None = None) -> dict:
        return batch_call(service().batch_cvat_preview, checked(batch_id), checked_target(target))

    @app.post("/v5/batches/{batch_id}/cvat")
    def batch_cvat_create(batch_id: str, target: str | None = None) -> dict:
        return batch_call(service().batch_cvat_create, checked(batch_id), checked_target(target))

    @app.post("/v5/batches/{batch_id}/cvat/export")
    def batch_cvat_export(batch_id: str, target: str | None = None) -> dict:
        return batch_call(service().batch_cvat_export, checked(batch_id), checked_target(target))

    @app.get("/v5/cases")
    def cases(evaluation: bool = False) -> dict:
        return batch_call(service().cases, evaluation)

    @app.get("/v5/cvat/status")
    def cvat_status() -> dict:
        return service().cvat_status()

    @app.get("/v5/cvat/group-tasks")
    def cvat_group_tasks() -> dict:
        return cvat_call(service().cvat_group_tasks)

    @app.get("/v5/cvat/preview/{image_id}")
    def cvat_preview(image_id: str) -> dict:
        return cvat_call(service().cvat_preview, image_id)

    @app.post("/v5/cvat/tasks/{image_id}")
    def cvat_create(image_id: str) -> dict:
        return cvat_call(service().cvat_create, image_id)

    @app.get("/v5/cvat/tasks/{image_id}/status")
    def cvat_sync(image_id: str) -> dict:
        return cvat_call(service().cvat_sync, image_id)

    @app.post("/v5/cvat/tasks/{image_id}/export-final")
    def cvat_export_final(image_id: str) -> dict:
        return cvat_call(service().cvat_export_final, image_id)

    return app
