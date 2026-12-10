"""Optional local frontend endpoints for stored offline evidence and routed CVAT handoff."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
from functools import cached_property, lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

from alce.annotation.uploaded_batch import read_batch, save_batch, send_batch_to_cvat
from alce.configuration import load_configuration, read_environment_file, resolve_path
from alce.data.prepare import relocate_image_paths
from alce.data.schema import BDD_CLASSES
from alce.matching.taxonomy import MatchingParameters, classify_operations
from alce.routing.binary import ROUTES as BINARY_ROUTES
from alce.routing.policy import REASON_ACCEPT, REASON_MANUAL_CHEAPER, REASON_POSITIVE_SAVING
from alce.service.jev import WebJevReview
from alce.service.schema import density_fields
from alce.simulator.cost import ground_truth_count_from_operations

LOG = logging.getLogger(__name__)
OPS = ("add", "delete", "resize", "relabel")
ROUTES = ("ACCEPT", "CORRECTION", "MANUAL")
LEVELS = ("EASY", "MEDIUM", "HARD")
SPLIT = "final_test"
REASONS = {
    "ASSISTED_LOWER_COST": "Reviewing the image with pre-labels has the lower estimated cost.",
    "MANUAL_LOWER_COST": "Labeling from scratch has the lower estimated cost.",
    "EQUAL_COST_MANUAL": "The estimated costs are equal. Label from scratch.",
    REASON_ACCEPT: "The pre-label meets the configured quality and risk policy.",
    REASON_POSITIVE_SAVING: (
        "Estimated correction savings exceed the routing margin. "
        "Retain the pre-label and review the expected errors."
    ),
    REASON_MANUAL_CHEAPER: "Correction savings fall below the routing margin. Label from scratch.",
}
ERROR_KINDS = {
    "keep": "correct",
    "delete": "false positive",
    "resize": "localization",
    "relabel": "classification",
    "resize+relabel": "classification",
}
SORT_COLUMNS = {
    "id": "image_id",
    "difficulty": "difficulty",
    "quality": "quality",
    "effort": "effort",
    "correction": "cost_correction",
    "manual": "cost_manual",
    "savings": "savings",
    "route": "route",
}
UNSYNCED = {"status": "NOT_SYNCED"}


def scalar(value):
    if pd.isna(value) or isinstance(value, float) and not np.isfinite(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


@lru_cache(maxsize=1)
def difficulty_config() -> tuple[int, float, float]:
    config = load_configuration("web")["difficulty"]
    return (
        int(config["saturation_box_count"]),
        float(config["medium_threshold"]),
        float(config["hard_threshold"]),
    )


def difficulty_fields(n_pred, n_add, n_delete) -> dict:
    """Estimate scene density from predicted correction operations, for one image or a batch."""
    limit, medium, hard = difficulty_config()
    count = ground_truth_count_from_operations(
        n_pred, np.asarray(n_add, dtype=float), np.asarray(n_delete, dtype=float)
    )
    count = np.where(np.isfinite(count), np.maximum(count, 0), np.nan)
    score = np.minimum(1.0, count / limit)
    level = np.select(
        [score < medium, score < hard, np.isfinite(score)],
        np.asarray(LEVELS, dtype=object),
        default=None,
    )
    fields = {"estimated_object_count": count, "difficulty": score, "level": level}
    return (
        {key: scalar(value.item()) for key, value in fields.items()} if score.ndim == 0 else fields
    )


def prediction_difficulty(answer: dict) -> dict:
    errors = answer["expected_errors"]
    return difficulty_fields(answer["n_predictions"], errors.get("add"), errors.get("delete"))


def cvat_availability(enabled: bool) -> str:
    if not enabled:
        return "Disabled"
    from importlib.util import find_spec

    read_environment_file()
    configured = os.environ.get("ALCE_CVAT_ACCESS_TOKEN") or (
        os.environ.get("ALCE_CVAT_USERNAME") and os.environ.get("ALCE_CVAT_PASSWORD")
    )
    return "Configured" if configured and find_spec("cvat_sdk") else "Unavailable"


def persist_prediction(
    directory: Path, key: str, path: Path, answer: dict, size: tuple[int, int]
) -> None:
    stored = directory / key
    stored.mkdir(parents=True)
    try:
        image_name = f"{key}{path.suffix}"
        (stored / image_name).write_bytes(path.read_bytes())
        save_batch(
            stored,
            {
                "image": image_name,
                "answer": answer,
                "width": size[0],
                "height": size[1],
            },
        )
    except Exception:
        (stored / f"{key}{path.suffix}").unlink(missing_ok=True)
        stored.rmdir()
        raise


def _boxes(rows: pd.DataFrame, prediction: bool = False) -> list[dict]:
    return [
        {
            "label": BDD_CLASSES[int(r.class_id)],
            "xyxy": [float(r.x1), float(r.y1), float(r.x2), float(r.y2)],
            **({"confidence": scalar(r.confidence)} if prediction else {}),
        }
        for r in rows.itertuples()
    ]


class ResearchData:
    def __init__(
        self,
        directory: Path,
        experiments: Path,
        binary: bool = False,
        public: bool = False,
        available_images_only: bool = False,
    ):
        self.directory = directory
        self.binary = binary
        # Public servers keep each visitor's uploads unlisted (reachable only by their random id)
        # and may ship a demo bundle with only part of the BDD images.
        self.public = public
        self.available_images_only = available_images_only
        self.experiments = (experiments / "v3" if binary else experiments) / SPLIT
        self.uploads = directory / "web_uploads"
        self.batches = directory / "uploaded_batches"
        self.cvat_lock = Lock()
        self.assignments_file = self.batches / "web_assignments.json"
        self.jev_routes_file = directory / "jev" / "web_routes.json"

    @cached_property
    def catalog(self) -> pd.DataFrame:
        decision_root = self.experiments.parent if self.binary else self.directory / "decisions"
        decision_path = decision_root / f"decisions_{SPLIT}.parquet"
        manifest_path = self.directory / "manifests" / "manifest.parquet"
        decisions = pd.read_parquet(decision_path)
        manifest = pd.read_parquet(manifest_path)
        manifest = manifest[manifest["split"] == SPLIT]
        folders = {
            split: resolve_path(f"bdd_images_{split}")
            for split in manifest["official_split"].unique()
        }
        manifest = relocate_image_paths(manifest, folders)
        frame = decisions.merge(manifest, on="image_id", validate="one_to_one").set_index(
            "image_id", drop=False
        )
        frame = frame.assign(
            **difficulty_fields(frame["n_pred"], frame["expected_add"], frame["expected_delete"])
        )
        if self.binary:
            from alce.data.prepare import file_sha256

            report = json.loads((self.experiments / "report.json").read_text(encoding="utf-8"))
            if (
                set(frame.index) != set(manifest.image_id)
                or len(frame) != len(decisions)
                or not decisions["model_version"].eq(report["model_version"]).all()
                or not decisions["cost_profile"].eq(report["cost_profile"]).all()
                or (
                    report.get("decision_sha256")
                    and file_sha256(decision_path) != report["decision_sha256"]
                )
                or (
                    report.get("provenance")
                    and file_sha256(manifest_path) != report["provenance"]["manifest_sha256"]
                )
            ):
                raise ValueError("V3 catalog and evaluation artifacts disagree")
            frame = frame.assign(
                **density_fields(frame["estimated_object_count"], report["density"]["scale"])
            )
            frame["uses_dinov3"] = "dinov3" in report["variant"]
        if self.available_images_only:
            frame = frame[frame["path"].map(lambda path: Path(path).is_file())]
        ratio = frame["cost_correction"] / frame["cost_manual"].where(frame["cost_manual"] > 0)
        frame["effort"] = ratio.clip(0, 1)
        frame["savings"] = 1 - ratio
        return frame

    @cached_property
    def evidence(self) -> pd.DataFrame:
        path = (
            self.experiments.parent / f"oracle_{SPLIT}.parquet"
            if self.binary
            else self.directory / "targets" / "targets.parquet"
        )
        targets = pd.read_parquet(path).set_index("image_id")
        return self.catalog.join(
            targets.drop(
                columns=["quality", "n_pred", "cost_profile", "oracle_route_v3"], errors="ignore"
            ),
            how="inner",
        )

    @cached_property
    def predictions(self) -> pd.DataFrame:
        predictions = pd.read_parquet(self.directory / "predictions" / SPLIT)
        return predictions[predictions["is_prelabel"]].set_index("image_id").sort_index()

    @cached_property
    def truth(self) -> pd.DataFrame:
        return (
            pd.read_parquet(self.directory / "targets" / "ground_truth.parquet")
            .set_index("image_id")
            .sort_index()
        )

    def assignments(self) -> dict:
        if not self.assignments_file.exists():
            return {}
        return json.loads(self.assignments_file.read_text(encoding="utf-8"))

    def jev_routes(self) -> dict:
        if self.binary:
            return {}
        try:
            return json.loads(self.jev_routes_file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}

    def save_jev_route(self, image_id: str, model: str, route: str | None) -> None:
        routes = self.jev_routes()
        if route is None:
            if image_id not in routes:
                return
            del routes[image_id]
        else:
            routes[image_id] = {"model": model, "route": route}
        self.jev_routes_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.jev_routes_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(routes), encoding="utf-8")
        temporary.replace(self.jev_routes_file)

    def cvat_status(self, image_id: str, assignments: dict) -> dict:
        group = assignments.get(image_id)
        if not group:
            return UNSYNCED
        cvat = read_batch(self.batches / group).get("cvat")
        if not cvat:
            return UNSYNCED
        mapping = next((row for row in cvat["images"] if row["image_id"] == image_id), None)
        if not mapping:
            return UNSYNCED
        task, job = mapping["task_id"], mapping["job_id"]
        return {
            "status": "SYNCED",
            **(
                {"workflowStatus": mapping["business_status"]}
                if self.binary and "business_status" in mapping
                else {}
            ),
            "taskId": task,
            "jobId": job,
            "url": f"{cvat['url']}/tasks/{task}/jobs/{job}",
        }

    def uploaded_keys(self) -> list[str]:
        if self.public:
            return []
        keys = [
            path.parent.name for path in sorted(self.uploads.glob("*/batch.json"), reverse=True)
        ]
        if self.binary:
            keys = [
                key for key in keys if self.upload(key)["answer"].get("experiment_version") == "v3"
            ]
        return keys

    def upload(self, image_id: str) -> dict:
        if not re.fullmatch(r"upload-[a-f0-9]{32}", image_id):
            raise HTTPException(404, "Image not found.")
        try:
            return read_batch(self.uploads / image_id)
        except FileNotFoundError as error:
            raise HTTPException(404, "Image not found.") from error

    def asset(self, image_id: str) -> Path:
        if image_id.startswith("upload-"):
            upload = self.upload(image_id)
            path = self.uploads / image_id / upload["image"]
        else:
            catalog = self.catalog
            if image_id not in catalog.index:
                raise HTTPException(404, "Image not found.")
            path = Path(catalog.at[image_id, "path"])
        if not path.is_file():
            raise HTTPException(
                404, "Image file is unavailable. Check the configured BDD100K paths."
            )
        return path

    def item(
        self, row: pd.Series, cvat: dict, details: bool = False, jev_route: dict | None = None
    ) -> dict:
        key = row["image_id"]
        applied = jev_route is not None and jev_route["model"] == row["model_version"]
        low, high = scalar(row["delta_low"]), scalar(row["delta_high"])
        reason = str(row["reason"])
        triggered = bool(row["called_jev"])
        jev_reason = str(row["jev_status"]).replace("_", " ")
        cost = {
            "quality": scalar(row["quality"]),
            "correction": scalar(row["cost_correction"]),
            "manual": scalar(row["cost_manual"]),
            "risk": scalar(row["p_bad"]),
            "route": jev_route["route"] if applied else row["route"],
        }
        url = f"/web/assets/{key}"
        item = {
            "id": key,
            "url": url,
            "thumbnail": url + "?thumbnail=true",
            "width": int(row["width"]),
            "height": int(row["height"]),
            "model": row["model_version"],
            "source": "upload" if key.startswith("upload-") else "bdd100k",
            "experimentVersion": scalar(row.get("experiment_version")),
            "costProfile": scalar(row.get("cost_profile")),
            "effortRatio": cost["correction"] / cost["manual"]
            if cost["correction"] is not None and cost["manual"]
            else None,
            "weather": scalar(row["weather"]) or "Unknown",
            "time": scalar(row["time_of_day"]) or "Unknown",
            "scene": scalar(row["scene"]) or "Unknown",
            "latency": scalar(row.get("latency")),
            "predictedBoxCount": scalar(row["n_pred"]),
            "estimatedObjectCount": scalar(row["estimated_object_count"]),
            "difficulty": scalar(row["difficulty"]),
            "level": scalar(row["level"]),
            "effort": scalar(row["effort"]),
            "estimate": cost,
            "baseRoute": row["route"],
            "routingSource": "jev" if applied else "base",
            "operations": {op: scalar(row[f"expected_{op}"]) for op in OPS},
            "intervalKind": "delta",
            "reasonCodes": ["JEV_MANUAL_SELECTION" if applied else reason],
            "explanation": "The reviewer selected the route proposed by Jev."
            if applied
            else REASONS.get(reason, f"The stored routing policy selected {row['route']}."),
            "uncertainty": "Unavailable"
            if low is None or high is None
            else "Cost comparison crosses zero"
            if low <= 0 <= high
            else "Cost comparison excludes zero",
            "jev": {"triggered": triggered, "reason": jev_reason, **self.jev_hint(row)},
            "trace": [
                {
                    "step": step,
                    "state": "Skipped"
                    if not triggered and step in ("Jev", "Fusion Model")
                    else "Completed",
                    **({"detail": jev_reason} if step == "Jev" else {}),
                }
                for step in (
                    "Image",
                    "YOLO26s"
                    if (self.binary or key.startswith("upload-")) and not row.get("uses_dinov3")
                    else "YOLO26s + DINOv3",
                    "LightGBM",
                    "Uncertainty Gate",
                    "Jev",
                    "Fusion Model",
                    "Decision Engine",
                )
                if step != "Uncertainty Gate" or self.binary or not key.startswith("upload-")
            ],
            "predictions": [],
            "cvat": cvat,
        }
        if low is not None and high is not None:
            item["interval"] = [low, high]
        if details:
            self.overlays(key, item)
        return item

    def jev_recommended(self, frame: pd.DataFrame) -> pd.Series:
        from alce.service.jev import jev_recommendation

        return pd.Series(
            [
                jev_recommendation(*values)[0]
                for values in frame[
                    ["cost_correction", "cost_manual", "delta_low", "delta_high"]
                ].itertuples(index=False)
            ],
            index=frame.index,
            dtype=bool,
        )

    def jev_hint(self, row: pd.Series) -> dict:
        """V3: whether a Jev second opinion is recommended for this image (never a route)."""
        if not self.binary:
            return {}
        from alce.service.jev import jev_recommendation

        recommended, reason = jev_recommendation(
            row["cost_correction"], row["cost_manual"], row["delta_low"], row["delta_high"]
        )
        return {"recommended": recommended, "recommendationReason": reason}

    def prelabels(self, image_id: str) -> list[dict]:
        if image_id.startswith("upload-"):
            answer = self.upload(image_id)["answer"]
            return [
                {"label": b["class_name"], "xyxy": b["box_xyxy"], "confidence": b.get("confidence")}
                for b in answer["prelabels"]
            ]
        return _boxes(self.predictions.loc[image_id:image_id], prediction=True)

    def overlays(self, image_id: str, item: dict) -> None:
        if image_id.startswith("upload-"):
            item["predictions"] = self.prelabels(image_id)
            return
        predictions = self.predictions.loc[image_id:image_id]
        item["predictions"] = _boxes(predictions, prediction=True)
        try:
            proxy = self.evidence.loc[image_id]
            truth = self.truth.loc[image_id:image_id]
        except (FileNotFoundError, KeyError):
            return
        item["groundTruth"] = _boxes(truth)
        coords = ["x1", "y1", "x2", "y2"]
        matched = classify_operations(
            predictions[coords],
            predictions["class_id"].to_numpy(),
            truth[coords],
            truth["class_id"].to_numpy(),
            MatchingParameters.from_configuration(),
        )
        item["errors"] = [
            {"box": box, "kind": ERROR_KINDS[op]}
            for box, op in zip(item["predictions"], matched.prediction_operations, strict=True)
        ] + [
            {"box": item["groundTruth"][index], "kind": "missing"}
            for index in matched.added_ground_truth
        ]
        item["proxy"] = {
            "operations": {op: int(proxy[f"n_{op}"]) for op in OPS},
            "correction": float(proxy["proxy_corr"]),
            "manual": float(proxy["proxy_manual"]),
            "route": proxy["oracle_route_v3" if self.binary else "oracle_route"],
        }

    def uploaded_row(self, key: str) -> pd.Series:
        upload = self.upload(key)
        p = upload["answer"]
        if self.binary and p.get("experiment_version") != "v3":
            raise HTTPException(404, "Image not found.")
        corr, manual = p["proxy_correction_seconds"], p["proxy_manual_seconds"]
        ratio = corr / manual if manual and corr is not None else None
        low, high = p["proxy_delta_interval_90"]
        return pd.Series(
            {
                "image_id": key,
                "width": upload["width"],
                "height": upload["height"],
                "weather": "Unknown",
                "time_of_day": "Unknown",
                "scene": "Unknown",
                "n_pred": p["n_predictions"],
                **prediction_difficulty(p),
                "model_version": p["model_version"],
                "experiment_version": p.get("experiment_version"),
                "cost_profile": p.get("cost_profile"),
                "latency": sum(p["timings_ms"].values()),
                "uses_dinov3": p.get("uses_dinov3"),
                "quality": p["quality_score"],
                "cost_correction": corr,
                "cost_manual": manual,
                "effort": min(1, ratio) if ratio is not None else None,
                "savings": 1 - ratio if ratio is not None else None,
                "p_bad": p["p_bad"],
                "delta_low": low,
                "delta_high": high,
                "route": p["route"],
                "reason": p["reason"],
                "called_jev": p["jev_called"],
                "jev_status": p["jev_status"],
                **{f"expected_{op}": p["expected_errors"][op] for op in OPS},
            }
        )

    def handoff(self, ids: list[str]) -> dict:
        with self.cvat_lock:
            assignments = self.assignments()
            existing = {assignments[i] for i in ids if i in assignments}
            if existing:
                remaining = [key for key in ids if key not in assignments]
                if any(
                    self.cvat_status(key, assignments)["status"] != "SYNCED"
                    for key in ids
                    if key in assignments
                ):
                    if len(existing) != 1 or remaining:
                        raise HTTPException(
                            409,
                            "Retry the original CVAT selection before merging batches.",
                        )
                    original = next(iter(existing))
                    original_ids = sorted(
                        key for key, group in assignments.items() if group == original
                    )
                    if original_ids != ids:
                        raise HTTPException(409, "Retry the complete original CVAT selection.")
                    send_batch_to_cvat(self.batches / original)
                    return {key: self.cvat_status(key, assignments) for key in ids}
                if not remaining:
                    return {key: self.cvat_status(key, assignments) for key in ids}
            else:
                remaining = ids

            sources = []
            jev_routes = self.jev_routes()
            for key in remaining:
                path = self.asset(key)
                row = self.uploaded_row(key) if key.startswith("upload-") else self.catalog.loc[key]
                item = self.item(row, UNSYNCED, jev_route=jev_routes.get(key))
                item["predictions"] = (
                    [] if item["estimate"]["route"] == "MANUAL" else self.prelabels(key)
                )
                sources.append((path, item))

            batch_id = "web-" + hashlib.sha256("\n".join(remaining).encode()).hexdigest()[:19]
            directory = self.batches / batch_id
            directory.mkdir(parents=True, exist_ok=True)
            images = []
            for path, item in sources:
                name = item["id"] + path.suffix
                (directory / name).write_bytes(path.read_bytes())
                images.append(
                    {
                        "image_id": item["id"],
                        "stored_name": name,
                        "width": item["width"],
                        "height": item["height"],
                        "answer": {
                            "route": item["estimate"]["route"],
                            "model_version": item["model"],
                            "prelabels": [
                                {"class_name": box["label"], "box_xyxy": box["xyxy"]}
                                for box in item["predictions"]
                            ],
                        },
                    }
                )
            save_batch(
                directory,
                {"id": batch_id, "images": images, "finished": True, "workflow": "routed"},
            )
            assignments.update({key: batch_id for key in remaining})
            temp = self.assignments_file.with_suffix(".tmp")
            temp.write_text(json.dumps(assignments), encoding="utf-8")
            temp.replace(self.assignments_file)
            send_batch_to_cvat(directory)
            return {key: self.cvat_status(key, assignments) for key in ids}


class Handoff(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=100)


@lru_cache(maxsize=128)
def thumbnail_bytes(path: Path, modified: int) -> bytes:
    del modified  # Cache key changes when the underlying image changes.
    with Image.open(path) as original:
        original.thumbnail((384, 216))
        buffer = io.BytesIO()
        original.convert("RGB").save(buffer, "JPEG", quality=80)
    return buffer.getvalue()


def client_address(request: Request) -> str:
    """Client for per-visitor caps (the daily Jev budget and the server-wide upload cap are
    the hard limits).

    X-Forwarded-For is never read here: callers can write it. uvicorn replaces the socket
    address with the forwarded one only when the connection comes from a proxy listed in
    `alce serve --trusted-proxies` (ALCE_TRUSTED_PROXIES)."""
    return request.client.host if request.client else "unknown"


class JevReviewRequest(BaseModel):
    confirmed: Literal[True]


class JevRouteRequest(BaseModel):
    review_id: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")] | None


def create_web_router(
    data: ResearchData, cvat_enabled: bool, jev: WebJevReview | None = None
) -> APIRouter:
    router = APIRouter(prefix="/web")

    def catalog() -> pd.DataFrame:
        try:
            return data.catalog
        except FileNotFoundError as error:
            raise HTTPException(
                404,
                "Offline manifest or decisions missing. Upload an image or build the artifacts.",
            ) from error
        except ValueError as error:
            raise HTTPException(
                409, "Offline evaluation artifacts disagree. Rebuild the report."
            ) from error

    def image_row(image_id: str) -> pd.Series:
        if image_id.startswith("upload-"):
            return data.uploaded_row(image_id)
        frame = catalog()
        if image_id not in frame.index:
            raise HTTPException(404, "Image not found.")
        return frame.loc[image_id]

    @router.get("/images")
    def browse(
        page: int = Query(0, ge=0),
        size: int = Query(12, ge=1, le=100),
        sort: str = "",
        desc: bool = False,
        search: str = "",
        level: str = "",
        route: str = "",
        weather: str = "",
        time: str = "",
        scene: str = "",
        jev: str = "",
        cvat: str = "",
        qualityMin: float = 0,
        qualityMax: float = 1,
        effortMin: float = 0,
        effortMax: float = 1,
    ) -> dict:
        keys = data.uploaded_keys()
        try:
            frame = catalog()
        except HTTPException:
            if not keys:
                raise
            frame = pd.DataFrame()
        if keys:
            uploads = pd.DataFrame([data.uploaded_row(key) for key in keys]).set_index(
                "image_id", drop=False
            )
            frame = uploads if frame.empty else pd.concat([uploads, frame])
        options = {
            key: sorted(frame[column].dropna().unique().tolist())
            for key, column in {
                "weather": "weather",
                "time": "time_of_day",
                "scene": "scene",
            }.items()
        }
        jev_routes = data.jev_routes()
        active_routes = {
            key: selection["route"]
            for key, selection in jev_routes.items()
            if key in frame.index and frame.at[key, "model_version"] == selection["model"]
        }
        effective_route = frame["route"]
        if active_routes:
            effective_route = (
                frame["image_id"].map(active_routes).astype("string").fillna(frame["route"])
            )
        mask = frame["image_id"].str.contains(search.strip(), case=False, regex=False)
        if route:
            if route not in (BINARY_ROUTES if data.binary else ROUTES):
                raise HTTPException(422, "Unsupported route filter.")
            mask &= effective_route.eq(route)
        for column, value in {
            "level": level,
            "weather": weather,
            "time_of_day": time,
            "scene": scene,
        }.items():
            if value:
                mask &= frame[column].eq(value)
        if jev == "Recommended":
            if not data.binary:  # the recommendation rule exists only for the V3 cost comparison
                raise HTTPException(422, "The Jev recommendation filter needs the V3 workflow.")
            mask &= data.jev_recommended(frame)
        elif jev:
            mask &= frame["called_jev"].eq(jev == "Triggered")
        for column, minimum, maximum in (
            ("quality", qualityMin, qualityMax),
            ("effort", effortMin, effortMax),
        ):
            if minimum != 0 or maximum != 1:
                mask &= frame[column].between(minimum, maximum)
        result = frame.loc[mask]
        assignments = data.assignments()
        if cvat:
            synced = {
                key
                for key in assignments
                if data.cvat_status(key, assignments)["status"] == "SYNCED"
            }
            result = result[result.index.isin(synced) == (cvat == "SYNCED")]
        if sort == "route":
            order = effective_route.loc[result.index].sort_values(ascending=not desc, kind="stable")
            result = result.loc[order.index]
        elif sort in SORT_COLUMNS:
            result = result.sort_values(SORT_COLUMNS[sort], ascending=not desc, kind="stable")
        return {
            "items": [
                data.item(row, data.cvat_status(key, assignments), jev_route=jev_routes.get(key))
                for key, row in result.iloc[page * size : (page + 1) * size].iterrows()
            ],
            "total": len(result),
            "options": options,
        }

    @router.get("/images/{image_id}")
    def image(image_id: str) -> dict:
        return data.item(
            image_row(image_id),
            data.cvat_status(image_id, data.assignments()),
            details=True,
            jev_route=data.jev_routes().get(image_id),
        )

    @router.get("/assets/{image_id}")
    def asset(image_id: str, thumbnail: bool = False):
        path = data.asset(image_id)
        if thumbnail:
            return Response(
                content=thumbnail_bytes(path, path.stat().st_mtime_ns),
                media_type="image/jpeg",
                headers={"Cache-Control": "private, max-age=3600"},
            )
        return FileResponse(
            path, media_type="image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        )

    @router.get("/overview")
    def overview() -> dict:
        frame = catalog()
        sample = frame.sample(n=min(len(frame), 180), random_state=12)
        return {
            "difficulty": [
                {"level": level, "count": int(frame["level"].eq(level).sum())} for level in LEVELS
            ],
            "scatter": [data.item(row, UNSYNCED) for _, row in sample.iterrows()],
        }

    @router.post("/cvat/send")
    def handoff(body: Handoff) -> dict:
        if data.public or cvat_availability(cvat_enabled) != "Configured":
            raise HTTPException(503, "CVAT handoff is disabled or missing SDK credentials.")
        try:
            return data.handoff(sorted(set(body.ids)))
        except HTTPException:
            raise
        except Exception as error:
            LOG.warning("CVAT web handoff failed (%s)", type(error).__name__)
            raise HTTPException(
                502,
                "CVAT did not confirm handoff. Check connectivity and retry the same selection.",
            ) from error

    @router.get("/evaluation")
    def evaluation() -> dict:
        if data.binary:
            try:
                return json.loads((data.experiments / "report.json").read_text(encoding="utf-8"))
            except FileNotFoundError as error:
                raise HTTPException(404, "no evaluation for final_test") from error
        return research_report(data)

    @router.post("/jev/{image_id}")
    def review_with_jev(image_id: str, body: JevReviewRequest, request: Request) -> dict:
        # Require a JSON request so a cross-site form cannot trigger a paid call on localhost.
        if request.headers.get("content-type", "").split(";", 1)[0].strip() != "application/json":
            raise HTTPException(415, "Jev review requires JSON.")
        if jev is None:
            raise HTTPException(503, "Jev review is disabled.")
        return jev.review(image_id, client_address(request))

    @router.post("/jev/{image_id}/route")
    def set_jev_route(image_id: str, body: JevRouteRequest, request: Request) -> dict:
        if data.binary or data.public:
            raise HTTPException(409, "Jev routing is available only in the historical workflow.")
        if request.headers.get("content-type", "").split(";", 1)[0].strip() != "application/json":
            raise HTTPException(415, "Jev review requires JSON.")
        if body.review_id is not None and jev is None:
            raise HTTPException(503, "Jev review is disabled.")
        with data.cvat_lock:
            if image_id in data.assignments():
                raise HTTPException(409, "CVAT handoff has already started for this image.")
            row = image_row(image_id)
            route = (
                jev.reviewed_route(image_id, body.review_id) if body.review_id is not None else None
            )
            data.save_jev_route(image_id, row["model_version"], route)
            return {"route": route or row["route"], "routingSource": "jev" if route else "base"}

    return router


def research_report(data: ResearchData) -> dict:
    directory = data.experiments
    report_path = directory / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    variant = (report.get("locked_policy") or {}).get("variant")
    result: dict = {}
    try:
        frame = data.evidence
    except FileNotFoundError:
        frame = pd.DataFrame()
    if not frame.empty:
        frame = frame.assign(
            absolute_error=(frame["proxy_corr"] - frame["cost_correction"]).abs(),
            correct=frame["route"].eq(frame["oracle_route"]),
            actual_route_cost=np.select(
                [
                    frame["route"].eq("MANUAL"),
                    frame["route"].eq("CORRECTION"),
                    frame["bad"].astype(bool),
                ],
                [
                    frame["proxy_manual"],
                    frame["proxy_corr"],
                    np.minimum(frame["proxy_corr"], frame["proxy_manual"])
                    * load_configuration("cost_profiles")["false_acceptance_penalty_factor"],
                ],
                default=0,
            ),
        )

        def segment(group: str, rows: pd.DataFrame) -> dict:
            accepted = rows[rows["route"].eq("ACCEPT")]
            manual = rows["proxy_manual"].sum()
            return {
                "group": group,
                "count": len(rows),
                "mae": scalar(rows["absolute_error"].mean()),
                "saved": scalar(1 - rows["actual_route_cost"].sum() / manual)
                if manual > 0
                else None,
                "accuracy": scalar(rows["correct"].mean()),
                "risk": scalar(accepted["bad"].mean()),
            }

        paired = frame[["proxy_corr", "cost_correction"]].dropna()
        sample = paired.sample(n=min(300, len(paired)), random_state=17)
        residual = paired["proxy_corr"] - paired["cost_correction"]
        result.update(
            {
                "fit": {
                    "mae": scalar(residual.abs().mean()),
                    "rmse": scalar(np.sqrt((residual**2).mean())),
                    "spearman": scalar(
                        paired["proxy_corr"].corr(paired["cost_correction"], method="spearman")
                    ),
                },
                "proxy": [
                    {
                        "id": key,
                        "actual": float(row["proxy_corr"]),
                        "predicted": float(row["cost_correction"]),
                    }
                    for key, row in sample.iterrows()
                ],
                "segments": [segment(level, frame[frame["level"].eq(level)]) for level in LEVELS],
                "domains": [
                    segment("Daytime", frame[frame["time_of_day"].eq("daytime")]),
                    segment("Nighttime", frame[frame["time_of_day"].eq("night")]),
                    segment("Clear", frame[frame["weather"].eq("clear")]),
                    segment("Rainy", frame[frame["weather"].eq("rainy")]),
                    segment("City street", frame[frame["scene"].eq("city street")]),
                    segment("Highway", frame[frame["scene"].eq("highway")]),
                    segment("Low density", frame[frame["n_gt"].lt(15)]),
                    segment("High density", frame[frame["n_gt"].ge(15)]),
                ],
            }
        )
    curves_path = directory / "risk_coverage_curves.csv"
    if curves_path.is_file():
        curves = pd.read_csv(curves_path)
        curves = curves[curves["method"].eq(variant)].dropna(subset=["risk"])
        result["riskCoverage"] = curves[["threshold", "coverage", "risk"]].to_dict("records")
    methods_path = directory / "policy_results.csv"
    if methods_path.is_file():
        methods = pd.read_csv(methods_path).set_index("method")
        result["ablation"] = [
            {
                "name": name,
                "mae": (report.get("estimator_metrics") or {})
                .get(key, {})
                .get("proxy_corr", {})
                .get("mae"),
                "saved": scalar(methods.at[key, "saving_vs_manual_percent"] / 100),
            }
            for key, name in [
                ("B5_operation", "Operations · handcrafted features"),
                ("B6_dinov3_global", "Add DINOv3 global embeddings"),
                ("B7_dinov3_dense", "Add DINOv3 dense embeddings"),
            ]
            if key in methods.index
        ]
    if variant and re.fullmatch(r"[\w-]+", variant):
        profiles_path = directory / "sensitivity" / f"profiles_{variant}.csv"
        if profiles_path.is_file():
            profiles = pd.read_csv(profiles_path)
            profiles = profiles[profiles["scenario"].eq("density_scan")].set_index("profile")
            result["profiles"] = [
                {
                    "profile": label,
                    **{op: float(profiles.at[key, op]) for op in OPS},
                    "stability": None,
                    "saved": scalar(profiles.at[key, "saving_vs_manual_percent"] / 100),
                }
                for key, label in [
                    ("fast", "Fast"),
                    ("base_v1", "Standard"),
                    ("careful", "Careful"),
                ]
                if key in profiles.index
            ]
    return result
