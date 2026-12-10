"""Internal HTTP API (PROJECT_PLAN §9.3, step 1): `alce serve` after `pip install -e .[api]`.

    GET  /health            loaded model versions
    POST /predict           multipart image (+ optional image_id, cost_profile) -> §9.3 JSON
    GET  /metrics?split=    stored evaluation report (policy results, estimator metrics,
                            paired comparisons, compute cost, sensitivity summaries)

The engine is loaded once at start-up. Nothing here reads GT: /metrics only serves the reports
that `alce evaluate` and `alce sensitivity` already wrote.
"""

from __future__ import annotations

import io
import json
import re
import tempfile
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from alce.service.inference import InferenceEngine
from alce.service.schema import BinaryPrediction

MAXIMUM_UPLOAD_BYTES = 25 * 1024 * 1024
IMAGE_FORMATS = {"JPEG": ".jpg", "PNG": ".png"}
SplitWithReport = Literal["final_test", "estimator_val", "calibration"]


def safe_image_id(file_name: str | None, fallback: str) -> str:
    stem = Path(file_name or "").stem
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", stem)[:80]
    return cleaned or fallback


def read_metrics(experiments_directory: Path, split: str) -> dict:
    directory = Path(experiments_directory) / split
    results_path = directory / "policy_results.csv"
    if not results_path.is_file():
        raise FileNotFoundError(f"no evaluation for {split}: run `alce evaluate --split {split}`")
    results = pd.read_csv(results_path)
    body: dict = {
        "split": split,
        "policy_results": json.loads(results.to_json(orient="records")),
    }
    report_path = directory / "report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        for key in ("evaluated_at", "estimator_metrics", "paired_comparisons", "compute"):
            body[key] = report.get(key)
        body["locked_variant"] = (report.get("locked_policy") or {}).get("variant")
        body["disclaimer"] = report.get("disclaimer")
    sensitivity = directory / "sensitivity"
    body["sensitivity"] = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(sensitivity.glob("summary_*.json"))
    }
    return body


def create_app(
    engine_loader: Callable[[], InferenceEngine],
    experiments_directory: Path | None = None,
    web_directory: Path | None = None,
    cvat_enabled: bool = False,
    jev_enabled: bool = False,
    binary: bool = False,
    public: bool = False,
    frontend_directory: Path | None = None,
    available_images_only: bool = False,
) -> FastAPI:
    """`engine_loader` runs once at start-up (tests pass an engine with fake models).

    `public` prepares the app for other machines: no CVAT handoff, unlisted visitor uploads,
    capped uploads and Jev calls, optional password (configs/web.yaml `public`).
    `frontend_directory` serves the built React app from the same origin.
    """
    if public and cvat_enabled:
        raise ValueError("CVAT handoff stays local: a public server cannot enable it")
    state: dict = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state["engine"] = engine_loader()
        yield
        state.clear()

    app = FastAPI(
        title="ALCE internal API",
        description="Pre-label quality, simulated correction cost and route for one image.",
        lifespan=lifespan,
    )

    def experiments() -> Path:
        if experiments_directory is not None:
            return Path(experiments_directory)
        from alce.configuration import resolve_path

        return resolve_path("experiments")

    if web_directory is not None:
        from alce.service.jev import WebJevReview
        from alce.service.web import ResearchData, create_web_router, cvat_availability

        web_data = ResearchData(
            Path(web_directory),
            experiments(),
            binary=binary,
            public=public,
            available_images_only=available_images_only,
        )
        jev = WebJevReview(web_data, public=public) if jev_enabled else None
        app.include_router(create_web_router(web_data, cvat_enabled, jev))

    upload_limiter, upload_keep_count, access_code = None, None, False
    if public:
        from alce.configuration import load_configuration
        from alce.service.public import UploadLimiter, install_access_code

        settings = load_configuration("web")["public"]
        upload_limiter = UploadLimiter(
            int(settings["uploads_per_client_per_hour"]), int(settings["uploads_per_hour_total"])
        )
        upload_keep_count = int(settings["upload_keep_count"])
        access_code = install_access_code(app, settings["access_code_environment_variable"])

    @app.get("/health")
    def health() -> dict:
        engine: InferenceEngine = state["engine"]
        return {
            "status": "ok",
            "model_version": engine.model_version,
            "detector_version": engine.detector_version,
            "uses_dinov3": engine.dinov3_runner is not None,
            "experiment_version": "v3" if binary else "legacy",
            "public": public,
            **({"access_code": access_code} if public else {}),
            **(
                {
                    "web_extensions": True,
                    "cvat": cvat_availability(cvat_enabled),
                    "jev": "Disabled"
                    if jev is None
                    else "Configured"
                    if jev.configured()
                    else "Unavailable",
                    "jev_sends_image": jev.settings.send_image if jev is not None else False,
                }
                if web_directory is not None
                else {}
            ),
        }

    def upload_quota(request: Request):
        """Takes a slot of the upload caps; called once the file has passed validation."""
        if upload_limiter is None:
            return None
        from alce.service.web import client_address

        return lambda: upload_limiter.acquire(client_address(request))

    @app.post("/predict", response_model=BinaryPrediction if binary else None)
    def predict(
        request: Request,
        image: Annotated[UploadFile, File(description="JPEG or PNG image")],
        image_id: Annotated[str | None, Form()] = None,
        cost_profile: Annotated[str | None, Form()] = None,
    ) -> dict:
        return predict_upload(image, image_id, cost_profile, quota=upload_quota(request))

    def predict_upload(
        image: UploadFile,
        image_id: str | None,
        cost_profile: str | None,
        web_id: str | None = None,
        quota=None,
    ) -> dict:
        content = image.file.read(MAXIMUM_UPLOAD_BYTES + 1)
        if len(content) > MAXIMUM_UPLOAD_BYTES:
            raise HTTPException(413, "image larger than 25 MB")
        try:
            with Image.open(io.BytesIO(content)) as opened:
                image_format = opened.format
                size = opened.size
                opened.verify()
        except (UnidentifiedImageError, OSError) as error:
            raise HTTPException(400, "not a readable image") from error
        if image_format not in IMAGE_FORMATS:
            raise HTTPException(415, f"only JPEG or PNG, got {image_format}")
        engine: InferenceEngine = state["engine"]
        if image_id and not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", image_id):
            raise HTTPException(400, "invalid image_id")
        identifier = image_id or safe_image_id(image.filename, "uploaded_image")
        if quota is not None:
            quota()  # rejected files above do not count against the visitor
        with tempfile.TemporaryDirectory() as directory:
            # PIL statistics, detector, browser and CVAT must share the same pixel axes.
            # Leave ordinary files byte-for-byte intact. Normalize only oriented inputs.
            with Image.open(io.BytesIO(content)) as decoded:
                if decoded.getexif().get(274, 1) in (2, 3, 4, 5, 6, 7, 8):
                    normalized = ImageOps.exif_transpose(decoded).convert("RGB")
                    size = normalized.size
                    path = Path(directory) / "image.png"
                    normalized.save(path)
                else:
                    path = Path(directory) / ("image" + IMAGE_FORMATS[image_format])
                    path.write_bytes(content)
            try:
                answer = engine.predict(path, identifier, cost_profile)
            except (KeyError, FileNotFoundError) as error:
                raise HTTPException(400, f"unknown cost profile {cost_profile}") from error
            except ValueError as error:  # e.g. a direct estimator asked for another profile
                raise HTTPException(400, str(error)) from error
            if web_id is not None:
                from alce.service.web import persist_prediction, prediction_difficulty

                answer = {
                    **answer,
                    "web_id": web_id,
                    "uses_dinov3": engine.dinov3_runner is not None,
                    **(
                        {"estimated_object_count": answer["estimated_gt_count"]}
                        if binary
                        else prediction_difficulty(answer)
                    ),
                }
                if binary:
                    from alce.service.jev import jev_recommendation

                    low, high = answer["cost_difference_interval_90"]
                    recommended, why = jev_recommendation(
                        answer["assisted_cost_seconds"], answer["manual_cost_seconds"], low, high
                    )
                    answer["jev_recommended"] = recommended
                    answer["jev_recommendation_reason"] = why
                persist_prediction(web_data.uploads, web_id, path, answer, size)
                if upload_keep_count is not None:
                    from alce.service.public import prune_uploads

                    prune_uploads(web_data.uploads, upload_keep_count)
            return answer

    if web_directory is not None:

        @app.post("/web/predict", response_model=BinaryPrediction if binary else None)
        def web_predict(
            request: Request,
            image: Annotated[UploadFile, File(description="JPEG or PNG image")],
            cost_profile: Annotated[str | None, Form()] = None,
        ) -> dict:
            return predict_upload(
                image, None, cost_profile, "upload-" + uuid4().hex, upload_quota(request)
            )

    @app.get("/metrics")
    def metrics(split: SplitWithReport = "final_test") -> dict:
        try:
            if binary:
                report = experiments() / "v3" / split / "report.json"
                if not report.is_file():
                    raise FileNotFoundError(
                        f"no evaluation for {split}: run python -m alce.evaluation.binary_v3"
                    )
                return json.loads(report.read_text(encoding="utf-8"))
            return read_metrics(experiments(), split)
        except FileNotFoundError as error:
            raise HTTPException(404, str(error)) from error

    if frontend_directory is not None:
        from alce.service.public import install_api_prefix, install_frontend

        install_api_prefix(app)
        install_frontend(app, Path(frontend_directory))  # last: catch-all for client routes
    return app
