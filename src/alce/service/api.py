"""Internal HTTP API (PROJECT_PLAN §9.3, step 1): `alce serve` after `pip install -e .[api]`.

    GET  /health            loaded model versions
    POST /predict           multipart image (+ optional image_id, cost_profile) -> §9.3 JSON
    GET  /metrics?split=    stored evaluation report (policy results, estimator metrics,
                            paired comparisons, compute cost, sensitivity summaries)

The engine is loaded once at start-up. Nothing here reads GT: /metrics only serves the reports
that `alce evaluate` and `alce sensitivity` already wrote.
"""

from __future__ import annotations

import json
import re
import tempfile
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from alce.service.inference import InferenceEngine
from alce.service.schema import BinaryPrediction
from alce.service.uploads import (
    read_uploaded_image,
    safe_image_id,
    write_normalized_image,
)

SplitWithReport = Literal["final_test", "estimator_val", "calibration"]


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
) -> FastAPI:
    """`engine_loader` runs once at start-up (tests pass an engine with fake models)."""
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

        web_data = ResearchData(Path(web_directory), experiments(), binary=binary)
        jev = WebJevReview(web_data) if jev_enabled else None
        app.include_router(create_web_router(web_data, cvat_enabled, jev))

    @app.get("/health")
    def health() -> dict:
        engine: InferenceEngine = state["engine"]
        return {
            "status": "ok",
            "model_version": engine.model_version,
            "detector_version": engine.detector_version,
            "uses_dinov3": engine.dinov3_runner is not None,
            "experiment_version": "v3" if binary else "legacy",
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

    @app.post("/predict", response_model=BinaryPrediction if binary else None)
    def predict(
        image: Annotated[UploadFile, File(description="JPEG or PNG image")],
        image_id: Annotated[str | None, Form()] = None,
        cost_profile: Annotated[str | None, Form()] = None,
    ) -> dict:
        return predict_upload(image, image_id, cost_profile)

    def predict_upload(
        image: UploadFile, image_id: str | None, cost_profile: str | None, web_id: str | None = None
    ) -> dict:
        validated = read_uploaded_image(image)
        engine: InferenceEngine = state["engine"]
        if image_id and not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", image_id):
            raise HTTPException(400, "invalid image_id")
        identifier = image_id or safe_image_id(image.filename, "uploaded_image")
        with tempfile.TemporaryDirectory() as directory:
            # PIL statistics, detector, browser and CVAT must share the same pixel axes.
            # Leave ordinary files byte-for-byte intact. Normalize only oriented inputs.
            path, size = write_normalized_image(validated, Path(directory))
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
                persist_prediction(web_data.uploads, web_id, path, answer, size)
            return answer

    if web_directory is not None:

        @app.post("/web/predict", response_model=BinaryPrediction if binary else None)
        def web_predict(
            image: Annotated[UploadFile, File(description="JPEG or PNG image")],
            cost_profile: Annotated[str | None, Form()] = None,
        ) -> dict:
            return predict_upload(image, None, cost_profile, "upload-" + uuid4().hex)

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

    return app
