"""Jev adapter (TypeSafe AI, experimental image input) -> normalized judgments (§6.6).

POST {base_url}/v1/systemone with "Authorization: Bearer <key>" (key only from the environment)
and the image opt-in header. Retries only on 429 / 529 / timeouts / connection errors, with
exponential backoff that honours "retry-after"; any other failure returns status "error:<code>"
and the caller falls back to the base estimate. Outputs are never invented: a failed call has
no judgment values. Latency, token usage and the model version actually answering are logged.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from alce.judges.cache import JudgmentCache, request_hash
from alce.judges.overlay import encode_jpeg_base64, render_overlay
from alce.judges.questions import (
    QUESTION_TEMPLATE_VERSION,
    box_summary,
    build_request_body,
    judgment_fields_for,
    normalize_for,
    required_judgment_fields,
    template_hash,
)

RETRYABLE_STATUS = (429, 529)
# transport(url, headers, body, timeout_seconds) -> (status code, response headers, body bytes)
Transport = Callable[[str, dict, bytes, float], tuple[int, dict, bytes]]


@dataclass(frozen=True)
class JevSettings:
    base_url: str
    endpoint: str
    model: str
    api_key_environment_variable: str
    image_opt_in_header: str
    send_image: bool
    include_base_scores: bool
    timeout_seconds: float
    maximum_retries: int
    backoff_seconds: float
    image_maximum_side: int
    image_jpeg_quality: int
    many_missing_threshold: int
    question_template_version: str = QUESTION_TEMPLATE_VERSION

    @classmethod
    def from_configuration(cls, section: str | None = None) -> JevSettings:
        """Settings of configs/jev.yaml; `section` (e.g. "v3") overrides the top-level keys."""
        from alce.configuration import load_configuration

        values = dict(load_configuration("jev"))
        if section is not None:
            values.update(
                {
                    key: value
                    for key, value in values[section].items()
                    if key in cls.__dataclass_fields__
                }
            )
        many_missing = load_configuration("matching")["many_missing_threshold"]
        names = [
            name
            for name in cls.__dataclass_fields__
            if name != "many_missing_threshold" and name in values
        ]
        return cls(**{name: values[name] for name in names}, many_missing_threshold=many_missing)


def urllib_transport(url: str, headers: dict, body: bytes, timeout: float):
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers or {}), error.read()


class JevClient:
    def __init__(
        self,
        settings: JevSettings,
        cache: JudgmentCache,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.settings = settings
        self.cache = cache
        # looked up at call time so tests can swap the module-level transport
        self.transport = transport or (lambda *arguments: urllib_transport(*arguments))
        self.sleep = sleep

    def _api_key(self) -> str:
        key = os.environ.get(self.settings.api_key_environment_variable)
        if not key:
            raise RuntimeError(
                f"set {self.settings.api_key_environment_variable} in the environment "
                "(never in code or config)"
            )
        return key

    def _post(self, body: dict, with_image: bool) -> tuple[str, dict | None, float]:
        """(status, response json or None, latency ms)."""
        headers = {
            "Authorization": f"Bearer {self._api_key()}",
            "Content-Type": "application/json",
        }
        if with_image:
            headers[self.settings.image_opt_in_header] = "true"
        url = self.settings.base_url.rstrip("/") + self.settings.endpoint
        payload = json.dumps(body).encode()
        start = time.perf_counter()
        status = "error:unknown"
        for attempt in range(self.settings.maximum_retries + 1):
            retry_after = None
            try:
                code, response_headers, content = self.transport(
                    url, headers, payload, self.settings.timeout_seconds
                )
            except TimeoutError:
                status = "timeout"
            except (urllib.error.URLError, ConnectionError, OSError) as error:
                status = f"error:connection:{type(error).__name__}"
            else:
                if code == 200:
                    latency = (time.perf_counter() - start) * 1000
                    try:
                        response = json.loads(content)
                    except (ValueError, UnicodeError):
                        return "error:invalid_json", None, latency
                    if not isinstance(response, dict):
                        return "error:invalid_answers", None, latency
                    return "ok", response, latency
                status = f"error:{code}"
                if code not in RETRYABLE_STATUS:
                    break
                lowered = {key.lower(): value for key, value in response_headers.items()}
                retry_after = lowered.get("retry-after")
            if attempt < self.settings.maximum_retries:
                try:
                    delay = float(retry_after)
                except (TypeError, ValueError):
                    delay = self.settings.backoff_seconds * 2**attempt
                self.sleep(delay)
        return status, None, (time.perf_counter() - start) * 1000

    def judgment_key(self, image_sha256: str, boxes: list[dict], base_scores: dict | None) -> str:
        settings = self.settings
        return request_hash(
            image_sha256,
            boxes,
            template_hash(
                settings.many_missing_threshold,
                settings.send_image,
                settings.question_template_version,
            ),
            settings.model,
            settings.send_image,
            settings.include_base_scores,
            base_scores,
        )

    def stored_answer(self, key: str) -> dict | None:
        """A cached successful answer, or None. Answers missing a required field (cached
        before that check existed) do not count, so the image is asked again."""
        cached = self.cache.get(key)
        if cached is None:
            return None
        required = required_judgment_fields(self.settings.question_template_version)
        judgments = cached.get("normalized_judgments") or {}
        if any(judgments.get(field) is None for field in required):
            return None
        return cached

    def evaluate(
        self,
        image_id: str,
        image_path: Path,
        image_sha256: str,
        boxes_xyxy,
        class_ids,
        confidences,
        base_scores: dict | None = None,
    ) -> dict:
        settings = self.settings
        boxes = box_summary(boxes_xyxy, class_ids, confidences)
        sent_scores = base_scores if settings.include_base_scores else None
        key = self.judgment_key(image_sha256, boxes, sent_scores)
        cached = self.stored_answer(key)
        if cached is not None:
            result = {**cached, "image_id": image_id, "from_cache": True}
            if cached["image_id"] != image_id:
                self.cache.append(result)
            return result
        image_base64, image_size = None, None
        if settings.send_image:
            with Image.open(image_path) as image:
                image_size = image.size
                overlay = render_overlay(image, boxes_xyxy, class_ids, settings.image_maximum_side)
            image_base64 = encode_jpeg_base64(overlay, settings.image_jpeg_quality)
        body = build_request_body(
            settings.model,
            boxes,
            settings.many_missing_threshold,
            image_base64,
            base_scores=sent_scores,
            image_size=image_size,
            template_version=settings.question_template_version,
        )
        status, response, latency = self._post(body, with_image=image_base64 is not None)
        record = {
            "request_hash": key,
            "image_id": image_id,
            "status": status,
            "requested_model": settings.model,
            "version": (response or {}).get("model"),
            "latency_ms": round(latency, 1),
            "token_usage": (response or {}).get("usage"),
            "send_image": settings.send_image,
            "include_base_scores": settings.include_base_scores,
            "question_template_version": settings.question_template_version,
        }
        fields = judgment_fields_for(settings.question_template_version)
        try:
            judgments = normalize_for(
                settings.question_template_version, (response or {}).get("answers")
            )
        except ValueError:
            record["status"] = "error:invalid_answers"
            judgments = dict.fromkeys(fields)
        if record["status"] == "ok" and all(value is None for value in judgments.values()):
            record["status"] = "error:empty_answers"
        required = required_judgment_fields(settings.question_template_version)
        if record["status"] == "ok" and any(judgments.get(field) is None for field in required):
            record["status"] = "error:incomplete_answers"
        record["normalized_judgments"] = (
            judgments if record["status"] == "ok" else dict.fromkeys(fields)
        )
        self.cache.append(record)
        return {**record, "from_cache": False}
