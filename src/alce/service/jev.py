"""Manual Jev reviews from the web UI, separate from the evaluation pipeline.

V3 (default): Jev answers count questions (template v3). Its expected operation counts go through
the same cost formula as the LightGBM estimate, so the page can show a second cost difference in
seconds next to the model's. The V3 route never changes. Jev is recommended only where the
LightGBM comparison is close (configs/jev.yaml `v3`), and public servers cap paid calls.

Legacy (`alce serve --legacy`): three-route question template v1, and the reviewer may apply the
route Jev proposes.
"""

from __future__ import annotations

import math
import os
import time
from collections import deque
from dataclasses import replace
from datetime import UTC, datetime
from functools import cache, cached_property
from threading import Lock
from typing import TYPE_CHECKING

from fastapi import HTTPException

from alce.configuration import load_configuration, read_environment_file
from alce.data.prepare import file_sha256
from alce.data.schema import CLASS_ID_BY_NAME
from alce.judges.cache import JudgmentCache
from alce.judges.jev_adapter import JevClient, JevSettings
from alce.judges.questions import V3_COUNT_QUESTIONS, box_summary

if TYPE_CHECKING:
    from alce.service.web import ResearchData

ERRORS = {
    "error:401": (502, "Jev authentication failed."),
    "error:403": (502, "Jev access was denied."),
    "error:404": (502, "The configured Jev model or endpoint is unavailable."),
    "error:429": (429, "Jev rate limit reached."),
    "timeout": (504, "Jev review timed out."),
}
SIGNALS = ("p_missing", "p_many_missing", "p_delete", "p_resize", "p_relabel", "p_bad")
ROUTES = ("ACCEPT", "CORRECTION", "MANUAL")


@cache
def recommendation_settings() -> tuple[float, bool]:
    section = load_configuration("jev")["v3"]
    return (
        float(section["recommend_when_cost_difference_within_seconds"]),
        bool(section["recommend_when_interval_contains_zero"]),
    )


def jev_recommendation(
    cost_correction, cost_manual, delta_low=None, delta_high=None
) -> tuple[bool, str | None]:
    """Whether a Jev second opinion is worth paying for on this image (V3), and why."""

    def finite(value) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    margin, interval_rule = recommendation_settings()
    assisted, manual = finite(cost_correction), finite(cost_manual)
    low, high = finite(delta_low), finite(delta_high)
    if interval_rule and low is not None and high is not None and low <= 0 <= high:
        return True, "INTERVAL_CONTAINS_ZERO"
    if assisted is not None and manual is not None and abs(manual - assisted) <= margin:
        return True, "CLOSE_COST_COMPARISON"
    return False, None


class CallLimiter:
    """Caps paid Jev calls on a public server: per UTC day overall, per client per hour."""

    def __init__(self, daily_limit: int, per_client_per_hour: int, clock=time.time):
        self.daily_limit = daily_limit
        self.per_client_per_hour = per_client_per_hour
        self.clock = clock
        self.day: str | None = None
        self.calls_today = 0
        self.client_calls: dict[str, deque] = {}
        self.lock = Lock()

    def acquire(self, client: str) -> None:
        with self.lock:
            now = self.clock()
            day = datetime.fromtimestamp(now, UTC).date().isoformat()
            if day != self.day:
                self.day, self.calls_today = day, 0
            if self.calls_today >= self.daily_limit:
                raise HTTPException(429, "The daily Jev budget of this demo is used up.")
            recent = self.client_calls.setdefault(client, deque())
            while recent and now - recent[0] >= 3600:
                recent.popleft()
            if len(recent) >= self.per_client_per_hour:
                raise HTTPException(429, "Jev rate limit reached.")
            recent.append(now)
            self.calls_today += 1

    def release(self, client: str) -> None:
        """Give back a slot taken by `acquire` when no paid call was made."""
        with self.lock:
            recent = self.client_calls.get(client)
            if recent:
                recent.pop()
            if self.calls_today > 0:
                self.calls_today -= 1

    def remaining_today(self) -> int:
        with self.lock:
            today = datetime.fromtimestamp(self.clock(), UTC).date().isoformat()
            used = self.calls_today if today == self.day else 0
            return max(self.daily_limit - used, 0)


def jev_cost_estimate(profile, box_count: int, counts: dict[str, float]) -> dict[str, float]:
    """Jev expected counts -> simulated seconds, with the V3 formula of simulator/cost.py.

    Bucket means can exceed what the boxes allow (e.g. "three to five" extra boxes on an image
    with two boxes), so DELETE is capped at the box count and RESIZE + RELABEL at the boxes left.
    """
    from alce.simulator.cost import correction_cost, manual_cost

    delete = min(counts["delete"], float(box_count))
    kept = float(box_count) - delete
    resize = min(counts["resize"], kept)
    relabel = min(counts["relabel"], max(kept - resize, 0.0))
    add = counts["add"]
    assisted = float(correction_cost(profile, box_count, add, delete, resize, relabel))
    manual = float(manual_cost(profile, max(box_count - delete + add, 0.0)))
    return {
        "add": add,
        "delete": delete,
        "resize": resize,
        "relabel": relabel,
        "assisted": assisted,
        "manual": manual,
        "difference": manual - assisted,
    }


def route_proposal(judgments: dict) -> tuple[dict, str | None]:
    scores = {}
    for route in ROUTES:
        value = judgments.get(f"p_route_{route.lower()}")
        scores[route] = value if isinstance(value, int | float) and 0 <= value <= 1 else None
    if any(value is None for value in scores.values()):
        return scores, None
    first, second, _ = sorted(scores, key=scores.get, reverse=True)
    return scores, first if scores[first] > scores[second] else None


class WebJevReview:
    def __init__(self, data: ResearchData, public: bool = False):
        self.data = data
        self.binary = data.binary
        if self.binary:
            self.settings = JevSettings.from_configuration("v3")
        else:
            self.settings = replace(JevSettings.from_configuration(), maximum_retries=0)
        self.lock = Lock()
        self.limiter = None
        if public:
            section = load_configuration("jev")["v3"]
            self.limiter = CallLimiter(
                int(section["public_daily_call_limit"]),
                int(section["public_calls_per_client_per_hour"]),
            )

    @cached_property
    def client(self) -> JevClient:
        return JevClient(
            self.settings, JudgmentCache(self.data.directory / "jev" / "web_judgments.jsonl")
        )

    def configured(self) -> bool:
        read_environment_file()
        return bool(os.environ.get(self.settings.api_key_environment_variable))

    def model_estimate(self, image_id: str) -> dict:
        """LightGBM numbers of the image (never sent to Jev in V3)."""
        if image_id.startswith("upload-"):
            answer = self.data.upload(image_id)["answer"]
            return {
                "quality": answer["quality_score"],
                "p_bad": answer["p_bad"],
                "assisted": answer["proxy_correction_seconds"],
                "manual": answer["proxy_manual_seconds"],
                "interval": answer["proxy_delta_interval_90"],
                "route": answer["route"],
                "profile": answer.get("cost_profile"),
            }
        row = self.data.catalog.loc[image_id]
        return {
            "quality": row["quality"],
            "p_bad": row["p_bad"],
            "assisted": row["cost_correction"],
            "manual": row["cost_manual"],
            "interval": [row["delta_low"], row["delta_high"]],
            "route": row["route"],
            "profile": row.get("cost_profile"),
        }

    def review_inputs(self, image_id: str) -> tuple:
        try:
            path = self.data.asset(image_id)
            boxes = self.data.prelabels(image_id)
            estimate = self.model_estimate(image_id)
        except (FileNotFoundError, KeyError) as error:
            raise HTTPException(404, "Image or YOLO predictions are unavailable.") from error
        base_scores = {
            name: round(float(estimate[name]), 3)
            for name in ("quality", "p_bad")
            if estimate[name] is not None and 0 <= estimate[name] <= 1
        }
        return (
            path,
            file_sha256(path),
            [box["xyxy"] for box in boxes],
            [CLASS_ID_BY_NAME[box["label"]] for box in boxes],
            [box["confidence"] for box in boxes]
            if all(box.get("confidence") is not None for box in boxes)
            else None,
            base_scores or None,
        )

    def call(self, image_id: str, client_id: str) -> tuple[dict, tuple]:
        if not self.configured():
            raise HTTPException(503, "TypeSafe API key is missing.")
        inputs = self.review_inputs(image_id)
        _, digest, boxes, classes, confidences, base_scores = inputs
        sent_scores = base_scores if self.settings.include_base_scores else None
        key = self.client.judgment_key(
            digest, box_summary(boxes, classes, confidences), sent_scores
        )
        if not self.lock.acquire(blocking=False):
            raise HTTPException(409, "Another Jev review is in progress.")
        try:
            # Stored answers are free; a slot is taken only for a real call, after the lock.
            limited = self.limiter is not None and self.client.stored_answer(key) is None
            if limited:
                self.limiter.acquire(client_id)
            try:
                record = self.client.evaluate(image_id, *inputs)
            except (OSError, ValueError, TypeError, AttributeError) as error:
                if limited:
                    self.limiter.release(client_id)
                raise HTTPException(502, "Jev did not return a usable review.") from error
            if limited and record["status"] != "ok" and not record.get("token_usage"):
                self.limiter.release(client_id)  # rejected or timed out: nothing was billed
        finally:
            self.lock.release()
        if record["status"] != "ok":
            status, detail = ERRORS.get(
                record["status"], (502, "Jev did not return a usable review.")
            )
            raise HTTPException(status, detail)
        return record, inputs

    def review(self, image_id: str, client_id: str = "local") -> dict:
        if self.binary:
            return self.review_v3(image_id, client_id)
        record, _ = self.call(image_id, client_id)
        judgments = record["normalized_judgments"]
        route_scores, proposal = route_proposal(judgments)
        scores = {}
        for key in SIGNALS:
            value = judgments.get(key)
            scores[key] = value if value is not None and 0 <= value <= 1 else None
        if all(value is None for value in (*scores.values(), *route_scores.values())):
            raise HTTPException(502, "Jev did not return a usable review.")
        return {
            "scores": scores,
            "routeScores": route_scores,
            "proposedRoute": proposal,
            "reviewId": record["request_hash"],
            "model": record.get("version") or self.settings.model,
            "latencyMs": record.get("latency_ms"),
            "fromCache": record["from_cache"],
            "sentImage": record["send_image"],
            "manyMissingThreshold": self.settings.many_missing_threshold,
        }

    def review_v3(self, image_id: str, client_id: str) -> dict:
        from alce.routing.binary import cost_route
        from alce.simulator.cost import load_cost_profile

        record, inputs = self.call(image_id, client_id)
        judgments = record["normalized_judgments"]
        counts = {
            operation: judgments.get(f"jev_expected_{operation}")
            for operation in V3_COUNT_QUESTIONS
        }
        if any(value is None for value in counts.values()):
            raise HTTPException(502, "Jev did not return a usable review.")
        estimate = self.model_estimate(image_id)
        profile = load_cost_profile(estimate["profile"] or None)
        jev_cost = jev_cost_estimate(profile, len(inputs[2]), counts)
        jev_route = str(cost_route(jev_cost["assisted"], jev_cost["manual"]))
        recommended, reason = jev_recommendation(
            estimate["assisted"], estimate["manual"], *estimate["interval"]
        )
        model_difference = (
            float(estimate["manual"]) - float(estimate["assisted"])
            if estimate["manual"] is not None and estimate["assisted"] is not None
            else None
        )
        assisted_probability = judgments.get("p_route_assisted")
        manual_probability = judgments.get("p_route_manual")
        return {
            "templateVersion": "v3",
            "expectedOperations": {
                operation: round(jev_cost[operation], 3) for operation in V3_COUNT_QUESTIONS
            },
            "jevCost": {
                "assisted": round(jev_cost["assisted"], 3),
                "manual": round(jev_cost["manual"], 3),
                "difference": round(jev_cost["difference"], 3),
                "route": jev_route,
            },
            "modelCost": {
                "assisted": estimate["assisted"],
                "manual": estimate["manual"],
                "difference": model_difference,
                "route": estimate["route"],
            },
            "agreesWithModel": jev_route == estimate["route"],
            "routeScores": {"AI_ASSISTED": assisted_probability, "MANUAL": manual_probability},
            "recommended": recommended,
            "recommendationReason": reason,
            "routeUnchanged": True,
            "reviewId": record["request_hash"],
            "model": record.get("version") or self.settings.model,
            "latencyMs": record.get("latency_ms"),
            "tokenUsage": record.get("token_usage"),
            "fromCache": record["from_cache"],
            "sentImage": record["send_image"],
            "remainingToday": None if self.limiter is None else self.limiter.remaining_today(),
        }

    def reviewed_route(self, image_id: str, review_id: str) -> str:
        _, digest, boxes, classes, confidences, base_scores = self.review_inputs(image_id)
        key = self.client.judgment_key(
            digest,
            box_summary(boxes, classes, confidences),
            base_scores if self.settings.include_base_scores else None,
        )
        record = self.client.cache.get(key) if key == review_id else None
        if record is None:
            raise HTTPException(409, "Review this image with Jev again before applying its route.")
        _, route = route_proposal(record["normalized_judgments"])
        if route is None:
            raise HTTPException(409, "Jev did not select a definitive route.")
        return route
