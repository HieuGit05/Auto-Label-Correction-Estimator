"""Jev question templates and request body (PROJECT_PLAN §6.6).

Each question is a typed Jev question: "noul" returns a 0-1 value, "choice" returns
probabilities over named options. Targets for offline scoring (never sent):
    missing        ADD > 0               many_missing   ADD >= many_missing_threshold
    extra_box      DELETE > 0            localization   RESIZE > 0
    wrong_class    RELABEL > 0           needs_fix      bad
    route          oracle ACCEPT / CORRECTION / MANUAL  (baseline B8 only)
Never sent: GT, targets, oracle route, file names. The image goes in as an asset; the pre-label
is drawn on an overlay with numbered boxes and listed as text.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from alce.data.schema import BDD_CLASSES

QUESTION_TEMPLATE_VERSION = "v1"
IMAGE_REFERENCE = "prelabel_overlay"
JUDGMENT_FIELDS = (
    "p_missing",
    "p_many_missing",
    "p_delete",
    "p_resize",
    "p_relabel",
    "p_bad",
    "p_route_accept",
    "p_route_correction",
    "p_route_manual",
)


def question_set(many_missing_threshold: int, with_image: bool = True) -> dict[str, dict]:
    if with_image:
        scene = f"The image `{IMAGE_REFERENCE}` is a driving scene with machine-made boxes"
    else:
        scene = "No image is attached: judge only from `boxes`, machine-made boxes of a scene"
    task = (
        f"{scene}, numbered as in `boxes`. Annotators label every pedestrian, rider, car, "
        "truck, bus, train, motorcycle, bicycle, traffic light and traffic sign with a tight box."
    )
    return {
        "missing": {
            "type": "noul",
            "instructions": f"{task} Is at least one such object visible but not boxed?",
        },
        "many_missing": {
            "type": "noul",
            "instructions": (
                f"{task} Are {many_missing_threshold} or more such objects visible but not boxed?"
            ),
        },
        "extra_box": {
            "type": "noul",
            "instructions": f"{task} Does any box not contain such an object, or duplicate one?",
        },
        "localization": {
            "type": "noul",
            "instructions": f"{task} Is any box clearly too loose, too tight or shifted?",
        },
        "wrong_class": {
            "type": "noul",
            "instructions": f"{task} Does any box carry the wrong class name?",
        },
        "needs_fix": {
            "type": "noul",
            "instructions": f"{task} Would a careful annotator need to change anything at all?",
        },
        "route": {
            "type": "choice",
            "instructions": f"{task} What is the cheapest correct way to finish this image?",
            "criteria": {
                "accept": "The boxes are already complete and correct.",
                "correction": "Fixing the given boxes is faster than drawing all from scratch.",
                "manual": "The boxes are so poor that drawing everything from scratch is faster.",
            },
        },
    }


def box_summary(
    boxes_xyxy: Sequence[Sequence[float]],
    class_ids: Sequence[int],
    confidences: Sequence[float] | None,
) -> list[dict]:
    summary = []
    for index, (box, class_id) in enumerate(zip(boxes_xyxy, class_ids, strict=True), start=1):
        entry = {
            "id": index,
            "class": BDD_CLASSES[int(class_id)],
            "box_xyxy_pixels": [round(float(value), 1) for value in box],
        }
        if confidences is not None:
            entry["confidence"] = round(float(confidences[index - 1]), 3)
        summary.append(entry)
    return summary


def build_request_body(
    model: str,
    boxes: list[dict],
    many_missing_threshold: int,
    image_base64: str | None,
    image_format: str = "jpg",
    base_scores: dict | None = None,
    image_size: tuple[int, int] | None = None,
    template_version: str = QUESTION_TEMPLATE_VERSION,
) -> dict:
    """Body for POST /v1/systemone. Without an image the judgment is text-only."""
    state: dict = {"boxes": boxes}
    if image_size is not None:
        state["image_size_pixels"] = {"width": image_size[0], "height": image_size[1]}
    if base_scores is not None:
        state["statistical_estimate"] = base_scores
    questions = questions_for(template_version, many_missing_threshold, image_base64 is not None)
    body = {"model": model, "state": state, "questions": questions}
    if image_base64 is not None:
        state[IMAGE_REFERENCE] = IMAGE_REFERENCE  # every asset must be referenced
        body["assets"] = {
            IMAGE_REFERENCE: {"type": "image", "format": image_format, "data_base64": image_base64}
        }
    return body


def template_hash(
    many_missing_threshold: int,
    with_image: bool = True,
    template_version: str = QUESTION_TEMPLATE_VERSION,
) -> str:
    canonical = json.dumps(
        {
            "version": template_version,
            "questions": questions_for(template_version, many_missing_threshold, with_image),
        },
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def normalize_answers(answers: dict) -> dict[str, float | None]:
    """Jev `answers` -> internal judgment fields (None when a question has no answer)."""

    def fields(value) -> dict:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("Jev answer must be an object")
        return value

    def probability(value) -> float | None:
        if value is None:
            return None
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError("Jev probability must be numeric and within [0, 1]")
        return float(value)

    answers = fields(answers)

    def noul(question_id: str) -> float | None:
        return probability(fields(answers.get(question_id)).get("noul"))

    route = fields(fields(answers.get("route")).get("probabilities"))
    return {
        "p_missing": noul("missing"),
        "p_many_missing": noul("many_missing"),
        "p_delete": noul("extra_box"),
        "p_resize": noul("localization"),
        "p_relabel": noul("wrong_class"),
        "p_bad": noul("needs_fix"),
        "p_route_accept": probability(route.get("accept")),
        "p_route_correction": probability(route.get("correction")),
        "p_route_manual": probability(route.get("manual")),
    }


# --- Template v3: counts for the two-route V3 cost model ----------------------------------
# Jev estimates how many of each correction operation the pre-label needs, in count buckets.
# The expected counts go through the same cost formula as the LightGBM estimate, so Jev gives a
# second cost difference in seconds instead of free-form probabilities. Never sent: GT, targets,
# oracle costs, LightGBM estimates (no anchoring by default), file names.
V3_TEMPLATE_VERSION = "v3"
COUNT_BUCKETS = {"none": 0.0, "one_or_two": 1.5, "three_to_five": 4.0, "six_or_more": 8.0}
COUNT_BUCKET_CRITERIA = {
    "none": "Zero.",
    "one_or_two": "One or two.",
    "three_to_five": "Three to five.",
    "six_or_more": "Six or more.",
}
V3_COUNT_QUESTIONS = {
    "add": "How many such objects are clearly visible but have no box at all?",
    "delete": (
        "How many boxes must be deleted because they contain no such object, or duplicate "
        "another box on the same object?"
    ),
    "resize": (
        "How many boxes sit on a real object but are loose, tight or shifted enough that a "
        "careful annotator would redraw them?"
    ),
    "relabel": "How many boxes sit on a real object but carry the wrong class name?",
}
V3_ROUTE_CRITERIA = {
    "assisted": (
        "Checking every given box, deleting wrong ones, fixing the rest and adding missing "
        "objects is faster than drawing everything from scratch."
    ),
    "manual": (
        "The given boxes are so wrong (many extra, duplicated or misplaced boxes) that deleting "
        "them and drawing every object from scratch is faster."
    ),
}
V3_JUDGMENT_FIELDS = (
    *(f"jev_expected_{operation}" for operation in V3_COUNT_QUESTIONS),
    "p_route_assisted",
    "p_route_manual",
)


def question_set_v3(with_image: bool = True) -> dict[str, dict]:
    if with_image:
        scene = f"The image `{IMAGE_REFERENCE}` is a driving scene with machine-made boxes"
    else:
        scene = "No image is attached: judge only from `boxes`, machine-made boxes of a scene"
    task = (
        f"{scene}, numbered as in `boxes`. Annotators label every pedestrian, rider, car, "
        "truck, bus, train, motorcycle, bicycle, traffic light and traffic sign with a tight box."
    )
    questions: dict[str, dict] = {
        f"count_{operation}": {
            "type": "choice",
            "instructions": f"{task} {question}",
            "criteria": dict(COUNT_BUCKET_CRITERIA),
        }
        for operation, question in V3_COUNT_QUESTIONS.items()
    }
    questions["route"] = {
        "type": "choice",
        "instructions": f"{task} Which way finishes this image correctly in less time?",
        "criteria": dict(V3_ROUTE_CRITERIA),
    }
    return questions


def normalize_answers_v3(answers: dict) -> dict[str, float | None]:
    """Jev `answers` of template v3 -> expected operation counts and route probabilities.

    A count question without a full, valid probability set yields None (never a guess)."""
    if answers is None:
        answers = {}
    if not isinstance(answers, dict):
        raise ValueError("Jev answer must be an object")

    def probabilities(question_id: str, options) -> dict[str, float] | None:
        answer = answers.get(question_id)
        if answer is None:
            return None
        if not isinstance(answer, dict):
            raise ValueError("Jev answer must be an object")
        values = answer.get("probabilities")
        if values is None:
            return None
        if not isinstance(values, dict):
            raise ValueError("Jev probabilities must be an object")
        result = {}
        for option in options:
            value = values.get(option)
            if value is None:
                return None
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError("Jev probability must be numeric and within [0, 1]")
            result[option] = float(value)
        total = sum(result.values())
        if total <= 0:
            return None
        return {option: value / total for option, value in result.items()}

    judgments: dict[str, float | None] = {}
    for operation in V3_COUNT_QUESTIONS:
        buckets = probabilities(f"count_{operation}", COUNT_BUCKETS)
        judgments[f"jev_expected_{operation}"] = (
            None
            if buckets is None
            else sum(COUNT_BUCKETS[name] * value for name, value in buckets.items())
        )
    route = probabilities("route", V3_ROUTE_CRITERIA)
    judgments["p_route_assisted"] = None if route is None else route["assisted"]
    judgments["p_route_manual"] = None if route is None else route["manual"]
    return judgments


def questions_for(template_version: str, many_missing_threshold: int, with_image: bool):
    if template_version == V3_TEMPLATE_VERSION:
        return question_set_v3(with_image)
    return question_set(many_missing_threshold, with_image)


def judgment_fields_for(template_version: str) -> tuple[str, ...]:
    return V3_JUDGMENT_FIELDS if template_version == V3_TEMPLATE_VERSION else JUDGMENT_FIELDS


def required_judgment_fields(template_version: str) -> tuple[str, ...]:
    """Fields an answer must fill to count as usable (v3: every operation count)."""
    if template_version == V3_TEMPLATE_VERSION:
        return tuple(f"jev_expected_{operation}" for operation in V3_COUNT_QUESTIONS)
    return ()


def normalize_for(template_version: str, answers) -> dict[str, float | None]:
    if template_version == V3_TEMPLATE_VERSION:
        return normalize_answers_v3(answers)
    return normalize_answers(answers)
