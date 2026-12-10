"""Does a Jev second opinion fix V3 routing mistakes? (`python -m alce.evaluation.jev_v3`)

Asks Jev (question template v3, configs/jev.yaml `v3`) about the images of one split where a
review is recommended, then scores, on those images only, three routes against the simulated
oracle costs of experiments/v3/rematched_targets.parquet:

    model    LightGBM costs (the served V3 route)
    jev      costs from Jev's expected operation counts
    average  mean of the two cost differences

Default split is estimator_val: any rule that lets Jev touch the route must be chosen there and
then run once on final_test (`--split final_test --locked`). Calls are capped by `--budget`,
answers are cached in data/jev/jev_v3_<split>.jsonl and reused, failures stay failures.
Never sent to Jev: GT, targets, oracle costs, LightGBM numbers, file names.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from alce.configuration import resolve_path
from alce.data.prepare import file_sha256
from alce.estimators.uncertainty import ConformalInterval
from alce.judges.cache import JudgmentCache
from alce.judges.jev_adapter import JevClient, JevSettings
from alce.judges.questions import V3_COUNT_QUESTIONS
from alce.routing.binary import MANUAL, cost_route, interval_for
from alce.service.jev import jev_cost_estimate, jev_recommendation
from alce.simulator.cost import load_cost_profile

SPLITS = ("estimator_val", "calibration", "final_test")


def v3_estimates(predictions: pd.DataFrame, policy: dict) -> pd.DataFrame:
    """Frozen estimator predictions with the V3 Delta interval, as serving sees them.

    The `delta_low`/`delta_high` written by `train-estimator` come from the legacy CQR fit;
    `binary_v3` refits the interval on `calibration` and the server and the web catalog use
    that one, so the "ask Jev" rule must be applied to it as well.
    """
    return interval_for(predictions, ConformalInterval.from_dict(policy["delta_interval"]))


def recommended_images(predictions: pd.DataFrame) -> pd.DataFrame:
    flags = [
        jev_recommendation(*values)
        for values in predictions[
            ["cost_correction", "cost_manual", "delta_low", "delta_high"]
        ].itertuples(index=False)
    ]
    chosen = predictions.assign(
        recommended=[flag for flag, _ in flags], recommendation_reason=[why for _, why in flags]
    )
    return chosen[chosen["recommended"]].sort_values("image_id")


def score_routes(frame: pd.DataFrame) -> dict:
    """Regret (simulated seconds) of each route against the oracle on the reviewed images."""
    assisted, manual = frame["assisted_cost"].to_numpy(), frame["manual_cost"].to_numpy()
    best = np.minimum(assisted, manual)

    def summary(route: np.ndarray) -> dict:
        paid = np.where(route == MANUAL, manual, assisted)
        regret = paid - best
        return {
            "total_seconds": float(paid.sum()),
            "regret_seconds": float(regret.sum()),
            "mistakes": int((regret > 0).sum()),
            "manual_routes": int((route == MANUAL).sum()),
        }

    model_difference = frame["cost_manual"] - frame["cost_correction"]
    jev_difference = frame["jev_manual"] - frame["jev_assisted"]
    average = (model_difference + jev_difference) / 2
    oracle = cost_route(assisted, manual)
    return {
        "images": len(frame),
        "oracle_manual": int((oracle == MANUAL).sum()),
        "model": summary(cost_route(frame["cost_correction"], frame["cost_manual"])),
        "jev": summary(cost_route(frame["jev_assisted"], frame["jev_manual"])),
        # average > 0 means AI_ASSISTED is cheaper; ties go to MANUAL as in cost_route
        "average": summary(np.where(average > 0, "AI_ASSISTED", MANUAL)),
        "count_mae": {
            operation: float(
                (frame[f"jev_expected_{operation}"] - frame[f"n_{operation}"]).abs().mean()
            )
            for operation in V3_COUNT_QUESTIONS
        },
    }


def run(
    split: str, budget: int, locked: bool = False, image_side: int | None = None, client=None
) -> dict:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if split == "final_test" and not locked:
        raise ValueError("final_test is scored once with a locked rule: pass --locked")
    from alce.pipeline import load_manifest

    policy = json.loads(
        (resolve_path("models") / "policy" / "binary_v3.json").read_text(encoding="utf-8")
    )
    variant = policy["variant"]
    profile = load_cost_profile(policy["cost_profile"])
    predictions = pd.read_parquet(
        resolve_path("models") / "estimator" / variant / f"predictions_{split}.parquet"
    )
    candidates = recommended_images(v3_estimates(predictions, policy))
    targets = pd.read_parquet(resolve_path("experiments") / "v3" / "rematched_targets.parquet")
    manifest = load_manifest().set_index("image_id")
    boxes = pd.read_parquet(resolve_path("data") / "predictions" / split)
    boxes = boxes[boxes["is_prelabel"]]
    by_image = dict(tuple(boxes.groupby("image_id", sort=False)))

    if client is None:
        settings = replace(JevSettings.from_configuration("v3"), maximum_retries=3)
        if image_side is not None:
            settings = replace(settings, image_maximum_side=image_side)
        cache = JudgmentCache(resolve_path("data") / "jev" / f"jev_v3_{split}.jsonl")
        client = JevClient(settings, cache)

    rows, statuses, calls, tokens = [], {}, 0, 0
    started = time.perf_counter()
    for candidate in candidates.itertuples():
        image_rows = by_image.get(candidate.image_id)
        image_boxes = (
            image_rows[["x1", "y1", "x2", "y2"]].to_numpy().tolist()
            if image_rows is not None
            else []
        )
        classes = image_rows["class_id"].tolist() if image_rows is not None else []
        confidences = image_rows["confidence"].tolist() if image_rows is not None else []
        path = Path(manifest.at[candidate.image_id, "path"])
        digest = file_sha256(path)
        key = client.judgment_key(digest, _summary(image_boxes, classes, confidences), None)
        if client.stored_answer(key) is None:
            if calls >= budget:
                statuses["skipped_budget"] = statuses.get("skipped_budget", 0) + 1
                continue
            calls += 1
        record = client.evaluate(
            candidate.image_id, path, digest, image_boxes, classes, confidences, None
        )
        statuses[record["status"]] = statuses.get(record["status"], 0) + 1
        tokens += ((record.get("token_usage") or {}).get("input_tokens") or 0) * (
            not record["from_cache"]
        )
        judgments = record["normalized_judgments"]
        counts = {
            operation: judgments.get(f"jev_expected_{operation}")
            for operation in V3_COUNT_QUESTIONS
        }
        if record["status"] != "ok" or any(value is None for value in counts.values()):
            continue
        cost = jev_cost_estimate(profile, len(image_boxes), counts)
        rows.append(
            {
                "image_id": candidate.image_id,
                "jev_assisted": cost["assisted"],
                "jev_manual": cost["manual"],
                **{
                    f"jev_expected_{operation}": cost[operation] for operation in V3_COUNT_QUESTIONS
                },
                "p_route_manual": judgments.get("p_route_manual"),
            }
        )
    reviewed = pd.DataFrame(rows)
    report = {
        "split": split,
        "variant": variant,
        "cost_profile": policy["cost_profile"],
        "model": client.settings.model,
        "template": client.settings.question_template_version,
        "image_maximum_side": client.settings.image_maximum_side,
        "split_images": len(predictions),
        "recommended_images": len(candidates),
        "new_calls": calls,
        "new_input_tokens": int(tokens),
        "statuses": statuses,
        "seconds": round(time.perf_counter() - started, 1),
        "disclaimer": "Simulated costs, not measured human annotation time",
    }
    if len(reviewed):
        merged = (
            reviewed.merge(
                candidates[["image_id", "cost_correction", "cost_manual"]], on="image_id"
            )
            .merge(
                targets[["image_id", "assisted_cost", "manual_cost", "n_add", "n_delete",
                         "n_resize", "n_relabel"]],
                on="image_id",
            )
        )  # fmt: skip
        report["scores"] = score_routes(merged)
        output = resolve_path("experiments") / "v3" / "jev"
        output.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(output / f"jev_v3_{split}.parquet", index=False)
        (output / f"report_{split}.json").write_text(json.dumps(report, indent=2), "utf-8")
    return report


def _summary(boxes, classes, confidences):
    from alce.judges.questions import box_summary

    return box_summary(boxes, classes, confidences or None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--split", default="estimator_val", choices=SPLITS)
    parser.add_argument("--budget", type=int, default=50, help="new Jev calls at most")
    parser.add_argument("--locked", action="store_true", help="allow the final_test run")
    parser.add_argument("--image-side", type=int, default=None, help="token ablation")
    arguments = parser.parse_args()
    report = run(arguments.split, arguments.budget, arguments.locked, arguments.image_side)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
