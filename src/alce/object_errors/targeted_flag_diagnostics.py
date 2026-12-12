"""V5 P6: why the locked Targeted policy flags no pre-label box (a check, not a change).

The locked policy flags an item when its expected flag benefit is positive
(aggregation_engine.model_flags):

    benefit = expected_error_cost x (lambda - 1) x (detection_flagged - detection_unflagged)
              - check_seconds

For a pre-label box the expected error cost is at most max(delete, resize + relabel) seconds and
the detection gain at most 1, while its check time is the locked targeted verify effort. When
that bound is negative no box can ever be flagged, whatever the head probabilities are. This
module computes the bound from the locked parameters, the benefit of every stored final_test
pre-label with the same functions the policy uses, and the share of boxes whose estimated error
is high (the display hint): an estimated object error is not a targeted policy flag.
Nothing here changes a threshold, a cost or the policy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alce.object_errors.aggregation_engine import ITEM_PRELABEL, targeted_parameters
from alce.object_errors.workflow_cost import (
    check_seconds_of,
    expected_prelabel_error_cost,
    flag_benefit,
    review_detection,
)


def prelabel_flag_benefit_bound(parameters) -> dict:
    """Largest benefit any pre-label flag can have under `parameters` (targeted efforts set)."""
    largest_cost = max(parameters.delete, parameters.resize + parameters.relabel)
    bound = largest_cost * (parameters.penalty_factor - 1.0) - parameters.verify_seconds
    return {
        "largest_prelabel_fix_seconds": float(largest_cost),
        "penalty_factor_lambda": float(parameters.penalty_factor),
        "targeted_verify_seconds": float(parameters.verify_seconds),
        "benefit_upper_bound_seconds": float(bound),
        "a_box_can_be_flagged": bool(bound > 0),
    }


def prelabel_flag_benefits(boxes: pd.DataFrame, parameters) -> np.ndarray:
    """Benefit of flagging each calibrated pre-label (same entries and functions as the
    policy). `boxes`: p_delete, p_resize_given_keep, p_relabel_given_keep, size_bucket."""
    entries = pd.DataFrame(
        {
            "item_kind": ITEM_PRELABEL,
            "fix_cost": expected_prelabel_error_cost(
                boxes["p_delete"],
                boxes["p_resize_given_keep"],
                boxes["p_relabel_given_keep"],
                parameters,
            ),
            "size_bucket": boxes["size_bucket"].to_numpy(),
            "region_area_fraction": np.nan,
        }
    )
    unflagged = review_detection(entries, parameters, None)
    flagged = review_detection(entries, parameters, np.ones(len(entries), dtype=bool))
    return flag_benefit(
        entries["fix_cost"],
        unflagged,
        flagged,
        check_seconds_of(entries["item_kind"], parameters),
        parameters.penalty_factor,
    )


def estimated_error_probability(boxes: pd.DataFrame) -> np.ndarray:
    """Probability that a box needs any fix (delete, or resize / relabel when kept); the CVAT
    task uses the largest single event, the display hint the same threshold."""
    keep = 1.0 - boxes["p_delete"].to_numpy(float)
    return np.maximum.reduce(
        [
            boxes["p_delete"].to_numpy(float),
            keep * boxes["p_resize_given_keep"].to_numpy(float),
            keep * boxes["p_relabel_given_keep"].to_numpy(float),
        ]
    )


def targeted_flag_report(
    boxes: pd.DataFrame, parameters, glance: float, verify: float, hint_threshold: float
) -> dict:
    targeted = targeted_parameters(parameters, glance, verify)
    benefits = prelabel_flag_benefits(boxes, targeted)
    probability = estimated_error_probability(boxes)
    names = ["median", "p90", "p99", "max"]
    quantiles = np.quantile(benefits, [0.5, 0.9, 0.99, 1.0]) if len(benefits) else [np.nan] * 4
    return {
        "bound": prelabel_flag_benefit_bound(targeted),
        "prelabels": int(len(boxes)),
        "images": int(boxes["image_id"].nunique()) if len(boxes) else 0,
        "positive_benefit_boxes": int((benefits > 0).sum()),
        "benefit_seconds_quantiles": dict(
            zip(names, [round(float(v), 4) for v in quantiles], strict=True)
        ),
        "estimated_error_at_hint_threshold": {
            "threshold": float(hint_threshold),
            "boxes": int((probability >= hint_threshold).sum()),
            "share": round(float((probability >= hint_threshold).mean()), 4) if len(boxes) else 0,
        },
        "note": (
            "estimated object errors (head probabilities, shown as display hints) are not "
            "targeted policy flags: a flag needs a positive expected benefit after its check time"
        ),
    }
