"""P5: final_test access guard, amendment file, group table and demo-case rules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alce.configuration import load_configuration
from alce.object_errors.commands import final_test_access, local_image_path, require_scoring_split


def test_final_test_is_refused_outside_the_p5_block() -> None:
    with pytest.raises(ValueError):
        require_scoring_split("final_test")
    with final_test_access("unit test"):
        require_scoring_split("final_test")
    with pytest.raises(ValueError):
        require_scoring_split("final_test")


def test_local_image_path_routes_val_images() -> None:
    val = local_image_path("/kaggle/input/x/bdd100k/images/100k/val/a.jpg")
    train = local_image_path("/kaggle/input/x/bdd100k/images/100k/train/b.jpg")
    assert val.parent.name == "val" and val.name == "a.jpg"
    assert train.parent.name != "val"


def test_amendments_add_empty_predictions_and_pin_sources() -> None:
    values = load_configuration("v5/p5_amendments")["amendments"]
    assert "empty_predictions" in values["empty_predictions_group"]["change"]
    assert len(values["challenge_membership_source"]["sha256"]) == 64
    assert all(len(v) == 64 for v in values["v4_baseline_source"]["files"].values())
    locked = load_configuration("v5/p5_evaluation")
    assert "empty_predictions" not in locked["analyses"]["challenge_groups"]  # base unchanged


def _per_image() -> pd.DataFrame:
    rows = {
        "image_id": ["a", "b", "c"],
        "prelabel_count": [3, 5, 0],
        "observed__ground_truth_count": [3, 6, 4],
        "predicted_correction_cost": [5.0, 20.0, 40.0],
        "realized__correction_cost": [4.0, 30.0, 40.0],
        "route__cost_sensitive": ["quick_review", "full_review", "manual"],
        "route__oracle": ["quick_review", "quick_review", "manual"],
    }
    for kind in ("realized", "predicted"):
        for workflow, workload in (
            ("quick_review", 10.0),
            ("targeted_model", 20.0),
            ("full_review", 30.0),
            ("manual", 100.0),
        ):
            rows[f"{kind}__{workflow}__annotation_workload"] = [workload] * 3
            rows[f"{kind}__{workflow}__residual_errors"] = [1.0] * 3
            rows[f"{kind}__{workflow}__decision_objective"] = [workload + 2.0] * 3
            rows[f"{kind}__{workflow}__residual_critical_errors"] = [0.0] * 3
    return pd.DataFrame(rows).set_index("image_id")


def test_group_table_saving_and_decisions() -> None:
    from alce.object_errors.aggregation_experiment import Statistics
    from alce.object_errors.final_evaluation import group_table

    per_image = _per_image()
    effort = pd.DataFrame(
        {"predicted_effort_score": [0.1, 0.5, 1.0], "observed_effort_score": [0.1, 0.7, 1.0]},
        index=per_image.index,
    )
    decisions = {
        "quick_review": "quick_review",
        "targeted_model": "correction",
        "full_review": "correction",
        "manual": "manual_annotation",
    }
    cuts = {"original": {"medium_from": 0.2, "high_from": 0.6}}
    masks = {"overall": np.ones(3, bool), "empty": np.zeros(3, bool)}
    table = group_table(
        per_image, effort, masks, np.array(["g1", "g2", "g3"]), Statistics(50, 0), decisions, cuts
    )
    overall = table["groups"]["overall"]
    # workloads 10 / 30 / 100 against manual 100 each: saving (90 + 70 + 0) / 300
    assert overall["realized_saving_rate"] == pytest.approx(160 / 300, abs=1e-4)
    assert overall["decision_share"] == pytest.approx(
        {"quick_review": 1 / 3, "correction": 1 / 3, "manual_annotation": 1 / 3}, abs=1e-4
    )
    assert table["groups"]["empty"] == {"images": 0}
    assert "not measured annotation time" in table["definitions"]["units"]


def test_demo_cases_follow_the_declared_rule() -> None:
    from alce.object_errors.final_evaluation import demo_cases

    frame = _per_image()
    frame["predicted_effort_score"] = [0.1, 0.5, 0.9]
    frame["observed_effort_score"] = [0.1, 0.9, 0.8]
    frame["decision"] = ["quick_review", "correction", "manual_annotation"]
    masks = {
        name: np.ones(3, bool)
        for name in (
            "natural_good",
            "natural_bad",
            "dense_good",
            "sparse_bad",
            "dense_bad",
            "empty_predictions",
        )
    }
    cases = demo_cases(frame, masks, {"per_group_cases": 1})
    assert cases["groups"]["natural_good"]["success"][0]["image_id"] == "a"
    assert cases["groups"]["natural_good"]["failure"][0]["image_id"] == "b"
    assert cases["largest_route_regret"][0]["image_id"] == "b"
