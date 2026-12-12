"""P6.5: serving-contract checks of the smoke test (pure, no model)."""

from __future__ import annotations

import copy

from alce.service.v5_smoke import payload_problems, summary


def _payload() -> dict:
    workflows = [
        {"workflow": name, "is_recommended": name == "quick_review", "decision_objective": j}
        for name, j in (
            ("quick_review", 10.0),
            ("targeted_model", 11.0),
            ("full_review", 12.0),
            ("manual", 50.0),
        )
    ]
    box = {
        "pred_id": 0,
        "p_delete": 0.1,
        "p_duplicate_given_delete": 0.0,
        "p_resize_given_keep": 0.2,
        "p_severe_resize_given_keep": 0.0,
        "p_relabel_given_keep": 0.0,
    }
    return {
        "schema_version": "v5-serving-1",
        "uses_ground_truth": False,
        "cost_label": "simulated annotation cost estimate",
        "decision": {"decision": "quick_review", "internal_workflow": "quick_review"},
        "workflows": workflows,
        "effort": {"effort_score": 0.3},
        "quality": {"prediction_quality_score": 0.7},
        "boxes": [box],
        "expected_operations": {"prelabel_count": 1},
        "missing": {
            "candidates": [{"p_missing": 0.4}],
            "heatmap": {"rows": 2, "columns": 3, "values": [[0, 0, 0], [0, 0, 0]]},
        },
        "visualization": {"suggested_action_threshold": 0.5},
    }


def test_valid_payload_has_no_problem() -> None:
    assert payload_problems(_payload()) == []


def test_contract_violations_are_reported() -> None:
    cases = []
    leaked = _payload()
    leaked["evaluation"] = {}
    cases.append(leaked)
    wrong_decision = _payload()
    wrong_decision["decision"]["decision"] = "targeted"
    cases.append(wrong_decision)
    not_lowest = copy.deepcopy(_payload())
    not_lowest["workflows"][0]["decision_objective"] = 99.0
    cases.append(not_lowest)
    bad_probability = _payload()
    bad_probability["boxes"][0]["p_delete"] = 1.5
    cases.append(bad_probability)
    bad_count = _payload()
    bad_count["expected_operations"]["prelabel_count"] = 3
    cases.append(bad_count)
    bad_heatmap = _payload()
    bad_heatmap["missing"]["heatmap"]["rows"] = 5
    cases.append(bad_heatmap)
    uses_truth = _payload()
    uses_truth["uses_ground_truth"] = True
    cases.append(uses_truth)
    for case in cases:
        assert payload_problems(case)


def test_latency_summary() -> None:
    assert summary([]) == {"count": 0}
    result = summary([0.1, 0.2, 0.3, 0.4])
    assert result["count"] == 4 and result["max"] == 0.4 and result["median"] == 0.25
