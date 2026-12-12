"""v5-qc locked decision: option choice, payload block, cheapest single option (no data)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from alce.object_errors import quality_constrained_protocol as protocol_module
from alce.object_errors.inference_engine import quality_constrained_block
from alce.object_errors.quality_constrained import OptionValues

MENU = pd.DataFrame(
    {
        "family": ["uniform_review", "region_guided_review", "manual"],
        "search": [3.0, 45.0, 60.0],
        "check": [0.5, 4.0, 0.0],
        "regions": [0, 5, 0],
        "region_seconds": [0.0, 3.0, 0.0],
        "decision": ["quick_review", "correction", "manual_annotation"],
    }
)
PROTOCOL = {
    "version": "v5-qc-protocol-test",
    "primary_target": 0.05,
    "multiplier_mode": "conservative",
    "menu": MENU.to_dict(orient="records"),
    "targets": {
        "0.05": {"multiplier": {"point": 10.0, "conservative": 20.0}},
        "0.1": {"multiplier": {"point": 1.0, "conservative": 1.0}},
    },
}
# options x images: image 0 is clean (quick wins), image 1 has many errors (manual wins at
# mu 20), image 2 sits in between
WORKLOAD = np.array([[5.0, 8.0, 6.0], [40.0, 60.0, 45.0], [70.0, 70.0, 90.0]])
RESIDUAL = np.array([[0.1, 6.0, 2.0], [0.02, 2.5, 0.3], [0.05, 0.2, 0.4]])
OBJECTS = np.array([4.0, 20.0, 10.0])


@pytest.fixture
def stub_values(monkeypatch):
    def fake(pipeline, menu, calibrated, prediction, image_ids):
        positions = [int(i[-1]) for i in image_ids]
        values = OptionValues(
            WORKLOAD[:, positions], RESIDUAL[:, positions], np.zeros((3, len(positions)))
        )
        return values, OBJECTS[positions]

    monkeypatch.setattr(protocol_module, "predicted_values", fake)


def test_decision_frame_takes_the_lagrangian_argmin(stub_values):
    frame = protocol_module.decision_frame(None, PROTOCOL, {}, {}, ["i0", "i1", "i2"])
    objective = WORKLOAD + 20.0 * RESIDUAL
    expected = objective.argmin(axis=0)
    assert frame["qc__0.05__option"].tolist() == expected.tolist()
    assert frame["qc__0.05__decision"].tolist() == MENU["decision"].to_numpy()[expected].tolist()
    assert frame.loc["i1", "qc__0.05__decision"] == "manual_annotation"
    assert frame.loc["i0", "qc__0.05__decision"] == "quick_review"
    # the lower multiplier of the 10% target accepts more residual errors
    assert (frame["qc__0.1__predicted_workload"] <= frame["qc__0.05__predicted_workload"]).all()
    rate = frame["qc__0.05__predicted_weighted_residual"] / OBJECTS
    assert np.allclose(frame["qc__0.05__predicted_weighted_error_rate"], rate)
    # the manual comparison is the manual option (the only one here)
    assert np.allclose(frame["qc__0.05__manual_predicted_workload"], WORKLOAD[2])


def test_decision_of_an_image_does_not_depend_on_the_others(stub_values):
    together = protocol_module.decision_frame(None, PROTOCOL, {}, {}, ["i0", "i1", "i2"])
    for image_id in ("i0", "i1", "i2"):
        alone = protocol_module.decision_frame(None, PROTOCOL, {}, {}, [image_id])
        pd.testing.assert_frame_equal(alone, together.loc[[image_id]])


def test_payload_block_reports_every_target_and_the_manual_comparison(stub_values):
    frame = protocol_module.decision_frame(None, PROTOCOL, {}, {}, ["i0", "i1", "i2"])
    block = protocol_module.payload_block(PROTOCOL, frame.loc["i0"])
    assert block["protocol"] == "v5-qc-protocol-test"
    assert "simulated" in block["cost_label"]
    assert [t["target_weighted_error_rate"] for t in block["targets"]] == [0.05, 0.1]
    assert [t["is_primary"] for t in block["targets"]] == [True, False]
    primary = block["targets"][0]
    assert primary["decision"] == "quick_review"
    assert primary["predicted_saving_vs_manual"] == pytest.approx(70.0 - 5.0)
    assert "ground_truth" not in str(block).lower()


def test_serving_block_is_absent_without_a_locked_protocol(stub_values):
    row = pd.Series(dtype=float)
    assert quality_constrained_block(SimpleNamespace(quality_constrained=None), row) is None
    frame = protocol_module.decision_frame(None, PROTOCOL, {}, {}, ["i2"])
    block = quality_constrained_block(
        SimpleNamespace(quality_constrained=PROTOCOL), frame.loc["i2"]
    )
    assert block["targets"][0]["option"]["family"] in set(MENU["family"])


def test_cheapest_single_option_respects_target_and_allowed_options():
    values = OptionValues(WORKLOAD, RESIDUAL, np.zeros_like(WORKLOAD))
    rates = RESIDUAL.sum(axis=1) / OBJECTS.sum()  # 0.24, 0.083, 0.019
    every = np.ones(3, bool)
    assert rates[2] < 0.05 < rates[1]
    assert protocol_module.cheapest_single_option(values, OBJECTS, 0.05, every) == 2
    assert protocol_module.cheapest_single_option(values, OBJECTS, 0.10, every) == 1
    only_quick = np.array([True, False, False])
    assert protocol_module.cheapest_single_option(values, OBJECTS, 0.05, only_quick) is None
