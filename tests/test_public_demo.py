"""Hosted demo pieces and the V3 Jev second opinion, without models or network."""

import base64

import pandas as pd
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from alce.service.demo_bundle import select_demo_images
from alce.service.jev import CallLimiter, jev_cost_estimate, jev_recommendation
from alce.service.public import (
    SlidingWindowLimiter,
    UploadLimiter,
    access_code_accepted,
    install_access_code,
    install_api_prefix,
    install_frontend,
    prune_uploads,
)
from alce.simulator.cost import correction_cost, load_cost_profile, manual_cost


def basic(password: str) -> str:
    return "Basic " + base64.b64encode(f"visitor:{password}".encode()).decode()


def test_jev_cost_uses_the_v3_formula_and_caps_impossible_counts():
    profile = load_cost_profile("base_v1")
    counts = {"add": 2.0, "delete": 8.0, "resize": 4.0, "relabel": 1.5}
    estimate = jev_cost_estimate(profile, 3, counts)
    # "six or more" extra boxes on an image with three boxes: all three are deleted, nothing
    # is left to resize or relabel.
    assert (estimate["delete"], estimate["resize"], estimate["relabel"]) == (3.0, 0.0, 0.0)
    assert estimate["assisted"] == pytest.approx(float(correction_cost(profile, 3, 2, 3, 0, 0)))
    assert estimate["manual"] == pytest.approx(float(manual_cost(profile, 2.0)))
    assert estimate["difference"] == pytest.approx(estimate["manual"] - estimate["assisted"])


def test_jev_is_recommended_only_for_close_comparisons():
    assert jev_recommendation(100.0, 110.0) == (True, "CLOSE_COST_COMPARISON")
    assert jev_recommendation(100.0, 200.0, 40.0, 160.0) == (False, None)
    assert jev_recommendation(100.0, 200.0, -5.0, 160.0) == (True, "INTERVAL_CONTAINS_ZERO")
    assert jev_recommendation(None, float("nan")) == (False, None)


def test_call_limiter_caps_the_day_and_each_client():
    now = [1_800_000_000.0]
    limiter = CallLimiter(daily_limit=3, per_client_per_hour=2, clock=lambda: now[0])
    limiter.acquire("a")
    limiter.acquire("a")
    with pytest.raises(HTTPException) as error:
        limiter.acquire("a")
    assert error.value.status_code == 429
    limiter.acquire("b")
    with pytest.raises(HTTPException, match="daily"):
        limiter.acquire("c")
    assert limiter.remaining_today() == 0
    now[0] += 86_400
    assert limiter.remaining_today() == 3
    limiter.acquire("a")


def test_call_limiter_gives_back_unbilled_calls():
    limiter = CallLimiter(daily_limit=2, per_client_per_hour=1, clock=lambda: 1_800_000_000.0)
    limiter.acquire("a")
    limiter.release("a")
    assert limiter.remaining_today() == 2
    limiter.acquire("a")
    with pytest.raises(HTTPException):
        limiter.acquire("a")


def test_upload_limiter_caps_each_visitor_and_the_whole_server():
    limiter = UploadLimiter(per_client_per_hour=2, total_per_hour=3, clock=lambda: 1.0)
    limiter.acquire("a")
    limiter.acquire("a")
    with pytest.raises(HTTPException, match="Upload limit"):
        limiter.acquire("a")
    limiter.acquire("b")
    # a new address does not help once the server budget is used up
    with pytest.raises(HTTPException, match="budget"):
        limiter.acquire("c")
    # and the refused visitor keeps its own slot
    assert len(limiter.per_client.events["c"]) == 0


def test_client_address_ignores_forged_forwarded_header():
    from starlette.requests import Request

    from alce.service.web import client_address

    request = Request(
        {
            "type": "http",
            "headers": [(b"x-forwarded-for", b"1.2.3.4, 5.6.7.8")],
            "client": ("203.0.113.9", 5000),
        }
    )
    assert client_address(request) == "203.0.113.9"


def test_sliding_window_forgets_old_events():
    now = [0.0]
    limiter = SlidingWindowLimiter(1, window_seconds=10, clock=lambda: now[0])
    limiter.acquire("a")
    with pytest.raises(HTTPException):
        limiter.acquire("a")
    now[0] = 10.0
    limiter.acquire("a")


def test_access_code_header():
    assert access_code_accepted(basic("secret"), "secret")
    assert not access_code_accepted(basic("wrong"), "secret")
    assert not access_code_accepted("Basic !!!", "secret")
    assert not access_code_accepted(None, "secret")


def test_public_app_serves_frontend_api_prefix_and_password(tmp_path, monkeypatch):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<!doctype html><title>ALCE</title>", encoding="utf-8")
    (tmp_path / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    (tmp_path.parent / "secret.txt").write_text("no", encoding="utf-8")
    monkeypatch.setenv("ALCE_DEMO_ACCESS_CODE", "secret")
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/web/overview")
    def overview():
        return {"ok": True}

    assert install_access_code(app, "ALCE_DEMO_ACCESS_CODE")
    install_api_prefix(app)
    install_frontend(app, tmp_path)
    with TestClient(app) as client:
        assert client.get("/api/health").json() == {"status": "ok"}  # health stays open
        assert client.get("/api/web/overview").status_code == 401
        headers = {"Authorization": basic("secret")}
        assert client.get("/api/web/overview", headers=headers).json() == {"ok": True}
        page = client.get("/analysis/some-image", headers=headers)
        assert page.status_code == 200 and "ALCE" in page.text
        assert "immutable" in client.get("/assets/app.js", headers=headers).headers["cache-control"]
        assert "ALCE" in client.get("/../secret.txt", headers=headers).text
        assert client.get("/web/missing", headers=headers).status_code == 404


def test_public_server_refuses_cvat():
    from alce.service.api import create_app

    with pytest.raises(ValueError, match="CVAT"):
        create_app(lambda: None, public=True, cvat_enabled=True)


def test_prune_keeps_newest_uploads(tmp_path):
    import os

    for index in range(5):
        folder = tmp_path / f"upload-{index:032x}"
        folder.mkdir()
        os.utime(folder, (index, index))
    (tmp_path / "keep-me").mkdir()
    (tmp_path / "upload-not-a-folder").write_text("x")
    assert prune_uploads(tmp_path, 2) == 3
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "keep-me",
        f"upload-{3:032x}",
        f"upload-{4:032x}",
        "upload-not-a-folder",
    ]


def test_demo_images_put_hard_cases_first():
    decisions = pd.DataFrame(
        {
            "image_id": [f"image-{index:03d}" for index in range(50)],
            "route": ["MANUAL"] + ["AI_ASSISTED"] * 49,
            "oracle_route_v3": ["AI_ASSISTED", "MANUAL"] + ["AI_ASSISTED"] * 48,
            "cost_correction": [100.0] * 50,
            "cost_manual": [105.0] * 3 + [300.0] * 47,
            "delta_low": [50.0] * 50,
            "delta_high": [250.0] * 50,
        }
    )
    chosen = select_demo_images(decisions, 10)
    assert len(chosen) == len(set(chosen)) == 10
    assert {"image-000", "image-001", "image-002"} <= set(chosen)
    assert select_demo_images(decisions, 10) == chosen  # fixed seed


def test_jev_v3_scores_routes_against_the_oracle():
    from alce.evaluation.jev_v3 import recommended_images, score_routes

    frame = pd.DataFrame(
        {
            "image_id": ["a", "b"],
            # the model chose AI_ASSISTED for both; drawing from scratch was cheaper on "a"
            "cost_correction": [50.0, 50.0],
            "cost_manual": [60.0, 60.0],
            "jev_assisted": [70.0, 40.0],
            "jev_manual": [55.0, 60.0],
            "assisted_cost": [70.0, 40.0],
            "manual_cost": [55.0, 60.0],
            **{
                f"jev_expected_{name}": [1.0, 0.0]
                for name in ("add", "delete", "resize", "relabel")
            },
            **{f"n_{name}": [1, 0] for name in ("add", "delete", "resize", "relabel")},
        }
    )
    scores = score_routes(frame)
    assert scores["model"] == {
        "total_seconds": 110.0, "regret_seconds": 15.0, "mistakes": 1, "manual_routes": 0
    }  # fmt: skip
    assert scores["jev"]["regret_seconds"] == 0.0 and scores["jev"]["manual_routes"] == 1
    assert scores["oracle_manual"] == 1 and scores["count_mae"]["add"] == 0.0
    predictions = frame.assign(delta_low=[1.0, 1.0], delta_high=[20.0, 20.0])
    assert recommended_images(predictions)["image_id"].tolist() == ["a", "b"]


def test_jev_v3_refuses_final_test_without_a_locked_rule():
    from alce.evaluation.jev_v3 import run

    with pytest.raises(ValueError, match="locked"):
        run("final_test", budget=1)
