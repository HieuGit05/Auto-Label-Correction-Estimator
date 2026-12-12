"""V5 P6.5: end-to-end smoke test and latency benchmark of the serving API.

Runs the real FastAPI app (in-process TestClient, no network) on the 20 fixture images
(tests/fixtures/bdd/images) through POST /v5/predict, checks every payload against the serving
contract, calls every read endpoint, checks that CVAT writes are refused in the default
read-only mode, and times the detector, the locked engine and the whole request separately.
Writes experiments/v5/p6/smoke_<device>.json. Latencies are wall-clock seconds of this machine,
not annotation time.
"""

from __future__ import annotations

import io
import platform
import statistics
import time
from pathlib import Path

from alce.configuration import resolve_path
from alce.object_errors.commands import git_commit, write_json

DECISIONS = {"quick_review", "correction", "manual_annotation"}
WORKFLOWS = {"quick_review", "targeted_model", "full_review", "manual"}
PROBABILITY_FIELDS = (
    "p_delete",
    "p_duplicate_given_delete",
    "p_resize_given_keep",
    "p_severe_resize_given_keep",
    "p_relabel_given_keep",
)


def payload_problems(payload: dict) -> list[str]:
    """Serving-contract violations of one inference payload (empty list = valid)."""
    problems = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            problems.append(message)

    check(payload.get("schema_version") == "v5-serving-1", "schema_version")
    check(payload.get("uses_ground_truth") is False, "uses_ground_truth must be false")
    check("evaluation" not in payload, "inference payload carries an evaluation block")
    check(payload.get("cost_label") == "simulated annotation cost estimate", "cost label")
    decision = payload.get("decision", {})
    check(decision.get("decision") in DECISIONS, "decision outside the 3 outputs")
    check(decision.get("internal_workflow") in WORKFLOWS, "internal workflow")
    rows = payload.get("workflows", [])
    check({row["workflow"] for row in rows} == WORKFLOWS, "4 workflows")
    recommended = [row["workflow"] for row in rows if row["is_recommended"]]
    check(recommended == [decision.get("internal_workflow")], "one recommended workflow")
    objectives = {row["workflow"]: row["decision_objective"] for row in rows}
    if recommended and all(value is not None for value in objectives.values()):
        check(
            objectives[recommended[0]] <= min(objectives.values()) + 1e-9,
            "recommended workflow is not the lowest J",
        )
    effort = payload.get("effort", {}).get("effort_score")
    check(effort is not None and 0.0 <= effort <= 1.0, "effort score in [0, 1]")
    quality = payload.get("quality", {}).get("prediction_quality_score")
    check(quality is not None and 0.0 <= quality <= 1.0, "PQS in [0, 1]")
    boxes = payload.get("boxes", [])
    check(len(boxes) == payload.get("expected_operations", {}).get("prelabel_count"), "box count")
    for box in boxes:
        for name in PROBABILITY_FIELDS:
            value = box.get(name)
            check(value is not None and 0.0 <= value <= 1.0, f"box {box.get('pred_id')} {name}")
    for candidate in payload.get("missing", {}).get("candidates", []):
        value = candidate.get("p_missing")
        check(value is not None and 0.0 <= value <= 1.0, "candidate p_missing")
    heatmap = payload.get("missing", {}).get("heatmap", {})
    check(
        len(heatmap.get("values", [])) == heatmap.get("rows")
        and all(len(row) == heatmap.get("columns") for row in heatmap.get("values", [])),
        "heatmap shape",
    )
    check(
        payload.get("visualization", {}).get("suggested_action_threshold") is not None,
        "visualization threshold",
    )
    return problems


def summary(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    return {
        "count": len(values),
        "median": round(statistics.median(ordered), 4),
        "p90": round(ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))], 4),
        "max": round(ordered[-1], 4),
        "mean": round(statistics.fmean(ordered), 4),
    }


def _hardware(device: str) -> dict:
    info = {"platform": platform.platform(), "processor": platform.processor(), "device": device}
    if device.startswith("cuda"):
        import torch

        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_peak_memory_megabytes"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    return info


def run_smoke_test(device: str = "cpu", limit: int = 20) -> dict:
    from fastapi.testclient import TestClient

    from alce.object_errors.inference_engine import read_serving_manifest
    from alce.object_errors.serving_artifacts import verify_serving_manifest
    from alce.service.v5_api import V5Service, create_v5_app

    report: dict = {"version": "v5-p6-smoke-1", "git_commit": git_commit(), "device": device}
    started = time.perf_counter()
    verified = verify_serving_manifest(read_serving_manifest())
    report["artifact_integrity"] = {**verified, "seconds": round(time.perf_counter() - started, 2)}
    started = time.perf_counter()
    service = V5Service.from_artifacts(device)  # read-only CVAT mode (the default)
    report["startup_seconds"] = round(time.perf_counter() - started, 2)
    images = sorted((Path("tests") / "fixtures" / "bdd" / "images").glob("*.jpg"))[:limit]
    checks: dict[str, object] = {}
    timings = {"api_request": [], "detector": [], "engine": []}
    per_image = []
    with TestClient(create_v5_app(lambda: service)) as client:
        checks["health"] = client.get("/v5/health").json().get("status") == "ok"
        for index, path in enumerate(images):
            data = path.read_bytes()
            begin = time.perf_counter()
            response = client.post(
                "/v5/predict", files={"image": (path.name, io.BytesIO(data), "image/jpeg")}
            )
            request_seconds = time.perf_counter() - begin
            payload = response.json() if response.status_code == 200 else {}
            problems = payload_problems(payload) if payload else [f"HTTP {response.status_code}"]
            upload_id = payload.get("image_id", "")
            detector_seconds = engine_seconds = None
            if payload:
                upload_directory = service.uploads / upload_id
                stored = next(upload_directory.glob("image.*"))
                begin = time.perf_counter()
                predictions = service.detector([stored], [upload_id])[0]
                detector_seconds = time.perf_counter() - begin
                size = (payload["image"]["width"], payload["image"]["height"])
                begin = time.perf_counter()
                again = service.analyze(predictions, upload_id, size)
                engine_seconds = time.perf_counter() - begin
                if again["decision"] != payload["decision"]:
                    problems.append("re-analysis changed the decision")
                round_trip = client.get(f"/v5/images/{upload_id}").json()
                if round_trip.get("image_id") != upload_id:
                    problems.append("stored upload not served back")
                if client.get(f"/v5/images/{upload_id}?evaluation=true").status_code != 400:
                    problems.append("upload evaluation must be refused (no GT)")
            warm = index > 0  # the first request also loads lazy state
            if warm:
                timings["api_request"].append(request_seconds)
                if detector_seconds is not None:
                    timings["detector"].append(detector_seconds)
                    timings["engine"].append(engine_seconds)
            per_image.append(
                {
                    "file": path.name,
                    "status": response.status_code,
                    "problems": problems,
                    "decision": payload.get("decision", {}).get("decision"),
                    "workflow": payload.get("decision", {}).get("internal_workflow"),
                    "prelabels": len(payload.get("boxes", [])),
                    "request_seconds": round(request_seconds, 4),
                    "detector_seconds": None
                    if detector_seconds is None
                    else round(detector_seconds, 4),
                    "engine_seconds": None if engine_seconds is None else round(engine_seconds, 4),
                }
            )
        catalog = client.get("/v5/images?limit=5").json()
        checks["catalog"] = catalog.get("total", 0) > 0 and len(catalog.get("items", [])) == 5
        image_id = catalog["items"][0]["image_id"]
        inference = client.get(f"/v5/images/{image_id}").json()
        evaluation = client.get(f"/v5/images/{image_id}?evaluation=true").json()
        stripped = {k: v for k, v in evaluation.items() if k not in ("evaluation", "mode")}
        checks["inference_payload_valid"] = not payload_problems(inference)
        checks["evaluation_leaves_inference_unchanged"] = stripped == {
            k: v for k, v in inference.items() if k != "mode"
        }
        checks["evaluation_block_is_ground_truth_derived"] = (
            evaluation.get("evaluation", {}).get("ground_truth_derived") is True
        )
        checks["image_file"] = client.get(f"/v5/images/{image_id}/file").status_code == 200
        demo = client.get("/v5/demo-cases").json()
        checks["demo_cases_have_failures"] = all(
            group.get("failure") for group in demo.get("groups", {}).values()
        )
        report_body = client.get("/v5/report").json()
        checks["report"] = "acceptance_final_test" in report_body
        checks["invalid_image_id_refused"] = client.get("/v5/images/..%2Fx").status_code in (
            400,
            404,
        )
        status = client.get("/v5/cvat/status").json()
        checks["cvat_status_read_only"] = status.get("writes_enabled") is False
        checks["cvat_connected"] = status.get("connected") is True
        checks["cvat_status_has_no_credential"] = not any(
            "token" in key.lower() or "password" in key.lower() for key in status
        )
        checks["cvat_create_refused_in_read_only_mode"] = (
            client.post(f"/v5/cvat/tasks/{image_id}").status_code == 403
        )
    report["hardware"] = _hardware(device)
    report["images"] = len(images)
    report["per_image"] = per_image
    report["payload_problems"] = sum(len(item["problems"]) for item in per_image)
    report["latency_seconds_warm"] = {name: summary(values) for name, values in timings.items()}
    report["first_request_seconds"] = per_image[0]["request_seconds"] if per_image else None
    report["checks"] = checks
    report["passed"] = report["payload_problems"] == 0 and all(checks.values())
    report["note"] = (
        "wall-clock seconds of this machine (latency), not annotation time; fixture images "
        "go through the upload path with a live detector run"
    )
    write_json(report, resolve_path("experiments") / "v5" / "p6" / f"smoke_{device}.json")
    return report


def _read(path: Path) -> dict | None:
    import json

    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def run_p6_acceptance() -> dict:
    """Technical acceptance of P6 from the stored reports (nothing is recomputed). Criteria:
    artifact integrity, serving parity (decisions / routes / levels and boxes), smoke tests,
    CVAT schema and round-trip, and the Targeted flag check. The strict 1e-6 numeric parity
    against P5 is reported as information (P6.1: B2 float precision on another device)."""
    directory = resolve_path("experiments") / "v5" / "p6"
    criteria: dict[str, dict] = {}

    def criterion(name: str, passed: bool | None, evidence: str) -> None:
        criteria[name] = {
            "status": "missing" if passed is None else "met" if passed else "not met",
            "evidence": evidence,
        }

    for device in ("cpu", "cuda"):
        parity = _read(directory / f"serving_parity_{device}.json")
        if parity is None:
            criterion(f"serving_parity_{device}", None, "run alce v5-serving-parity")
            continue
        level_a = parity["level_a_cached_predictions"]
        comparisons = [level_a["single_image_vs_p5"], level_a["batch_vs_p5"]]
        comparisons += [level_a["single_image_vs_batch"]]
        level_b = parity.get("level_b_detector_rerun", {})
        if "end_to_end_vs_p5" in level_b:
            comparisons.append(level_b["end_to_end_vs_p5"])
        categorical = sum(sum(c["categorical_mismatches"].values()) for c in comparisons)
        boxes = level_a["boxes_single_image_vs_p5"]
        # P6.1: only the CPU path (the API default) is deterministic between one image and a
        # batch; on GPU the B2 cuDNN kernels differ by batch size (reported as information).
        single_vs_batch_required = device == "cpu"
        criterion(
            f"serving_parity_{device}",
            categorical == 0
            and boxes["passes"]
            and (level_a["single_image_vs_batch"]["passes"] or not single_vs_batch_required)
            and parity["manifest"].get("mismatches", []) == [],
            f"{parity['images']} images, git {parity['git_commit'][:7]}: route / decision / "
            f"level mismatches {categorical}; boxes max diff "
            f"{boxes['maximum_absolute_difference']}; single vs batch "
            f"{level_a['single_image_vs_batch']['maximum_absolute_difference']:.2e}"
            + ("" if single_vs_batch_required else " (information on GPU)"),
        )
        criteria[f"strict_numeric_parity_vs_p5_{device}_information"] = {
            "status": "met" if level_a["single_image_vs_p5"]["passes"] else "not met",
            "evidence": "max |engine - P5| "
            f"{level_a['single_image_vs_p5']['maximum_absolute_difference']:.4g} simulated s "
            f"at tolerance {parity['tolerance']} (information only)",
        }
        detector = level_b.get("detector")
        if detector:
            criterion(
                f"detector_rerun_{device}",
                detector["unmatched_boxes"] == 0 and detector["class_mismatches"] == 0,
                f"max coordinate diff {detector['maximum_coordinate_difference']:.3g} px, "
                f"same pre-label count {detector['images_with_same_prelabel_count']}/"
                f"{detector['images']}",
            )
    for device in ("cpu", "cuda"):
        smoke = _read(directory / f"smoke_{device}.json")
        criterion(
            f"smoke_end_to_end_{device}",
            None if smoke is None else smoke["passed"],
            "run alce v5-smoke-test"
            if smoke is None
            else f"{smoke['images']} images, payload problems {smoke['payload_problems']}, "
            f"failed checks {[k for k, v in smoke['checks'].items() if not v]}, "
            f"artifacts verified {smoke['artifact_integrity']['verified_files']}",
        )
    schema = _read(directory / "cvat" / "schema" / "schema_applied.json")
    criterion(
        "cvat_schema_additive_and_idempotent",
        None
        if schema is None
        else schema["preservation"]["existing_unchanged"]
        and schema["schema_ready_after"]
        and schema["second_apply_left_schema_unchanged"],
        "schema_before.json / schema_after.json"
        if schema is None
        else f"added labels {schema['preservation']['added_labels']}, added attributes "
        f"{schema['preservation']['added_attributes']}, existing unchanged",
    )
    round_trip = _read(directory / "cvat" / "round_trip" / "round_trip_report.json")
    criterion(
        "cvat_round_trip",
        None if round_trip is None else round_trip["passed"],
        "run alce v5-cvat-round-trip"
        if round_trip is None
        else f"workflows {sorted(round_trip['results'])} + technical Manual task; absent "
        f"routed workflows {round_trip['workflows_without_routed_image']}",
    )
    targeted = _read(directory / "targeted_flag_check.json")
    criterion(
        "targeted_flags_engine_api_cvat_mapping",
        None if targeted is None else targeted["mapping_all_equal"],
        "run alce v5-targeted-flag-check" if targeted is None else targeted["conclusion"],
    )
    required = {k: v for k, v in criteria.items() if not k.endswith("_information")}
    report = {
        "version": "v5-p6-acceptance-1",
        "git_commit": git_commit(),
        "criteria": criteria,
        "met": sum(v["status"] == "met" for v in required.values()),
        "required": len(required),
        "passed": all(v["status"] == "met" for v in required.values()),
    }
    write_json(report, directory / "p6_acceptance.json")
    return report
