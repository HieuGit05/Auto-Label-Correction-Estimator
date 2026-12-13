"""V5 quality-constrained decision (v5-qc): locked protocol, serving decision, final evaluation.

Lock (cal-B only): the Lagrange multiplier of every target (point and conservative), the best
single option and the best manual-only option per target, from cal-B GT and the locked heads.
Serving: the per-image choice argmin_k W_k + mu R_k under the locked multiplier (GT-free; the
offline evaluation calls the same `decision_frame`). Final evaluation: one run on final_test, a
historical holdout already used in P5 and reused here (disclosed in the report), with the
realized quality of every compared method next to its workload.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from alce.configuration import load_configuration, resolve_path
from alce.object_errors.quality_constrained import (
    CALIBRATION,
    FINAL_TEST,
    VALIDATION,
    OptionValues,
    _describe,
    _manual_detection,
    _public,
    _ReviewShim,
    _round,
    calibrate,
    evaluate_menu,
    load_split,
    multipliers,
    option_menu,
    outcome,
    picked,
    predicted_table,
    qc_settings,
    realized_table,
)

CONFIGURATION_KEY = "configs/v5/quality_constrained.yaml"
FINAL_TEST_REASON = (
    "V5-QC locked final evaluation (team-lead approval 2026-12-13); historical holdout reused"
)


def _log(message: str) -> None:
    print(f"[v5-qc] {message}", flush=True)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _configuration_path() -> Path:
    from alce.object_errors.final_evaluation import _project_root

    return _project_root() / CONFIGURATION_KEY


def protocol_path() -> Path:
    return resolve_path("models") / qc_settings()["protocol"]["lock_file"]


def read_protocol() -> dict | None:
    path = protocol_path()
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _shared_inputs():
    from alce.object_errors.commands import _read_ground_truth, _read_manifest

    sizes = _read_manifest()[["image_id", "width", "height"]]
    buckets = load_configuration("v5/targets")["size_buckets"]
    return sizes, _read_ground_truth(), buckets


def cheapest_single_option(
    realized: OptionValues, objects: np.ndarray, target: float, allowed: np.ndarray
) -> int | None:
    """The allowed option with the least mean workload whose pooled rate meets the target."""
    rates = realized.residual.sum(axis=1) / objects.sum()
    feasible = np.flatnonzero((rates <= target) & allowed)
    if len(feasible) == 0:
        return None
    return int(feasible[np.argmin(realized.workload[feasible].mean(axis=1))])


# --- decision (GT-free; serving and offline share it) --------------------------------------------


def protocol_menu(protocol: dict) -> pd.DataFrame:
    return pd.DataFrame(protocol["menu"])


def multiplier_of(protocol: dict, target: str, mode: str | None = None) -> float:
    return float(protocol["targets"][target]["multiplier"][mode or protocol["multiplier_mode"]])


def predicted_values(
    pipeline, menu: pd.DataFrame, calibrated: dict, prediction: dict, image_ids
) -> tuple[OptionValues, np.ndarray]:
    """Predicted workload / weighted residual of every option, and predicted weighted objects."""
    table = predicted_table(pipeline, pd.Index(image_ids), calibrated, prediction)
    values = evaluate_menu(table, prediction["kept_regions"], menu, pipeline.parameters)
    return values, table.manual_weighted_sizes.sum(axis=1)


def pareto_front(workload: np.ndarray, residual: np.ndarray, positions: np.ndarray) -> list[int]:
    """Menu positions among `positions` that no other one dominates (no option with lower or
    equal workload and strictly lower residual), by increasing workload. Only evaluated options
    are returned: the menu is discrete and nothing between two points is claimed reachable."""
    positions = np.asarray(positions, int)
    order = positions[np.lexsort((residual[positions], workload[positions]))]
    front, lowest = [], np.inf
    for position in order:
        if residual[position] < lowest - 1e-12:
            front.append(int(position))
            lowest = residual[position]
    return front


def decision_frame(
    pipeline, protocol: dict, calibrated: dict, prediction: dict, image_ids
) -> pd.DataFrame:
    """Per image and target: chosen option, decision, predicted workload / weighted residual /
    weighted error rate, the best manual option under the same multiplier, and the two locked
    single options of the target (best fixed option, best manual-only option) for batch plans."""
    menu = protocol_menu(protocol)
    index = pd.Index(image_ids, name="image_id")
    table = predicted_table(pipeline, index, calibrated, prediction)
    values = evaluate_menu(table, prediction["kept_regions"], menu, pipeline.parameters)
    objects = table.manual_weighted_sizes.sum(axis=1)
    manual_positions = np.flatnonzero(menu["family"].to_numpy() == "manual")
    assisted_positions = np.flatnonzero(menu["family"].to_numpy() != "manual")
    frame = pd.DataFrame(index=index)
    # predicted options no other option of the same group beats on both workload and residual
    frame["qc__frontier"] = [
        {
            name: [
                (position, float(values.workload[position, i]), float(values.residual[position, i]))
                for position in pareto_front(values.workload[:, i], values.residual[:, i], group)
            ]
            for name, group in (("assisted", assisted_positions), ("manual", manual_positions))
        }
        for i in range(len(index))
    ]
    frame["qc__predicted_weighted_objects"] = objects
    # every predicted error entry left as it is (no review at all)
    frame["qc__predicted_unreviewed_weighted_errors"] = np.bincount(
        table.codes, table.weight, len(index)
    )
    for target in protocol["targets"]:
        objective = values.workload + multiplier_of(protocol, target) * values.residual
        choice = np.argmin(objective, axis=0)
        manual = manual_positions[np.argmin(objective[manual_positions], axis=0)]
        prefix = f"qc__{target}__"
        frame[prefix + "option"] = choice
        for column in ("family", "decision", "search", "check", "regions", "region_seconds"):
            frame[prefix + column] = menu[column].to_numpy()[choice]
        residual = picked(values.residual, choice)
        frame[prefix + "predicted_workload"] = picked(values.workload, choice)
        frame[prefix + "predicted_weighted_residual"] = residual
        frame[prefix + "predicted_weighted_error_rate"] = np.where(
            objects > 0, residual / np.maximum(objects, 1e-12), 0.0
        )
        frame[prefix + "manual_option"] = manual
        frame[prefix + "manual_predicted_workload"] = picked(values.workload, manual)
        frame[prefix + "manual_predicted_weighted_residual"] = picked(values.residual, manual)
        # the best option that keeps the pre-labels, under the same multiplier (display only)
        assisted = assisted_positions[np.argmin(objective[assisted_positions], axis=0)]
        frame[prefix + "assisted_option"] = assisted
        frame[prefix + "assisted_predicted_workload"] = picked(values.workload, assisted)
        frame[prefix + "assisted_predicted_weighted_residual"] = picked(values.residual, assisted)
        entry = protocol["targets"][target]
        for name, key in (("fixed", "best_single_option"), ("manual_only", "best_manual_option")):
            position = entry.get(key)
            missing = np.full(len(index), np.nan)
            frame[f"{prefix}{name}_predicted_workload"] = (
                missing if position is None else values.workload[int(position)]
            )
            frame[f"{prefix}{name}_predicted_weighted_residual"] = (
                missing if position is None else values.residual[int(position)]
            )
    return frame


def batch_plan(frame: pd.DataFrame, protocol: dict, target: str) -> dict:
    """Predicted plan of a batch, pooled as in the protocol: weighted error rate = sum of
    weighted residual errors / sum of weighted objects (not a mean of per-image rates)."""
    if target not in protocol["targets"]:
        raise KeyError(f"target {target} is not locked")
    prefix = f"qc__{target}__"
    objects = float(frame["qc__predicted_weighted_objects"].sum())

    def summary(workload_column: str, residual_column: str) -> dict | None:
        if frame[workload_column].isna().any():
            return None
        residual = float(frame[residual_column].sum())
        return {
            "total_workload": float(frame[workload_column].sum()),
            "mean_workload": float(frame[workload_column].mean()),
            "weighted_error_rate": residual / objects if objects > 0 else 0.0,
        }

    menu = protocol_menu(protocol)
    entry = protocol["targets"][target]
    shares = frame[prefix + "decision"].value_counts()
    return {
        "protocol": protocol["version"],
        "target_weighted_error_rate": float(target),
        "images": int(len(frame)),
        "predicted_weighted_objects": objects,
        "proposed": summary(prefix + "predicted_workload", prefix + "predicted_weighted_residual"),
        "decision_counts": {str(k): int(v) for k, v in shares.items()},
        "fixed_option": {
            "option": _option_record(menu, entry.get("best_single_option")),
            "predicted": summary(
                prefix + "fixed_predicted_workload", prefix + "fixed_predicted_weighted_residual"
            ),
        },
        "manual_only": {
            "option": _option_record(menu, entry.get("best_manual_option")),
            "predicted": summary(
                prefix + "manual_only_predicted_workload",
                prefix + "manual_only_predicted_weighted_residual",
            ),
        },
        "cost_label": "simulated seconds (V5 workflow model, not measured human time)",
        "note": "Predicted (GT-free). The multiplier was locked so that a large dataset meets the "
        "target on average; a small batch may land above or below it.",
    }


def frame_from_payload_blocks(blocks: dict[str, dict]) -> pd.DataFrame:
    """The decision_frame columns `batch_plan` reads, rebuilt from the `quality_constrained`
    payload blocks of the images of a batch (image id -> block)."""
    rows = {}
    for image_id, block in blocks.items():
        row = {"qc__predicted_weighted_objects": block["predicted_weighted_objects"]}
        for item in block["targets"]:
            prefix = f"qc__{item['target_weighted_error_rate']}__"
            row[prefix + "decision"] = item["decision"]
            row[prefix + "predicted_workload"] = item["predicted_workload"]
            row[prefix + "predicted_weighted_residual"] = item["predicted_weighted_residual_errors"]
            for name in ("fixed", "manual_only"):
                row[f"{prefix}{name}_predicted_workload"] = item[f"{name}_predicted_workload"]
                row[f"{prefix}{name}_predicted_weighted_residual"] = item[
                    f"{name}_predicted_weighted_residual_errors"
                ]
        rows[image_id] = row
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "image_id"
    return frame


def _rounded(value) -> float | None:
    if value is None or not np.isfinite(float(value)):
        return None
    return round(float(value), 6)


def _option_record(menu: pd.DataFrame, position) -> dict | None:
    if position is None:
        return None
    row = menu.iloc[int(position)]
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}


def payload_block(protocol: dict, row: pd.Series, ranked_region_keys: list[int] = ()) -> dict:
    """The `quality_constrained` block of one image's API payload. `ranked_region_keys`: the
    image's kept regions by decreasing expected objects (the order `coverage` uses), so the
    regions an option checks are its first `regions` keys."""
    menu = protocol_menu(protocol)
    objects = float(row["qc__predicted_weighted_objects"])

    def rate(residual: float) -> float:
        return round(residual / objects, 6) if objects > 0 else 0.0

    def point(position: int, workload: float, residual: float) -> dict:
        option = menu.iloc[int(position)]
        return {
            "option": int(position),
            "decision": str(option["decision"]),
            "family": str(option["family"]),
            "search_seconds": float(option["search"]),
            "box_check_seconds": float(option["check"]),
            "regions_checked": int(option["regions"]),
            "seconds_per_region": float(option["region_seconds"]),
            "predicted_workload": round(float(workload), 6),
            "predicted_weighted_residual_errors": round(float(residual), 6),
            "predicted_weighted_error_rate": rate(float(residual)),
        }

    items = []
    for target in protocol["targets"]:
        prefix = f"qc__{target}__"
        alternatives = {}
        for name in ("assisted", "manual"):
            if prefix + name + "_option" in row.index:
                alternatives[name] = point(
                    row[prefix + name + "_option"],
                    row[prefix + name + "_predicted_workload"],
                    row[prefix + name + "_predicted_weighted_residual"],
                )
        workload = float(row[prefix + "predicted_workload"])
        manual = float(row[prefix + "manual_predicted_workload"])
        items.append(
            {
                "target_weighted_error_rate": float(target),
                "is_primary": float(target) == float(protocol["primary_target"]),
                "decision": str(row[prefix + "decision"]),
                "option": {
                    "family": str(row[prefix + "family"]),
                    "search_seconds": float(row[prefix + "search"]),
                    "box_check_seconds": float(row[prefix + "check"]),
                    "regions_checked": int(row[prefix + "regions"]),
                    "seconds_per_region": float(row[prefix + "region_seconds"]),
                },
                "predicted_workload": round(workload, 6),
                "predicted_weighted_residual_errors": round(
                    float(row[prefix + "predicted_weighted_residual"]), 6
                ),
                "predicted_weighted_error_rate": round(
                    float(row[prefix + "predicted_weighted_error_rate"]), 6
                ),
                "region_keys_to_check": [
                    int(key) for key in list(ranked_region_keys)[: int(row[prefix + "regions"])]
                ],
                "manual_option_predicted_workload": round(manual, 6),
                "manual_option_predicted_weighted_residual_errors": round(
                    float(row[prefix + "manual_predicted_weighted_residual"]), 6
                ),
                **{
                    f"{name}_predicted_{quantity}": _rounded(
                        row.get(f"{prefix}{name}_predicted_{column}")
                    )
                    for name in ("fixed", "manual_only")
                    for quantity, column in (
                        ("workload", "workload"),
                        ("weighted_residual_errors", "weighted_residual"),
                    )
                },
                "multiplier": multiplier_of(protocol, target),
                "alternatives": alternatives,
            }
        )
    frontier = None
    if isinstance(row.get("qc__frontier"), dict):
        frontier = {
            name: [point(*entry) for entry in entries]
            for name, entries in row["qc__frontier"].items()
        }
    return {
        "protocol": protocol["version"],
        "policy": "per image argmin of workload + mu x weighted residual errors; mu locked on "
        "cal-B so that a dataset meets the target (bootstrap upper bound)",
        "primary_target_weighted_error_rate": float(protocol["primary_target"]),
        "cost_label": "simulated seconds (V5 workflow model, not measured human time)",
        "predicted_weighted_objects": round(float(row["qc__predicted_weighted_objects"]), 6),
        "predicted_unreviewed_weighted_errors": _rounded(
            row.get("qc__predicted_unreviewed_weighted_errors")
        ),
        "targets": items,
        "frontier": frontier,
        "note": "The quality target holds for a dataset on average, not for each image. The "
        "manual option is the best manual option at the same price of a residual error; it "
        "does not reach the same quality, so no per-image saving is stated.",
    }


# --- lock (cal-B only) ---------------------------------------------------------------------


def lock_protocol() -> dict:
    """Everything the decision needs, fixed on cal-B before final_test is opened."""
    from alce.object_errors.commands import git_commit
    from alce.object_errors.inference_engine import LockedPipeline, final_directory
    from alce.object_errors.protocol_provenance import working_tree_changes

    settings = qc_settings()
    lock = settings["protocol"]
    pipeline = LockedPipeline.from_artifacts("cpu", load_models=False)
    sizes, ground_truth, buckets = _shared_inputs()
    menu = option_menu(settings)
    grid = multipliers(settings)
    split = load_split(CALIBRATION, pipeline, sizes, ground_truth, buckets)
    calibrated = split.context.calibrated
    prediction = split.predict(calibrated)
    table, objects = realized_table(split)
    realized = evaluate_menu(table, prediction["kept_regions"], menu, pipeline.parameters)
    predicted, _ = predicted_values(pipeline, menu, calibrated, prediction, split.image_ids)
    every = np.ones(len(menu), bool)
    manual = menu["family"].to_numpy() == "manual"
    targets = {}
    for target in settings["weighted_error_rate_targets"]:
        target = float(target)
        multiplier = calibrate(predicted, realized, objects, split.groups, target, grid, settings)
        if multiplier[lock["multiplier"]] is None:
            raise RuntimeError(f"target {target} is not reachable on cal-B with the locked heads")
        cal_b = {}
        for mode, mu in multiplier.items():
            if mu is not None:
                choice = np.argmin(predicted.workload + mu * predicted.residual, axis=0)
                cal_b[mode] = _public(outcome(realized, choice, objects, menu))
        targets[str(target)] = {
            "multiplier": multiplier,
            "best_single_option": cheapest_single_option(realized, objects, target, every),
            "best_manual_option": cheapest_single_option(realized, objects, target, manual),
            "cal_b_realized": cal_b,
        }
        _log(f"target {target}: multiplier {multiplier}")
    directory = final_directory()
    protocol = {
        "version": lock["version"],
        "settings_version": settings["version"],
        "primary_target": float(lock["primary_target"]),
        "multiplier_mode": lock["multiplier"],
        "fit_split": "calibration cal-B (locked P5 heads, calibration maps and priors unchanged)",
        "cal_b_images": len(split.image_ids),
        "targets": targets,
        "menu": menu.to_dict(orient="records"),
        "git_commit": git_commit(),
        "working_tree_changes": working_tree_changes(),
        "final_test_read": False,
        "sha256": {
            CONFIGURATION_KEY: _sha256(_configuration_path()),
            "models/v5/final/locked_protocol.json": _sha256(directory / "locked_protocol.json"),
            "models/v5/final/severity_priors.json": _sha256(directory / "severity_priors.json"),
        },
    }
    path = protocol_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(protocol, indent=1, default=float), encoding="utf-8")
    temporary.replace(path)
    _log(f"locked {path}")
    return protocol


def _require_unchanged(protocol: dict) -> None:
    if _sha256(_configuration_path()) != protocol["sha256"][CONFIGURATION_KEY]:
        raise RuntimeError(f"{CONFIGURATION_KEY} changed after the v5-qc lock")


# --- serving parity (estimator_val) ----------------------------------------------------------


def serving_parity(device: str = "cpu") -> dict:
    """Serving (`LockedPipeline.score`, one image per call, heads recomputed from the stored
    detector rows) against the offline batch decision from the stored estimator_val scores."""
    from alce.object_errors.inference_engine import PREDICTION_FIELDS, LockedPipeline
    from alce.pipeline import load_predictions

    settings = qc_settings()
    serving = LockedPipeline.from_artifacts(device)
    protocol = serving.quality_constrained
    if protocol is None:
        raise RuntimeError("the serving pipeline did not load the v5-qc protocol")
    _require_unchanged(protocol)
    sizes, ground_truth, buckets = _shared_inputs()
    split = load_split(VALIDATION, serving, sizes, ground_truth, buckets)
    random = np.random.default_rng(int(settings["seed"]))
    count = int(settings["protocol"]["serving_parity_images"])
    sample = sorted(random.choice(np.asarray(split.image_ids), count, replace=False))
    calibrated = split.context.calibrated
    offline = decision_frame(
        serving, protocol, calibrated, split.predict(calibrated), split.image_ids
    ).loc[sample]
    predictions = load_predictions(VALIDATION)
    rows = []
    for image_id in sample:
        scored = serving.score(
            predictions.loc[predictions["image_id"] == image_id, PREDICTION_FIELDS],
            sizes[sizes["image_id"] == image_id],
        )
        rows.append(scored["per_image"].loc[[image_id], offline.columns])
    online = pd.concat(rows)
    options = [c for c in offline.columns if c.endswith("__option")]
    numeric = [
        c for c in offline.columns if pd.api.types.is_numeric_dtype(offline[c]) and c not in options
    ]
    difference = (online[numeric].astype(float) - offline[numeric].astype(float)).abs().max()
    report = {
        "images": len(sample),
        "split": VALIDATION,
        "device": device,
        "option_agreement": {
            c: _round((online[c].to_numpy() == offline[c].to_numpy()).mean()) for c in options
        },
        "maximum_absolute_difference": _round(difference.max(), 8),
        "worst_column": str(difference.idxmax()),
        "note": "serving recomputes the heads from the stored detector rows; B2 may differ from "
        "the stored offline scores by one float16 step (known, V1 technical check)",
    }
    directory = resolve_path("experiments") / settings["output"]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "serving_parity.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


# --- final evaluation (final_test, once) --------------------------------------------------------


def _p5_policy(split, base: dict) -> dict:
    """The P5 locked J policy (lambda 2, four workflows at the P1 efforts) measured with the
    common weighted quality; workloads come from the P5 workflow model itself."""
    from alce.object_errors.aggregation_experiment import WORKFLOWS
    from alce.object_errors.review_analysis import QualityModel, _targeted_weighted, routes_of

    shim = _ReviewShim(split)
    shim.base = base
    model = QualityModel(shim)
    efforts = split.pipeline.p1["efforts"]
    by_workflow = {
        "quick_review": model.review(
            efforts.quick_review_glance, split.parameters.quick_check_seconds
        ),
        "full_review": model.review(efforts.full_review_scan, efforts.full_review_verify),
        "manual": model.manual(efforts.manual_scan),
        "targeted_model": _targeted_weighted(shim, model),
    }
    routes = routes_of(base)
    chosen = {
        key: np.select([routes == w for w in WORKFLOWS], [by_workflow[w][key] for w in WORKFLOWS])
        for key in ("workload", "weighted_residual", "critical_residual")
    }
    return {
        "mean_workload": float(chosen["workload"].mean()),
        "weighted_error_rate": float(
            chosen["weighted_residual"].sum() / model.weighted_objects.sum()
        ),
        "critical_missed_per_image": float(chosen["critical_residual"].mean()),
        "route_shares": {
            k: _round(v) for k, v in pd.Series(routes).value_counts(normalize=True).items()
        },
        "note": "P5 locked policy; its quality is not controlled (lambda 2 trades errors for "
        "seconds). Workload from the P5 workflow model (targeted flags and B2 regions).",
        "_workload": chosen["workload"],
        "_routes": routes,
        "_weighted_objects": model.weighted_objects,
    }


def _method_row(values: dict, target: float) -> dict:
    return {**_public(values), "meets_target": bool(values["weighted_error_rate"] <= target)}


def run_final_evaluation() -> dict:
    from alce.object_errors.aggregation_experiment import Statistics, run_configuration
    from alce.object_errors.commands import final_test_access, git_commit
    from alce.object_errors.final_evaluation import verify_locked_artifacts
    from alce.object_errors.inference_engine import LockedPipeline
    from alce.object_errors.protocol_provenance import working_tree_changes

    settings = qc_settings()
    output = resolve_path("experiments") / "v5" / "qc_final"
    if (output / "final_report.json").is_file():
        raise RuntimeError(f"{output} already holds the one v5-qc final evaluation")
    protocol = read_protocol()
    if protocol is None:
        raise RuntimeError("lock the protocol first (alce v5-qc-lock)")
    _require_unchanged(protocol)
    verification = verify_locked_artifacts()
    pipeline = LockedPipeline.from_artifacts("cpu", verify_artifacts=False, load_models=False)
    menu = protocol_menu(protocol)
    grid = multipliers(settings)
    stats = Statistics(int(settings["bootstrap"]["resamples"]), int(settings["bootstrap"]["seed"]))
    sizes, ground_truth, buckets = _shared_inputs()
    with final_test_access(FINAL_TEST_REASON):
        split = load_split(FINAL_TEST, pipeline, sizes, ground_truth, buckets)
        calibrated = split.context.calibrated
        prediction = split.predict(calibrated)
        decisions = decision_frame(pipeline, protocol, calibrated, prediction, split.image_ids)
        predicted, _ = predicted_values(pipeline, menu, calibrated, prediction, split.image_ids)
        table, objects = realized_table(split)
        realized = evaluate_menu(table, prediction["kept_regions"], menu, pipeline.parameters)
        base = run_configuration(
            split.context,
            pipeline.aggregation,
            pipeline.parameters,
            pipeline.p1,
            pipeline.side,
            pipeline.glance,
            pipeline.verify,
            pipeline.source,
        )
        p5 = _p5_policy(split, base)
    _log("final_test closed; building the report")
    groups, count = split.groups, len(split.image_ids)
    reference = pd.read_parquet(
        resolve_path("experiments") / "v5" / "p5" / "per_image_final_test.parquet"
    ).set_index("image_id")
    p5_routes_reproduced = float(
        np.mean(p5["_routes"] == reference["route__cost_sensitive"].reindex(split.image_ids))
    )
    report = {
        "version": protocol["version"],
        "split": FINAL_TEST,
        "final_test_status": "historical holdout: already used in the P5 final evaluation "
        "(2026-12-12) and reused once here after the v5-qc lock; it is not an untouched test "
        "set, and the v5-qc method was designed after the P5 results were known",
        "images": count,
        "cost_unit": "simulated seconds of the V5 workflow model (not measured human time)",
        "quality_measure": "severity-weighted residual GT errors / severity-weighted GT objects, "
        "pooled over the split; critical missed objects per image",
        "git_commit": git_commit(),
        "working_tree_changes": working_tree_changes(),
        "working_tree_note": "uncommitted files are UI/API work outside this evaluation path",
        "locked_artifacts_verified": verification["verified_files"],
        "protocol_sha256": _sha256(protocol_path()),
        "weighted_objects_check_max_difference": _round(
            np.abs(p5["_weighted_objects"] - objects).max(), 8
        ),
        "p5_policy_route_agreement_with_p5_report": _round(p5_routes_reproduced),
        "unreviewed_prelabels_weighted_error_rate": _round(table.weight.sum() / objects.sum()),
        "targets": {},
    }
    per_image = decisions.copy()
    per_image["realized_weighted_objects"] = objects
    p5_row = {k: v for k, v in p5.items() if not k.startswith("_")}
    for target, entry in protocol["targets"].items():
        value = float(target)
        methods = {}
        for mode in ("conservative", "point"):
            mu = entry["multiplier"][mode]
            if mu is None:
                continue
            choice = np.argmin(predicted.workload + float(mu) * predicted.residual, axis=0)
            methods[f"proposed_{mode}_mu"] = outcome(realized, choice, objects, menu)
        primary = methods[f"proposed_{protocol['multiplier_mode']}_mu"]
        if not np.array_equal(primary["_choice"], decisions[f"qc__{target}__option"].to_numpy(int)):
            raise RuntimeError("decision_frame and the evaluation disagree")
        for name, key in (
            ("best_single_option_from_cal_b", "best_single_option"),
            ("manual_only_from_cal_b", "best_manual_option"),
        ):
            if entry[key] is not None:
                methods[name] = outcome(realized, np.full(count, entry[key]), objects, menu)
        oracle_mu = calibrate(realized, realized, objects, groups, value, grid, settings)["point"]
        oracle_choice = np.argmin(realized.workload + oracle_mu * realized.residual, axis=0)
        methods["oracle_per_image_ground_truth_ceiling"] = outcome(
            realized, oracle_choice, objects, menu
        )
        single = methods.get("best_single_option_from_cal_b")
        oracle = methods["oracle_per_image_ground_truth_ceiling"]
        differences = {
            "proposed - p5_locked_policy": stats.difference(
                groups, primary["_workload"], p5["_workload"]
            )
        }
        for name in ("best_single_option_from_cal_b", "manual_only_from_cal_b"):
            if name in methods:
                differences[f"proposed - {name}"] = stats.difference(
                    groups, primary["_workload"], methods[name]["_workload"]
                )
        captured = None
        if single is not None:
            differences["oracle - best_single_option_from_cal_b"] = stats.difference(
                groups, oracle["_workload"], single["_workload"]
            )
            captured = (single["_workload"].mean() - primary["_workload"].mean()) / max(
                single["_workload"].mean() - oracle["_workload"].mean(), 1e-9
            )
        report["targets"][target] = {
            "is_primary": value == float(protocol["primary_target"]),
            "locked_multiplier": entry["multiplier"],
            "best_single_option": _describe(menu, entry["best_single_option"]),
            "manual_only_option": _describe(menu, entry["best_manual_option"]),
            "methods": {name: _method_row(values, value) for name, values in methods.items()},
            "p5_locked_policy": {
                **p5_row,
                "meets_target": bool(p5["weighted_error_rate"] <= value),
            },
            "paired_workload_differences": differences,
            "share_of_oracle_saving_captured": _round(captured),
            "manual_detection_vs_oracle": _manual_detection(
                primary["_choice"], oracle_choice, menu
            ),
        }
        per_image[f"qc__{target}__realized_workload"] = primary["_workload"]
        per_image[f"qc__{target}__realized_weighted_residual"] = primary["_residual"]
        per_image[f"qc__{target}__oracle_option"] = oracle_choice
        _log(f"target {target} done")
    per_image["p5_policy_realized_workload"] = p5["_workload"]
    output.mkdir(parents=True, exist_ok=True)
    per_image.reset_index().to_parquet(output / "per_image_final_test.parquet", index=False)
    (output / "final_report.json").write_text(
        json.dumps(report, indent=1, default=float), encoding="utf-8"
    )
    _log(f"wrote {output / 'final_report.json'}")
    return report
