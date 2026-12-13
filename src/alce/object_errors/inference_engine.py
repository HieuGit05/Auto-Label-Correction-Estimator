"""V5 P6: the locked object-centric pipeline on new detector predictions (no GT).

One code path for the offline experiments and the serving API:
  predictions (YOLO26s rows) + image sizes
    -> box features, head A, head B1, P2 count baseline, head B2   (corruption_experiment)
    -> cal-A isotonic maps, Duplicate Rule                         (head_calibration, box_rules)
    -> missing counts, regions, expectations, workflow frames       (predicted_configuration)
    -> cost-sensitive route of the 4 internal workflows, 3 decisions (decision_policy)
Every setting comes from the P5 final protocol (models/v5/final); nothing is tuned here and no
ground truth is read. All seconds are a simulated annotation cost estimate of the V5 workflow
model, never a measured human annotation time.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from alce.configuration import load_configuration, resolve_path
from alce.object_errors import decision_policy as policy
from alce.object_errors.aggregation_experiment import (
    WORKFLOWS,
    p1_protocol,
    predicted_configuration,
)
from alce.object_errors.box_rules import apply_box_rules, redundant_duplicates
from alce.object_errors.effort_score import correction_ratio, effort_score
from alce.object_errors.head_calibration import HeadCalibration
from alce.object_errors.severity import size_bucket_of_area
from alce.object_errors.workflow_cost import ITEM_CANDIDATE, ITEM_PRELABEL, ITEM_REGION

SIMULATED_COST_LABEL = "simulated annotation cost estimate"
COST_DISCLAIMER = (
    "All seconds are a simulated annotation cost estimate of the V5 workflow model "
    "(cost profile base_v1), not measured human annotation time."
)
SAVING_DISCLAIMER = (
    "The estimated saving against Manual Annotation mostly reflects having YOLO pre-labels at "
    "all; it is not a contribution of ALCE alone. ALCE's own contribution is the expected "
    "decision benefit against always choosing Quick Review."
)
PREDICTION_FIELDS = ["image_id", "pred_id", "x1", "y1", "x2", "y2", "class_id", "confidence"]
BOX = ["x1", "y1", "x2", "y2"]
CONTEXT = ["class_id", "confidence", "size_bucket", *BOX]
# The locked offline pipeline stores raw B2 cell probabilities as float16 before calibration
# (head_scoring.score_region_head); serving applies the same rounding for parity with P5.
REGION_STORAGE_DTYPE = np.float16
SUB_MODES = {"targeted_model": "targeted", "full_review": "full_review"}
WORKFLOW_DISPLAY = {
    "quick_review": "Quick Review",
    "targeted_model": "Targeted Correction",
    "full_review": "Full Review",
    "manual": "Manual Annotation",
}
WORKFLOW_QUANTITIES = (
    "search_seconds",
    "verification_seconds",
    "correction_seconds",
    "annotation_workload",
    "residual_errors",
    "residual_cost",
    "decision_objective",
)


# --- shared scoring of arbitrary predictions (offline variants, weak detector, serving) ---------


def raw_scores_with_context(predictions, sizes, locked, device, models=None) -> dict:
    """Raw locked-head scores of arbitrary predictions plus box context (class, confidence,
    size bucket, coordinates) for the box rules, severity and display."""
    from alce.object_errors.corruption_experiment import variant_raw_scores

    raw = variant_raw_scores(predictions, sizes, locked, device, models)
    targets = load_configuration("v5/targets")["size_buckets"]
    threshold = float(load_configuration("detector")["predict"]["prelabel_confidence_threshold"])
    boxes = predictions[predictions["confidence"] >= threshold][
        ["image_id", "pred_id", "class_id", "confidence", *BOX]
    ]
    boxes = raw["prelabel_features"][["image_id", "pred_id"]].merge(
        boxes, on=["image_id", "pred_id"], how="left", validate="one_to_one"
    )
    area = (boxes["x2"] - boxes["x1"]) * (boxes["y2"] - boxes["y1"])
    boxes["size_bucket"] = size_bucket_of_area(
        area, float(targets["small_maximum_area"]), float(targets["medium_maximum_area"])
    )
    raw["prelabel_boxes"] = boxes.reset_index(drop=True)
    candidates = raw["candidates"].merge(
        raw["kept_boxes"][raw["kept_boxes"]["kind"] == "candidate"][["image_id", "pred_id", *BOX]],
        on=["image_id", "pred_id"],
        how="left",
    )
    candidate_area = (candidates["x2"] - candidates["x1"]) * (candidates["y2"] - candidates["y1"])
    raw["candidates"] = raw["candidates"].assign(
        size_bucket=size_bucket_of_area(
            candidate_area.to_numpy(),
            float(targets["small_maximum_area"]),
            float(targets["medium_maximum_area"]),
        )
    )
    raw["kept_boxes"] = raw["kept_boxes"].reset_index(drop=True)
    return raw


def calibrated_prediction_scores(
    predictions,
    sizes,
    locked,
    calibrator,
    aggregation,
    device,
    models=None,
    region_storage_dtype=None,
) -> dict:
    """Raw locked-head scores of arbitrary predictions, calibrated, with the box rules.
    `region_storage_dtype` rounds the raw B2 cell probabilities like the stored offline scores
    (head_scoring.score_region_head writes float16; the locked P5 numbers used those)."""
    from alce.object_errors.corruption_experiment import locked_prelabel_scores

    raw = raw_scores_with_context(predictions[PREDICTION_FIELDS], sizes, locked, device, models)
    if region_storage_dtype is not None:
        stored = raw["region"]["probabilities"].astype(region_storage_dtype)
        raw["region"] = {**raw["region"], "probabilities": stored.astype(np.float32)}
    head = None if models is None else models.object_error_head
    prelabels = locked_prelabel_scores(raw["prelabel_features"], locked, head).merge(
        raw["prelabel_boxes"][["image_id", "pred_id", *CONTEXT]], on=["image_id", "pred_id"]
    )
    boxes = raw["kept_boxes"]
    candidates = raw["candidates"].merge(
        boxes[boxes["kind"] == "candidate"][["image_id", "pred_id", "confidence", *BOX]],
        on=["image_id", "pred_id"],
        how="left",
        validate="one_to_one",
    )
    calibrated = calibrator.apply(
        {
            "prelabels": prelabels,
            "candidates": candidates,
            "images": raw["images"],
            "region": raw["region"],
        }
    )
    return apply_box_rules(calibrated, aggregation)


# --- the locked pipeline ------------------------------------------------------------------------


def read_quality_constrained_protocol() -> dict | None:
    from alce.object_errors.quality_constrained_protocol import read_protocol

    return read_protocol()


def final_directory() -> Path:
    return resolve_path("models") / "v5" / "final"


def serving_directory() -> Path:
    return resolve_path("models") / "v5" / "serving"


def level_of(score: np.ndarray, cuts: dict) -> np.ndarray:
    return np.where(
        score >= cuts["high_from"],
        "high",
        np.where(score >= cuts["medium_from"], "medium", "low"),
    )


@dataclass
class LockedPipeline:
    """Every locked input of the P5 final protocol, loaded once."""

    locked: dict
    protocol: dict
    calibrator: HeadCalibration
    aggregation: dict
    parameters: object
    p1: dict
    side: int
    glance: float
    verify: float
    source: str
    decisions: dict
    cut_points: dict
    severity_priors: object
    severity_settings: object
    tolerance_iou: float
    minimum_iou: float
    device: str
    models: object = None
    # v5-qc protocol (models/v5/qc/qc_protocol.json), additive; None when not locked yet
    quality_constrained: dict | None = None

    @classmethod
    def from_artifacts(
        cls,
        device: str = "cpu",
        region_grid: list[int] | None = None,
        verify_artifacts: bool = True,
        load_models: bool = True,
    ) -> LockedPipeline:
        """`region_grid` (B2 cells, rows x columns) comes from the serving manifest; the locked
        P3 grid is 45 x 80 (16-pixel cells of a 1280 x 720 BDD image)."""
        from alce.object_errors.aggregation_experiment import aggregation_settings
        from alce.object_errors.locked_models import LockedHeadModels
        from alce.object_errors.severity import SeverityPriors, SeveritySettings
        from alce.object_errors.workflow_cost import WorkflowParameters

        if verify_artifacts:
            from alce.object_errors.final_evaluation import verify_locked_artifacts

            verify_locked_artifacts()
        directory = final_directory()
        protocol = json.loads((directory / "final_protocol.json").read_text(encoding="utf-8"))
        locked = json.loads((directory / "locked_protocol.json").read_text(encoding="utf-8"))
        if region_grid is None:
            region_grid = read_serving_manifest()["region_grid"]
        locked["region_grid"] = [int(value) for value in region_grid]
        workflow_values = load_configuration("v5/workflow")
        parameters = WorkflowParameters.from_configuration(None, workflow_values)
        p1 = p1_protocol(workflow_values["version"])
        if asdict(p1["efforts"]) != locked["constant_workflow_efforts_p1"]:
            raise RuntimeError("constant workflow efforts differ from the locked protocol")
        targets = load_configuration("v5/targets")
        priors = SeverityPriors.from_dict(
            json.loads((directory / "severity_priors.json").read_text(encoding="utf-8"))
        )
        architecture = protocol["architecture"]
        if architecture["severity_weighting"]["method"] != "assigned_class":
            raise RuntimeError("serving implements the assigned-class severity weighting only")
        return cls(
            locked=locked,
            protocol=protocol,
            calibrator=HeadCalibration.from_dict(locked["calibration_maps"]),
            aggregation=aggregation_settings(),
            parameters=parameters,
            p1=p1,
            side=int(locked["region_side_cells"]),
            glance=float(locked["targeted_glance_seconds"]),
            verify=float(locked["targeted_verify_seconds"]),
            source=locked["missing_count_source"],
            decisions=dict(architecture["decision_outputs"]),
            cut_points=dict(architecture["effort_levels"]),
            severity_priors=priors,
            severity_settings=SeveritySettings.from_configuration(),
            tolerance_iou=float(targets["localization"]["severity_tolerance_iou"]),
            minimum_iou=float(targets["localization"]["severity_minimum_iou"]),
            device=device,
            models=LockedHeadModels.load(locked, device) if load_models else None,
            quality_constrained=read_quality_constrained_protocol(),
        )

    # -- scoring --

    def score(self, predictions: pd.DataFrame, sizes: pd.DataFrame) -> dict:
        """Scores of every image in `sizes` (image_id, width, height). `predictions` holds all
        detector rows (below the pre-label threshold too: they are B1 candidates)."""
        if sizes["image_id"].duplicated().any():
            raise ValueError("duplicate image ids")
        calibrated = calibrated_prediction_scores(
            predictions,
            sizes,
            self.locked,
            self.calibrator,
            self.aggregation,
            self.device,
            self.models,
            REGION_STORAGE_DTYPE,
        )
        prediction = predicted_configuration(
            calibrated,
            sizes,
            self.aggregation,
            self.parameters,
            self.p1,
            self.side,
            self.glance,
            self.verify,
            self.source,
        )
        per_image = self.per_image_frame(calibrated, prediction)
        if self.quality_constrained is not None:
            from alce.object_errors.quality_constrained_protocol import decision_frame

            per_image = per_image.join(
                decision_frame(
                    self, self.quality_constrained, calibrated, prediction, per_image.index
                )
            )
        return {
            "calibrated": calibrated,
            "prediction": prediction,
            "per_image": per_image,
            "boxes": self.box_frame(calibrated),
        }

    def per_image_frame(self, calibrated: dict, prediction: dict) -> pd.DataFrame:
        """Column names follow experiments/v5/p5/per_image_final_test.parquet (parity)."""
        expectations = prediction["expectations"]
        predicted = prediction["predicted"]
        frame = expectations.copy()
        for column in predicted.columns:
            frame[f"predicted__{column}"] = predicted[column].reindex(frame.index)
        route = policy.route_cost_sensitive(predicted.reindex(frame.index), WORKFLOWS)
        frame["route__cost_sensitive"] = route
        frame["decision"] = pd.Series(route, index=frame.index).map(self.decisions)
        frame["correction_sub_mode"] = pd.Series(route, index=frame.index).map(SUB_MODES)
        ratio = correction_ratio(
            expectations["predicted_correction_cost"],
            expectations["expected_ground_truth"],
            self.parameters.create,
        )
        frame["predicted_correction_ratio"] = np.asarray(ratio, float)
        frame["predicted_effort_score"] = effort_score(ratio)
        for name, cuts in self.cut_points.items():
            frame[f"predicted_effort_level_{name}"] = level_of(
                frame["predicted_effort_score"].to_numpy(), cuts
            )
        workflows = frame[[c for c in frame.columns if c.startswith("predicted__")]].rename(
            columns=lambda c: c[len("predicted__") :]
        )
        manual = workflows["manual__annotation_workload"].to_numpy(float)
        chosen = policy.picked(workflows, route, "annotation_workload")
        frame["estimated_recommended_workload"] = chosen
        frame["estimated_ai_assisted_workload"] = chosen
        frame["estimated_manual_workload"] = manual
        frame["estimated_saving"] = manual - chosen
        frame["estimated_saving_rate"] = np.where(
            manual > 0, (manual - chosen) / np.where(manual > 0, manual, 1.0), np.nan
        )
        frame["predicted_residual_errors_chosen"] = policy.picked(
            workflows, route, "residual_errors"
        )
        frame["predicted_decision_objective_chosen"] = policy.picked(
            workflows, route, "decision_objective"
        )
        frame["expected_decision_benefit_vs_quick_review"] = workflows[
            "quick_review__decision_objective"
        ].to_numpy(float) - frame["predicted_decision_objective_chosen"].to_numpy(float)
        counts = prediction["counts"].reindex(frame.index)
        for column in counts.columns:
            frame[f"missing_count__{column}"] = counts[column]
        frame["severity_quality_score"] = self.severity_quality(calibrated, prediction)
        return frame

    def severity_quality(self, calibrated: dict, prediction: dict) -> pd.Series:
        from alce.object_errors.severity import predicted_quality

        return predicted_quality(
            calibrated,
            prediction["counts"],
            self.severity_priors,
            self.severity_settings,
            self.tolerance_iou,
            self.minimum_iou,
        ).reindex(prediction["expectations"].index)

    def box_frame(self, calibrated: dict) -> pd.DataFrame:
        """Calibrated head-A parts of every pre-label, the Duplicate Rule flag and the
        assigned-class severity (object weight and expected severity contribution)."""
        from alce.object_errors.severity import matched_severity, prelabel_severity_inputs

        boxes = calibrated["prelabels"].copy()
        duplicate = (self.aggregation.get("box_rules") or {}).get("duplicate") or {}
        if duplicate.get("enabled", False) and len(boxes):
            boxes["duplicate_rule_flag"] = redundant_duplicates(
                boxes, float(duplicate["minimum_iou"])
            )
        else:
            boxes["duplicate_rule_flag"] = False
        inputs = prelabel_severity_inputs(
            boxes,
            self.severity_priors,
            self.severity_settings,
            self.tolerance_iou,
            self.minimum_iou,
        )
        boxes["severity_object_weight"] = inputs["weight"]
        boxes["expected_severity"] = inputs["keep"] * matched_severity(
            inputs["weight"], inputs["localization"], inputs["relabel"], inputs["relabel_factor"]
        ) + self.severity_settings.false_box_weight * boxes["p_delete"].to_numpy(float)
        boxes["is_critical_class"] = np.isin(
            boxes["class_id"].to_numpy(int), list(self.severity_settings.critical_class_ids)
        )
        return boxes


# --- one image as an API payload ----------------------------------------------------------------


def _number(value) -> float | None:
    if value is None:
        return None
    value = float(value)
    return None if not np.isfinite(value) else round(value, 6)


def suggested_action_threshold() -> float:
    """Visualization threshold of configs/v5/serving.yaml (display only)."""
    return float(load_configuration("v5/serving")["visualization"]["suggested_action_threshold"])


def suggested_box_action(row: pd.Series, threshold: float = 0.5) -> str:
    """Inspection hint of one pre-label from its own probabilities (display only; the route
    and the targeted flags of the locked pipeline are not changed by it). `threshold` is the
    visualization threshold of configs/v5/serving.yaml."""
    if bool(row["duplicate_rule_flag"]):
        return "delete_duplicate"
    keep = 1.0 - float(row["p_delete"])
    candidates = {
        "check_delete": float(row["p_delete"]),
        "check_resize": keep * float(row["p_resize_given_keep"]),
        "check_relabel": keep * float(row["p_relabel_given_keep"]),
    }
    action, probability = max(candidates.items(), key=lambda item: item[1])
    return action if probability >= threshold else "keep"


def quality_constrained_block(
    pipeline: LockedPipeline, row: pd.Series, ranked_region_keys: list[int] = ()
) -> dict | None:
    """The v5-qc decision of one image: the product decision. The `decision` block keeps the P5
    policy as the research baseline (historical P6 checks read it)."""
    if pipeline.quality_constrained is None:
        return None
    from alce.object_errors.quality_constrained_protocol import payload_block

    return payload_block(pipeline.quality_constrained, row, ranked_region_keys)


def image_payload(pipeline: LockedPipeline, scored: dict, image_id: str) -> dict:
    """The GT-free inference answer for one image (P6 API, schema version v5-serving-1)."""
    from alce.data.schema import bdd_class_name

    frame = scored["per_image"]
    if image_id not in frame.index:
        raise KeyError(image_id)
    row = frame.loc[image_id]
    prediction = scored["prediction"]
    calibrated = scored["calibrated"]
    route = str(row["route__cost_sensitive"])
    flags = prediction["flags"]
    flags = flags[flags["image_id"] == image_id]
    flagged = {
        kind: set(flags.loc[flags["item_kind"] == kind, "item_key"].astype(int))
        for kind in (ITEM_PRELABEL, ITEM_CANDIDATE, ITEM_REGION)
    }
    threshold = suggested_action_threshold()
    boxes = scored["boxes"]
    boxes = boxes[boxes["image_id"] == image_id].sort_values("pred_id")
    box_items = []
    for _, box in boxes.iterrows():
        box_items.append(
            {
                "pred_id": int(box["pred_id"]),
                "class_id": int(box["class_id"]),
                "class_name": bdd_class_name(int(box["class_id"])),
                "confidence": _number(box["confidence"]),
                "xyxy": [_number(box[c]) for c in BOX],
                "size_bucket": str(box["size_bucket"]),
                "p_delete": _number(box["p_delete"]),
                "p_duplicate_given_delete": _number(box["p_duplicate_given_delete"]),
                "p_resize_given_keep": _number(box["p_resize_given_keep"]),
                "p_severe_resize_given_keep": _number(box["p_severe_given_keep"]),
                "p_relabel_given_keep": _number(box["p_relabel_given_keep"]),
                "predicted_iou": _number(box["predicted_iou"]),
                "expected_events": {
                    "delete": _number(box["event_delete"]),
                    "duplicate": _number(box["event_duplicate"]),
                    "resize": _number(box["event_resize"]),
                    "relabel": _number(box["event_relabel"]),
                },
                "duplicate_rule_flag": bool(box["duplicate_rule_flag"]),
                "is_critical_class": bool(box["is_critical_class"]),
                "severity_object_weight": _number(box["severity_object_weight"]),
                "expected_severity": _number(box["expected_severity"]),
                "targeted_flag": int(box["pred_id"]) in flagged[ITEM_PRELABEL],
                "suggested_action": suggested_box_action(box, threshold),
            }
        )
    candidates = calibrated["candidates"]
    candidates = candidates[candidates["image_id"] == image_id].sort_values(
        "p_missing", ascending=False
    )
    merged = prediction["merged"]
    # one candidate may absorb several regions: its merged mass is their sum (as model_flags)
    merged = merged[merged["image_id"] == image_id].groupby("pred_id")["expected_objects"].sum()
    candidate_items = [
        {
            "pred_id": int(candidate["pred_id"]),
            "class_id": int(candidate["class_id"]),
            "class_name": bdd_class_name(int(candidate["class_id"])),
            "confidence": _number(candidate["confidence"]),
            "xyxy": [_number(candidate[c]) for c in BOX],
            "size_bucket": str(candidate["size_bucket"]),
            "p_missing": _number(candidate["p_missing"]),
            "merged_region_expected_objects": _number(merged.get(int(candidate["pred_id"]), 0.0)),
            "targeted_flag": int(candidate["pred_id"]) in flagged[ITEM_CANDIDATE],
        }
        for _, candidate in candidates.iterrows()
    ]
    regions = prediction["kept_regions"]
    regions = regions[regions["image_id"] == image_id].sort_values(
        "expected_objects", ascending=False
    )
    region_items = [
        {
            "region_key": int(region["region_key"]),
            "priority": position + 1,
            "xyxy": [_number(region[c]) for c in BOX],
            "peak_xy": [_number(region["peak_x"]), _number(region["peak_y"])],
            "expected_objects": _number(region["expected_objects"]),
            "area_fraction": _number(region["area_fraction"]),
            "targeted_flag": int(region["region_key"]) in flagged[ITEM_REGION],
        }
        for position, (_, region) in enumerate(regions.iterrows())
    ]
    region_scores = calibrated["region"]
    position = int(np.flatnonzero(np.asarray(region_scores["image_id"]) == image_id)[0])
    heatmap = np.asarray(region_scores["cell_expected_objects"][position], float)
    workflows = []
    for workflow in WORKFLOWS:
        workflows.append(
            {
                "workflow": workflow,
                "display_name": WORKFLOW_DISPLAY[workflow],
                "decision": pipeline.decisions[workflow],
                "is_recommended": workflow == route,
                **{
                    quantity: _number(row[f"predicted__{workflow}__{quantity}"])
                    for quantity in WORKFLOW_QUANTITIES
                },
                # the locked pipeline predicts no critical residual errors (P5 amendment:
                # severity-weighted / critical residual risk is GT-derived only)
                "residual_critical_errors": None,
            }
        )
    decision = str(row["decision"])
    level_details = {
        name: {"level": str(row[f"predicted_effort_level_{name}"]), **cuts}
        for name, cuts in pipeline.cut_points.items()
    }
    return {
        "schema_version": "v5-serving-1",
        "mode": "inference",
        "image_id": image_id,
        "uses_ground_truth": False,
        "cost_label": SIMULATED_COST_LABEL,
        "disclaimers": {"cost": COST_DISCLAIMER, "saving": SAVING_DISCLAIMER},
        "decision": {
            "decision": decision,
            "correction_sub_mode": None
            if pd.isna(row["correction_sub_mode"])
            else str(row["correction_sub_mode"]),
            "internal_workflow": route,
            "workflow_display_name": WORKFLOW_DISPLAY[route],
            "role": "research baseline (P5 policy); the product decision is quality_constrained",
            "policy": "cost-sensitive (lambda "
            f"{pipeline.parameters.penalty_factor:g}, profile {pipeline.parameters.profile_name})",
            "reason": decision_reason(row, route),
        },
        "effort": {
            "effort_score": _number(row["predicted_effort_score"]),
            "level": str(row["predicted_effort_level_original"]),
            "level_cut_points": "original",
            "level_details": level_details,
            "correction_ratio": _number(row["predicted_correction_ratio"]),
        },
        "quality": {
            "prediction_quality_score": _number(row["predicted_pqs"]),
            "predicted_normalized_error": _number(row["predicted_normalized_error"]),
            "severity_quality_score": _number(row["severity_quality_score"]),
        },
        "costs": {
            "label": SIMULATED_COST_LABEL,
            "estimated_correction_cost": _number(row["predicted_correction_cost"]),
            "estimated_recommended_workload": _number(row["estimated_recommended_workload"]),
            "recommended_workload_is_ai_assisted": decision != "manual_annotation",
            "estimated_manual_workload": _number(row["estimated_manual_workload"]),
            "estimated_saving": _number(row["estimated_saving"]),
            "estimated_saving_rate": _number(row["estimated_saving_rate"]),
            "expected_decision_benefit_vs_quick_review": _number(
                row["expected_decision_benefit_vs_quick_review"]
            ),
        },
        "risk": {
            "residual_errors": _number(row["predicted_residual_errors_chosen"]),
            "residual_critical_errors": None,
            "residual_critical_errors_note": (
                "not predicted by the locked pipeline; GT-derived in Evaluation Mode only"
            ),
        },
        "expected_operations": {
            "add": _number(row["expected_add"]),
            "delete": _number(row["expected_delete"]),
            "resize": _number(row["expected_resize"]),
            "relabel": _number(row["expected_relabel"]),
            "duplicate": _number(row["expected_duplicate"]),
            "ground_truth_objects": _number(row["expected_ground_truth"]),
            "prelabel_count": int(row["prelabel_count"]),
        },
        "missing": {
            "expected_add_b1": _number(row["expected_add_b1"]),
            "expected_add_b2_region_share": _number(row["expected_add_region_share"]),
            "b2_region_count": _number(region_scores["region_count"][position]),
            "count_source": pipeline.source,
            "candidates": candidate_items,
            "regions": region_items,
            "heatmap": {
                "rows": int(heatmap.shape[0]),
                "columns": int(heatmap.shape[1]),
                "values": np.round(heatmap, 5).tolist(),
                "quantity": "calibrated expected missing objects per B2 cell",
            },
        },
        "workflows": workflows,
        "quality_constrained": quality_constrained_block(
            pipeline, row, [item["region_key"] for item in region_items]
        ),
        "boxes": box_items,
        "visualization": {
            "suggested_action_threshold": threshold,
            "note": "display only; not used by the estimator or the decision policy",
        },
    }


def decision_reason(row: pd.Series, route: str) -> dict:
    """Structured, number-based reason of the locked cost-sensitive choice (no free text
    generation): the chosen workflow has the lowest expected J = workload + lambda * residual
    cost; the facts listed are the inputs of that comparison."""
    objectives = {w: float(row[f"predicted__{w}__decision_objective"]) for w in WORKFLOWS}
    ordered = sorted(objectives.items(), key=lambda item: item[1])
    runner_up = ordered[1] if ordered[0][0] == route else ordered[0]
    return {
        "rule": "lowest expected J (workload + lambda x residual error cost) of 4 workflows",
        "chosen_objective": _number(objectives[route]),
        "runner_up_workflow": runner_up[0],
        "runner_up_objective": _number(runner_up[1]),
        "margin_to_runner_up": _number(runner_up[1] - objectives[route]),
        "expected_add": _number(row["expected_add"]),
        "expected_prelabel_errors": _number(row["expected_prelabel_error_objects"]),
        "prelabel_count": int(row["prelabel_count"]),
    }


# --- serving manifest ---------------------------------------------------------------------------


def read_serving_manifest() -> dict:
    path = serving_directory() / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing: run `alce v5-serving-manifest` first")
    return json.loads(path.read_text(encoding="utf-8"))
