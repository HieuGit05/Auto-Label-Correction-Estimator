"""Workflow model with one detection model shared by every workflow.

Every workflow is built from the same four components (simulated seconds, not measured time):
  search        looking for objects nobody has boxed yet (whole image or a flagged region)
  verification  looking at existing boxes (quick pass, full check, opening a targeted task)
  correction    CVAT operations on the errors that were found (create / delete / resize /
                relabel unit weights)
  residual      errors not found; they stay wrong. Residual cost = their fix cost; the decision
                objective weighs it with penalty_factor (lambda, a value judgement, not a time)
annotation_workload = search + verification + correction
decision_objective  = annotation_workload + lambda x residual cost

Workflows differ only in where and how long they search and check:
  quick_review  glance over the image + quick pass over every box
  targeted      quick_review + setup + full check of each flagged box / candidate + search of
                each flagged region
  full_review   full scan of the image + full check of every box
  manual        full scan of the image, every object drawn from scratch (no pre-label)

Detection (consistent_search model, Koopman's random-search law): spending t seconds of search
over a fraction f of the image finds an object of size bucket b with probability
1 - exp(-(t / f) / tau_search[b]); checking a box for t seconds finds its error with probability
1 - exp(-t / tau_box[b]). Effort on the same object adds up (glance + region search; quick pass
+ full check). The time constants are derived from anchor probabilities, not set per workflow.

Other detection models, for comparison only:
  legacy_ideal_review  the P1 v1 model: glance / quick pass find an error with fixed per-size
                       probabilities, flagged items, full review and manual find everything
  perfect              every pass finds every error (degenerate upper bound)

Flag rule for one item with error probability p, fix cost c, detection d_u unflagged and d_f
flagged, check time t: E[J] unflagged - E[J] flagged = p * c * (lambda - 1) * (d_f - d_u) - t.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from alce.object_errors.object_targets import (
    MISSING_CANDIDATE,
    SIZE_LARGE,
    SIZE_MEDIUM,
    SIZE_SMALL,
)

ITEM_PRELABEL = "prelabel"
ITEM_CANDIDATE = "candidate"
ITEM_REGION = "region"

WORKFLOW_QUICK_REVIEW = "quick_review"
WORKFLOW_TARGETED = "targeted"
WORKFLOW_MANUAL = "manual"
WORKFLOW_FULL_REVIEW = "full_review"

DETECTION_CONSISTENT_SEARCH = "consistent_search"
DETECTION_LEGACY_IDEAL_REVIEW = "legacy_ideal_review"
DETECTION_PERFECT = "perfect"
DETECTION_MODELS = (DETECTION_CONSISTENT_SEARCH, DETECTION_LEGACY_IDEAL_REVIEW, DETECTION_PERFECT)

SIZE_BUCKETS = (SIZE_SMALL, SIZE_MEDIUM, SIZE_LARGE)
QUANTITIES = (
    "search_seconds",
    "verification_seconds",
    "correction_seconds",
    "annotation_workload",
    "residual_errors",
    "residual_cost",
    "decision_objective",
)


def time_constant_from_anchor(seconds: float, probability: float) -> float:
    """tau such that 1 - exp(-seconds / tau) = probability."""
    if not 0.0 < probability < 1.0 or seconds <= 0:
        raise ValueError("anchor needs 0 < probability < 1 and positive seconds")
    return float(-seconds / np.log1p(-probability))


def exponential_detection(effort, time_constant) -> np.ndarray:
    effort = np.asarray(effort, dtype=float)
    time_constant = np.asarray(time_constant, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        detection = 1.0 - np.exp(-effort / np.where(time_constant > 0, time_constant, 1.0))
    return np.where(time_constant > 0, detection, (effort > 0).astype(float))


@dataclass(frozen=True)
class WorkflowParameters:
    profile_name: str = "base_v1"
    # CVAT operation weights (configs/cost_profiles.yaml; create = add)
    create: float = 10.0
    delete: float = 1.5
    resize: float = 4.0
    relabel: float = 2.5
    # review step times
    glance_seconds: float = 3.0
    full_scan_seconds: float = 5.0
    quick_check_seconds: float = 0.5
    verify_seconds: float = 2.0
    region_check_seconds: float = 3.0
    targeted_setup_seconds: float = 5.0
    # detection
    detection_model: str = DETECTION_CONSISTENT_SEARCH
    search_time_constants: tuple[float, float, float] = (28.47, 4.33, 4.33)
    box_check_time_constants: tuple[float, float, float] = (4.75, 0.72, 0.72)
    legacy_glance_detection: tuple[float, float, float] = (0.1, 0.5, 0.5)
    minimum_region_side_pixels: float = 64.0
    image_area_pixels: float = 1280.0 * 720.0
    penalty_factor: float = 2.0

    def __post_init__(self):
        if self.detection_model not in DETECTION_MODELS:
            raise ValueError(f"detection_model must be one of {DETECTION_MODELS}")
        if self.penalty_factor < 0:
            raise ValueError("penalty_factor must be non-negative")

    @classmethod
    def from_configuration(
        cls,
        profile_name: str | None = None,
        workflow_values: dict | None = None,
        cost_values: dict | None = None,
    ) -> WorkflowParameters:
        from alce.configuration import load_configuration

        workflow_values = workflow_values or load_configuration("v5/workflow")
        cost_values = cost_values or load_configuration("cost_profiles")
        profile_name = profile_name or workflow_values["default_profile"]
        operations = cost_values["profiles"][profile_name]
        steps = workflow_values["review_steps"][profile_name]
        anchors = workflow_values["detection_anchors"]
        search_anchor, box_anchor = anchors["search"], anchors["box_check"]
        return cls(
            profile_name=profile_name,
            create=float(operations["add"]),
            delete=float(operations["delete"]),
            resize=float(operations["resize"]),
            relabel=float(operations["relabel"]),
            glance_seconds=float(steps["glance"]),
            full_scan_seconds=float(operations["scan"]),
            quick_check_seconds=float(steps["quick_check_per_box"]),
            verify_seconds=float(operations["verify"]),
            region_check_seconds=float(steps["region_check"]),
            targeted_setup_seconds=float(steps["targeted_setup"]),
            detection_model=str(workflow_values["detection_model"]),
            search_time_constants=tuple(
                time_constant_from_anchor(search_anchor["seconds"], search_anchor[size])
                for size in SIZE_BUCKETS
            ),
            box_check_time_constants=tuple(
                time_constant_from_anchor(box_anchor["seconds"], box_anchor[size])
                for size in SIZE_BUCKETS
            ),
            legacy_glance_detection=tuple(float(search_anchor[size]) for size in SIZE_BUCKETS),
            minimum_region_side_pixels=float(workflow_values["minimum_region_side_pixels"]),
            image_area_pixels=float(workflow_values["image_area_pixels"]),
            penalty_factor=float(workflow_values["penalty_factor"]),
        )

    def scaled_time_constants(self, search_scale: float, box_scale: float) -> WorkflowParameters:
        return replace(
            self,
            search_time_constants=tuple(v * search_scale for v in self.search_time_constants),
            box_check_time_constants=tuple(v * box_scale for v in self.box_check_time_constants),
        )

    def _per_size(self, values, size_buckets) -> np.ndarray:
        lookup = dict(zip(SIZE_BUCKETS, values, strict=True))
        return np.array([lookup[size] for size in np.asarray(size_buckets, dtype=object)], float)

    def search_detection(self, seconds, size_buckets, area_fraction=1.0) -> np.ndarray:
        """Probability of finding an unboxed object while searching `area_fraction` of the
        image for `seconds`."""
        if self.detection_model == DETECTION_PERFECT:
            return np.ones(len(np.asarray(size_buckets, dtype=object)))
        effort = np.asarray(seconds, float) / np.asarray(area_fraction, float)
        return exponential_detection(
            effort, self._per_size(self.search_time_constants, size_buckets)
        )

    def box_detection(self, seconds, size_buckets) -> np.ndarray:
        if self.detection_model == DETECTION_PERFECT:
            return np.ones(len(np.asarray(size_buckets, dtype=object)))
        return exponential_detection(
            np.asarray(seconds, float), self._per_size(self.box_check_time_constants, size_buckets)
        )

    def legacy_glance(self, size_buckets) -> np.ndarray:
        return self._per_size(self.legacy_glance_detection, size_buckets)


# --- item-level decision -------------------------------------------------------------------------


def expected_item_objective(
    error_probability: float,
    fix_cost: float,
    detection: float,
    check_seconds: float,
    penalty_factor: float,
) -> float:
    """E[J] of one item: its check time plus the expected fix / residual cost of its error."""
    return check_seconds + error_probability * (
        detection * fix_cost + (1.0 - detection) * penalty_factor * fix_cost
    )


def flag_benefit(
    expected_error_cost,
    unflagged_detection,
    flagged_detection,
    check_seconds,
    penalty_factor: float,
):
    """E[J unflagged] - E[J flagged]; flag when > 0. expected_error_cost = p x c (for a region,
    the expected missed-object count x create cost)."""
    return np.asarray(expected_error_cost, float) * (penalty_factor - 1.0) * (
        np.asarray(flagged_detection, float) - np.asarray(unflagged_detection, float)
    ) - np.asarray(check_seconds, float)


def expected_prelabel_error_cost(
    delete_probability,
    resize_given_keep_probability,
    relabel_given_keep_probability,
    parameters: WorkflowParameters,
):
    """p_del * c_del + (1 - p_del) * (p_rs|k * c_rs + p_rl|k * c_rl): a box to delete carries
    no RESIZE / RELABEL cost, a duplicate is one DELETE."""
    delete_probability = np.asarray(delete_probability, float)
    return delete_probability * parameters.delete + (1.0 - delete_probability) * (
        np.asarray(resize_given_keep_probability, float) * parameters.resize
        + np.asarray(relabel_given_keep_probability, float) * parameters.relabel
    )


# --- error entries and detection per workflow ----------------------------------------------------


def error_entries(
    prelabel_errors: pd.DataFrame,
    missing_objects: pd.DataFrame,
    parameters: WorkflowParameters,
) -> pd.DataFrame:
    """One row per error object: image_id, item_kind, item_key, fix_cost, action_count,
    size_bucket, region_area_fraction. A missed object with an assigned candidate is attached
    to that candidate; any other missed object to its own region (its GT box, at least
    minimum_region_side_pixels on each side)."""
    errors = prelabel_errors[prelabel_errors["is_error_object"]]
    prelabel_cost = np.where(
        errors["needs_delete"],
        parameters.delete,
        errors["needs_resize"].astype(float) * parameters.resize
        + errors["needs_relabel"].astype(float) * parameters.relabel,
    )
    prelabel_frame = pd.DataFrame(
        {
            "image_id": errors["image_id"].to_numpy(),
            "item_kind": ITEM_PRELABEL,
            "item_key": errors["pred_id"].astype("int64").to_numpy(),
            "fix_cost": prelabel_cost,
            "action_count": errors["action_count"].to_numpy(int),
            "size_bucket": np.where(
                errors["needs_delete"], errors["size_bucket"], errors["gt_size_bucket"]
            ),
            "region_area_fraction": np.nan,
        }
    )
    in_candidate = (missing_objects["missing_group"] == MISSING_CANDIDATE).to_numpy()
    width = (missing_objects["x2"] - missing_objects["x1"]).to_numpy(float)
    height = (missing_objects["y2"] - missing_objects["y1"]).to_numpy(float)
    side = parameters.minimum_region_side_pixels
    region_area = np.maximum(width, side) * np.maximum(height, side)
    missing_frame = pd.DataFrame(
        {
            "image_id": missing_objects["image_id"].to_numpy(),
            "item_kind": np.where(in_candidate, ITEM_CANDIDATE, ITEM_REGION),
            "item_key": np.where(
                in_candidate,
                missing_objects["assigned_candidate_pred_id"].fillna(-1).to_numpy(),
                missing_objects["gt_box_index"].to_numpy(),
            ).astype("int64"),
            "fix_cost": parameters.create,
            "action_count": 1,
            "size_bucket": missing_objects["size_bucket"].to_numpy(),
            "region_area_fraction": np.minimum(1.0, region_area / parameters.image_area_pixels),
        }
    )
    return pd.concat([prelabel_frame, missing_frame], ignore_index=True)


def review_detection(entries: pd.DataFrame, parameters: WorkflowParameters, flagged=None):
    """Detection probability of each error under quick_review (flagged=None) or targeted."""
    kind = entries["item_kind"].to_numpy()
    size = entries["size_bucket"].to_numpy(dtype=object)
    is_box = kind == ITEM_PRELABEL
    legacy = parameters.detection_model == DETECTION_LEGACY_IDEAL_REVIEW
    if legacy:
        base = parameters.legacy_glance(size)
    else:
        base = np.where(
            is_box,
            parameters.box_detection(parameters.quick_check_seconds, size),
            parameters.search_detection(parameters.glance_seconds, size),
        )
    if flagged is None:
        return base
    flagged = np.asarray(flagged, dtype=bool)
    if legacy:
        return np.where(flagged, 1.0, base)
    area = entries["region_area_fraction"].fillna(1.0).to_numpy(float)
    flagged_box = parameters.box_detection(
        parameters.quick_check_seconds + parameters.verify_seconds, size
    )
    flagged_candidate = 1.0 - (1.0 - base) * (
        1.0 - parameters.box_detection(parameters.verify_seconds, size)
    )
    region_effort = parameters.glance_seconds + parameters.region_check_seconds / area
    flagged_region = parameters.search_detection(region_effort, size)
    flagged_detection = np.select(
        [is_box, kind == ITEM_CANDIDATE], [flagged_box, flagged_candidate], flagged_region
    )
    return np.where(flagged, flagged_detection, base)


def full_review_detection(entries: pd.DataFrame, parameters: WorkflowParameters) -> np.ndarray:
    if parameters.detection_model == DETECTION_LEGACY_IDEAL_REVIEW:
        return np.ones(len(entries))
    size = entries["size_bucket"].to_numpy(dtype=object)
    return np.where(
        entries["item_kind"].to_numpy() == ITEM_PRELABEL,
        parameters.box_detection(parameters.verify_seconds, size),
        parameters.search_detection(parameters.full_scan_seconds, size),
    )


def manual_detection_by_size(parameters: WorkflowParameters) -> dict[str, float]:
    if parameters.detection_model == DETECTION_LEGACY_IDEAL_REVIEW:
        return dict.fromkeys(SIZE_BUCKETS, 1.0)
    values = parameters.search_detection(
        np.full(len(SIZE_BUCKETS), parameters.full_scan_seconds), list(SIZE_BUCKETS)
    )
    return dict(zip(SIZE_BUCKETS, values.tolist(), strict=True))


def check_seconds_of(item_kind, parameters: WorkflowParameters) -> np.ndarray:
    return np.where(
        np.asarray(item_kind) == ITEM_REGION,
        parameters.region_check_seconds,
        parameters.verify_seconds,
    ).astype(float)


def oracle_flags(entries: pd.DataFrame, parameters: WorkflowParameters) -> pd.DataFrame:
    """Perfect flags: every error item whose flag pays for itself with p = 1."""
    unflagged = review_detection(entries, parameters, None)
    flagged = review_detection(entries, parameters, np.ones(len(entries), dtype=bool))
    check = check_seconds_of(entries["item_kind"], parameters)
    benefit = flag_benefit(
        entries["fix_cost"], unflagged, flagged, check, parameters.penalty_factor
    )
    flags = entries.loc[benefit > 0, ["image_id", "item_kind", "item_key"]].copy()
    flags["check_seconds"] = check[benefit > 0]
    return flags.drop_duplicates(["image_id", "item_kind", "item_key"])


def confidence_flags(
    prelabel_errors: pd.DataFrame,
    candidates: pd.DataFrame,
    prelabel_threshold: float,
    candidate_threshold: float,
    parameters: WorkflowParameters,
) -> pd.DataFrame:
    """Baseline without learning: flag pre-labels below a confidence and kept candidates at or
    above another. Uses predictions only (no GT column is read)."""
    low = prelabel_errors.loc[
        prelabel_errors["confidence"] < prelabel_threshold, ["image_id", "pred_id"]
    ]
    kept = candidates[candidates["is_kept"]]
    high = kept.loc[kept["confidence"] >= candidate_threshold, ["image_id", "pred_id"]]
    flags = pd.concat(
        [
            pd.DataFrame(
                {
                    "image_id": low["image_id"],
                    "item_kind": ITEM_PRELABEL,
                    "item_key": low["pred_id"],
                }
            ),
            pd.DataFrame(
                {
                    "image_id": high["image_id"],
                    "item_kind": ITEM_CANDIDATE,
                    "item_key": high["pred_id"],
                }
            ),
        ],
        ignore_index=True,
    )
    flags["item_key"] = flags["item_key"].astype("int64")
    flags["check_seconds"] = parameters.verify_seconds
    return flags


# --- realized costs per image (offline, uses GT) ----------------------------------------------


def evaluate_workflows(
    image_summary: pd.DataFrame,
    entries: pd.DataFrame,
    ground_truth_size_counts: pd.DataFrame,
    parameters: WorkflowParameters,
    flag_sets: dict[str, pd.DataFrame],
    fixed_workflows: tuple[str, ...] = (
        WORKFLOW_QUICK_REVIEW,
        WORKFLOW_FULL_REVIEW,
        WORKFLOW_MANUAL,
    ),
) -> pd.DataFrame:
    """Columns `<workflow>__<quantity>` (QUANTITIES) per image for the fixed workflows asked
    for and one targeted variant per flag set; plus correction_cost (all errors) and the
    error / action counts. `ground_truth_size_counts`: index image_id, columns small / medium
    / large (GT objects per size bucket, for manual).

    Optional entry columns: `object_weight` (expected number of error objects behind the entry,
    default 1: an expected-value entry of the aggregation engine carries its probability) and
    `critical_weight` (error objects of a critical class); with the latter every non-manual
    workflow also gets `<workflow>__residual_critical_errors`."""
    summary = image_summary.set_index("image_id")
    image_index = summary.index
    prelabel_count = summary["prelabel_count"].astype(float)
    image_ids = entries["image_id"].to_numpy()
    fix_cost = entries["fix_cost"].to_numpy(float)
    object_weight = (
        entries["object_weight"].to_numpy(float)
        if "object_weight" in entries
        else np.ones(len(entries))
    )
    critical_weight = (
        entries["critical_weight"].to_numpy(float) if "critical_weight" in entries else None
    )

    def per_image(values) -> pd.Series:
        return pd.Series(values).groupby(image_ids).sum().reindex(image_index, fill_value=0.0)

    result = pd.DataFrame(index=image_index)
    result["correction_cost"] = per_image(fix_cost)
    result["error_object_count"] = per_image(object_weight)
    result["correction_action_count"] = per_image(
        entries["action_count"].to_numpy(float) * object_weight
    )

    def store(workflow, search, verification, detection) -> None:
        correction = per_image(fix_cost * detection)
        residual_cost = per_image(fix_cost * (1.0 - detection))
        _store(
            result,
            workflow,
            search,
            verification,
            correction,
            per_image(object_weight * (1.0 - detection)),
            residual_cost,
            parameters,
        )
        if critical_weight is not None:
            result[f"{workflow}__residual_critical_errors"] = per_image(
                critical_weight * (1.0 - detection)
            )

    if WORKFLOW_QUICK_REVIEW in fixed_workflows:
        store(
            WORKFLOW_QUICK_REVIEW,
            pd.Series(parameters.glance_seconds, index=image_index),
            parameters.quick_check_seconds * prelabel_count,
            review_detection(entries, parameters, None),
        )
    if WORKFLOW_FULL_REVIEW in fixed_workflows:
        store(
            WORKFLOW_FULL_REVIEW,
            pd.Series(parameters.full_scan_seconds, index=image_index),
            parameters.verify_seconds * prelabel_count,
            full_review_detection(entries, parameters),
        )
    if WORKFLOW_MANUAL in fixed_workflows:
        counts = ground_truth_size_counts.reindex(image_index, fill_value=0).reindex(
            columns=list(SIZE_BUCKETS), fill_value=0
        )
        manual = manual_detection_by_size(parameters)
        found = sum(counts[size].astype(float) * manual[size] for size in SIZE_BUCKETS)
        missed = sum(counts[size].astype(float) * (1.0 - manual[size]) for size in SIZE_BUCKETS)
        _store(
            result,
            WORKFLOW_MANUAL,
            pd.Series(parameters.full_scan_seconds, index=image_index),
            pd.Series(0.0, index=image_index),
            parameters.create * found,
            missed,
            parameters.create * missed,
            parameters,
        )

    keys = ["image_id", "item_kind", "item_key"]
    for name, flags in flag_sets.items():
        flags = flags.drop_duplicates(keys)
        flagged = (
            entries[keys]
            .merge(flags[keys], on=keys, how="left", indicator=True)["_merge"]
            .eq("both")
            .to_numpy()
        )
        is_region = flags["item_kind"].to_numpy() == ITEM_REGION
        flag_ids = flags["image_id"].to_numpy()
        check = flags["check_seconds"].to_numpy(float)
        region_checks = (
            pd.Series(np.where(is_region, check, 0.0))
            .groupby(flag_ids)
            .sum()
            .reindex(image_index, fill_value=0.0)
        )
        box_checks = (
            pd.Series(np.where(is_region, 0.0, check))
            .groupby(flag_ids)
            .sum()
            .reindex(image_index, fill_value=0.0)
        )
        store(
            f"{WORKFLOW_TARGETED}_{name}",
            parameters.glance_seconds + region_checks,
            parameters.targeted_setup_seconds
            + parameters.quick_check_seconds * prelabel_count
            + box_checks,
            review_detection(entries, parameters, flagged),
        )
    return result.reset_index()


def _store(
    result, workflow, search, verification, correction, residual_errors, residual_cost, parameters
) -> None:
    workload = search + verification + correction
    result[f"{workflow}__search_seconds"] = search
    result[f"{workflow}__verification_seconds"] = verification
    result[f"{workflow}__correction_seconds"] = correction
    result[f"{workflow}__annotation_workload"] = workload
    result[f"{workflow}__residual_errors"] = residual_errors
    result[f"{workflow}__residual_cost"] = residual_cost
    result[f"{workflow}__decision_objective"] = workload + parameters.penalty_factor * residual_cost


def choose_workflow(
    evaluation: pd.DataFrame, targeted_name: str, include_full_review: bool = True
) -> pd.Series:
    """Per image, the workflow with the lowest J (first minimum wins, in the order quick_review,
    targeted, full_review, manual)."""
    columns = {
        WORKFLOW_QUICK_REVIEW: f"{WORKFLOW_QUICK_REVIEW}__decision_objective",
        WORKFLOW_TARGETED: f"{WORKFLOW_TARGETED}_{targeted_name}__decision_objective",
    }
    if include_full_review:
        columns[WORKFLOW_FULL_REVIEW] = f"{WORKFLOW_FULL_REVIEW}__decision_objective"
    columns[WORKFLOW_MANUAL] = f"{WORKFLOW_MANUAL}__decision_objective"
    values = np.column_stack([evaluation[column].to_numpy(float) for column in columns.values()])
    return pd.Series(np.asarray(list(columns))[np.argmin(values, axis=1)], index=evaluation.index)
