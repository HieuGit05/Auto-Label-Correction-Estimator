"""P4.2 S1: error severity for risk and quality (configs/v5/severity.yaml).

Severity changes neither the Effort Score (simulated seconds of CVAT operations) nor the
workflow cost model, lambda or J. It weights:

  - the Severity-weighted Quality Score  SQS = 1 - (weighted errors) / (weighted objects), with
        weighted objects = sum of object weights of the GT objects + false_box_weight x DELETE
        weighted errors  = missed objects (object weight) + matched pre-labels
                           (object weight x (1 - (1 - s_loc)(1 - f_relabel x relabel)))
                           + false_box_weight x DELETE
    (the PQS formula with object weights and a relabel factor);
  - the realized Severity-weighted Residual Error Risk of a workflow: the residual error entries
    weighted the same way (computed by the workflow model through its per-entry weight column).

Object weight, in this order: critical class or large vehicle -> critical; small, occluded or
truncated -> reduced; otherwise normal. The critical rule comes first, so a small or occluded
pedestrian is never reduced. Relabel factor: same semantic group (car -> truck) -> same_group,
otherwise cross_group. Observed values use GT (offline); predicted values use priors fitted on
estimator_train (object weight by predicted class and size, mean weight of a region target,
same-group share of relabels by predicted class) or the visual verifier's same-group share.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from alce.configuration import load_configuration
from alce.data.schema import BDD_CLASSES, CLASS_ID_BY_NAME
from alce.object_errors.quality_score import localization_severity
from alce.object_errors.workflow_cost import SIZE_BUCKETS, SIZE_LARGE, SIZE_MEDIUM, SIZE_SMALL


@dataclass(frozen=True)
class SeveritySettings:
    group_of_class: dict[int, int]
    critical_class_ids: frozenset[int]
    critical: float
    reduced: float
    normal: float
    same_group: float
    cross_group: float
    false_box_weight: float

    def __post_init__(self) -> None:
        if not 0 < self.reduced <= self.normal <= self.critical:
            raise ValueError("expected 0 < reduced <= normal <= critical")
        if not 0 <= self.same_group <= self.cross_group:
            raise ValueError("expected 0 <= same_group <= cross_group")

    @classmethod
    def from_mapping(cls, values: dict) -> SeveritySettings:
        group_of_class = {}
        for position, names in enumerate(values["semantic_groups"].values()):
            for name in names:
                group_of_class[CLASS_ID_BY_NAME[name]] = position
        critical = [*values["critical_classes"], *values["large_vehicle_classes"]]
        return cls(
            group_of_class=group_of_class,
            critical_class_ids=frozenset(CLASS_ID_BY_NAME[name] for name in critical),
            critical=float(values["object_weights"]["critical"]),
            reduced=float(values["object_weights"]["reduced"]),
            normal=float(values["object_weights"]["normal"]),
            same_group=float(values["relabel_factor"]["same_group"]),
            cross_group=float(values["relabel_factor"]["cross_group"]),
            false_box_weight=float(values["false_box_weight"]),
        )

    @classmethod
    def from_configuration(cls) -> SeveritySettings:
        return cls.from_mapping(load_configuration("v5/severity"))

    def with_values(self, **changes) -> SeveritySettings:
        return replace(self, **changes)


def size_bucket_of_area(area, small_maximum_area: float, medium_maximum_area: float):
    area = np.asarray(area, float)
    return np.select(
        [area < small_maximum_area, area < medium_maximum_area],
        [SIZE_SMALL, SIZE_MEDIUM],
        SIZE_LARGE,
    )


def object_weights(class_ids, size_buckets, occluded, truncated, settings) -> np.ndarray:
    """Critical first (never reduced), then reduced for small / occluded / truncated objects."""
    class_ids = np.asarray(class_ids, int)
    critical = np.isin(class_ids, list(settings.critical_class_ids))
    reduced = (
        (np.asarray(size_buckets, dtype=object) == SIZE_SMALL)
        | np.asarray(occluded, bool)
        | np.asarray(truncated, bool)
    )
    return np.where(
        critical, settings.critical, np.where(reduced, settings.reduced, settings.normal)
    )


def same_group(first_classes, second_classes, settings) -> np.ndarray:
    """True when two different classes belong to the same semantic group."""
    first = np.asarray(first_classes, int)
    second = np.asarray(second_classes, int)
    group_first = np.array([settings.group_of_class.get(int(c), -1 - int(c)) for c in first])
    group_second = np.array([settings.group_of_class.get(int(c), -1 - int(c)) for c in second])
    return (group_first == group_second) & (first != second)


def relabel_factor(predicted_classes, true_classes, settings) -> np.ndarray:
    return np.where(
        same_group(predicted_classes, true_classes, settings),
        settings.same_group,
        settings.cross_group,
    )


def matched_severity(weight, localization, relabel, factor) -> np.ndarray:
    """Object weight x (1 - (1 - s_loc)(1 - factor x relabel)); relabel may be a probability."""
    return np.asarray(weight, float) * (
        1.0
        - (1.0 - np.asarray(localization, float))
        * (1.0 - np.asarray(factor, float) * np.asarray(relabel, float))
    )


# --- observed (GT, offline) -----------------------------------------------------------------------


def ground_truth_object_weights(ground_truth: pd.DataFrame, settings, buckets: dict) -> pd.Series:
    """Weight of every GT object, indexed by (image_id, box_index)."""
    area = (ground_truth["x2"] - ground_truth["x1"]) * (ground_truth["y2"] - ground_truth["y1"])
    sizes = size_bucket_of_area(
        area, float(buckets["small_maximum_area"]), float(buckets["medium_maximum_area"])
    )
    weights = object_weights(
        ground_truth["class_id"],
        sizes,
        ground_truth["occluded"].fillna(False),
        ground_truth["truncated"].fillna(False),
        settings,
    )
    return pd.Series(
        weights,
        index=pd.MultiIndex.from_arrays([ground_truth["image_id"], ground_truth["box_index"]]),
    )


def _matched_frame(prelabel_errors: pd.DataFrame, weights: pd.Series, settings) -> pd.DataFrame:
    matched = prelabel_errors[prelabel_errors["is_matched"].astype(bool)]
    keys = pd.MultiIndex.from_arrays([matched["image_id"], matched["gt_box_index"].astype("int64")])
    weight = weights.reindex(keys).to_numpy(float)
    if np.isnan(weight).any():
        raise ValueError("matched pre-labels without a GT object weight")
    factor = relabel_factor(matched["class_id"], matched["gt_class_id"].astype(int), settings)
    return matched.assign(object_weight=weight, relabel_factor=factor)


def observed_quality(
    prelabel_errors: pd.DataFrame,
    missing_objects: pd.DataFrame,
    ground_truth: pd.DataFrame,
    image_ids,
    settings: SeveritySettings,
    buckets: dict,
) -> pd.DataFrame:
    """Per image: weighted objects, weighted errors and the observed SQS."""
    index = pd.Index(image_ids, name="image_id")
    weights = ground_truth_object_weights(ground_truth, settings, buckets)
    matched = _matched_frame(prelabel_errors, weights, settings)
    severity = matched_severity(
        matched["object_weight"],
        matched["localization_severity"],
        matched["needs_relabel"].astype(float),
        matched["relabel_factor"],
    )
    missing_keys = pd.MultiIndex.from_arrays(
        [missing_objects["image_id"], missing_objects["gt_box_index"].astype("int64")]
    )
    missing_weight = weights.reindex(missing_keys).to_numpy(float)
    delete = prelabel_errors["needs_delete"].astype(float)

    def per_image(values, ids) -> pd.Series:
        return pd.Series(np.asarray(values, float)).groupby(np.asarray(ids)).sum()

    objects = per_image(weights.to_numpy(), weights.index.get_level_values(0))
    false_boxes = settings.false_box_weight * per_image(delete, prelabel_errors["image_id"])
    errors = (
        per_image(missing_weight, missing_objects["image_id"]).reindex(index, fill_value=0.0)
        + per_image(severity, matched["image_id"]).reindex(index, fill_value=0.0)
        + false_boxes.reindex(index, fill_value=0.0)
    )
    denominator = objects.reindex(index, fill_value=0.0) + false_boxes.reindex(
        index, fill_value=0.0
    )
    score = 1.0 - np.where(denominator > 0, errors / denominator.where(denominator > 0, 1), 0.0)
    return pd.DataFrame(
        {
            "weighted_objects": denominator,
            "weighted_errors": errors,
            "severity_quality_score": np.clip(score, 0.0, 1.0),
        },
        index=index,
    )


def entry_weights(
    entries: pd.DataFrame,
    prelabel_errors: pd.DataFrame,
    missing_objects: pd.DataFrame,
    ground_truth: pd.DataFrame,
    settings: SeveritySettings,
    buckets: dict,
) -> np.ndarray:
    """Severity weight of every GT error entry (order of decision_policy.ground_truth_entries:
    error pre-labels first, then missed objects)."""
    weights = ground_truth_object_weights(ground_truth, settings, buckets)
    errors = prelabel_errors[prelabel_errors["is_error_object"].astype(bool)]
    if len(entries) != len(errors) + len(missing_objects):
        raise ValueError("entries do not align with the supervision tables")
    deleted = errors["needs_delete"].to_numpy(bool)
    keys = pd.MultiIndex.from_arrays(
        [errors["image_id"], errors["gt_box_index"].fillna(-1).astype("int64")]
    )
    object_weight = weights.reindex(keys).to_numpy(float)
    factor = relabel_factor(
        errors["class_id"], errors["gt_class_id"].fillna(-1).astype(int), settings
    )
    localization = errors["localization_severity"].fillna(0.0).to_numpy(float) * errors[
        "needs_resize"
    ].astype(float).to_numpy(float)
    kept = matched_severity(
        np.nan_to_num(object_weight),
        localization,
        errors["needs_relabel"].astype(float),
        factor,
    )
    prelabel_weight = np.where(deleted, settings.false_box_weight, kept)
    missing_keys = pd.MultiIndex.from_arrays(
        [missing_objects["image_id"], missing_objects["gt_box_index"].astype("int64")]
    )
    missing_weight = weights.reindex(missing_keys).to_numpy(float)
    result = np.concatenate([prelabel_weight, missing_weight])
    if np.isnan(result).any():
        raise ValueError("error entries without a severity weight")
    return result


def weighted_size_counts(ground_truth: pd.DataFrame, settings, buckets: dict) -> pd.DataFrame:
    """Sum of object weights per image and size bucket (Manual redraws every object)."""
    weights = ground_truth_object_weights(ground_truth, settings, buckets)
    area = (ground_truth["x2"] - ground_truth["x1"]) * (ground_truth["y2"] - ground_truth["y1"])
    sizes = size_bucket_of_area(
        area, float(buckets["small_maximum_area"]), float(buckets["medium_maximum_area"])
    )
    frame = pd.DataFrame(
        {"image_id": ground_truth["image_id"].to_numpy(), "size": sizes, "w": weights.to_numpy()}
    )
    table = frame.pivot_table(index="image_id", columns="size", values="w", aggfunc="sum")
    return table.reindex(columns=list(SIZE_BUCKETS), fill_value=0.0).fillna(0.0)


# --- predicted (GT-free) ------------------------------------------------------------------------


@dataclass
class SeverityPriors:
    """Fitted on estimator_train (GT offline): inference-time stand-ins for GT attributes."""

    weight_by_class_size: dict[tuple[int, str], float]
    default_weight: float
    region_target_weight: float
    same_group_share_by_class: dict[int, float]
    default_same_group_share: float

    @classmethod
    def fit(cls, tables: dict, ground_truth: pd.DataFrame, settings, buckets: dict):
        weights = ground_truth_object_weights(ground_truth, settings, buckets)
        area = (ground_truth["x2"] - ground_truth["x1"]) * (ground_truth["y2"] - ground_truth["y1"])
        sizes = size_bucket_of_area(
            area, float(buckets["small_maximum_area"]), float(buckets["medium_maximum_area"])
        )
        table = pd.DataFrame(
            {"class_id": ground_truth["class_id"].to_numpy(int), "size": sizes, "w": weights.values}
        )
        by_cell = table.groupby(["class_id", "size"])["w"].mean()
        missing = tables["missing_objects"]
        region = missing[missing["is_region_estimator_target"].astype(bool)]
        region_keys = pd.MultiIndex.from_arrays(
            [region["image_id"], region["gt_box_index"].astype("int64")]
        )
        errors = tables["prelabel_errors"]
        relabelled = errors[errors["needs_relabel"].astype(bool)]
        same = pd.Series(
            same_group(relabelled["class_id"], relabelled["gt_class_id"].astype(int), settings),
            index=relabelled.index,
        )
        share = same.groupby(relabelled["class_id"].to_numpy()).mean()
        return cls(
            weight_by_class_size={(int(c), str(s)): float(v) for (c, s), v in by_cell.items()},
            default_weight=float(table["w"].mean()),
            region_target_weight=float(weights.reindex(region_keys).mean()),
            same_group_share_by_class={int(c): float(v) for c, v in share.items()},
            default_same_group_share=float(same.mean()) if len(same) else 0.0,
        )

    def object_weight(self, class_ids, size_buckets) -> np.ndarray:
        return np.array(
            [
                self.weight_by_class_size.get((int(c), str(s)), self.default_weight)
                for c, s in zip(class_ids, size_buckets, strict=True)
            ]
        )

    def same_group_share(self, class_ids) -> np.ndarray:
        return np.array(
            [
                self.same_group_share_by_class.get(int(c), self.default_same_group_share)
                for c in class_ids
            ]
        )

    @classmethod
    def from_dict(cls, values: dict) -> SeverityPriors:
        """Inverse of `to_dict` (the locked models/v5/final/severity_priors.json)."""
        weights = {}
        for key, value in values["weight_by_class_size"].items():
            class_id, size = key.split("|")
            weights[(int(class_id), size)] = float(value)
        return cls(
            weight_by_class_size=weights,
            default_weight=float(values["default_weight"]),
            region_target_weight=float(values["region_target_weight"]),
            same_group_share_by_class={
                int(c): float(v) for c, v in values["same_group_share_by_class"].items()
            },
            default_same_group_share=float(values["default_same_group_share"]),
        )

    def to_dict(self) -> dict:
        return {
            "weight_by_class_size": {
                f"{c}|{s}": v for (c, s), v in self.weight_by_class_size.items()
            },
            "default_weight": self.default_weight,
            "region_target_weight": self.region_target_weight,
            "same_group_share_by_class": self.same_group_share_by_class,
            "default_same_group_share": self.default_same_group_share,
        }


@dataclass
class RelabelConfusion:
    """P(true class | assigned class, the box needs a relabel), fit on estimator_train matched
    pre-labels (GT offline). Each row is smoothed with `smoothing` pseudo-counts spread over the
    pooled true-class distribution with the assigned class removed (fallback for rare classes);
    P(assigned | assigned) is 0 because a relabel changes the class."""

    probabilities: np.ndarray
    counts: np.ndarray
    smoothing: float

    @classmethod
    def fit(cls, prelabel_errors: pd.DataFrame, smoothing: float) -> RelabelConfusion:
        if smoothing <= 0:
            raise ValueError("smoothing must be positive")
        size = len(BDD_CLASSES)
        rows = prelabel_errors[
            prelabel_errors["is_matched"].astype(bool)
            & prelabel_errors["needs_relabel"].astype(bool)
        ]
        counts = np.zeros((size, size))
        np.add.at(
            counts,
            (rows["class_id"].astype(int).to_numpy(), rows["gt_class_id"].astype(int).to_numpy()),
            1.0,
        )
        np.fill_diagonal(counts, 0.0)
        pooled = counts.sum(axis=0)
        probabilities = np.zeros((size, size))
        for assigned in range(size):
            prior = pooled.copy() if pooled.sum() > 0 else np.ones(size)
            prior[assigned] = 0.0
            if prior.sum() == 0:
                prior = np.ones(size)
                prior[assigned] = 0.0
            prior = prior / prior.sum()
            probabilities[assigned] = (counts[assigned] + smoothing * prior) / (
                counts[assigned].sum() + smoothing
            )
        return cls(probabilities, counts, float(smoothing))

    @classmethod
    def from_configuration(cls, prelabel_errors: pd.DataFrame) -> RelabelConfusion:
        values = load_configuration("v5/severity")["predicted_weighting"]["relabel_confusion"]
        return cls.fit(prelabel_errors, float(values["smoothing_pseudo_count"]))

    def expected_true_class(self, assigned_classes, size_buckets, priors, settings):
        """Per box: E[w_true | relabel] and E[w_true f(assigned, true) | relabel]."""
        assigned = np.asarray(assigned_classes, int)
        sizes = np.asarray(size_buckets, dtype=object)
        size = self.probabilities.shape[0]
        classes = np.arange(size)
        factor = relabel_factor(np.repeat(classes, size), np.tile(classes, size), settings).reshape(
            size, size
        )
        weights = np.zeros((len(assigned), size))
        for bucket in np.unique(sizes):
            rows = sizes == bucket
            by_class = priors.object_weight(classes, np.full(size, bucket))
            by_class = np.where(
                np.isin(classes, list(settings.critical_class_ids)), settings.critical, by_class
            )
            weights[rows] = by_class
        probabilities = self.probabilities[assigned]
        return (
            (probabilities * weights).sum(axis=1),
            (probabilities * weights * factor[assigned]).sum(axis=1),
        )

    def to_dict(self) -> dict:
        return {
            "smoothing_pseudo_count": self.smoothing,
            "relabel_counts": self.counts.astype(int).tolist(),
            "probabilities": np.round(self.probabilities, 6).tolist(),
        }


def prelabel_severity_inputs(
    prelabels: pd.DataFrame,
    priors: SeverityPriors,
    settings: SeveritySettings,
    tolerance_iou: float,
    minimum_iou: float,
) -> dict[str, np.ndarray]:
    """Per pre-label inputs of the GT-free severity (v5-severity-1, assigned class): object
    weight (class x size prior, critical override), relabel factor mixed by the same-group
    share, keep probability, localization severity and p(relabel | keep)."""
    if "object_weight" in prelabels:  # offline oracle analysis only (never set at inference)
        weight = prelabels["object_weight"].to_numpy(float)
    else:
        weight = priors.object_weight(prelabels["class_id"], prelabels["size_bucket"])
        weight = np.where(
            np.isin(prelabels["class_id"].to_numpy(int), list(settings.critical_class_ids)),
            settings.critical,
            weight,
        )
    share = (
        prelabels["same_group_share"].to_numpy(float)
        if "same_group_share" in prelabels
        else priors.same_group_share(prelabels["class_id"])
    )
    return {
        "weight": np.asarray(weight, float),
        "relabel_factor": settings.same_group * share + settings.cross_group * (1.0 - share),
        "keep": 1.0 - prelabels["p_delete"].to_numpy(float),
        "localization": localization_severity(
            prelabels["predicted_iou"], tolerance_iou, minimum_iou
        ),
        "relabel": prelabels["p_relabel_given_keep"].to_numpy(float),
    }


def predicted_quality(
    calibrated: dict,
    counts: pd.DataFrame,
    priors: SeverityPriors,
    settings: SeveritySettings,
    tolerance_iou: float,
    minimum_iou: float,
    confusion: RelabelConfusion | None = None,
) -> pd.Series:
    """GT-free SQS per image (plug-in of expectations, like the predicted PQS). A pre-label row
    may carry `same_group_share` (visual verifier); otherwise the class prior is used. With
    `confusion` the expected true-class weighting is used (see predicted_quality_parts)."""
    parts = predicted_quality_parts(
        calibrated, counts, priors, settings, tolerance_iou, minimum_iou, confusion
    )
    return parts["severity_quality_score"].rename("predicted_severity_quality")


def predicted_quality_parts(
    calibrated: dict,
    counts: pd.DataFrame,
    priors: SeverityPriors,
    settings: SeveritySettings,
    tolerance_iou: float,
    minimum_iou: float,
    confusion: RelabelConfusion | None = None,
) -> pd.DataFrame:
    """Per image: weighted objects (denominator), weighted errors (numerator) and the SQS of
    `predicted_quality`, so that numerator and denominator can be checked separately. An
    `object_weight` column on pre-labels / candidates replaces the inference-time weights: it
    exists only for the offline oracle analysis (GT weights) and is never set at inference.

    Weighting of a kept pre-label (p = p(relabel | keep) of head A):
      confusion None (v5-severity-1, assigned class): weight w_a, severity w_a (1 - (1 - loc)
          (1 - f p)) with f mixed by the same-group share;
      confusion given (expected true class): weight (1 - p) w_a + p sum_c P(c | a) w_c and
          severity (1 - p) w_a loc + p sum_c P(c | a) w_c (loc + (1 - loc) f(a, c)),
          with w_c the class x size prior (critical override) of the box's size."""
    prelabels = calibrated["prelabels"]
    index = counts.index
    inputs = prelabel_severity_inputs(prelabels, priors, settings, tolerance_iou, minimum_iou)
    weight, factor, keep = inputs["weight"], inputs["relabel_factor"], inputs["keep"]
    location, relabel = inputs["localization"], inputs["relabel"]
    kept_weight = weight
    if confusion is not None and "object_weight" not in prelabels:
        true_weight, true_weighted_factor = confusion.expected_true_class(
            prelabels["class_id"], prelabels["size_bucket"], priors, settings
        )
        kept_weight = (1.0 - relabel) * weight + relabel * true_weight
        severity = keep * (
            (1.0 - relabel) * weight * location
            + relabel * (true_weight * location + (1.0 - location) * true_weighted_factor)
        )
    else:
        severity = keep * matched_severity(weight, location, relabel, factor)
    candidates = calibrated["candidates"]
    candidate_weight = (
        candidates["object_weight"].to_numpy(float)
        if "object_weight" in candidates
        else priors.object_weight(candidates["class_id"], candidates["size_bucket"])
    )
    ids = prelabels["image_id"].to_numpy()

    def per_image(values, image_ids) -> pd.Series:
        return (
            pd.Series(np.asarray(values, float))
            .groupby(np.asarray(image_ids))
            .sum()
            .reindex(index, fill_value=0.0)
        )

    false_boxes = settings.false_box_weight * per_image(prelabels["p_delete"], ids)
    missing = (
        per_image(candidates["p_missing"].to_numpy() * candidate_weight, candidates["image_id"])
        + priors.region_target_weight * counts["expected_add_region_share"]
    )
    objects = per_image(keep * kept_weight, ids) + missing + false_boxes
    errors = missing + per_image(severity, ids) + false_boxes
    score = 1.0 - np.where(objects > 0, errors / objects.where(objects > 0, 1), 0.0)
    return pd.DataFrame(
        {
            "weighted_objects": objects,
            "weighted_errors": errors,
            "severity_quality_score": np.clip(score, 0.0, 1.0),
        },
        index=index,
    )
