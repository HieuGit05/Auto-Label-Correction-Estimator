"""P3 report on estimator_val: RQ1-RQ3, DINOv3 ablation per branch, subgroups, preliminary
calibration and failure cases. Reads the predictions saved by heads_experiment.

DINOv3 decision rule (plan, P3 acceptance): DINOv3 is kept in a branch only when its primary
difference (with - without, same structure) has a 95% CI above 0. Each branch decides alone.
Subgroup numbers are point estimates (no CI) and are diagnostic only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alce.object_errors import baselines as b
from alce.object_errors.commands import (
    BOX,
    _load_diagnostic_tables,
    _read_manifest,
    git_commit,
    load_box_features,
    v5_experiment_path,
    write_json,
)
from alce.object_errors.heads_experiment import (
    TRAIN,
    VALIDATION,
    heads_directory,
    heads_settings,
)
from alce.object_errors.object_heads import PRIMARY_EVENTS, expected_calibration_error

HIERARCHICAL_EVENTS = (*PRIMARY_EVENTS, "resize_tolerance")


def _round(value):
    return None if value is None else round(float(value), 4)


def _keeps_dino(comparison: dict) -> bool:
    low = comparison["ci95"][0]
    return low is not None and low > 0


class Reporter:
    def __init__(self) -> None:
        self.values = heads_settings()
        boot = self.values["bootstrap"]
        self.resamples, self.bootstrap_seed = int(boot["resamples"]), int(boot["seed"])
        directory = heads_directory(VALIDATION)
        self.prelabels = pd.read_parquet(directory / "prelabel_scores.parquet")
        self.candidates = pd.read_parquet(directory / "candidate_scores.parquet")
        self.tables = _load_diagnostic_tables(VALIDATION)
        summary = self.tables["image_summary"].set_index("image_id")
        self.missing = self.tables["missing_objects"].reset_index(drop=True)
        self.missing = self.missing.join(
            summary[["group_id", "time_of_day", "weather"]], on="image_id"
        )
        manifest = _read_manifest()
        self.sizes = manifest.loc[
            manifest["split"] == VALIDATION, ["image_id", "width", "height"]
        ].reset_index(drop=True)
        self.summary = summary
        self.region = {}
        for variant in self.values["region_head"]["variants"]:
            path = directory / f"region_{variant}.npz"
            if path.is_file():
                data = np.load(path, allow_pickle=True)
                self.region[variant] = {
                    "image_id": data["image_id"].astype(str),
                    "probabilities": data["probabilities"].astype(np.float32),
                    "counts": data["counts"].astype(np.float64),
                }

    def bootstrap(self, groups) -> b.GroupBootstrap:
        return b.GroupBootstrap(np.asarray(groups), self.resamples, self.bootstrap_seed)

    # --- RQ1 / A ----------------------------------------------------------------------------

    def a_scores(self, model: str) -> dict[str, np.ndarray]:
        if model == "confidence":
            return {e: 1.0 - self.prelabels["confidence"].to_numpy() for e in PRIMARY_EVENTS}
        return {e: self.prelabels[f"{model}_{e}"].to_numpy() for e in PRIMARY_EVENTS}

    def a_labels(self, rows=None) -> dict[str, np.ndarray]:
        rows = slice(None) if rows is None else rows
        return {e: self.prelabels[f"label_{e}"].to_numpy(bool)[rows] for e in PRIMARY_EVENTS}

    def a_models(self) -> list[str]:
        models = ["confidence"]
        for structure in ("flat", "hierarchical"):
            for variant in self.values["object_heads"]["variants"]:
                if f"{structure}_{variant}_delete" in self.prelabels:
                    models.append(f"{structure}_{variant}")
        return models

    def rq1(self) -> dict:
        report = {"models": {}, "comparisons": {}}
        small = np.flatnonzero((self.prelabels["size_bucket"] == "small").to_numpy())
        subsets = {"all": np.arange(len(self.prelabels)), "small": small}
        for model in self.a_models():
            scores = self.a_scores(model)
            entry = {}
            for subset, rows in subsets.items():
                labels = self.a_labels(rows)
                entry[f"macro_auprc_{subset}"] = _round(
                    b.macro_average_precision(labels, {e: s[rows] for e, s in scores.items()})(
                        np.arange(len(rows))
                    )
                )
            entry["per_event_auprc"] = {
                e: _round(b.safe_average_precision(self.a_labels()[e], scores[e]))
                for e in PRIMARY_EVENTS
            }
            entry["per_event_auroc"] = {
                e: _round(b.safe_roc_auc(self.a_labels()[e], scores[e])) for e in PRIMARY_EVENTS
            }
            report["models"][model] = entry
        contrasts = {
            "hierarchical_handcrafted - flat_handcrafted (structure)": (
                "hierarchical_handcrafted",
                "flat_handcrafted",
            ),
            "flat_handcrafted_plus_dinov3 - flat_handcrafted (DINOv3, flat)": (
                "flat_handcrafted_plus_dinov3",
                "flat_handcrafted",
            ),
            "hierarchical_handcrafted_plus_dinov3 - hierarchical_handcrafted (DINOv3)": (
                "hierarchical_handcrafted_plus_dinov3",
                "hierarchical_handcrafted",
            ),
        }
        for name, (first, second) in contrasts.items():
            report["comparisons"][name] = {}
            for subset, rows in subsets.items():
                labels = self.a_labels(rows)
                first_scores = {e: s[rows] for e, s in self.a_scores(first).items()}
                second_scores = {e: s[rows] for e, s in self.a_scores(second).items()}
                report["comparisons"][name][subset] = b.paired_difference(
                    self.bootstrap(self.prelabels["group_id"].to_numpy()[rows]),
                    b.macro_average_precision(labels, first_scores),
                    b.macro_average_precision(labels, second_scores),
                    len(rows),
                )
        dino = report["comparisons"][
            "hierarchical_handcrafted_plus_dinov3 - hierarchical_handcrafted (DINOv3)"
        ]["all"]
        structure = "hierarchical"
        variant = "handcrafted_plus_dinov3" if _keeps_dino(dino) else "handcrafted"
        flat_value = report["models"][f"flat_{variant}"]["macro_auprc_all"]
        if flat_value > report["models"][f"hierarchical_{variant}"]["macro_auprc_all"]:
            structure = "flat"
        report["selected"] = {
            "model": f"{structure}_{variant}",
            "rule": "DINOv3 kept when the hierarchical DINOv3 contrast has CI > 0; structure "
            "with the higher validation macro AUPRC (model selection on estimator_val)",
        }
        matched = self.prelabels["is_matched"].to_numpy(bool)
        report["predicted_iou_spearman_matched"] = {
            variant: _round(
                pd.Series(
                    self.prelabels.loc[matched, f"hierarchical_{variant}_predicted_iou"]
                ).corr(self.prelabels.loc[matched, "iou"], method="spearman")
            )
            for variant in self.values["object_heads"]["variants"]
            if f"hierarchical_{variant}_predicted_iou" in self.prelabels
        }
        return report

    # --- B1 ---------------------------------------------------------------------------------

    def b1(self) -> dict:
        labels = self.candidates["is_missing_object"].to_numpy(bool)
        report = {"positives": int(labels.sum()), "rows": len(labels), "models": {}}
        small = (self.candidates["size_bucket"] == "small").to_numpy()
        scores = {"confidence": self.candidates["confidence"].to_numpy()}
        for variant in self.values["object_heads"]["variants"]:
            scores[variant] = self.candidates[f"b1_{variant}"].to_numpy()
        for name, score in scores.items():
            report["models"][name] = {
                "auprc_all": _round(b.safe_average_precision(labels, score)),
                "auprc_small": _round(b.safe_average_precision(labels[small], score[small])),
            }
        groups = self.candidates["group_id"].to_numpy()
        for name, (first, second) in {
            "handcrafted - confidence": ("handcrafted", "confidence"),
            "handcrafted_plus_dinov3 - handcrafted (DINOv3)": (
                "handcrafted_plus_dinov3",
                "handcrafted",
            ),
        }.items():
            report[name] = b.paired_difference(
                self.bootstrap(groups),
                lambda i, s=scores[first]: b.safe_average_precision(labels[i], s[i]),
                lambda i, s=scores[second]: b.safe_average_precision(labels[i], s[i]),
                len(labels),
            )
        keep = _keeps_dino(report["handcrafted_plus_dinov3 - handcrafted (DINOv3)"])
        report["selected"] = "handcrafted_plus_dinov3" if keep else "handcrafted"
        return report

    # --- B2 and RQ2 --------------------------------------------------------------------------

    def region_images(self, variant: str) -> pd.DataFrame:
        frame = pd.DataFrame({"image_id": self.region[variant]["image_id"]})
        return frame.merge(self.sizes, on="image_id", how="left", validate="one_to_one")

    def b2(self) -> dict:
        from alce.object_errors.region_estimator import top_cell_hits

        targets = self.missing[self.missing["is_region_estimator_target"].astype(bool)]
        targets = targets.reset_index(drop=True)
        budgets = [float(v) for v in self.values["evaluation"]["diagnostic_area_budgets"]]
        primary = float(self.values["evaluation"]["area_budget"])
        hits = {}
        report = {"region_targets": len(targets), "variants": {}}
        small = (targets["size_bucket"] == "small").to_numpy()
        for variant in self.region:
            images = self.region_images(variant)
            hits[variant] = {
                budget: top_cell_hits(
                    self.region[variant]["probabilities"], images, targets, budget
                )
                for budget in budgets
            }
            report["variants"][variant] = {
                f"cell_recall_at_{budget}": {
                    "all": _round(hits[variant][budget].mean()),
                    "small": _round(hits[variant][budget][small].mean()),
                }
                for budget in budgets
            }
            counts = self.region[variant]["counts"]
            observed = self.region_target_counts(images)
            heatmap_sum = self.region[variant]["probabilities"].sum(axis=(1, 2))
            report["variants"][variant]["count_mae"] = _round(np.abs(counts - observed).mean())
            report["variants"][variant]["heatmap_sum_mae"] = _round(
                np.abs(heatmap_sum - observed).mean()
            )
        groups = targets["group_id"].to_numpy()
        for name, (first, second) in {
            "full - without_dinov3 (DINOv3)": ("full", "without_dinov3"),
            "dinov3_only - without_dinov3": ("dinov3_only", "without_dinov3"),
        }.items():
            if first in hits and second in hits:
                for subset, mask in (("all", np.ones(len(targets), bool)), ("small", small)):
                    rows = np.flatnonzero(mask)
                    report[f"{name} cell_recall_at_{primary} {subset}"] = b.paired_difference(
                        self.bootstrap(groups[rows]),
                        lambda i, h=hits[first][primary][rows]: float(h[i].mean()),
                        lambda i, h=hits[second][primary][rows]: float(h[i].mean()),
                        len(rows),
                    )
        comparison = report.get(f"full - without_dinov3 (DINOv3) cell_recall_at_{primary} all")
        report["selected"] = (
            "full" if comparison is not None and _keeps_dino(comparison) else "without_dinov3"
        )
        report["note"] = (
            "Heatmap trained with positive_weight > 1, so cell probabilities rank cells but are "
            "not calibrated counts; the count head gives N_B2."
        )
        return report

    def region_target_counts(self, images: pd.DataFrame) -> np.ndarray:
        columns = ["missing_contested_count", "missing_intermediate_count"]
        columns.append("missing_no_candidate_count")
        return self.summary.loc[images["image_id"], columns].sum(axis=1).to_numpy(float)

    def inspection_items(self, b1_variant: str, b2_variant: str | None, budget: float):
        """Inspectable items ranked by score / area (plan RQ2): B1 boxes and, if given, B2 cells."""
        from alce.object_errors.region_estimator import cell_items

        items = [self.candidates[["image_id", *BOX]].assign(score=self.candidates[b1_variant])]
        if b2_variant is not None:
            images = self.region_images(b2_variant)
            probabilities = self.region[b2_variant]["probabilities"]
            keep = int(np.ceil(budget * probabilities.shape[1] * probabilities.shape[2]))
            items.append(cell_items(probabilities, images, keep))
        frame = pd.concat(items, ignore_index=True)
        area = ((frame["x2"] - frame["x1"]) * (frame["y2"] - frame["y1"])).clip(lower=1.0)
        return frame.assign(score=frame["score"] / area)

    def rq2(self, b1_selected: str, b2_selected: str) -> tuple[dict, dict]:
        primary = float(self.values["evaluation"]["area_budget"])
        budgets = [float(v) for v in self.values["evaluation"]["diagnostic_area_budgets"]]
        region = self.missing["is_region_estimator_target"].to_numpy(bool)
        subsets = {
            "region_targets_group_r": region,
            "candidate_group_c": (self.missing["missing_group"] == "candidate").to_numpy(),
            "all_missed": np.ones(len(self.missing), bool),
        }
        b1_column = f"b1_{b1_selected}"
        self.candidates["b1_confidence_ranking"] = self.candidates["confidence"]
        hits, report = {}, {"budgets": {}}
        for budget in budgets:
            methods = {
                "b1_plus_b2": (b1_column, b2_selected),
                "b1_only": (b1_column, None),
                "b1_confidence_ranking": ("b1_confidence_ranking", None),
            }
            hits[budget] = {}
            for method, (b1_variant, b2_variant) in methods.items():
                items = self.inspection_items(b1_variant, b2_variant, budget)
                hits[budget][method] = b.area_budget_recall(
                    items, self.missing, self.sizes, budget
                )["hit"].to_numpy()
            report["budgets"][str(budget)] = {
                method: {name: _round(h[mask].mean()) for name, mask in subsets.items()}
                for method, h in hits[budget].items()
            }
        groups = self.missing["group_id"].to_numpy()
        primary_hits = hits[primary]
        for name, (first, second, subset) in {
            "PRIMARY b1_plus_b2 - b1_only on group R": ("b1_plus_b2", "b1_only", region),
            "b1_plus_b2 - b1_only on all missed": (
                "b1_plus_b2",
                "b1_only",
                np.ones(len(region), bool),
            ),
            "b1_only - b1_confidence_ranking on all missed": (
                "b1_only",
                "b1_confidence_ranking",
                np.ones(len(region), bool),
            ),
        }.items():
            rows = np.flatnonzero(subset)
            report[name] = b.paired_difference(
                self.bootstrap(groups[rows]),
                lambda i, h=primary_hits[first][rows]: float(h[i].mean()),
                lambda i, h=primary_hits[second][rows]: float(h[i].mean()),
                len(rows),
            )
        report["area_budget_primary"] = primary
        report["b1_variant"], report["b2_variant"] = b1_selected, b2_selected
        return report, primary_hits

    # --- count ------------------------------------------------------------------------------

    def counts(self, b1_selected: str, b2_selected: str) -> dict:
        images = self.region_images(b2_selected)
        b1_sum = (
            self.candidates.groupby("image_id")[f"b1_{b1_selected}"]
            .sum()
            .reindex(images["image_id"])
            .fillna(0.0)
        )
        expected_add = b1_sum.to_numpy() + self.region[b2_selected]["counts"]
        observed = self.summary.loc[images["image_id"], "add_count"].to_numpy(float)
        baseline = self.count_baseline(images["image_id"])
        groups = self.summary.loc[images["image_id"], "group_id"].to_numpy()
        report = {
            "observed_mean": _round(observed.mean()),
            "expected_add_mean": _round(expected_add.mean()),
            "mae": b.paired_difference(
                self.bootstrap(groups),
                lambda i: float(np.abs(observed[i] - expected_add[i]).mean()),
                lambda i: float(np.abs(observed[i] - baseline[i]).mean()),
                len(observed),
            ),
            "comparison": "MAE (sum p_B1 + N_B2) - MAE image-level LightGBM Poisson (P2 baseline)",
        }
        bins = pd.cut(expected_add, [-0.01, 0.5, 1, 2, 4, 8, 16, np.inf])
        report["reliability"] = [
            {
                "predicted_bin": str(interval),
                "images": int(mask.sum()),
                "predicted_mean": _round(expected_add[mask].mean()),
                "observed_mean": _round(observed[mask].mean()),
            }
            for interval in bins.categories
            if (mask := (bins == interval)).any()
        ]
        return report

    def count_baseline(self, image_ids) -> np.ndarray:
        frames = {}
        for name in (TRAIN, VALIDATION):
            summary = _load_diagnostic_tables(name)["image_summary"].set_index("image_id")
            aggregates = b.image_aggregate_features(*load_box_features(name), summary.index)
            frames[name] = (aggregates, summary["add_count"])
        model = b.fit_count_regressor(frames[TRAIN][0], frames[TRAIN][1], int(self.values["seed"]))
        return model.predict(frames[VALIDATION][0].loc[list(image_ids)])

    # --- subgroups, calibration, failure cases ------------------------------------------------

    def subgroups(self, a_model: str, recall_hits: dict) -> dict:
        minimum = int(self.values["evaluation"]["minimum_subgroup_positives"])
        report = {"object_errors": {}, "missed_objects": {}}
        reference = self.a_scores("flat_handcrafted")
        chosen = self.a_scores(a_model)
        for column in self.values["evaluation"]["subgroups"]:
            entries = []
            for value, rows in self.prelabels.groupby(column).indices.items():
                labels = self.a_labels(rows)
                positives = {e: int(labels[e].sum()) for e in PRIMARY_EVENTS}
                entries.append(
                    {
                        "value": str(value),
                        "rows": len(rows),
                        "positives": positives,
                        "compared": min(positives.values()) >= minimum,
                        "macro_auprc_selected": _round(
                            b.macro_average_precision(
                                labels, {e: s[rows] for e, s in chosen.items()}
                            )(np.arange(len(rows)))
                        ),
                        "macro_auprc_flat_handcrafted": _round(
                            b.macro_average_precision(
                                labels, {e: s[rows] for e, s in reference.items()}
                            )(np.arange(len(rows)))
                        ),
                    }
                )
            report["object_errors"][column] = entries
        for column in ("size_bucket", "class_id", "time_of_day", "weather", "missing_group"):
            entries = []
            for value, rows in self.missing.groupby(column).indices.items():
                entries.append(
                    {
                        "value": str(value),
                        "missed_objects": len(rows),
                        **{m: _round(h[rows].mean()) for m, h in recall_hits.items()},
                    }
                )
            report["missed_objects"][column] = entries
        report["note"] = (
            "Point estimates only (no CI); a subgroup is 'compared' when every primary event has "
            f"at least {minimum} positives."
        )
        return report

    def calibration(self, a_model: str, b1_selected: str, b2_selected: str) -> dict:
        bins = int(self.values["evaluation"]["calibration_bins"])
        report = {"object_errors": {}, "note": "Before isotonic calibration (P4 fits it on cal-A)."}
        for event in HIERARCHICAL_EVENTS:
            column = f"{a_model}_{event}"
            if column in self.prelabels:
                report["object_errors"][event] = expected_calibration_error(
                    self.prelabels[f"label_{event}"], self.prelabels[column], bins
                )
        report["b1_candidates"] = expected_calibration_error(
            self.candidates["is_missing_object"], self.candidates[f"b1_{b1_selected}"], bins
        )
        images = self.region_images(b2_selected)
        observed = self.region_target_counts(images)
        predicted = self.region[b2_selected]["counts"]
        report["b2_count_head"] = {
            "predicted_mean": _round(predicted.mean()),
            "observed_mean": _round(observed.mean()),
            "mae": _round(np.abs(predicted - observed).mean()),
        }
        return report

    def failure_cases(self, a_model: str, recall_hits: dict, b2_selected: str) -> dict:
        count = int(self.values["evaluation"]["failure_cases_per_kind"])
        columns = ["image_id", "pred_id", "class_id", "confidence", "size_bucket", "time_of_day"]
        report = {"object_errors": {}, "missed_objects": {}}
        for event in PRIMARY_EVENTS:
            frame = self.prelabels[[*columns, f"label_{event}"]].assign(
                score=self.prelabels[f"{a_model}_{event}"]
            )
            positives = frame[frame[f"label_{event}"]]
            negatives = frame[~frame[f"label_{event}"]]
            threshold = positives["score"].median() if len(positives) else np.nan
            report["object_errors"][event] = {
                "highest_scored_non_errors": _records(negatives.nlargest(count, "score")),
                "lowest_scored_errors": _records(positives.nsmallest(count, "score")),
                "errors_below_median_error_score_by_size": (
                    positives[positives["score"] < threshold]["size_bucket"]
                    .value_counts(normalize=True)
                    .round(3)
                    .to_dict()
                ),
                "errors_by_size": positives["size_bucket"]
                .value_counts(normalize=True)
                .round(3)
                .to_dict(),
            }
        missed = ~recall_hits["b1_plus_b2"]
        region = self.missing["is_region_estimator_target"].to_numpy(bool)
        for name, mask in (("group_r", region), ("all", np.ones(len(region), bool))):
            not_found = self.missing[mask & missed]
            found = self.missing[mask & ~missed]
            report["missed_objects"][name] = {
                "not_found": len(not_found),
                "found": len(found),
                **{
                    f"{column}_share_not_found_vs_found": [
                        _round(not_found[column].astype(float).mean()),
                        _round(found[column].astype(float).mean()),
                    ]
                    for column in ("occluded", "truncated", "is_critical_class")
                },
                "size_not_found": not_found["size_bucket"]
                .value_counts(normalize=True)
                .round(3)
                .to_dict(),
                "size_found": found["size_bucket"].value_counts(normalize=True).round(3).to_dict(),
            }
        images = self.region_images(b2_selected)
        residual = self.region[b2_selected]["counts"] - self.region_target_counts(images)
        order = np.argsort(-np.abs(residual))[:count]
        report["largest_count_errors"] = [
            {
                "image_id": str(images["image_id"].iloc[i]),
                "predicted_region_count": _round(self.region[b2_selected]["counts"][i]),
                "observed_region_count": int(self.region_target_counts(images)[i]),
                "time_of_day": str(self.summary.at[images["image_id"].iloc[i], "time_of_day"]),
            }
            for i in order
        ]
        return report


def _records(frame: pd.DataFrame) -> list[dict]:
    return [
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
        for row in frame.astype(object).to_dict("records")
    ]


def run_heads_report() -> dict:
    reporter = Reporter()
    report = {
        "version": reporter.values["version"],
        "fit_split": TRAIN,
        "report_split": VALIDATION,
        "git_commit": git_commit(),
    }
    report["rq1_object_errors"] = rq1 = reporter.rq1()
    report["b1_candidates"] = b1 = reporter.b1()
    report["b2_regions"] = b2 = reporter.b2()
    a_model, b1_selected, b2_selected = rq1["selected"]["model"], b1["selected"], b2["selected"]
    report["rq2_missed_objects"], hits = reporter.rq2(b1_selected, b2_selected)
    report["missed_object_count"] = reporter.counts(b1_selected, b2_selected)
    report["rq3_dinov3_per_branch"] = {
        "A": rq1["comparisons"][
            "hierarchical_handcrafted_plus_dinov3 - hierarchical_handcrafted (DINOv3)"
        ],
        "B1": b1["handcrafted_plus_dinov3 - handcrafted (DINOv3)"],
        "B2": b2.get("full - without_dinov3 (DINOv3) cell_recall_at_0.1 all"),
        "kept": {"A": "dinov3" in a_model, "B1": "dinov3" in b1_selected, "B2": b2_selected},
    }
    report["subgroups"] = reporter.subgroups(a_model, hits)
    report["calibration_preliminary"] = reporter.calibration(a_model, b1_selected, b2_selected)
    report["failure_cases"] = reporter.failure_cases(a_model, hits, b2_selected)
    write_json(report, v5_experiment_path("p3", "ablation.json"))
    return report
