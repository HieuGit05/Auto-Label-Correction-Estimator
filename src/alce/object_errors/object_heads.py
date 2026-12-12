"""P3 heads A (object errors) and B1 (candidate rescoring): LightGBM, with or without DINOv3.

A is hierarchical (plan 4.1c), each part fit on its own conditioning set:
  p_delete              all pre-labels                      target needs_delete
  p_duplicate_given_delete  pre-labels to delete            target is_duplicate
  p_resize_given_keep   matched pre-labels                  target needs_resize
  p_severe_given_keep   matched pre-labels                  target severe_localization
  p_relabel_given_keep  matched pre-labels                  target needs_relabel
  predicted_iou         matched pre-labels (regression)     target iou
Event scores over all pre-labels: delete = p_delete, duplicate = p_delete * p_dup|del,
resize = (1 - p_delete) * p_resize|keep, and the same for severe resize and relabel.
DINOv3 features: PCA (fit on training rows only) of the inside / ring embeddings plus their
cosine. Fixed hyper-parameters (baselines.LIGHTGBM_PARAMETERS); no tuning on validation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alce.object_errors.baselines import LIGHTGBM_PARAMETERS

PRIMARY_EVENTS = ("delete", "relabel", "severe_resize_iou_below_050", "duplicate")


def _classifier(seed: int):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(objective="binary", random_state=seed, **LIGHTGBM_PARAMETERS)


def _fit(features: pd.DataFrame, labels, seed: int):
    model = _classifier(seed)
    categorical = ["class_id"] if "class_id" in features.columns else "auto"
    model.fit(features, np.asarray(labels, dtype=int), categorical_feature=categorical)
    return model


@dataclass
class DinoProjection:
    """PCA of inside / ring embeddings, fit on training rows."""

    inside: object
    ring: object

    @classmethod
    def fit(cls, inside: np.ndarray, ring: np.ndarray, components: int, seed: int):
        from sklearn.decomposition import PCA

        return cls(
            PCA(n_components=components, random_state=seed).fit(inside),
            PCA(n_components=components, random_state=seed).fit(ring),
        )

    def features(self, inside: np.ndarray, ring: np.ndarray, index) -> pd.DataFrame:
        columns = {}
        for name, pca, embedding in (("inside", self.inside, inside), ("ring", self.ring, ring)):
            projected = pca.transform(embedding)
            for component in range(projected.shape[1]):
                columns[f"dino_{name}_{component:02d}"] = projected[:, component]
        norms = np.linalg.norm(inside, axis=1) * np.linalg.norm(ring, axis=1)
        columns["dino_inside_ring_cosine"] = np.divide(
            (inside * ring).sum(axis=1), norms, out=np.zeros(len(inside)), where=norms > 0
        )
        return pd.DataFrame(columns, index=index)


def align_embeddings(
    rows: pd.DataFrame, index: pd.DataFrame, inside: np.ndarray, ring: np.ndarray, kind: str
) -> tuple[np.ndarray, np.ndarray]:
    """Embeddings in the order of rows (image_id, pred_id); every row must have one."""
    lookup = index.reset_index().rename(columns={"index": "position"})
    lookup = lookup[lookup["kind"] == kind]
    matched = rows[["image_id", "pred_id"]].merge(lookup, on=["image_id", "pred_id"], how="left")
    if matched["position"].isna().any():
        raise ValueError(f"{int(matched['position'].isna().sum())} {kind} boxes without features")
    positions = matched["position"].to_numpy(int)
    return inside[positions].astype(np.float32), ring[positions].astype(np.float32)


@dataclass
class ObjectErrorHead:
    """Head A: the hierarchical models above."""

    columns: list[str]
    models: dict

    @classmethod
    def fit(cls, rows: pd.DataFrame, columns: list[str], seed: int) -> ObjectErrorHead:
        features = rows[columns]
        matched = rows["is_matched"].to_numpy(bool)
        deleted = rows["needs_delete"].to_numpy(bool)
        from lightgbm import LGBMRegressor

        iou_model = LGBMRegressor(random_state=seed, **LIGHTGBM_PARAMETERS)
        categorical = ["class_id"] if "class_id" in columns else "auto"
        iou_model.fit(
            features[matched],
            rows.loc[matched, "iou"].astype(float),
            categorical_feature=categorical,
        )
        models = {
            "p_delete": _fit(features, rows["needs_delete"], seed),
            "p_duplicate_given_delete": _fit(
                features[deleted], rows.loc[deleted, "is_duplicate"], seed
            ),
            "p_resize_given_keep": _fit(features[matched], rows.loc[matched, "needs_resize"], seed),
            "p_severe_given_keep": _fit(
                features[matched], rows.loc[matched, "severe_localization"], seed
            ),
            "p_relabel_given_keep": _fit(
                features[matched], rows.loc[matched, "needs_relabel"], seed
            ),
            "predicted_iou": iou_model,
        }
        return cls(columns, models)

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        features = rows[self.columns]
        parts = {
            name: model.predict_proba(features)[:, 1]
            for name, model in self.models.items()
            if name != "predicted_iou"
        }
        keep = 1.0 - parts["p_delete"]
        return pd.DataFrame(
            {
                **parts,
                "predicted_iou": self.models["predicted_iou"].predict(features),
                "delete": parts["p_delete"],
                "duplicate": parts["p_delete"] * parts["p_duplicate_given_delete"],
                "resize_tolerance": keep * parts["p_resize_given_keep"],
                "severe_resize_iou_below_050": keep * parts["p_severe_given_keep"],
                "relabel": keep * parts["p_relabel_given_keep"],
            },
            index=rows.index,
        )


def fit_candidate_head(rows: pd.DataFrame, columns: list[str], seed: int):
    """Head B1: P(kept candidate is a missed object)."""
    return _fit(rows[columns], rows["is_missing_object"], seed)


def expected_calibration_error(labels, probabilities, bin_count: int = 10) -> dict:
    """ECE with equal-width bins plus the reliability table (preliminary, before isotonic)."""
    labels = np.asarray(labels, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    edges = np.linspace(0, 1, bin_count + 1)
    bins = np.clip(np.digitize(probabilities, edges[1:-1]), 0, bin_count - 1)
    table, error = [], 0.0
    for index in range(bin_count):
        mask = bins == index
        if not mask.any():
            continue
        predicted, observed = probabilities[mask].mean(), labels[mask].mean()
        error += mask.mean() * abs(predicted - observed)
        table.append(
            {
                "bin": index,
                "count": int(mask.sum()),
                "predicted": round(float(predicted), 4),
                "observed": round(float(observed), 4),
            }
        )
    return {"ece": round(float(error), 4), "reliability": table}
