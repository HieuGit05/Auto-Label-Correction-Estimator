"""P4.2 S2: Visual Box Verifier on the cached DINOv3 patch maps (configs/v5/verifier.yaml).

The verifier first predicts what a box shows from the image alone (no assigned class, no
detector confidence): a distribution over the 10 BDD classes plus background, and a visual IoU
(how well the box covers an object). Only then is the prediction compared with the assigned
class, which gives the features passed to head A:

  verifier_p_assigned_class     P(content = assigned class)
  verifier_p_same_group_other   P(content = another class of the assigned class's group)
  verifier_p_background         P(content = background)
  verifier_visual_iou           predicted IoU of the box with the best object

Input per box, pooled from the PCA-64 patch map (45 x 80 cells of 16 px at 1280 x 720): mean
inside the box cells, mean over a one-cell ring, the four ring sides separately (left, right,
top, bottom: a box moved off its object leaves the object on one side) and the box geometry.

Training uses natural boxes of estimator_train only (never the corruption generator):
  content   GT boxes (their class); natural pre-labels / candidates with IoU >= 0.5 to a GT box
            (that box's class); background = natural boxes with IoU < 0.1 to every GT box,
            except pre-labels with confidence >= 0.5 (the P4 DELETE audit found many of those
            to be unlabelled objects, so they are left out instead of called background)
  IoU       natural pre-labels / candidates: best IoU with any GT box (the excluded confident
            unmatched pre-labels get no target); GT boxes: 1.0
Heavy dependency (torch) is imported lazily.

Duplicate Rule (designed AFTER the development corruption showed that exact copies are never
seen in training): among pre-labels of the same class whose IoU >= minimum_iou, the one with
the highest confidence (then the lowest pred_id) is kept and every other one is marked as a
redundant duplicate (p_delete = 1, p_duplicate | delete = 1); the kept box is unchanged, so a
duplicate is paid once, as one DELETE.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alce.data.schema import BDD_CLASSES
from alce.features.dense_pooling import box_to_cells
from alce.matching.iou import pairwise_iou

BACKGROUND = len(BDD_CLASSES)  # content class index 10
CONTENT_CLASSES = len(BDD_CLASSES) + 1
GEOMETRY_COUNT = 5
VERIFIER_COLUMNS = [
    "verifier_p_assigned_class",
    "verifier_p_same_group_other",
    "verifier_p_background",
    "verifier_visual_iou",
]
NO_LABEL = -1


def feature_size(component_count: int) -> int:
    return 6 * component_count + GEOMETRY_COUNT


def pooled_box_features(
    patches: np.ndarray, boxes_xyxy: np.ndarray, image_width: float, image_height: float
) -> np.ndarray:
    """patches (rows, columns, k) -> (N, 6k + 5): inside, ring, left, right, top, bottom means
    and geometry (log width / W, log height / H, log aspect, centre x / W, centre y / H). A side
    outside the grid repeats the inside mean."""
    rows, columns, size = patches.shape
    patches = np.asarray(patches, np.float32)
    boxes = np.asarray(boxes_xyxy, np.float64).reshape(-1, 4)
    result = np.zeros((len(boxes), feature_size(size)), np.float32)
    for index, box in enumerate(boxes):
        top, bottom, left, right = box_to_cells(box, image_width, image_height, rows, columns)
        inside = patches[top:bottom, left:right].mean(axis=(0, 1))
        mask = np.zeros((rows, columns), bool)
        mask[max(top - 1, 0) : bottom + 1, max(left - 1, 0) : right + 1] = True
        mask[top:bottom, left:right] = False
        ring = patches[mask].mean(axis=0) if mask.any() else inside
        sides = (
            patches[top:bottom, left - 1] if left > 0 else None,
            patches[top:bottom, right] if right < columns else None,
            patches[top - 1, left:right] if top > 0 else None,
            patches[bottom, left:right] if bottom < rows else None,
        )
        side_means = [inside if side is None else side.mean(axis=0) for side in sides]
        result[index, : 6 * size] = np.concatenate([inside, ring, *side_means])
    width = np.maximum(boxes[:, 2] - boxes[:, 0], 1.0)
    height = np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)
    result[:, 6 * size :] = np.column_stack(
        [
            np.log(width / image_width),
            np.log(height / image_height),
            np.log(width / height),
            (boxes[:, 0] + boxes[:, 2]) / (2 * image_width),
            (boxes[:, 1] + boxes[:, 3]) / (2 * image_height),
        ]
    )
    return result


@dataclass(frozen=True)
class SupervisionRules:
    content_minimum_iou: float
    background_maximum_iou: float
    exclude_prelabel_confidence_from: float


def natural_box_labels(
    boxes: np.ndarray,
    is_prelabel: np.ndarray,
    confidence: np.ndarray,
    truth_boxes: np.ndarray,
    truth_classes: np.ndarray,
    rules: SupervisionRules,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(content label, IoU target, best IoU) of natural detector boxes of one image."""
    if len(truth_boxes):
        iou = pairwise_iou(np.asarray(boxes, float), np.asarray(truth_boxes, float))
        best = iou.max(axis=1)
        best_class = np.asarray(truth_classes, int)[iou.argmax(axis=1)]
    else:
        best = np.zeros(len(boxes))
        best_class = np.full(len(boxes), NO_LABEL)
    suspect = (
        np.asarray(is_prelabel, bool)
        & (np.asarray(confidence, float) >= rules.exclude_prelabel_confidence_from)
        & (best < rules.background_maximum_iou)
    )
    content = np.where(
        best >= rules.content_minimum_iou,
        best_class,
        np.where((best < rules.background_maximum_iou) & ~suspect, BACKGROUND, NO_LABEL),
    )
    target = np.where(suspect, np.nan, best)
    return content.astype(int), target, best


def verifier_columns(
    probabilities: np.ndarray, visual_iou: np.ndarray, assigned_classes, group_of_class: dict
) -> pd.DataFrame:
    """Compare the predicted content with the assigned class (see the module docstring)."""
    probabilities = np.asarray(probabilities, float)
    assigned = np.asarray(assigned_classes, int)
    rows = np.arange(len(assigned))
    p_assigned = probabilities[rows, assigned]
    members = np.zeros((len(assigned), BACKGROUND), bool)
    for class_id in range(BACKGROUND):
        group = group_of_class.get(class_id, -1 - class_id)
        same = np.array(
            [group_of_class.get(other, -1 - other) == group for other in range(BACKGROUND)]
        )
        same[class_id] = False
        members[assigned == class_id] = same
    p_same = (probabilities[:, :BACKGROUND] * members).sum(axis=1)
    p_background = probabilities[:, BACKGROUND]
    p_other_group = np.clip(1.0 - p_assigned - p_same - p_background, 0.0, 1.0)
    share = np.divide(
        p_same,
        p_same + p_other_group,
        out=np.zeros(len(assigned)),
        where=(p_same + p_other_group) > 1e-9,
    )
    return pd.DataFrame(
        {
            "verifier_p_assigned_class": p_assigned,
            "verifier_p_same_group_other": p_same,
            "verifier_p_background": p_background,
            "verifier_visual_iou": np.clip(np.asarray(visual_iou, float), 0.0, 1.0),
            "same_group_share": share,
        }
    )


# --- network -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NetworkSettings:
    hidden: tuple[int, ...]
    dropout: float
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    iou_loss_weight: float

    @classmethod
    def from_mapping(cls, values: dict) -> NetworkSettings:
        return cls(
            tuple(int(v) for v in values["hidden"]),
            float(values["dropout"]),
            int(values["epochs"]),
            int(values["batch_size"]),
            float(values["learning_rate"]),
            float(values["weight_decay"]),
            float(values["iou_loss_weight"]),
        )


def _network(input_size: int, settings: NetworkSettings):
    import torch
    from torch import nn

    class VerifierNetwork(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layers, width = [], input_size
            for hidden in settings.hidden:
                layers += [nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(settings.dropout)]
                width = hidden
            self.trunk = nn.Sequential(*layers)
            self.content = nn.Linear(width, CONTENT_CLASSES)
            self.iou = nn.Linear(width, 1)

        def forward(self, inputs):
            hidden = self.trunk(inputs)
            return self.content(hidden), torch.sigmoid(self.iou(hidden)).squeeze(-1)

    return VerifierNetwork()


@dataclass
class VisualVerifier:
    mean: np.ndarray
    scale: np.ndarray
    state: dict
    settings: NetworkSettings

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        content_labels: np.ndarray,
        iou_targets: np.ndarray,
        settings: NetworkSettings,
        seed: int,
        device: str,
    ) -> VisualVerifier:
        import torch

        torch.manual_seed(seed)
        generator = np.random.default_rng(seed)
        features = np.asarray(features, np.float32)
        mean = features.mean(axis=0)
        scale = features.std(axis=0) + 1e-6
        inputs = torch.from_numpy((features - mean) / scale)
        labels = torch.from_numpy(np.asarray(content_labels, np.int64))
        targets = torch.from_numpy(np.nan_to_num(np.asarray(iou_targets, np.float32), nan=-1.0))
        network = _network(features.shape[1], settings).to(device)
        optimizer = torch.optim.AdamW(
            network.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
        )
        cross_entropy = torch.nn.CrossEntropyLoss(ignore_index=NO_LABEL)
        for _ in range(settings.epochs):
            network.train()
            order = torch.from_numpy(generator.permutation(len(inputs)))
            for start in range(0, len(order), settings.batch_size):
                chosen = order[start : start + settings.batch_size]
                batch = inputs[chosen].to(device)
                label, target = labels[chosen].to(device), targets[chosen].to(device)
                logits, iou = network(batch)
                loss = torch.zeros((), device=device)
                if (label != NO_LABEL).any():
                    loss = loss + cross_entropy(logits, label)
                known = target >= 0
                if known.any():
                    loss = loss + settings.iou_loss_weight * torch.mean(
                        (iou[known] - target[known]) ** 2
                    )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        state = {key: value.detach().cpu() for key, value in network.state_dict().items()}
        return cls(mean, scale, state, settings)

    def predict(self, features: np.ndarray, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
        """(content probabilities (N, 11), visual IoU (N,))."""
        import torch

        network = _network(len(self.mean), self.settings)
        network.load_state_dict(self.state)
        network.to(device).eval()
        inputs = (np.asarray(features, np.float32) - self.mean) / self.scale
        probabilities, ious = [], []
        with torch.no_grad():
            for start in range(0, len(inputs), 65536):
                batch = torch.from_numpy(inputs[start : start + 65536]).to(device)
                logits, iou = network(batch)
                probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
                ious.append(iou.cpu().numpy())
        if not probabilities:
            return np.zeros((0, CONTENT_CLASSES)), np.zeros(0)
        return np.concatenate(probabilities), np.concatenate(ious)


def group_folds(groups, folds: int, seed: int) -> np.ndarray:
    """Fold of every row, drawn over whole groups."""
    groups = np.asarray(groups)
    unique = np.random.default_rng(seed).permutation(np.unique(groups))
    fold_of_group = {group: position % folds for position, group in enumerate(unique)}
    return np.array([fold_of_group[group] for group in groups])


# --- duplicate rule ----------------------------------------------------------------------------


def _root(parent: list[int], node: int) -> int:
    while parent[node] != node:
        parent[node] = parent[parent[node]]
        node = parent[node]
    return node


def redundant_duplicates(boxes: pd.DataFrame, minimum_iou: float) -> np.ndarray:
    """True for every pre-label that is a redundant copy (same class, IoU >= minimum_iou with a
    box of its cluster) other than the cluster's kept box (highest confidence, then lowest
    pred_id). `boxes`: image_id, pred_id, class_id, x1..y2, confidence."""
    result = np.zeros(len(boxes), bool)
    positions = pd.Series(np.arange(len(boxes)), index=boxes.index)
    for _, rows in boxes.groupby(["image_id", "class_id"], sort=False):
        if len(rows) < 2:
            continue
        iou = pairwise_iou(
            rows[["x1", "y1", "x2", "y2"]].to_numpy(float),
            rows[["x1", "y1", "x2", "y2"]].to_numpy(float),
        )
        np.fill_diagonal(iou, 0.0)
        linked = iou >= minimum_iou
        if not linked.any():
            continue
        parent = list(range(len(rows)))
        for first, second in zip(*np.nonzero(linked), strict=True):
            parent[_root(parent, first)] = _root(parent, second)
        clusters = pd.Series([_root(parent, node) for node in range(len(rows))])
        order = rows.assign(cluster=clusters.to_numpy()).sort_values(
            ["cluster", "confidence", "pred_id"], ascending=[True, False, True]
        )
        redundant = order.duplicated("cluster", keep="first")
        result[positions.loc[redundant.index[redundant.to_numpy()]].to_numpy()] = True
    return result


def recompute_events(prelabels: pd.DataFrame) -> pd.DataFrame:
    """Event columns from the calibrated part probabilities (as HeadCalibration.apply)."""
    prelabels = prelabels.copy()
    keep = 1.0 - prelabels["p_delete"]
    prelabels["event_delete"] = prelabels["p_delete"]
    prelabels["event_duplicate"] = prelabels["p_delete"] * prelabels["p_duplicate_given_delete"]
    prelabels["event_resize"] = keep * prelabels["p_resize_given_keep"]
    prelabels["event_severe_resize"] = keep * prelabels["p_severe_given_keep"]
    prelabels["event_relabel"] = keep * prelabels["p_relabel_given_keep"]
    return prelabels


def apply_duplicate_rule(prelabels: pd.DataFrame, minimum_iou: float) -> tuple[pd.DataFrame, int]:
    """Calibrated pre-labels with the rule applied, and the number of boxes it marked."""
    redundant = redundant_duplicates(prelabels, minimum_iou)
    prelabels = prelabels.copy()
    prelabels.loc[redundant, "p_delete"] = 1.0
    prelabels.loc[redundant, "p_duplicate_given_delete"] = 1.0
    return recompute_events(prelabels), int(redundant.sum())
