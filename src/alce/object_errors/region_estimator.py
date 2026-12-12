"""P3 head B2: uncovered-region estimator on the DINOv3 patch grid (plan 4.1b).

Input per image (rows x columns cells, 45 x 80 at 1280 x 720):
  - DINOv3 patch map projected to k PCA components (float16 cache),
  - box channels from predictions only: covered by a pre-label, highest pre-label confidence,
    covered by a kept candidate, highest candidate confidence,
  - two coordinate channels (row share, column share).
Two heads on one small dilated CNN:
  - heatmap: per cell, P(cell holds the centre of a region target) (binary cross-entropy),
  - count: Poisson rate of region targets in the image (missed objects of group R), so that
    E[ADD] = sum p_B1 + N_B2 never double counts (B1 and B2 targets are disjoint).
Variants for the ablation select input channels: full, without_dinov3, dinov3_only.
Ground truth only builds the targets; it never enters the inputs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from alce.object_errors.patch_features import cell_centers_hit, coverage_maps

BOX_COLUMNS = ["x1", "y1", "x2", "y2"]
BOX_CHANNELS = (
    "covered_by_prelabel",
    "prelabel_confidence",
    "covered_by_candidate",
    "candidate_confidence",
)
COORDINATE_CHANNELS = ("row_share", "column_share")
VARIANTS = ("full", "without_dinov3", "dinov3_only")


def box_channels(
    images: pd.DataFrame,
    prelabels: pd.DataFrame,
    candidates: pd.DataFrame,
    grid: tuple[int, int],
) -> np.ndarray:
    """(len(images), 4, rows, columns) float16 coverage channels, in the order of images."""
    rows, columns = grid
    result = np.zeros((len(images), len(BOX_CHANNELS), rows, columns), np.float16)
    prelabels_by_image = dict(tuple(prelabels.groupby("image_id")))
    candidates_by_image = dict(tuple(candidates.groupby("image_id")))
    for position, image in enumerate(images.itertuples(index=False)):
        for offset, table in ((0, prelabels_by_image), (2, candidates_by_image)):
            boxes = table.get(image.image_id)
            if boxes is None or boxes.empty:
                continue
            covered, best = coverage_maps(
                boxes[BOX_COLUMNS].to_numpy(float),
                boxes["confidence"].to_numpy(float),
                int(image.width),
                int(image.height),
                rows,
                columns,
            )
            result[position, offset] = covered
            result[position, offset + 1] = best
    return result


def region_targets(
    images: pd.DataFrame, missing: pd.DataFrame, grid: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """(heatmap targets (len, rows, columns) bool, counts (len,)) from region-estimator targets."""
    rows, columns = grid
    heatmaps = np.zeros((len(images), rows, columns), bool)
    counts = np.zeros(len(images), np.float32)
    targets = missing[missing["is_region_estimator_target"].astype(bool)]
    by_image = dict(tuple(targets.groupby("image_id")))
    for position, image in enumerate(images.itertuples(index=False)):
        image_targets = by_image.get(image.image_id)
        if image_targets is None:
            continue
        row, column = cell_centers_hit(
            image_targets[["center_x", "center_y"]].to_numpy(float),
            int(image.width),
            int(image.height),
            rows,
            columns,
        )
        heatmaps[position, row, column] = True
        counts[position] = len(image_targets)
    return heatmaps, counts


def coordinate_channels(grid: tuple[int, int]) -> np.ndarray:
    rows, columns = grid
    row, column = np.meshgrid(
        (np.arange(rows) + 0.5) / rows, (np.arange(columns) + 0.5) / columns, indexing="ij"
    )
    return np.stack([row, column]).astype(np.float32)


def assemble_inputs(
    maps: np.ndarray | None, boxes: np.ndarray, grid: tuple[int, int], variant: str
) -> np.ndarray:
    """Batch inputs (B, C, rows, columns) float32 for a variant. maps: (B, rows, columns, k)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    count = len(boxes)
    coordinates = np.broadcast_to(coordinate_channels(grid), (count, 2, *grid))
    parts = []
    if variant in ("full", "dinov3_only"):
        parts.append(np.moveaxis(np.asarray(maps, np.float32), -1, 1))
    if variant in ("full", "without_dinov3"):
        parts.append(np.asarray(boxes, np.float32))
    parts.append(coordinates)
    return np.ascontiguousarray(np.concatenate(parts, axis=1))


def channel_count(variant: str, map_components: int) -> int:
    dino = map_components if variant in ("full", "dinov3_only") else 0
    box = len(BOX_CHANNELS) if variant in ("full", "without_dinov3") else 0
    return dino + box + len(COORDINATE_CHANNELS)


def build_network(input_channels: int, width: int, dilations: list[int]):
    """Dilated CNN with a per-cell heatmap head and an image-level Poisson count head."""
    import torch
    from torch import nn

    class RegionNetwork(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layers, channels = [], input_channels
            for dilation in dilations:
                layers += [
                    nn.Conv2d(channels, width, 3, padding=dilation, dilation=dilation),
                    nn.BatchNorm2d(width),
                    nn.ReLU(inplace=True),
                ]
                channels = width
            self.body = nn.Sequential(*layers)
            self.heatmap = nn.Conv2d(width, 1, 1)
            self.count = nn.Linear(2 * width, 1)

        def forward(self, inputs):
            features = self.body(inputs)
            logits = self.heatmap(features).squeeze(1)
            pooled = torch.cat([features.mean(dim=(2, 3)), features.amax(dim=(2, 3))], dim=1)
            log_rate = self.count(pooled).squeeze(1)
            return logits, log_rate

    return RegionNetwork()


@dataclass
class TrainingSettings:
    width: int
    dilations: list[int]
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    positive_weight: float
    count_loss_weight: float
    seed: int

    @classmethod
    def from_configuration(cls, values: dict, seed: int) -> TrainingSettings:
        return cls(
            width=int(values["width"]),
            dilations=[int(d) for d in values["dilations"]],
            epochs=int(values["epochs"]),
            batch_size=int(values["batch_size"]),
            learning_rate=float(values["learning_rate"]),
            weight_decay=float(values["weight_decay"]),
            positive_weight=float(values["positive_weight"]),
            count_loss_weight=float(values["count_loss_weight"]),
            seed=seed,
        )


class SplitData:
    """Inputs of one split: maps read lazily from a FeatureStore, box channels in memory."""

    def __init__(self, store, images: pd.DataFrame, boxes, heatmaps, counts, grid) -> None:
        self.store = store
        self.images = images.reset_index(drop=True)
        self.boxes, self.heatmaps, self.counts, self.grid = boxes, heatmaps, counts, grid

    def chunks(self, shuffle: bool, generator: np.random.Generator | None):
        """Yield positions grouped by feature part (sequential reads), shuffled if asked."""
        located = self.store.images.set_index("image_id").loc[self.images["image_id"]]
        parts = located["part"].to_numpy()
        names = list(dict.fromkeys(parts))
        if shuffle:
            generator.shuffle(names)
        for name in names:
            positions = np.flatnonzero(parts == name)
            if shuffle:
                generator.shuffle(positions)
            yield positions


def _batches(data: SplitData, batch_size: int, shuffle: bool, generator, variant: str):
    for positions in data.chunks(shuffle, generator):
        maps = None
        if variant != "without_dinov3":
            maps = data.store.maps(data.images["image_id"].to_numpy()[positions])
        for start in range(0, len(positions), batch_size):
            chosen = slice(start, start + batch_size)
            selected = positions[chosen]
            inputs = assemble_inputs(
                None if maps is None else maps[chosen], data.boxes[selected], data.grid, variant
            )
            yield selected, inputs


def _losses(torch, logits, log_rate, heatmaps, counts, settings: TrainingSettings):
    functional = torch.nn.functional
    weight = torch.tensor(settings.positive_weight, device=logits.device)
    heatmap_loss = functional.binary_cross_entropy_with_logits(logits, heatmaps, pos_weight=weight)
    count_loss = functional.poisson_nll_loss(log_rate, counts, log_input=True)
    return heatmap_loss, count_loss


def train_region_estimator(
    train: SplitData,
    validation: SplitData,
    variant: str,
    map_components: int,
    settings: TrainingSettings,
    device: str,
    log=print,
):
    """Fit on train; keep the epoch with the lowest validation loss (model selection on
    estimator_val, as the plan allows). Returns (network, history)."""
    import torch

    torch.manual_seed(settings.seed)
    generator = np.random.default_rng(settings.seed)
    network = build_network(
        channel_count(variant, map_components), settings.width, settings.dilations
    ).to(device)
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    history, best_state, best_loss = [], None, float("inf")
    for epoch in range(settings.epochs):
        network.train()
        totals = np.zeros(3)
        for selected, inputs in _batches(train, settings.batch_size, True, generator, variant):
            heatmaps = torch.from_numpy(train.heatmaps[selected].astype(np.float32)).to(device)
            counts = torch.from_numpy(train.counts[selected]).to(device)
            logits, log_rate = network(torch.from_numpy(inputs).to(device))
            heatmap_loss, count_loss = _losses(torch, logits, log_rate, heatmaps, counts, settings)
            loss = heatmap_loss + settings.count_loss_weight * count_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            totals += [
                len(selected),
                heatmap_loss.item() * len(selected),
                count_loss.item() * len(selected),
            ]
        validation_losses = evaluate_losses(network, validation, variant, settings, device)
        record = {
            "epoch": epoch + 1,
            "train_heatmap_loss": round(float(totals[1] / totals[0]), 5),
            "train_count_loss": round(float(totals[2] / totals[0]), 5),
            **validation_losses,
        }
        history.append(record)
        log(f"B2 {variant} epoch {epoch + 1}: {record}")
        if validation_losses["validation_total_loss"] < best_loss:
            best_loss = validation_losses["validation_total_loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
    network.load_state_dict(best_state)
    return network, history


def evaluate_losses(network, data: SplitData, variant, settings, device) -> dict:
    import torch

    network.eval()
    totals = np.zeros(3)
    with torch.no_grad():
        for selected, inputs in _batches(data, settings.batch_size, False, None, variant):
            heatmaps = torch.from_numpy(data.heatmaps[selected].astype(np.float32)).to(device)
            counts = torch.from_numpy(data.counts[selected]).to(device)
            logits, log_rate = network(torch.from_numpy(inputs).to(device))
            heatmap_loss, count_loss = _losses(torch, logits, log_rate, heatmaps, counts, settings)
            totals += [
                len(selected),
                heatmap_loss.item() * len(selected),
                count_loss.item() * len(selected),
            ]
    heatmap, count = float(totals[1] / totals[0]), float(totals[2] / totals[0])
    return {
        "validation_heatmap_loss": round(heatmap, 5),
        "validation_count_loss": round(count, 5),
        "validation_total_loss": round(heatmap + settings.count_loss_weight * count, 5),
    }


def predict(network, data: SplitData, variant, batch_size: int, device: str):
    """(cell probabilities (len, rows, columns) float32, expected counts (len,))."""
    import torch

    network.eval()
    probabilities = np.zeros((len(data.images), *data.grid), np.float32)
    counts = np.zeros(len(data.images), np.float32)
    with torch.no_grad():
        for selected, inputs in _batches(data, batch_size, False, None, variant):
            logits, log_rate = network(torch.from_numpy(inputs).to(device))
            probabilities[selected] = torch.sigmoid(logits).cpu().numpy()
            counts[selected] = torch.exp(log_rate).cpu().numpy()
    return probabilities, counts


def top_cell_hits(
    probabilities: np.ndarray,
    images: pd.DataFrame,
    targets: pd.DataFrame,
    budget: float,
) -> np.ndarray:
    """Per target: is its centre cell among the top ceil(budget x cells) cells of its image?
    Ties are broken by cell order (stable sort), as in the pilot."""
    count, rows, columns = probabilities.shape
    take = int(np.ceil(budget * rows * columns))
    order = np.argsort(-probabilities.reshape(count, -1), axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(rows * columns)[None, :].repeat(count, 0), axis=1)
    position = pd.Series(np.arange(count), index=images["image_id"].to_numpy())
    image_positions = position.loc[targets["image_id"]].to_numpy()
    sizes = images.set_index("image_id").loc[targets["image_id"]]
    row = np.clip(
        (targets["center_y"].to_numpy(float) / (sizes["height"].to_numpy(float) / rows)).astype(
            int
        ),
        0,
        rows - 1,
    )
    column = np.clip(
        (targets["center_x"].to_numpy(float) / (sizes["width"].to_numpy(float) / columns)).astype(
            int
        ),
        0,
        columns - 1,
    )
    return rank[image_positions, row * columns + column] < take


def cell_items(probabilities: np.ndarray, images: pd.DataFrame, keep_top: int) -> pd.DataFrame:
    """Top keep_top cells of each image as inspectable boxes (image_id, x1..y2, score=p)."""
    count, rows, columns = probabilities.shape
    flat = probabilities.reshape(count, -1)
    top = np.argsort(-flat, axis=1, kind="stable")[:, :keep_top]
    widths = images["width"].to_numpy(float)[:, None] / columns
    heights = images["height"].to_numpy(float)[:, None] / rows
    row, column = top // columns, top % columns
    return pd.DataFrame(
        {
            "image_id": np.repeat(images["image_id"].to_numpy(), keep_top),
            "x1": (column * widths).ravel(),
            "y1": (row * heights).ravel(),
            "x2": ((column + 1) * widths).ravel(),
            "y2": ((row + 1) * heights).ravel(),
            "score": np.take_along_axis(flat, top, axis=1).ravel(),
        }
    )
