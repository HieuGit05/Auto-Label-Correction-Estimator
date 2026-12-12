"""The locked V5 head checkpoints, loaded once (P5 final protocol, P6 serving).

Head A (object error), head B1 (candidate), the P2 LightGBM count baseline and head B2 (region
network). `variant_raw_scores` (offline corruption / weak-detector scoring) and the serving
engine take the same object, so both paths score with identical models. Heavy dependencies
(joblib models with LightGBM, torch) are imported only when the models are loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from alce.configuration import resolve_path


def count_baseline_path():
    return resolve_path("models") / "v5" / "p4" / "count_baseline_lightgbm.joblib"


@dataclass
class LockedHeadModels:
    selected_heads: dict
    object_error_head: Any
    candidate_head: Any
    count_baseline: Any
    region_network: Any
    region_batch_size: int
    device: str

    @classmethod
    def load(cls, locked: dict, device: str) -> LockedHeadModels:
        import joblib
        import torch

        from alce.object_errors import region_estimator as region
        from alce.object_errors.heads_experiment import heads_settings, model_directory

        heads = locked["selected_heads"]
        directory = model_directory()
        variant = heads["region_head"]
        head_values = heads_settings()
        training = region.TrainingSettings.from_configuration(
            head_values["region_head"], int(head_values["seed"])
        )
        network = region.build_network(
            region.channel_count(variant, 0), training.width, training.dilations
        )
        state = torch.load(
            directory / f"region_head_{variant}.pt", map_location="cpu", weights_only=True
        )
        network.load_state_dict(state)
        network.to(device).eval()
        return cls(
            selected_heads=dict(heads),
            object_error_head=joblib.load(
                directory / f"object_error_head_{heads['object_error_head']}.joblib"
            ),
            candidate_head=joblib.load(
                directory / f"candidate_head_{heads['candidate_head']}.joblib"
            ),
            count_baseline=joblib.load(count_baseline_path()),
            region_network=network,
            region_batch_size=int(training.batch_size),
            device=device,
        )
