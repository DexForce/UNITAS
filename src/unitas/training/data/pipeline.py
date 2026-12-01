"""Common post-decoding pipeline for all episode-native datasets."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch

from unitas.training.data.transforms import (
    center_shift,
    filter_within_bounds,
    grid_sample_transform,
)


def empty_scene_trajectory(timesteps: int) -> dict[str, np.ndarray]:
    """Return zero-point scene fields when scene-flow training is disabled."""
    shape = (int(timesteps), 0)
    return {
        "scene_flows": np.zeros((*shape, 3), dtype=np.float32),
        "scene_colors": np.zeros((*shape, 3), dtype=np.uint8),
        "scene_normals": np.zeros((*shape, 3), dtype=np.float32),
        "scene_visibility": np.zeros(shape, dtype=np.bool_),
        "scene_depth_valid_mask": np.zeros(shape, dtype=np.bool_),
    }


def apply_common_pipeline(
    sample: dict,
    *,
    mode: str,
    horizon: int,
    grid_size: float,
    center: bool = False,
) -> dict:
    """Filter trajectories and construct the scene supervision mask."""
    if sample["scene_flows"].shape[0] != horizon + 1:
        raise ValueError(
            f"scene trajectory T={sample['scene_flows'].shape[0]} does not match H+1={horizon + 1}"
        )
    sample = filter_within_bounds(sample)
    sample = grid_sample_transform(sample, grid_size=grid_size, mode=mode, sample_scene=False)
    if center:
        sample = center_shift(sample)
    sample["scene_supervised_mask"] = sample["scene_visibility"] & sample["scene_depth_valid_mask"]
    sample["scene_supervised_mask"] &= np.asarray(sample["future_valid_mask"])[:, None]
    return sample


def select_and_convert(sample: dict, final_keys: Iterable[str]) -> dict:
    """Select a documented dataset contract and convert NumPy arrays to tensors."""
    missing = set(final_keys) - set(sample)
    if missing:
        raise KeyError(f"final sample is missing documented keys: {sorted(missing)}")
    output = {}
    for key in final_keys:
        value = sample[key]
        if isinstance(value, np.ndarray):
            try:
                value = torch.from_numpy(value)
            except ValueError:
                value = torch.from_numpy(value.copy())
            if value.dtype in (torch.float16, torch.float32, torch.float64):
                value = value.float()
        output[key] = value
    return output
