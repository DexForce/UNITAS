"""Small, schema-independent transforms used by the episode datasets."""

from __future__ import annotations

import numpy as np

from unitas.inference.robots.robotwin import _stable_int_hash


def _scene_point_fields(sample: dict, point_count: int):
    """Yield arrays whose second axis is the shared scene-point axis."""
    for key, value in sample.items():
        if (
            key.startswith("scene_")
            and isinstance(value, np.ndarray)
            and (value.ndim >= 2)
            and (value.shape[1] == point_count)
        ):
            yield (key, value)


def _robot_point_fields(sample: dict, point_count: int):
    """Yield arrays whose second axis is the shared robot-token axis."""
    for key, value in sample.items():
        if (
            (key.startswith("robot_") or key.startswith("history_robot_"))
            and isinstance(value, np.ndarray)
            and (value.ndim >= 2)
            and (value.shape[1] == point_count)
        ):
            yield (key, value)


def filter_within_bounds(
    sample: dict, bounds_min=(-3.0, -3.0, -3.0), bounds_max=(3.0, 3.0, 3.0)
) -> dict:
    """Remove a scene point if it leaves the workspace at any timestep."""
    flows = np.asarray(sample["scene_flows"])
    if flows.shape[1] == 0:
        sample["__out_of_bounds__"] = False
        return sample
    lower = np.asarray(bounds_min, dtype=flows.dtype)
    upper = np.asarray(bounds_max, dtype=flows.dtype)
    keep = np.all((flows > lower) & (flows < upper), axis=(0, 2))
    if not np.any(keep):
        raise ValueError(f"{sample.get('__key__', '<sample>')} has no in-bounds scene points")
    original_count = flows.shape[1]
    for key, value in list(_scene_point_fields(sample, original_count)):
        sample[key] = value[:, keep, ...]
    sample["__out_of_bounds__"] = bool(not np.all(keep))
    return sample


def _voxel_representatives(points: np.ndarray, grid_size: float, random: bool) -> np.ndarray:
    if grid_size <= 0:
        raise ValueError(f"grid_size must be positive, got {grid_size}")
    coordinates = np.floor(points / grid_size).astype(np.int64)
    order = np.lexsort((coordinates[:, 2], coordinates[:, 1], coordinates[:, 0]))
    sorted_coordinates = coordinates[order]
    starts = np.r_[True, np.any(sorted_coordinates[1:] != sorted_coordinates[:-1], axis=1)]
    group_starts = np.flatnonzero(starts)
    group_ends = np.r_[group_starts[1:], len(order)]
    if random:
        offsets = np.asarray(
            [np.random.randint(end - begin) for begin, end in zip(group_starts, group_ends)]
        )
        return order[group_starts + offsets]
    return order[group_starts]


def scene_sample_indices(
    points: np.ndarray,
    *,
    grid_size: float,
    mode: str,
    max_scene_points: int,
    scene_drop_rate: float,
    deterministic: bool,
    seed: int,
    sample_key: str,
) -> np.ndarray:
    """Voxelize frame-0 points and return the final scene-token indices.

    ``scene_drop_rate`` is applied once, here on the CPU.  The retained count is
    ``floor(min(num_voxels, max_scene_points) * (1 - scene_drop_rate))``, with
    one point retained for every non-empty input.  Sampling is without
    replacement, so the returned trajectory points are unique.
    """
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError(f"scene points must be [N,3], got {points.shape}")
    if max_scene_points <= 0:
        raise ValueError(f"max_scene_points must be positive, got {max_scene_points}")
    drop_rate = float(scene_drop_rate)
    if not 0.0 <= drop_rate < 1.0:
        raise ValueError(f"scene_drop_rate must be in [0,1), got {scene_drop_rate}")
    if len(points) == 0:
        return np.empty((0,), dtype=np.int64)
    voxel_indices = _voxel_representatives(
        points, grid_size, random=mode == "train" and (not deterministic)
    )
    capped_count = min(len(voxel_indices), int(max_scene_points))
    keep_count = max(1, int(np.floor(capped_count * (1.0 - drop_rate) + 1e-09)))
    if keep_count >= len(voxel_indices):
        return voxel_indices
    if deterministic:
        rng = np.random.RandomState(_stable_int_hash(seed, sample_key, "scene-final"))
        selected = rng.choice(len(voxel_indices), keep_count, replace=False)
    else:
        selected = np.random.choice(len(voxel_indices), keep_count, replace=False)
    selected.sort()
    return voxel_indices[selected]


def grid_sample_transform(
    sample: dict, grid_size: float, mode: str, *, sample_scene: bool = True
) -> dict:
    """Voxel-sample frame 0 and apply the same indices to every timestep."""
    random = mode == "train"
    scene_count = sample["scene_flows"].shape[1]
    if sample_scene and scene_count > 0:
        scene_indices = _voxel_representatives(sample["scene_flows"][0], grid_size, random=random)
        for key, value in list(_scene_point_fields(sample, scene_count)):
            sample[key] = value[:, scene_indices, ...]
    if not bool(sample.get("__preserve_robot_token_order__", False)):
        robot_count = sample["robot_flows"].shape[1]
        robot_indices = _voxel_representatives(sample["robot_flows"][0], grid_size, random=random)
        for key, value in list(_robot_point_fields(sample, robot_count)):
            sample[key] = value[:, robot_indices, ...]
    return sample


def center_shift(sample: dict) -> dict:
    """Center all 3-D fields using frame-0 scene and robot points."""
    shift = (
        np.concatenate((sample["scene_flows"][0], sample["robot_flows"][0]), axis=0)
        .mean(axis=0)
        .astype(np.float32)
    )
    for key, value in list(sample.items()):
        if isinstance(value, np.ndarray) and key.endswith("_flows"):
            sample[key] = value - shift
    for key in ("eef_poses", "history_eef_poses"):
        if key in sample:
            sample[key][..., :3] -= shift
    for key, value in sample.items():
        if key.endswith("_extrinsic") and isinstance(value, np.ndarray):
            value[..., :3, 3] += np.einsum("...ij,j->...i", value[..., :3, :3], shift)
    sample["__center_shift__"] = shift
    return sample
