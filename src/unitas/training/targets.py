"""Trajectory validity and padding before loss construction."""

from __future__ import annotations

import torch


def _expanded_mask(mask: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    expanded = mask.bool()
    while expanded.ndim < value.ndim:
        expanded = expanded.unsqueeze(-1)
    return expanded


def _sanitize_xyz_trajectory(
    value: torch.Tensor,
    exists: torch.Tensor,
    *,
    current_index: int,
    max_distance_m: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return finite trajectory values and a physical supervision mask.

    Invalid values are filled with the current state so they cannot create huge
    relative flows before the loss mask is applied.  The original ``exists``
    mask is still narrowed, never widened.
    """
    if value.ndim != 4 or value.shape[-1] != 3:
        raise ValueError(f"xyz trajectory must be [B,T,N,3], got {tuple(value.shape)}")
    if exists.shape != value.shape[:-1]:
        raise ValueError(
            f"xyz trajectory/exists mismatch: {tuple(value.shape)}/{tuple(exists.shape)}"
        )
    original_exists = exists.bool()
    finite = torch.isfinite(value).all(dim=-1)
    finite_value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
    in_workspace = torch.linalg.vector_norm(finite_value, dim=-1) <= float(max_distance_m)
    valid = original_exists & finite & in_workspace

    current = finite_value[:, current_index]
    current_valid = valid[:, current_index]
    current = torch.where(current_valid.unsqueeze(-1), current, torch.zeros_like(current))
    safe = torch.where(
        _expanded_mask(valid, finite_value),
        finite_value,
        current.unsqueeze(1).expand_as(finite_value),
    )
    return safe, valid, original_exists & ~valid, original_exists


def _sanitize_eef_trajectory(
    poses: torch.Tensor,
    open_value: torch.Tensor,
    exists: torch.Tensor,
    *,
    current_index: int,
    max_distance_m: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Filter non-finite/over-5m EEF targets and fill them safely."""
    if poses.ndim != 4 or poses.shape[-1] != 7:
        raise ValueError(f"EEF poses must be [B,T,A,7], got {tuple(poses.shape)}")
    if exists.shape != poses.shape[:-1]:
        raise ValueError(f"EEF pose/exists mismatch: {tuple(poses.shape)}/{tuple(exists.shape)}")
    if open_value.shape[:3] != poses.shape[:3]:
        raise ValueError(f"EEF open/pose mismatch: {tuple(open_value.shape)}/{tuple(poses.shape)}")

    original_exists = exists.bool()
    finite_pose = torch.isfinite(poses).all(dim=-1)
    finite_open = torch.isfinite(open_value).flatten(start_dim=3).all(dim=-1)
    finite_poses = torch.nan_to_num(poses, nan=0.0, posinf=0.0, neginf=0.0)
    finite_open_value = torch.nan_to_num(open_value, nan=0.0, posinf=0.0, neginf=0.0)
    in_workspace = torch.linalg.vector_norm(finite_poses[..., :3], dim=-1) <= float(max_distance_m)
    quaternion_valid = torch.linalg.vector_norm(finite_poses[..., 3:7], dim=-1) > 1e-8
    valid = original_exists & finite_pose & finite_open & in_workspace & quaternion_valid

    identity = finite_poses.new_tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    current_pose = finite_poses[:, current_index]
    current_pose = torch.where(
        valid[:, current_index].unsqueeze(-1),
        current_pose,
        identity.view(1, 1, 7).expand_as(current_pose),
    )
    current_open = finite_open_value[:, current_index]
    current_open = torch.where(
        _expanded_mask(valid[:, current_index], current_open),
        current_open,
        torch.zeros_like(current_open),
    )
    safe_poses = torch.where(
        _expanded_mask(valid, finite_poses),
        finite_poses,
        current_pose.unsqueeze(1).expand_as(finite_poses),
    )
    safe_open = torch.where(
        _expanded_mask(valid, finite_open_value),
        finite_open_value,
        current_open.unsqueeze(1).expand_as(finite_open_value),
    )
    return safe_poses, safe_open, valid, original_exists & ~valid, original_exists


def sanitize_trajectory_supervision(
    batch: dict,
    *,
    max_distance_m: float = 5.0,
) -> dict:
    """Mask nonfinite or out-of-range targets without changing camera or text inputs."""
    if max_distance_m <= 0.0:
        raise ValueError(f"max_distance_m must be positive, got {max_distance_m}")
    output = dict(batch)
    filtered_count = None
    supervised_count = None

    def accumulate(filtered: torch.Tensor, supervised: torch.Tensor) -> None:
        nonlocal filtered_count, supervised_count
        filtered_value = filtered.sum(dtype=torch.float32)
        supervised_value = supervised.sum(dtype=torch.float32)
        filtered_count = (
            filtered_value if filtered_count is None else filtered_count + filtered_value
        )
        supervised_count = (
            supervised_value if supervised_count is None else supervised_count + supervised_value
        )

    for value_key, exists_key, current_index in (
        ("robot_flows", "robot_exists", 0),
        ("history_robot_flows", "history_robot_exists", -1),
    ):
        value = output.get(value_key)
        exists = output.get(exists_key)
        if torch.is_tensor(value) and torch.is_tensor(exists):
            safe, valid, filtered, supervised = _sanitize_xyz_trajectory(
                value,
                exists,
                current_index=current_index,
                max_distance_m=max_distance_m,
            )
            output[value_key] = safe
            output[exists_key] = valid
            accumulate(filtered, supervised)

    for pose_key, open_key, exists_key, current_index in (
        ("eef_poses", "eef_open", "eef_exists", 0),
        ("history_eef_poses", "history_eef_open", "history_eef_exists", -1),
    ):
        poses = output.get(pose_key)
        open_value = output.get(open_key)
        exists = output.get(exists_key)
        if torch.is_tensor(poses) and torch.is_tensor(open_value) and torch.is_tensor(exists):
            safe_poses, safe_open, valid, filtered, supervised = _sanitize_eef_trajectory(
                poses,
                open_value,
                exists,
                current_index=current_index,
                max_distance_m=max_distance_m,
            )
            output[pose_key] = safe_poses
            output[open_key] = safe_open
            output[exists_key] = valid
            accumulate(filtered, supervised)

    if filtered_count is None or supervised_count is None:
        ref = batch.get("robot_flows")
        if not torch.is_tensor(ref):
            return output
        filtered_count = ref.new_zeros((), dtype=torch.float32)
        supervised_count = ref.new_zeros((), dtype=torch.float32)
    output["__trajectory_supervision_filtered_fraction__"] = (
        filtered_count / supervised_count.clamp(min=1.0)
    )
    output["__trajectory_supervision_filtered_count__"] = filtered_count
    return output
