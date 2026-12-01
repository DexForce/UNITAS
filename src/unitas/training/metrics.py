"""Masked trajectory errors for open-loop evaluation."""

import torch
import torch.nn.functional as F


def _total(error, valid):
    return torch.stack((error.masked_fill(~valid, 0).sum(), valid.sum()))


def _trajectory_metrics(name, error, valid, horizon):
    step = (horizon - 1).reshape(-1, 1, 1).expand(-1, 1, valid.shape[-1])
    return {
        f"{name}_mean": _total(error, valid),
        f"{name}_final": _total(error.gather(1, step), valid.gather(1, step)),
    }


def prediction_metrics(pred, batch):
    """Report sums and counts so masked errors can be combined across ranks."""
    xyz = pred["pred_future_xyz"].float()
    horizon = xyz.shape[1]
    valid = batch["robot_exists"][:, 1 : horizon + 1] & pred["gripper_token_mask"][:, None]
    metrics = _trajectory_metrics(
        "action_flow_m",
        (xyz - batch["robot_flows"][:, 1 : horizon + 1]).norm(dim=-1),
        valid,
        batch["gripper_flow_horizon"],
    )
    eef = pred["pred_eef_poses"].float()
    horizon = eef.shape[1]
    target = batch["eef_poses"][:, 1 : horizon + 1].float()
    valid = batch["eef_exists"][:, 1 : horizon + 1]
    steps = batch["eef_flow_horizon"]
    metrics.update(
        _trajectory_metrics("eef_m", (eef[..., :3] - target[..., :3]).norm(dim=-1), valid, steps)
    )
    dot = (F.normalize(eef[..., 3:], dim=-1) * F.normalize(target[..., 3:], dim=-1)).sum(dim=-1)
    dot = dot.abs().clamp(max=1)
    dot = torch.where(dot > 1 - 1e-7, 1.0, dot)
    metrics.update(
        _trajectory_metrics("eef_rotation_deg", torch.rad2deg(2 * dot.acos()), valid, steps)
    )
    opening = pred["pred_eef_open"].reshape_as(valid)
    target_open = batch["eef_open"][:, 1 : horizon + 1].reshape_as(valid)
    metrics.update(
        _trajectory_metrics("gripper_open_mae", (opening - target_open).abs(), valid, steps)
    )
    if "pred_scene_future_xyz" in pred:
        scene = pred["pred_scene_future_xyz"].float()
        horizon = scene.shape[1]
        valid = (
            batch["scene_supervised_mask"][:, 1 : horizon + 1] & pred["scene_token_mask"][:, None]
        )
        error = (scene - batch["scene_flows"][:, 1 : horizon + 1]).norm(dim=-1)
        metrics.update(
            _trajectory_metrics("scene_flow_m", error, valid, batch["scene_flow_horizon"])
        )
    return metrics
