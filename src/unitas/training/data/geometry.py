"""Transforms from saved simulator states to the model coordinate frame."""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from unitas.inference.robots import transforms as transform_utils
from unitas.inference.robots.assets import resolve_robot_urdf
from unitas.inference.robots.robotwin import (
    ROBOTWIN_EMBODIMENT_SPECS,
    RobotWinLiteSampler,
    _robotwin_side_seed,
    configure_robotwin_gripper_surface_points,
    robotwin_model_from_source,
)
from unitas.models.config import normalize_robotwin_robot_type

ROBOTWIN_SAMPLER_REGISTRY_KEY = "__robotwin_sampler_registry__"


def build_robotwin_sampler_registry(device="cpu"):
    spec = ROBOTWIN_EMBODIMENT_SPECS["aloha"]
    return {
        ROBOTWIN_SAMPLER_REGISTRY_KEY: True,
        "aloha": {
            side: RobotWinLiteSampler(
                urdf_path=resolve_robot_urdf("robotwin"),
                device=device,
                link_whitelist=list(getattr(spec, f"{side}_gripper_links")),
                root_transform=getattr(spec, f"{side}_root_transform"),
                robot_type="aloha",
                side=side,
            )
            for side in ("left", "right")
        },
    }


def robotwin_robot_type(sample: dict) -> str:
    value = sample.get("robot_type")
    if value is None:
        metadata = sample.get("robotwin_source_metadata")
        if isinstance(metadata, dict):
            value = metadata.get("robot_type")
    return normalize_robotwin_robot_type(value)


def transform_robotwin_coordinate_frame(sample: dict, coordinate_frame: str) -> dict:
    """Transform every spatial RoboTwin field into the requested model frame."""
    coordinate_frame = str(coordinate_frame).strip().lower()
    transform = robotwin_model_from_source(robotwin_robot_type(sample), coordinate_frame)
    sample["robotwin_coordinate_frame"] = coordinate_frame
    if coordinate_frame == "source":
        return sample

    return transform_spatial_sample(sample, transform)


def transform_spatial_sample(sample: dict, model_from_source: np.ndarray) -> dict:
    """Apply one rigid model-from-source transform to every spatial sample field."""
    transform = np.asarray(model_from_source, dtype=np.float32)
    if transform.shape != (4, 4):
        raise ValueError(f"model_from_source must be [4,4], got {transform.shape}")

    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    transform_inv = np.linalg.inv(transform).astype(np.float32)

    for key, value in list(sample.items()):
        if not isinstance(value, np.ndarray):
            continue
        if key.endswith("_flows") and value.shape[-1] == 3:
            sample[key] = (np.einsum("...j,ij->...i", value, rotation) + translation).astype(
                value.dtype, copy=False
            )
        elif key in {"scene_normals", "robot_normals"}:
            sample[key] = np.einsum("...j,ij->...i", value, rotation).astype(
                value.dtype, copy=False
            )
        elif key in {"eef_poses", "history_eef_poses", "base_pose"}:
            original_shape = value.shape
            matrices = transform_utils.convert_pose_quat2mat(value.reshape(-1, 7))
            matrices = np.einsum("ij,njk->nik", transform.astype(matrices.dtype), matrices)
            sample[key] = np.asarray(
                transform_utils.convert_pose_mat2quat(matrices), dtype=value.dtype
            ).reshape(original_shape)
        elif key.endswith("_extrinsic") and value.shape[-2:] == (4, 4):
            sample[key] = (value @ transform_inv.astype(value.dtype)).astype(
                value.dtype, copy=False
            )

    sample["__model_from_source__"] = transform
    return sample


def _robotwin_joint_names(sample: dict) -> list[str]:
    joint_names = sample.get("joint_names")
    if joint_names is None:
        raise KeyError("joint_names are required for RobotWin FK")
    return [
        name.decode("utf-8") if isinstance(name, (bytes, bytearray)) else str(name)
        for name in list(joint_names)
    ]


def _robotwin_joint_dict(
    sample: dict,
    robot_sampler: RobotWinLiteSampler,
    joint_positions: torch.Tensor,
    side: str | None = None,
) -> dict[str, torch.Tensor]:
    joint_names = _robotwin_joint_names(sample)
    name_to_indices: dict[str, list[int]] = {}
    for idx, name in enumerate(joint_names):
        name_to_indices.setdefault(name, []).append(idx)

    if side is None:
        side = getattr(robot_sampler, "side", None)
    side_occurrence = {"left": 0, "right": 1}.get(str(side).lower() if side is not None else "", 0)

    effective_joint_names = [name for name in robot_sampler.joint_names if name in name_to_indices]
    if not effective_joint_names:
        raise KeyError(
            "No matching RobotWin joint names between URDF and sample. "
            f"URDF joints={robot_sampler.joint_names}, sample joints={joint_names}"
        )
    reorder = []
    for name in effective_joint_names:
        indices = name_to_indices[name]
        occurrence = min(side_occurrence, len(indices) - 1)
        reorder.append(indices[occurrence])
    reorder_indices = torch.tensor(reorder, dtype=torch.long, device=joint_positions.device)
    positions = joint_positions[:, reorder_indices]
    return {
        name: positions[:, index].reshape(-1) for index, name in enumerate(effective_joint_names)
    }


def _as_float_colors(colors: np.ndarray) -> np.ndarray:
    if colors.dtype == np.uint8:
        return colors.astype(np.float32) / 255.0
    return colors.astype(np.float32, copy=False)


def _robotwin_compute_side_flows(
    sample: dict,
    side_sampler: RobotWinLiteSampler,
    joint_positions_np: np.ndarray,
    num_points: int,
    *,
    side: str,
    seed: int | None,
    presample: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if presample:
        side_sampler.presample(num_points, seed=seed)
    device = side_sampler.device
    dtype = side_sampler.dtype
    joint_positions = torch.as_tensor(joint_positions_np, device=device, dtype=dtype)
    joint_dict = _robotwin_joint_dict(sample, side_sampler, joint_positions, side=side)
    robot_flows, robot_colors, robot_normals = side_sampler.compute_points(joint_dict)
    return (
        robot_flows.cpu().numpy(),
        _as_float_colors(robot_colors.cpu().numpy()),
        robot_normals.cpu().numpy(),
    )


def _get_robotwin_side_samplers(
    robot_sampler,
    sample: dict | None = None,
) -> tuple[RobotWinLiteSampler, RobotWinLiteSampler]:
    if not isinstance(robot_sampler, dict):
        raise TypeError(
            "RobotWin robot_sampler must be a dict with 'left' and 'right' RobotWinLiteSampler instances"
        )
    if robot_sampler.get(ROBOTWIN_SAMPLER_REGISTRY_KEY):
        if sample is None:
            raise ValueError("sample is required when selecting from a RobotWin sampler registry")
        robot_type = robotwin_robot_type(sample)
        entry = robot_sampler.get(robot_type)
        if not isinstance(entry, dict):
            raise KeyError(f"RobotWin sampler registry has no entry for robot_type={robot_type!r}")
        return entry["left"], entry["right"]
    if "left" not in robot_sampler or "right" not in robot_sampler:
        raise TypeError(
            "RobotWin robot_sampler must be a dict with 'left' and 'right' RobotWinLiteSampler instances"
        )
    return robot_sampler["left"], robot_sampler["right"]


def build_robotwin_robot_flows(
    sample: dict,
    sampler_registry: dict,
    num_tokens_per_arm: int,
    *,
    seed: int,
) -> dict:
    """Build future and history gripper trajectories from episode joint states.

    Episode HDF5 already contains both temporal windows, so this entry point has
    no source-file lookup or history fallback.  Future and history reuse exactly
    the same presampled surface points.
    """
    num_per_arm = int(num_tokens_per_arm)
    left_sampler, right_sampler = _get_robotwin_side_samplers(sampler_registry, sample)
    robot_type = robotwin_robot_type(sample)
    configure_robotwin_gripper_surface_points(
        left_sampler,
        robot_type=robot_type,
        side="left",
        num_points=num_per_arm,
        seed=seed,
    )
    configure_robotwin_gripper_surface_points(
        right_sampler,
        robot_type=robot_type,
        side="right",
        num_points=num_per_arm,
        seed=seed,
    )
    future_joints = np.asarray(sample["joint_positions"], dtype=np.float32)
    future_left, left_colors, left_normals = _robotwin_compute_side_flows(
        sample,
        left_sampler,
        future_joints,
        num_per_arm,
        side="left",
        seed=seed,
        presample=False,
    )
    future_right, right_colors, right_normals = _robotwin_compute_side_flows(
        sample,
        right_sampler,
        future_joints,
        num_per_arm,
        side="right",
        seed=seed,
        presample=False,
    )
    future_flows = np.concatenate((future_left, future_right), axis=1)
    history_joints = np.asarray(sample["history_joint_positions"], dtype=np.float32)
    history_left, _, _ = _robotwin_compute_side_flows(
        sample,
        left_sampler,
        history_joints,
        num_per_arm,
        side="left",
        seed=_robotwin_side_seed(seed, "left"),
        presample=False,
    )
    history_right, _, _ = _robotwin_compute_side_flows(
        sample,
        right_sampler,
        history_joints,
        num_per_arm,
        side="right",
        seed=_robotwin_side_seed(seed, "right"),
        presample=False,
    )
    history_flows = np.concatenate((history_left, history_right), axis=1)
    future_valid = np.asarray(sample["future_valid_mask"], dtype=np.bool_)
    history_valid = np.asarray(sample["history_valid_mask"], dtype=np.bool_)
    return {
        "robot_flows": future_flows,
        "robot_colors": np.concatenate((left_colors, right_colors), axis=1),
        "robot_normals": np.concatenate((left_normals, right_normals), axis=1),
        "robot_exists": np.broadcast_to(future_valid[:, None], future_flows.shape[:2]).copy(),
        "history_robot_flows": history_flows,
        "history_robot_exists": np.broadcast_to(
            history_valid[:, None], history_flows.shape[:2]
        ).copy(),
        "__preserve_robot_token_order__": True,
    }


def euler_xyz_poses_to_matrices(poses: np.ndarray) -> np.ndarray:
    """Convert ``[x,y,z,roll,pitch,yaw]`` rows to homogeneous matrices."""
    poses = np.asarray(poses, dtype=np.float32)
    if poses.ndim != 2 or poses.shape[1] != 6:
        raise ValueError(f"poses must have shape [T,6], got {poses.shape}")
    matrices = np.broadcast_to(np.eye(4, dtype=np.float32), (len(poses), 4, 4)).copy()
    matrices[:, :3, :3] = Rotation.from_euler("xyz", poses[:, 3:6]).as_matrix().astype(np.float32)
    matrices[:, :3, 3] = poses[:, :3]
    return matrices


def vlabench_action_tcp_matrices(
    trajectory: np.ndarray,
    robot_base_to_world: np.ndarray,
    ee_to_tcp: np.ndarray,
    *,
    legacy_conversion: bool,
) -> np.ndarray:
    """Return commanded canonical TCP poses in the saved robot-base frame.

    ``trajectory[t]`` is the EE waypoint executed from observation ``t`` and
    has layout ``[xyz, euler_xyz, left_finger, right_finger]``.

    Old ``conversion_complete`` files copied the source trajectory after only
    subtracting the base translation.  Their xyz origin is the robot base but
    their axes and Euler rotations are still world-frame.  Reconstructing the
    world pose and applying the full SE(3) transform fixes that format bug.
    New ``generation_complete`` files already store trajectory in robot-base.
    """
    trajectory = np.asarray(trajectory, dtype=np.float32)
    if trajectory.ndim != 2 or trajectory.shape[1] != 8:
        raise ValueError(f"VLABench trajectory must have shape [T,8], got {trajectory.shape}")
    world_from_base = np.asarray(robot_base_to_world, dtype=np.float32)
    if world_from_base.shape != (4, 4):
        raise ValueError(f"robot_base_to_world must be [4,4], got {world_from_base.shape}")
    if legacy_conversion:
        world_ee = euler_xyz_poses_to_matrices(trajectory[:, :6])
        # The legacy source already subtracted the base translation from xyz.
        world_ee[:, :3, 3] += world_from_base[:3, 3]
        base_ee = np.linalg.inv(world_from_base)[None] @ world_ee
    else:
        base_ee = euler_xyz_poses_to_matrices(trajectory[:, :6])
    return (base_ee @ np.asarray(ee_to_tcp, dtype=np.float32)[None]).astype(np.float32)
