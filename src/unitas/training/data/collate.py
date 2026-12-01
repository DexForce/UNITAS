from __future__ import annotations

import torch
import torch.nn.functional as F

_SCENE_TIME_POINT_KEYS = frozenset({"scene_flows", "scene_supervised_mask"})
_FUTURE_TIME_KEYS = frozenset(
    {
        "scene_flows",
        "scene_supervised_mask",
        "robot_flows",
        "robot_exists",
        "robot_codec_exists",
        "eef_poses",
        "eef_open",
        "eef_exists",
        "future_valid_mask",
        "clip_frame_indices",
        "clip_timestamps",
    }
)
_HISTORY_TIME_KEYS = frozenset(
    {
        "history_robot_flows",
        "history_robot_exists",
        "history_robot_codec_exists",
        "history_eef_poses",
        "history_eef_open",
        "history_eef_exists",
        "history_valid_mask",
        "history_frame_indices",
    }
)
_ROBOT_TOKEN_KEYS = frozenset(
    {
        "robot_flows",
        "robot_exists",
        "robot_codec_exists",
        "history_robot_flows",
        "history_robot_exists",
        "history_robot_codec_exists",
    }
)
_METADATA_KEYS = frozenset(
    {
        "__key__",
        "__domain__",
        "__dataset__",
        "__temporal_spec__",
        "language_instruction",
        "task",
        "robotwin_task",
        "libero_task",
        "vlabench_task",
        "robot_type",
        "eef_pose_convention",
        "scene_flow_source",
        "robotwin_coordinate_frame",
        "vlabench_coordinate_frame",
        "vlabench_action_source",
        "vlabench_camera_layout",
        "vlabench_vlm_camera",
        "robotwin_instruction_path",
        "episode_path",
        "video_path",
    }
)
_REQUIRED_SAMPLE_KEYS = frozenset(
    {
        "scene_flows",
        "scene_supervised_mask",
        "robot_flows",
        "robot_exists",
        "history_robot_flows",
        "history_robot_exists",
        "eef_poses",
        "eef_open",
        "eef_exists",
        "history_eef_poses",
        "history_eef_open",
        "history_eef_exists",
        "eef_pose_convention",
        "__domain__",
        "__temporal_spec__",
    }
)


def _pad_time_points(value: torch.Tensor, max_points: int) -> torch.Tensor:
    output = value.new_zeros((value.shape[0], max_points, *value.shape[2:]))
    output[:, : value.shape[1]] = value
    return output


def _pad_time_dim(
    value: torch.Tensor, max_t: int, *, side: str, pad_bool_false: bool = True
) -> torch.Tensor:
    """Pad sample time axis (dim 0) to ``max_t`` on the left or right."""
    cur_t = int(value.shape[0])
    if cur_t == max_t:
        return value
    if cur_t > max_t:
        raise ValueError(f"time length {cur_t} exceeds max_t={max_t}")
    pad = max_t - cur_t
    if value.dtype == torch.bool:
        fill = False if pad_bool_false else True
        output = value.new_full((max_t, *value.shape[1:]), fill)
    else:
        output = value.new_zeros((max_t, *value.shape[1:]))
    if side == "right":
        output[:cur_t] = value
    elif side == "left":
        output[pad:] = value
    else:
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    return output


def _pad_robot_tokens(value: torch.Tensor, max_tokens: int) -> torch.Tensor:
    """Pad gripper-token axis (dim 1 on [T, Nr, ...]) to ``max_tokens`` on the right."""
    cur = int(value.shape[1])
    if cur == max_tokens:
        return value
    if cur > max_tokens:
        raise ValueError(f"robot token count {cur} exceeds max_tokens={max_tokens}")
    output = value.new_zeros((value.shape[0], max_tokens, *value.shape[2:]))
    output[:, :cur] = value
    return output


def _resize_rgb_depth_intrinsic(
    rgb: torch.Tensor, depth: torch.Tensor, intrinsic: torch.Tensor, image_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resize camera maps to ``image_size`` and scale intrinsics."""
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f"rgb must be [H,W,3], got {tuple(rgb.shape)}")
    if depth.ndim != 2:
        raise ValueError(f"depth must be [H,W], got {tuple(depth.shape)}")
    h, w = (int(rgb.shape[0]), int(rgb.shape[1]))
    if h == image_size and w == image_size:
        return (rgb, depth, intrinsic)
    rgb_f = rgb.permute(2, 0, 1).unsqueeze(0).float()
    rgb_r = F.interpolate(
        rgb_f, size=(image_size, image_size), mode="bilinear", align_corners=False
    )
    rgb_out = rgb_r.squeeze(0).permute(1, 2, 0).to(dtype=rgb.dtype).contiguous()
    if rgb.dtype == torch.uint8:
        rgb_out = rgb_out.round().clamp(0, 255).to(torch.uint8)
    depth_r = (
        F.interpolate(
            depth.unsqueeze(0).unsqueeze(0).float(), size=(image_size, image_size), mode="nearest"
        )
        .squeeze(0)
        .squeeze(0)
        .to(dtype=depth.dtype)
    )
    scale_x = float(image_size) / float(w)
    scale_y = float(image_size) / float(h)
    k = intrinsic.to(dtype=torch.float32).clone()
    k[0, 0] *= scale_x
    k[1, 1] *= scale_y
    k[0, 2] *= scale_x
    k[1, 2] *= scale_y
    return (rgb_out, depth_r, k.to(dtype=intrinsic.dtype))


def custom_collate_fn(batch: list[dict], args=None) -> dict:
    """Collate episode samples; pad time (mixed horizons) and scene points.

    - History tensors: left-pad; padded steps have ``*_exists`` / valid masks False.
    - Future / scene / gripper tensors: right-pad; padded steps masked False.
    - Camera RGB/depth are resized to ``action_flow_vlm_image_size`` (default 224)
      with matching intrinsic scaling so mixed native resolutions can stack.
    """
    if not batch:
        raise ValueError("cannot collate an empty batch")
    for index, sample in enumerate(batch):
        missing = _REQUIRED_SAMPLE_KEYS - set(sample)
        if missing:
            raise KeyError(f"sample {index} is missing required keys: {sorted(missing)}")
        for camera_index in range(3):
            prefix = f"cam{camera_index}"
            camera_keys = {
                f"{prefix}_initial_rgb",
                f"{prefix}_initial_depth",
                f"{prefix}_intrinsic",
                f"{prefix}_extrinsic",
            }
            camera_missing = camera_keys - set(sample)
            if camera_missing:
                raise KeyError(
                    f"sample {index} is missing {prefix} payload: {sorted(camera_missing)}"
                )
    eef_conventions = {str(sample["eef_pose_convention"]) for sample in batch}
    if len(eef_conventions) != 1:
        raise ValueError(
            f"each batch must use one EEF pose convention; got {sorted(eef_conventions)}"
        )
    image_size = 224
    if args is not None:
        image_size = int(getattr(args, "action_flow_vlm_image_size", 224) or 224)
    if image_size <= 0:
        raise ValueError(f"action_flow_vlm_image_size must be positive, got {image_size}")
    for sample in batch:
        for camera_index in range(3):
            prefix = f"cam{camera_index}"
            rgb, depth, intrinsic = _resize_rgb_depth_intrinsic(
                torch.as_tensor(sample[f"{prefix}_initial_rgb"]),
                torch.as_tensor(sample[f"{prefix}_initial_depth"]),
                torch.as_tensor(sample[f"{prefix}_intrinsic"]),
                image_size,
            )
            sample[f"{prefix}_initial_rgb"] = rgb
            sample[f"{prefix}_initial_depth"] = depth
            sample[f"{prefix}_intrinsic"] = intrinsic
            sample[f"{prefix}_extrinsic"] = torch.as_tensor(sample[f"{prefix}_extrinsic"])
    time_lengths = []
    for sample in batch:
        temporal = sample["__temporal_spec__"]
        if not isinstance(temporal, dict):
            raise KeyError("each sample must carry __temporal_spec__")
        horizon = int(temporal["prediction_horizon"])
        expected_t = horizon + 1
        t_robot = int(sample["robot_flows"].shape[0])
        t_hist = int(sample["history_robot_flows"].shape[0])
        if t_robot != expected_t or t_hist != expected_t:
            raise ValueError(
                f"sample {sample.get('__key__')!r} T mismatch: robot={t_robot}, history={t_hist}, expected H+1={expected_t}"
            )
        time_lengths.append(expected_t)
    max_t = max(time_lengths)
    max_scene_points = max((int(sample["scene_flows"].shape[1]) for sample in batch))
    max_robot_tokens = max((int(sample["robot_flows"].shape[1]) for sample in batch))
    collated: dict = {}
    keys = set.intersection(*(set(sample) for sample in batch))
    for key in sorted(keys):
        values = [sample[key] for sample in batch]
        if key in _METADATA_KEYS:
            collated[key] = values
            continue
        if not torch.is_tensor(values[0]):
            try:
                tensor_values = [torch.as_tensor(value) for value in values]
            except (TypeError, ValueError):
                collated[key] = values
                continue
        else:
            tensor_values = list(values)
        if key in _FUTURE_TIME_KEYS or key in _HISTORY_TIME_KEYS:
            side = "left" if key in _HISTORY_TIME_KEYS else "right"
            padded = [_pad_time_dim(value, max_t, side=side) for value in tensor_values]
            if key in _ROBOT_TOKEN_KEYS:
                padded = [_pad_robot_tokens(value, max_robot_tokens) for value in padded]
            if key in _SCENE_TIME_POINT_KEYS:
                padded = [_pad_time_points(value, max_scene_points) for value in padded]
            collated[key] = torch.stack(padded, dim=0)
            continue
        if key in _ROBOT_TOKEN_KEYS:
            padded = [_pad_robot_tokens(value, max_robot_tokens) for value in tensor_values]
            collated[key] = torch.stack(padded, dim=0)
            continue
        try:
            collated[key] = torch.stack(tensor_values, dim=0)
        except RuntimeError as exc:
            raise RuntimeError(
                f"failed to stack key {key!r} with shapes {[tuple(v.shape) for v in tensor_values]}"
            ) from exc
    B = len(batch)
    scene_exists = torch.zeros(B, max_t, max_scene_points, dtype=torch.bool)
    for batch_index, sample in enumerate(batch):
        t = time_lengths[batch_index]
        n = int(sample["scene_flows"].shape[1])
        scene_exists[batch_index, :t, :n] = True
    collated["scene_exists"] = scene_exists
    if "robot_exists" not in collated:
        robot_flows = collated["robot_flows"]
        collated["robot_exists"] = torch.ones(robot_flows.shape[:3], dtype=torch.bool)
    for camera_index in range(3):
        prefix = f"cam{camera_index}"
        required = (
            f"{prefix}_initial_rgb",
            f"{prefix}_initial_depth",
            f"{prefix}_intrinsic",
            f"{prefix}_extrinsic",
        )
        if not all((key in collated for key in required)):
            raise KeyError(f"batch is missing required {prefix} camera payload")
        exists_key = f"{prefix}_exists"
        if exists_key not in collated:
            collated[exists_key] = torch.ones(B, dtype=torch.bool)
        elif not isinstance(collated[exists_key], torch.Tensor):
            collated[exists_key] = torch.as_tensor(collated[exists_key], dtype=torch.bool)
        else:
            collated[exists_key] = collated[exists_key].bool().reshape(B)
    gripper_fps = []
    gripper_horizon = []
    scene_fps = []
    scene_horizon = []
    for sample in batch:
        temporal = sample["__temporal_spec__"]
        gripper_fps.append(float(temporal["gripper_flow_fps"]))
        gripper_horizon.append(int(temporal["prediction_horizon"]))
        scene_fps.append(float(temporal["scene_flow_fps"]))
        scene_horizon.append(int(temporal["scene_flow_horizon"]))
    collated["gripper_flow_fps"] = torch.tensor(gripper_fps, dtype=torch.float32)
    collated["gripper_flow_horizon"] = torch.tensor(gripper_horizon, dtype=torch.long)
    collated["eef_flow_fps"] = collated["gripper_flow_fps"].clone()
    collated["eef_flow_horizon"] = collated["gripper_flow_horizon"].clone()
    collated["scene_flow_fps"] = torch.tensor(scene_fps, dtype=torch.float32)
    collated["scene_flow_horizon"] = torch.tensor(scene_horizon, dtype=torch.long)
    for key in ("robot_exists", "eef_exists", "future_valid_mask"):
        if key in collated and collated[key].dtype == torch.bool:
            for b, t in enumerate(time_lengths):
                collated[key][b, t:] = False
    for key in ("history_robot_exists", "history_eef_exists", "history_valid_mask"):
        if key in collated and collated[key].dtype == torch.bool:
            for b, t in enumerate(time_lengths):
                pad = max_t - t
                if pad > 0:
                    collated[key][b, :pad] = False
    for b, sample in enumerate(batch):
        n_robot = int(sample["robot_flows"].shape[1])
        if n_robot < max_robot_tokens:
            if "robot_exists" in collated:
                collated["robot_exists"][b, :, n_robot:] = False
            if "history_robot_exists" in collated:
                collated["history_robot_exists"][b, :, n_robot:] = False
    return collated


__all__ = ["custom_collate_fn"]
