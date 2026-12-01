"""Episode-native VLABench simulation reader for the UNITAS trajectory contract."""

from __future__ import annotations

import random
import warnings
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from torch.utils.data import Dataset

from unitas.inference.robots.frames import EEF_POSE_CONVENTION
from unitas.inference.robots.vlabench import (
    build_vlabench_robot_flows,
    measured_vlabench_hand_poses,
)
from unitas.training.data.geometry import vlabench_action_tcp_matrices
from unitas.training.data.hdf5_utils import (
    EpisodeVideoCache,
    backproject_depth,
    depth_normals,
    pose_matrices_to_xyzw,
    safe_flow_mask,
    take_h5_frames,
)
from unitas.training.data.pipeline import (
    apply_common_pipeline,
    empty_scene_trajectory,
    select_and_convert,
)
from unitas.training.data.storage import (
    EpisodeObjectStore,
    is_portable_episode_manifest,
    load_portable_episode_manifest,
)
from unitas.training.data.transforms import scene_sample_indices

VLABENCH_FORMAT = "vlabench_episode_v1"
VLABENCH_EXTERNAL_CAMERAS = ("front_camera", "left_camera", "right_camera")
VLABENCH_WRIST_CAMERA = "wrist_camera"
VLABENCH_CAMERA_NAMES = (*VLABENCH_EXTERNAL_CAMERAS, VLABENCH_WRIST_CAMERA)


def vlabench_camera_layout() -> tuple[tuple[str, str], ...]:
    """Use front/right/wrist views throughout each episode."""
    ordered = ("front_camera", "right_camera", VLABENCH_WRIST_CAMERA)
    return tuple(((f"cam{index}", source) for index, source in enumerate(ordered)))


final_keys = {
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
    "__key__",
    "__domain__",
    "language_instruction",
    "task",
    "vlabench_task",
    "robot_type",
    "eef_pose_convention",
    "vlabench_coordinate_frame",
    "vlabench_action_source",
    "vlabench_camera_layout",
    "vlabench_vlm_camera",
    "scene_flow_source",
    "episode_path",
    "clip_start",
    "clip_frame_indices",
    "history_frame_indices",
    "future_valid_mask",
    "history_valid_mask",
}
for camera_index in range(3):
    prefix = f"cam{camera_index}"
    final_keys.update(
        {
            f"{prefix}_initial_rgb": "[480,480,3] uint8; anchor RGB",
            f"{prefix}_initial_depth": "[480,480] float32; anchor depth in metres",
            f"{prefix}_intrinsic": "[3,3] float32; OpenCV pinhole intrinsic",
            f"{prefix}_extrinsic": "[4,4] float32; robot-base to OpenCV camera",
            f"{prefix}_exists": "bool; camera slot availability",
        }
    )


@dataclass(frozen=True)
class VLABenchEpisodeRecord:
    path: str
    task: str
    episode_id: int
    num_frames: int
    legacy_action_frame: bool

    @property
    def num_clips(self) -> int:
        return self.num_frames


def _decode_text(value) -> str:
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        return value.decode("utf-8")
    return str(value)


def _scan_vlabench_episodes(root: Path) -> list[VLABenchEpisodeRecord]:
    paths = [root] if root.is_file() else sorted(root.glob("*/*.hdf5"))
    records: list[VLABenchEpisodeRecord] = []
    required = (
        "trajectory",
        "instruction",
        "frames/joint_names",
        "frames/joint_positions",
        "frames/left_ee_pose_robot_base",
        "frames/left_tcp_pose_robot_base",
        "frames/left_gripper_control",
        "frames/left_gripper_state",
        "scene/part_pose_robot_base",
        "scene/part_is_robot",
        "scene/robot_base_to_world",
    )
    for path in paths:
        try:
            handle = h5py.File(path, "r")
        except OSError as error:
            warnings.warn(f"Skipping unreadable VLABench episode {path}: {error}")
            continue
        with handle:
            if str(handle.attrs.get("format", "")) != VLABENCH_FORMAT:
                continue
            if int(handle.attrs.get("schema_version", 0)) != 1:
                continue
            if not bool(handle.attrs.get("episode_complete", False)):
                continue
            if not all((key in handle for key in required)):
                continue
            if not all(
                (
                    name in handle.get("cameras", {})
                    and all(
                        (
                            key in handle[f"cameras/{name}"]
                            for key in (
                                "rgb",
                                "depth",
                                "part_mask",
                                "intrinsic",
                                "camera_to_robot_base",
                            )
                        )
                    )
                    for name in VLABENCH_CAMERA_NAMES
                )
            ):
                continue
            num_frames = int(handle.attrs.get("num_frames", handle["trajectory"].shape[0]))
            if num_frames <= 0 or handle["trajectory"].shape != (num_frames, 8):
                continue
            temporal_keys = (
                "frames/joint_positions",
                "frames/left_ee_pose_robot_base",
                "frames/left_tcp_pose_robot_base",
                "frames/left_gripper_control",
                "frames/left_gripper_state",
                "scene/part_pose_robot_base",
            )
            if any((handle[key].shape[0] != num_frames for key in temporal_keys)):
                continue
            task = str(handle.attrs.get("task", path.parent.name))
            episode_id = int(path.stem.rsplit("_", 1)[-1])
            legacy_action_frame = bool(handle.attrs.get("conversion_complete", False)) and (
                not bool(handle.attrs.get("generation_complete", False))
            )
        records.append(
            VLABenchEpisodeRecord(str(path), task, episode_id, num_frames, legacy_action_frame)
        )
    if not records:
        raise FileNotFoundError(f"No complete {VLABENCH_FORMAT} episodes found below {root}")
    return records


def discover_vlabench_episodes(root: str | Path) -> list[VLABenchEpisodeRecord]:
    if is_portable_episode_manifest(root):
        _, values = load_portable_episode_manifest(
            root, dataset_names={"vlabench", "vlabench_episode_v1"}
        )
        try:
            return [VLABenchEpisodeRecord(**value) for value in values]
        except TypeError as error:
            raise ValueError(
                "VLABench manifests must provide path, task, episode_id, num_frames and legacy_action_frame per record"
            ) from error
    root = Path(root)
    [root] if root.is_file() else [root, *[path for path in root.iterdir() if path.is_dir()]]
    return _scan_vlabench_episodes(root)


def _decode_camera(
    handle: h5py.File,
    camera_name: str,
    start: int,
    part_poses: np.ndarray,
    part_is_robot: np.ndarray,
    *,
    build_scene: bool,
    load_cameras: bool,
    video_cache: EpisodeVideoCache,
    grid_size: float,
    max_scene_points: int,
    scene_drop_rate: float,
    mode: str,
    deterministic: bool,
    seed: int,
    sample_key: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    source = handle[f"cameras/{camera_name}"]
    intrinsic = np.asarray(source["intrinsic"], dtype=np.float32)
    camera_to_base = np.asarray(source["camera_to_robot_base"][start], dtype=np.float32)
    need_video = bool(build_scene or load_cameras)
    if need_video:
        rgb = np.asarray(
            video_cache.decode(f"{camera_name}/rgb", source["rgb"], "rgb24")[start], dtype=np.uint8
        )
        depth_mm = np.asarray(
            video_cache.decode(f"{camera_name}/depth", source["depth"], "gray16le")[start],
            dtype=np.float32,
        )
    else:
        rgb = np.zeros((1, 1, 3), dtype=np.uint8)
        depth_mm = np.zeros((1, 1), dtype=np.float32)
    camera = {
        "initial_rgb": rgb if load_cameras else np.zeros((1, 1, 3), dtype=np.uint8),
        "initial_depth": depth_mm * 0.001 if load_cameras else np.zeros((1, 1), dtype=np.float32),
        "intrinsic": intrinsic,
        "extrinsic": np.linalg.inv(camera_to_base).astype(np.float32),
    }
    if not build_scene:
        return (camera, None)
    part_mask = np.asarray(source["part_mask"][start], dtype=np.uint16)
    points_grid = backproject_depth(depth_mm, intrinsic, camera_to_base)
    safe = safe_flow_mask(part_mask, depth_mm)
    part_indices_all = part_mask.reshape(-1).astype(np.int64) - 1
    in_range = (part_indices_all >= 0) & (part_indices_all < len(part_is_robot))
    non_robot = np.zeros_like(in_range)
    non_robot[in_range] = ~part_is_robot[part_indices_all[in_range]]
    valid = (
        safe.reshape(-1)
        & in_range
        & non_robot
        & np.isfinite(points_grid.reshape(-1, 3)).all(axis=1)
    )
    valid_indices = np.flatnonzero(valid)
    if valid_indices.size == 0:
        raise ValueError(f"{camera_name} frame {start} has no valid scene pixels")
    points0_all = points_grid.reshape(-1, 3)[valid_indices]
    selected = scene_sample_indices(
        points0_all,
        grid_size=grid_size,
        mode=mode,
        max_scene_points=max_scene_points,
        scene_drop_rate=scene_drop_rate,
        deterministic=deterministic,
        seed=seed,
        sample_key=sample_key,
    )
    valid_indices = valid_indices[selected]
    points0 = points_grid.reshape(-1, 3)[valid_indices]
    colors0 = rgb.reshape(-1, 3)[valid_indices]
    normals0 = depth_normals(points_grid, safe).reshape(-1, 3)[valid_indices]
    part_indices = part_indices_all[valid_indices]
    pose0 = part_poses[0, part_indices]
    rotation0_inv = np.transpose(pose0[:, :3, :3], (0, 2, 1))
    local_points = np.einsum("nij,nj->ni", rotation0_inv, points0 - pose0[:, :3, 3]).astype(
        np.float32
    )
    local_normals = np.einsum("nij,nj->ni", rotation0_inv, normals0).astype(np.float32)
    poses = part_poses[:, part_indices]
    flows = (
        np.einsum("tnij,nj->tni", poses[:, :, :3, :3], local_points) + poses[:, :, :3, 3]
    ).astype(np.float32)
    normals = np.einsum("tnij,nj->tni", poses[:, :, :3, :3], local_normals).astype(np.float32)
    colors = np.broadcast_to(colors0[None], (len(part_poses), *colors0.shape)).copy()
    exists = np.ones(flows.shape[:2], dtype=np.bool_)
    return (
        camera,
        {
            "flows": flows,
            "colors": colors,
            "normals": normals,
            "visibility": exists,
            "depth_valid_mask": exists.copy(),
        },
    )


class VLABenchEpisodeDataset(Dataset):
    """Read VLABench v1 episodes using contiguous 10 Hz frame indices."""

    def __init__(
        self,
        root: str | Path,
        *,
        horizon: int,
        mode: str,
        seed: int,
        grid_size: float,
        max_scene_points: int,
        num_gripper_tokens_per_arm: int = 20,
        scene_drop_rate: float = 0.0,
        deterministic_train: bool = False,
        enable_scene_flow: bool = True,
        load_cameras: bool = True,
        center: bool = False,
    ) -> None:
        if horizon <= 0 or mode not in {"train", "test"}:
            raise ValueError(f"invalid horizon/mode: {horizon}/{mode}")
        self.root = str(root)
        self.horizon = int(horizon)
        self.mode = mode
        self.seed = int(seed)
        self.grid_size = float(grid_size)
        self.max_scene_points = int(max_scene_points)
        self.scene_drop_rate = float(scene_drop_rate)
        self.num_gripper_tokens = int(num_gripper_tokens_per_arm)
        self.deterministic_train = bool(deterministic_train)
        self.enable_scene_flow = bool(enable_scene_flow)
        self.load_cameras = bool(load_cameras)
        self.center = bool(center)
        self.records = discover_vlabench_episodes(root)
        self.video_cache = EpisodeVideoCache()
        self.episode_store = EpisodeObjectStore()

    def __len__(self) -> int:
        return len(self.records)

    def clip_count(self, index: int) -> int:
        return self.records[index].num_clips

    def load_clip_at(self, index: int, start: int) -> dict:
        record = self.records[index]
        if not 0 <= start < record.num_frames:
            raise IndexError(f"invalid clip start {start} for {record.path}")
        return self.load_clip(record, start)

    def choose_clip(
        self, index: int, sample_seed: int | None = None
    ) -> tuple[VLABenchEpisodeRecord, int]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        record = self.records[index]
        if sample_seed is not None:
            rng = random.Random(int(sample_seed))
        elif self.mode == "train":
            rng = random
        else:
            rng = random.Random(f"{self.seed}:{record.path}")
        return (record, rng.randrange(record.num_frames))

    def __getitem__(self, index: int) -> dict:
        return self.load_clip(*self.choose_clip(index))

    def sample_with_seed(self, index: int, sample_seed: int) -> dict:
        return self.load_clip(*self.choose_clip(index, sample_seed))

    def _build_robot_targets(self, sample: dict) -> dict:
        future = build_vlabench_robot_flows(sample, self.num_gripper_tokens)
        history_sample = dict(sample)
        history_sample["joint_positions"] = sample["history_joint_positions"]
        history_sample["gripper_root_pose"] = sample["history_gripper_root_pose"]
        history_flows = build_vlabench_robot_flows(history_sample, self.num_gripper_tokens)[
            "robot_flows"
        ]
        future_valid = np.asarray(sample["future_valid_mask"], dtype=np.bool_)
        history_valid = np.asarray(sample["history_valid_mask"], dtype=np.bool_)
        future["robot_exists"] = np.broadcast_to(
            future_valid[:, None], future["robot_flows"].shape[:2]
        ).copy()
        future["history_robot_flows"] = history_flows
        future["history_robot_exists"] = np.broadcast_to(
            history_valid[:, None], history_flows.shape[:2]
        ).copy()
        return future

    def load_clip(self, record: VLABenchEpisodeRecord, start: int) -> dict:
        self.video_cache.begin(record.path)
        future_raw = np.arange(start, start + self.horizon + 1, dtype=np.int64)
        history_raw = np.arange(start - self.horizon, start + 1, dtype=np.int64)
        future_valid = future_raw < record.num_frames
        history_valid = history_raw >= 0
        future_indices = np.clip(future_raw, 0, record.num_frames - 1)
        history_indices = np.clip(history_raw, 0, record.num_frames - 1)
        target_raw = np.arange(start, start + self.horizon, dtype=np.int64)
        target_valid = target_raw < record.num_frames
        target_indices = np.clip(target_raw, 0, record.num_frames - 1)
        sample_key = f"{record.task}/episode_{record.episode_id}:clip{start:06d}"
        with self.episode_store.hdf5(record.path) as handle:
            frames = handle["frames"]
            joint_names = tuple((_decode_text(v) for v in frames["joint_names"][:]))
            future_joints = take_h5_frames(frames["joint_positions"], future_indices).astype(
                np.float32
            )
            history_joints = take_h5_frames(frames["joint_positions"], history_indices).astype(
                np.float32
            )
            future_ee_matrices = take_h5_frames(
                frames["left_ee_pose_robot_base"], future_indices
            ).astype(np.float32)
            history_ee_matrices = take_h5_frames(
                frames["left_ee_pose_robot_base"], history_indices
            ).astype(np.float32)
            future_tcp = pose_matrices_to_xyzw(
                take_h5_frames(frames["left_tcp_pose_robot_base"], future_indices).astype(
                    np.float32
                )
            )
            history_tcp = pose_matrices_to_xyzw(
                take_h5_frames(frames["left_tcp_pose_robot_base"], history_indices).astype(
                    np.float32
                )
            )
            future_open = np.clip(
                take_h5_frames(frames["left_gripper_state"], future_indices).astype(np.float32)
                / 0.04,
                0.0,
                1.0,
            )
            history_open = np.clip(
                take_h5_frames(frames["left_gripper_state"], history_indices).astype(np.float32)
                / 0.04,
                0.0,
                1.0,
            )
            target_open = np.clip(
                take_h5_frames(frames["left_gripper_control"], target_indices).astype(np.float32)
                / 0.04,
                0.0,
                1.0,
            )
            robot_base_to_world = np.asarray(handle["scene/robot_base_to_world"], dtype=np.float32)
            ee_to_tcp = np.asarray(handle.attrs["ee_to_closed_fingertip"], dtype=np.float32)
            target_tcp_matrices = vlabench_action_tcp_matrices(
                take_h5_frames(handle["trajectory"], target_indices),
                robot_base_to_world,
                ee_to_tcp,
                legacy_conversion=record.legacy_action_frame,
            )
            target_tcp = pose_matrices_to_xyzw(target_tcp_matrices)
            if self.enable_scene_flow:
                part_poses = take_h5_frames(
                    handle["scene/part_pose_robot_base"], future_indices
                ).astype(np.float32)
                part_is_robot = np.asarray(handle["scene/part_is_robot"], dtype=np.bool_)
            else:
                part_poses = np.empty((0, 0, 4, 4), dtype=np.float32)
                part_is_robot = np.empty((0,), dtype=np.bool_)
            camera_layout = vlabench_camera_layout()
            cameras: dict[str, dict[str, np.ndarray]] = {}
            scene = None
            for model_name, source_name in camera_layout:
                cameras[model_name], payload = _decode_camera(
                    handle,
                    source_name,
                    start,
                    part_poses,
                    part_is_robot,
                    build_scene=self.enable_scene_flow and model_name == "cam0",
                    load_cameras=self.load_cameras,
                    video_cache=self.video_cache,
                    grid_size=self.grid_size,
                    max_scene_points=self.max_scene_points,
                    scene_drop_rate=self.scene_drop_rate,
                    mode=self.mode,
                    deterministic=self.mode != "train" or self.deterministic_train,
                    seed=self.seed,
                    sample_key=sample_key,
                )
                if payload is not None:
                    scene = payload
            instruction_value = np.asarray(handle["instruction"])[0]
            instruction = _decode_text(instruction_value).strip()
        scene_fields = (
            {
                "scene_flows": scene["flows"],
                "scene_colors": scene["colors"],
                "scene_normals": scene["normals"],
                "scene_visibility": scene["visibility"],
                "scene_depth_valid_mask": scene["depth_valid_mask"],
            }
            if scene is not None
            else empty_scene_trajectory(self.horizon + 1)
        )
        sample = {
            **scene_fields,
            "joint_positions": future_joints,
            "history_joint_positions": history_joints,
            "joint_names": joint_names,
            "gripper_root_pose": measured_vlabench_hand_poses(future_ee_matrices),
            "history_gripper_root_pose": measured_vlabench_hand_poses(history_ee_matrices),
            "right_gripper_open": future_open[:, None],
            "history_right_gripper_open": history_open[:, None],
            "future_valid_mask": future_valid,
            "history_valid_mask": history_valid,
            "coordinate_frame": "robot_base_at_episode_frame_0",
        }
        sample.update(self._build_robot_targets(sample))
        timesteps = self.horizon + 1
        identity = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
        eef_poses = np.broadcast_to(identity, (timesteps, 2, 7)).copy()
        history_eef_poses = eef_poses.copy()
        eef_poses[0, 1] = future_tcp[0]
        eef_poses[1:, 1] = target_tcp
        history_eef_poses[:, 1] = history_tcp
        eef_open = np.zeros((timesteps, 2, 1), dtype=np.float32)
        history_eef_open = np.zeros_like(eef_open)
        eef_open[0, 1, 0] = future_open[0]
        eef_open[1:, 1, 0] = target_open
        history_eef_open[:, 1, 0] = history_open
        eef_exists = np.zeros((timesteps, 2), dtype=np.bool_)
        history_eef_exists = np.zeros_like(eef_exists)
        eef_exists[0, 1] = future_valid[0]
        eef_exists[1:, 1] = target_valid
        history_eef_exists[:, 1] = history_valid
        sample.update(
            {
                "eef_poses": eef_poses,
                "eef_open": eef_open,
                "eef_exists": eef_exists,
                "history_eef_poses": history_eef_poses,
                "history_eef_open": history_eef_open,
                "history_eef_exists": history_eef_exists,
                "language_instruction": instruction or record.task.replace("_", " "),
                "task": instruction or record.task.replace("_", " "),
                "vlabench_task": record.task,
                "robot_type": "franka_panda",
                "eef_pose_convention": EEF_POSE_CONVENTION,
                "vlabench_coordinate_frame": "robot_base_at_episode_frame_0",
                "vlabench_action_source": "trajectory[t]_legacy_world_axes_to_robot_base_tcp"
                if record.legacy_action_frame
                else "trajectory[t]_robot_base_ee_to_tcp",
                "vlabench_camera_layout": tuple((source_name for _, source_name in camera_layout)),
                "vlabench_vlm_camera": camera_layout[0][1],
                "scene_flow_source": f"{camera_layout[0][1]}_rgbd_part_mask_and_rigid_part_pose"
                if self.enable_scene_flow
                else "disabled",
                "__key__": sample_key,
                "__domain__": "vlabench",
                "episode_path": record.path,
                "clip_start": np.int64(start),
                "clip_frame_indices": future_indices,
                "history_frame_indices": history_indices,
            }
        )
        for model_name, payload in cameras.items():
            for suffix, value in payload.items():
                sample[f"{model_name}_{suffix}"] = value
            sample[f"{model_name}_exists"] = True
        sample = apply_common_pipeline(
            sample,
            mode=self.mode,
            horizon=self.horizon,
            grid_size=self.grid_size,
            center=self.center,
        )
        return select_and_convert(sample, final_keys)


__all__ = [
    "discover_vlabench_episodes",
    "vlabench_camera_layout",
    "VLABenchEpisodeDataset",
    "VLABenchEpisodeRecord",
]
