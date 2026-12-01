"""Episode-native RoboTwin simulation dataset."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from unitas.inference.robots.frames import (
    EEF_POSE_CONVENTION,
    canonicalize_robotwin_tcp_trajectories,
)
from unitas.inference.robots.robotwin import _stable_int_hash
from unitas.training.data.geometry import (
    build_robotwin_robot_flows,
    build_robotwin_sampler_registry,
    normalize_robotwin_robot_type,
    robotwin_model_from_source,
    transform_robotwin_coordinate_frame,
)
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

HDF5_FORMAT = "robotwin_episode_v1"
CAMERA_LAYOUT = (("cam0", "head_camera"), ("cam1", "left_camera"), ("cam2", "right_camera"))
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
    "robotwin_task",
    "robot_type",
    "eef_pose_convention",
    "robotwin_coordinate_frame",
    "robotwin_instruction_path",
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
            f"{prefix}_initial_rgb": "[Himg,Wimg,3] uint8; anchor RGB",
            f"{prefix}_initial_depth": "[Himg,Wimg] float32; anchor depth in metres",
            f"{prefix}_intrinsic": "[3,3] float32; pinhole intrinsic",
            f"{prefix}_extrinsic": "[4,4] float32; model frame to camera",
            f"{prefix}_exists": "bool; camera slot availability",
        }
    )


@dataclass(frozen=True)
class EpisodeRecord:
    path: str
    task: str
    episode_id: int
    num_frames: int
    robot_type: str
    first_start: int
    last_start: int

    @property
    def num_clips(self) -> int:
        return max(0, self.last_start - self.first_start + 1)


def _scan_robotwin_episodes(root: Path) -> list[EpisodeRecord]:
    if root.is_file():
        paths = [root]
    else:
        paths = set(root.glob("episode*.hdf5"))
        variants = ("clean", "randomized", "*_episode_head_wrist_clean", "*_episode_head_wrist_random")
        for variant in variants:
            paths.update(root.glob(f"{variant}/data/episode*.hdf5"))
            paths.update(root.glob(f"*/{variant}/data/episode*.hdf5"))
        paths = sorted(paths or root.glob("**/data/episode*.hdf5"))
    records: list[EpisodeRecord] = []
    for path in paths:
        with h5py.File(path, "r") as handle:
            if str(handle.attrs.get("format", "")) != HDF5_FORMAT:
                continue
            if not bool(handle.attrs.get("episode_complete", False)):
                continue
            required = (
                "frames/joint_positions",
                "frames/joint_names",
                "frames/left_gripper_control",
                "frames/right_gripper_control",
                "frames/left_tcp_pose_robot_base",
                "frames/right_tcp_pose_robot_base",
                "scene/part_pose_robot_base",
            )
            camera_names = ("head_camera", "left_camera", "right_camera")
            has_cameras = all(
                (
                    f"cameras/{camera_name}/depth_avi_bytes" in handle
                    and any(
                        (
                            f"cameras/{camera_name}/{rgb_field}" in handle
                            for rgb_field in ("rgb_jpeg_bytes", "rgb_mp4_bytes")
                        )
                    )
                    for camera_name in camera_names
                )
            )
            if not has_cameras or not all((key in handle for key in required)):
                continue
            num_frames = int(
                handle.attrs.get("num_frames", handle["frames/joint_positions"].shape[0])
            )
            if num_frames <= 0:
                continue
            first_start = 0
            last_start = num_frames - 1
            task = str(handle.attrs.get("task", path.parents[2].name))
            robot_type = normalize_robotwin_robot_type(str(handle.attrs.get("embodiment", "aloha")))
            episode_id = int(
                handle.attrs.get("episode_index", path.stem.removeprefix("episode") or 0)
            )
        records.append(
            EpisodeRecord(
                path=str(path),
                task=task,
                episode_id=episode_id,
                num_frames=num_frames,
                robot_type=robot_type,
                first_start=first_start,
                last_start=last_start,
            )
        )
    if not records:
        raise FileNotFoundError(f"No complete {HDF5_FORMAT} episodes found below {root}")
    return records


def discover_episodes(root: str | Path, horizon: int) -> list[EpisodeRecord]:
    del horizon
    if is_portable_episode_manifest(root):
        _, values = load_portable_episode_manifest(
            root, dataset_names={"robotwin", "robotwin_clean_random"}
        )
        try:
            return [EpisodeRecord(**value) for value in values]
        except TypeError as error:
            raise ValueError(
                "RoboTwin manifests must provide path, task, episode_id, num_frames, robot_type, first_start and last_start per record"
            ) from error
    root = Path(root)
    return _scan_robotwin_episodes(root)


def _decode_rgb_jpeg_frame(
    source: h5py.Group, frame_index: int, *, episode_path: str, camera_name: str
) -> np.ndarray:
    """Decode one packed RoboTwin JPEG while preserving its stored channel order."""
    encoded_frames = source["rgb_jpeg_bytes"]
    if "rgb_jpeg_offsets" in source:
        offsets = source["rgb_jpeg_offsets"]
        if frame_index < 0 or frame_index + 1 >= len(offsets):
            raise IndexError(
                f"JPEG frame {frame_index} is outside {camera_name} offsets in {episode_path}"
            )
        start = int(offsets[frame_index])
        stop = int(offsets[frame_index + 1])
        if start < 0 or stop <= start or stop > len(encoded_frames):
            raise ValueError(
                f"Invalid JPEG byte range [{start}, {stop}) for frame {frame_index} in {episode_path}:{camera_name}"
            )
        encoded = np.asarray(encoded_frames[start:stop], dtype=np.uint8)
    else:
        encoded = np.frombuffer(bytes(encoded_frames[frame_index]).rstrip(b"\x00"), dtype=np.uint8)
    rgb = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if rgb is None:
        raise ValueError(
            f"Could not decode JPEG frame {frame_index} from {episode_path}:{camera_name}"
        )
    return np.asarray(rgb, dtype=np.uint8)


class RobotWinEpisodeDataset(Dataset):
    """Episode-native RoboTwin loader producing the UNITAS batch contract."""

    def __init__(
        self,
        root: str | Path,
        *,
        horizon: int,
        mode: str,
        seed: int,
        grid_size: float,
        max_scene_points: int,
        num_gripper_tokens_per_arm: int,
        scene_drop_rate: float = 0.0,
        deterministic_train: bool = False,
        enable_scene_flow: bool = True,
        load_cameras: bool = True,
        center: bool = False,
        robotwin_coordinate_frame: str = "source",
    ) -> None:
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        if mode not in {"train", "test"}:
            raise ValueError(f"mode must be train/test, got {mode!r}")
        self.root = str(root)
        self.horizon = int(horizon)
        self.mode = mode
        self.seed = int(seed)
        self.grid_size = float(grid_size)
        self.max_scene_points = int(max_scene_points)
        self.scene_drop_rate = float(scene_drop_rate)
        self.num_gripper_tokens_per_arm = int(num_gripper_tokens_per_arm)
        self.deterministic_train = bool(deterministic_train)
        self.enable_scene_flow = bool(enable_scene_flow)
        self.load_cameras = bool(load_cameras)
        self.center = bool(center)
        self.robotwin_coordinate_frame = str(robotwin_coordinate_frame).strip().lower()
        if self.robotwin_coordinate_frame not in {"source", "bimanual_midpoint"}:
            raise ValueError(
                f"robotwin_coordinate_frame must be 'source' or 'bimanual_midpoint', got {self.robotwin_coordinate_frame!r}"
            )
        self.records = discover_episodes(root, self.horizon)
        self.robot_sampler = build_robotwin_sampler_registry(device="cpu")
        self.video_cache = EpisodeVideoCache()
        self.episode_store = EpisodeObjectStore()
        self._instruction_cache_path: str | None = None
        self._instruction_cache: tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.records)

    def clip_count(self, index: int) -> int:
        return self.records[index].num_clips

    def load_clip_at(self, index: int, start: int) -> dict:
        record = self.records[index]
        if not record.first_start <= start <= record.last_start:
            raise IndexError(f"invalid clip start {start} for {record.path}")
        return self.load_clip(record, start)

    @staticmethod
    def _instruction_path(record: EpisodeRecord) -> str:
        config_root = Path(record.path).parent.parent
        return str(config_root / "instructions" / f"episode{record.episode_id}.json")

    def choose_clip(
        self, index: int, *, sample_seed: int | None = None
    ) -> tuple[EpisodeRecord, int]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        record = self.records[index]
        if sample_seed is not None:
            start = random.Random(int(sample_seed)).randrange(record.num_frames)
        elif self.mode == "train":
            start = int(torch.randint(record.num_frames, size=(1,)).item())
        else:
            rng = np.random.RandomState(
                _stable_int_hash(self.seed, record.path, "episode_start") % (2**32 - 1)
            )
            start = int(rng.randint(record.num_frames))
        return (record, int(start))

    def load_instruction(self, record: EpisodeRecord, sample_key: str) -> tuple[str, str]:
        path = self._instruction_path(record)
        if path != self._instruction_cache_path:
            cached = self.episode_store.resolve(path)
            try:
                with cached.open() as stream:
                    payload = json.load(stream)
            except FileNotFoundError as error:
                raise FileNotFoundError(f"missing RoboTwin instruction JSON: {path}") from error
            seen = payload.get("seen")
            if not isinstance(seen, list):
                raise ValueError(f"{path} must contain a list field named 'seen'")
            self._instruction_cache = tuple(
                (str(value).strip() for value in seen if str(value).strip())
            )
            self._instruction_cache_path = path
        instructions = self._instruction_cache
        if not instructions:
            raise ValueError(f"{path} contains no non-empty 'seen' instruction")
        if self.mode == "train":
            instruction = random.choice(instructions)
        else:
            index = _stable_int_hash(self.seed, sample_key, "instruction") % len(instructions)
            instruction = instructions[index]
        return (instruction, path)

    def decode_camera(
        self,
        handle: h5py.File,
        camera_name: str,
        start: int,
        future_indices: np.ndarray,
        part_poses: np.ndarray,
        part_is_robot: np.ndarray,
        *,
        build_scene: bool,
        model_from_source: np.ndarray,
        sample_key: str,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
        source = handle[f"cameras/{camera_name}"]
        intrinsic = np.asarray(source["intrinsic_trajectory"][start], dtype=np.float32)
        camera_to_base = np.asarray(source["camera_to_robot_base"][start], dtype=np.float32)
        extrinsic = np.linalg.inv(camera_to_base).astype(np.float32)
        need_video = bool(build_scene or self.load_cameras)
        if need_video:
            if "rgb_jpeg_bytes" in source:
                rgb = _decode_rgb_jpeg_frame(
                    source, start, episode_path=str(handle.filename), camera_name=camera_name
                )
            else:
                rgb = self.video_cache.decode(
                    f"{camera_name}/rgb", source["rgb_mp4_bytes"], "rgb24"
                )[start]
            depth_mm = self.video_cache.decode(
                f"{camera_name}/depth", source["depth_avi_bytes"], "gray16le"
            )[start]
            rgb = np.asarray(rgb, dtype=np.uint8)
            depth_mm = np.asarray(depth_mm, dtype=np.float32)
        else:
            rgb = np.zeros((1, 1, 3), dtype=np.uint8)
            depth_mm = np.zeros((1, 1), dtype=np.float32)
        camera_payload = {
            "initial_rgb": rgb if self.load_cameras else np.zeros((1, 1, 3), dtype=np.uint8),
            "initial_depth": (depth_mm * 0.001).astype(np.float32)
            if self.load_cameras
            else np.zeros((1, 1), dtype=np.float32),
            "intrinsic": intrinsic,
            "extrinsic": extrinsic,
        }
        if not build_scene:
            return (camera_payload, None)
        part_mask = np.asarray(source["part_mask"][start], dtype=np.uint16)
        points_grid = backproject_depth(depth_mm, intrinsic, camera_to_base)
        safe = safe_flow_mask(part_mask, depth_mm)
        flat_labels = part_mask.reshape(-1).astype(np.int64)
        part_indices_all = flat_labels - 1
        in_range = (part_indices_all >= 0) & (part_indices_all < part_is_robot.shape[0])
        non_robot = np.zeros_like(in_range)
        non_robot[in_range] = ~part_is_robot[part_indices_all[in_range]]
        valid = (
            safe.reshape(-1)
            & in_range
            & non_robot
            & np.isfinite(points_grid.reshape(-1, 3)).all(axis=1)
        )
        normals_grid = depth_normals(points_grid, safe)
        valid_indices = np.flatnonzero(valid)
        if valid_indices.size == 0:
            return (camera_payload, None)
        points0_all = points_grid.reshape(-1, 3)[valid_indices]
        rotation = np.asarray(model_from_source[:3, :3], dtype=np.float32)
        translation = np.asarray(model_from_source[:3, 3], dtype=np.float32)
        points0_model = (np.einsum("nj,ij->ni", points0_all, rotation) + translation).astype(
            np.float32
        )
        selected = scene_sample_indices(
            points0_model,
            grid_size=self.grid_size,
            mode=self.mode,
            max_scene_points=self.max_scene_points,
            scene_drop_rate=self.scene_drop_rate,
            deterministic=self.mode != "train" or self.deterministic_train,
            seed=self.seed,
            sample_key=sample_key,
        )
        valid_indices = valid_indices[selected]
        points0 = points_grid.reshape(-1, 3)[valid_indices]
        colors0 = rgb.reshape(-1, 3)[valid_indices]
        normals0 = normals_grid.reshape(-1, 3)[valid_indices]
        part_indices = part_indices_all[valid_indices]
        pose0 = part_poses[0, part_indices]
        local_points = np.einsum(
            "nij,nj->ni", np.transpose(pose0[:, :3, :3], (0, 2, 1)), points0 - pose0[:, :3, 3]
        ).astype(np.float32)
        local_normals = np.einsum(
            "nij,nj->ni", np.transpose(pose0[:, :3, :3], (0, 2, 1)), normals0
        ).astype(np.float32)
        poses = part_poses[:, part_indices]
        flows = (
            np.einsum("tnij,nj->tni", poses[:, :, :3, :3], local_points) + poses[:, :, :3, 3]
        ).astype(np.float32)
        normals = np.einsum("tnij,nj->tni", poses[:, :, :3, :3], local_normals).astype(np.float32)
        colors = np.broadcast_to(colors0[None], (len(future_indices), *colors0.shape)).copy()
        exists = np.ones(flows.shape[:2], dtype=np.bool_)
        scene_payload = {
            "flows": flows,
            "colors": colors,
            "normals": normals,
            "visibility": exists,
            "depth_valid_mask": exists.copy(),
        }
        return (camera_payload, scene_payload)

    def __getitem__(self, index: int) -> dict:
        record, start = self.choose_clip(index)
        return self.load_clip(record, start)

    def sample_with_seed(self, index: int, sample_seed: int) -> dict:
        """Load one episode with a sampler-controlled random clip anchor."""
        record, start = self.choose_clip(index, sample_seed=sample_seed)
        return self.load_clip(record, start)

    def load_clip(self, record: EpisodeRecord, start: int) -> dict:
        self.video_cache.begin(record.path)
        future_unclipped = np.arange(start, start + self.horizon + 1, dtype=np.int64)
        history_unclipped = np.arange(start - self.horizon, start + 1, dtype=np.int64)
        future_valid = future_unclipped < record.num_frames
        history_valid = history_unclipped >= 0
        future_indices = np.clip(future_unclipped, 0, record.num_frames - 1)
        history_indices = np.clip(history_unclipped, 0, record.num_frames - 1)
        sample_key = f"{record.task}/episode{record.episode_id}:clip{start:06d}"
        model_from_source = robotwin_model_from_source(
            record.robot_type, self.robotwin_coordinate_frame
        )
        with self.episode_store.hdf5(record.path) as handle:
            if self.enable_scene_flow:
                part_poses = np.asarray(
                    take_h5_frames(handle["scene/part_pose_robot_base"], future_indices),
                    dtype=np.float32,
                )
                part_is_robot = np.asarray(handle["scene/part_is_robot"], dtype=np.bool_)
            else:
                part_poses = np.empty((0, 0, 4, 4), dtype=np.float32)
                part_is_robot = np.empty((0,), dtype=np.bool_)
            joint_names = [
                value.decode("utf-8") if isinstance(value, (bytes, bytearray)) else str(value)
                for value in handle["frames/joint_names"][:]
            ]
            future_joints = np.asarray(
                take_h5_frames(handle["frames/joint_positions"], future_indices), dtype=np.float32
            )
            history_joints = np.asarray(
                take_h5_frames(handle["frames/joint_positions"], history_indices), dtype=np.float32
            )
            left_open = np.asarray(
                take_h5_frames(handle["frames/left_gripper_control"], future_indices),
                dtype=np.float32,
            )[:, None]
            right_open = np.asarray(
                take_h5_frames(handle["frames/right_gripper_control"], future_indices),
                dtype=np.float32,
            )[:, None]
            history_left_open = np.asarray(
                take_h5_frames(handle["frames/left_gripper_control"], history_indices),
                dtype=np.float32,
            )[:, None]
            history_right_open = np.asarray(
                take_h5_frames(handle["frames/right_gripper_control"], history_indices),
                dtype=np.float32,
            )[:, None]
            left_tcp = pose_matrices_to_xyzw(
                np.asarray(
                    take_h5_frames(handle["frames/left_tcp_pose_robot_base"], future_indices),
                    dtype=np.float32,
                )
            )
            right_tcp = pose_matrices_to_xyzw(
                np.asarray(
                    take_h5_frames(handle["frames/right_tcp_pose_robot_base"], future_indices),
                    dtype=np.float32,
                )
            )
            history_left_tcp = pose_matrices_to_xyzw(
                np.asarray(
                    take_h5_frames(handle["frames/left_tcp_pose_robot_base"], history_indices),
                    dtype=np.float32,
                )
            )
            history_right_tcp = pose_matrices_to_xyzw(
                np.asarray(
                    take_h5_frames(handle["frames/right_tcp_pose_robot_base"], history_indices),
                    dtype=np.float32,
                )
            )
            camera_payloads: dict[str, dict[str, np.ndarray]] = {}
            scene_payloads = []
            for model_name, source_name in CAMERA_LAYOUT:
                camera_payload, scene_payload = self.decode_camera(
                    handle,
                    source_name,
                    start,
                    future_indices,
                    part_poses,
                    part_is_robot,
                    build_scene=self.enable_scene_flow and model_name == "cam0",
                    model_from_source=model_from_source,
                    sample_key=sample_key,
                )
                camera_payloads[model_name] = camera_payload
                if scene_payload is not None:
                    scene_payloads.append(scene_payload)
        left_tcp, history_left_tcp = canonicalize_robotwin_tcp_trajectories(
            left_tcp, history_left_tcp, camera_payloads["cam1"]["extrinsic"]
        )
        right_tcp, history_right_tcp = canonicalize_robotwin_tcp_trajectories(
            right_tcp, history_right_tcp, camera_payloads["cam2"]["extrinsic"]
        )
        if self.enable_scene_flow and scene_payloads:
            scene_fields = {
                "scene_flows": np.concatenate([item["flows"] for item in scene_payloads], axis=1),
                "scene_colors": np.concatenate([item["colors"] for item in scene_payloads], axis=1),
                "scene_normals": np.concatenate(
                    [item["normals"] for item in scene_payloads], axis=1
                ),
                "scene_visibility": np.concatenate(
                    [item["visibility"] for item in scene_payloads], axis=1
                ),
                "scene_depth_valid_mask": np.concatenate(
                    [item["depth_valid_mask"] for item in scene_payloads], axis=1
                ),
            }
        else:
            scene_fields = empty_scene_trajectory(self.horizon + 1)
        instruction, instruction_path = self.load_instruction(record, sample_key)
        sample = {
            **scene_fields,
            "joint_positions": future_joints,
            "history_joint_positions": history_joints,
            "future_valid_mask": future_valid,
            "history_valid_mask": history_valid,
            "history_raw_indices": history_indices,
            "eef_poses": np.stack((left_tcp, right_tcp), axis=1),
            "eef_open": np.stack((left_open, right_open), axis=1),
            "eef_exists": np.broadcast_to(future_valid[:, None], (future_valid.shape[0], 2)).copy(),
            "history_eef_poses": np.stack((history_left_tcp, history_right_tcp), axis=1),
            "history_eef_open": np.stack((history_left_open, history_right_open), axis=1),
            "history_eef_exists": np.broadcast_to(
                history_valid[:, None], (history_valid.shape[0], 2)
            ).copy(),
            "left_gripper_open": left_open,
            "right_gripper_open": right_open,
            "history_left_gripper_open": history_left_open,
            "history_right_gripper_open": history_right_open,
            "joint_names": joint_names,
            "base_pose": np.broadcast_to(
                np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)[None], (self.horizon + 1, 7)
            ).copy(),
            "robot_type": record.robot_type,
            "eef_pose_convention": EEF_POSE_CONVENTION,
            "language_instruction": instruction,
            "task": instruction,
            "robotwin_task": record.task,
            "robotwin_instruction_path": instruction_path,
            "__key__": sample_key,
            "__domain__": "robotwin",
            "episode_path": record.path,
            "clip_start": np.int64(start),
            "clip_frame_indices": future_indices,
            "history_frame_indices": history_indices,
        }
        for model_name, payload in camera_payloads.items():
            for suffix, value in payload.items():
                sample[f"{model_name}_{suffix}"] = value
            sample[f"{model_name}_exists"] = True
        sample.update(
            build_robotwin_robot_flows(
                sample, self.robot_sampler, self.num_gripper_tokens_per_arm, seed=self.seed
            )
        )
        sample = transform_robotwin_coordinate_frame(sample, self.robotwin_coordinate_frame)
        sample = apply_common_pipeline(
            sample,
            mode=self.mode,
            horizon=self.horizon,
            grid_size=self.grid_size,
            center=self.center,
        )
        return select_and_convert(sample, final_keys)
