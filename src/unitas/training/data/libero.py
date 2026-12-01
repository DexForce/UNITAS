"""Episode-native LIBERO simulation dataset."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from torch.utils.data import Dataset

from unitas.inference.robots.assets import resolve_robot_urdf
from unitas.inference.robots.frames import (
    EEF_POSE_CONVENTION,
    canonicalize_libero_observed_tcp_matrices,
)
from unitas.inference.robots.libero import build_libero_robot_flows
from unitas.inference.robots.sampler import RobotSampler as TorchRobotSampler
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

LIBERO_FORMAT = "libero_episode_v1"
LIBERO_SINGLE_EPISODE_LAYOUT = "one_episode_per_file"
LIBERO_JOINT_NAMES = tuple((f"robot0_joint{i}" for i in range(1, 8)))
CAMERA_LAYOUT = (("cam0", "agentview"), ("cam1", "robot0_eye_in_hand"))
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
    "libero_task",
    "robot_type",
    "eef_pose_convention",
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
            f"{prefix}_exists": "bool; false for unavailable third LIBERO camera",
        }
    )


@dataclass(frozen=True)
class LiberoEpisodeRecord:
    path: str
    group_path: str
    task: str
    episode_id: int
    num_frames: int


def _episode_sample_prefix(record: LiberoEpisodeRecord) -> str:
    """Keep sample identities stable across aggregate and split storage layouts."""
    path = Path(record.path)
    split_name = f"episode_{record.episode_id:06d}"
    task_stem = path.parent.name if path.stem == split_name else path.stem
    return f"{task_stem}/demo_{record.episode_id}"


def _scan_libero_episodes(root: Path, paths: list[Path]) -> list[LiberoEpisodeRecord]:
    records: list[LiberoEpisodeRecord] = []
    for path in paths:
        with h5py.File(path, "r") as handle:
            if str(handle.attrs.get("format", "")) != LIBERO_FORMAT:
                continue
            if int(handle.attrs.get("schema_version", 0)) < 5:
                continue
            task = str(handle.attrs.get("language_instruction", path.stem))
            episodes = handle.get("episodes")
            if episodes is None:
                continue
            if str(handle.attrs.get("storage_layout", "")) == LIBERO_SINGLE_EPISODE_LAYOUT:
                group_path = str(handle.attrs.get("episode_group_path", ""))
                if not group_path.startswith("episodes/") or group_path not in handle:
                    raise ValueError(
                        f"Invalid single-episode LIBERO file {path}: episode_group_path={group_path!r}"
                    )
                names = [group_path.split("/", 1)[1]]
                if len(episodes) != 1:
                    raise ValueError(
                        f"Single-episode LIBERO file {path} contains {len(episodes)} episode groups"
                    )
            else:
                names = sorted(episodes, key=lambda name: int(str(name).rsplit("_", 1)[-1]))
            for name in names:
                group = episodes[name]
                if not bool(group.attrs.get("episode_complete", True)):
                    continue
                required = (
                    "frames/joint_positions",
                    "frames/gripper_states",
                    "frames/gripper_control",
                    "frames/action_target_valid",
                    "frames/tcp_pose_robot_base",
                    "frames/tcp_target_pose_robot_base",
                    "frames/gripper_root_pose_robot_base",
                    "scene/part_pose_robot_base",
                )
                if not all((key in group for key in required)):
                    continue
                cameras = group.get("cameras")
                if cameras is None or not all(
                    (
                        name in cameras
                        and "rgb_mp4_bytes" in cameras[name]
                        and ("depth_avi_bytes" in cameras[name])
                        for _, name in CAMERA_LAYOUT
                    )
                ):
                    continue
                num_frames = int(
                    group.attrs.get("num_frames", group["frames/joint_positions"].shape[0])
                )
                if num_frames > 0:
                    records.append(
                        LiberoEpisodeRecord(
                            str(path),
                            f"episodes/{name}",
                            str(group.attrs.get("language_instruction", task)),
                            int(str(name).rsplit("_", 1)[-1]),
                            num_frames,
                        )
                    )
    if not records:
        raise FileNotFoundError(f"No complete {LIBERO_FORMAT} episodes found below {root}")
    return records


def discover_libero_episodes(root: str | Path) -> list[LiberoEpisodeRecord]:
    if is_portable_episode_manifest(root):
        _, values = load_portable_episode_manifest(
            root, dataset_names={"libero", "libero_episode_v1"}
        )
        try:
            return [LiberoEpisodeRecord(**value) for value in values]
        except TypeError as error:
            raise ValueError(
                "LIBERO manifests must provide path, group_path, task, episode_id and num_frames per record"
            ) from error
    root = Path(root)
    paths = [root] if root.is_file() else sorted(root.rglob("*.h5"))
    return _scan_libero_episodes(root, paths)


def decode_camera(
    group: h5py.Group,
    camera_name: str,
    start: int,
    future_indices: np.ndarray,
    part_poses: np.ndarray,
    part_is_robot: np.ndarray,
    *,
    build_scene: bool,
    video_cache: EpisodeVideoCache,
    load_cameras: bool = True,
    grid_size: float,
    max_scene_points: int,
    scene_drop_rate: float,
    mode: str,
    deterministic: bool,
    seed: int,
    sample_key: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    source = group[f"cameras/{camera_name}"]
    intrinsic = np.asarray(source["intrinsic_trajectory"][start], dtype=np.float32)
    camera_to_base = np.asarray(source["camera_to_robot_base"][start], dtype=np.float32)
    extrinsic = np.linalg.inv(camera_to_base).astype(np.float32)
    need_video = bool(build_scene or load_cameras)
    if need_video:
        rgb = np.asarray(
            video_cache.decode(f"{camera_name}/rgb", source["rgb_mp4_bytes"], "rgb24")[start],
            dtype=np.uint8,
        )
        depth_mm = np.asarray(
            video_cache.decode(f"{camera_name}/depth", source["depth_avi_bytes"], "gray16le")[
                start
            ],
            dtype=np.float32,
        )
    else:
        rgb = np.zeros((1, 1, 3), dtype=np.uint8)
        depth_mm = np.zeros((1, 1), dtype=np.float32)
    camera = {
        "initial_rgb": rgb if load_cameras else np.zeros((1, 1, 3), dtype=np.uint8),
        "initial_depth": depth_mm * 0.001 if load_cameras else np.zeros((1, 1), dtype=np.float32),
        "intrinsic": intrinsic,
        "extrinsic": extrinsic,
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
    colors = np.broadcast_to(colors0[None], (len(future_indices), *colors0.shape)).copy()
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


class LiberoEpisodeDataset(Dataset):
    """Read the episode-native LIBERO HDF5 schema into the common contract."""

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
        self.records = discover_libero_episodes(root)
        self.video_cache = EpisodeVideoCache()
        self.episode_store = EpisodeObjectStore()
        self.robot_sampler = TorchRobotSampler(
            urdf_path=resolve_robot_urdf("libero"),
            gripper_only=True,
            device="cpu",
            link_whitelist=["panda_hand", "panda_leftfinger", "panda_rightfinger"],
        )

    def __len__(self) -> int:
        return len(self.records)

    def clip_count(self, index: int) -> int:
        return self.records[index].num_frames

    def load_clip_at(self, index: int, start: int) -> dict:
        record = self.records[index]
        if not 0 <= start < record.num_frames:
            raise IndexError(f"invalid clip start {start} for {record.group_path}")
        return self.load_clip(record, start)

    def choose_clip(
        self, index: int, sample_seed: int | None = None
    ) -> tuple[LiberoEpisodeRecord, int]:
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
            rng = random.Random(f"{self.seed}:{record.path}:{record.group_path}")
        return (record, rng.randrange(record.num_frames))

    def __getitem__(self, index: int) -> dict:
        return self.load_clip(*self.choose_clip(index))

    def sample_with_seed(self, index: int, sample_seed: int) -> dict:
        return self.load_clip(*self.choose_clip(index, sample_seed))

    def build_robot_targets(self, sample: dict) -> dict:
        future = build_libero_robot_flows(
            sample, self.robot_sampler, self.num_gripper_tokens, seed=self.seed
        )
        history_sample = dict(sample)
        history_sample["joint_positions"] = sample["history_joint_positions"]
        history_sample["right_gripper_open"] = sample["history_right_gripper_open"]
        history_sample["right_gripper_root_pose"] = sample["history_right_gripper_root_pose"]
        history = build_libero_robot_flows(
            history_sample, self.robot_sampler, self.num_gripper_tokens, seed=self.seed
        )
        future_valid = np.asarray(sample["future_valid_mask"], dtype=np.bool_)
        history_valid = np.asarray(sample["history_valid_mask"], dtype=np.bool_)
        future["robot_exists"] = np.broadcast_to(
            future_valid[:, None], future["robot_flows"].shape[:2]
        ).copy()
        future["history_robot_flows"] = history["robot_flows"]
        future["history_robot_exists"] = np.broadcast_to(
            history_valid[:, None], history["robot_flows"].shape[:2]
        ).copy()
        return future

    def load_clip(self, record: LiberoEpisodeRecord, start: int) -> dict:
        self.video_cache.begin(f"{record.path}::{record.group_path}")
        future_raw = np.arange(start, start + self.horizon + 1, dtype=np.int64)
        history_raw = np.arange(start - self.horizon, start + 1, dtype=np.int64)
        future_valid = future_raw < record.num_frames
        history_valid = history_raw >= 0
        future_indices = np.clip(future_raw, 0, record.num_frames - 1)
        history_indices = np.clip(history_raw, 0, record.num_frames - 1)
        sample_key = f"{_episode_sample_prefix(record)}:clip{start:06d}"
        with self.episode_store.hdf5(record.path) as handle:
            group = handle[record.group_path]
            frames = group["frames"]
            future_joints = take_h5_frames(frames["joint_positions"], future_indices).astype(
                np.float32
            )
            history_joints = take_h5_frames(frames["joint_positions"], history_indices).astype(
                np.float32
            )
            future_fingers = take_h5_frames(frames["gripper_states"], future_indices).astype(
                np.float32
            )
            history_fingers = take_h5_frames(frames["gripper_states"], history_indices).astype(
                np.float32
            )
            future_eef_state = pose_matrices_to_xyzw(
                canonicalize_libero_observed_tcp_matrices(
                    take_h5_frames(frames["tcp_pose_robot_base"], future_indices).astype(np.float32)
                )
            )
            history_eef = pose_matrices_to_xyzw(
                canonicalize_libero_observed_tcp_matrices(
                    take_h5_frames(frames["tcp_pose_robot_base"], history_indices).astype(
                        np.float32
                    )
                )
            )
            target_raw = np.arange(start, start + self.horizon, dtype=np.int64)
            target_in_range = target_raw < record.num_frames
            target_indices = np.clip(target_raw, 0, record.num_frames - 1)
            target_eef = pose_matrices_to_xyzw(
                take_h5_frames(frames["tcp_target_pose_robot_base"], target_indices).astype(
                    np.float32
                )
            )
            target_valid = target_in_range & take_h5_frames(
                frames["action_target_valid"], target_indices
            ).astype(np.bool_)
            future_gripper_control = take_h5_frames(
                frames["gripper_control"], target_indices
            ).astype(np.float32)
            future_gripper_root = pose_matrices_to_xyzw(
                take_h5_frames(frames["gripper_root_pose_robot_base"], future_indices).astype(
                    np.float32
                )
            )
            history_gripper_root = pose_matrices_to_xyzw(
                take_h5_frames(frames["gripper_root_pose_robot_base"], history_indices).astype(
                    np.float32
                )
            )
            if self.enable_scene_flow:
                part_poses = take_h5_frames(
                    group["scene/part_pose_robot_base"], future_indices
                ).astype(np.float32)
                part_is_robot = np.asarray(group["scene/part_is_robot"], dtype=np.bool_)
            else:
                part_poses = np.empty((0, 0, 4, 4), dtype=np.float32)
                part_is_robot = np.empty((0,), dtype=np.bool_)
            cameras = {}
            scene = None
            for model_name, source_name in CAMERA_LAYOUT:
                cameras[model_name], payload = decode_camera(
                    group,
                    source_name,
                    start,
                    future_indices,
                    part_poses,
                    part_is_robot,
                    build_scene=self.enable_scene_flow and model_name == "cam0",
                    video_cache=self.video_cache,
                    load_cameras=self.load_cameras,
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
        future_open_m = np.mean(np.abs(future_fingers), axis=1, keepdims=True)
        history_open_m = np.mean(np.abs(history_fingers), axis=1, keepdims=True)
        sample = {
            **scene_fields,
            "joint_positions": future_joints,
            "history_joint_positions": history_joints,
            "joint_names": LIBERO_JOINT_NAMES,
            "right_gripper_open": future_open_m,
            "history_right_gripper_open": history_open_m,
            "right_gripper_root_pose": future_gripper_root,
            "history_right_gripper_root_pose": history_gripper_root,
            "future_valid_mask": future_valid,
            "history_valid_mask": history_valid,
            "coordinate_frame": "robot_base_initial",
        }
        sample.update(self.build_robot_targets(sample))
        t = self.horizon + 1
        identity = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
        eef_poses = np.broadcast_to(identity, (t, 2, 7)).copy()
        history_eef_poses = eef_poses.copy()
        eef_poses[0, 1] = future_eef_state[0]
        eef_poses[1:, 1] = target_eef
        history_eef_poses[:, 1] = history_eef
        eef_open = np.zeros((t, 2, 1), dtype=np.float32)
        history_eef_open = np.zeros_like(eef_open)
        normalized_open = np.clip(future_open_m[:, 0] / 0.04, 0.0, 1.0)
        history_normalized_open = np.clip(history_open_m[:, 0] / 0.04, 0.0, 1.0)
        eef_open[0, 1, 0] = normalized_open[0]
        eef_open[1:, 1, 0] = np.clip((1.0 - future_gripper_control) * 0.5, 0.0, 1.0)
        history_eef_open[:, 1, 0] = history_normalized_open
        eef_exists = np.zeros((t, 2), dtype=np.bool_)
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
                "right_gripper_open": normalized_open[:, None],
                "language_instruction": record.task,
                "task": record.task,
                "libero_task": record.task,
                "robot_type": "panda",
                "eef_pose_convention": EEF_POSE_CONVENTION,
                "__key__": sample_key,
                "__domain__": "libero",
                "episode_path": f"{record.path}::{record.group_path}",
                "clip_start": np.int64(start),
                "clip_frame_indices": future_indices,
                "history_frame_indices": history_indices,
            }
        )
        for model_name, payload in cameras.items():
            for suffix, value in payload.items():
                sample[f"{model_name}_{suffix}"] = value
            sample[f"{model_name}_exists"] = True
        for suffix, value in cameras["cam1"].items():
            sample[f"cam2_{suffix}"] = np.zeros_like(value)
        sample["cam2_intrinsic"] = np.eye(3, dtype=np.float32)
        sample["cam2_extrinsic"] = np.eye(4, dtype=np.float32)
        sample["cam2_exists"] = False
        sample = apply_common_pipeline(
            sample,
            mode=self.mode,
            horizon=self.horizon,
            grid_size=self.grid_size,
            center=self.center,
        )
        return select_and_convert(sample, final_keys)


__all__ = [
    "LIBERO_FORMAT",
    "LIBERO_SINGLE_EPISODE_LAYOUT",
    "LiberoEpisodeDataset",
    "LiberoEpisodeRecord",
    "discover_libero_episodes",
]
