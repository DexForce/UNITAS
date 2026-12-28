"""Small HDF5/video/geometry helpers shared by episode datasets."""

from __future__ import annotations

import io

import av
import cv2
import h5py
import numpy as np

from unitas.inference.robots import transforms as transform_utils


def _encoded_video_bytes(payload: bytes | np.bytes_ | np.ndarray) -> bytes:
    """Normalize uint8 arrays and fixed-width HDF5 byte strings to raw bytes."""
    if isinstance(payload, (bytes, bytearray, np.bytes_)):
        return bytes(payload)
    array = np.asarray(payload)
    if array.dtype.kind in {"S", "a"}:
        return array.tobytes()
    return np.ascontiguousarray(array, dtype=np.uint8).tobytes()


def decode_video_frames(payload: np.ndarray, pixel_format: str) -> np.ndarray:
    """Decode a complete episode video once for repeated clip sampling."""
    encoded = _encoded_video_bytes(payload)
    container = av.open(io.BytesIO(encoded), mode="r")
    try:
        frames = [frame.to_ndarray(format=pixel_format) for frame in container.decode(video=0)]
    finally:
        container.close()
    if not frames:
        raise ValueError("episode video contains no decodable frames")
    return np.stack(frames)


class EpisodeVideoCache:
    """Decoded videos for the current episode."""

    def __init__(self) -> None:
        self.episode_key: str | None = None
        self.videos: dict[tuple[str, str], object] = {}

    def _clear(self) -> None:
        for video in self.videos.values():
            close = getattr(video, "close", None)
            if callable(close):
                close()
        self.videos.clear()

    def begin(self, episode_key: str) -> None:
        if episode_key != self.episode_key:
            self._clear()
            self.episode_key = episode_key

    def decode(self, name: str, dataset: h5py.Dataset, pixel_format: str):
        key = (name, pixel_format)
        frames = self.videos.get(key)
        if frames is None:
            frames = decode_video_frames(dataset[:], pixel_format)
            self.videos[key] = frames
        return frames

    def depth_frame(
        self, camera: str, dataset: h5py.Dataset | None, start: int, image_hw: tuple[int, int]
    ) -> np.ndarray:
        """Keep calibrated RGB-only views with an all-invalid depth map."""
        if dataset is None:
            return np.zeros(image_hw, dtype=np.float32)
        frame = self.decode(f"{camera}/depth", dataset, "gray16le")[start]
        return np.asarray(frame, dtype=np.float32)

    def __getstate__(self) -> dict:
        return {"episode_key": None, "videos": {}}

    def __setstate__(self, state: dict) -> None:
        self.episode_key = state.get("episode_key")
        self.videos = state.get("videos", {})

    def __del__(self) -> None:
        try:
            self._clear()
        except Exception:
            pass


def safe_flow_mask(part_mask: np.ndarray, depth_mm: np.ndarray) -> np.ndarray:
    labels = np.asarray(part_mask, dtype=np.uint16)
    depth = np.asarray(depth_mm, dtype=np.float32)
    kernel = np.ones((3, 3), dtype=np.uint8)
    label_min = cv2.erode(labels, kernel, borderType=cv2.BORDER_REPLICATE)
    label_max = cv2.dilate(labels, kernel, borderType=cv2.BORDER_REPLICATE)
    depth_min = cv2.erode(depth, kernel, borderType=cv2.BORDER_REPLICATE)
    depth_max = cv2.dilate(depth, kernel, borderType=cv2.BORDER_REPLICATE)
    tolerance = np.maximum(5.0, depth * 0.01)
    return (
        (labels > 0)
        & (depth > 0)
        & (label_min == labels)
        & (label_max == labels)
        & (depth_max - depth_min <= tolerance)
    )


def backproject_depth(
    depth_mm: np.ndarray, intrinsic: np.ndarray, camera_to_base: np.ndarray
) -> np.ndarray:
    depth = np.asarray(depth_mm, dtype=np.float32) * 0.001
    rows, columns = np.indices(depth.shape, dtype=np.float32)
    points_camera = np.stack(
        (
            (columns - intrinsic[0, 2]) * depth / intrinsic[0, 0],
            (rows - intrinsic[1, 2]) * depth / intrinsic[1, 1],
            depth,
        ),
        axis=-1,
    )
    return (
        np.einsum("ij,hwj->hwi", camera_to_base[:3, :3], points_camera) + camera_to_base[:3, 3]
    ).astype(np.float32)


def depth_normals(points_base: np.ndarray, valid: np.ndarray) -> np.ndarray:
    dx = np.zeros_like(points_base)
    dy = np.zeros_like(points_base)
    dx[:, 1:-1] = points_base[:, 2:] - points_base[:, :-2]
    dy[1:-1, :] = points_base[2:, :] - points_base[:-2, :]
    normals = np.cross(dx, dy)
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    good = valid & np.isfinite(norm[..., 0]) & (norm[..., 0] > 1e-08)
    normals = np.divide(normals, norm, out=np.zeros_like(normals), where=norm > 1e-08)
    normals[~good] = 0.0
    return normals.astype(np.float32)


def pose_matrices_to_xyzw(matrices: np.ndarray) -> np.ndarray:
    """Convert any ``[...,4,4]`` pose batch to matching ``[...,7]`` xyzw poses."""
    values = np.asarray(matrices, dtype=np.float32)
    if values.shape[-2:] != (4, 4):
        raise ValueError(f"pose matrices must end in [4,4], got {values.shape}")
    return np.asarray(
        transform_utils.convert_pose_mat2quat(values.reshape(-1, 4, 4)), dtype=np.float32
    ).reshape(*values.shape[:-2], 7)


def take_h5_frames(dataset: h5py.Dataset, indices: np.ndarray) -> np.ndarray:
    """Read repeated/unsorted frame indices, unsupported by direct h5py indexing."""
    unique_indices, inverse = np.unique(np.asarray(indices, dtype=np.int64), return_inverse=True)
    return np.asarray(dataset[unique_indices])[inverse]
