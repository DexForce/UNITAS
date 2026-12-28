"""Shuffled episode streams with per-rank, per-worker ownership."""

from __future__ import annotations

import hashlib
import random
from collections import deque
from contextlib import contextmanager

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from .readers import open_reader
from .split import episode_path, split_episodes


def _seed_from(*parts: object) -> int:
    payload = "\x00".join((str(part) for part in parts)).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


class _DomainClipCursor:
    """Visit every clip start in each shuffled episode before advancing."""

    def __init__(
        self,
        name: str,
        dataset: Dataset,
        *,
        episode_indices: list[int],
        shard_index: int,
        num_shards: int,
        seed: int,
        shuffle: bool,
    ) -> None:
        self.name = name
        self.dataset = dataset
        self.episode_indices = episode_indices
        self.shard_index = int(shard_index)
        self.num_shards = int(num_shards)
        if self.num_shards <= 0 or not 0 <= self.shard_index < self.num_shards:
            raise ValueError(f"invalid episode shard {self.shard_index}/{self.num_shards}")
        self.seed = seed
        self.shuffle = shuffle
        self.cycle = 0
        self.visit = 0
        self.episodes: deque[int] = deque()
        self.starts: deque[int] = deque()
        self.current_episode: int | None = None

    def _refill_episodes(self) -> None:
        indices = self.episode_indices[self.shard_index :: self.num_shards]
        if not indices:
            raise RuntimeError(
                f"dataset {self.name!r} has fewer episodes than episode consumers ({len(self.dataset)} episodes for {self.num_shards} consumers)"
            )
        if self.shuffle:
            random.Random(
                _seed_from(self.seed, self.name, "episode-order", self.shard_index, self.cycle)
            ).shuffle(indices)
        self.episodes = deque(indices)
        self.cycle += 1

    def _advance_episode(self) -> None:
        if not self.episodes:
            self._refill_episodes()
        self.current_episode = self.episodes.popleft()
        clip_count = self.dataset.clip_count(self.current_episode)
        if clip_count <= 0:
            raise ValueError(f"dataset {self.name!r} episode {self.current_episode} has no clips")
        first_start = getattr(self.dataset.records[self.current_episode], "first_start", 0)
        starts = list(range(first_start, first_start + clip_count))
        if self.shuffle:
            random.Random(
                _seed_from(self.seed, self.name, "clips", self.visit, self.current_episode)
            ).shuffle(starts)
        self.starts = deque(starts)
        self.visit += 1

    def next(self) -> tuple[int, int]:
        if not self.starts:
            self._advance_episode()
        assert self.current_episode is not None
        return (self.current_episode, self.starts.popleft())


@contextmanager
def sample_rng(seed):
    """Make a clip independent of prefetch timing without touching model RNG."""
    python_state, numpy_state, torch_state = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.random.default_generator.manual_seed(seed)
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)


class EpisodeStream(IterableDataset):
    def __init__(self, config, *, rank=0, world_size=1, start_batch=0, split="train"):
        self.config = config
        self.rank, self.world_size, self.start_batch = rank, world_size, start_batch
        self.split = split
        self.datasets = [
            open_reader(
                spec, mode="train" if split == "train" else "test", seed=config.seed,
                num_gripper_tokens=config.model.num_gripper_tokens,
                load_cameras=config.stage == "flow",
            )
            for spec in config.datasets
        ]
        splits, self.fingerprint = split_episodes(
            config.datasets, self.datasets, config.split_seed, config.split_version
        )
        self.episodes = splits[split]
        self.counts = {
            name: sum(len(episodes) for episodes in groups) for name, groups in splits.items()
        }
        self.names = [
            source.domain
            if sum(item.domain == source.domain for item in config.datasets) == 1
            else f"{source.domain}:{index}"
            for index, source in enumerate(config.datasets)
        ]
        if split == "train":
            consumers = world_size * max(1, config.num_workers)
            for name, episodes in zip(self.names, self.episodes):
                if len(episodes) < consumers:
                    raise ValueError(
                        f"{name}: {len(episodes)} training episodes for {consumers} data consumers. "
                        "Reduce the GPU or data-worker count, or add episodes."
                    )

    def load_clip(self, source, episode, start):
        data = self.config.datasets[source]
        sample = self.datasets[source].load_clip_at(episode, start)
        if data.depth_views is not None:
            # Keep RGB and calibration even when this view has no observed depth.
            for view in range(3):
                if view not in data.depth_views:
                    key = f"cam{view}_initial_depth"
                    sample[key] = torch.zeros_like(sample[key])
        sample["__temporal_spec__"] = dict(
            prediction_horizon=data.horizon,
            history_horizon=data.horizon,
            gripper_flow_fps=data.fps,
            scene_flow_horizon=data.horizon,
            scene_flow_fps=data.fps,
        )
        sample["__dataset__"] = self.names[source]
        return sample

    def evaluation_clips(self, domain, limit):
        clips = []
        for source, (data, dataset, episodes) in enumerate(
            zip(self.config.datasets, self.datasets, self.episodes)
        ):
            if data.domain != domain:
                continue
            for episode in episodes:
                record = dataset.records[episode]
                first = getattr(record, "first_start", 0)
                last = first + dataset.clip_count(episode) - 1
                # Prefer a window with the full prediction horizon.
                last = max(first, min(last, record.num_frames - data.horizon - 1))
                start = (first + last) // 2
                order = _seed_from(
                    self.config.split_seed, self.split, data.domain,
                    record.path if self.config.split_version == 1 else episode_path(record, data.root),
                    getattr(record, "group_path", ""),
                )
                clips.append((order, (source, episode, start)))
        return [clip for _, clip in sorted(clips)[:limit]]

    def __iter__(self):
        info = get_worker_info()
        workers = 1 if info is None else info.num_workers
        worker = 0 if info is None else info.id
        logical_worker = (self.start_batch + worker) % workers
        config = self.config
        names = self.names
        chooser = random.Random(_seed_from(config.seed, "worker-dataset-choice", logical_worker))
        cursors = [
            _DomainClipCursor(
                name,
                dataset,
                episode_indices=episodes,
                shard_index=self.rank * workers + logical_worker,
                num_shards=self.world_size * workers,
                seed=config.seed,
                shuffle=True,
            )
            for name, dataset, episodes in zip(names, self.datasets, self.episodes)
        ]
        weights = [data.weight for data in config.datasets]
        slots = range(len(self.datasets))
        stream_index = 0
        total_batches = config.max_steps * config.gradient_accumulation
        for batch_index in range(logical_worker, total_batches, workers):
            for _ in range(config.batch_size):
                index = chooser.choices(slots, weights=weights, k=1)[0]
                episode, start = cursors[index].next()
                seed = _seed_from(
                    config.seed,
                    "worker-owned",
                    stream_index,
                    self.rank,
                    logical_worker,
                    names[index],
                    episode,
                    start,
                )
                stream_index += 1
                if batch_index < self.start_batch:
                    continue
                with sample_rng(seed):
                    sample = self.load_clip(index, episode, start)
                yield sample
