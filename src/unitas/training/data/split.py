"""Assign entire episodes to train, validation and test."""

from collections import defaultdict
from dataclasses import asdict
from hashlib import blake2b, sha256
import json
import os
from pathlib import Path


def episode_path(record, root):
    """Keep paths relative to the catalog so relocating a release preserves its split."""
    root = Path(root).expanduser().absolute()
    directory = root.parent if root.is_file() else root
    return os.path.relpath(Path(record.path).expanduser(), directory)


def split_episodes(sources, datasets, seed, version=2):
    """Return source-local episode indices for a 98:1:1 split per domain."""
    splits = {name: [[] for _ in datasets] for name in ("train", "val", "test")}
    by_domain = defaultdict(list)
    seen = set()
    for source_index, (source, dataset) in enumerate(zip(sources, datasets)):
        for episode, record in enumerate(dataset.records):
            identity = (str(Path(record.path).resolve()), getattr(record, "group_path", ""))
            key = (source.domain, *identity)
            if key in seen:
                raise ValueError(f"Episode listed more than once: {identity}")
            seen.add(key)
            if version == 1:
                suffix = Path(identity[0]).parent.parent.name
                order = json.dumps((seed, source.domain, record.task, record.episode_id, suffix, *identity))
            else:
                identity = (episode_path(record, source.root), identity[1])
                order = json.dumps((seed, source.domain, source_index, *identity))
            digest = blake2b(order.encode(), digest_size=16).digest()
            by_domain[source.domain].append((digest, source_index, episode, identity))

    fingerprint = sha256()
    for domain, records in sorted(by_domain.items()):
        records.sort()
        count = len(records)
        # For a small development dataset, reserve at least one episode per holdout
        # whenever all three splits can be populated.
        holdout = max(1, (count + 50) // 100) if count >= 3 else 0
        for index, (_, source, episode, identity) in enumerate(records):
            name = "val" if index < holdout else "test" if index < 2 * holdout else "train"
            splits[name][source].append(episode)
            record = asdict(datasets[source].records[episode])
            record["path"] = identity[0]
            fingerprint.update(json.dumps((domain, name, source, episode, record), sort_keys=True).encode())
            fingerprint.update(b"\n")
    return splits, fingerprint.hexdigest()
