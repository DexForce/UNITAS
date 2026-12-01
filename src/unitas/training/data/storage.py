"""Local HDF5 episodes and optional JSON manifests."""

from __future__ import annotations

import contextlib
import gzip
import json
from pathlib import Path

import h5py


def is_portable_episode_manifest(path: str | Path) -> bool:
    return str(path).endswith((".json", ".json.gz"))


def load_portable_episode_manifest(path, *, dataset_names):
    path = Path(path).expanduser().absolute()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    if payload.get("dataset_name") not in dataset_names:
        raise ValueError(f"Expected dataset_name in {sorted(dataset_names)}: {path}")
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"Manifest has no records: {path}")
    records = [dict(record) for record in records]
    for record in records:
        source = str(record["path"])
        if "://" in source:
            raise ValueError("Download episodes locally and use local paths in the manifest.")
        record["path"] = str((path.parent / Path(source).expanduser()).absolute())
    return payload, records


class EpisodeObjectStore:
    """Keep one HDF5 handle per data worker."""

    def __init__(self):
        self.path = None
        self.handle = None

    @contextlib.contextmanager
    def hdf5(self, path):
        if self.path != path:
            self.close()
            self.handle = h5py.File(path, "r")
            self.path = path
        yield self.handle

    @staticmethod
    def resolve(path):
        return Path(path)

    def close(self):
        if self.handle is not None:
            self.handle.close()
        self.handle = None
        self.path = None

    def __getstate__(self):
        return {"path": None, "handle": None}

    def __del__(self):
        self.close()
