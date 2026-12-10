"""Compute RoboInter EEF10 stats over rows retained by the detection index."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from steer_s1.dataloader.oxe_droid import droid_arm10
from steer_s1.dataloader.robointer_droid_det import robointer_stats_filename
from steer_s1.dataloader.utils.normalization import ROT6D_DIMS_ARM10, pin_rot6d_identity
from steer_s1.dataloader.utils.oxe_schema import (
    droid_euler7_to_arm10,
    droid_pose6_closedness_to_arm10,
)
from steer_s1.dataloader.utils.stats_computation.robocoin_stats_computation import Accumulator


_INDEX_VERSION = "3"
_ACTION_STEPS = 32
_STATE_STEPS = 33
_COLUMNS = (
    "other_information.action_wrist_pose",
    "other_information.observation_gripper_pose6d",
    "state",
)


def _index_fingerprint(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        metadata = pq.read_metadata(path)
        digest.update(path.name.encode())
        digest.update(str(path.stat().st_size).encode())
        digest.update(str(metadata.num_rows).encode())
        digest.update((metadata.metadata or {}).get(b"robointer_droid_det_index_version", b""))
    return digest.hexdigest()


def _load_anchors(index_paths: list[Path]) -> dict[int, np.ndarray]:
    grouped: dict[int, list[np.ndarray]] = {}
    for path in index_paths:
        metadata = pq.read_schema(path).metadata or {}
        if metadata.get(b"robointer_droid_det_index_version", b"").decode() != _INDEX_VERSION:
            raise ValueError(f"{path} is not RoboInter index version {_INDEX_VERSION}")
        table = pq.read_table(path, columns=["episode_index", "frame_index"])
        episodes = table["episode_index"].combine_chunks().to_numpy(zero_copy_only=False)
        frames = table["frame_index"].combine_chunks().to_numpy(zero_copy_only=False)
        for episode in np.unique(episodes):
            grouped.setdefault(int(episode), []).append(frames[episodes == episode].astype(np.int64))
    return {
        episode: np.unique(np.concatenate(parts))
        for episode, parts in grouped.items()
    }


def compute_robointer_stats(
    dataset_dir: str | Path, workers: int = 32, action_frame: str = "canonical"
) -> dict:
    root = Path(dataset_dir)
    index_paths = sorted((root / "meta" / "robointer_droid_det_index").glob("chunk-*.parquet"))
    if not index_paths:
        raise FileNotFoundError("RoboInter detection index is missing")
    if workers < 1:
        raise ValueError("workers must be positive")
    anchors_by_episode = _load_anchors(index_paths)
    info = json.loads((root / "meta" / "info.json").read_text())
    data_template = str(info["data_path"])
    accumulator = Accumulator(dim=10, reservoir_cap=1_000_000, seed=2026)
    state_rows = 0
    action_rows = 0

    def read_episode(item):
        episode, anchors = item
        path = root / data_template.format(
            episode_chunk=episode // 1000,
            episode_index=episode,
            chunk_index=episode // 1000,
            file_index=episode,
        )
        table = pq.read_table(path, columns=list(_COLUMNS), memory_map=True)
        length = len(table)
        if len(anchors) == 0 or int(anchors[-1]) + _STATE_STEPS > length:
            raise ValueError(f"episode {episode} has an out-of-range indexed window")
        state_keep = np.zeros(length, dtype=bool)
        action_keep = np.zeros(length, dtype=bool)
        for start in anchors:
            state_keep[start : start + _STATE_STEPS] = True
            action_keep[start : start + _ACTION_STEPS] = True
        state_indices = np.flatnonzero(state_keep)
        action_indices = np.flatnonzero(action_keep)
        gripper_pose = np.asarray(
            table["other_information.observation_gripper_pose6d"].combine_chunks().to_pylist(),
            dtype=np.float32,
        )
        state = np.asarray(table["state"].combine_chunks().to_pylist(), dtype=np.float32)
        action_pose = np.asarray(
            table["other_information.action_wrist_pose"].combine_chunks().to_pylist(),
            dtype=np.float32,
        )
        state10 = droid_arm10(
            droid_pose6_closedness_to_arm10(gripper_pose[state_indices], state[state_indices, 6:7]),
            action_frame,
        )
        action10 = droid_arm10(droid_euler7_to_arm10(action_pose[action_indices]), action_frame)
        if not np.isfinite(state10).all() or not np.isfinite(action10).all():
            raise ValueError(f"episode {episode} produced non-finite EEF values")
        return state10, action10

    ordered = sorted(anchors_by_episode.items())
    pending = iter(ordered)
    processed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while batch := list(islice(pending, 2 * workers)):
            for state10, action10 in pool.map(read_episode, batch):
                accumulator.update_batch(state10)
                accumulator.update_batch(action10)
                state_rows += len(state10)
                action_rows += len(action10)
                processed += 1
            if processed % 1000 < len(batch):
                print(f"scanned {processed}/{len(ordered)} indexed episodes", flush=True)

    stats = accumulator.finalize()
    pin_rot6d_identity(stats, ROT6D_DIMS_ARM10)
    stats.update(
        n_samples=int(accumulator.count),
        n_state_samples=int(state_rows),
        n_action_samples=int(action_rows),
        indexed_episodes=len(ordered),
        index_rows=sum(pq.read_metadata(path).num_rows for path in index_paths),
        index_version=_INDEX_VERSION,
        index_fingerprint=_index_fingerprint(index_paths),
        population="unique source rows covered by accepted 33-frame detection windows",
        representation="xyz3 + rot6d6 + gripper_open1",
        action_frame=action_frame,
    )
    return stats


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--action-frame", default="canonical")
    args = parser.parse_args()
    output = (
        Path(args.output)
        if args.output
        else Path(args.dataset_dir) / "meta" / robointer_stats_filename(args.action_frame)
    )
    payload = compute_robointer_stats(args.dataset_dir, workers=args.workers, action_frame=args.action_frame)
    _atomic_write_json(output, payload)
    print(
        json.dumps(
            {
                key: payload[key]
                for key in (
                    "n_samples",
                    "n_state_samples",
                    "n_action_samples",
                    "indexed_episodes",
                    "index_rows",
                    "index_fingerprint",
                )
            },
            indent=2,
        )
    )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
