"""Pool corrected achieved-next-state EEF20 statistics for AgiBotWorld 2026."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from steer_s1.dataloader.agibotworld2026_det import (
    agibot_eef20,
    build_geometry_cache_file,
    geometry_cache_is_current,
    selected_leaves,
)
from steer_s1.dataloader.utils.normalization import ROT6D_DIMS_EEF20, pin_rot6d_identity
from steer_s1.dataloader.utils.stats_computation.robocoin_stats_computation import Accumulator
from steer_s1.dataloader.utils.stats_computation.robotwin_stats_computation import atomic_save_stats_npy


class MaskedEEFAccumulator:
    def __init__(self):
        self.dims = [Accumulator(dim=1, reservoir_cap=100_000, seed=index) for index in range(20)]

    def update(self, values, valid):
        for index, accumulator in enumerate(self.dims):
            accumulator.update_batch(values[valid[:, index], index : index + 1])

    def finalize(self):
        if any(accumulator.count == 0 for accumulator in self.dims):
            raise ValueError("AgiBotWorld2026 statistics require valid observations in every EEF dimension")
        per_dim = [accumulator.finalize() for accumulator in self.dims]
        stats = {key: [dimension[key][0] for dimension in per_dim] for key in per_dim[0]}
        pin_rot6d_identity(stats, ROT6D_DIMS_EEF20)
        return stats


def compute_agibotworld2026_stats(config, *, workers: int = 8):
    """Build compact geometry caches and scan them without loading annotations."""

    if workers < 1:
        raise ValueError("workers must be positive")
    cfg = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    action_frame = cfg.get("action_frame", "canonical")
    cfg.normalize_mode = None
    cfg.unify_action = False
    if cfg.get("total_hours") is not None:
        raise ValueError("Generate shared statistics with total_hours=null")
    action_accumulator = MaskedEEFAccumulator()
    state_accumulator = MaskedEEFAccumulator()
    paths = selected_leaves(cfg)
    dataset_root = Path(cfg.dataset_dir).resolve()
    cache_root = Path(cfg.geometry_cache_dir).resolve()
    contributors = [str(path.resolve()) for path in paths]
    tasks = []
    files_per_leaf = []
    for leaf_index, path in enumerate(paths, start=1):
        cache_id = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:16]
        canonical_files = sorted((path / "data").glob("chunk-*/file-*.parquet"))
        if not canonical_files:
            raise FileNotFoundError(f"{path} has no canonical data files")
        files_per_leaf.append(len(canonical_files))
        for canonical_path in canonical_files:
            relative = canonical_path.relative_to(path / "data")
            raw_path = path / "data_raw" / relative
            destination = cache_root / cache_id / relative
            tasks.append((leaf_index - 1, canonical_path, raw_path, destination))

    def read_geometry(task):
        leaf_index, canonical_path, raw_path, destination = task
        if not geometry_cache_is_current(destination, canonical_path, raw_path):
            build_geometry_cache_file(canonical_path, raw_path, destination)
        table = pq.read_table(
            destination,
            columns=["episode_index", "observation.eef20_root", "observation.eef20_valid"],
        )
        episode_index = table["episode_index"].combine_chunks().to_numpy(zero_copy_only=False)
        eef = np.asarray(
            table["observation.eef20_root"].combine_chunks().values.to_numpy(zero_copy_only=False),
            dtype=np.float32,
        ).reshape(len(table), 20)
        valid = np.asarray(
            table["observation.eef20_valid"].combine_chunks().values.to_numpy(zero_copy_only=False),
            dtype=bool,
        ).reshape(len(table), 20)
        eef, valid = agibot_eef20(eef, valid, action_frame)
        return leaf_index, episode_index, eef, valid

    files_done = [0] * len(paths)
    frames_by_leaf = [0] * len(paths)
    episodes_by_leaf = [set() for _ in paths]
    pending = iter(tasks)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while batch := list(islice(pending, 2 * workers)):
            for leaf_index, episode_index, eef, valid in pool.map(read_geometry, batch):
                state_accumulator.update(eef, valid)
                same_episode = episode_index[:-1] == episode_index[1:]
                action_accumulator.update(eef[1:][same_episode], valid[1:][same_episode])
                episodes_by_leaf[leaf_index].update(int(value) for value in np.unique(episode_index))
                frames_by_leaf[leaf_index] += len(eef)
                files_done[leaf_index] += 1
                if files_done[leaf_index] == files_per_leaf[leaf_index]:
                    relative_leaf = paths[leaf_index].relative_to(dataset_root)
                    print(
                        f"[{leaf_index + 1}/{len(paths)}] {relative_leaf}: "
                        f"{len(episodes_by_leaf[leaf_index])} episodes, "
                        f"{frames_by_leaf[leaf_index]} frames",
                        flush=True,
                    )
    return {
        "eef": action_accumulator.finalize(),
        "eef_state": state_accumulator.finalize(),
        "num_episodes": sum(len(values) for values in episodes_by_leaf),
        "num_leaves": len(paths),
        "num_data_files": len(tasks),
        "action_counts": [accumulator.count for accumulator in action_accumulator.dims],
        "state_counts": [accumulator.count for accumulator in state_accumulator.dims],
        "contributors": contributors,
        "action_alignment": "action[t]=corrected observation.eef20_root[t+1]; terminal target masked",
        "action_frame": action_frame,
        "representation": "[L xyz3 rot6d6 aperture1, R xyz3 rot6d6 aperture1]",
        "tcp_offset_metres_visual_only": float(cfg.get("traj_tcp_offset_metres", 0.18)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    path = Path(args.config).resolve()
    with initialize_config_dir(config_dir=str(path.parent), version_base=None):
        cfg = compose(config_name=path.stem)
    payload = compute_agibotworld2026_stats(cfg, workers=args.workers)
    atomic_save_stats_npy(args.output, payload)
    print(json.dumps({key: value for key, value in payload.items() if not isinstance(value, dict)}, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
