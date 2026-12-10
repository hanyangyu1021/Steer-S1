"""Pool masked achieved-next-state EEF20 statistics from selected XDOF leaves."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from steer_s1.dataloader.utils.normalization import ROT6D_DIMS_EEF20, pin_rot6d_identity
from steer_s1.dataloader.utils.stats_computation.robocoin_stats_computation import Accumulator
from steer_s1.dataloader.utils.stats_computation.robotwin_stats_computation import atomic_save_stats_npy
from steer_s1.dataloader.xdof_det import XDOFDetDataset, selected_leaves


class MaskedEEFAccumulator:
    """Separate reservoirs exclude invalid values independently in each dimension."""

    def __init__(self):
        self.dims = [Accumulator(dim=1, reservoir_cap=100_000, seed=i) for i in range(20)]

    def update(self, values, valid):
        for index, accumulator in enumerate(self.dims):
            accumulator.update_batch(values[valid[:, index], index : index + 1])

    def finalize(self):
        if any(acc.count == 0 for acc in self.dims):
            raise ValueError("XDOF statistics require valid observations in every EEF dimension")
        per_dim = [acc.finalize() for acc in self.dims]
        stats = {key: [dim[key][0] for dim in per_dim] for key in per_dim[0]}
        pin_rot6d_identity(stats, ROT6D_DIMS_EEF20)
        return stats


def compute_xdof_stats(config, workers=8):
    """Scan retained train episodes once, without video decoding or augmentation.

    Build one leaf at a time to bound semantic-index memory. Action targets use
    state[1:] independently within each episode, never across episode borders.
    """
    cfg = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    if workers < 1:
        raise ValueError("workers must be positive")
    cfg.normalize_mode = None
    cfg.unify_action = False
    if cfg.get("total_hours") is not None:
        raise ValueError("Generate shared XDOF statistics with total_hours=null")
    action_acc, state_acc = MaskedEEFAccumulator(), MaskedEEFAccumulator()
    episodes = 0
    contributors = []
    for path in selected_leaves(cfg):
        print(f"Indexing {path.name} semantic boxes...", flush=True)
        leaf_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        leaf_cfg.dataset_dir = str(path)
        dataset = XDOFDetDataset.from_config(leaf_cfg, split="train")
        contributors.append(str(path.resolve()))

        def read_episode(item):
            ep_local, (_, row) = item
            start = int(dataset._ep_valid_start[ep_local])
            end = int(dataset._ep_valid_end[ep_local])
            local_start = int(dataset._ep_data_row_offset[ep_local]) + start
            table = dataset._load_data_table(int(row["data/chunk_index"]), int(row["data/file_index"]))
            win = table.slice(local_start, end - start).to_pandas()
            return dataset._eef_window(win)

        # The release has one small parquet per episode. Overlap filesystem
        # latency, but keep only a bounded batch in memory and merge in stable
        # episode order so worker count cannot change the quantile reservoir.
        pending = iter(enumerate(dataset._eps_df.iterrows()))
        leaf_episodes = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while batch := list(islice(pending, 2 * workers)):
                for eef, valid in pool.map(read_episode, batch):
                    state_acc.update(eef, valid)
                    action_acc.update(eef[1:], valid[1:])
                    episodes += 1
                    leaf_episodes += 1
                if leaf_episodes % 100 < len(batch):
                    print(f"{path.name}: scanned {leaf_episodes}/{len(dataset._eps_df)} episodes", flush=True)
        print(f"{path.name}: {len(dataset._eps_df)} retained episodes, {len(dataset)} box anchors", flush=True)
        del dataset
    return {
        "eef": action_acc.finalize(),
        "eef_state": state_acc.finalize(),
        "num_episodes": episodes,
        "action_counts": [acc.count for acc in action_acc.dims],
        "state_counts": [acc.count for acc in state_acc.dims],
        "contributors": contributors,
        "action_alignment": "action[t]=observation.state[t+1]; terminal target masked",
        "representation": "[L xyz3 rot6d6 aperture1, R xyz3 rot6d6 aperture1]",
        "action_frame": cfg.get("action_frame", "canonical"),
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
    payload = compute_xdof_stats(cfg, workers=args.workers)
    atomic_save_stats_npy(args.output, payload)
    print(json.dumps({key: value for key, value in payload.items() if not isinstance(value, dict)}, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
