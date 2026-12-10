"""Compute canonical EEF20 action/state statistics for converted XTrainer data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import h5py
import numpy as np

from steer_s1.dataloader.utils.normalization import ROT6D_DIMS_EEF20, pin_rot6d_identity
from steer_s1.dataloader.utils.stats_computation.robocoin_stats_computation import Accumulator
from steer_s1.dataloader.utils.stats_computation.robotwin_stats_computation import atomic_save_stats_npy
from steer_s1.dataloader.xtrainer import xtrainer_eep_to_eef20

_INITIAL_STATIC_EPS = 1e-2


def compute_xtrainer_stats(dataset_dir: str | Path, tasks: Optional[Sequence[str]] = None,
                           action_frame: str = "canonical") -> dict:
    """Pool current EEF states and real next-state EEF action targets once per row."""

    root = Path(dataset_dir)
    task_names = sorted(tasks) if tasks else sorted(path.name for path in root.iterdir() if path.is_dir())
    action_acc = Accumulator(dim=20)
    state_acc = Accumulator(dim=20)
    episodes = 0

    for task in task_names:
        task_root = root / task
        if not task_root.is_dir():
            raise FileNotFoundError(f"XTrainer task directory does not exist: {task_root}")
        for hdf5_path in sorted(task_root.glob("episode_*/episode.hdf5")):
            with h5py.File(hdf5_path, "r") as handle:
                if "observations/state_qpos" not in handle or "observations/state_eep" not in handle:
                    raise KeyError(f"{hdf5_path} is missing state_qpos or state_eep")
                qpos = handle["observations/state_qpos"][:]
                eep = handle["observations/state_eep"][:]
            if len(eep) < 2:
                continue
            moving = np.flatnonzero(np.any(np.abs(qpos - qpos[0:1]) > _INITIAL_STATIC_EPS, axis=1))
            if not len(moving):
                continue
            start = max(int(moving[0]) - 1, 0)
            eef = xtrainer_eep_to_eef20(eep[start:], action_frame)
            state_acc.update_batch(eef)
            action_acc.update_batch(eef[1:])
            episodes += 1

    if episodes == 0 or action_acc.count == 0:
        raise RuntimeError(f"No trainable XTrainer EEF rows found under {root}")
    action_stats = action_acc.finalize()
    state_stats = state_acc.finalize()
    pin_rot6d_identity(action_stats, ROT6D_DIMS_EEF20)
    pin_rot6d_identity(state_stats, ROT6D_DIMS_EEF20)
    return {
        "eef": action_stats,
        "eef_state": state_stats,
        "num_episodes": episodes,
        "num_action_rows": int(action_acc.count),
        "num_state_rows": int(state_acc.count),
        "tasks": task_names,
        "representation": "[L xyz3 rot6d6 grip1, R xyz3 rot6d6 grip1]",
        "action_alignment": "action[t]=observation.state_eep[t+1]",
        "source": "observations/state_eep",
        "action_frame": action_frame,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--action-frame", choices=("canonical", "legacy"), default="canonical")
    args = parser.parse_args()

    payload = compute_xtrainer_stats(args.dataset_dir, args.tasks, args.action_frame)
    atomic_save_stats_npy(args.output, payload)
    print(json.dumps({k: v for k, v in payload.items() if not isinstance(v, dict)}, ensure_ascii=False, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
