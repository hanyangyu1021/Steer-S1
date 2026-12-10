#!/usr/bin/env python3
"""Compute deploy-compatible ``normalization_stats.npy`` for Steer-S1 datasets.

Supports the built-in dataset layouts (``xtrainer``, ``robotwin``, ``robodojo``) as
well as a generic ``custom_hdf5`` mode for new robots storing action/state arrays
directly in HDF5 files.

Examples:
    # Real-robot / XTrainer2 format (episode_*/episode.hdf5 with observations/state_eep)
    python scripts/compute_normalization_stats.py \\
        --format xtrainer \\
        --dataset-dir /path/to/xtrainer_tictactoe \\
        --tasks tic_tac_toe \\
        --output /path/to/xtrainer_tictactoe/meta/normalization_stats.npy

    # RoboTwin 2.0 multi-task dataset
    python scripts/compute_normalization_stats.py \\
        --format robotwin \\
        --dataset-dir /path/to/robotwin_clean_bbox \\
        --output /path/to/robotwin_clean_bbox/meta/robotwin_clean_50_canonical_normalization_stats.npy

    # RoboDojo dataset
    python scripts/compute_normalization_stats.py \\
        --format robodojo \\
        --dataset-dir /path/to/robodojo/RoboDojo_hdf5_synced \\
        --output /path/to/robodojo/meta/robodojo_canonical_normalization_stats.npy

    # Generic custom HDF5 dataset with (T, 20) canonical EEF actions/states
    python scripts/compute_normalization_stats.py \\
        --format custom_hdf5 \\
        --dataset-dir /path/to/my_robot_data \\
        --action-key actions/eef20 \\
        --state-key observations/eef20 \\
        --output /path/to/my_robot_data/meta/normalization_stats.npy
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np

# Ensure repository root is importable when invoked as `python scripts/...`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_ROT6D_DIMS_EEF20 = (3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18)


def _pin_rot6d_identity(stats: dict, dims: Sequence[int]) -> None:
    identity = {"mean": 0.0, "std": 1.0, "min": -1.0, "max": 1.0, "q01": -1.0, "q99": 1.0}
    for key, val in identity.items():
        arr = np.asarray(stats[key], dtype=np.float32).copy()
        arr[list(dims)] = val
        stats[key] = arr


def _atomic_save_npy(path: str | Path, payload: dict) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "wb") as handle:
        np.save(handle, payload, allow_pickle=True)
    os.replace(tmp, dst)


class _OnlineStatsAccumulator:
    """Pure-NumPy online mean/std/min/max + reservoir quantile accumulator."""

    def __init__(self, dim: int, reservoir_cap: int = 1_000_000, seed: int = 42) -> None:
        self.dim = dim
        self.count = 0
        self._mean = np.zeros(dim, dtype=np.float64)
        self._m2 = np.zeros(dim, dtype=np.float64)
        self._min = np.full(dim, np.inf, dtype=np.float64)
        self._max = np.full(dim, -np.inf, dtype=np.float64)
        self._cap = reservoir_cap
        self._reservoir: list[np.ndarray] = []
        self._reservoir_len = 0
        self._rng = np.random.default_rng(seed)

    def update_batch(self, batch: np.ndarray) -> None:
        x = np.asarray(batch, dtype=np.float64)
        if x.size == 0:
            return
        n = x.shape[0]
        batch_mean = x.mean(axis=0)
        batch_m2 = ((x - batch_mean) ** 2).sum(axis=0)
        if self.count == 0:
            self._mean = batch_mean
            self._m2 = batch_m2
        else:
            delta = batch_mean - self._mean
            total = self.count + n
            self._mean = self._mean + delta * (n / total)
            self._m2 = self._m2 + batch_m2 + (delta ** 2) * (self.count * n / total)
        self.count += n
        self._min = np.minimum(self._min, x.min(axis=0))
        self._max = np.maximum(self._max, x.max(axis=0))

        if self._reservoir_len < self._cap:
            take = min(n, self._cap - self._reservoir_len)
            self._reservoir.append(x[:take].astype(np.float32))
            self._reservoir_len += take
        else:
            merged = np.concatenate(self._reservoir, axis=0)
            idx = self._rng.integers(0, self.count, size=n)
            keep = idx < self._cap
            if np.any(keep):
                merged[idx[keep]] = x[keep].astype(np.float32)
            self._reservoir = [merged]

    def finalize(self) -> dict[str, np.ndarray]:
        std = np.sqrt(self._m2 / max(self.count, 1))
        if self._reservoir:
            sample = np.concatenate(self._reservoir, axis=0)
            q01 = np.quantile(sample, 0.01, axis=0)
            q99 = np.quantile(sample, 0.99, axis=0)
        else:
            q01, q99 = self._min, self._max
        return {
            "mean": self._mean.astype(np.float32),
            "std": std.astype(np.float32),
            "min": self._min.astype(np.float32),
            "max": self._max.astype(np.float32),
            "q01": q01.astype(np.float32),
            "q99": q99.astype(np.float32),
        }


def _parse_int_list(raw: str | None) -> tuple[int, ...]:
    if not raw or raw.strip().lower() in {"none", "off", ""}:
        return ()
    return tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())


def compute_custom_hdf5_stats(
    dataset_dir: str | Path,
    *,
    action_key: str,
    state_key: str | None = None,
    glob_pattern: str = "**/*.hdf5",
    mode_key: str = "eef",
    action_frame: str = "canonical",
    rot6d_dims: Sequence[int] | None = None,
    shift_state_as_next_action: bool = False,
) -> dict:
    """Scan HDF5 episodes and build a Steer-S1 ``normalization_stats.npy`` payload."""
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset_dir does not exist: {root}")

    files = sorted(p for p in root.glob(glob_pattern) if p.is_file())
    if not files:
        raise FileNotFoundError(f"No HDF5 files matched {glob_pattern!r} under {root}")

    action_acc: _OnlineStatsAccumulator | None = None
    state_acc: _OnlineStatsAccumulator | None = None
    episodes = 0

    for hdf5_path in files:
        with h5py.File(hdf5_path, "r") as handle:
            if action_key not in handle:
                raise KeyError(f"{hdf5_path} is missing dataset {action_key!r}")
            raw_actions = np.asarray(handle[action_key][:], dtype=np.float64)
            if raw_actions.ndim != 2:
                raise ValueError(f"{hdf5_path}:{action_key} must be 2D (T, D), got {raw_actions.shape}")
            if not np.isfinite(raw_actions).all():
                raise ValueError(f"{hdf5_path}:{action_key} contains non-finite values")

            if shift_state_as_next_action:
                if len(raw_actions) < 2:
                    continue
                actions = raw_actions[1:]
                states = raw_actions[:-1]
            else:
                if len(raw_actions) == 0:
                    continue
                actions = raw_actions
                if state_key is not None:
                    if state_key not in handle:
                        raise KeyError(f"{hdf5_path} is missing dataset {state_key!r}")
                    states = np.asarray(handle[state_key][:], dtype=np.float64)
                    if states.ndim != 2 or states.shape[1] != actions.shape[1]:
                        raise ValueError(
                            f"{hdf5_path}:{state_key} shape {states.shape} incompatible with action dim {actions.shape[1]}"
                        )
                    if not np.isfinite(states).all():
                        raise ValueError(f"{hdf5_path}:{state_key} contains non-finite values")
                else:
                    states = None

        if action_acc is None:
            action_acc = _OnlineStatsAccumulator(dim=actions.shape[1])
            if states is not None:
                state_acc = _OnlineStatsAccumulator(dim=states.shape[1])
        action_acc.update_batch(actions)
        if state_acc is not None and states is not None:
            state_acc.update_batch(states)
        episodes += 1

    if action_acc is None or episodes == 0 or action_acc.count == 0:
        raise RuntimeError(f"No valid timesteps found under {root}")

    action_stats = action_acc.finalize()
    dim = len(action_stats["mean"])
    resolved_rot6d = _ROT6D_DIMS_EEF20 if (rot6d_dims is None and mode_key == "eef" and dim == 20) else tuple(rot6d_dims or ())
    if resolved_rot6d:
        _pin_rot6d_identity(action_stats, resolved_rot6d)

    payload: dict = {
        mode_key: action_stats,
        "num_episodes": episodes,
        "num_timesteps": int(action_acc.count),
        "action_frame": action_frame,
        "source": action_key,
    }
    if state_acc is not None and state_acc.count > 0:
        state_stats = state_acc.finalize()
        if resolved_rot6d:
            _pin_rot6d_identity(state_stats, resolved_rot6d)
        payload[f"{mode_key}_state"] = state_stats
        payload["num_state_rows"] = int(state_acc.count)
    return payload


def _print_stats_table(stats_block: dict, title: str = "eef") -> None:
    means = np.asarray(stats_block["mean"])
    stds = np.asarray(stats_block["std"])
    mins = np.asarray(stats_block["min"])
    maxs = np.asarray(stats_block["max"])
    q01s = np.asarray(stats_block["q01"])
    q99s = np.asarray(stats_block["q99"])
    print(f"\n=== {title} statistics (dim={len(means)}) ===")
    print(f"{'dim':>4}  {'min':>10}  {'q01':>10}  {'q99':>10}  {'max':>10}  {'mean':>10}  {'std':>10}")
    for i in range(len(means)):
        print(
            f"{i:>4d}  {mins[i]:>10.4f}  {q01s[i]:>10.4f}  {q99s[i]:>10.4f}  "
            f"{maxs[i]:>10.4f}  {means[i]:>10.4f}  {stds[i]:>10.4f}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute deploy-compatible normalization_stats.npy for Steer-S1 datasets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--format",
        required=True,
        choices=("xtrainer", "robotwin", "robodojo", "custom_hdf5"),
        help="Dataset format to scan.",
    )
    parser.add_argument("--dataset-dir", required=True, help="Root directory containing the dataset episodes.")
    parser.add_argument("--output", required=True, help="Output path ending in .npy.")
    parser.add_argument(
        "--action-frame",
        choices=("canonical", "legacy"),
        default="canonical",
        help="EEF coordinate convention (default: canonical).",
    )
    parser.add_argument("--tasks", nargs="*", default=None, help="Optional subset of task names (xtrainer / robotwin).")

    # RoboTwin-specific options
    parser.add_argument("--embodiment", default="aloha-agilex", help="[robotwin/robodojo] Embodiment subfolder name.")
    parser.add_argument("--variant", default="clean_50", help="[robotwin] Variant name (e.g. clean_50, randomized_500).")
    parser.add_argument(
        "--single-task",
        action="store_true",
        help="[robotwin] Treat --dataset-dir as a single-task directory of episode*.hdf5 files.",
    )

    # RoboDojo-specific options
    parser.add_argument(
        "--robodojo-variant",
        default="sim",
        choices=("sim", "real"),
        help="[robodojo] Dataset variant (default: sim).",
    )

    # Generic custom_hdf5 options
    parser.add_argument("--glob", default="**/*.hdf5", help="[custom_hdf5] Glob pattern relative to --dataset-dir.")
    parser.add_argument(
        "--action-key",
        default="actions/eef20",
        help="[custom_hdf5] HDF5 dataset key for (T, D) actions (default: actions/eef20).",
    )
    parser.add_argument(
        "--state-key",
        default=None,
        help="[custom_hdf5] Optional HDF5 dataset key for (T, D) proprioceptive states.",
    )
    parser.add_argument(
        "--mode-key",
        default="eef",
        help="[custom_hdf5] Top-level key in normalization_stats.npy (default: eef).",
    )
    parser.add_argument(
        "--rot6d-dims",
        default=None,
        help="[custom_hdf5] Comma-separated 6D rotation indices to pin to [-1, 1] "
        "(default: 3,4,5,6,7,8,13,14,15,16,17,18 for 20-D eef; pass 'none' to disable).",
    )
    parser.add_argument(
        "--shift-state-as-next-action",
        action="store_true",
        help="[custom_hdf5] Use --action-key[1:] as actions and --action-key[:-1] as states.",
    )

    args = parser.parse_args(argv)
    output_path = Path(args.output)
    if output_path.suffix != ".npy":
        parser.error("--output must end with .npy")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.format == "xtrainer":
        from steer_s1.dataloader.utils.stats_computation.xtrainer_stats_computation import compute_xtrainer_stats

        payload = compute_xtrainer_stats(args.dataset_dir, tasks=args.tasks, action_frame=args.action_frame)
        _atomic_save_npy(output_path, payload)
        stats_key = "eef"

    elif args.format == "robotwin":
        from steer_s1.dataloader.utils.stats_computation.robotwin_stats_computation import (
            cleanup_partial_stats_checkpoint,
            compute_multitask_robotwin_stats,
            compute_normalization_stats as compute_single_robotwin_stats,
        )

        if args.single_task:
            payload = compute_single_robotwin_stats(args.dataset_dir, args.action_frame)
        else:
            payload = compute_multitask_robotwin_stats(
                dataset_dir=args.dataset_dir,
                embodiment=args.embodiment,
                variant=args.variant,
                tasks=args.tasks,
                checkpoint_path=str(output_path),
                action_frame=args.action_frame,
            )
        _atomic_save_npy(output_path, payload)
        cleanup_partial_stats_checkpoint(str(output_path))
        stats_key = "eef"

    elif args.format == "robodojo":
        from steer_s1.dataloader.utils.stats_computation.robodojo_stats_computation import (
            ROBODOJO_EMBODIMENT,
            build_and_save_robodojo_stats,
        )

        emb = args.embodiment if args.embodiment != "aloha-agilex" else ROBODOJO_EMBODIMENT
        build_and_save_robodojo_stats(
            dataset_dir=args.dataset_dir,
            output=output_path,
            embodiment=emb,
            variant=args.robodojo_variant,
            action_mode="eef",
            action_frame=args.action_frame,
        )
        payload = np.load(output_path, allow_pickle=True).item()
        stats_key = "eef"

    else:
        rot6d = None if args.rot6d_dims is None else _parse_int_list(args.rot6d_dims)
        payload = compute_custom_hdf5_stats(
            args.dataset_dir,
            action_key=args.action_key,
            state_key=args.state_key,
            glob_pattern=args.glob,
            mode_key=args.mode_key,
            action_frame=args.action_frame,
            rot6d_dims=rot6d,
            shift_state_as_next_action=args.shift_state_as_next_action,
        )
        _atomic_save_npy(output_path, payload)
        stats_key = args.mode_key

    if stats_key in payload and isinstance(payload[stats_key], dict):
        _print_stats_table(payload[stats_key], title=stats_key)

    meta_summary = {
        k: v for k, v in payload.items() if not isinstance(v, (dict, np.ndarray))
    }
    print("\nMetadata:", json.dumps(meta_summary, ensure_ascii=False, indent=2))
    print(f"Saved normalization stats to {os.fspath(output_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
