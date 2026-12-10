"""XDOF PDE leaves: semantic boxes and achieved-next-state EEF supervision.

The source's 50-D teleop command is not an absolute EEF target. Like UMI,
we relabel action[t] from observation.state[t+1], retaining per-dimension
state validity and excluding the episode-terminal fabricated target.
"""

from __future__ import annotations

import json
import logging
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from steer_s1.dataloader.bases import LeRobotV3Reader
from steer_s1.dataloader.bases.multi_lerobot_v3_reader import MultiLeRobotV3Reader
from steer_s1.dataloader.interndata_a1_det import (
    BBoxGroundingMixin,
    _active_subgoal,
    resample_polyline,
    source_points_to_canvas,
    subtask_covers_clip,
)
from steer_s1.dataloader.transforms.normalize import load_mode_stats
from steer_s1.dataloader.utils.visual_prompt import (
    CLEAN_FUTURE_TRAJ_KEYS,
    attach_clean_future_fields,
    input_frame_cues,
    reapply_guidance_text,
)
from steer_s1.dataloader.utils import get_cfg
from steer_s1.dataloader.utils.action_frame import (
    XDOF_FRAME,
    check_action_frame,
    check_stats_action_frame,
    eef20_to_canonical,
)
from steer_s1.dataloader.utils.normalization import apply_normalization, materialize_eef_stats

logger = logging.getLogger(__name__)

DEFAULT_LEAVES = ("c000", "c003", "c006", "c009")
EEF_STATE_INDICES = np.array([*range(9, 18), 30, *range(31, 40), 52])


@lru_cache(maxsize=64)
def _load_pixel_trajectory(path: str) -> np.ndarray:
    trajectory = np.load(path, allow_pickle=False)
    if trajectory.ndim != 3 or trajectory.shape[1:] != (2, 2):
        raise ValueError(f"{path} must have shape (T, 2, 2), got {trajectory.shape}")
    if trajectory.dtype != np.float32:
        raise ValueError(f"{path} must have dtype float32, got {trajectory.dtype}")
    return trajectory


@lru_cache(maxsize=4)
def _load_pixel_trajectory_manifest(path: str) -> dict:
    payload = json.loads(Path(path).read_text())
    if payload.get("version") != 2:
        raise ValueError(f"{path} must use XDOF pixel trajectory manifest version 2")
    covered = tuple(int(value) for value in payload.get("covered_episode_range", ()))
    default_size = tuple(int(value) for value in payload.get("default_coordinate_size", ()))
    if len(covered) != 2 or covered[0] < 0 or covered[0] >= covered[1]:
        raise ValueError(f"{path} has invalid covered_episode_range {covered}")
    if len(default_size) != 2 or any(value <= 0 for value in default_size):
        raise ValueError(f"{path} has invalid default_coordinate_size {default_size}")
    sizes_by_episode = {}
    for raw_size, raw_indices in payload.get("coordinate_size_overrides", {}).items():
        try:
            size = tuple(int(value) for value in raw_size.lower().split("x"))
        except ValueError as exc:
            raise ValueError(f"{path} has invalid coordinate size key {raw_size!r}") from exc
        if len(size) != 2 or any(value <= 0 for value in size):
            raise ValueError(f"{path} has invalid coordinate size {size}")
        for raw_index in raw_indices:
            episode_index = int(raw_index)
            if not covered[0] <= episode_index < covered[1]:
                raise ValueError(f"{path} episode {episode_index} is outside {covered}")
            if episode_index in sizes_by_episode:
                raise ValueError(f"{path} lists episode {episode_index} more than once")
            sizes_by_episode[episode_index] = size
    return {
        "covered_episode_range": covered,
        "default_coordinate_size": default_size,
        "coordinate_sizes_by_episode": sizes_by_episode,
    }


def xdof_state_to_eef20(state, state_valid, action_frame="canonical"):
    """Gather [L xyz, rot6d columns, aperture, R ...] and its dynamic mask.

    Invalid source entries may contain NaNs; they become zero and stay masked.
    Invalid rotation columns invalidate the whole six-dimensional rotation.
    ``canonical`` moves the published hand point to the TCP and relabels its
    x-along-the-fingers frame to z along the fingers; the TCP position then
    also requires a valid rotation.
    """
    values = np.asarray(state, dtype=np.float32)
    validity = np.asarray(state_valid, dtype=bool)
    if values.ndim != 2 or values.shape[1] != 62 or validity.shape != values.shape:
        raise ValueError("XDOF state and state_valid must both have shape (N,62)")
    eef = values[:, EEF_STATE_INDICES].copy()
    valid = validity[:, EEF_STATE_INDICES].copy() & np.isfinite(eef)
    for start in (0, 10):
        rot = eef[:, start + 3 : start + 9]
        c0, c1 = rot[:, :3], rot[:, 3:]
        good = (
            valid[:, start + 3 : start + 9].all(axis=1)
            & (np.abs(np.linalg.norm(c0, axis=1) - 1) < 0.05)
            & (np.abs(np.linalg.norm(c1, axis=1) - 1) < 0.05)
            & (np.abs(np.sum(c0 * c1, axis=1)) < 0.05)
        )
        valid[:, start + 3 : start + 9] &= good[:, None]
        # Published aperture is already 0=closed, 1=open.
        eef[:, start + 9] = np.clip(eef[:, start + 9], 0, 1)
    eef = np.where(valid, eef, 0).astype(np.float32)
    if check_action_frame(action_frame) == "canonical":
        return eef20_to_canonical(eef, (XDOF_FRAME, XDOF_FRAME), valid)
    return eef, valid


def selected_leaves(config):
    """Select only the explicitly named leaves; never scan the shared data links."""
    root_value = get_cfg(config, "dataset_dir")
    if not root_value:
        raise ValueError("XDOF requires dataset_dir")
    root = Path(root_value)
    if (root / "meta" / "info.json").is_file():
        paths = [root]
    else:
        names = get_cfg(config, "leaves", DEFAULT_LEAVES)
        if not names or isinstance(names, str):
            raise ValueError("XDOF leaves must be a nonempty sequence of directory names")
        if any(Path(str(name)).name != str(name) or str(name) in (".", "..") for name in names):
            raise ValueError("XDOF leaves must be direct child directory names")
        paths = [root / str(name) for name in names]
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("XDOF leaves contain duplicate directories")
    for path in paths:
        for name in ("info.json", "semantic_segments.parquet"):
            if not (path / "meta" / name).is_file():
                raise FileNotFoundError(path / "meta" / name)
    return paths


class XDOFDetDataset(BBoxGroundingMixin, LeRobotV3Reader):
    """Three-view XDOF reader with the same grounding output as InternData-A1."""

    DATASET_NAME = "XDOFDet"
    ANCHOR_TRAJECTORY_START = True
    HEAD_CAMERA = "observation.images.head"
    LEFT_WRIST_CAMERA = "observation.images.left_wrist"
    RIGHT_WRIST_CAMERA = "observation.images.right_wrist"
    NEEDED_COLS = ("task_index", "observation.state", "observation.state_valid")
    CONFIG_KEYS = BBoxGroundingMixin.CONFIG_KEYS + (
        "normalization_stats_path",
        "pixel_traj_dir",
        "pixel_traj_coordinate_manifest",
        "traj_low_motion",
    )

    def __init__(self, dataset_dir, *, emit_subtask_traj=False, normalization_stats_path=None,
                 pixel_traj_dir=None, pixel_traj_coordinate_manifest=None, instruction_mode="subtask",
                 traj_horizon_chunks=(2, 3), traj_low_motion=None, action_frame="canonical", **kwargs):
        self.action_frame = check_action_frame(action_frame)
        self._xdof_emit_pixel_traj = bool(emit_subtask_traj)
        low_motion = traj_low_motion or {}
        self._xdof_low_motion = None
        if bool(low_motion.get("enabled", False)):
            self._xdof_low_motion = (
                float(low_motion.get("max_path_length_m", 0.03)),
                float(low_motion.get("max_displacement_m", 0.02)),
            )
            if not all(np.isfinite(value) and value >= 0 for value in self._xdof_low_motion):
                raise ValueError("traj_low_motion thresholds must be finite and nonnegative")
        xdof_horizon_chunks = tuple(float(value) for value in traj_horizon_chunks)
        if (
            len(xdof_horizon_chunks) != 2
            or xdof_horizon_chunks[0] <= 0
            or xdof_horizon_chunks[0] > xdof_horizon_chunks[1]
        ):
            raise ValueError(
                "XDOF traj_horizon_chunks must be [positive_min, max] with min <= max"
            )
        self._xdof_traj_horizon_chunks = xdof_horizon_chunks
        self._xdof_pixel_traj_dir = None
        self._xdof_pixel_traj_manifest = None
        if self._xdof_emit_pixel_traj:
            if not pixel_traj_dir:
                raise ValueError("XDOF pixel trajectories require pixel_traj_dir")
            if not pixel_traj_coordinate_manifest:
                raise ValueError(
                    "XDOF pixel trajectories require pixel_traj_coordinate_manifest"
                )
            root = Path(pixel_traj_dir)
            leaf_root = root / Path(dataset_dir).name
            self._xdof_pixel_traj_dir = leaf_root if leaf_root.is_dir() else root
            if not self._xdof_pixel_traj_dir.is_dir():
                raise FileNotFoundError(self._xdof_pixel_traj_dir)
            manifest_path = Path(pixel_traj_coordinate_manifest)
            if not manifest_path.is_file():
                raise FileNotFoundError(manifest_path)
            self._xdof_pixel_traj_manifest = _load_pixel_trajectory_manifest(
                str(manifest_path.resolve())
            )
        if kwargs.get("trim_csv") is not None:
            raise ValueError("XDOF box timestamps require untrimmed episodes")
        if instruction_mode not in ("subtask", "l1", "l1_l3"):
            raise ValueError("XDOF instruction_mode must be 'subtask', 'l1' or 'l1_l3'")
        self._xdof_instruction_mode = instruction_mode
        # The shared mixin still builds boxes and grounding metadata. In subtask
        # mode its prompt is only the raw L1 fallback, not an object-description
        # template. Keep the other readers' instruction contracts unchanged.
        if instruction_mode == "subtask":
            kwargs["task_template"] = "{task}"
        self.action_mode = "eef"
        self._source_stats_path = normalization_stats_path
        self._action_normalization_stats = None
        self._state_normalization_stats = None
        super().__init__(dataset_dir, emit_subtask_traj=False,
                         traj_horizon_chunks=xdof_horizon_chunks,
                         instruction_mode="l1" if instruction_mode == "subtask" else instruction_mode, **kwargs)

    def _pixel_trajectory_path(self, episode_index: int) -> Path:
        if self._xdof_pixel_traj_dir is None:
            raise RuntimeError("XDOF pixel trajectory directory is not configured")
        # Published XDOF chunks contain 1,000 global episodes each. Pixel
        # trajectories use the zero-padded chunk-local episode number.
        return self._xdof_pixel_traj_dir / f"{int(episode_index) % 1000:03d}.npy"

    def _pixel_trajectory_coordinate_size(self, episode_index: int) -> tuple[int, int]:
        if self._xdof_pixel_traj_manifest is None:
            raise RuntimeError("XDOF pixel trajectory coordinate manifest is not configured")
        start, end = self._xdof_pixel_traj_manifest["covered_episode_range"]
        if not start <= int(episode_index) < end:
            raise ValueError(
                f"XDOF episode {episode_index} is outside pixel trajectory manifest range "
                f"[{start}, {end})"
            )
        return self._xdof_pixel_traj_manifest["coordinate_sizes_by_episode"].get(
            int(episode_index),
            self._xdof_pixel_traj_manifest["default_coordinate_size"],
        )

    def _filter_episodes(self, eps_df):
        eps_df = super()._filter_episodes(eps_df)
        if not self._xdof_emit_pixel_traj:
            return eps_df
        present = eps_df["episode_index"].map(
            lambda value: self._pixel_trajectory_path(int(value)).is_file()
        )
        missing = int((~present).sum())
        if missing:
            logger.warning(
                "XDOFDet(%s): dropping %d/%d episodes without pixel trajectories",
                getattr(self, "_dataset_id", self._xdof_pixel_traj_dir.name),
                missing,
                len(eps_df),
            )
        return eps_df[present].reset_index(drop=True)

    def _subtask_trajectory_fields(self, episode_index: int, frame_index: int):
        time_steps, arms, waypoints = self._num_video_frames, 2, self._det_traj_num_waypoints
        source = np.zeros((time_steps, arms, waypoints, 2), dtype=np.float32)
        canvas = np.zeros_like(source)
        valid = np.zeros((time_steps, arms, waypoints), dtype=bool)
        render_valid = np.zeros_like(valid)
        fields = {
            "traj_2d_sequence": torch.from_numpy(source),
            "traj_canvas_sequence": torch.from_numpy(canvas),
            "traj_valid_sequence": torch.from_numpy(valid),
            "traj_render_valid_sequence": torch.from_numpy(render_valid),
            "traj_subtask_start_frame": frame_index,
            "traj_subtask_end_frame": frame_index,
        }
        if not self._xdof_emit_pixel_traj:
            return fields

        ep_local = self._det_ep_local_by_index[episode_index]
        valid_end = int(self._ep_valid_end[ep_local])
        active = _active_subgoal(self._subgoals_by_episode.get(episode_index, ()), frame_index)
        requested_mode = self._det_traj_horizon_mode
        horizon_mode = requested_mode
        if horizon_mode == "mixed":
            horizon_mode = (
                "subtask"
                if self._split == "train" and random.random() < self._det_traj_subtask_probability
                else "chunks"
            )
        horizon_chunks = None
        fallback = False
        use_subtask = horizon_mode == "subtask" and active is not None and frame_index < active.end_frame
        if use_subtask:
            later = [
                item.start_frame
                for item in self._subgoals_by_episode.get(episode_index, ())
                if item.start_frame > active.start_frame
            ]
            effective_end = min(active.end_frame, valid_end, min(later) if later else valid_end)
            if requested_mode == "mixed" and not subtask_covers_clip(
                frame_index, effective_end, valid_end, self._num_frames
            ):
                use_subtask, fallback = False, True
        if use_subtask:
            trajectory_text = active.text
        else:
            horizon_mode = "chunks"
            low, high = self._xdof_traj_horizon_chunks
            horizon_chunks = (
                1.0
                if fallback
                else random.uniform(low, high) if self._split == "train" and low < high else high
            )
            horizon_frames = max(1, int(round(self._num_frames * horizon_chunks)))
            effective_end = min(frame_index + horizon_frames, valid_end)
            trajectory_text = (
                "action chunk"
                if horizon_chunks == 1
                else f"{horizon_chunks:.2f} action chunks"
            )
        if (
            self._xdof_low_motion is not None
            and (horizon_chunks is None or horizon_chunks > 1.0)
            and self._current_chunk_is_low_motion(ep_local, frame_index, valid_end)
        ):
            # Later motion must not be prompted while the supervised chunk is idle.
            horizon_mode, horizon_chunks, trajectory_text = "chunks", 1.0, "action chunk"
            effective_end = min(effective_end, frame_index + self._num_frames)
        fields.update(
            traj_subtask_text=trajectory_text,
            traj_subtask_end_frame=int(effective_end),
            traj_horizon_chunks=horizon_chunks,
            traj_horizon_mode=horizon_mode,
        )
        if frame_index >= effective_end:
            return fields

        trajectory = _load_pixel_trajectory(str(self._pixel_trajectory_path(episode_index)))
        if len(trajectory) != valid_end:
            raise ValueError(
                f"XDOFDet({self._dataset_id}) episode {episode_index}: pixel trajectory has "
                f"{len(trajectory)} frames, expected {valid_end}"
            )
        normalized = trajectory[frame_index:effective_end].astype(np.float32, copy=True)
        coordinate_width, coordinate_height = self._pixel_trajectory_coordinate_size(
            episode_index
        )
        normalized[..., 0] /= float(coordinate_width)
        normalized[..., 1] /= float(coordinate_height)
        dense_length = len(normalized)
        source = np.zeros((time_steps, arms, dense_length, 2), dtype=np.float32)
        canvas = np.zeros_like(source)
        valid = np.zeros((time_steps, arms, dense_length), dtype=bool)
        render_valid = np.zeros_like(valid)
        actual_raw_len = min(self._num_frames, valid_end - frame_index)
        finite = np.isfinite(normalized).all(axis=-1)
        in_view = (
            finite
            & (normalized[..., 0] >= 0.0)
            & (normalized[..., 0] < 1.0)
            & (normalized[..., 1] >= 0.0)
            & (normalized[..., 1] < 1.0)
        )
        sanitized = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)
        for time_index, raw_offset in enumerate(self._video_sample_indices):
            if raw_offset >= actual_raw_len or raw_offset >= dense_length:
                continue
            source[time_index] = sanitized.transpose(1, 0, 2)
            canvas[time_index] = source_points_to_canvas(source[time_index], self._multiview)
            render_valid[time_index, :, raw_offset:] = finite[raw_offset:].T
            valid[time_index, :, raw_offset:] = in_view[raw_offset:].T
        fields["traj_2d_sequence"] = torch.from_numpy(source)
        fields["traj_canvas_sequence"] = torch.from_numpy(canvas)
        fields["traj_valid_sequence"] = torch.from_numpy(valid)
        fields["traj_render_valid_sequence"] = torch.from_numpy(render_valid)
        in_clip = np.arange(dense_length) < actual_raw_len
        attach_clean_future_fields(
            fields,
            {
                "traj_valid_sequence": torch.from_numpy(valid & in_clip),
                "traj_render_valid_sequence": torch.from_numpy(render_valid & in_clip),
            },
            CLEAN_FUTURE_TRAJ_KEYS,
        )
        return fields

    def _current_chunk_is_low_motion(self, ep_local: int, frame_index: int, valid_end: int) -> bool:
        """Whether both canonical TCPs stay within the low-motion thresholds for one chunk."""
        length = min(self._num_frames, valid_end - frame_index)
        if length < 2:
            return False
        row = self._eps_df.iloc[ep_local]
        table = self._load_data_table(int(row["data/chunk_index"]), int(row["data/file_index"]))
        window = table.slice(int(self._ep_data_row_offset[ep_local]) + frame_index, length).to_pandas()
        eef, valid = xdof_state_to_eef20(
            np.stack(window["observation.state"].values),
            np.stack(window["observation.state_valid"].values),
            "canonical",
        )
        max_path, max_displacement = self._xdof_low_motion
        for start in (0, 10):
            # Missing observations are not evidence of a stationary arm.
            if not valid[:, start : start + 3].all():
                return False
            points = eef[:, start : start + 3].astype(np.float64)
            path = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
            displacement = np.linalg.norm(points - points[:1], axis=1).max()
            if path > max_path or displacement > max_displacement:
                return False
        return True

    def _compress_rendered_trajectory_fields(self, sample: dict) -> None:
        """Restore the fixed collate contract after dense trajectories are painted."""
        source = sample["traj_2d_sequence"].detach().cpu().numpy()
        if source.shape[2] == self._det_traj_num_waypoints:
            return
        visible = sample["traj_valid_sequence"].detach().cpu().numpy().astype(bool)
        render = sample["traj_render_valid_sequence"].detach().cpu().numpy().astype(bool)
        shape = (source.shape[0], source.shape[1], self._det_traj_num_waypoints, 2)
        compact = np.zeros(shape, dtype=np.float32)
        compact_canvas = np.zeros_like(compact)
        compact_valid = np.zeros(shape[:-1], dtype=bool)
        compact_render = np.zeros_like(compact_valid)
        for time_index in range(source.shape[0]):
            for arm_index in range(source.shape[1]):
                points = source[time_index, arm_index, render[time_index, arm_index]]
                if not len(points):
                    continue
                sampled = resample_polyline(points, self._det_traj_num_waypoints)
                finite = np.isfinite(sampled).all(axis=1)
                compact[time_index, arm_index] = np.nan_to_num(
                    sampled, nan=0.0, posinf=0.0, neginf=0.0
                )
                compact_canvas[time_index, arm_index] = source_points_to_canvas(
                    compact[time_index, arm_index], self._multiview
                )
                compact_render[time_index, arm_index] = finite
                compact_valid[time_index, arm_index] = (
                    finite
                    & (sampled[:, 0] >= 0.0)
                    & (sampled[:, 0] < 1.0)
                    & (sampled[:, 1] >= 0.0)
                    & (sampled[:, 1] < 1.0)
                )
                if not visible[time_index, arm_index].any():
                    compact_valid[time_index, arm_index] = False
        sample["traj_2d_sequence"] = torch.from_numpy(compact)
        sample["traj_canvas_sequence"] = torch.from_numpy(compact_canvas)
        sample["traj_valid_sequence"] = torch.from_numpy(compact_valid)
        sample["traj_render_valid_sequence"] = torch.from_numpy(compact_render)

    def _getitem_impl(self, idx: int) -> dict:
        sample = super()._getitem_impl(idx)
        cues, rendered_prompt = input_frame_cues(sample), sample["prompt"]
        if self._xdof_emit_pixel_traj:
            self._compress_rendered_trajectory_fields(sample)
        if self._xdof_instruction_mode != "subtask":
            return sample
        episode = int(sample["bbox_episode_index"])
        frame = int(sample["bbox_frame_index"])
        # XDOF segment ends are exclusive; at a shared boundary the new
        # segment wins. Never carry a previous segment across a gap or borrow
        # a future segment before it starts.
        candidates = [
            segment for segment in self._subgoals_by_episode.get(episode, ())
            if segment.start_frame <= frame < segment.end_frame and segment.text.strip()
        ]
        active = max(candidates, key=lambda s: (s.start_frame, s.step_index)) if candidates else None
        instruction = active.text.strip() if active is not None else sample["prompt"]
        sample.update(
            prompt=instruction,
            task=instruction,
            instruction=instruction,
            subtask_text=active.text.strip() if active is not None else "",
            instruction_source="subtask" if active is not None else "task_fallback",
            instruction_subtask_start_frame=active.start_frame if active is not None else None,
            instruction_subtask_end_frame=active.end_frame if active is not None else None,
        )
        reapply_guidance_text(sample, self._det_visual_prompt, cues, rendered_prompt)
        return sample

    def _resolve_cameras(self, info):
        if info.get("robot_type") != "xdof_teleop":
            raise ValueError("XDOF reader requires robot_type=xdof_teleop")
        for key, width in (("observation.state", 62), ("observation.state_valid", 62)):
            if info.get("features", {}).get(key, {}).get("shape") != [width]:
                raise ValueError(f"XDOF requires {key} with width {width}")
        if self._xdof_emit_pixel_traj:
            head_shape = info.get("features", {}).get(self.HEAD_CAMERA, {}).get("shape", ())
            if len(head_shape) < 2 or int(head_shape[0]) <= 0 or int(head_shape[1]) <= 0:
                raise ValueError(f"XDOF requires a valid head image shape, got {head_shape}")
            self._det_head_height, self._det_head_width = int(head_shape[0]), int(head_shape[1])
        return super()._resolve_cameras(info)

    def _load_stats(self, info):
        if not self._normalize_mode or self._normalize_mode in ("none", "null"):
            return None
        if not self._source_stats_path or not Path(self._source_stats_path).is_file():
            raise FileNotFoundError("Run scripts/pretrain/compute_eef_stats.sh xdof before normalized training")
        check_stats_action_frame(self._source_stats_path, self.action_frame)
        stats = load_mode_stats(self._source_stats_path, "eef")
        if stats is None:
            raise ValueError(f"{self._source_stats_path} has no EEF statistics")
        for name, raw in (("action", stats), ("state", stats.get("_normalize_stats", stats))):
            setattr(self, f"_{name}_normalization_stats", materialize_eef_stats(
                raw, self._normalize_mode, dim=20, strict_minmax=False,
                source_hint=str(self._source_stats_path), force_rot6d_identity=True,
            ))
        self.normalization_stats_path = str(self._source_stats_path)
        return self._action_normalization_stats

    def _load_prompts(self):
        # PDE publishes task text as a column, rather than the pandas index
        # used by the generic LeRobot reader.
        table = pq.read_table(self._dataset_dir / "meta" / "tasks.parquet", columns=["task_index", "task"])
        self._task_idx_to_text = {
            int(row["task_index"]): str(row["task"] or "").strip()
            for row in table.to_pylist()
        }

    def _train_min_window_len(self):
        return 2

    def _n_supervised_action_steps(self, actual_raw_len):
        return max(0, actual_raw_len - 1)

    def _eef_window(self, win):
        return xdof_state_to_eef20(
            np.stack(win["observation.state"].values),
            np.stack(win["observation.state_valid"].values),
            self.action_frame,
        )

    def _action_20d(self, win):
        eef, valid = self._eef_window(win)
        action = np.concatenate([eef[1:], eef[-1:]])
        self._window_action_valid = np.concatenate([valid[1:], np.zeros_like(valid[-1:])])
        action = apply_normalization(action, self._action_normalization_stats, self._normalize_mode)
        return np.where(self._window_action_valid, action, 0)

    def _proprio_20d(self, win):
        eef, valid = self._eef_window(win.iloc[:1])
        self._window_proprio_valid = valid
        proprio = apply_normalization(eef, self._state_normalization_stats, self._normalize_mode)
        return np.where(valid, proprio, 0)

    def _finalize_action(self, action, actual_raw_len):
        output, mask = super()._finalize_action(action, actual_raw_len)
        dynamic = np.zeros_like(mask)
        n = min(len(output), len(self._window_action_valid))
        indices = self._unify_dst_index if self._unify else np.arange(20)
        dynamic[:n, indices] = self._window_action_valid[:n]
        return output, mask & dynamic

    def _finalize_proprio(self, proprio):
        output, mask = super()._finalize_proprio(proprio)
        dynamic = np.zeros_like(mask)
        indices = self._unify_state_dst_index if self._unify else np.arange(20)
        dynamic[:, indices] = self._window_proprio_valid
        return output, mask & dynamic

    @classmethod
    def from_config(cls, config, split="train"):
        missing = object()
        common = {"split": split}
        for key in cls.CONFIG_KEYS:
            value = get_cfg(config, key, missing)
            if value is not missing:
                common[key] = value
        paths = selected_leaves(config)
        # Explicit leaves must all load successfully; do not silently train a subset.
        buckets = [cls(str(path), dataset_id=path.name, **common) for path in paths]
        total_hours = get_cfg(config, "total_hours")
        if total_hours is not None:
            budget = float(total_hours)
            if not np.isfinite(budget) or budget <= 0:
                raise ValueError("total_hours must be positive")
            total = sum(bucket.effective_hours for bucket in buckets)
            if total > 0:
                for index, bucket in enumerate(buckets):
                    bucket._apply_effective_hour_budget(
                        budget * bucket.effective_hours / total, int(get_cfg(config, "seed", 42)) + index,
                    )
        return buckets[0] if len(buckets) == 1 else MultiLeRobotV3Reader(buckets)
