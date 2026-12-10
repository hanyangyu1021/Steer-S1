"""MimicGen Panda clips with stage-aligned bbox and trajectory grounding.

The processed dataset is split across geometry and semantics HDF5 files, while
the full EEF orientation remains in the corresponding raw MimicGen dataset.
This reader joins all three sources and exposes a single-arm EEF10 contract:

``[xyz(3), rotation_6d(6), gripper_openness(1)]``.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import h5py
import numpy as np
import torch
from PIL import Image

from steer_s1.dataloader.bases import BaseDataset
from steer_s1.dataloader.interndata_a1_det import (
    GroundingBox,
    anchored_trajectory_sequence,
    bbox_centers,
    build_bbox_sequence,
    collect_grounding_phrases,
    format_text_label,
    pad_spatial_condition_sequences,
    source_points_to_canvas,
    subtask_covers_clip,
)
from steer_s1.dataloader.transforms.multiview import (
    assemble_multiview_layout,
    crop_and_resize,
)
from steer_s1.dataloader.transforms.video import VideoColorJitter, color_jitter_enabled
from steer_s1.dataloader.utils.unify_action import (
    UNIFY_DIM,
    map_to_unify,
    parse_unify_spec,
    unmap_from_unify,
)
from steer_s1.dataloader.utils.visual_prompt import (
    CLEAN_FUTURE_BBOX_KEYS,
    CLEAN_FUTURE_TRAJ_KEYS,
    attach_clean_future_fields,
    build_visual_prompt_config,
    render_visual_prompts,
)


_CAMERAS = ("agentview", "robot0_eye_in_hand")
_DEFAULT_CAMERA_LAYOUT = ("agentview", "robot0_eye_in_hand", "missing")
_EXPECTED_BBOX_VERSION = "bbox-v2-no-msaa-no-gripper"

# These are the semantic stages produced by the current target-v1 annotations.
# Keeping full imperative text here is preferable to exposing opaque
# ``subtask_1`` labels or mechanically expanding event names such as grasp_2.
_STAGE_INSTRUCTIONS = {
    "coffee": (
        "grasp the coffee pod",
        "insert the coffee pod into the coffee machine",
    ),
    "coffee_preparation": (
        "grasp the mug",
        "place the mug under the coffee machine",
        "open the drawer",
        "grasp the coffee pod",
        "insert the coffee pod into the coffee machine",
    ),
    "hammer_cleanup": (
        "open the drawer",
        "grasp the hammer",
        "place the hammer in the drawer",
    ),
    "kitchen": (
        "turn on the stove",
        "grasp the pot",
        "place the pot on the stove",
        "grasp the bread",
        "place the bread in the pot",
        "move the pot to the serving region",
        "turn off the stove",
    ),
    "mug_cleanup": (
        "open the drawer",
        "grasp the mug",
        "place the mug in the drawer",
    ),
    "square": (
        "grasp the square nut",
        "place the square nut on the square peg",
    ),
    "stack": (
        "grasp the first cube",
        "stack the first cube on the second cube",
    ),
    "stack_three": (
        "grasp the first cube",
        "stack the first cube on the second cube",
        "grasp the third cube",
        "stack the third cube on the stacked cubes",
    ),
    "threading": (
        "grasp the needle",
        "insert the needle through the tripod",
    ),
    "three_piece_assembly": (
        "grasp the first assembly piece",
        "insert the first piece into the base",
        "grasp the second assembly piece",
        "attach the second piece to the first piece",
    ),
}


@dataclass(frozen=True)
class _Episode:
    task: str
    task_family: str
    demo: str
    geometry_path: Path
    semantics_path: Path
    raw_path: Path
    length: int
    fps: float
    image_size: int
    stages: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class _Window:
    episode_index: int
    start: int
    subtask_end: int
    stage_index: int


def _config_get(config, key: str, default=None):
    value = config.get(key, default)
    return default if value is None else value


def _decode_text(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _humanize(value: Any) -> str:
    return " ".join(str(value or "").replace("_", " ").split())


def stage_instruction(task_family: str, stage_index: int, stage: dict[str, Any]) -> str:
    """Return a stable natural-language instruction for one semantic stage."""

    known = _STAGE_INSTRUCTIONS.get(task_family, ())
    if 0 <= stage_index < len(known):
        return known[stage_index]
    target = _humanize(stage.get("target")) or "target object"
    signal = _humanize(stage.get("signal"))
    if signal:
        return f"{signal} the {target}"
    return f"manipulate the {target}"


def panda_gripper_openness(qpos: np.ndarray, open_width: float = 0.08) -> np.ndarray:
    """Convert mirrored Panda finger joints to ``1=open, 0=closed``."""

    values = np.asarray(qpos, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(f"Panda gripper qpos must have shape (N, 2), got {values.shape}")
    if not np.isfinite(values).all() or open_width <= 0:
        raise ValueError("Panda gripper qpos and open_width must be finite")
    return np.clip((values[:, 0] - values[:, 1]) / float(open_width), 0.0, 1.0)


def _quat_xyzw_to_rotation_6d(quaternion: np.ndarray) -> np.ndarray:
    """Convert normalized xyzw quaternions without a scipy runtime dependency."""

    values = np.asarray(quaternion, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError(f"EEF quaternion must have shape (N, 4), got {values.shape}")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(values).all() or (norms <= 1e-8).any():
        raise ValueError("EEF quaternions must be finite and nonzero")
    x, y, z, w = (values / norms).T
    first_column = np.column_stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + z * w),
            2.0 * (x * z - y * w),
        )
    )
    second_column = np.column_stack(
        (
            2.0 * (x * y - z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + x * w),
        )
    )
    return np.concatenate((first_column, second_column), axis=1).astype(np.float32)


def stitch_future_traces(
    traces: np.ndarray,
    valid: np.ndarray,
    *,
    image_size: float,
) -> np.ndarray:
    """Fuse overlapping fixed-camera traces into one normalized path."""

    points = np.asarray(traces, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool)
    if points.ndim != 3 or points.shape[-1] != 2 or mask.shape != points.shape[:-1]:
        raise ValueError(
            f"Expected traces (N,H,2) and matching valid mask, got {points.shape} and {mask.shape}"
        )
    if not np.isfinite(image_size) or image_size <= 0:
        raise ValueError("image_size must be positive and finite")
    candidates: list[list[np.ndarray]] = [[] for _ in range(len(points))]
    for source_index in range(len(points)):
        for offset in np.flatnonzero(mask[source_index]):
            target_index = source_index + int(offset)
            if target_index >= len(points):
                break
            point = points[source_index, offset]
            if np.isfinite(point).all():
                candidates[target_index].append(point / float(image_size))
    path = np.full((len(points), 2), np.nan, dtype=np.float32)
    for index, votes in enumerate(candidates):
        if votes:
            path[index] = np.median(np.stack(votes), axis=0)
    finite = np.isfinite(path).all(axis=1)
    if finite.any():
        known = np.flatnonzero(finite)
        target = np.arange(len(path))
        for axis in range(2):
            path[:, axis] = np.interp(target, known, path[known, axis])
    return path


class MimicGenDetDataset(BaseDataset):
    """Stage-aligned MimicGen Panda dataset with visual prompts and EEF80."""

    @classmethod
    def from_config(cls, config, split: str = "train"):
        normalize_mode = _config_get(config, "normalize_mode")
        if isinstance(normalize_mode, str) and normalize_mode.lower() in ("", "none", "null"):
            normalize_mode = None
        return cls(
            dataset_dir=_config_get(config, "dataset_dir"),
            raw_dataset_dir=_config_get(config, "raw_dataset_dir"),
            manifest_path=_config_get(config, "manifest_path"),
            index_path=_config_get(config, "index_path"),
            build_index_on_init=bool(
                _config_get(config, "build_index_on_init", False)
            ),
            split=split,
            val_fraction=float(_config_get(config, "val_fraction", 0.0)),
            split_seed=int(_config_get(config, "split_seed", 42)),
            tasks=_config_get(config, "tasks"),
            max_episodes=_config_get(config, "max_episodes"),
            num_frames=int(_config_get(config, "num_frames", 33)),
            video_stride=int(_config_get(config, "video_stride", 4)),
            window_stride=int(_config_get(config, "window_stride", 2)),
            height=int(_config_get(config, "height", 384)),
            width=int(_config_get(config, "width", 320)),
            multiview=bool(_config_get(config, "multiview", True)),
            camera_layout=_config_get(config, "camera_layout", _DEFAULT_CAMERA_LAYOUT),
            bbox_views=_config_get(config, "bbox_views", ("agentview",)),
            max_boxes_per_view=int(_config_get(config, "max_boxes_per_view", 1)),
            traj_num_waypoints=int(_config_get(config, "traj_num_waypoints", 10)),
            traj_horizon_mode=str(_config_get(config, "traj_horizon_mode", "subtask")),
            traj_horizon_chunks=_config_get(config, "traj_horizon_chunks", (1, 2.5)),
            traj_subtask_probability=float(
                _config_get(config, "traj_subtask_probability", 0.5)
            ),
            spatial_condition_augment=bool(
                _config_get(config, "spatial_condition_augment", True)
            ),
            traj_keypoint_range=_config_get(config, "traj_keypoint_range", (2, 4)),
            traj_noise_range=_config_get(config, "traj_noise_range", (0.01, 0.02)),
            traj_keypoint_probability=float(
                _config_get(config, "traj_keypoint_probability", 0.0)
            ),
            bbox_jitter_fraction=float(
                _config_get(config, "bbox_jitter_fraction", 0.05)
            ),
            point_jitter_fraction=float(
                _config_get(config, "point_jitter_fraction", 0.05)
            ),
            visual_prompt=_config_get(config, "visual_prompt"),
            color_jitter=_config_get(config, "color_jitter"),
            unify_action=bool(_config_get(config, "unify_action", True)),
            unify_action_map=_config_get(config, "unify_action_map", ("0-9",)),
            gripper_open_width=float(_config_get(config, "gripper_open_width", 0.08)),
            normalize_mode=normalize_mode,
        )

    def __init__(
        self,
        dataset_dir: str,
        raw_dataset_dir: str,
        *,
        manifest_path: Optional[str] = None,
        index_path: Optional[str] = None,
        build_index_on_init: bool = True,
        split: str = "train",
        val_fraction: float = 0.0,
        split_seed: int = 42,
        tasks: Optional[Sequence[str]] = None,
        max_episodes: Optional[int] = None,
        num_frames: int = 33,
        video_stride: int = 4,
        window_stride: int = 2,
        height: int = 384,
        width: int = 320,
        multiview: bool = True,
        camera_layout: Sequence[str] = _DEFAULT_CAMERA_LAYOUT,
        bbox_views: Sequence[str] = ("agentview",),
        max_boxes_per_view: int = 1,
        traj_num_waypoints: int = 10,
        traj_horizon_mode: str = "subtask",
        traj_horizon_chunks: Sequence[float] = (1, 2.5),
        traj_subtask_probability: float = 0.5,
        spatial_condition_augment: bool = True,
        traj_keypoint_range: Sequence[int] = (2, 4),
        traj_noise_range: Sequence[float] = (0.01, 0.02),
        traj_keypoint_probability: float = 0.0,
        bbox_jitter_fraction: float = 0.05,
        point_jitter_fraction: float = 0.05,
        visual_prompt: Optional[Any] = None,
        color_jitter: Optional[Any] = None,
        unify_action: bool = True,
        unify_action_map: Sequence[Any] = ("0-9",),
        gripper_open_width: float = 0.08,
        normalize_mode: Optional[str] = None,
    ):
        super().__init__()
        if split not in ("train", "val"):
            raise ValueError(f"split must be train or val, got {split!r}")
        if normalize_mode is not None:
            raise ValueError(
                "MimicGen EEF stats are not prepared yet; use normalize_mode=null"
            )
        if num_frames < 2 or video_stride < 1 or window_stride < 1:
            raise ValueError("num_frames >= 2 and positive video/window strides are required")
        if height % 32 or width % 32:
            raise ValueError("MimicGen output height and width must be divisible by 32")
        if max_boxes_per_view < 1 or traj_num_waypoints < 2:
            raise ValueError("max_boxes_per_view >= 1 and traj_num_waypoints >= 2 are required")
        if not 0 <= val_fraction < 1:
            raise ValueError("val_fraction must lie in [0,1)")
        if not multiview and tuple(camera_layout) != _DEFAULT_CAMERA_LAYOUT:
            raise ValueError("camera_layout only applies when multiview=true")
        if multiview and len(tuple(camera_layout)) != 3:
            raise ValueError("MimicGen multiview camera_layout must have three slots")
        bbox_view_set = frozenset(str(camera) for camera in bbox_views)
        unknown_bbox_views = bbox_view_set.difference(_CAMERAS)
        if unknown_bbox_views:
            raise ValueError(
                f"Unsupported MimicGen bbox views: {sorted(unknown_bbox_views)}"
            )

        self.dataset_dir = Path(dataset_dir)
        self.raw_dataset_dir = Path(raw_dataset_dir)
        self.split = split
        self.num_frames = int(num_frames)
        self.num_action_steps = self.num_frames - 1
        self.video_stride = int(video_stride)
        self.window_stride = int(window_stride)
        self._video_sample_indices = tuple(range(0, self.num_frames, self.video_stride))
        self.height = int(height)
        self.width = int(width)
        self.multiview = bool(multiview)
        self.camera_layout = tuple(camera_layout)
        self.bbox_views = bbox_view_set
        self.max_boxes_per_view = int(max_boxes_per_view)
        self.traj_num_waypoints = int(traj_num_waypoints)
        self.spatial_condition_augment = bool(spatial_condition_augment) and split == "train"
        self.traj_keypoint_range = tuple(int(value) for value in traj_keypoint_range)
        self.traj_noise_range = tuple(float(value) for value in traj_noise_range)
        self.traj_keypoint_probability = float(traj_keypoint_probability)
        self.bbox_jitter_fraction = float(bbox_jitter_fraction)
        self.point_jitter_fraction = float(point_jitter_fraction)
        self.gripper_open_width = float(gripper_open_width)
        self._visual_prompt = build_visual_prompt_config(visual_prompt, split=split)

        if len(self.traj_keypoint_range) != 2:
            raise ValueError("traj_keypoint_range must contain [min,max]")
        if len(self.traj_noise_range) != 2:
            raise ValueError("traj_noise_range must contain [min,max]")
        if not 0 <= self.traj_keypoint_probability <= 1:
            raise ValueError("traj_keypoint_probability must lie in [0,1]")
        if self.bbox_jitter_fraction < 0 or self.point_jitter_fraction < 0:
            raise ValueError("bbox and point jitter must be nonnegative")
        if traj_horizon_mode not in ("subtask", "chunks", "mixed"):
            raise ValueError("traj_horizon_mode must be 'subtask', 'chunks', or 'mixed'")
        horizon_chunks = tuple(float(value) for value in traj_horizon_chunks)
        if len(horizon_chunks) != 2 or horizon_chunks[0] <= 0 or horizon_chunks[0] > horizon_chunks[1]:
            raise ValueError("traj_horizon_chunks must be [positive_min, max] with min <= max")
        if not 0.0 <= float(traj_subtask_probability) <= 1.0:
            raise ValueError("traj_subtask_probability must lie in [0,1]")
        self.traj_horizon_mode = traj_horizon_mode
        self.traj_horizon_chunks = horizon_chunks
        self.traj_subtask_probability = float(traj_subtask_probability)

        self._color_jitter = None
        if color_jitter_enabled(color_jitter) and split == "train":
            get = color_jitter.get if hasattr(color_jitter, "get") else lambda _key, default: default
            self._color_jitter = VideoColorJitter(
                brightness=float(get("brightness", 0.2)),
                contrast=float(get("contrast", 0.2)),
                saturation=float(get("saturation", 0.2)),
                hue=float(get("hue", 0.0)),
            )

        self._unify_dst_index = None
        if unify_action:
            self._unify_dst_index = parse_unify_spec(unify_action_map, UNIFY_DIM)
            if len(self._unify_dst_index) != 10:
                raise ValueError("MimicGen EEF10 requires a ten-dimension unify_action_map")
            self._action_dim = UNIFY_DIM
        else:
            self._action_dim = 10

        manifest = (
            Path(manifest_path)
            if manifest_path
            else self.dataset_dir
            / "manifests/core_10pct_seed20261014/panda_ready_episodes_v2.json"
        )
        payload = json.loads(manifest.read_text())
        if payload.get("state") != "complete" or payload.get("bbox_version") != _EXPECTED_BBOX_VERSION:
            raise ValueError(f"Unsupported or incomplete MimicGen manifest: {manifest}")
        records = list(payload.get("episodes", ()))
        if tasks:
            accepted = {str(task) for task in tasks}
            records = [
                record
                for record in records
                if record["task"] in accepted or record["task_family"] in accepted
            ]
        if max_episodes is not None:
            records = records[: int(max_episodes)]
        records = self._split_records(records, val_fraction, split_seed)
        if not records:
            raise ValueError(f"No MimicGen episodes selected for split={split}")

        prepared_by_key = None
        if index_path:
            prepared_path = Path(index_path)
            if not prepared_path.is_file():
                if not build_index_on_init:
                    raise FileNotFoundError(
                        f"MimicGen index missing: {prepared_path}. Run "
                        "scripts/prepare_mimicgen_det_index.py first."
                    )
            else:
                prepared = json.loads(prepared_path.read_text())
                if (
                    prepared.get("version") != 1
                    or prepared.get("bbox_version") != _EXPECTED_BBOX_VERSION
                ):
                    raise ValueError(f"Unsupported or stale MimicGen index: {prepared_path}")
                prepared_by_key = {
                    (entry["task"], entry["demo"]): entry
                    for entry in prepared.get("episodes", ())
                }

        self._episodes: list[_Episode] = []
        self._windows: list[_Window] = []
        total_frames = 0
        for record in records:
            if prepared_by_key is None:
                episode, windows = self._load_episode_index(record)
            else:
                key = (record["task"], record["demo"])
                if key not in prepared_by_key:
                    raise ValueError(
                        f"MimicGen index does not cover manifest episode {key[0]}/{key[1]}"
                    )
                episode, windows = self._load_prepared_episode(prepared_by_key[key])
            local_index = len(self._episodes)
            self._episodes.append(episode)
            self._windows.extend(
                _Window(local_index, window.start, window.subtask_end, window.stage_index)
                for window in windows
            )
            total_frames += episode.length
        if not self._windows:
            raise ValueError("MimicGen manifest produced no stage-aligned grounded windows")
        self._effective_hours = sum(
            episode.length / episode.fps for episode in self._episodes
        ) / 3600.0
        print(
            f"MimicGenDetDataset: {len(self._episodes)} episodes, {total_frames} frames, "
            f"{len(self._windows)} grounded windows ({split})"
        )

    def _split_records(self, records: list[dict], val_fraction: float, split_seed: int):
        if not val_fraction:
            return records
        selected = []
        threshold = int(val_fraction * (1 << 64))
        for record in records:
            key = f"{split_seed}:{record['task']}:{record['demo']}".encode()
            value = int.from_bytes(hashlib.sha1(key).digest()[:8], "little")
            is_val = value < threshold
            if is_val == (self.split == "val"):
                selected.append(record)
        return selected

    def _load_prepared_episode(self, entry: dict) -> tuple[_Episode, list[_Window]]:
        task = str(entry["task"])
        demo = str(entry["demo"])
        episode = _Episode(
            task=task,
            task_family=str(entry["task_family"]),
            demo=demo,
            geometry_path=self.dataset_dir / task / f"{demo}.hdf5",
            semantics_path=self.dataset_dir / task / "semantics" / f"{demo}.hdf5",
            raw_path=self.raw_dataset_dir / f"{task}.hdf5",
            length=int(entry["length"]),
            fps=float(entry["fps"]),
            image_size=int(entry["image_size"]),
            stages=tuple(entry["stages"]),
        )
        windows = [
            _Window(
                -1,
                int(values[0]),
                int(values[1]),
                int(values[2]),
            )
            for values in entry["windows"]
        ]
        return episode, windows

    def _load_episode_index(self, record: dict) -> tuple[_Episode, list[_Window]]:
        task = str(record["task"])
        demo = str(record["demo"])
        geometry_path = self.dataset_dir / task / f"{demo}.hdf5"
        semantics_path = self.dataset_dir / task / "semantics" / f"{demo}.hdf5"
        raw_path = self.raw_dataset_dir / f"{task}.hdf5"
        for path in (geometry_path, semantics_path, raw_path):
            if not path.is_file():
                raise FileNotFoundError(f"MimicGen join source missing: {path}")

        with h5py.File(geometry_path, "r") as geometry, h5py.File(
            semantics_path, "r"
        ) as semantics:
            length = int(geometry["actions"].shape[0])
            semantics_length = int(semantics["subtask_id"].shape[0])
            if semantics_length != length:
                raise ValueError(
                    f"MimicGen join length mismatch for {task}/{demo}: "
                    f"geometry={length}, semantics={semantics_length}"
                )
            if _decode_text(semantics.attrs.get("version", "")) != "target-v1":
                raise ValueError(f"Unsupported semantics version in {semantics_path}")
            if _decode_text(semantics.attrs.get("bbox_version", "")) != _EXPECTED_BBOX_VERSION:
                raise ValueError(f"Unsupported bbox version in {semantics_path}")
            stages = tuple(json.loads(_decode_text(semantics.attrs["stages"])))
            segments = np.asarray(semantics["subtask_segments"][:], dtype=np.int64)
            bbox_valid = np.asarray(
                semantics["agentview/target_bbox_valid"][:], dtype=bool
            )
            trace_valid = np.asarray(
                geometry["agentview/future_trace_valid"][:], dtype=bool
            )
            fps = float(geometry.attrs["fps"])
            image_size = int(geometry.attrs["image_size"])

        if segments.shape != (len(stages), 2):
            raise ValueError(
                f"subtask_segments/stages mismatch in {semantics_path}: "
                f"{segments.shape} versus {len(stages)}"
            )
        windows = []
        for stage_index, (start, end) in enumerate(segments):
            start, end = max(0, int(start)), min(length, int(end))
            if end - start < 2:
                continue
            for frame in range(start, end - 1, self.window_stride):
                if bbox_valid[frame] and int(trace_valid[frame].sum()) >= 2:
                    windows.append(_Window(-1, frame, end, stage_index))
        episode = _Episode(
            task=task,
            task_family=str(record["task_family"]),
            demo=demo,
            geometry_path=geometry_path,
            semantics_path=semantics_path,
            raw_path=raw_path,
            length=length,
            fps=fps,
            image_size=image_size,
            stages=stages,
        )
        return episode, windows

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def normalization_stats(self):
        return None

    @property
    def effective_hours(self) -> float:
        return self._effective_hours

    def denormalize_action(self, action) -> np.ndarray:
        values = np.asarray(action)
        if self._unify_dst_index is not None:
            values = unmap_from_unify(values, self._unify_dst_index)
        return values.copy()

    def __len__(self) -> int:
        return len(self._windows)

    def _read_eef10(self, raw_demo, start: int, end: int) -> np.ndarray:
        position = np.asarray(raw_demo["obs/robot0_eef_pos"][start:end], dtype=np.float64)
        quaternion = np.asarray(raw_demo["obs/robot0_eef_quat"][start:end], dtype=np.float64)
        gripper = panda_gripper_openness(
            raw_demo["obs/robot0_gripper_qpos"][start:end],
            self.gripper_open_width,
        )
        return np.concatenate(
            (
                position,
                _quat_xyzw_to_rotation_6d(quaternion),
                gripper[:, None],
            ),
            axis=-1,
        ).astype(np.float32)

    def _trajectory_fields(self, geometry, start: int, end: int, augment: bool):
        traces = geometry["agentview/future_trace"][start:end]
        trace_valid = geometry["agentview/future_trace_valid"][start:end]
        path = stitch_future_traces(
            traces,
            trace_valid,
            image_size=float(geometry.attrs["image_size"]),
        )
        sequence, suffix_valid = anchored_trajectory_sequence(
            path,
            self._video_sample_indices,
            self.traj_num_waypoints,
            augment=augment,
            keypoint_range=self.traj_keypoint_range,
            noise_range=self.traj_noise_range,
            keypoint_probability=self.traj_keypoint_probability,
        )
        source = np.zeros(
            (len(self._video_sample_indices), 2, self.traj_num_waypoints, 2),
            dtype=np.float32,
        )
        valid = np.zeros(source.shape[:-1], dtype=bool)
        render_valid = np.zeros_like(valid)
        source[:, 0] = sequence
        render_valid[:, 0] = suffix_valid
        in_frame = (
            np.isfinite(sequence).all(axis=-1)
            & (sequence >= 0.0).all(axis=-1)
            & (sequence < 1.0).all(axis=-1)
        )
        valid[:, 0] = suffix_valid & in_frame
        return {
            "traj_2d_sequence": torch.from_numpy(source),
            "traj_canvas_sequence": torch.from_numpy(
                source_points_to_canvas(source, self.multiview)
            ),
            "traj_valid_sequence": torch.from_numpy(valid),
            "traj_render_valid_sequence": torch.from_numpy(render_valid),
        }

    def _trajectory_end(self, window: _Window, episode: _Episode) -> tuple[str, int]:
        """Subtask runs to the stage end; chunks span the episode. Like InternData,
        a mixed-mode stage shorter than the clip falls back to exactly 1 chunk."""
        mode = self.traj_horizon_mode
        if mode == "mixed":
            mode = (
                "subtask"
                if self.split == "train" and random.random() < self.traj_subtask_probability
                else "chunks"
            )
        if mode == "subtask":
            if self.traj_horizon_mode == "subtask" or subtask_covers_clip(
                window.start, window.subtask_end, episode.length, self.num_frames
            ):
                return mode, window.subtask_end
            chunks = 1.0
        else:
            low, high = self.traj_horizon_chunks
            chunks = random.uniform(low, high) if self.split == "train" and low < high else high
        horizon_frames = max(1, int(round(self.num_frames * chunks)))
        return "chunks", min(window.start + horizon_frames, episode.length)

    def __getitem__(self, index: int) -> dict:
        if not 0 <= index < len(self):
            raise IndexError(index)
        window = self._windows[index]
        episode = self._episodes[window.episode_index]
        # Clips cross stage boundaries; only the episode end truncates them.
        actual_end = min(window.start + self.num_frames, episode.length)
        actual_len = actual_end - window.start
        traj_mode, traj_end = self._trajectory_end(window, episode)
        if actual_len < 2:
            raise IndexError(f"MimicGen window {index} has no action target")
        stage = episode.stages[window.stage_index]
        instruction = stage_instruction(
            episode.task_family,
            window.stage_index,
            stage,
        )
        stage_phrases = [_humanize(item.get("target")) or "target object" for item in episode.stages]
        target_phrase = stage_phrases[window.stage_index]

        with h5py.File(episode.geometry_path, "r") as geometry, h5py.File(
            episode.semantics_path, "r"
        ) as semantics, h5py.File(episode.raw_path, "r") as raw:
            raw_demo = raw[f"data/{episode.demo}"]
            eef10 = self._read_eef10(raw_demo, window.start, actual_end)
            if len(eef10) != actual_len:
                raise ValueError(
                    f"Raw/processed length mismatch for {episode.task}/{episode.demo}: "
                    f"expected {actual_len} joined rows, got {len(eef10)}"
                )
            if actual_len < self.num_frames:
                eef10 = np.concatenate(
                    (
                        eef10,
                        np.repeat(eef10[-1:], self.num_frames - actual_len, axis=0),
                    ),
                    axis=0,
                )
            dim_mask = np.ones(10, dtype=bool)
            if self._unify_dst_index is not None:
                eef10, dim_mask = map_to_unify(
                    eef10,
                    self._unify_dst_index,
                    UNIFY_DIM,
                )

            stage_ids = np.asarray(semantics["subtask_id"][window.start : actual_end])
            images = []
            boxes_by_frame = {}
            for offset in self._video_sample_indices:
                real_offset = min(offset, actual_len - 1)
                frame = window.start + real_offset
                frames_by_camera = {
                    camera: Image.fromarray(
                        np.asarray(geometry[f"{camera}/rgb"][frame], dtype=np.uint8)
                    )
                    for camera in _CAMERAS
                }
                if self.multiview:
                    images.append(
                        assemble_multiview_layout(
                            frames_by_camera,
                            list(self.camera_layout),
                            self.height,
                            self.width,
                        )
                    )
                else:
                    images.append(
                        crop_and_resize(
                            frames_by_camera["agentview"],
                            self.height,
                            self.width,
                        )
                    )
                if offset >= actual_len:
                    continue
                # Frames past the stage boundary box the next stage's target.
                frame_phrase = stage_phrases[int(stage_ids[offset])]
                view_boxes = []
                for camera in _CAMERAS:
                    if camera not in self.bbox_views:
                        view_boxes.append(())
                        continue
                    valid = bool(semantics[f"{camera}/target_bbox_valid"][frame])
                    box = np.asarray(
                        semantics[f"{camera}/target_bbox"][frame],
                        dtype=np.float32,
                    )
                    boxes = ()
                    if (
                        valid
                        and box.shape == (4,)
                        and np.isfinite(box).all()
                        and 0 <= box[0] < box[2] <= episode.image_size
                        and 0 <= box[1] < box[3] <= episode.image_size
                    ):
                        normalized = box / float(episode.image_size)
                        boxes = (
                            GroundingBox(
                                phrase=frame_phrase,
                                xyxy=tuple(float(value) for value in normalized),
                                confidence=1.0,
                            ),
                        )
                    view_boxes.append(boxes)
                boxes_by_frame[(window.episode_index, frame)] = (
                    view_boxes[0],
                    view_boxes[1],
                    (),
                )

            trajectory_fields = self._trajectory_fields(
                geometry, window.start, traj_end, self.spatial_condition_augment
            )
            attach_clean_future_fields(
                trajectory_fields,
                self._trajectory_fields(geometry, window.start, actual_end, False),
                CLEAN_FUTURE_TRAJ_KEYS,
            )

        if self._color_jitter is not None:
            images = self._color_jitter.apply({"video": images})["video"]
        video_mask = torch.tensor(
            [offset < actual_len for offset in self._video_sample_indices],
            dtype=torch.bool,
        )
        time_valid = torch.tensor(
            [(step + 1) < actual_len for step in range(self.num_action_steps)],
            dtype=torch.bool,
        )
        action_mask = time_valid[:, None] & torch.from_numpy(dim_mask)[None, :]
        proprio_mask = torch.from_numpy(dim_mask)[None, :].clone()
        sequence_fields = build_bbox_sequence(
            boxes_by_frame,
            window.episode_index,
            window.start,
            self._video_sample_indices,
            self.max_boxes_per_view,
            self.multiview,
            bbox_jitter_fraction=(
                self.bbox_jitter_fraction if self.spatial_condition_augment else 0.0
            ),
            point_jitter_fraction=(
                self.point_jitter_fraction if self.spatial_condition_augment else 0.0
            ),
        )
        anchor_boxes = boxes_by_frame[(window.episode_index, window.start)]
        grounding_phrases = collect_grounding_phrases(anchor_boxes)
        bbox = sequence_fields["bbox_sequence"][0]
        bbox_canvas = sequence_fields["bbox_canvas_sequence"][0]
        bbox_valid = sequence_fields["bbox_valid_sequence"][0]
        bbox_phrase = sequence_fields["bbox_phrase_sequence"][0]
        sample = {
            "video": images,
            "vace_video": None,
            "first_frame_image": [images[0]],
            "video_mask": video_mask,
            "action": torch.from_numpy(eef10[1 : self.num_frames]),
            "action_mask": action_mask,
            "proprio": torch.from_numpy(eef10[:1]),
            "proprio_mask": proprio_mask,
            "prompt": instruction,
            "task": instruction,
            "instruction": instruction,
            "subtask_text": instruction,
            "prompt_source": "semantics.stages",
            "grounding_text": "; ".join(grounding_phrases),
            "grounding_phrases": grounding_phrases,
            "text_label": format_text_label(anchor_boxes),
            "bbox": bbox,
            "bbox_canvas": bbox_canvas,
            "bbox_valid": bbox_valid,
            "bbox_confidence": sequence_fields["bbox_confidence_sequence"][0],
            "bbox_phrase": bbox_phrase,
            "point": torch.from_numpy(
                bbox_centers(bbox.numpy(), bbox_valid.numpy())
            ),
            "point_canvas": torch.from_numpy(
                bbox_centers(bbox_canvas.numpy(), bbox_valid.numpy())
            ),
            "point_valid": bbox_valid.clone(),
            "point_phrase": bbox_phrase,
            "point_source": "bbox_center",
            "episode_index": window.episode_index,
            "episode_id": f"{episode.task}/{episode.demo}",
            "episode_path": str(episode.geometry_path),
            "raw_episode_path": str(episode.raw_path),
            "task_name": episode.task_family,
            "active_arm": "left",
            "start_frame": window.start,
            "end_frame": actual_end,
            "episode_length": episode.length,
            "stage_index": window.stage_index,
            "target_name": target_phrase,
            "traj_horizon_mode": traj_mode,
            "traj_horizon_steps": traj_end - window.start - 1,
            "traj_horizon_end_frame": traj_end,
            "action_source": "raw.obs.achieved_eef",
            **sequence_fields,
            **trajectory_fields,
        }
        if self.spatial_condition_augment and (self.bbox_jitter_fraction > 0 or self.point_jitter_fraction > 0):
            attach_clean_future_fields(
                sample,
                build_bbox_sequence(
                    boxes_by_frame,
                    window.episode_index,
                    window.start,
                    self._video_sample_indices,
                    self.max_boxes_per_view,
                    self.multiview,
                ),
                CLEAN_FUTURE_BBOX_KEYS,
            )
        sample = pad_spatial_condition_sequences(sample, sample["video_mask"])
        render_visual_prompts(sample, self._visual_prompt, multiview=self.multiview)
        return sample


__all__ = [
    "MimicGenDetDataset",
    "panda_gripper_openness",
    "stage_instruction",
    "stitch_future_traces",
]
