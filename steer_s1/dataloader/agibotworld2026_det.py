"""AgiBotWorld 2026 grounding reader with corrected G2 EEF supervision.

The published canonical state labels the arm poses as root-frame poses, but
G2 recordings actually retain arm-base-local poses.  This reader joins those
poses with the raw waist/head calibration once, writes a compact geometry
cache, and then exposes the same EEF20 + bbox/trajectory contract as the other
OpenWAM detection datasets.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import math
import os
import pickle
import random
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from steer_s1.dataloader.bases import LeRobotV3Reader
from steer_s1.dataloader.bases.multi_lerobot_v3_reader import MultiLeRobotV3Reader
from steer_s1.dataloader.interndata_a1_det import (
    BBoxGroundingMixin,
    _active_subgoal,
    source_points_to_canvas,
    subtask_covers_clip,
)
from steer_s1.dataloader.transforms.normalize import load_mode_stats
from steer_s1.dataloader.utils import get_cfg
from steer_s1.dataloader.utils.visual_prompt import (
    CLEAN_FUTURE_TRAJ_KEYS,
    attach_clean_future_fields,
    input_frame_cues,
    reapply_guidance_text,
)
from steer_s1.dataloader.utils.action_frame import (
    AGIBOT_FRAME,
    check_action_frame,
    check_stats_action_frame,
    eef20_to_canonical,
)
from steer_s1.dataloader.utils.normalization import apply_normalization, materialize_eef_stats


logger = logging.getLogger(__name__)

_CACHE_VERSION = "agibotworld2026-g2-v1"
_SEMANTIC_CACHE_VERSION = "agibotworld2026-semantic-v1"
_CANONICAL_STATE_WIDTH = 62
_RAW_STATE_WIDTH = 162
_RAW_ACTION_WIDTH = 40
_LEFT_APERTURE_INDEX = 30
_RIGHT_APERTURE_INDEX = 52
_TCP_OFFSET_METRES = 0.23
DEFAULT_LEAF_MANIFEST = "agibotworld2026_canonical_v30.json"
_SUPPORTED_MANIFEST_SOURCE_SCHEMAS = frozenset(
    (
        ("g2a_state162_action40", 162, 40),
        ("g2a_state169_action40", 169, 40),
        ("g2a_state193_action44", 193, 44),
    )
)
_BASE_ONLY_SUBTASK_RE = re.compile(
    r"^(?:"
    r"(?:move|push|pull|drive) (?:the )?(?:shopping )?cart"
    r"(?:$| (?:to|toward|through|into|from|side)\b)"
    r"|navigate\b"
    r"|(?:move|reposition) (?:the )?robot"
    r"(?:$| (?:to|toward|forward|backward|left|right|base)\b)"
    r")",
    re.IGNORECASE,
)


def _stack_list_column(table: pa.Table, name: str, width: int, dtype=np.float32) -> np.ndarray:
    column = table[name].combine_chunks()
    if column.null_count:
        raise ValueError(f"{name} contains null vectors")
    if not (pa.types.is_list(column.type) or pa.types.is_fixed_size_list(column.type)):
        raise ValueError(f"{name} must be a list column, got {column.type}")
    values = np.asarray(column.values.to_numpy(zero_copy_only=False), dtype=dtype).reshape(len(column), -1)
    if values.shape != (len(table), width):
        raise ValueError(f"{name} must have shape ({len(table)}, {width}), got {values.shape}")
    return values


def _axis_rotation(axis: str, angle: float) -> np.ndarray:
    c, s = math.cos(float(angle)), math.sin(float(angle))
    if axis == "x":
        return np.asarray(((1, 0, 0), (0, c, -s), (0, s, c)), dtype=np.float64)
    if axis == "y":
        return np.asarray(((c, 0, s), (0, 1, 0), (-s, 0, c)), dtype=np.float64)
    if axis == "z":
        return np.asarray(((c, -s, 0), (s, c, 0), (0, 0, 1)), dtype=np.float64)
    raise ValueError(f"Unknown rotation axis: {axis}")


def g2_waist_to_arm_base(waist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return arm-base-to-root rotations/translations for G2's five waist joints."""

    values = np.asarray(waist, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 5:
        raise ValueError(f"waist must have shape (N,5), got {values.shape}")
    origins = (
        (0.102, 0.0, 0.144),
        (0.0, 0.0, 0.36),
        (0.0, 0.0, 0.38),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.149),
    )
    axes = ("y", "y", "y", "x", "z")
    rotations = np.zeros((len(values), 3, 3), dtype=np.float64)
    translations = np.zeros((len(values), 3), dtype=np.float64)
    fixed_rotation = _axis_rotation("x", -math.pi / 2)
    fixed_translation = np.asarray((0.0, 0.0, 0.3085), dtype=np.float64)
    for row_index, angles in enumerate(values):
        rotation = np.eye(3, dtype=np.float64)
        translation = np.zeros(3, dtype=np.float64)
        for origin, axis, angle in zip(origins, axes, angles):
            translation += rotation @ np.asarray(origin, dtype=np.float64)
            rotation = rotation @ _axis_rotation(axis, angle)
        translation += rotation @ fixed_translation
        rotations[row_index] = rotation @ fixed_rotation
        translations[row_index] = translation
    return rotations, translations


def quaternion_xyzw_to_matrix(quaternion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert a batch of xyzw quaternions and return matrices plus validity."""

    values = np.asarray(quaternion, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError(f"quaternion must have shape (N,4), got {values.shape}")
    norms = np.linalg.norm(values, axis=1)
    valid = np.isfinite(values).all(axis=1) & (norms > 1e-8)
    normalized = np.zeros_like(values)
    normalized[valid] = values[valid] / norms[valid, None]
    x, y, z, w = normalized.T
    matrices = np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        axis=1,
    ).reshape(-1, 3, 3)
    matrices[~valid] = 0
    return matrices, valid


def agibot_eef20(eef20_root, eef20_valid, action_frame: str = "canonical"):
    """Cached flange EEF20 -> ``(eef, valid)`` in ``action_frame``."""

    eef = np.asarray(eef20_root, dtype=np.float32)
    valid = np.asarray(eef20_valid, dtype=bool)
    if check_action_frame(action_frame) == "legacy":
        return eef, valid
    return eef20_to_canonical(eef, (AGIBOT_FRAME, AGIBOT_FRAME), valid)


def resample_spatial_path(points: np.ndarray, num_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Arc-length-resample an N-D path and return waypoints plus source progress."""

    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2 or int(num_points) < 2:
        raise ValueError("points must have shape (N,D>=2) and num_points must be >= 2")
    finite = np.isfinite(values).all(axis=1)
    finite_indices = np.flatnonzero(finite)
    source_progress = np.full(len(values), np.nan, dtype=np.float64)
    if not len(finite_indices):
        return np.full((int(num_points), values.shape[1]), np.nan), source_progress
    finite_values = values[finite_indices]
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(finite_values, axis=0), axis=1))]
    if distance[-1] > 1e-8:
        finite_progress = distance / distance[-1]
    else:
        finite_progress = np.linspace(0.0, 1.0, len(finite_values))
    source_progress[finite_indices] = finite_progress
    targets = np.linspace(0.0, 1.0, int(num_points))
    waypoints = np.column_stack(
        [np.interp(targets, finite_progress, finite_values[:, axis]) for axis in range(values.shape[1])]
    )
    return waypoints, source_progress


def corrected_g2_geometry(
    canonical_state: np.ndarray,
    canonical_valid: np.ndarray,
    raw_state: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build corrected root-frame EEF20, validity, TCP xyz and head pose."""

    state = np.asarray(canonical_state, dtype=np.float32)
    state_valid = np.asarray(canonical_valid, dtype=bool)
    raw = np.asarray(raw_state, dtype=np.float64)
    if state.ndim != 2 or state.shape[1] != _CANONICAL_STATE_WIDTH:
        raise ValueError("canonical_state must have shape (N,62)")
    if state_valid.shape != state.shape or raw.shape != (len(state), _RAW_STATE_WIDTH):
        raise ValueError("canonical_valid/raw_state shape does not match canonical_state")

    base_rotation, base_translation = g2_waist_to_arm_base(raw[:, 85:90])
    waist_valid = np.isfinite(raw[:, 85:90]).all(axis=1)
    eef = np.zeros((len(state), 20), dtype=np.float32)
    valid = np.zeros((len(state), 20), dtype=bool)
    tcp = np.zeros((len(state), 6), dtype=np.float32)

    for arm_index, (quat_slice, pos_slice, aperture_index, state_slice) in enumerate(
        (
            (slice(26, 30), slice(34, 37), _LEFT_APERTURE_INDEX, slice(9, 18)),
            (slice(30, 34), slice(37, 40), _RIGHT_APERTURE_INDEX, slice(31, 40)),
        )
    ):
        local_rotation, quaternion_valid = quaternion_xyzw_to_matrix(raw[:, quat_slice])
        local_position = raw[:, pos_slice]
        root_rotation = np.einsum("nij,njk->nik", base_rotation, local_rotation)
        root_position = np.einsum("nij,nj->ni", base_rotation, local_position) + base_translation
        start = 10 * arm_index
        eef[:, start : start + 3] = root_position
        eef[:, start + 3 : start + 6] = root_rotation[:, :, 0]
        eef[:, start + 6 : start + 9] = root_rotation[:, :, 1]
        eef[:, start + 9] = np.clip(state[:, aperture_index], 0.0, 1.0)
        pose_valid = (
            waist_valid
            & quaternion_valid
            & np.isfinite(local_position).all(axis=1)
            & state_valid[:, state_slice].all(axis=1)
        )
        valid[:, start : start + 9] = pose_valid[:, None]
        valid[:, start + 9] = state_valid[:, aperture_index] & np.isfinite(state[:, aperture_index])
        arm_tcp = root_position + _TCP_OFFSET_METRES * root_rotation[:, :, 2]
        tcp[:, arm_index * 3 : arm_index * 3 + 3] = arm_tcp
        tcp[~pose_valid, arm_index * 3 : arm_index * 3 + 3] = 0

    head_rotation = raw[:, 126:135].reshape(-1, 3, 3)
    head_translation = raw[:, 156:159]
    head_pose = np.concatenate((head_rotation.reshape(-1, 9), head_translation), axis=1).astype(np.float32)
    head_valid = np.isfinite(head_pose).all(axis=1)
    valid &= np.isfinite(eef)
    eef = np.where(valid, eef, 0).astype(np.float32)
    head_pose[~head_valid] = 0
    return eef, valid, tcp, head_pose


def build_geometry_cache_file(canonical_path: Path, raw_path: Path, destination: Path) -> None:
    """Convert one aligned canonical/raw parquet pair into the compact geometry cache."""

    canonical = pq.read_table(
        canonical_path,
        columns=[
            "episode_index",
            "frame_index",
            "task_index",
            "observation.state",
            "observation.state_valid",
        ],
    )
    raw = pq.read_table(
        raw_path,
        columns=["episode_index", "frame_index", "observation.state", "action"],
    )
    if len(canonical) != len(raw):
        raise ValueError(f"canonical/raw row mismatch: {len(canonical)} != {len(raw)}")
    for key in ("episode_index", "frame_index"):
        if not np.array_equal(canonical[key].to_numpy(), raw[key].to_numpy()):
            raise ValueError(f"canonical/raw {key} alignment mismatch in {canonical_path}")
    state = _stack_list_column(canonical, "observation.state", _CANONICAL_STATE_WIDTH)
    state_valid = _stack_list_column(
        canonical, "observation.state_valid", _CANONICAL_STATE_WIDTH, dtype=bool
    )
    raw_state = _stack_list_column(raw, "observation.state", _RAW_STATE_WIDTH)
    raw_action = _stack_list_column(raw, "action", _RAW_ACTION_WIDTH)
    eef, eef_valid, tcp, head_pose = corrected_g2_geometry(state, state_valid, raw_state)
    arrays = {
        "episode_index": canonical["episode_index"],
        "frame_index": canonical["frame_index"],
        "task_index": canonical["task_index"],
        "observation.eef20_root": pa.FixedSizeListArray.from_arrays(
            pa.array(eef.reshape(-1)), 20
        ),
        "observation.eef20_valid": pa.FixedSizeListArray.from_arrays(
            pa.array(eef_valid.reshape(-1)), 20
        ),
        "observation.tcp_root": pa.FixedSizeListArray.from_arrays(
            pa.array(tcp.reshape(-1)), 6
        ),
        "head.camera_pose_root": pa.FixedSizeListArray.from_arrays(
            pa.array(head_pose.reshape(-1)), 12
        ),
        "base.velocity": pa.FixedSizeListArray.from_arrays(
            pa.array(raw_action[:, 38:40].reshape(-1)), 2
        ),
    }
    metadata = {
        b"openwam_cache_version": _CACHE_VERSION.encode(),
        b"canonical_source_size": str(canonical_path.stat().st_size).encode(),
        b"raw_source_size": str(raw_path.stat().st_size).encode(),
    }
    table = pa.table(arrays).replace_schema_metadata(metadata)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(f".tmp-{os.getpid()}.parquet")
    try:
        pq.write_table(table, temporary, compression="zstd")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def geometry_cache_is_current(path: Path, canonical_path: Path, raw_path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        metadata = pq.read_metadata(path).metadata or {}
        return (
            metadata.get(b"openwam_cache_version") == _CACHE_VERSION.encode()
            and metadata.get(b"canonical_source_size") == str(canonical_path.stat().st_size).encode()
            and metadata.get(b"raw_source_size") == str(raw_path.stat().st_size).encode()
        )
    except (OSError, pa.ArrowException):
        return False


@contextmanager
def _file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def selected_leaves(config) -> list[Path]:
    """Resolve canonical leaves explicitly or from the conversion manifest."""

    root_value = get_cfg(config, "dataset_dir")
    if not root_value:
        raise ValueError("AgiBotWorld2026 requires dataset_dir")
    root = Path(root_value)
    if (root / "meta" / "info.json").is_file():
        paths = [root]
    else:
        names = get_cfg(config, "leaves")
        if names is None:
            manifest_name = str(get_cfg(config, "leaf_manifest", DEFAULT_LEAF_MANIFEST))
            manifest_path = root / manifest_name
            if not manifest_path.is_file():
                raise FileNotFoundError(manifest_path)
            manifest = json.loads(manifest_path.read_text())
            roots = manifest.get("roots")
            manifest_root = manifest.get("dst_root")
            if (
                manifest.get("canonical_robot_type") != "g2a_state162_action40"
                or not isinstance(roots, list)
                or not roots
                or not isinstance(manifest_root, str)
            ):
                raise ValueError(f"{manifest_path} has invalid roots/dst_root")
            names = []
            for index, entry in enumerate(roots):
                if not isinstance(entry, dict):
                    raise ValueError(f"{manifest_path} root {index} is not an object")
                source_schema = (
                    entry.get("source_robot_type"),
                    entry.get("state_dim"),
                    entry.get("action_dim"),
                )
                if (
                    source_schema not in _SUPPORTED_MANIFEST_SOURCE_SCHEMAS
                    or not isinstance(entry.get("dst"), str)
                ):
                    raise ValueError(f"{manifest_path} root {index} has an unsupported source G2 schema")
                try:
                    relative = Path(entry["dst"]).relative_to(manifest_root)
                except ValueError as exc:
                    raise ValueError(f"{manifest_path} root {index} is outside dst_root") from exc
                names.append(str(relative))
        if not names or isinstance(names, str):
            raise ValueError("AgiBotWorld2026 leaves must be null or a nonempty sequence")
        paths = [(root / str(name)).resolve() for name in names]
        root_resolved = root.resolve()
        if any(root_resolved not in path.parents for path in paths):
            raise ValueError("AgiBotWorld2026 leaves must stay below dataset_dir")
    if len(set(paths)) != len(paths):
        raise ValueError("AgiBotWorld2026 leaves contain duplicate directories")
    required = ("meta/info.json", "meta/semantic_segments.parquet")

    def missing_file(path: Path) -> Optional[Path]:
        return next((path / relative for relative in required if not (path / relative).is_file()), None)

    with ThreadPoolExecutor(max_workers=min(16, len(paths))) as pool:
        missing = list(pool.map(missing_file, paths))
    if first_missing := next((path for path in missing if path is not None), None):
        raise FileNotFoundError(first_missing)
    return paths


class AgiBotWorld2026DetDataset(BBoxGroundingMixin, LeRobotV3Reader):
    """AgiBotWorld 2026 reader with bbox prompts and calibrated TCP trajectories."""

    DATASET_NAME = "AgiBotWorld2026Det"
    HEAD_CAMERA = "observation.images.head"
    LEFT_WRIST_CAMERA = "observation.images.left_wrist"
    RIGHT_WRIST_CAMERA = "observation.images.right_wrist"
    NEEDED_COLS = (
        "task_index",
        "observation.eef20_root",
        "observation.eef20_valid",
        "observation.tcp_root",
        "head.camera_pose_root",
        "base.velocity",
    )
    CONFIG_KEYS = BBoxGroundingMixin.CONFIG_KEYS + (
        "geometry_cache_dir",
        "normalization_stats_path",
        "max_base_speed_for_traj",
        "max_base_speed_for_window",
        "max_camera_rotation_for_traj_degrees",
        "max_camera_rotation_for_window_degrees",
        "max_traj_projection_abs",
        "traj_tcp_offset_metres",
        "subtask_min_frames",
        "subtask_max_frames",
        "subtask_min_clip_coverage",
        "subtask_chain_max_gap_frames",
        "subtask_chain_min_frames",
        "action_frame",
    )

    def __init__(
        self,
        dataset_dir: str,
        *,
        geometry_cache_dir: str = ".cache/agibotworld2026_geometry",
        normalization_stats_path: Optional[str] = None,
        max_base_speed_for_traj: float = 0.02,
        # Drop whole windows whose raw base command exceeds this speed anywhere
        # in the clip: base motion is not supervised, so the video moves while
        # the root-frame actions do not. None keeps every window.
        max_base_speed_for_window: Optional[float] = None,
        max_camera_rotation_for_traj_degrees: float = 15.0,
        # Likewise drop windows whose head camera turns past this angle relative
        # to the clip's first frame (the head can turn with the base command at 0).
        max_camera_rotation_for_window_degrees: Optional[float] = None,
        max_traj_projection_abs: float = 2.0,
        traj_tcp_offset_metres: float = 0.18,
        action_frame: str = "canonical",
        subtask_min_frames: int = 10,
        subtask_max_frames: int = 600,
        subtask_min_clip_coverage: float = 0.8,
        subtask_chain_max_gap_frames: int = 8,
        subtask_chain_min_frames: int = 4,
        instruction_mode: str = "subtask",
        **kwargs: Any,
    ):
        if kwargs.get("trim_csv") is not None:
            raise ValueError("AgiBotWorld2026 box timestamps require untrimmed episodes")
        if instruction_mode not in ("subtask", "l1", "l1_l3"):
            raise ValueError("instruction_mode must be 'subtask', 'l1' or 'l1_l3'")
        if max_base_speed_for_traj < 0:
            raise ValueError("max_base_speed_for_traj must be nonnegative")
        if max_base_speed_for_window is not None and float(max_base_speed_for_window) < 0:
            raise ValueError("max_base_speed_for_window must be nonnegative or null")
        for name, value in (
            ("max_camera_rotation_for_traj_degrees", max_camera_rotation_for_traj_degrees),
            ("max_camera_rotation_for_window_degrees", max_camera_rotation_for_window_degrees),
        ):
            if value is not None and not 0.0 < float(value) <= 180.0:
                raise ValueError(f"{name} must lie in (0, 180]")
        if not np.isfinite(max_traj_projection_abs) or float(max_traj_projection_abs) <= 1.0:
            raise ValueError("max_traj_projection_abs must be finite and greater than 1")
        if not np.isfinite(traj_tcp_offset_metres) or not 0.0 <= traj_tcp_offset_metres <= 0.4:
            raise ValueError("traj_tcp_offset_metres must lie in [0, 0.4]")
        if int(subtask_min_frames) < 1 or int(subtask_max_frames) < int(subtask_min_frames):
            raise ValueError("subtask frame limits must satisfy 1 <= min <= max")
        if not 0.0 < float(subtask_min_clip_coverage) <= 1.0:
            raise ValueError("subtask_min_clip_coverage must lie in (0, 1]")
        if int(subtask_chain_max_gap_frames) < 0 or int(subtask_chain_min_frames) < 1:
            raise ValueError("subtask chain gap must be nonnegative and minimum frames positive")
        leaf = Path(dataset_dir).resolve()
        cache_id = hashlib.sha1(str(leaf).encode("utf-8")).hexdigest()[:16]
        self._geometry_cache_root = Path(geometry_cache_dir).resolve() / cache_id
        self._agibot_instruction_mode = instruction_mode
        self._max_base_speed_for_traj = float(max_base_speed_for_traj)
        self._max_base_speed_for_window = (
            None if max_base_speed_for_window is None else float(max_base_speed_for_window)
        )
        self._max_camera_rotation_for_traj_degrees = float(
            max_camera_rotation_for_traj_degrees
        )
        self._max_camera_rotation_for_window_degrees = (
            None
            if max_camera_rotation_for_window_degrees is None
            else float(max_camera_rotation_for_window_degrees)
        )
        self._max_traj_projection_abs = float(max_traj_projection_abs)
        self._traj_tcp_offset_metres = float(traj_tcp_offset_metres)
        self.action_frame = check_action_frame(action_frame)
        self._subtask_min_frames = int(subtask_min_frames)
        self._subtask_max_frames = int(subtask_max_frames)
        self._subtask_min_clip_coverage = float(subtask_min_clip_coverage)
        self._subtask_chain_max_gap_frames = int(subtask_chain_max_gap_frames)
        self._subtask_chain_min_frames = int(subtask_chain_min_frames)
        self._source_stats_path = normalization_stats_path
        self._action_normalization_stats = None
        self._state_normalization_stats = None
        self.action_mode = "eef"
        if instruction_mode == "subtask":
            kwargs["task_template"] = "{task}"
        super().__init__(
            dataset_dir,
            instruction_mode="l1" if instruction_mode == "subtask" else instruction_mode,
            **kwargs,
        )

    def _load_semantic_index(self, path: Path):
        contract = {
            "version": _SEMANTIC_CACHE_VERSION,
            "annotation_stride": self._annotation_stride,
            "sequence_residues": sorted(self._det_sequence_residues),
            "tracks": None if self._det_tracks is None else sorted(self._det_tracks),
            "bbox_view_indices": sorted(self._det_bbox_view_indices),
            "required_view_indices": list(self._det_required_view_indices),
            "require_safe": self._det_require_safe,
            "min_confidence": self._det_min_confidence,
            "drop_interpolated": self._det_drop_interpolated,
            "max_boxes": self._det_max_boxes,
            "dedup_iou": self._det_dedup_iou,
            "single_arm_slot": self._det_single_arm_slot,
        }
        digest = hashlib.sha256(
            json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:16]
        cache_path = self._geometry_cache_root / f"semantic-index-{digest}.pkl"
        source = path.stat()
        provenance = {
            "contract": contract,
            "source_size": source.st_size,
            "source_mtime_ns": source.st_mtime_ns,
        }
        with _file_lock(cache_path.with_suffix(".lock")):
            if cache_path.is_file():
                try:
                    with cache_path.open("rb") as stream:
                        payload = pickle.load(stream)
                    if payload.get("provenance") == provenance:
                        return payload["boxes_by_frame"], payload["subgoals_by_episode"]
                except (EOFError, OSError, AttributeError, KeyError, TypeError, pickle.UnpicklingError):
                    pass
            boxes_by_frame, subgoals_by_episode = super()._load_semantic_index(path)
            payload = {
                "provenance": provenance,
                "boxes_by_frame": boxes_by_frame,
                "subgoals_by_episode": subgoals_by_episode,
            }
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
            try:
                with temporary.open("wb") as stream:
                    pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(temporary, cache_path)
            finally:
                temporary.unlink(missing_ok=True)
        return boxes_by_frame, subgoals_by_episode

    def _resolve_cameras(self, info):
        if info.get("robot_type") not in (
            "agibot_g2",
            "agibotworld",
            "g2a_state162_action40",
        ):
            raise ValueError(f"Unsupported AgiBotWorld2026 robot_type={info.get('robot_type')!r}")
        features = info.get("features", {})
        for key, width in (
            ("observation.state", _CANONICAL_STATE_WIDTH),
            ("observation.state_raw", _RAW_STATE_WIDTH),
            ("action_raw", _RAW_ACTION_WIDTH),
        ):
            if features.get(key, {}).get("shape") != [width]:
                raise ValueError(f"AgiBotWorld2026 requires {key} with width {width}")
        head_shape = features.get(self.HEAD_CAMERA, {}).get("shape", ())
        if len(head_shape) < 2 or int(head_shape[0]) <= 0 or int(head_shape[1]) <= 0:
            raise ValueError(f"AgiBotWorld2026 has invalid head image shape {head_shape}")
        self._det_head_height, self._det_head_width = int(head_shape[0]), int(head_shape[1])
        self._camera_parameters = info.get("camera_parameters", {})
        return super()._resolve_cameras(info)

    def _load_prompts(self):
        table = pq.read_table(self._dataset_dir / "meta" / "tasks.parquet", columns=["task_index", "task"])
        self._task_idx_to_text = {
            int(row["task_index"]): str(row["task"] or "").strip()
            for row in table.to_pylist()
        }

    def _load_stats(self, info):
        if not self._normalize_mode or self._normalize_mode in ("none", "null"):
            return None
        if not self._source_stats_path or not Path(self._source_stats_path).is_file():
            raise FileNotFoundError(
                "Generate AgiBotWorld2026 EEF statistics before normalized training"
            )
        check_stats_action_frame(self._source_stats_path, self.action_frame)
        stats = load_mode_stats(self._source_stats_path, "eef")
        if stats is None:
            raise ValueError(f"{self._source_stats_path} has no EEF statistics")
        for name, raw in (("action", stats), ("state", stats.get("_normalize_stats", stats))):
            setattr(
                self,
                f"_{name}_normalization_stats",
                materialize_eef_stats(
                    raw,
                    self._normalize_mode,
                    dim=20,
                    strict_minmax=False,
                    source_hint=str(self._source_stats_path),
                    force_rot6d_identity=True,
                ),
            )
        self.normalization_stats_path = str(self._source_stats_path)
        return self._action_normalization_stats

    def _cache_path(self, chunk_index: int, file_index: int) -> Path:
        return self._geometry_cache_root / f"chunk-{chunk_index:03d}" / f"file-{file_index:03d}.parquet"

    def _source_paths(self, chunk_index: int, file_index: int) -> tuple[Path, Path]:
        canonical_path = (
            self._dataset_dir / "data" / f"chunk-{chunk_index:03d}" / f"file-{file_index:03d}.parquet"
        )
        raw_path = (
            self._dataset_dir / "data_raw" / f"chunk-{chunk_index:03d}" / f"file-{file_index:03d}.parquet"
        )
        return canonical_path, raw_path

    def _build_geometry_cache(self, chunk_index: int, file_index: int, destination: Path) -> None:
        canonical_path, raw_path = self._source_paths(chunk_index, file_index)
        build_geometry_cache_file(canonical_path, raw_path, destination)

    def _cache_is_current(self, path: Path, chunk_index: int, file_index: int) -> bool:
        canonical_path, raw_path = self._source_paths(chunk_index, file_index)
        return geometry_cache_is_current(path, canonical_path, raw_path)

    def _load_data_table(self, chunk_index: int, file_index: int):
        path = self._cache_path(chunk_index, file_index)
        if not self._cache_is_current(path, chunk_index, file_index):
            with _file_lock(path.with_suffix(".lock")):
                if not self._cache_is_current(path, chunk_index, file_index):
                    self._build_geometry_cache(chunk_index, file_index, path)
        return pq.read_table(path, columns=list(self.NEEDED_COLS))

    def _window_filter_rows(self, chunk_index: int, file_index: int) -> Tuple[np.ndarray, np.ndarray]:
        """Per-row base-moving flags and head rotations (N, 3, 3) of one data file."""
        path = self._cache_path(chunk_index, file_index)
        if not self._cache_is_current(path, chunk_index, file_index):
            with _file_lock(path.with_suffix(".lock")):
                if not self._cache_is_current(path, chunk_index, file_index):
                    self._build_geometry_cache(chunk_index, file_index, path)
        table = pq.read_table(path, columns=["base.velocity", "head.camera_pose_root"])

        def rows(name: str) -> np.ndarray:
            column = table.column(name)
            return np.asarray(column.combine_chunks().flatten(), dtype=np.float64).reshape(len(column), -1)

        speed = np.linalg.norm(rows("base.velocity"), axis=1)
        max_speed = self._max_base_speed_for_window
        moving = np.zeros(len(speed), dtype=bool) if max_speed is None else ~(speed <= max_speed)
        return moving, rows("head.camera_pose_root")[:, :9].reshape(-1, 3, 3)

    def _rebuild_episode_arrays(self):
        super()._rebuild_episode_arrays()
        max_degrees = self._max_camera_rotation_for_window_degrees
        if (self._max_base_speed_for_window is None and max_degrees is None) or not len(
            getattr(self, "_det_base_indices", ())
        ):
            return
        ep_locals = np.searchsorted(self._cum_n_starts, self._det_base_indices, side="right") - 1
        base_ok = np.ones(len(ep_locals), dtype=bool)
        rotation_ok = np.ones(len(ep_locals), dtype=bool)
        file_rows: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        offsets = np.arange(self._raw_window_len)
        for ep_local in np.unique(ep_locals):
            row = self._eps_df.iloc[int(ep_local)]
            key = (int(row["data/chunk_index"]), int(row["data/file_index"]))
            if key not in file_rows:
                moving, rotations = self._window_filter_rows(*key)
                file_rows[key] = (np.concatenate([[0], np.cumsum(moving)]), rotations)
            moving_cumsum, rotations = file_rows[key]
            selected = np.flatnonzero(ep_locals == ep_local)
            start = int(self._ep_data_row_offset[ep_local])
            begins = start + self._det_frame_indices[selected]
            ends = np.minimum(begins + self._raw_window_len, start + int(self._ep_valid_end[ep_local]))
            base_ok[selected] = moving_cumsum[ends] == moving_cumsum[begins]
            if max_degrees is not None:
                # Repeating the last real row past a truncated end cannot raise the maximum.
                rows = np.minimum(begins[:, None] + offsets[None, :], ends[:, None] - 1)
                trace = np.einsum("wij,wtij->wt", rotations[begins], rotations[rows])
                degrees = np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))
                # Non-finite poses compare False and are dropped like the trajectory gate.
                rotation_ok[selected] = degrees.max(axis=1) <= max_degrees
        keep = base_ok & rotation_ok
        self._det_base_indices = self._det_base_indices[keep]
        self._det_episode_indices = self._det_episode_indices[keep]
        self._det_frame_indices = self._det_frame_indices[keep]
        self._n_total = int(len(self._det_base_indices))
        logger.info(
            "%s(%s): kept %d/%d windows (dropped base speed > %s: %d, head rotation > %s deg: %d)",
            self.DATASET_NAME,
            self._dataset_id,
            self._n_total,
            len(keep),
            self._max_base_speed_for_window,
            int((~base_ok).sum()),
            max_degrees,
            int((~rotation_ok).sum()),
        )

    def _eef_window(self, win):
        return agibot_eef20(
            np.stack(win["observation.eef20_root"].values),
            np.stack(win["observation.eef20_valid"].values),
            self.action_frame,
        )

    def _train_min_window_len(self):
        return 2

    def _n_supervised_action_steps(self, actual_raw_len):
        return max(0, actual_raw_len - 1)

    def _action_20d(self, win):
        eef, valid = self._eef_window(win)
        action = np.concatenate((eef[1:], eef[-1:]))
        self._window_action_valid = np.concatenate((valid[1:], np.zeros_like(valid[-1:])))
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

    def _head_calibration(self, episode_index: int) -> tuple[np.ndarray, np.ndarray]:
        parameters = self._camera_parameters.get(str(episode_index), {}).get(
            "intrinsic_head_front_rgb"
        )
        if parameters is None:
            raise KeyError(f"episode {episode_index} has no intrinsic_head_front_rgb")
        camera = np.asarray(
            (
                (parameters["Fx"], 0.0, parameters["Cx"]),
                (0.0, parameters["Fy"], parameters["Cy"]),
                (0.0, 0.0, 1.0),
            ),
            dtype=np.float64,
        )
        distortion = np.asarray(
            [parameters.get(key, 0.0) for key in ("k1", "k2", "p1", "p2", "k3")],
            dtype=np.float64,
        )
        return camera, distortion

    def _trajectory_tcp(self, window) -> np.ndarray:
        """Apply a visualization-only local +Z offset without changing actions."""

        if self._traj_tcp_offset_metres == _TCP_OFFSET_METRES:
            return np.stack(window["observation.tcp_root"].values).astype(np.float64)
        eef = np.stack(window["observation.eef20_root"].values).astype(np.float64)
        tcp = np.zeros((len(eef), 6), dtype=np.float64)
        for arm_index, start in enumerate((0, 10)):
            column_0 = eef[:, start + 3 : start + 6]
            column_1 = eef[:, start + 6 : start + 9]
            local_z = np.cross(column_0, column_1)
            tcp[:, arm_index * 3 : arm_index * 3 + 3] = (
                eef[:, start : start + 3] + self._traj_tcp_offset_metres * local_z
            )
        return tcp

    @staticmethod
    def _project_tcp(points_root, head_pose, camera, distortion):
        points = np.asarray(points_root, dtype=np.float64)
        pose = np.asarray(head_pose, dtype=np.float64)
        output = np.full((len(points), 2), np.nan, dtype=np.float64)
        if pose.shape != (12,) or not np.isfinite(pose).all():
            return output
        rotation_camera_to_root = pose[:9].reshape(3, 3)
        translation_camera_in_root = pose[9:12]
        finite = np.isfinite(points).all(axis=1)
        camera_points = np.einsum(
            "ij,nj->ni",
            rotation_camera_to_root.T,
            points[finite] - translation_camera_in_root,
        )
        in_front = camera_points[:, 2] > 1e-6
        if not in_front.any():
            return output
        projected, _ = cv2.projectPoints(
            camera_points[in_front],
            np.zeros(3),
            np.zeros(3),
            camera,
            distortion,
        )
        finite_indices = np.flatnonzero(finite)
        output[finite_indices[in_front]] = projected.reshape(-1, 2)
        return output

    def _camera_rotation_is_safe_for_trajectory(self, head_pose: np.ndarray) -> bool:
        rotations = np.asarray(head_pose, dtype=np.float64)[:, :9].reshape(-1, 3, 3)
        if not np.isfinite(rotations).all():
            return False
        relative = np.einsum("ji,njk->nik", rotations[0], rotations)
        cosine = np.clip(
            (np.trace(relative, axis1=1, axis2=2) - 1.0) / 2.0,
            -1.0,
            1.0,
        )
        maximum_degrees = float(np.degrees(np.arccos(cosine)).max(initial=0.0))
        return maximum_degrees <= self._max_camera_rotation_for_traj_degrees

    def _subtask_trajectory_fields(self, episode_index: int, frame_index: int) -> Dict[str, Any]:
        time_steps, arms, waypoints = self._num_video_frames, 2, self._det_traj_num_waypoints
        source = np.zeros((time_steps, arms, waypoints, 2), dtype=np.float32)
        canvas = np.zeros_like(source)
        valid = np.zeros((time_steps, arms, waypoints), dtype=bool)
        render_valid = np.zeros_like(valid)
        fields: Dict[str, Any] = {
            "traj_2d_sequence": torch.from_numpy(source),
            "traj_canvas_sequence": torch.from_numpy(canvas),
            "traj_valid_sequence": torch.from_numpy(valid),
            "traj_render_valid_sequence": torch.from_numpy(render_valid),
            "traj_subtask_start_frame": frame_index,
            "traj_subtask_end_frame": frame_index,
        }
        if not self._det_emit_subtask_traj:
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
        use_subtask = horizon_mode == "subtask" and active is not None and frame_index <= active.end_frame
        if use_subtask:
            later = [
                item.start_frame
                for item in self._subgoals_by_episode.get(episode_index, ())
                if item.start_frame > active.start_frame
            ]
            effective_end = min(active.end_frame + 1, valid_end, min(later) if later else valid_end)
            if requested_mode == "mixed" and not subtask_covers_clip(
                frame_index, effective_end, valid_end, self._num_frames
            ):
                use_subtask, fallback = False, True
        if use_subtask:
            trajectory_text = active.text
        else:
            horizon_mode = "chunks"
            low, high = self._det_traj_horizon_chunks
            horizon_chunks = (
                1.0
                if fallback
                else random.uniform(low, high) if self._split == "train" and low < high else high
            )
            horizon_frames = max(1, int(round(self._num_frames * horizon_chunks)))
            effective_end = min(frame_index + horizon_frames, valid_end)
            trajectory_text = (
                "action chunk" if horizon_chunks == 1 else f"{horizon_chunks:.3g} action chunks"
            )
        fields.update(
            traj_subtask_text=trajectory_text,
            traj_subtask_end_frame=int(effective_end),
            traj_horizon_chunks=horizon_chunks,
            traj_horizon_mode=horizon_mode,
        )
        if frame_index >= effective_end:
            return fields

        row = self._eps_df.iloc[ep_local]
        local_start = int(self._ep_data_row_offset[ep_local]) + frame_index
        length = effective_end - frame_index
        table = self._load_data_table(int(row["data/chunk_index"]), int(row["data/file_index"]))
        window = table.slice(local_start, length).to_pandas()
        if len(window) != length:
            raise ValueError(
                f"AgiBotWorld2026Det({self._dataset_id}) needs {length} trajectory rows, got {len(window)}"
            )
        tcp = self._trajectory_tcp(window)
        head_pose = np.stack(window["head.camera_pose_root"].values).astype(np.float64)
        base_velocity = np.stack(window["base.velocity"].values).astype(np.float64)
        camera, distortion = self._head_calibration(episode_index)
        if not self._camera_rotation_is_safe_for_trajectory(head_pose):
            return fields
        actual_raw_len = min(self._num_frames, valid_end - frame_index)

        def sequences(horizon: int, augment: bool):
            source = np.zeros((time_steps, arms, waypoints, 2), dtype=np.float32)
            canvas = np.zeros_like(source)
            valid = np.zeros((time_steps, arms, waypoints), dtype=bool)
            render_valid = np.zeros_like(valid)
            for arm_index in range(arms):
                points = tcp[:horizon, arm_index * 3 : arm_index * 3 + 3]
                physical_waypoints, source_progress = resample_spatial_path(points, waypoints)
                if augment and random.random() < self._det_traj_keypoint_probability:
                    low, high = self._det_traj_keypoint_range
                    control_count = random.randint(low, high) if low < high else low
                    controls, _ = resample_spatial_path(points, control_count)
                    physical_waypoints, _ = resample_spatial_path(controls, waypoints)
                screen_noise = np.zeros((waypoints, 2), dtype=np.float64)
                if augment:
                    amplitude = random.uniform(*self._det_traj_noise_range)
                    noise_controls = np.asarray(
                        [
                            [random.uniform(-amplitude, amplitude), random.uniform(-amplitude, amplitude)]
                            for _ in range(min(4, waypoints))
                        ]
                    )
                    control_axis = np.linspace(0.0, 1.0, len(noise_controls))
                    target_axis = np.linspace(0.0, 1.0, waypoints)
                    screen_noise = np.column_stack(
                        [
                            np.interp(target_axis, control_axis, noise_controls[:, axis])
                            for axis in range(2)
                        ]
                    )
                    screen_noise[[0, -1]] = 0.0

                waypoint_progress = np.linspace(0.0, 1.0, waypoints)
                for time_index, raw_offset in enumerate(self._video_sample_indices):
                    if raw_offset >= actual_raw_len or raw_offset >= horizon:
                        continue
                    # Root-frame TCPs are only comparable while the mobile base stays put.
                    future_velocity = base_velocity[raw_offset:horizon]
                    if (
                        not np.isfinite(future_velocity).all()
                        or np.max(np.linalg.norm(future_velocity, axis=1)) > self._max_base_speed_for_traj
                        or not np.isfinite(source_progress[raw_offset])
                    ):
                        continue
                    fixed = self._project_tcp(
                        physical_waypoints, head_pose[raw_offset], camera, distortion
                    )
                    fixed[:, 0] /= float(self._det_head_width)
                    fixed[:, 1] /= float(self._det_head_height)
                    fixed += screen_noise
                    slot = min(
                        waypoints - 1,
                        max(
                            0,
                            int(
                                np.searchsorted(
                                    waypoint_progress,
                                    source_progress[raw_offset],
                                    side="right",
                                )
                            )
                            - 1,
                        ),
                    )
                    current = self._project_tcp(
                        points[raw_offset : raw_offset + 1],
                        head_pose[raw_offset],
                        camera,
                        distortion,
                    )[0]
                    current[0] /= float(self._det_head_width)
                    current[1] /= float(self._det_head_height)
                    fixed[slot] = current
                    finite = np.isfinite(fixed).all(axis=1)
                    suffix = np.arange(waypoints) >= slot
                    projection_safe = (
                        np.abs(fixed) <= self._max_traj_projection_abs
                    ).all(axis=1)
                    render = finite & suffix & projection_safe
                    in_view = (
                        render
                        & (fixed[:, 0] >= 0.0)
                        & (fixed[:, 0] < 1.0)
                        & (fixed[:, 1] >= 0.0)
                        & (fixed[:, 1] < 1.0)
                    )
                    source[time_index, arm_index] = np.nan_to_num(fixed, nan=0.0)
                    canvas[time_index, arm_index] = source_points_to_canvas(
                        source[time_index, arm_index], self._multiview
                    )
                    valid[time_index, arm_index] = in_view
                    render_valid[time_index, arm_index] = render
            return {
                "traj_2d_sequence": torch.from_numpy(source),
                "traj_canvas_sequence": torch.from_numpy(canvas),
                "traj_valid_sequence": torch.from_numpy(valid),
                "traj_render_valid_sequence": torch.from_numpy(render_valid),
            }

        fields.update(sequences(length, self._split == "train" and self._det_spatial_condition_augment))
        attach_clean_future_fields(
            fields, sequences(min(length, actual_raw_len), False), CLEAN_FUTURE_TRAJ_KEYS
        )
        return fields

    def _subtask_is_usable(self, segment) -> tuple[bool, str]:
        text = segment.text.strip()
        duration = int(segment.end_frame) - int(segment.start_frame)
        if not segment.quality or not text:
            return False, "quality_or_empty"
        if not self._subtask_min_frames <= duration <= self._subtask_max_frames:
            return False, "length"
        if _BASE_ONLY_SUBTASK_RE.search(text):
            return False, "base_only"
        return True, ""

    def _instruction_fields(self, episode: int, frame: int, fallback: str) -> Dict[str, Any]:
        segments = self._subgoals_by_episode.get(episode, ())
        candidates = [
            segment
            for segment in segments
            if segment.start_frame <= frame < segment.end_frame
        ]
        active = max(candidates, key=lambda item: (item.start_frame, item.step_index)) if candidates else None
        base_fields: Dict[str, Any] = {
            "prompt": fallback,
            "task": fallback,
            "instruction": fallback,
            "subtask_text": "",
            "instruction_source": "task_fallback",
            "instruction_subtask_start_frame": None,
            "instruction_subtask_end_frame": None,
            "instruction_subtask_clip_coverage": 0.0,
            "instruction_candidate_subtask_text": "",
            "instruction_fallback_reason": "no_active_subtask",
        }
        if active is None:
            return base_fields

        ep_local = self._det_ep_local_by_index[episode]
        valid_end = int(self._ep_valid_end[ep_local])
        clip_end = min(frame + self._num_frames, valid_end)
        clip_length = max(1, clip_end - frame)
        coverage = max(0, min(active.end_frame, clip_end) - frame) / clip_length
        base_fields.update(
            instruction_candidate_subtask_text=active.text.strip(),
            instruction_subtask_clip_coverage=float(coverage),
        )
        usable, reason = self._subtask_is_usable(active)
        if not usable:
            base_fields["instruction_fallback_reason"] = reason
            return base_fields

        later = [
            segment
            for segment in segments
            if segment.start_frame > active.start_frame and segment.start_frame < clip_end
        ]
        next_segment = min(later, key=lambda item: (item.start_frame, item.step_index)) if later else None
        if next_segment is not None and next_segment.start_frame < active.end_frame:
            base_fields["instruction_fallback_reason"] = "overlapping_subtasks"
            return base_fields

        if coverage >= self._subtask_min_clip_coverage:
            text = active.text.strip()
            return {
                **base_fields,
                "prompt": text,
                "task": text,
                "instruction": text,
                "subtask_text": text,
                "instruction_source": "subtask",
                "instruction_subtask_start_frame": active.start_frame,
                "instruction_subtask_end_frame": active.end_frame,
                "instruction_fallback_reason": "",
            }

        if next_segment is None:
            base_fields["instruction_fallback_reason"] = "insufficient_clip_coverage"
            return base_fields
        next_usable, next_reason = self._subtask_is_usable(next_segment)
        if not next_usable:
            base_fields["instruction_fallback_reason"] = f"next_{next_reason}"
            return base_fields
        gap = next_segment.start_frame - active.end_frame
        active_frames = min(active.end_frame, clip_end) - frame
        next_frames = min(next_segment.end_frame, clip_end) - next_segment.start_frame
        if gap > self._subtask_chain_max_gap_frames:
            base_fields["instruction_fallback_reason"] = "subtask_gap"
            return base_fields
        if min(active_frames, next_frames) < self._subtask_chain_min_frames:
            base_fields["instruction_fallback_reason"] = "short_chain_component"
            return base_fields

        active_text, next_text = active.text.strip(), next_segment.text.strip()
        instruction = (
            active_text
            if active_text.casefold() == next_text.casefold()
            else f"{active_text}, then {next_text}"
        )
        return {
            **base_fields,
            "prompt": instruction,
            "task": instruction,
            "instruction": instruction,
            "subtask_text": instruction,
            "instruction_source": "subtask_chain",
            "instruction_subtask_start_frame": active.start_frame,
            "instruction_subtask_end_frame": next_segment.end_frame,
            "instruction_fallback_reason": "",
        }

    def _getitem_impl(self, idx: int) -> dict:
        sample = super()._getitem_impl(idx)
        if self._agibot_instruction_mode != "subtask":
            return sample
        cues, rendered_prompt = input_frame_cues(sample), sample["prompt"]
        sample.update(
            self._instruction_fields(
                int(sample["bbox_episode_index"]),
                int(sample["bbox_frame_index"]),
                sample["prompt"],
            )
        )
        reapply_guidance_text(sample, self._det_visual_prompt, cues, rendered_prompt)
        return sample

    @classmethod
    def from_config(cls, config, split="train"):
        missing = object()
        common = {"split": split}
        for key in cls.CONFIG_KEYS:
            value = get_cfg(config, key, missing)
            if value is not missing:
                common[key] = value
        paths = selected_leaves(config)
        leaf_init_workers = int(get_cfg(config, "leaf_init_workers", 8))
        if leaf_init_workers < 1:
            raise ValueError("leaf_init_workers must be positive")

        def build(path: Path):
            return cls(str(path), dataset_id=path.name, **common)

        with ThreadPoolExecutor(max_workers=min(leaf_init_workers, len(paths))) as pool:
            buckets = list(pool.map(build, paths))
        total_hours = get_cfg(config, "total_hours")
        if total_hours is not None:
            budget = float(total_hours)
            if not np.isfinite(budget) or budget <= 0:
                raise ValueError("total_hours must be positive")
            total = sum(bucket.effective_hours for bucket in buckets)
            if total > 0:
                for index, bucket in enumerate(buckets):
                    bucket._apply_effective_hour_budget(
                        budget * bucket.effective_hours / total,
                        int(get_cfg(config, "seed", 42)) + index,
                    )
        return buckets[0] if len(buckets) == 1 else MultiLeRobotV3Reader(buckets)
