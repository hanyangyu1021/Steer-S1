"""OpenWAM reader for converted XTrainer episodes.

The converted release stores one HDF5 file plus three MP4 files per episode.
Optional segmentation NPZ files are converted to per-frame bounding boxes and
can be rendered directly onto every conditioning/target video frame.
"""

from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import h5py
import numpy as np
import torch
from PIL import Image

from steer_s1.dataloader.bases import BaseDataset
from steer_s1.dataloader.interndata_a1_det import (
    GroundingBox,
    bbox_centers,
    build_visual_prompt_config,
    build_bbox_sequence,
    pad_spatial_condition_sequences,
    render_visual_prompts,
)
from steer_s1.dataloader.transforms.multiview import aspect_crop_window, assemble_multiview_layout
from steer_s1.dataloader.transforms.normalize import YAML_TO_NORM_MODE, Normalizer, load_mode_stats
from steer_s1.dataloader.transforms.video import VideoColorJitter, color_jitter_enabled
from steer_s1.dataloader.utils import get_cfg
from steer_s1.dataloader.utils.visual_prompt import (
    CLEAN_FUTURE_BBOX_KEYS,
    CLEAN_FUTURE_TRAJ_KEYS,
    attach_clean_future_fields,
    draw_bbox_rectangle,
    draw_trajectory_visual_prompt,
)
from steer_s1.dataloader.utils.action_frame import (
    XTRAINER_FRAMES,
    check_action_frame,
    check_stats_action_frame,
    to_canonical_arm10,
)
from steer_s1.dataloader.utils.eef import quat_xyzw_to_rot6d
from steer_s1.dataloader.utils.prompt_trajectory import TRAJ_VERTEX_MODES, build_prompt_trajectory_sequence
from steer_s1.dataloader.utils.unify_action import (
    UNIFY_DIM,
    map_to_unify,
    parse_unify_spec,
    unmap_from_unify,
)
from steer_s1.dataloader.utils.video_io import decode_video_frames

XTRAINER_CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
XTRAINER_CAMERA_ROTATIONS_DEGREES = {
    "cam_high": 0,
    "cam_left_wrist": 0,
    "cam_right_wrist": 180,
}
XTRAINER_FRONT_IMAGE_SIZE = (640, 480)
XTRAINER_FRONT_INTRINSICS = (385.901, 385.47, 323.026, 234.119)
XTRAINER_FRONT_DISTORTION = (-0.0561518, 0.0647715, 0.0007, 0.0, 0.0)
XTRAINER_FRONT_CAMERA_TO_LEFT_BASE = (
    (0.09721961, -0.87908393, 0.46699426, -0.46982226),
    (-0.99193770, -0.04944933, 0.11350413, -0.59030950),
    (-0.07666365, -0.47428721, -0.87652045, 0.86726135),
    (0.0, 0.0, 0.0, 1.0),
)
XTRAINER_FRONT_CAMERA_TO_RIGHT_BASE = (
    (-0.01118903, 0.86250937, -0.50547409, 0.55399346),
    (0.99941605, 0.02846095, 0.02646237, -0.54383910),
    (0.03723179, -0.50478929, -0.86206388, 0.88715482),
    (0.0, 0.0, 0.0, 1.0),
)
XTRAINER_TRAJECTORY_COLORS = ("#00e5ff", "#ff9d00")
XTRAINER_TCP_OFFSETS_M = ((0.0, 0.02, 0.22), (0.0, -0.02, 0.22))
_SEGMENTATION_FILES = {
    "cam_high": "segmentation_primary.npz",
    "cam_left_wrist": "segmentation_primary_left_wrist.npz",
    "cam_right_wrist": "segmentation_primary_right_wrist.npz",
}
_REQUIRED_EPISODE_FILES = ("episode.hdf5", "instructions.json", *(f"{camera}.mp4" for camera in XTRAINER_CAMERAS))
_NORMALIZE_STATS_KEY = "_normalize_stats"
_INITIAL_STATIC_EPS = 1e-2
_EEF20_DIM = 20


def _rotation_from_xyzw(quaternion: Sequence[float]) -> np.ndarray:
    """Convert an XTrainer ``[qx,qy,qz,qw]`` quaternion to a rotation matrix."""

    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError(f"quaternion must contain four finite xyzw values, got {quaternion}")
    norm = float(np.linalg.norm(q))
    if norm <= 1e-8:
        raise ValueError("quaternion norm must be positive")
    x, y, z, w = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def xtrainer_eep_to_eef20(eep: np.ndarray, action_frame: str = "canonical") -> np.ndarray:
    """Convert bimanual ``[xyz, quat_xyzw, grip]`` state to canonical EEF20.

    Each arm stays in its own base; ``canonical`` emits each gripper's TCP and
    turns the backwards-mounted right base so both arms share x forward / y
    left / z up.
    """

    values = np.asarray(eep, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 16:
        raise ValueError(f"XTrainer state_eep must have shape (N,16), got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("XTrainer state_eep contains non-finite values")
    check_action_frame(action_frame)
    arms = []
    for offset, frame in zip((0, 8), XTRAINER_FRAMES):
        pose = values[:, offset : offset + 8]
        quat = pose[:, 3:7]
        norms = np.linalg.norm(quat, axis=-1)
        if np.any(norms <= 1e-8):
            raise ValueError("XTrainer state_eep contains a zero-norm quaternion")
        quat = quat / norms[:, None]
        arm = np.concatenate([pose[:, :3], quat_xyzw_to_rot6d(quat), pose[:, 7:8]], axis=-1)
        arms.append(arm if action_frame == "legacy" else to_canonical_arm10(arm, frame))
    return np.concatenate(arms, axis=-1).astype(np.float32)


def project_xtrainer_eep_to_front(
    eep: np.ndarray,
    camera_to_base: np.ndarray,
    intrinsics: Sequence[float],
    distortion: Sequence[float],
    tcp_offset_m: Sequence[float],
) -> np.ndarray:
    """Project one arm's ``[xyz,quat_xyzw,...]`` EEP sequence into front pixels."""

    poses = np.asarray(eep, dtype=np.float64)
    transform = np.asarray(camera_to_base, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] < 7:
        raise ValueError(f"eep must have shape (N,>=7), got {poses.shape}")
    if transform.shape != (4, 4):
        raise ValueError(f"camera_to_base must have shape (4,4), got {transform.shape}")
    tcp_offset = np.asarray(tcp_offset_m, dtype=np.float64)
    if tcp_offset.shape != (3,) or not np.isfinite(tcp_offset).all():
        raise ValueError(f"tcp_offset_m must contain three finite xyz values, got {tcp_offset_m}")
    fx, fy, cx, cy = (float(value) for value in intrinsics)
    camera_matrix = np.array(((fx, 0.0, cx), (0.0, fy, cy), (0.0, 0.0, 1.0)))
    distortion_values = np.asarray(distortion, dtype=np.float64)
    base_to_camera = np.linalg.inv(transform)

    points_camera = np.full((len(poses), 3), np.nan, dtype=np.float64)
    for index, pose in enumerate(poses):
        if not np.isfinite(pose[:7]).all():
            continue
        tcp_base = pose[:3] + _rotation_from_xyzw(pose[3:7]) @ tcp_offset
        points_camera[index] = (base_to_camera @ np.append(tcp_base, 1.0))[:3]

    uv = np.full((len(poses), 2), np.nan, dtype=np.float32)
    valid = np.isfinite(points_camera).all(axis=1) & (points_camera[:, 2] > 1e-6)
    if valid.any():
        projected = cv2.projectPoints(
            points_camera[valid],
            np.zeros(3),
            np.zeros(3),
            camera_matrix,
            distortion_values,
        )[0].reshape(-1, 2)
        uv[valid] = projected.astype(np.float32)
    return uv


def _split_episode_indices(size: int, split: str, val_fraction: float, seed: int) -> set[int]:
    """Return deterministic train/val episode indices without global RNG state."""

    if val_fraction <= 0.0 or size < 2:
        return set(range(size))
    n_val = min(size - 1, max(1, int(round(size * val_fraction))))
    permutation = np.random.default_rng(seed).permutation(size)
    val_indices = set(int(index) for index in permutation[:n_val])
    if split == "val":
        return val_indices
    return set(range(size)).difference(val_indices)


def _mask_sequence_to_boxes(mask_sequence: np.ndarray, padding: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Convert ``(T,H,W)`` masks to normalized ``xyxy`` boxes and validity."""

    if mask_sequence.ndim != 3:
        raise ValueError(f"segmentation mask must have shape (T,H,W), got {mask_sequence.shape}")
    _, height, width = mask_sequence.shape
    if height <= 0 or width <= 0:
        raise ValueError(f"segmentation mask has invalid spatial shape {mask_sequence.shape}")

    rows = np.any(mask_sequence, axis=2)
    columns = np.any(mask_sequence, axis=1)
    valid = np.any(rows, axis=1)

    y1 = np.argmax(rows, axis=1)
    x1 = np.argmax(columns, axis=1)
    y2 = height - np.argmax(rows[:, ::-1], axis=1)
    x2 = width - np.argmax(columns[:, ::-1], axis=1)

    padding = max(0, int(padding))
    boxes = np.stack(
        [
            np.maximum(0, x1 - padding) / width,
            np.maximum(0, y1 - padding) / height,
            np.minimum(width, x2 + padding) / width,
            np.minimum(height, y2 + padding) / height,
        ],
        axis=-1,
    ).astype(np.float32)
    boxes[~valid] = 0.0
    return boxes, valid.astype(bool)


def _source_box_to_canvas(box: Sequence[float], view_index: int, multiview: bool) -> tuple[float, ...]:
    """Map normalized source-view coordinates to OpenWAM's L-shaped canvas."""

    x1, y1, x2, y2 = (float(value) for value in box)
    if not multiview:
        return x1, y1, x2, y2
    if view_index == 0:
        return x1, y1 * (2.0 / 3.0), x2, y2 * (2.0 / 3.0)
    x_offset = 0.0 if view_index == 1 else 0.5
    return (
        x_offset + x1 * 0.5,
        (2.0 / 3.0) + y1 * (1.0 / 3.0),
        x_offset + x2 * 0.5,
        (2.0 / 3.0) + y2 * (1.0 / 3.0),
    )


def _crop_source_box(box: Sequence[float], window: Sequence[float]) -> Optional[np.ndarray]:
    """Re-express a normalized full-image box inside a crop window; None when nothing is left."""

    x0, y0, keep_w, keep_h = window
    cropped = np.clip(
        (np.asarray(box, dtype=np.float32) - (x0, y0, x0, y0)) / (keep_w, keep_h, keep_w, keep_h), 0.0, 1.0
    )
    if cropped[2] <= cropped[0] or cropped[3] <= cropped[1]:
        return None
    return cropped


def _rotate_source_box_180(box: Sequence[float]) -> np.ndarray:
    """Rotate a normalized xyxy box with its source image."""

    x1, y1, x2, y2 = (float(value) for value in box)
    return np.asarray((1.0 - x2, 1.0 - y2, 1.0 - x1, 1.0 - y1), dtype=np.float32)


class XTrainerDataset(BaseDataset):
    """Multi-task XTrainer dataset with optional per-frame bbox and trajectory rendering."""

    @classmethod
    def from_config(cls, config, split: str = "train") -> "XTrainerDataset":
        tasks = get_cfg(config, "tasks")
        camera_layout = get_cfg(config, "camera_layout", list(XTRAINER_CAMERAS))
        camera_rotations_degrees = get_cfg(
            config,
            "camera_rotations_degrees",
            XTRAINER_CAMERA_ROTATIONS_DEGREES,
        )
        unify_action_map = get_cfg(config, "unify_action_map")
        bbox_colors = get_cfg(config, "bbox_colors", ("#ff3030", "#00ff66", "#00aaff"))
        bbox_views = get_cfg(config, "bbox_views", ("cam_high",))
        bbox_augmentation = get_cfg(config, "bbox_augmentation", {}) or {}
        traj_augmentation = get_cfg(config, "traj_augmentation", {}) or {}
        traj_tcp_augmentation = get_cfg(config, "traj_tcp_augmentation", {}) or {}
        front_camera_to_left_base = get_cfg(
            config, "front_camera_to_left_base", XTRAINER_FRONT_CAMERA_TO_LEFT_BASE
        )
        front_camera_to_right_base = get_cfg(
            config, "front_camera_to_right_base", XTRAINER_FRONT_CAMERA_TO_RIGHT_BASE
        )
        aug_get = bbox_augmentation.get if hasattr(bbox_augmentation, "get") else (lambda key, default: default)
        traj_aug_get = (
            traj_augmentation.get
            if hasattr(traj_augmentation, "get")
            else (lambda key, default: default)
        )
        return cls(
            dataset_dir=str(get_cfg(config, "dataset_dir")),
            tasks=None if tasks is None else list(tasks),
            num_frames=int(get_cfg(config, "num_frames", 33)),
            video_stride=int(get_cfg(config, "video_stride", 4)),
            window_stride=int(get_cfg(config, "window_stride", 1)),
            height=int(get_cfg(config, "height", 384)),
            width=int(get_cfg(config, "width", 320)),
            split=split,
            multiview=bool(get_cfg(config, "multiview", True)),
            camera_layout=list(camera_layout),
            camera_rotations_degrees=dict(camera_rotations_degrees),
            target_camera=str(get_cfg(config, "target_camera", "cam_high")),
            overlay_bbox=bool(get_cfg(config, "overlay_bbox", True)),
            overlay_traj=bool(get_cfg(config, "overlay_traj", False)),
            bbox_views=tuple(str(camera) for camera in bbox_views),
            bbox_colors=tuple(str(color) for color in bbox_colors),
            bbox_width=int(get_cfg(config, "bbox_width", 3)),
            bbox_padding=int(get_cfg(config, "bbox_padding", 2)),
            segmentation_mode=str(get_cfg(config, "segmentation_mode", "union")),
            bbox_augmentation_enabled=bool(aug_get("enabled", False)),
            bbox_augmentation_prob=float(aug_get("probability", 1.0)),
            bbox_translation_prob=float(aug_get("translation_prob", 0.5)),
            bbox_translation_ratio=float(aug_get("translation_ratio", 0.08)),
            bbox_translation_border=str(aug_get("translation_border", "reflect")),
            bbox_cutmix_prob=float(aug_get("cutmix_prob", 0.3)),
            bbox_cutmix_min_ratio=float(aug_get("cutmix_min_ratio", 0.5)),
            bbox_cutmix_max_ratio=float(aug_get("cutmix_max_ratio", 0.8)),
            val_fraction=float(get_cfg(config, "val_fraction", 0.0)),
            split_seed=int(get_cfg(config, "split_seed", 42)),
            normalize_mode=get_cfg(config, "normalize_mode"),
            normalization_stats_path=get_cfg(config, "normalization_stats_path"),
            action_frame=str(get_cfg(config, "action_frame", "canonical")),
            unify_action=bool(get_cfg(config, "unify_action", False)),
            unify_action_map=None if unify_action_map is None else list(unify_action_map),
            color_jitter=get_cfg(config, "color_jitter"),
            emit_action_chunk_traj=bool(get_cfg(config, "emit_action_chunk_traj", False)),
            traj_num_waypoints=int(get_cfg(config, "traj_num_waypoints", 10)),
            traj_tcp_offsets_m=tuple(
                tuple(float(value) for value in offset)
                for offset in get_cfg(config, "traj_tcp_offsets_m", XTRAINER_TCP_OFFSETS_M)
            ),
            traj_horizon_chunks=get_cfg(config, "traj_horizon_chunks", (2, 3)),
            spatial_condition_augment=bool(get_cfg(config, "spatial_condition_augment", True)),
            bbox_jitter_fraction=float(get_cfg(config, "bbox_jitter_fraction", 0.05)),
            point_jitter_fraction=float(get_cfg(config, "point_jitter_fraction", 0.05)),
            traj_keypoint_range=tuple(get_cfg(config, "traj_keypoint_range", (3, 5))),
            traj_keypoint_probability=float(get_cfg(config, "traj_keypoint_probability", 0.5)),
            traj_noise_range=tuple(get_cfg(config, "traj_noise_range", (0.01, 0.02))),
            visual_prompt=get_cfg(config, "visual_prompt"),
            max_boxes_per_view=int(get_cfg(config, "max_boxes_per_view", 5)),
            traj_augmentation_enabled=bool(traj_aug_get("enabled", False)),
            traj_augmentation_prob=float(traj_aug_get("probability", 1.0)),
            traj_global_shift_std_px=float(traj_aug_get("global_shift_std_px", 2.0)),
            traj_smooth_jitter_std_px=float(traj_aug_get("smooth_jitter_std_px", 1.0)),
            traj_noise_max_px=float(traj_aug_get("max_abs_px", 4.0)),
            traj_min_waypoints=int(
                traj_aug_get("min_waypoints", get_cfg(config, "traj_num_waypoints", 10))
            ),
            traj_max_waypoints=int(
                traj_aug_get("max_waypoints", get_cfg(config, "traj_num_waypoints", 10))
            ),
            traj_colors=tuple(
                str(color) for color in get_cfg(config, "traj_colors", XTRAINER_TRAJECTORY_COLORS)
            ),
            traj_width=int(get_cfg(config, "traj_width", 4)),
            front_image_size=tuple(get_cfg(config, "front_image_size", XTRAINER_FRONT_IMAGE_SIZE)),
            front_intrinsics=tuple(get_cfg(config, "front_intrinsics", XTRAINER_FRONT_INTRINSICS)),
            front_distortion=tuple(get_cfg(config, "front_distortion", XTRAINER_FRONT_DISTORTION)),
            front_camera_to_left_base=np.asarray(front_camera_to_left_base, dtype=np.float64),
            front_camera_to_right_base=np.asarray(front_camera_to_right_base, dtype=np.float64),
            traj_tcp_augmentation_enabled=bool(get_cfg(traj_tcp_augmentation, "enabled", False)),
            traj_tcp_augmentation_prob=float(get_cfg(traj_tcp_augmentation, "probability", 0.5)),
            traj_tcp_augmentation_max_delta_m=tuple(
                float(value) for value in get_cfg(traj_tcp_augmentation, "max_delta_m", (0.005, 0.005, 0.02))
            ),
            traj_vertex_mode=str(get_cfg(config, "traj_vertex_mode", "arc_length")),
            traj_keypoints_follow_horizon=bool(get_cfg(config, "traj_keypoints_follow_horizon", False)),
        )

    def __init__(
        self,
        dataset_dir: str,
        *,
        tasks: Optional[Sequence[str]] = None,
        num_frames: int = 33,
        video_stride: int = 4,
        window_stride: int = 1,
        height: int = 384,
        width: int = 320,
        split: str = "train",
        multiview: bool = True,
        camera_layout: Sequence[str] = XTRAINER_CAMERAS,
        camera_rotations_degrees: Optional[dict[str, int]] = None,
        target_camera: str = "cam_high",
        overlay_bbox: bool = True,
        overlay_traj: bool = False,
        bbox_views: Sequence[str] = ("cam_high",),
        bbox_colors: Sequence[str] = ("#ff3030", "#00ff66", "#00aaff"),
        bbox_width: int = 3,
        bbox_padding: int = 2,
        segmentation_mode: str = "union",
        bbox_augmentation_enabled: bool = False,
        bbox_augmentation_prob: float = 1.0,
        bbox_translation_prob: float = 0.5,
        bbox_translation_ratio: float = 0.08,
        bbox_translation_border: str = "reflect",
        bbox_cutmix_prob: float = 0.3,
        bbox_cutmix_min_ratio: float = 0.5,
        bbox_cutmix_max_ratio: float = 0.8,
        val_fraction: float = 0.0,
        split_seed: int = 42,
        normalize_mode: Optional[str] = None,
        normalization_stats_path: Optional[str] = None,
        action_frame: str = "canonical",
        unify_action: bool = False,
        unify_action_map: Optional[Sequence[Any]] = None,
        color_jitter: Optional[Any] = None,
        emit_action_chunk_traj: bool = False,
        traj_num_waypoints: int = 10,
        traj_tcp_offsets_m: Sequence[Sequence[float]] = XTRAINER_TCP_OFFSETS_M,
        traj_horizon_chunks: float | Sequence[float] = (2, 3),
        spatial_condition_augment: bool = True,
        bbox_jitter_fraction: float = 0.05,
        point_jitter_fraction: float = 0.05,
        traj_keypoint_range: Sequence[int] = (3, 5),
        traj_keypoint_probability: float = 0.5,
        traj_noise_range: Sequence[float] = (0.01, 0.02),
        visual_prompt: Optional[Any] = None,
        max_boxes_per_view: int = 5,
        traj_augmentation_enabled: bool = False,
        traj_augmentation_prob: float = 1.0,
        traj_global_shift_std_px: float = 2.0,
        traj_smooth_jitter_std_px: float = 1.0,
        traj_noise_max_px: float = 4.0,
        traj_min_waypoints: Optional[int] = None,
        traj_max_waypoints: Optional[int] = None,
        traj_colors: Sequence[str] = XTRAINER_TRAJECTORY_COLORS,
        traj_width: int = 4,
        front_image_size: Sequence[int] = XTRAINER_FRONT_IMAGE_SIZE,
        front_intrinsics: Sequence[float] = XTRAINER_FRONT_INTRINSICS,
        front_distortion: Sequence[float] = XTRAINER_FRONT_DISTORTION,
        front_camera_to_left_base: Sequence[Sequence[float]] = XTRAINER_FRONT_CAMERA_TO_LEFT_BASE,
        front_camera_to_right_base: Sequence[Sequence[float]] = XTRAINER_FRONT_CAMERA_TO_RIGHT_BASE,
        traj_tcp_augmentation_enabled: bool = False,
        traj_tcp_augmentation_prob: float = 0.5,
        traj_tcp_augmentation_max_delta_m: Sequence[float] = (0.005, 0.005, 0.02),
        traj_vertex_mode: str = "arc_length",
        traj_keypoints_follow_horizon: bool = False,
    ):
        super().__init__()
        root = Path(dataset_dir).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(f"XTrainer dataset directory does not exist: {root}")
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        if num_frames < 2:
            raise ValueError(f"num_frames must be >= 2, got {num_frames}")
        if height % 32 or width % 32:
            raise ValueError(f"height and width must be divisible by 32, got {height}x{width}")
        if tuple(camera_layout) != XTRAINER_CAMERAS:
            raise ValueError(f"camera_layout must use top/left/right order {XTRAINER_CAMERAS}, got {camera_layout}")
        rotations = dict(XTRAINER_CAMERA_ROTATIONS_DEGREES)
        if camera_rotations_degrees is not None:
            rotations.update({str(key): int(value) for key, value in camera_rotations_degrees.items()})
        unknown_rotation_cameras = set(rotations).difference(XTRAINER_CAMERAS)
        if unknown_rotation_cameras:
            raise ValueError(f"camera rotations contain unknown cameras: {sorted(unknown_rotation_cameras)}")
        if any(value not in (0, 180) for value in rotations.values()):
            raise ValueError("camera rotations must be 0 or 180 degrees")
        if target_camera not in XTRAINER_CAMERAS:
            raise ValueError(f"target_camera must be one of {XTRAINER_CAMERAS}, got {target_camera!r}")
        unknown_bbox_views = set(bbox_views).difference(XTRAINER_CAMERAS)
        if unknown_bbox_views:
            raise ValueError(f"bbox_views contains unknown cameras: {sorted(unknown_bbox_views)}")
        if set(bbox_views) - {"cam_high"}:
            raise ValueError("boxes are mapped through the front_image_size crop, so bbox_views must be cam_high only")
        if len(bbox_colors) != 3:
            raise ValueError(f"bbox_colors must contain one color per camera, got {bbox_colors}")
        if any(len(color) != 7 or not color.startswith("#") for color in bbox_colors):
            raise ValueError(f"bbox_colors must use #RRGGBB strings, got {bbox_colors}")
        if len(traj_colors) != 2:
            raise ValueError(f"traj_colors must contain left/right colors, got {traj_colors}")
        if any(len(color) != 7 or not color.startswith("#") for color in traj_colors):
            raise ValueError(f"traj_colors must use #RRGGBB strings, got {traj_colors}")
        if segmentation_mode not in ("union", "instance"):
            raise ValueError("segmentation_mode must be 'union' or 'instance'")
        probability_values = {
            "bbox_augmentation_prob": bbox_augmentation_prob,
            "bbox_translation_prob": bbox_translation_prob,
            "bbox_cutmix_prob": bbox_cutmix_prob,
        }
        for name, value in probability_values.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1], got {value}")
        if not 0.0 <= bbox_translation_ratio <= 1.0:
            raise ValueError(f"bbox_translation_ratio must lie in [0, 1], got {bbox_translation_ratio}")
        if bbox_translation_border not in ("white", "reflect"):
            raise ValueError("bbox_translation_border must be 'white' or 'reflect'")
        if not 0.0 < bbox_cutmix_min_ratio <= bbox_cutmix_max_ratio <= 1.0:
            raise ValueError(
                "bbox cutmix ratios must satisfy 0 < min_ratio <= max_ratio <= 1, got "
                f"{bbox_cutmix_min_ratio}, {bbox_cutmix_max_ratio}"
            )
        if not 0.0 <= val_fraction < 1.0:
            raise ValueError(f"val_fraction must lie in [0, 1), got {val_fraction}")
        if traj_num_waypoints <= 0:
            raise ValueError("traj_num_waypoints must be positive")
        if len(traj_tcp_offsets_m) != 2:
            raise ValueError("traj_tcp_offsets_m must contain left/right xyz offsets")
        if isinstance(traj_horizon_chunks, (int, float)):
            horizon_chunks = (float(traj_horizon_chunks), float(traj_horizon_chunks))
        else:
            horizon_chunks = tuple(float(value) for value in traj_horizon_chunks)
        if len(horizon_chunks) != 2 or horizon_chunks[0] <= 0 or horizon_chunks[0] > horizon_chunks[1]:
            raise ValueError("traj_horizon_chunks must be a positive number or [min,max]; train samples uniformly")
        keypoint_range = tuple(int(value) for value in traj_keypoint_range)
        if len(keypoint_range) != 2 or keypoint_range[0] < 2 or keypoint_range[0] > keypoint_range[1]:
            raise ValueError("traj_keypoint_range must satisfy 2 <= min <= max")
        noise_range = tuple(float(value) for value in traj_noise_range)
        if len(noise_range) != 2 or noise_range[0] < 0.0 or noise_range[0] > noise_range[1]:
            raise ValueError("traj_noise_range must satisfy 0 <= min <= max")
        if not 0.0 <= float(traj_keypoint_probability) <= 1.0:
            raise ValueError("traj_keypoint_probability must lie in [0,1]")
        if int(max_boxes_per_view) <= 0:
            raise ValueError("max_boxes_per_view must be positive")
        for name, value in (
            ("bbox_jitter_fraction", bbox_jitter_fraction),
            ("point_jitter_fraction", point_jitter_fraction),
        ):
            if not 0.0 <= float(value) <= 0.5:
                raise ValueError(f"{name} must lie in [0,0.5]")
        if not 0.0 <= traj_augmentation_prob <= 1.0:
            raise ValueError("traj_augmentation_prob must lie in [0,1]")
        if min(traj_global_shift_std_px, traj_smooth_jitter_std_px, traj_noise_max_px) < 0.0:
            raise ValueError("trajectory noise magnitudes must be non-negative")
        traj_min_waypoints = traj_num_waypoints if traj_min_waypoints is None else traj_min_waypoints
        traj_max_waypoints = traj_num_waypoints if traj_max_waypoints is None else traj_max_waypoints
        if not 1 <= traj_min_waypoints <= traj_max_waypoints <= traj_num_waypoints:
            raise ValueError(
                "trajectory augmentation waypoints must satisfy "
                "1 <= min_waypoints <= max_waypoints <= traj_num_waypoints"
            )
        if overlay_traj and not emit_action_chunk_traj:
            raise ValueError("overlay_traj requires emit_action_chunk_traj=true")
        if len(front_image_size) != 2 or any(int(value) <= 0 for value in front_image_size):
            raise ValueError(f"front_image_size must be positive [width,height], got {front_image_size}")
        if len(front_intrinsics) != 4:
            raise ValueError(f"front_intrinsics must be [fx,fy,cx,cy], got {front_intrinsics}")
        if len(front_distortion) not in (4, 5, 8, 12, 14):
            raise ValueError(f"front_distortion has unsupported length {len(front_distortion)}")
        tcp_delta = np.asarray(traj_tcp_augmentation_max_delta_m, dtype=np.float64)
        if tcp_delta.shape != (3,) or not np.isfinite(tcp_delta).all() or (tcp_delta < 0).any():
            raise ValueError("traj_tcp_augmentation.max_delta_m must contain three finite nonnegative values")
        if traj_vertex_mode not in TRAJ_VERTEX_MODES:
            raise ValueError(f"traj_vertex_mode must be one of {TRAJ_VERTEX_MODES}, got {traj_vertex_mode!r}")
        if not 0.0 <= float(traj_tcp_augmentation_prob) <= 1.0:
            raise ValueError("traj_tcp_augmentation.probability must lie in [0,1]")

        self.dataset_dir = str(root)
        self.split = split
        self.num_frames = int(num_frames)
        self.num_action_steps = self.num_frames - 1
        self.video_stride = max(1, int(video_stride))
        self.window_stride = max(1, int(window_stride))
        self._video_sample_indices = list(range(0, self.num_frames, self.video_stride))
        self.num_video_frames = len(self._video_sample_indices)
        self.height = int(height)
        self.width = int(width)
        self.multiview = bool(multiview)
        self.camera_layout = list(camera_layout)
        self.camera_rotations_degrees = rotations
        self.target_camera = target_camera
        self.overlay_bbox = bool(overlay_bbox)
        self.overlay_traj = bool(overlay_traj)
        self.bbox_views = frozenset(bbox_views)
        self.bbox_colors = tuple(bbox_colors)
        self.bbox_width = max(1, int(bbox_width))
        self.bbox_padding = max(0, int(bbox_padding))
        self.segmentation_mode = segmentation_mode
        self.bbox_augmentation_enabled = bool(bbox_augmentation_enabled) and split == "train"
        self.bbox_augmentation_prob = float(bbox_augmentation_prob)
        self.bbox_translation_prob = float(bbox_translation_prob)
        self.bbox_translation_ratio = float(bbox_translation_ratio)
        self.bbox_translation_border = bbox_translation_border
        self.bbox_cutmix_prob = float(bbox_cutmix_prob)
        self.bbox_cutmix_min_ratio = float(bbox_cutmix_min_ratio)
        self.bbox_cutmix_max_ratio = float(bbox_cutmix_max_ratio)
        self.emit_action_chunk_traj = bool(emit_action_chunk_traj)
        self.traj_num_waypoints = int(traj_num_waypoints)
        self.traj_tcp_offsets_m = tuple(
            np.asarray(offset, dtype=np.float64) for offset in traj_tcp_offsets_m
        )
        if any(offset.shape != (3,) or not np.isfinite(offset).all() for offset in self.traj_tcp_offsets_m):
            raise ValueError("traj_tcp_offsets_m must contain two finite xyz vectors")
        self.traj_horizon_chunks = horizon_chunks
        self.spatial_condition_augment = bool(spatial_condition_augment) and split == "train"
        self.traj_tcp_augmentation_enabled = bool(traj_tcp_augmentation_enabled) and self.spatial_condition_augment
        self.traj_tcp_augmentation_prob = float(traj_tcp_augmentation_prob)
        self.traj_tcp_augmentation_max_delta_m = tcp_delta
        self.traj_vertex_mode = str(traj_vertex_mode)
        self.traj_keypoints_follow_horizon = bool(traj_keypoints_follow_horizon)
        self.bbox_jitter_fraction = float(bbox_jitter_fraction)
        self.point_jitter_fraction = float(point_jitter_fraction)
        self.traj_keypoint_range = keypoint_range
        self.traj_keypoint_probability = float(traj_keypoint_probability)
        self.traj_noise_range = noise_range
        self.visual_prompt = build_visual_prompt_config(visual_prompt, split=split)
        self.max_boxes_per_view = int(max_boxes_per_view)
        self.traj_augmentation_enabled = bool(traj_augmentation_enabled) and split == "train"
        self.traj_augmentation_prob = float(traj_augmentation_prob)
        self.traj_global_shift_std_px = float(traj_global_shift_std_px)
        self.traj_smooth_jitter_std_px = float(traj_smooth_jitter_std_px)
        self.traj_noise_max_px = float(traj_noise_max_px)
        self.traj_min_waypoints = int(traj_min_waypoints)
        self.traj_max_waypoints = int(traj_max_waypoints)
        self.traj_colors = tuple(traj_colors)
        self.traj_width = max(1, int(traj_width))
        self.front_image_size = tuple(int(value) for value in front_image_size)
        front_slot = (self.width, int(round(self.height * (2.0 / 3.0)))) if self.multiview else (self.width, self.height)
        # Every camera is center-cropped to its slot aspect before resizing; this is the normalized
        # (x0, y0, w, h) window of the full head image that the canvas shows.
        self.front_crop_window = aspect_crop_window(*self.front_image_size, *front_slot)
        self.front_intrinsics = tuple(float(value) for value in front_intrinsics)
        self.front_distortion = tuple(float(value) for value in front_distortion)
        self.front_camera_to_bases = (
            np.asarray(front_camera_to_left_base, dtype=np.float64),
            np.asarray(front_camera_to_right_base, dtype=np.float64),
        )
        for name, transform in zip(("left", "right"), self.front_camera_to_bases):
            if transform.shape != (4, 4) or not np.isfinite(transform).all():
                raise ValueError(f"front_camera_to_{name}_base must be a finite 4x4 matrix")
        self.action_mode = "eef"
        self.action_frame = check_action_frame(action_frame)
        self.normalize_mode = normalize_mode if normalize_mode not in ("", "none", "null") else None
        self._unify_action = bool(unify_action)

        task_names = sorted(tasks) if tasks is not None else sorted(path.name for path in root.iterdir() if path.is_dir())
        unknown_tasks = [task for task in task_names if not (root / task).is_dir()]
        if unknown_tasks:
            raise FileNotFoundError(f"XTrainer task directories do not exist: {unknown_tasks}")

        episodes: list[dict[str, Any]] = []
        for task_name in task_names:
            for hdf5_path in sorted((root / task_name).glob("episode_*/episode.hdf5")):
                episode_dir = hdf5_path.parent
                missing = [name for name in _REQUIRED_EPISODE_FILES if not (episode_dir / name).is_file()]
                if missing:
                    continue
                with h5py.File(hdf5_path, "r") as handle:
                    if "observations/state_qpos" not in handle or "observations/state_eep" not in handle:
                        raise KeyError(f"{hdf5_path} is missing observations/state_qpos or observations/state_eep")
                    state_shape = handle["observations/state_qpos"].shape
                    eep_shape = handle["observations/state_eep"].shape
                    state_qpos = handle["observations/state_qpos"][:]
                if len(state_shape) != 2 or eep_shape != (state_shape[0], 16):
                    raise ValueError(
                        f"EEF-mode XTrainer requires observations/state_eep shape "
                        f"({state_shape[0]},16), got {eep_shape} in {hdf5_path}"
                    )
                if state_shape[0] < 2:
                    continue
                state_delta = np.abs(state_qpos - state_qpos[0:1])
                moving_indices = np.flatnonzero(np.any(state_delta > _INITIAL_STATIC_EPS, axis=1))
                if not len(moving_indices):
                    continue
                first_moving_frame = max(int(moving_indices[0]) - 1, 0)
                subtasks = []
                meta_path = episode_dir / "meta.json"
                if meta_path.is_file():
                    with open(meta_path, encoding="utf-8") as meta_handle:
                        meta_payload = json.load(meta_handle)
                    raw_subtasks = meta_payload.get("subtasks") or []
                    if isinstance(raw_subtasks, list):
                        for segment in raw_subtasks:
                            if not isinstance(segment, dict):
                                continue
                            text = str(segment.get("text") or "").strip()
                            if not text:
                                continue
                            start_frame = int(segment.get("start_frame", 0))
                            end_frame = int(segment.get("end_frame", state_shape[0] - 1))
                            if end_frame < start_frame:
                                continue
                            subtasks.append(
                                {
                                    "start_frame": start_frame,
                                    "end_frame": end_frame,
                                    "text": text,
                                    "text_zh": str(segment.get("text_zh") or "").strip(),
                                }
                            )
                episodes.append(
                    {
                        "dir": episode_dir,
                        "hdf5": hdf5_path,
                        "task": task_name,
                        "length": int(state_shape[0]),
                        "first_moving_frame": first_moving_frame,
                        "subtasks": subtasks,
                    }
                )
        if not episodes:
            raise FileNotFoundError(f"No valid converted XTrainer episodes found under {root}")

        selected = _split_episode_indices(len(episodes), split, val_fraction, split_seed)
        self._episodes = [episode for index, episode in enumerate(episodes) if index in selected]
        if not self._episodes:
            raise ValueError(f"No XTrainer episodes selected for split={split!r}")

        self._window_index: list[tuple[int, int]] = []
        for episode_index, episode in enumerate(self._episodes):
            episode_length = episode["length"]
            max_start = max(0, episode_length - self.num_frames) if split == "val" else episode_length - 2
            self._window_index.extend(
                (episode_index, start)
                for start in range(episode["first_moving_frame"], max_start + 1, self.window_stride)
            )
        if not self._window_index:
            raise ValueError(f"No XTrainer windows selected for split={split!r}")

        self._raw_action_dim = _EEF20_DIM
        self._unify_dst_index: Optional[np.ndarray] = None
        if self._unify_action:
            spec = list(range(self._raw_action_dim)) if unify_action_map is None else unify_action_map
            self._unify_dst_index = parse_unify_spec(spec, UNIFY_DIM)
            if self._unify_dst_index.shape[0] != self._raw_action_dim:
                raise ValueError(
                    f"unify_action_map maps {self._unify_dst_index.shape[0]} dimensions, "
                    f"but XTrainer produces {self._raw_action_dim}"
                )
        self._action_dim = UNIFY_DIM if self._unify_dst_index is not None else self._raw_action_dim

        self._action_normalizer: Optional[Normalizer] = None
        self._state_normalizer: Optional[Normalizer] = None
        self._mode_stats: Optional[dict] = None
        self.normalization_stats_path: Optional[str] = None
        if self.normalize_mode is not None:
            if self.normalize_mode not in YAML_TO_NORM_MODE:
                raise ValueError(
                    f"normalize_mode must be one of {list(YAML_TO_NORM_MODE)} or null, got {self.normalize_mode!r}"
                )
            if normalization_stats_path is None or not Path(normalization_stats_path).is_file():
                raise FileNotFoundError(
                    "XTrainer normalization requires an explicit existing normalization_stats_path; "
                    "set normalize_mode: null to use raw values"
                )
            check_stats_action_frame(normalization_stats_path, self.action_frame)
            mode_stats = load_mode_stats(str(normalization_stats_path), "eef")
            if mode_stats is None:
                raise ValueError(f"{normalization_stats_path} has no 'eef' statistics block")
            action_stats = {key: value for key, value in mode_stats.items() if key != _NORMALIZE_STATS_KEY}
            state_stats = mode_stats.get(_NORMALIZE_STATS_KEY, action_stats)
            for name, stats in (("eef", action_stats), ("eef_state", state_stats)):
                if len(stats["mean"]) != self._raw_action_dim:
                    raise ValueError(
                        f"{normalization_stats_path}:{name} has width {len(stats['mean'])}, "
                        f"expected {self._raw_action_dim}"
                    )
            mode = YAML_TO_NORM_MODE[self.normalize_mode]
            self._action_normalizer = Normalizer(mode=mode, stats=action_stats)
            self._state_normalizer = Normalizer(mode=mode, stats=state_stats)
            self._mode_stats = mode_stats
            self.normalization_stats_path = str(normalization_stats_path)

        self._color_jitter = None
        if color_jitter_enabled(color_jitter) and split == "train":
            cfg_get = color_jitter.get if hasattr(color_jitter, "get") else (lambda key, default: default)
            self._color_jitter = VideoColorJitter(
                brightness=float(cfg_get("brightness", 0.2)),
                contrast=float(cfg_get("contrast", 0.2)),
                saturation=float(cfg_get("saturation", 0.2)),
                hue=float(cfg_get("hue", 0.0)),
                probability=float(cfg_get("probability", 1.0)),
            )

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def normalization_stats(self) -> Optional[dict]:
        return dict(self._mode_stats) if self._mode_stats is not None else None

    def denormalize_action(self, action) -> np.ndarray:
        array = np.asarray(action)
        if self._unify_dst_index is not None:
            array = unmap_from_unify(array, self._unify_dst_index)
        if self._action_normalizer is not None:
            array = self._action_normalizer.unnormalize(array)
        return np.asarray(array).copy()

    def __len__(self) -> int:
        return len(self._window_index)

    @lru_cache(maxsize=128)
    def _load_bbox_track(
        self, episode_index: int, camera: str
    ) -> tuple[np.ndarray, np.ndarray, tuple[Optional[str], ...]]:
        """Return boxes (N,K,4), valid (N,K) and per-slot phrases (None = episode task)."""

        episode = self._episodes[episode_index]
        episode_length = episode["length"]
        path = episode["dir"] / _SEGMENTATION_FILES[camera]
        box_path = episode["dir"] / f"bbox_{camera}.npz"
        phrases: tuple[Optional[str], ...] = (None,)
        if not path.is_file() and box_path.is_file():
            # Box tracks (normalized xyxy + valid) from scripts/annotate_xtrainer2_bbox_gemini.py
            # (one object) or scripts/annotate_xtrainer_v3_bbox_red.py (K objects + phrases).
            with np.load(box_path) as payload:
                boxes = np.asarray(payload["boxes"], dtype=np.float32)
                valid = np.asarray(payload["valid"], dtype=bool)
                if boxes.ndim == 3 and "phrases" in payload:
                    phrases = tuple(str(phrase) for phrase in payload["phrases"])
        elif not path.is_file():
            return (np.zeros((episode_length, 1, 4), dtype=np.float32),
                    np.zeros((episode_length, 1), dtype=bool), phrases)
        else:
            boxes, valid = self._load_segmentation_boxes(path)
        if boxes.ndim == 2:
            boxes, valid = boxes[:, None], valid[:, None]
        if len(phrases) != boxes.shape[1]:
            phrases = (None,) * boxes.shape[1]

        if len(boxes) < episode_length:
            pad = episode_length - len(boxes)
            boxes = np.concatenate([boxes, np.zeros((pad, *boxes.shape[1:]), dtype=np.float32)])
            valid = np.concatenate([valid, np.zeros((pad, valid.shape[1]), dtype=bool)])
        return boxes[:episode_length], valid[:episode_length], phrases

    def _load_segmentation_boxes(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        with np.load(path) as payload:
            if self.segmentation_mode == "instance":
                if "instance_masks" not in payload:
                    raise KeyError(f"{path} has no instance_masks")
                masks = np.any(payload["instance_masks"], axis=0)
            else:
                if "union_mask" not in payload:
                    raise KeyError(f"{path} has no union_mask")
                masks = payload["union_mask"]
            return _mask_sequence_to_boxes(np.asarray(masks, dtype=bool), self.bbox_padding)

    def _active_subtask(self, episode: dict[str, Any], frame_index: int) -> Optional[dict[str, Any]]:
        """Return the subtask covering ``frame_index``, if the episode has annotations."""

        for segment in episode.get("subtasks") or []:
            if segment["start_frame"] <= frame_index <= segment["end_frame"]:
                return segment
        return None

    def _task_prompt(self, episode_index: int) -> str:
        episode = self._episodes[episode_index]
        with open(episode["dir"] / "instructions.json", encoding="utf-8") as handle:
            payload = json.load(handle)
        candidates = payload.get("seen") or payload.get("unseen") or []
        if isinstance(candidates, str):
            candidates = [candidates]
        if candidates:
            prompt = random.choice(candidates) if self.split == "train" else candidates[0]
        else:
            meta_path = episode["dir"] / "meta.json"
            with open(meta_path, encoding="utf-8") as handle:
                prompt = json.load(handle).get("task_text") or episode["task"]
        return str(prompt)

    def _get_prompt(self, episode_index: int, frame_index: int = 0) -> tuple[str, str]:
        """Prefer the active subtask text; fall back to task-level instructions.

        Returns ``(prompt, subtask_text)``. ``subtask_text`` is empty when the
        episode has no subtask covering ``frame_index``.
        """

        episode = self._episodes[episode_index]
        active = self._active_subtask(episode, frame_index)
        if active is not None:
            text = str(active["text"])
            return text, text
        return self._task_prompt(episode_index), ""

    def _decode_video(
        self, episode_index: int, absolute_indices: Sequence[int]
    ) -> tuple[list[Image.Image], np.ndarray, np.ndarray]:
        episode = self._episodes[episode_index]
        cameras = self.camera_layout if self.multiview else [self.target_camera]
        frames_by_camera: dict[str, list[Image.Image]] = {}
        for camera in cameras:
            if self.multiview:
                top_height = int(round(self.height * (2.0 / 3.0)))
                decode_height = top_height if camera == self.camera_layout[0] else self.height - top_height
                decode_width = self.width if camera == self.camera_layout[0] else self.width // 2
            else:
                decode_height, decode_width = self.height, self.width
            decoded = decode_video_frames(
                str(episode["dir"] / f"{camera}.mp4"),
                list(absolute_indices),
                decode_height,
                decode_width,
                crop_to_aspect=True,
            )
            if self.camera_rotations_degrees[camera] == 180:
                decoded = [frame.transpose(Image.Transpose.ROTATE_180) for frame in decoded]
            frames_by_camera[camera] = decoded

        video = []
        for time_index in range(len(absolute_indices)):
            if self.multiview:
                video.append(
                    assemble_multiview_layout(
                        {camera: frames_by_camera[camera][time_index] for camera in cameras},
                        self.camera_layout,
                        self.height,
                        self.width,
                    )
                )
            else:
                video.append(frames_by_camera[self.target_camera][time_index])

        canvas_boxes = np.zeros((len(absolute_indices), 3, 4), dtype=np.float32)
        box_valid = np.zeros((len(absolute_indices), 3), dtype=bool)
        for view_index, camera in enumerate(XTRAINER_CAMERAS):
            if camera not in self.bbox_views:
                continue
            if not self.multiview and camera != self.target_camera:
                continue
            track, valid_track, _ = self._load_bbox_track(episode_index, camera)
            for time_index, frame_index in enumerate(absolute_indices):
                if valid_track[frame_index, 0]:
                    box = track[frame_index, 0]
                    if self.camera_rotations_degrees[camera] == 180:
                        box = _rotate_source_box_180(box)
                    box = _crop_source_box(box, self.front_crop_window)
                    if box is None:
                        continue
                    mapped = _source_box_to_canvas(box, view_index, self.multiview)
                    canvas_boxes[time_index, view_index] = mapped
                    box_valid[time_index, view_index] = True
        return video, canvas_boxes, box_valid

    def _spatial_condition_fields(
        self,
        episode_index: int,
        absolute_indices: Sequence[int],
        augment: bool = True,
    ) -> dict[str, Any]:
        """Build the shared fixed-shape bbox/point sequence contract."""

        episode = self._episodes[episode_index]
        boxes_by_frame = {}
        for time_index, frame_index in enumerate(absolute_indices):
            views = []
            for camera in XTRAINER_CAMERAS:
                if camera not in self.bbox_views:
                    views.append(())
                    continue
                track, valid_track, phrases = self._load_bbox_track(episode_index, camera)
                boxes = []
                for slot, phrase in enumerate(phrases):
                    if not valid_track[frame_index, slot]:
                        continue
                    box = track[frame_index, slot]
                    if self.camera_rotations_degrees[camera] == 180:
                        box = _rotate_source_box_180(box)
                    box = _crop_source_box(box, self.front_crop_window)
                    if box is None:
                        continue
                    boxes.append(
                        GroundingBox(
                            phrase=phrase or episode["task"],
                            xyxy=tuple(float(value) for value in box),
                            confidence=1.0,
                        )
                    )
                views.append(tuple(boxes))
            boxes_by_frame[(episode_index, time_index)] = tuple(views)
        return build_bbox_sequence(
            boxes_by_frame,
            episode_index,
            0,
            range(len(absolute_indices)),
            self.max_boxes_per_view,
            self.multiview,
            bbox_jitter_fraction=self.bbox_jitter_fraction if augment and self.spatial_condition_augment else 0.0,
            point_jitter_fraction=self.point_jitter_fraction if augment and self.spatial_condition_augment else 0.0,
        )

    def _draw_boxes(
        self, video: Sequence[Image.Image], canvas_boxes: np.ndarray, box_valid: np.ndarray
    ) -> list[Image.Image]:
        rendered = []
        for time_index, source in enumerate(video):
            frame = source.copy()
            for view_index in np.flatnonzero(box_valid[time_index]):
                x1, y1, x2, y2 = canvas_boxes[time_index, view_index]
                pixel_x1 = int(round(float(x1) * frame.width))
                pixel_y1 = int(round(float(y1) * frame.height))
                pixel_box = (
                    pixel_x1,
                    pixel_y1,
                    max(pixel_x1, int(round(float(x2) * frame.width)) - 1),
                    max(pixel_y1, int(round(float(y2) * frame.height)) - 1),
                )
                draw_bbox_rectangle(frame, pixel_box, color=self.bbox_colors[view_index], width=self.bbox_width)
            rendered.append(frame)
        return rendered

    def _draw_trajectories(
        self,
        video: Sequence[Image.Image],
        canvas_trajectory: np.ndarray,
        trajectory_valid: np.ndarray,
    ) -> list[Image.Image]:
        """Render each frame's remaining action-chunk trajectory."""

        rendered = []
        for time_index, source in enumerate(video):
            frame = source.copy()
            draw_trajectory_visual_prompt(
                frame,
                canvas_trajectory[time_index],
                trajectory_valid[time_index],
                colors=self.traj_colors,
                width=self.traj_width,
                multiview=self.multiview,
            )
            rendered.append(frame)
        return rendered

    def _action_chunk_trajectory_fields(
        self,
        eep: Optional[np.ndarray],
        video_actual_length: int,
        augment: bool = True,
    ) -> dict[str, Any]:
        """Build sampled frames' remaining trajectory over the configured chunk horizon."""

        shape = (self.num_video_frames, 2, self.traj_num_waypoints, 2)
        source = np.zeros(shape, dtype=np.float32)
        canvas = np.zeros(shape, dtype=np.float32)
        valid = np.zeros(shape[:-1], dtype=bool)
        positions = np.zeros((self.num_video_frames, 2, 2), dtype=np.float32)
        position_valid = np.zeros((self.num_video_frames, 2), dtype=bool)
        if not self.emit_action_chunk_traj or eep is None:
            return {
                "traj_2d_sequence": torch.from_numpy(source),
                "traj_canvas_sequence": torch.from_numpy(canvas),
                "traj_valid_sequence": torch.from_numpy(valid),
                "traj_position_canvas_sequence": torch.from_numpy(positions),
                "traj_position_valid_sequence": torch.from_numpy(position_valid),
            }

        image_width, image_height = self.front_image_size
        for arm_index, (arm_start, transform, tcp_offset) in enumerate(
            zip((0, 8), self.front_camera_to_bases, self.traj_tcp_offsets_m)
        ):
            if augment and self.traj_tcp_augmentation_enabled and random.random() < self.traj_tcp_augmentation_prob:
                # One local reference point per arm and window, shared by every future pose.
                tcp_offset = tcp_offset + np.array(
                    [random.uniform(-delta, delta) for delta in self.traj_tcp_augmentation_max_delta_m]
                )
            projected = project_xtrainer_eep_to_front(
                eep[:, arm_start : arm_start + 7],
                transform,
                self.front_intrinsics,
                self.front_distortion,
                tcp_offset,
            )
            if augment and not self.spatial_condition_augment:
                projected, _ = self._augment_projected_trajectory(projected)
            crop_x0, crop_y0, crop_w, crop_h = self.front_crop_window
            normalized_projected = (
                projected / np.array((image_width, image_height), dtype=np.float32) - (crop_x0, crop_y0)
            ) / np.array((crop_w, crop_h), dtype=np.float32)
            for time_index, offset in enumerate(self._video_sample_indices):
                if offset >= video_actual_length or offset >= len(normalized_projected):
                    continue
                point = normalized_projected[offset]
                if np.isfinite(point).all() and (point >= 0.0).all() and (point <= 1.0).all():
                    positions[time_index, arm_index] = point
                    if self.multiview:
                        positions[time_index, arm_index, 1] *= 2.0 / 3.0
                    elif self.target_camera != "cam_high":
                        continue
                    position_valid[time_index, arm_index] = True
            trajectory, sequence_valid = build_prompt_trajectory_sequence(
                normalized_projected, self._video_sample_indices, self.traj_num_waypoints,
                augment=augment and self.spatial_condition_augment,
                keypoint_range=self.traj_keypoint_range,
                noise_range=self.traj_noise_range,
                keypoint_probability=self.traj_keypoint_probability,
                vertex_mode=self.traj_vertex_mode,
                keypoint_length_range=(
                    tuple(max(1, int(round(self.num_frames * chunks))) for chunks in self.traj_horizon_chunks)
                    if self.traj_keypoints_follow_horizon
                    else None
                ),
            )
            for time_index, offset in enumerate(self._video_sample_indices):
                if offset >= video_actual_length:
                    continue
                fixed = trajectory[time_index]
                point_valid = (
                    sequence_valid[time_index]
                    & np.isfinite(fixed).all(axis=1)
                    & (fixed[:, 0] >= 0.0)
                    & (fixed[:, 0] <= 1.0)
                    & (fixed[:, 1] >= 0.0)
                    & (fixed[:, 1] <= 1.0)
                )
                source[time_index, arm_index] = np.nan_to_num(
                    fixed,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                canvas[time_index, arm_index] = source[time_index, arm_index]
                if self.multiview:
                    canvas[time_index, arm_index, :, 1] *= 2.0 / 3.0
                elif self.target_camera != "cam_high":
                    point_valid[:] = False
                valid[time_index, arm_index] = point_valid

        return {
            "traj_2d_sequence": torch.from_numpy(source),
            "traj_canvas_sequence": torch.from_numpy(canvas),
            "traj_valid_sequence": torch.from_numpy(valid),
            "traj_position_canvas_sequence": torch.from_numpy(positions),
            "traj_position_valid_sequence": torch.from_numpy(position_valid),
        }

    def _augment_projected_trajectory(self, projected: np.ndarray) -> tuple[np.ndarray, bool]:
        """Apply one smooth pixel-space perturbation to a complete arm trajectory."""

        output = np.asarray(projected, dtype=np.float32).copy()
        if (
            not self.traj_augmentation_enabled
            or random.random() >= self.traj_augmentation_prob
            or not len(output)
        ):
            return output, False

        global_shift = np.array(
            [
                random.gauss(0.0, self.traj_global_shift_std_px),
                random.gauss(0.0, self.traj_global_shift_std_px),
            ],
            dtype=np.float32,
        )
        num_knots = min(4, len(output))
        knot_times = np.linspace(0.0, len(output) - 1, num_knots)
        knot_noise = np.array(
            [
                [
                    random.gauss(0.0, self.traj_smooth_jitter_std_px),
                    random.gauss(0.0, self.traj_smooth_jitter_std_px),
                ]
                for _ in range(num_knots)
            ],
            dtype=np.float32,
        )
        frame_times = np.arange(len(output), dtype=np.float32)
        smooth_noise = np.stack(
            [
                np.interp(frame_times, knot_times, knot_noise[:, axis])
                for axis in range(2)
            ],
            axis=-1,
        )
        noise = np.clip(
            global_shift + smooth_noise,
            -self.traj_noise_max_px,
            self.traj_noise_max_px,
        )
        finite = np.isfinite(output).all(axis=1)
        output[finite] += noise[finite]
        return output, True

    def _translate_slot(self, image: np.ndarray, dx: int, dy: int) -> np.ndarray:
        """Apply one pre-sampled translation to a camera slot."""

        if dx == 0 and dy == 0:
            return image
        height, width = image.shape[:2]
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        if self.bbox_translation_border == "reflect":
            border_mode = cv2.BORDER_REFLECT_101
            border_value = 0
        else:
            border_mode = cv2.BORDER_CONSTANT
            border_value = (255, 255, 255)
        return cv2.warpAffine(
            image,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=border_mode,
            borderValue=border_value,
        )

    @staticmethod
    def _slot_box(
        canvas_box: np.ndarray,
        slot: tuple[int, int, int, int],
        frame_width: int,
        frame_height: int,
    ) -> tuple[int, int, int, int]:
        """Convert one normalized canvas box to inclusive slot-local pixels."""

        slot_x1, slot_y1, slot_x2, slot_y2 = slot
        local_x1 = max(0, int(round(float(canvas_box[0]) * frame_width)) - slot_x1)
        local_y1 = max(0, int(round(float(canvas_box[1]) * frame_height)) - slot_y1)
        local_x2 = min(
            slot_x2 - slot_x1 - 1,
            int(round(float(canvas_box[2]) * frame_width)) - 1 - slot_x1,
        )
        local_y2 = min(
            slot_y2 - slot_y1 - 1,
            int(round(float(canvas_box[3]) * frame_height)) - 1 - slot_y1,
        )
        return local_x1, local_y1, max(local_x1, local_x2), max(local_y1, local_y2)

    def _augment_video_clip(
        self,
        video: Sequence[Image.Image],
        canvas_boxes: np.ndarray,
        box_valid: np.ndarray,
        canvas_trajectory: Optional[np.ndarray] = None,
        trajectory_valid: Optional[np.ndarray] = None,
    ) -> tuple[list[Image.Image], np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Apply temporally consistent Point-VLA augmentation per camera view.

        A view samples CutMix geometry and translation exactly once. The same
        parameters are reused at every timestep, and all valid boxes are shifted
        with the image content.
        """

        if not self.bbox_augmentation_enabled or random.random() >= self.bbox_augmentation_prob:
            return list(video), canvas_boxes, canvas_trajectory, trajectory_valid

        output = [np.asarray(frame.convert("RGB")).copy() for frame in video]
        augmented_boxes = canvas_boxes.copy()
        augmented_trajectory = None if canvas_trajectory is None else canvas_trajectory.copy()
        augmented_trajectory_valid = None if trajectory_valid is None else trajectory_valid.copy()
        frame_width, frame_height = video[0].size
        top_height = int(round(frame_height * (2.0 / 3.0)))
        half_width = frame_width // 2
        if self.multiview:
            slots = (
                (0, 0, frame_width, top_height),
                (0, top_height, half_width, frame_height),
                (half_width, top_height, frame_width, frame_height),
            )
        else:
            target_view = XTRAINER_CAMERAS.index(self.target_camera)
            slots = tuple((0, 0, frame_width, frame_height) if i == target_view else None for i in range(3))

        for view_index in range(3):
            slot = slots[view_index]
            if slot is None:
                continue
            valid_times = np.flatnonzero(box_valid[:, view_index])
            if not len(valid_times):
                continue
            slot_x1, slot_y1, slot_x2, slot_y2 = slot
            slot_width, slot_height = slot_x2 - slot_x1, slot_y2 - slot_y1
            local_boxes = {
                int(time_index): self._slot_box(
                    canvas_boxes[time_index, view_index],
                    slot,
                    frame_width,
                    frame_height,
                )
                for time_index in valid_times
            }

            # One CutMix decision and one normalized geometry tuple per view.
            use_cutmix = random.random() < self.bbox_cutmix_prob
            cutmix_ratio = (
                random.uniform(self.bbox_cutmix_min_ratio, self.bbox_cutmix_max_ratio)
                if use_cutmix
                else 0.0
            )
            dst_u, dst_v, src_u, src_v = (random.random() for _ in range(4))

            # One translation for the whole clip, constrained by every valid
            # box in this view so no timestep's box leaves its camera slot.
            dx = dy = 0
            if random.random() < self.bbox_translation_prob:
                max_dx = int(round(slot_width * self.bbox_translation_ratio))
                max_dy = int(round(slot_height * self.bbox_translation_ratio))
                dx_low = max([-max_dx, *(-box[0] for box in local_boxes.values())])
                dx_high = min([max_dx, *(slot_width - 1 - box[2] for box in local_boxes.values())])
                dy_low = max([-max_dy, *(-box[1] for box in local_boxes.values())])
                dy_high = min([max_dy, *(slot_height - 1 - box[3] for box in local_boxes.values())])
                dx = random.randint(dx_low, dx_high) if dx_low <= dx_high else 0
                dy = random.randint(dy_low, dy_high) if dy_low <= dy_high else 0

            for time_index in range(len(output)):
                slot_image = output[time_index][slot_y1:slot_y2, slot_x1:slot_x2].copy()
                local_box = local_boxes.get(time_index)
                if use_cutmix and local_box is not None:
                    x_min, y_min, x_max, y_max = local_box
                    box_width = max(1, x_max - x_min + 1)
                    box_height = max(1, y_max - y_min + 1)
                    patch_width = max(1, min(box_width, int(round(box_width * cutmix_ratio))))
                    patch_height = max(1, min(box_height, int(round(box_height * cutmix_ratio))))
                    dst_x = x_min + int(round(dst_u * max(0, box_width - patch_width)))
                    dst_y = y_min + int(round(dst_v * max(0, box_height - patch_height)))
                    src_x = int(round(src_u * max(0, slot_width - patch_width)))
                    src_y = int(round(src_v * max(0, slot_height - patch_height)))
                    patch = slot_image[src_y : src_y + patch_height, src_x : src_x + patch_width].copy()
                    slot_image[dst_y : dst_y + patch_height, dst_x : dst_x + patch_width] = patch
                slot_image = self._translate_slot(slot_image, dx, dy)
                output[time_index][slot_y1:slot_y2, slot_x1:slot_x2] = slot_image

            augmented_boxes[valid_times, view_index, 0] += dx / frame_width
            augmented_boxes[valid_times, view_index, 2] += dx / frame_width
            augmented_boxes[valid_times, view_index, 1] += dy / frame_height
            augmented_boxes[valid_times, view_index, 3] += dy / frame_height

            if view_index == 0 and augmented_trajectory is not None and augmented_trajectory_valid is not None:
                augmented_trajectory[..., 0] += dx / frame_width
                augmented_trajectory[..., 1] += dy / frame_height
                augmented_trajectory_valid &= (
                    (augmented_trajectory[..., 0] >= 0.0)
                    & (augmented_trajectory[..., 0] <= 1.0)
                    & (augmented_trajectory[..., 1] >= 0.0)
                    & (augmented_trajectory[..., 1] <= (2.0 / 3.0 if self.multiview else 1.0))
                )

        return (
            [Image.fromarray(frame) for frame in output],
            augmented_boxes,
            augmented_trajectory,
            augmented_trajectory_valid,
        )

    def __getitem__(self, index: int) -> dict:
        episode_index, start = self._window_index[index]
        episode = self._episodes[episode_index]
        episode_length = episode["length"]
        actual_length = min(self.num_frames, episode_length - start)
        if actual_length < 2:
            raise IndexError(f"XTrainer window at {start} has no future action label")

        sample_relative_indices = self._video_sample_indices
        absolute_indices = [min(start + offset, episode_length - 1) for offset in sample_relative_indices]
        min_chunks, max_chunks = self.traj_horizon_chunks
        horizon_chunks = (
            random.uniform(min_chunks, max_chunks)
            if self.split == "train" and min_chunks < max_chunks
            else max_chunks
        )
        horizon_frames = max(1, int(round(self.num_frames * horizon_chunks)))
        trajectory_end = min(start + horizon_frames, episode_length)

        with h5py.File(episode["hdf5"], "r") as handle:
            eep_end = trajectory_end if self.emit_action_chunk_traj else start + actual_length
            eep = handle["observations/state_eep"][start:eep_end].astype(np.float32)
        states = xtrainer_eep_to_eef20(eep[:actual_length], self.action_frame)
        trajectory_fields = self._action_chunk_trajectory_fields(eep, actual_length)
        trajectory_canvas = trajectory_fields["traj_canvas_sequence"].numpy()
        trajectory_valid = trajectory_fields["traj_valid_sequence"].numpy()

        video, canvas_boxes, box_valid = self._decode_video(episode_index, absolute_indices)
        if self._color_jitter is not None:
            video = self._color_jitter.apply({"video": video})["video"]
        if self.overlay_bbox or self.overlay_traj:
            video, canvas_boxes, trajectory_canvas, trajectory_valid = self._augment_video_clip(
                video,
                canvas_boxes,
                box_valid,
                trajectory_canvas,
                trajectory_valid,
            )
        if self.overlay_bbox:
            video = self._draw_boxes(video, canvas_boxes, box_valid)
        if self.overlay_traj:
            video = self._draw_trajectories(video, trajectory_canvas, trajectory_valid)
        spatial_fields = self._spatial_condition_fields(episode_index, absolute_indices)
        if self.bbox_augmentation_enabled:
            packed_canvas = spatial_fields["bbox_canvas_sequence"].numpy()
            packed_canvas[:, :, 0] = canvas_boxes
            packed_valid = spatial_fields["bbox_valid_sequence"].numpy()
            packed_valid[:, :, 0] = box_valid
            spatial_fields["point_canvas_sequence"] = torch.from_numpy(
                bbox_centers(packed_canvas, packed_valid)
            )
        trajectory_source = trajectory_canvas.copy()
        if self.multiview:
            trajectory_source[..., 1] *= 3.0 / 2.0
        trajectory_fields["traj_2d_sequence"] = torch.from_numpy(trajectory_source)
        first_frame_image = [video[0]]

        if actual_length < self.num_frames:
            padding = self.num_frames - actual_length
            states = np.concatenate([states, np.repeat(states[-1:], padding, axis=0)])
        actions = states.copy()
        if self._state_normalizer is not None:
            states = self._state_normalizer.normalize(states)
        if self._action_normalizer is not None:
            actions = self._action_normalizer.normalize(actions)

        dim_valid = None
        if self._unify_dst_index is not None:
            states, dim_valid = map_to_unify(states, self._unify_dst_index, UNIFY_DIM)
            actions, _ = map_to_unify(actions, self._unify_dst_index, UNIFY_DIM)

        time_validity = torch.tensor(
            [(time_index + 1) < actual_length for time_index in range(self.num_action_steps)],
            dtype=torch.bool,
        )
        action_mask = time_validity.unsqueeze(-1).expand(-1, self._action_dim).contiguous()
        proprio_mask = torch.ones((1, self._action_dim), dtype=torch.bool)
        if dim_valid is not None:
            valid_dimensions = torch.from_numpy(dim_valid)
            action_mask &= valid_dimensions.unsqueeze(0)
            proprio_mask &= valid_dimensions.unsqueeze(0)

        video_mask = torch.tensor(
            [offset < actual_length for offset in sample_relative_indices],
            dtype=torch.bool,
        )
        prompt, subtask_text = self._get_prompt(episode_index, start)
        active_subtask = self._active_subtask(episode, start)
        sample = {
            "video": video,
            "vace_video": None,
            "first_frame_image": first_frame_image,
            "action": torch.from_numpy(actions[1 : self.num_frames].astype(np.float32)),
            "action_mask": action_mask,
            "video_mask": video_mask,
            "proprio": torch.from_numpy(states[0:1].astype(np.float32)),
            "proprio_mask": proprio_mask,
            "prompt": prompt,
            "task": prompt,
            "instruction": prompt,
            "subtask_text": subtask_text or episode["task"],
            "episode_index": episode_index,
            "episode_path": str(episode["dir"]),
            "start_frame": start,
            "end_frame": min(start + self.num_frames, episode_length),
            "episode_length": episode_length,
            "first_moving_frame": episode["first_moving_frame"],
            "task_name": episode["task"],
            "active_arm": "both",
            "traj_2d_sequence": trajectory_fields["traj_2d_sequence"],
            "traj_canvas_sequence": torch.from_numpy(trajectory_canvas),
            "traj_valid_sequence": torch.from_numpy(trajectory_valid),
            "traj_position_canvas_sequence": trajectory_fields[
                "traj_position_canvas_sequence"
            ],
            "traj_position_valid_sequence": trajectory_fields[
                "traj_position_valid_sequence"
            ],
            "traj_subtask_text": (
                subtask_text
                if subtask_text
                else (
                    "action chunk"
                    if horizon_chunks == 1
                    else f"{horizon_chunks:.3g} action chunks"
                )
            ),
            "traj_subtask_start_frame": (
                int(active_subtask["start_frame"]) if active_subtask is not None else start
            ),
            "traj_subtask_end_frame": (
                int(active_subtask["end_frame"]) + 1
                if active_subtask is not None
                else trajectory_end
            ),
            "traj_horizon_chunks": horizon_chunks,
            "traj_horizon_mode": "subtask" if subtask_text else "chunks",
        }
        sample.update(spatial_fields)
        sample.update(
            {
                "bbox": spatial_fields["bbox_sequence"][0],
                "bbox_canvas": spatial_fields["bbox_canvas_sequence"][0],
                "bbox_valid": spatial_fields["bbox_valid_sequence"][0],
                "bbox_confidence": spatial_fields["bbox_confidence_sequence"][0],
                "bbox_phrase": spatial_fields["bbox_phrase_sequence"][0],
                "point": spatial_fields["point_sequence"][0],
                "point_canvas": spatial_fields["point_canvas_sequence"][0],
                "point_valid": spatial_fields["point_valid_sequence"][0],
                "point_phrase": spatial_fields["point_phrase_sequence"][0],
                "point_source": "bbox_center",
            }
        )
        # Legacy overlays paint straight into the video and bypass the shared renderer.
        if not (self.overlay_bbox or self.overlay_traj):
            clean_trajectory = self._action_chunk_trajectory_fields(
                eep[:actual_length], actual_length, augment=False
            )
            clean_source = clean_trajectory["traj_canvas_sequence"].numpy().copy()
            if self.multiview:
                clean_source[..., 1] *= 3.0 / 2.0
            clean_trajectory["traj_2d_sequence"] = torch.from_numpy(clean_source)
            attach_clean_future_fields(sample, clean_trajectory, CLEAN_FUTURE_TRAJ_KEYS)
            if self.spatial_condition_augment and (self.bbox_jitter_fraction > 0 or self.point_jitter_fraction > 0):
                attach_clean_future_fields(
                    sample,
                    self._spatial_condition_fields(episode_index, absolute_indices, augment=False),
                    CLEAN_FUTURE_BBOX_KEYS,
                )
        render_visual_prompts(sample, self.visual_prompt, multiview=self.multiview)
        return pad_spatial_condition_sequences(sample, sample["video_mask"])


__all__ = [
    "XTRAINER_CAMERAS",
    "XTRAINER_FRONT_CAMERA_TO_LEFT_BASE",
    "XTRAINER_FRONT_CAMERA_TO_RIGHT_BASE",
    "XTRAINER_FRONT_DISTORTION",
    "XTRAINER_FRONT_IMAGE_SIZE",
    "XTRAINER_FRONT_INTRINSICS",
    "XTRAINER_TRAJECTORY_COLORS",
    "XTRAINER_TCP_OFFSETS_M",
    "XTrainerDataset",
    "project_xtrainer_eep_to_front",
]
