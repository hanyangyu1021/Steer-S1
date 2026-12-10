"""Filtered InternData-A1 grounding reader.

This reader keeps the regular :class:`InternDataA1Dataset` clip/action contract,
but only indexes frames that have usable rows in
``meta/semantic_segments.parquet``.  The first frame of every returned clip is
the annotated frame.  In addition to the normal OpenWAM fields it emits the
README-compatible ``task``/``text_label`` strings and fixed-shape numeric bbox
tensors.

The semantic table stores normalized ``cxcywh`` boxes per source camera.  The
public tensors use normalized ``xyxy`` coordinates:

``bbox``
    ``(3, max_boxes_per_view, 4)`` in the three source views
    ``[head, left_wrist, right_wrist]``.
``bbox_canvas``
    The same boxes transformed onto OpenWAM's L-shaped multiview canvas.
``bbox_valid``
    ``(3, max_boxes_per_view)`` validity mask.

Both box tensors describe ``video[0]``.  ``text_label`` uses HunyuanVL's
``imageN:<phrase><box>...</box>;`` convention with coordinates quantized to
``[0, 1000]``.
"""

from __future__ import annotations

import functools
import logging
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch

from steer_s1.dataloader.interndata_a1 import (
    InternDataA1Dataset,
    MultiInternDataA1Dataset,
    _validate_a1_root_stats_contributors,
    discover_a1_buckets,
)
from steer_s1.dataloader.utils import get_cfg
from steer_s1.dataloader.utils.lerobotv3 import build_multibucket
from steer_s1.dataloader.utils.visual_prompt import (
    CLEAN_FUTURE_BBOX_KEYS,
    CLEAN_FUTURE_TRAJ_KEYS,
    VisualPromptConfig,
    attach_clean_future_fields,
    build_visual_prompt_config,
    input_frame_cues,
    reapply_guidance_text,
    render_visual_prompts,
)

logger = logging.getLogger(__name__)

_SEMANTIC_COLUMNS = (
    "episode_index",
    "start_frame",
    "end_frame",
    "semantic_type",
    "subgoal_text",
    "track",
    "camera_slot",
    "video_key",
    "bbox_cx",
    "bbox_cy",
    "bbox_w",
    "bbox_h",
    "bbox_valid",
    "bbox_safe",
    "bbox_confidence",
    "source_frame_type",
    "step_index",
)
_VIEW_NAMES = ("top_head", "hand_left", "hand_right")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
_CONFIG_MISSING = object()


@dataclass(frozen=True)
class GroundingBox:
    """One quality-filtered bbox row in normalized source-view coordinates."""

    phrase: str
    xyxy: Tuple[float, float, float, float]
    confidence: float
    track_id: int = -1


@dataclass(frozen=True)
class Subgoal:
    """One L2 segment used to resolve the current instruction."""

    start_frame: int
    end_frame: int
    step_index: float
    text: str
    quality: bool = True


def select_english_task(tasks: Any, fallback: str = "") -> str:
    """Return the longest non-CJK task string, matching the detection README."""

    if isinstance(tasks, str):
        candidates = [tasks]
    elif isinstance(tasks, Iterable):
        candidates = [str(value) for value in tasks if value is not None]
    else:
        candidates = []
    candidates = [value.strip() for value in candidates if value.strip()]
    english = [value for value in candidates if _ASCII_LETTER_RE.search(value) and not _CJK_RE.search(value)]
    if english:
        return max(english, key=len)
    if candidates:
        return max(candidates, key=len)
    return str(fallback).strip()


def cxcywh_to_xyxy(cx: float, cy: float, width: float, height: float) -> Tuple[float, float, float, float]:
    """Convert a normalized ``cxcywh`` box to clipped normalized ``xyxy``."""

    return (
        float(np.clip(cx - width / 2.0, 0.0, 1.0)),
        float(np.clip(cy - height / 2.0, 0.0, 1.0)),
        float(np.clip(cx + width / 2.0, 0.0, 1.0)),
        float(np.clip(cy + height / 2.0, 0.0, 1.0)),
    )


def bbox_iou(left: Sequence[float], right: Sequence[float]) -> float:
    """IoU for two normalized ``xyxy`` boxes."""

    ix1, iy1 = max(left[0], right[0]), max(left[1], right[1])
    ix2, iy2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def deduplicate_boxes(
    boxes: Sequence[GroundingBox],
    *,
    iou_threshold: float,
    limit: int,
) -> Tuple[GroundingBox, ...]:
    """Greedily keep the highest-confidence representative of overlapping boxes."""

    ordered = sorted(boxes, key=lambda box: box.confidence, reverse=True)
    kept: List[GroundingBox] = []
    for box in ordered:
        if iou_threshold > 0 and any(bbox_iou(box.xyxy, other.xyxy) >= iou_threshold for other in kept):
            continue
        kept.append(box)
        if len(kept) >= limit:
            break
    return tuple(kept)


def quantize_box(box: Sequence[float]) -> Tuple[int, int, int, int]:
    """Quantize normalized ``xyxy`` coordinates to HunyuanVL's 0..1000 range."""

    values = np.rint(np.clip(np.asarray(box, dtype=np.float64), 0.0, 1.0) * 1000.0).astype(np.int64)
    return tuple(int(value) for value in values)


def format_text_label(boxes_by_view: Sequence[Sequence[GroundingBox]]) -> str:
    """Build ``imageN:<phrase><box>(x1,y1),(x2,y2)</box>;`` labels."""

    chunks: List[str] = []
    for view_index in range(3):
        items = boxes_by_view[view_index] if view_index < len(boxes_by_view) else ()
        body = ""
        for box in items:
            x1, y1, x2, y2 = quantize_box(box.xyxy)
            body += f"{box.phrase}<box>({x1},{y1}),({x2},{y2})</box>;"
        if not body:
            body = ";"
        chunks.append(f"image{view_index}:{body}")
    return "".join(chunks)


def format_instruction(
    task: str,
    subgoal: str,
    template: str,
    *,
    objects: str = "",
) -> str:
    """Format an instruction, dropping lines whose placeholder is empty."""

    rendered: List[str] = []
    for line in str(template).splitlines():
        if "{task}" in line and not task:
            continue
        if "{subgoal}" in line and not subgoal:
            continue
        if "{objects}" in line and not objects:
            continue
        rendered.append(line.format(task=task, subgoal=subgoal, objects=objects))
    return "\n".join(rendered).strip()


def collect_grounding_phrases(
    boxes_by_view: Sequence[Sequence[GroundingBox]],
) -> Tuple[str, ...]:
    """Return unique L3 phrases from the boxes retained for the current frame."""

    phrases: List[str] = []
    seen = set()
    for boxes in boxes_by_view:
        for box in boxes:
            phrase = " ".join(box.phrase.split())
            key = phrase.casefold()
            if phrase and key not in seen:
                seen.add(key)
                phrases.append(phrase)
    return tuple(phrases)


def source_box_to_canvas(box: Sequence[float], view_index: int, multiview: bool) -> Tuple[float, ...]:
    """Map a source-view box onto the normalized OpenWAM L-shaped canvas."""

    x1, y1, x2, y2 = (float(value) for value in box)
    if not multiview:
        return (x1, y1, x2, y2) if view_index == 0 else (0.0, 0.0, 0.0, 0.0)
    if view_index == 0:
        return (x1, y1 * (2.0 / 3.0), x2, y2 * (2.0 / 3.0))
    x_offset = 0.0 if view_index == 1 else 0.5
    return (
        x_offset + x1 * 0.5,
        (2.0 / 3.0) + y1 * (1.0 / 3.0),
        x_offset + x2 * 0.5,
        (2.0 / 3.0) + y2 * (1.0 / 3.0),
    )


def offset_tcp_positions(poses: np.ndarray, offset_m: Sequence[float]) -> np.ndarray:
    """Move xyz+wxyz TCP poses by a fixed local-frame offset, in metres.

    Invalid orientations produce invalid points, so projection masks them out.
    The source poses (including action/state data) are never modified.
    """
    values = np.asarray(poses, dtype=np.float64)
    offset = np.asarray(offset_m, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 7:
        raise ValueError("TCP poses must have shape (N, 7): xyz + quaternion_wxyz")
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("TCP offset must contain three finite metre values")
    result = np.full((len(values), 3), np.nan, dtype=np.float64)
    norms = np.linalg.norm(values[:, 3:], axis=1)
    valid = np.isfinite(values).all(axis=1) & (norms > 1e-8)
    q = values[valid, 3:] / norms[valid, None]
    twice_cross = 2.0 * np.cross(q[:, 1:], offset)
    rotated = offset + q[:, :1] * twice_cross + np.cross(q[:, 1:], twice_cross)
    result[valid] = values[valid, :3] + rotated
    return result


def project_robot_points_to_camera(
    points_robot: np.ndarray,
    camera_to_robot: np.ndarray,
    intrinsics: np.ndarray,
) -> np.ndarray:
    """Project robot-frame xyz points with per-frame ``xyz + quat(wxyz)`` calibration."""

    points = np.asarray(points_robot, dtype=np.float64)
    extrinsics = np.asarray(camera_to_robot, dtype=np.float64)
    camera = np.asarray(intrinsics, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"points_robot must have shape (N, >=3), got {points.shape}")
    if extrinsics.shape != (len(points), 7):
        raise ValueError(f"camera_to_robot must have shape ({len(points)}, 7), got {extrinsics.shape}")
    if camera.shape != (len(points), 4):
        raise ValueError(f"intrinsics must have shape ({len(points)}, 4), got {camera.shape}")

    uv = np.full((len(points), 2), np.nan, dtype=np.float64)
    for index, (point, extrinsic, intrinsic) in enumerate(zip(points, extrinsics, camera)):
        if not (
            np.isfinite(point[:3]).all()
            and np.isfinite(extrinsic).all()
            and np.isfinite(intrinsic).all()
        ):
            continue
        quaternion = extrinsic[3:7]
        norm = float(np.linalg.norm(quaternion))
        if norm <= 1e-8:
            continue
        w, x, y, z = quaternion / norm
        rotation_camera_to_robot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
        point_camera = rotation_camera_to_robot.T @ (point[:3] - extrinsic[:3])
        if not np.isfinite(point_camera).all() or point_camera[2] <= 1e-6:
            continue
        uv[index] = intrinsic[:2] * point_camera[:2] / point_camera[2] + intrinsic[2:4]
    return uv


def resample_polyline(points: np.ndarray, num_points: int) -> np.ndarray:
    """Arc-length-resample finite 2D points to a fixed-size coarse trajectory."""

    if int(num_points) <= 0:
        raise ValueError("num_points must be positive")
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2), got {values.shape}")
    values = values[np.isfinite(values).all(axis=1)]
    if not len(values):
        return np.full((int(num_points), 2), np.nan, dtype=np.float32)
    if len(values) == 1:
        return np.repeat(values.astype(np.float32), int(num_points), axis=0)

    cumulative = np.concatenate(
        [np.zeros(1, dtype=np.float64), np.cumsum(np.linalg.norm(np.diff(values, axis=0), axis=1))]
    )
    if cumulative[-1] <= 1e-8:
        return np.repeat(values[:1].astype(np.float32), int(num_points), axis=0)
    targets = np.linspace(0.0, cumulative[-1], int(num_points), dtype=np.float64)
    sampled = np.column_stack(
        [np.interp(targets, cumulative, values[:, axis]) for axis in range(2)]
    )
    return sampled.astype(np.float32)


def fixed_trajectory_suffixes(
    points: np.ndarray,
    frame_offsets: Sequence[int],
    num_points: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample one fixed waypoint set and only mask elapsed points over time.

    Returns ``(waypoints, suffix_valid)`` where ``waypoints`` has shape
    ``(num_points, 2)`` and never changes across video frames, while
    ``suffix_valid[t]`` monotonically hides waypoints preceding
    ``frame_offsets[t]``. This avoids the visual drift caused by independently
    resampling every remaining suffix back to ``num_points``.
    """

    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2), got {values.shape}")
    offsets = np.asarray(tuple(int(value) for value in frame_offsets), dtype=np.int64)
    waypoints = resample_polyline(values, num_points)
    suffix_valid = np.zeros((len(offsets), int(num_points)), dtype=bool)

    finite_indices = np.flatnonzero(np.isfinite(values).all(axis=1))
    if not len(finite_indices) or not np.isfinite(waypoints).all():
        return waypoints, suffix_valid
    finite_values = values[finite_indices]
    cumulative = np.concatenate(
        [
            np.zeros(1, dtype=np.float64),
            np.cumsum(np.linalg.norm(np.diff(finite_values, axis=0), axis=1)),
        ]
    )
    waypoint_progress = np.linspace(0.0, 1.0, int(num_points), dtype=np.float64)
    if cumulative[-1] > 1e-8:
        finite_progress = cumulative / cumulative[-1]
    else:
        denominator = max(len(values) - 1, 1)
        finite_progress = finite_indices.astype(np.float64) / denominator

    for time_index, offset in enumerate(offsets):
        future = np.flatnonzero(finite_indices >= offset)
        if not len(future):
            continue
        threshold = finite_progress[int(future[0])]
        suffix_valid[time_index] = waypoint_progress >= threshold - 1e-8
    return waypoints, suffix_valid


def source_points_to_canvas(points: np.ndarray, multiview: bool) -> np.ndarray:
    """Map normalized head-view points onto the OpenWAM L-shaped canvas."""

    output = np.asarray(points, dtype=np.float32).copy()
    if output.shape[-1] != 2:
        raise ValueError(f"points must end in xy coordinates, got {output.shape}")
    if multiview:
        output[..., 1] *= 2.0 / 3.0
    return output


def subtask_covers_clip(
    frame_index: int,
    subtask_end_exclusive: int,
    valid_end: int,
    num_frames: int,
) -> bool:
    """Whether a subtask trajectory covers every real frame in the current clip."""

    clip_end = min(int(frame_index) + int(num_frames), int(valid_end))
    return int(subtask_end_exclusive) >= clip_end


def pad_spatial_condition_sequences(
    fields: Dict[str, Any],
    video_mask: torch.Tensor,
) -> Dict[str, Any]:
    """Repeat the final real spatial condition into temporal padding slots."""

    mask = torch.as_tensor(video_mask, dtype=torch.bool).flatten()
    real_indices = torch.nonzero(mask, as_tuple=False).flatten()
    if not len(real_indices):
        return fields
    last_real = int(real_indices[-1])
    padded_indices = torch.nonzero(~mask, as_tuple=False).flatten()
    if not len(padded_indices):
        return fields

    output = dict(fields)
    tensor_keys = (
        "traj_2d_sequence",
        "traj_canvas_sequence",
        "traj_valid_sequence",
        "traj_render_valid_sequence",
        "traj_position_canvas_sequence",
        "traj_position_valid_sequence",
        "bbox_sequence",
        "bbox_canvas_sequence",
        "bbox_confidence_sequence",
        "bbox_valid_sequence",
        "bbox_track_id_sequence",
        "point_sequence",
        "point_canvas_sequence",
        "point_valid_sequence",
    )
    for key in tensor_keys:
        value = output.get(key)
        if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == len(mask):
            padded = value.clone()
            padded[padded_indices] = padded[last_real].clone()
            output[key] = padded

    for key in ("bbox_phrase_sequence", "point_phrase_sequence"):
        value = output.get(key)
        if isinstance(value, tuple) and len(value) == len(mask):
            padded = list(value)
            for index in padded_indices.tolist():
                padded[index] = padded[last_real]
            output[key] = tuple(padded)
    return output


def bbox_centers(boxes: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Convert normalized xyxy boxes to center points, zeroing padded slots."""

    values = np.asarray(boxes, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool)
    if values.shape[:-1] != mask.shape or values.shape[-1] != 4:
        raise ValueError(f"boxes/valid shapes must be (...,4)/(...), got {values.shape}/{mask.shape}")
    centers = 0.5 * (values[..., :2] + values[..., 2:])
    centers[~mask] = 0.0
    return centers


def coarsen_trajectory(
    points: np.ndarray,
    num_points: int,
    keypoint_range: Sequence[int],
    noise_range: Sequence[float],
    keypoint_probability: float = 1.0,
) -> np.ndarray:
    """Optionally approximate a path by sparse keypoints and add smooth noise."""

    low, high = (int(value) for value in keypoint_range)
    noise_low, noise_high = (float(value) for value in noise_range)
    use_sparse_keypoints = random.random() < float(keypoint_probability)
    control_count = (random.randint(low, high) if low < high else low) if use_sparse_keypoints else num_points
    controls = resample_polyline(points, control_count)
    if not np.isfinite(controls).all():
        return resample_polyline(controls, num_points)

    amplitude = random.uniform(noise_low, noise_high)
    # Four noise controls are enough to make the perturbation low-frequency
    # even when the original path branch keeps all ten waypoints.
    noise_control_count = min(4, control_count)
    noise_controls = np.asarray(
        [
            [random.uniform(-amplitude, amplitude), random.uniform(-amplitude, amplitude)]
            for _ in range(noise_control_count)
        ],
        dtype=np.float32,
    )
    control_axis = np.linspace(0.0, 1.0, noise_control_count)
    target_axis = np.linspace(0.0, 1.0, control_count)
    smooth_noise = np.column_stack(
        [np.interp(target_axis, control_axis, noise_controls[:, axis]) for axis in range(2)]
    ).astype(np.float32)
    controls = controls + smooth_noise
    return resample_polyline(controls, num_points)


def anchored_trajectory_sequence(
    points: np.ndarray,
    frame_offsets: Sequence[int],
    capacity: int,
    *,
    augment: bool = False,
    keypoint_range: Sequence[int] = (2, 4),
    noise_range: Sequence[float] = (0.01, 0.02),
    keypoint_probability: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Anchor each suffix at the actual current TCP; keep future vertices fixed.

    Use original arc progress to preserve pauses and nonuniform motion timing.
    Augmentation affects future vertices only. Finite off-screen vertices stay
    in the temporal mask so rendering can clip segments at the camera boundary.
    """
    values = np.asarray(points, dtype=np.float64)
    offsets = tuple(int(offset) for offset in frame_offsets)
    if values.ndim != 2 or values.shape[1] != 2 or capacity < 2:
        raise ValueError("Expected (N, 2) points and trajectory capacity >= 2")
    sequence = np.zeros((len(offsets), capacity, 2), dtype=np.float32)
    valid = np.zeros((len(offsets), capacity), dtype=bool)
    finite = np.isfinite(values).all(axis=1)
    indices = np.flatnonzero(finite)
    if not len(indices):
        return sequence, valid
    original = values[indices]
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(original, axis=0), axis=1))]
    progress = np.zeros(len(values), dtype=np.float64)
    progress[indices] = (distance / distance[-1] if distance[-1] > 1e-8
                         else indices / max(len(values) - 1, 1))
    augmented = (coarsen_trajectory(values, len(values), keypoint_range, noise_range,
                                    keypoint_probability) if augment else values)
    vertices = resample_polyline(augmented, capacity)
    vertex_progress = np.linspace(0., 1., capacity)
    sequence[:] = vertices
    for ti, offset in enumerate(offsets):
        if offset < 0 or offset >= len(values) or not finite[offset]:
            continue
        slot = min(capacity - 1, max(0, int(np.searchsorted(
            vertex_progress, progress[offset], side="right")) - 1))
        sequence[ti, slot] = values[offset]
        valid[ti, slot:] = np.isfinite(sequence[ti, slot:]).all(axis=1)
    return sequence, valid


def build_trajectory_sequence(
    points: np.ndarray,
    frame_offsets: Sequence[int],
    capacity: int,
    *,
    augment: bool = False,
    keypoint_range: Sequence[int] = (3, 5),
    noise_range: Sequence[float] = (0.01, 0.02),
    keypoint_probability: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build fixed-capacity prompts with a few actual straight-line vertices.

    Sparse vertices and noise are sampled once for the whole horizon. Later
    frames clip only the elapsed part of that same polyline, using progress
    from the ORIGINAL trajectory timeline. No densification or second spatial
    resampling can remove its corners. The moving start is interpolated on the
    active segment; future vertices stay fixed, including in two-point mode.
    Non-augmented paths retain the historical fixed-waypoint suffix behavior.
    """
    values = np.asarray(points, dtype=np.float64)
    offsets = tuple(int(offset) for offset in frame_offsets)
    sparse = augment and random.random() < float(keypoint_probability)
    low, high = (int(value) for value in keypoint_range)
    count = min(capacity, random.randint(low, high)) if sparse else capacity
    vertices, suffix_valid = fixed_trajectory_suffixes(values, offsets, count)
    sequence = np.zeros((len(offsets), capacity, 2), dtype=np.float32)
    valid = np.zeros((len(offsets), capacity), dtype=bool)
    if not np.isfinite(vertices).all():
        return sequence, valid

    if augment:
        amplitude = random.uniform(*noise_range)
        noise_count = min(4, count)
        noise = np.asarray([
            [random.uniform(-amplitude, amplitude), random.uniform(-amplitude, amplitude)]
            for _ in range(noise_count)
        ], dtype=np.float32)
        controls = np.linspace(0.0, 1.0, noise_count)
        targets = np.linspace(0.0, 1.0, count)
        vertices = vertices + np.column_stack([
            np.interp(targets, controls, noise[:, axis]) for axis in range(2)
        ]).astype(np.float32)
    sequence[:, :count] = vertices
    valid[:, :count] = suffix_valid
    if not sparse or count < 2:
        return sequence, valid

    finite_indices = np.flatnonzero(np.isfinite(values).all(axis=1))
    original = values[finite_indices]
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(original, axis=0), axis=1))]
    progress = (distance / distance[-1] if distance[-1] > 1e-8
                else finite_indices.astype(np.float64) / max(len(values) - 1, 1))
    vertex_progress = np.linspace(0.0, 1.0, count)
    valid[:] = False
    for time_index, offset in enumerate(offsets):
        future = np.flatnonzero(finite_indices >= offset)
        if not len(future):
            continue
        current = progress[future[0]]
        if current >= 1.0:
            valid[time_index, count - 1] = True
            continue
        segment = max(0, min(int(np.searchsorted(vertex_progress, current, side="right")) - 1,
                             count - 2))
        fraction = (current - vertex_progress[segment]) / (vertex_progress[segment + 1] - vertex_progress[segment])
        sequence[time_index, segment] = (1.0 - fraction) * vertices[segment] + fraction * vertices[segment + 1]
        valid[time_index, segment:count] = True
    return sequence, valid


def build_bbox_sequence(
    boxes_by_frame: Dict[Tuple[int, int], Tuple[Tuple[GroundingBox, ...], ...]],
    episode_index: int,
    frame_index: int,
    frame_offsets: Sequence[int],
    max_boxes: int,
    multiview: bool,
    bbox_jitter_fraction: float = 0.0,
    point_jitter_fraction: float = 0.0,
) -> Dict[str, Any]:
    """Build frame-aligned bbox and center-point tensors for a video clip."""

    time_steps = len(frame_offsets)
    bbox = np.zeros((time_steps, 3, max_boxes, 4), dtype=np.float32)
    bbox_canvas = np.zeros_like(bbox)
    confidence = np.zeros((time_steps, 3, max_boxes), dtype=np.float32)
    valid = np.zeros((time_steps, 3, max_boxes), dtype=bool)
    track_ids = np.full((time_steps, 3, max_boxes), -1, dtype=np.int64)
    phrases = [[["" for _ in range(max_boxes)] for _ in range(3)] for _ in range(time_steps)]
    for time_index, offset in enumerate(frame_offsets):
        views = boxes_by_frame.get((episode_index, frame_index + int(offset)), ((), (), ()))
        if not multiview:
            views = (views[0], (), ())
        for view_index, boxes in enumerate(views):
            for box_index, box in enumerate(boxes[:max_boxes]):
                bbox[time_index, view_index, box_index] = box.xyxy
                bbox_canvas[time_index, view_index, box_index] = source_box_to_canvas(
                    box.xyxy, view_index, multiview
                )
                confidence[time_index, view_index, box_index] = box.confidence
                valid[time_index, view_index, box_index] = True
                track_ids[time_index, view_index, box_index] = int(box.track_id)
                phrases[time_index][view_index][box_index] = box.phrase
    if bbox_jitter_fraction > 0.0:
        # One perturbation per view/slot is reused across time to avoid flicker.
        for view_index in range(3):
            for box_index in range(max_boxes):
                dx, dy, dw, dh = (
                    random.uniform(-bbox_jitter_fraction, bbox_jitter_fraction)
                    for _ in range(4)
                )
                for time_index in np.flatnonzero(valid[:, view_index, box_index]):
                    x1, y1, x2, y2 = bbox[time_index, view_index, box_index]
                    width, height = x2 - x1, y2 - y1
                    center_x = 0.5 * (x1 + x2) + dx * width
                    center_y = 0.5 * (y1 + y2) + dy * height
                    width *= 1.0 + dw
                    height *= 1.0 + dh
                    jittered = np.asarray(
                        [
                            center_x - 0.5 * width,
                            center_y - 0.5 * height,
                            center_x + 0.5 * width,
                            center_y + 0.5 * height,
                        ],
                        dtype=np.float32,
                    )
                    bbox[time_index, view_index, box_index] = np.clip(jittered, 0.0, 1.0)
                    bbox_canvas[time_index, view_index, box_index] = source_box_to_canvas(
                        bbox[time_index, view_index, box_index],
                        view_index,
                        multiview,
                    )

    point = bbox_centers(bbox, valid)
    if point_jitter_fraction > 0.0:
        for view_index in range(3):
            for point_index in range(max_boxes):
                dx = random.uniform(-point_jitter_fraction, point_jitter_fraction)
                dy = random.uniform(-point_jitter_fraction, point_jitter_fraction)
                for time_index in np.flatnonzero(valid[:, view_index, point_index]):
                    x1, y1, x2, y2 = bbox[time_index, view_index, point_index]
                    point[time_index, view_index, point_index, 0] += dx * (x2 - x1)
                    point[time_index, view_index, point_index, 1] += dy * (y2 - y1)
        point = np.clip(point, 0.0, 1.0)
    point_canvas = bbox_centers(bbox_canvas, valid)
    if point_jitter_fraction > 0.0:
        for time_index in range(time_steps):
            for view_index in range(3):
                for point_index in np.flatnonzero(valid[time_index, view_index]):
                    x, y = point[time_index, view_index, point_index]
                    mapped = source_box_to_canvas((x, y, x, y), view_index, multiview)
                    point_canvas[time_index, view_index, point_index] = mapped[:2]
        point_canvas[~valid] = 0.0
    phrase_tuple = tuple(tuple(tuple(view) for view in frame) for frame in phrases)
    return {
        "bbox_sequence": torch.from_numpy(bbox),
        "bbox_canvas_sequence": torch.from_numpy(bbox_canvas),
        "bbox_confidence_sequence": torch.from_numpy(confidence),
        "bbox_valid_sequence": torch.from_numpy(valid),
        "bbox_track_id_sequence": torch.from_numpy(track_ids),
        "bbox_phrase_sequence": phrase_tuple,
        "point_sequence": torch.from_numpy(point),
        "point_canvas_sequence": torch.from_numpy(point_canvas),
        "point_valid_sequence": torch.from_numpy(valid.copy()),
        "point_phrase_sequence": phrase_tuple,
    }


def _camera_view_index(camera_slot: str, video_key: str, single_arm_slot: str) -> Optional[int]:
    slot = str(camera_slot or "").lower()
    key = str(video_key or "").lower()
    if slot == "head_camera" or key.endswith(".head"):
        return 0
    if slot == "left_wrist_camera" or key.endswith((".hand_left", ".left_wrist")):
        return 1
    if slot == "right_wrist_camera" or key.endswith((".hand_right", ".right_wrist")):
        return 2
    if slot == "wrist_camera" or key.endswith(".hand"):
        return 1 if single_arm_slot == "hand_left" else 2
    return None


def _active_subgoal(subgoals: Sequence[Subgoal], frame_index: int) -> Optional[Subgoal]:
    if not subgoals:
        return None
    started = [item for item in subgoals if item.start_frame <= frame_index]
    if started:
        return max(started, key=lambda item: (item.step_index, item.start_frame))
    return min(subgoals, key=lambda item: (item.start_frame, item.step_index))


def _resolve_subgoal(subgoals: Sequence[Subgoal], frame_index: int) -> str:
    active = _active_subgoal(subgoals, frame_index)
    return active.text if active is not None else ""


def resolve_subtask_instruction(subgoals: Sequence[Subgoal], frame_index: int, clip_end: int) -> Optional[str]:
    """Prompt for a clip ``[frame_index, clip_end)`` over contiguous inclusive-end subgoals.

    One subgoal covering >=80% of the clip, else exactly two subgoals as
    "A, then b"; otherwise ``None`` (use the episode task).
    """

    parts = [
        (min(item.end_frame + 1, clip_end) - max(item.start_frame, frame_index), item.text) for item in subgoals
    ]
    parts = [(frames, text) for frames, text in parts if frames > 0]
    if not parts:
        return None
    frames, text = max(parts)
    if frames >= 0.8 * (clip_end - frame_index):
        return text
    if len(parts) == 2:
        (_, first), (_, second) = parts
        return f"{first.rstrip('.')}, then {second[:1].lower()}{second[1:]}"
    return None


@functools.lru_cache(maxsize=None)
def load_roboatom_subgoals(path: str) -> Dict[str, Dict[int, Tuple[Subgoal, ...]]]:
    """``bucket -> episode -> subgoals`` from build_interndata_a1_roboatom_subtasks.py output."""

    by_bucket: Dict[str, Dict[int, List[Subgoal]]] = {}
    columns = ["bucket", "episode_index", "step_index", "start_frame", "end_frame", "subgoal_text"]
    for row in pq.read_table(path, columns=columns).to_pylist():
        by_bucket.setdefault(row["bucket"], {}).setdefault(row["episode_index"], []).append(
            Subgoal(row["start_frame"], row["end_frame"], float(row["step_index"]), sys.intern(row["subgoal_text"]))
        )
    return {bucket: {ep: tuple(items) for ep, items in eps.items()} for bucket, eps in by_bucket.items()}


def roboatom_bucket_subgoals(path: Optional[str], dataset_dir) -> Dict[int, Tuple[Subgoal, ...]]:
    """``episode -> subgoals`` for the bucket at ``dataset_dir``; empty without RoboAtom labels."""

    if path is None:
        return {}
    directory = Path(dataset_dir).as_posix().rstrip("/")
    by_bucket = load_roboatom_subgoals(str(path))
    return next((eps for name, eps in by_bucket.items() if directory.endswith(f"/{name}")), {})


class BBoxGroundingMixin:
    """Shared semantic-box indexing, prompts and rendering for LeRobot readers."""

    DATASET_NAME = "InternDataA1Det"
    ANCHOR_TRAJECTORY_START = False
    CONFIG_KEYS = InternDataA1Dataset.CONFIG_KEYS + (
        "include_unannotated",
        "sample_hz",
        "frame_stride",
        "tracks",
        "bbox_views",
        "require_views",
        "require_safe",
        "min_confidence",
        "drop_interpolated",
        "max_boxes_per_view",
        "dedup_iou",
        "single_arm_slot",
        "task_template",
        "instruction_mode",
        "emit_subtask_traj",
        "traj_num_waypoints",
        "traj_horizon_chunks",
        "traj_horizon_mode",
        "traj_subtask_probability",
        "spatial_condition_augment",
        "bbox_jitter_fraction",
        "point_jitter_fraction",
        "traj_keypoint_range",
        "traj_keypoint_probability",
        "traj_noise_range",
        "visual_prompt",
    )

    def __init__(
        self,
        dataset_dir: str,
        *,
        include_unannotated: bool = False,
        sample_hz: float = 2.0,
        frame_stride: Optional[int] = None,
        tracks: Optional[Sequence[str]] = ("manipulated_object",),
        bbox_views: Sequence[str] = _VIEW_NAMES,
        require_views: Sequence[str] = ("top_head",),
        require_safe: bool = True,
        min_confidence: float = 0.5,
        drop_interpolated: bool = False,
        max_boxes_per_view: int = 5,
        dedup_iou: float = 0.7,
        single_arm_slot: str = "hand_left",
        emit_subtask_traj: bool = True,
        traj_num_waypoints: int = 10,
        traj_horizon_chunks: Sequence[float] = (2, 3),
        traj_horizon_mode: str = "mixed",
        traj_subtask_probability: float = 0.5,
        spatial_condition_augment: bool = True,
        bbox_jitter_fraction: float = 0.05,
        point_jitter_fraction: float = 0.05,
        traj_keypoint_range: Sequence[int] = (2, 4),
        traj_keypoint_probability: float = 0.5,
        traj_noise_range: Sequence[float] = (0.01, 0.02),
        visual_prompt: Optional[Any] = None,
        instruction_mode: str = "l1_l3",
        task_template: str = (
            "Task: {task}\n"
            "Objects: {objects}\n"
            "Locate the described objects."
        ),
        trim_csv: Optional[str] = None,
        **kwargs: Any,
    ):
        if trim_csv is not None:
            raise ValueError(
                "InternDataA1DetDataset does not currently support trim_csv: annotation frame indices "
                "refer to the untrimmed episode timeline."
            )
        if frame_stride is None and (not np.isfinite(sample_hz) or sample_hz <= 0):
            raise ValueError(f"sample_hz must be positive, got {sample_hz!r}")
        if frame_stride is not None and int(frame_stride) <= 0:
            raise ValueError(f"frame_stride must be positive, got {frame_stride!r}")
        if int(max_boxes_per_view) <= 0:
            raise ValueError("max_boxes_per_view must be positive")
        if not 0.0 <= float(dedup_iou) <= 1.0:
            raise ValueError("dedup_iou must lie in [0, 1]")
        if single_arm_slot not in ("hand_left", "hand_right"):
            raise ValueError("single_arm_slot must be 'hand_left' or 'hand_right'")
        if int(traj_num_waypoints) <= 1:
            raise ValueError("traj_num_waypoints must be greater than 1")
        if instruction_mode not in ("l1", "l1_l3"):
            raise ValueError("instruction_mode must be 'l1' or 'l1_l3'")
        horizon_chunks = tuple(float(value) for value in traj_horizon_chunks)
        if len(horizon_chunks) != 2 or horizon_chunks[0] <= 0 or horizon_chunks[0] > horizon_chunks[1]:
            raise ValueError("traj_horizon_chunks must be [positive_min, max] with min <= max")
        if traj_horizon_mode not in ("subtask", "chunks", "mixed"):
            raise ValueError("traj_horizon_mode must be 'subtask', 'chunks', or 'mixed'")
        if not 0.0 <= float(traj_subtask_probability) <= 1.0:
            raise ValueError("traj_subtask_probability must lie in [0, 1]")
        keypoint_range = tuple(int(value) for value in traj_keypoint_range)
        if len(keypoint_range) != 2 or keypoint_range[0] < 2 or keypoint_range[0] > keypoint_range[1]:
            raise ValueError("traj_keypoint_range must be [min, max] with 2 <= min <= max")
        if not 0.0 <= float(traj_keypoint_probability) <= 1.0:
            raise ValueError("traj_keypoint_probability must lie in [0, 1]")
        noise_range = tuple(float(value) for value in traj_noise_range)
        if len(noise_range) != 2 or noise_range[0] < 0.0 or noise_range[0] > noise_range[1]:
            raise ValueError("traj_noise_range must be [min, max] with 0 <= min <= max")
        for name, value in (
            ("bbox_jitter_fraction", bbox_jitter_fraction),
            ("point_jitter_fraction", point_jitter_fraction),
        ):
            if not 0.0 <= float(value) <= 0.5:
                raise ValueError(f"{name} must lie in [0, 0.5]")

        self._det_sample_hz = float(sample_hz)
        self._det_frame_stride = int(frame_stride) if frame_stride is not None else None
        self._det_tracks = None if tracks is None else frozenset(str(value) for value in tracks)
        unknown_bbox_views = set(bbox_views).difference(_VIEW_NAMES)
        if unknown_bbox_views:
            raise ValueError(f"Unknown bbox_views entries: {sorted(unknown_bbox_views)}")
        self._det_bbox_view_indices = frozenset(_VIEW_NAMES.index(value) for value in bbox_views)
        unknown_views = set(require_views).difference(_VIEW_NAMES)
        if unknown_views:
            raise ValueError(f"Unknown require_views entries: {sorted(unknown_views)}")
        self._det_required_view_indices = tuple(_VIEW_NAMES.index(value) for value in require_views)
        if not set(self._det_required_view_indices).issubset(self._det_bbox_view_indices):
            raise ValueError("require_views must be a subset of bbox_views")
        self._det_require_safe = bool(require_safe)
        self._det_min_confidence = float(min_confidence)
        self._det_drop_interpolated = bool(drop_interpolated)
        self._det_max_boxes = int(max_boxes_per_view)
        self._det_dedup_iou = float(dedup_iou)
        self._det_single_arm_slot = single_arm_slot
        self._det_task_template = str(task_template)
        self._det_instruction_mode = instruction_mode
        self._det_emit_subtask_traj = bool(emit_subtask_traj)
        self._det_traj_num_waypoints = int(traj_num_waypoints)
        self._det_traj_horizon_chunks = horizon_chunks
        self._det_traj_horizon_mode = traj_horizon_mode
        self._det_traj_subtask_probability = float(traj_subtask_probability)
        self._det_spatial_condition_augment = bool(spatial_condition_augment)
        self._det_bbox_jitter_fraction = float(bbox_jitter_fraction)
        self._det_point_jitter_fraction = float(point_jitter_fraction)
        self._det_traj_keypoint_range = keypoint_range
        self._det_traj_keypoint_probability = float(traj_keypoint_probability)
        self._det_traj_noise_range = noise_range
        self._det_visual_prompt = build_visual_prompt_config(visual_prompt, split=str(kwargs.get("split", "train")))

        self._det_include_unannotated = bool(include_unannotated)
        semantic_path = Path(dataset_dir) / "meta" / "semantic_segments.parquet"
        if not semantic_path.is_file() and not self._det_include_unannotated:
            raise FileNotFoundError(f"{semantic_path} is missing; this is not an annotated release")

        info_fps = self._read_info_fps(Path(dataset_dir))
        num_frames = int(kwargs.get("num_frames", 33))
        video_stride = max(1, int(kwargs.get("video_stride", 4)))
        if self._det_frame_stride is not None:
            self._annotation_stride = self._det_frame_stride
        else:
            target_stride = max(1, int(round(info_fps / self._det_sample_hz)))
            # Align anchor frames to the video sampling grid. Otherwise, e.g.
            # 30fps/2Hz=15 with video_stride=4 creates many residue classes and
            # inflates the future-frame semantic index unnecessarily.
            self._annotation_stride = max(
                video_stride,
                int(round(target_stride / video_stride)) * video_stride,
            )
        temporal_stride = max(1, int(kwargs.get("temporal_stride", 1)))
        self._det_sequence_offsets = (
            np.arange(0, num_frames, video_stride, dtype=np.int64) * temporal_stride
        )
        self._det_sequence_residues = frozenset(
            int(offset % self._annotation_stride) for offset in self._det_sequence_offsets
        )
        self._boxes_by_frame, self._subgoals_by_episode = (
            self._load_semantic_index(semantic_path) if semantic_path.is_file() else ({}, {})
        )
        self._annotation_frames_by_episode: Dict[int, Tuple[int, ...]] = {}
        for episode_index, frame_index in self._boxes_by_frame:
            if frame_index % self._annotation_stride == 0:
                self._annotation_frames_by_episode.setdefault(episode_index, []).append(frame_index)
        self._annotation_frames_by_episode = {
            episode_index: tuple(sorted(set(frames)))
            for episode_index, frames in self._annotation_frames_by_episode.items()
        }
        if not self._boxes_by_frame and not self._det_include_unannotated:
            raise ValueError(f"{semantic_path} has no bbox rows after the configured filters")

        super().__init__(dataset_dir, trim_csv=None, **kwargs)

    @staticmethod
    def _read_info_fps(dataset_dir: Path) -> float:
        import json

        with open(dataset_dir / "meta" / "info.json") as handle:
            fps = float(json.load(handle)["fps"])
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"{dataset_dir}/meta/info.json has invalid fps={fps!r}")
        return fps

    def _load_semantic_index(
        self, path: Path
    ) -> Tuple[
        Dict[Tuple[int, int], Tuple[Tuple[GroundingBox, ...], ...]],
        Dict[int, Tuple[Subgoal, ...]],
    ]:
        parquet = pq.ParquetFile(path)
        missing = sorted(set(_SEMANTIC_COLUMNS).difference(parquet.schema_arrow.names))
        if missing:
            raise ValueError(f"{path} is missing semantic columns {missing}")

        raw_boxes: Dict[Tuple[int, int, int], List[GroundingBox]] = {}
        raw_subgoals: Dict[int, List[Subgoal]] = {}
        columns = list(_SEMANTIC_COLUMNS)
        if "quality" in parquet.schema_arrow.names:
            columns.append("quality")
        for batch in parquet.iter_batches(batch_size=65_536, columns=columns):
            for row in batch.to_pylist():
                semantic_type = row["semantic_type"]
                episode_index = int(row["episode_index"])
                if semantic_type == "subgoal":
                    text = sys.intern(str(row["subgoal_text"] or "").strip())
                    if text:
                        step = row["step_index"]
                        raw_subgoals.setdefault(episode_index, []).append(
                            Subgoal(
                                start_frame=int(row["start_frame"]),
                                end_frame=int(row["end_frame"]),
                                step_index=float(step) if step is not None and np.isfinite(step) else -1.0,
                                text=text,
                                quality=bool(row["quality"]) if row.get("quality") is not None else True,
                            )
                        )
                    continue
                if semantic_type != "bbox":
                    continue

                frame_index = int(row["start_frame"])
                if frame_index % self._annotation_stride not in self._det_sequence_residues:
                    continue
                if not bool(row["bbox_valid"]):
                    continue
                if self._det_require_safe and not bool(row["bbox_safe"]):
                    continue
                confidence = row["bbox_confidence"]
                if confidence is None or not np.isfinite(confidence) or float(confidence) < self._det_min_confidence:
                    continue
                if self._det_tracks is not None and str(row["track"] or "") not in self._det_tracks:
                    continue
                if self._det_drop_interpolated and row["source_frame_type"] == "gaze_bbox_interpolated":
                    continue
                values = (row["bbox_cx"], row["bbox_cy"], row["bbox_w"], row["bbox_h"])
                if any(value is None or not np.isfinite(value) for value in values):
                    continue
                cx, cy, width, height = (float(value) for value in values)
                if width <= 0 or height <= 0:
                    continue
                view_index = _camera_view_index(
                    str(row["camera_slot"] or ""),
                    str(row["video_key"] or ""),
                    self._det_single_arm_slot,
                )
                if view_index is None:
                    continue
                if view_index not in self._det_bbox_view_indices:
                    continue
                phrase = sys.intern(str(row["subgoal_text"] or "").strip())
                if not phrase:
                    continue
                raw_boxes.setdefault((episode_index, frame_index, view_index), []).append(
                    GroundingBox(
                        phrase=phrase,
                        xyxy=cxcywh_to_xyxy(cx, cy, width, height),
                        confidence=float(confidence),
                    )
                )

        boxes_by_frame: Dict[Tuple[int, int], Tuple[Tuple[GroundingBox, ...], ...]] = {}
        frame_keys = sorted({(episode_index, frame_index) for episode_index, frame_index, _ in raw_boxes})
        for frame_key in frame_keys:
            views = tuple(
                deduplicate_boxes(
                    raw_boxes.get((*frame_key, view_index), ()),
                    iou_threshold=self._det_dedup_iou,
                    limit=self._det_max_boxes,
                )
                for view_index in range(3)
            )
            if self._det_required_view_indices and any(not views[index] for index in self._det_required_view_indices):
                continue
            boxes_by_frame[frame_key] = views

        subgoals_by_episode = {
            episode_index: tuple(sorted(items, key=lambda item: (item.start_frame, item.step_index)))
            for episode_index, items in raw_subgoals.items()
        }
        logger.info(
            "InternDataA1Det(%s): indexed %d sampled bbox frames across %d episodes (stride=%d)",
            self._dataset_id if hasattr(self, "_dataset_id") else path.parent.parent.name,
            len(boxes_by_frame),
            len({key[0] for key in boxes_by_frame}),
            self._annotation_stride,
        )
        return boxes_by_frame, subgoals_by_episode

    def _filter_episodes(self, eps_df):
        eps_df = super()._filter_episodes(eps_df)
        if self._det_include_unannotated:
            return eps_df
        annotated = set(self._annotation_frames_by_episode)
        return eps_df[eps_df["episode_index"].isin(annotated)].reset_index(drop=True)

    def _rebuild_episode_arrays(self) -> None:
        super()._rebuild_episode_arrays()
        self._det_ep_local_by_index = {
            int(episode_index): local_index
            for local_index, episode_index in enumerate(self._eps_df["episode_index"].to_numpy())
        }
        if not hasattr(self, "_annotation_frames_by_episode"):
            return

        self._l1_task_by_episode = {
            int(row["episode_index"]): select_english_task(row.get("tasks"))
            for _, row in self._eps_df.iterrows()
        }
        base_indices: List[int] = []
        episode_indices: List[int] = []
        frame_indices: List[int] = []
        min_window_len = self._raw_window_len if self._split == "val" else self._train_min_window_len()
        for ep_local, (_, row) in enumerate(self._eps_df.iterrows()):
            episode_index = int(row["episode_index"])
            valid_start = int(self._ep_valid_start[ep_local])
            valid_end = int(self._ep_valid_end[ep_local])
            max_start = valid_end - min_window_len
            anchors = self._annotation_frames_by_episode.get(episode_index, ())
            if self._det_include_unannotated:
                first_anchor = ((valid_start + self._annotation_stride - 1) // self._annotation_stride) * self._annotation_stride
                anchors = range(first_anchor, max_start + 1, self._annotation_stride)
            for frame_index in anchors:
                if frame_index < valid_start or frame_index > max_start:
                    continue
                delta = frame_index - valid_start
                if delta % self._window_stride:
                    continue
                base_indices.append(int(self._cum_n_starts[ep_local]) + delta // self._window_stride)
                episode_indices.append(episode_index)
                frame_indices.append(frame_index)

        self._det_base_indices = np.asarray(base_indices, dtype=np.int64)
        self._det_episode_indices = np.asarray(episode_indices, dtype=np.int64)
        self._det_frame_indices = np.asarray(frame_indices, dtype=np.int64)
        self._n_total = int(len(self._det_base_indices))

    def _trajectory_robot_points(self, poses: np.ndarray) -> np.ndarray:
        return poses

    def _subtask_trajectory_fields(self, episode_index: int, frame_index: int) -> Dict[str, Any]:
        time_steps = self._num_video_frames
        arms = 2
        waypoints = self._det_traj_num_waypoints
        source = np.zeros((time_steps, arms, waypoints, 2), dtype=np.float32)
        canvas = np.zeros_like(source)
        valid = np.zeros((time_steps, arms, waypoints), dtype=bool)
        render_valid = np.zeros_like(valid)
        fields: Dict[str, Any] = {
            "traj_2d_sequence": torch.from_numpy(source),
            "traj_canvas_sequence": torch.from_numpy(canvas),
            "traj_valid_sequence": torch.from_numpy(valid),
            "traj_subtask_start_frame": frame_index,
            "traj_subtask_end_frame": frame_index,
        }
        if not self._det_emit_subtask_traj:
            # Rendering and mixed-source batches still need the fixed-shape
            # trajectory fields when this source only supplies box prompts.
            return fields

        ep_local = self._det_ep_local_by_index[episode_index]
        valid_end = int(self._ep_valid_end[ep_local])
        active = _active_subgoal(self._subgoals_by_episode.get(episode_index, ()), frame_index)
        requested_horizon_mode = self._det_traj_horizon_mode
        horizon_mode = requested_horizon_mode
        if horizon_mode == "mixed":
            horizon_mode = (
                "subtask"
                if self._split == "train" and random.random() < self._det_traj_subtask_probability
                else "chunks"
            )

        horizon_chunks: Optional[float] = None
        short_subtask_fallback = False
        use_subtask = horizon_mode == "subtask" and active is not None and frame_index <= active.end_frame
        if use_subtask:
            later_starts = [
                item.start_frame
                for item in self._subgoals_by_episode.get(episode_index, ())
                if item.start_frame > active.start_frame
            ]
            effective_end = active.end_frame + 1
            if later_starts:
                effective_end = min(effective_end, min(later_starts))
            effective_end = min(effective_end, valid_end)
            if requested_horizon_mode == "mixed" and not subtask_covers_clip(
                frame_index,
                effective_end,
                valid_end,
                self._raw_window_len,
            ):
                use_subtask = False
                short_subtask_fallback = True

        if use_subtask:
            trajectory_text = active.text
        else:
            horizon_mode = "chunks"
            min_chunks, max_chunks = self._det_traj_horizon_chunks
            horizon_chunks = (
                1.0
                if short_subtask_fallback
                else (
                    random.uniform(min_chunks, max_chunks)
                    if self._split == "train" and min_chunks < max_chunks
                    else max_chunks
                )
            )
            horizon_frames = max(1, int(round(self._raw_window_len * horizon_chunks)))
            effective_end = min(frame_index + horizon_frames, valid_end)
            trajectory_text = (
                "action chunk" if horizon_chunks == 1 else f"{horizon_chunks:.3g} action chunks"
            )
        fields.update(
            {
                "traj_subtask_text": trajectory_text,
                "traj_subtask_start_frame": int(frame_index),
                "traj_subtask_end_frame": int(effective_end),
                "traj_horizon_chunks": horizon_chunks,
                "traj_horizon_mode": horizon_mode,
            }
        )
        if frame_index >= effective_end:
            return fields

        row = self._eps_df.iloc[ep_local]
        local_start = int(self._ep_data_row_offset[ep_local]) + frame_index
        segment_length = effective_end - frame_index
        actual_raw_len = min(self._raw_window_len, valid_end - frame_index)
        load_length = max(segment_length, actual_raw_len)
        table = self._load_data_table(int(row["data/chunk_index"]), int(row["data/file_index"]))
        window = table.slice(local_start, load_length).to_pandas()
        if len(window) != load_length:
            raise ValueError(
                f"InternDataA1Det({self._dataset_id}): trajectory at episode {episode_index} "
                f"needs {load_length} rows from frame {frame_index}, got {len(window)}"
            )

        intrinsics = np.stack(window["head_camera_intrinsics"].values).astype(np.float64)
        extrinsics = np.stack(window["head_camera_to_robot_extrinsics"].values).astype(np.float64)
        paths = []
        for column in self._det_traj_tcp_columns:
            points = np.stack(window[column].values).astype(np.float64)
            projected = project_robot_points_to_camera(
                self._trajectory_robot_points(points), extrinsics, intrinsics
            )
            projected[:, 0] /= float(self._det_head_width)
            projected[:, 1] /= float(self._det_head_height)
            paths.append(projected)

        def sequences(length: int, augment: bool):
            source = np.zeros((time_steps, arms, waypoints, 2), dtype=np.float32)
            canvas = np.zeros_like(source)
            valid = np.zeros((time_steps, arms, waypoints), dtype=bool)
            render_valid = np.zeros_like(valid)
            for arm_index, path in enumerate(paths):
                projected = path[:length]
                if self.ANCHOR_TRAJECTORY_START:
                    sequence, suffix_valid = anchored_trajectory_sequence(
                        projected, self._raw_video_offsets, waypoints,
                        augment=augment, keypoint_range=self._det_traj_keypoint_range,
                        noise_range=self._det_traj_noise_range,
                        keypoint_probability=self._det_traj_keypoint_probability,
                    )
                else:
                    if augment:
                        projected = coarsen_trajectory(
                            projected,
                            len(projected),
                            self._det_traj_keypoint_range,
                            self._det_traj_noise_range,
                            self._det_traj_keypoint_probability,
                        )
                    fixed, suffix_valid = fixed_trajectory_suffixes(
                        projected, self._raw_video_offsets, waypoints,
                    )
                    sequence = np.broadcast_to(fixed, (time_steps, waypoints, 2))
                for time_index, raw_offset in enumerate(self._raw_video_offsets):
                    if raw_offset >= actual_raw_len or raw_offset >= length:
                        continue
                    fixed = sequence[time_index]
                    render_valid[time_index, arm_index] = (
                        suffix_valid[time_index]
                        & np.isfinite(fixed).all(axis=1)
                    )
                    point_valid = (
                        render_valid[time_index, arm_index]
                        & (fixed[:, 0] >= 0.0)
                        & (fixed[:, 0] < 1.0)
                        & (fixed[:, 1] >= 0.0)
                        & (fixed[:, 1] < 1.0)
                    )
                    source[time_index, arm_index] = np.nan_to_num(fixed, nan=0.0)
                    canvas[time_index, arm_index] = source_points_to_canvas(
                        source[time_index, arm_index], self._multiview
                    )
                    valid[time_index, arm_index] = point_valid
            output = {
                "traj_2d_sequence": torch.from_numpy(source),
                "traj_canvas_sequence": torch.from_numpy(canvas),
                "traj_valid_sequence": torch.from_numpy(valid),
            }
            if self.ANCHOR_TRAJECTORY_START:
                output["traj_render_valid_sequence"] = torch.from_numpy(render_valid)
            return output

        fields.update(
            sequences(segment_length, self._split == "train" and self._det_spatial_condition_augment)
        )
        attach_clean_future_fields(fields, sequences(actual_raw_len, False), CLEAN_FUTURE_TRAJ_KEYS)
        return fields

    @property
    def effective_hours(self) -> float:
        """Approximate represented footage at the configured annotation stride."""

        return float(len(self)) * float(self._annotation_stride) / self._fps / 3600.0

    def _getitem_impl(self, idx: int) -> dict:
        if not 0 <= idx < len(self):
            raise IndexError(f"{type(self).__name__} idx {idx} out of range [0, {len(self)})")
        base_index = int(self._det_base_indices[idx])
        episode_index = int(self._det_episode_indices[idx])
        frame_index = int(self._det_frame_indices[idx])
        sample = super()._getitem_impl(base_index)

        boxes_by_view = self._boxes_by_frame.get((episode_index, frame_index), ((), (), ()))
        if not self._multiview:
            boxes_by_view = (boxes_by_view[0], (), ())

        bbox = np.zeros((3, self._det_max_boxes, 4), dtype=np.float32)
        bbox_canvas = np.zeros_like(bbox)
        bbox_confidence = np.zeros((3, self._det_max_boxes), dtype=np.float32)
        bbox_valid = np.zeros((3, self._det_max_boxes), dtype=bool)
        bbox_phrase = [["" for _ in range(self._det_max_boxes)] for _ in range(3)]
        for view_index, boxes in enumerate(boxes_by_view):
            for box_index, box in enumerate(boxes):
                bbox[view_index, box_index] = box.xyxy
                bbox_canvas[view_index, box_index] = source_box_to_canvas(
                    box.xyxy, view_index, self._multiview
                )
                bbox_confidence[view_index, box_index] = box.confidence
                bbox_valid[view_index, box_index] = True
                bbox_phrase[view_index][box_index] = box.phrase

        l1_task = self._l1_task_by_episode.get(episode_index) or sample["prompt"]
        grounding_phrases = collect_grounding_phrases(boxes_by_view)
        grounding_text = "; ".join(grounding_phrases)
        instruction = format_instruction(
            l1_task,
            "",
            self._det_task_template,
            objects=grounding_text if self._det_instruction_mode == "l1_l3" else "",
        )

        if not grounding_phrases:
            instruction = l1_task

        sample.update(
            {
                "prompt": instruction,
                "task": instruction,
                "instruction": instruction,
                "subtask_text": grounding_text,
                "grounding_text": grounding_text,
                "grounding_phrases": grounding_phrases,
                "text_label": format_text_label(boxes_by_view),
                "bbox": torch.from_numpy(bbox),
                "bbox_canvas": torch.from_numpy(bbox_canvas),
                "bbox_valid": torch.from_numpy(bbox_valid),
                "bbox_confidence": torch.from_numpy(bbox_confidence),
                "bbox_phrase": tuple(tuple(view) for view in bbox_phrase),
                "point": torch.from_numpy(bbox_centers(bbox, bbox_valid)),
                "point_canvas": torch.from_numpy(bbox_centers(bbox_canvas, bbox_valid)),
                "point_valid": torch.from_numpy(bbox_valid.copy()),
                "point_phrase": tuple(tuple(view) for view in bbox_phrase),
                "point_source": "bbox_center",
                "bbox_episode_index": episode_index,
                "bbox_frame_index": frame_index,
            }
        )
        sample.update(self._subtask_trajectory_fields(episode_index, frame_index))
        augment = self._split == "train" and self._det_spatial_condition_augment
        bbox_jitter = self._det_bbox_jitter_fraction if augment else 0.0
        point_jitter = self._det_point_jitter_fraction if augment else 0.0
        sample.update(
            build_bbox_sequence(
                self._boxes_by_frame,
                episode_index,
                frame_index,
                self._raw_video_offsets,
                self._det_max_boxes,
                self._multiview,
                bbox_jitter_fraction=bbox_jitter,
                point_jitter_fraction=point_jitter,
            )
        )
        if bbox_jitter > 0 or point_jitter > 0:
            attach_clean_future_fields(
                sample,
                build_bbox_sequence(
                    self._boxes_by_frame,
                    episode_index,
                    frame_index,
                    self._raw_video_offsets,
                    self._det_max_boxes,
                    self._multiview,
                ),
                CLEAN_FUTURE_BBOX_KEYS,
            )
        render_visual_prompts(sample, self._det_visual_prompt, multiview=self._multiview)
        return pad_spatial_condition_sequences(sample, sample["video_mask"])


class InternDataA1DetDataset(BBoxGroundingMixin, InternDataA1Dataset):
    """InternData-A1 clips anchored on filtered Gemini/SAM3 bbox frames."""

    CONFIG_KEYS = BBoxGroundingMixin.CONFIG_KEYS + (
        "traj_tcp_offset_by_embodiment_m",
        "roboatom_subtask_path",
        "episode_filter",
    )
    ANCHOR_TRAJECTORY_START = True
    EPISODE_FILTERS = ("all", "labeled", "unlabeled")

    def __init__(
        self,
        dataset_dir: str,
        *,
        traj_tcp_offset_by_embodiment_m=None,
        roboatom_subtask_path=None,
        episode_filter: str = "all",
        **kwargs,
    ):
        """``roboatom_subtask_path`` adds subtask prompts and horizons to episodes
        without local subgoals; locally annotated episodes are unchanged.
        ``episode_filter`` keeps all episodes, only labeled ones (boxes or any
        subgoals), or only unlabeled ones."""

        if episode_filter not in self.EPISODE_FILTERS:
            raise ValueError(f"episode_filter must be one of {self.EPISODE_FILTERS}, got {episode_filter!r}")
        if episode_filter != "all" and not kwargs.get("include_unannotated", False):
            raise ValueError("episode_filter requires include_unannotated=true")
        self._episode_filter = episode_filter
        self._traj_tcp_offsets = {}
        if traj_tcp_offset_by_embodiment_m is not None:
            for embodiment, value in traj_tcp_offset_by_embodiment_m.items():
                offset = np.asarray(value, dtype=np.float64)
                if offset.shape != (3,) or not np.isfinite(offset).all():
                    raise ValueError(f"Invalid trajectory TCP offset for {embodiment}: {value}")
                self._traj_tcp_offsets[str(embodiment)] = offset.copy()
        # _filter_episodes runs inside super().__init__ and needs these labels.
        self._roboatom_subgoals = roboatom_bucket_subgoals(roboatom_subtask_path, dataset_dir)
        super().__init__(dataset_dir, **kwargs)

        extra = {ep: items for ep, items in self._roboatom_subgoals.items() if ep not in self._subgoals_by_episode}
        self._subgoals_by_episode = {**self._subgoals_by_episode, **extra}
        self._roboatom_episodes = frozenset(extra)

    def _filter_episodes(self, eps_df):
        eps_df = super()._filter_episodes(eps_df)
        if self._episode_filter == "all":
            return eps_df
        labeled = {*self._annotation_frames_by_episode, *self._subgoals_by_episode, *self._roboatom_subgoals}
        keep = eps_df["episode_index"].astype(int).isin(labeled)
        return eps_df[keep if self._episode_filter == "labeled" else ~keep].reset_index(drop=True)

    def _getitem_impl(self, idx: int) -> dict:
        sample = super()._getitem_impl(idx)
        episode = int(sample["bbox_episode_index"])
        if episode not in self._roboatom_episodes:
            return sample
        frame = int(sample["bbox_frame_index"])
        clip_end = min(frame + self._raw_window_len, int(self._ep_valid_end[self._det_ep_local_by_index[episode]]))
        text = resolve_subtask_instruction(self._subgoals_by_episode[episode], frame, clip_end)
        if text is not None:
            cues, rendered_prompt = input_frame_cues(sample), sample["prompt"]
            sample.update(prompt=text, task=text, instruction=text, subtask_text=text)
            reapply_guidance_text(sample, self._det_visual_prompt, cues, rendered_prompt)
        return sample

    def _trajectory_robot_points(self, poses: np.ndarray) -> np.ndarray:
        offset = self._traj_tcp_offsets.get(self._embodiment)
        if offset is None or not np.any(offset):
            return poses
        return offset_tcp_positions(poses, offset)

    def _resolve_cameras(self, info: dict):
        cameras = super()._resolve_cameras(info)
        if not self._det_emit_subtask_traj:
            self._det_traj_tcp_columns = ()
            return cameras

        features = info.get("features", {}) or {}
        if self._arm_layout == "bimanual":
            tcp_columns = (
                "states.left_tcp_to_robot_pose",
                "states.right_tcp_to_robot_pose",
            )
        else:
            tcp_columns = ("states.tcp_to_robot_pose",)
        calibration_columns = (
            "head_camera_intrinsics",
            "head_camera_to_robot_extrinsics",
        )
        missing = [column for column in (*calibration_columns, *tcp_columns) if column not in features]
        if missing:
            raise ValueError(
                f"InternData-A1 bucket {self._dataset_id}: subtask trajectory projection "
                f"requires feature(s) {missing}"
            )
        self.NEEDED_COLS = tuple(dict.fromkeys((*self.NEEDED_COLS, *calibration_columns, *tcp_columns)))
        self._det_traj_tcp_columns = tcp_columns
        head_shape = features["images.rgb.head"].get("shape", ())
        if len(head_shape) < 2 or int(head_shape[0]) <= 0 or int(head_shape[1]) <= 0:
            raise ValueError(f"InternData-A1 bucket {self._dataset_id}: invalid head image shape {head_shape}")
        self._det_head_height, self._det_head_width = int(head_shape[0]), int(head_shape[1])
        return cameras

    @classmethod
    def _multibucket_wrapper(cls):
        return MultiInternDataA1DetDataset

    @classmethod
    def from_config(cls, config, split: str = "train") -> Any:
        """Build annotated-only or all releases, according to include_unannotated."""

        dataset_dir = get_cfg(config, "dataset_dir")
        if dataset_dir is None:
            raise ValueError(f"{cls.__name__}: missing dataset_dir")
        root = Path(dataset_dir)

        common: Dict[str, Any] = {"split": split}
        for key in cls.CONFIG_KEYS:
            value = get_cfg(config, key, _CONFIG_MISSING)
            if value is _CONFIG_MISSING:
                continue
            if value is None and key not in ("normalize_mode", "tracks", "frame_stride"):
                continue
            common[key] = value
        stats_root = get_cfg(config, "stats_root") or str(root)
        common["a1_stats_root"] = stats_root

        if (root / "meta" / "info.json").is_file():
            kwargs = dict(common)
            dataset_id = get_cfg(config, "dataset_id")
            if dataset_id is not None:
                kwargs["dataset_id"] = dataset_id
            total_hours = get_cfg(config, "total_hours")
            if total_hours is not None:
                kwargs["max_hours"] = float(total_hours)
                kwargs["subsample_seed"] = int(get_cfg(config, "seed", 42))
            return cls(dataset_dir=str(root), **kwargs)

        if not root.is_dir():
            raise FileNotFoundError(f"{cls.__name__}: {root} does not exist")
        all_buckets = discover_a1_buckets(root)
        sub_dirs = (all_buckets if common.get("include_unannotated", False) else
                    [path for path in all_buckets if (path / "meta" / "semantic_segments.parquet").is_file()])
        if not sub_dirs:
            raise FileNotFoundError(f"{cls.__name__}: no annotated buckets found under {root}")
        logger.info(
            "%s.from_config: selected %d/%d releases",
            cls.__name__,
            len(sub_dirs),
            len(all_buckets),
        )

        normalize_mode = common.get("normalize_mode", cls.DEFAULT_NORMALIZE_MODE)
        if normalize_mode and normalize_mode not in ("none", "null"):
            _validate_a1_root_stats_contributors(root, Path(stats_root), sub_dirs)
        if common.get("episode_filter") == "labeled":
            # Stats are validated against the full root above; skip buckets with no labels at all.
            roboatom_path = common.get("roboatom_subtask_path")
            sub_dirs = [
                sub for sub in sub_dirs
                if (sub / "meta" / "semantic_segments.parquet").is_file()
                or roboatom_bucket_subgoals(roboatom_path, sub)
            ]

        def _per_bucket(sub: Path) -> Dict[str, Any]:
            return {"dataset_id": str(sub.relative_to(root))}

        return build_multibucket(
            cls,
            sub_dirs,
            common,
            base_seed=int(get_cfg(config, "seed", 42)),
            total_hours=get_cfg(config, "total_hours"),
            wrapper_cls=cls._multibucket_wrapper(),
            source_name=cls.__name__,
            per_bucket_kwargs=_per_bucket,
        )


class MultiInternDataA1DetDataset(MultiInternDataA1Dataset):
    """Aggregate filtered InternData-A1 grounding readers."""


__all__ = [
    "GroundingBox",
    "InternDataA1DetDataset",
    "MultiInternDataA1DetDataset",
    "VisualPromptConfig",
    "bbox_centers",
    "bbox_iou",
    "build_visual_prompt_config",
    "build_bbox_sequence",
    "build_trajectory_sequence",
    "coarsen_trajectory",
    "collect_grounding_phrases",
    "cxcywh_to_xyxy",
    "deduplicate_boxes",
    "fixed_trajectory_suffixes",
    "format_instruction",
    "format_text_label",
    "load_roboatom_subgoals",
    "roboatom_bucket_subgoals",
    "pad_spatial_condition_sequences",
    "project_robot_points_to_camera",
    "quantize_box",
    "resample_polyline",
    "render_visual_prompts",
    "resolve_subtask_instruction",
    "select_english_task",
    "source_box_to_canvas",
    "source_points_to_canvas",
    "subtask_covers_clip",
]
