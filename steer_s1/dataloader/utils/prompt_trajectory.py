"""Finetune trajectory prompts (RoboTwin / RoboDojo / LIBERO bbox readers).

Extends ``interndata_a1_det.build_trajectory_sequence`` with corner-preserving
(Douglas-Peucker) vertices and a horizon-dependent vertex count. With both
options off it delegates to the shared implementation unchanged.
"""

from __future__ import annotations

import random
from typing import Optional, Sequence, Tuple

import numpy as np

from steer_s1.dataloader.interndata_a1_det import build_trajectory_sequence, resample_polyline

TRAJ_VERTEX_MODES = ("arc_length", "douglas_peucker")
TRAJ_NOISE_MODES = ("smooth", "independent")


def _point_segment_distance(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    direction = end - start
    length_sq = float(direction @ direction)
    if length_sq <= 1e-16:
        return np.linalg.norm(points - start, axis=1)
    fraction = np.clip((points - start) @ direction / length_sq, 0.0, 1.0)
    return np.linalg.norm(points - (start + fraction[:, None] * direction), axis=1)


def trajectory_vertices(
    points: np.ndarray,
    num_points: int,
    vertex_mode: str = "arc_length",
) -> Tuple[np.ndarray, np.ndarray]:
    """Pick ``num_points`` polyline vertices and their arc-length progress in [0, 1].

    ``arc_length`` spaces vertices evenly along the path. ``douglas_peucker``
    keeps both endpoints and greedily adds the source point farthest from the
    current polyline, so corners survive; once the path is straight to within
    1e-6 the longest remaining span is split at its arc-length midpoint.
    """
    if vertex_mode not in TRAJ_VERTEX_MODES:
        raise ValueError(f"vertex_mode must be one of {TRAJ_VERTEX_MODES}, got {vertex_mode!r}")
    count = int(num_points)
    values = np.asarray(points, dtype=np.float64)
    finite = values[np.isfinite(values).all(axis=1)]
    uniform = np.linspace(0.0, 1.0, count, dtype=np.float64)
    if len(finite) < 2:
        return resample_polyline(values, count), uniform
    cumulative = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(finite, axis=0), axis=1))]
    if vertex_mode == "arc_length" or cumulative[-1] <= 1e-8 or len(finite) < count:
        return resample_polyline(values, count), uniform

    selected = [0, len(finite) - 1]
    while len(selected) < count:
        best = (-1.0, -1)
        for left, right in zip(selected[:-1], selected[1:]):
            if right - left < 2:
                continue
            distance = _point_segment_distance(finite[left + 1 : right], finite[left], finite[right])
            index = int(np.argmax(distance))
            if distance[index] > best[0]:
                best = (float(distance[index]), left + 1 + index)
        if best[0] <= 1e-6:
            spans = [(cumulative[right] - cumulative[left], left, right)
                     for left, right in zip(selected[:-1], selected[1:]) if right - left >= 2]
            _, left, right = max(spans)
            middle = 0.5 * (cumulative[left] + cumulative[right])
            best = (0.0, int(np.clip(np.searchsorted(cumulative, middle), left + 1, right - 1)))
        selected = sorted(selected + [best[1]])
    indices = np.asarray(selected)
    return finite[indices].astype(np.float32), cumulative[indices] / cumulative[-1]


def sample_keypoint_count(
    num_frames: int,
    keypoint_range: Sequence[int],
    keypoint_length_range: Optional[Sequence[float]],
) -> int:
    """Uniform in ``keypoint_range``, or biased to its max for long horizons.

    With ``keypoint_length_range=(short, long)`` frames: ``min + Binomial(max - min,
    0.15 + 0.7 * t)``, ``t`` the clipped position of ``num_frames`` in that range.
    """
    low, high = (int(value) for value in keypoint_range)
    if keypoint_length_range is None:
        return random.randint(low, high)
    short, long = (float(value) for value in keypoint_length_range)
    t = float(np.clip((num_frames - short) / max(long - short, 1.0), 0.0, 1.0))
    probability = 0.15 + 0.7 * t
    return low + sum(random.random() < probability for _ in range(high - low))


def build_prompt_trajectory_sequence(
    points: np.ndarray,
    frame_offsets: Sequence[int],
    capacity: int,
    *,
    augment: bool = False,
    keypoint_range: Sequence[int] = (3, 5),
    noise_range: Sequence[float] = (0.01, 0.02),
    keypoint_probability: float = 1.0,
    vertex_mode: str = "arc_length",
    keypoint_length_range: Optional[Sequence[float]] = None,
    noise_mode: str = "smooth",
) -> Tuple[np.ndarray, np.ndarray]:
    """Build temporally consistent prompts with smooth or per-vertex noise.

    Both modes sample one amplitude per path. Independent mode samples each
    vertex's X/Y offsets separately; future vertices stay fixed across frames.
    """
    if noise_mode not in TRAJ_NOISE_MODES:
        raise ValueError(f"noise_mode must be one of {TRAJ_NOISE_MODES}, got {noise_mode!r}")
    if (vertex_mode == "arc_length" and keypoint_length_range is None
            and (noise_mode == "smooth" or not augment)):
        return build_trajectory_sequence(
            points, frame_offsets, capacity, augment=augment, keypoint_range=keypoint_range,
            noise_range=noise_range, keypoint_probability=keypoint_probability,
        )
    values = np.asarray(points, dtype=np.float64)
    offsets = tuple(int(offset) for offset in frame_offsets)
    sparse = augment and random.random() < float(keypoint_probability)
    count = (min(capacity, sample_keypoint_count(len(values), keypoint_range, keypoint_length_range))
             if sparse else capacity)
    sequence = np.zeros((len(offsets), capacity, 2), dtype=np.float32)
    valid = np.zeros((len(offsets), capacity), dtype=bool)
    vertices, vertex_progress = trajectory_vertices(values, count, vertex_mode)
    finite_indices = np.flatnonzero(np.isfinite(values).all(axis=1))
    if not len(finite_indices) or not np.isfinite(vertices).all():
        return sequence, valid
    original = values[finite_indices]
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(original, axis=0), axis=1))]
    progress = (distance / distance[-1] if distance[-1] > 1e-8
                else finite_indices.astype(np.float64) / max(len(values) - 1, 1))

    if augment:
        amplitude = random.uniform(*noise_range)
        noise_count = count if noise_mode == "independent" else min(4, count)
        noise = np.asarray([
            [random.uniform(-amplitude, amplitude), random.uniform(-amplitude, amplitude)]
            for _ in range(noise_count)
        ], dtype=np.float32)
        if noise_mode == "independent":
            vertices = vertices + noise
        else:
            controls = np.linspace(0.0, 1.0, noise_count)
            targets = np.linspace(0.0, 1.0, count)
            vertices = vertices + np.column_stack([
                np.interp(targets, controls, noise[:, axis]) for axis in range(2)
            ]).astype(np.float32)
    sequence[:, :count] = vertices

    for time_index, offset in enumerate(offsets):
        future = np.flatnonzero(finite_indices >= offset)
        if not len(future):
            continue
        current = progress[future[0]]
        if not sparse or count < 2:
            # Dense prompts keep fixed vertices and only hide the elapsed ones.
            valid[time_index, :count] = vertex_progress >= current - 1e-8
            continue
        if current >= 1.0:
            valid[time_index, count - 1] = True
            continue
        segment = max(0, min(int(np.searchsorted(vertex_progress, current, side="right")) - 1, count - 2))
        span = max(vertex_progress[segment + 1] - vertex_progress[segment], 1e-12)
        fraction = float(np.clip((current - vertex_progress[segment]) / span, 0.0, 1.0))
        sequence[time_index, segment] = (1.0 - fraction) * vertices[segment] + fraction * vertices[segment + 1]
        valid[time_index, segment:count] = True
    return sequence, valid


__all__ = [
    "TRAJ_VERTEX_MODES",
    "TRAJ_NOISE_MODES",
    "build_prompt_trajectory_sequence",
    "sample_keypoint_count",
    "trajectory_vertices",
]
