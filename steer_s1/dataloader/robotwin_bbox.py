"""RoboTwin ``demo_clean`` episodes with active-object boxes and EEF trajectory prompts."""

from __future__ import annotations

import json
import os
import random
from typing import Any, Optional, Sequence

import h5py
import numpy as np
import torch

from steer_s1.dataloader.interndata_a1_det import (
    GroundingBox,
    build_bbox_sequence,
    pad_spatial_condition_sequences,
    source_points_to_canvas,
)
from steer_s1.dataloader.robotwin import MultiTaskRoboTwinDataset, RoboTwinDataset
from steer_s1.dataloader.transforms.multiview import format_prompt_for_inference
from steer_s1.dataloader.utils.prompt_trajectory import (
    TRAJ_NOISE_MODES, TRAJ_VERTEX_MODES, build_prompt_trajectory_sequence,
)
from steer_s1.dataloader.utils.visual_prompt import (
    CLEAN_FUTURE_BBOX_KEYS, MissingInputVisualPrompt, PROMPT_TEMPLATE_PREFIX,
    attach_clean_future_fields, build_visual_prompt_config, render_visual_prompts,
)


# RoboTwin Robot._trans_endpose uses gripper_bias - 0.12 for get_*_ee_pose
# (stored in HDF5), and gripper_bias for get_*_tcp_pose. Both use wxyz and
# the same rotation, so the gripper-center TCP is exactly 12 cm along local +X.
ROBOTWIN_TCP_OFFSET_M = (0.12, 0.0, 0.0)


def robotwin_endpose_to_tcp(
    endpose: np.ndarray,
    offset_m: Sequence[float] = ROBOTWIN_TCP_OFFSET_M,
) -> np.ndarray:
    """Convert world-frame [xyz, quaternion_wxyz] EE poses to gripper centers.

    Rotate the local offset separately at every timestep. Invalid poses stay
    NaN so projection never turns a missing orientation into a visible prompt.
    This affects visual trajectories only, not the action/proprio targets.
    """
    poses = np.asarray(endpose, dtype=np.float64)
    offset = np.asarray(offset_m, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 7:
        raise ValueError("endpose must have shape (N, 7): xyz + quaternion_wxyz")
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("traj_tcp_offset_m must contain three finite local xyz values")
    quaternion = poses[:, 3:]
    norms = np.linalg.norm(quaternion, axis=1)
    valid = np.isfinite(poses).all(axis=1) & np.isfinite(norms) & (norms > 1e-8)
    points = np.full((len(poses), 3), np.nan, dtype=np.float64)
    q = quaternion[valid] / norms[valid, None]
    # Quaternion-vector rotation: v' = v + w * t + cross(q.xyz, t).
    t = 2.0 * np.cross(q[:, 1:], offset)
    rotated = offset + q[:, :1] * t + np.cross(q[:, 1:], t)
    points[valid] = poses[valid, :3] + rotated
    return points


class SpatialPromptMixin:
    """Box + projected-TCP prompts over a base dataset's ``_window_index``.

    Subclasses provide ``_base_sample``, ``_frame_boxes``, ``_head_calibration``
    and ``_arm_world_poses`` (world [xyz, quaternion_wxyz] per arm).
    """

    def _init_spatial_prompts(
        self,
        *,
        bbox_views: Sequence[str],
        max_boxes_per_view: int,
        traj_num_waypoints: int,
        traj_tcp_offset_m: Sequence[float],
        traj_tcp_augmentation: Optional[Any],
        traj_horizon_chunks: float | Sequence[float],
        spatial_condition_augment: bool,
        bbox_jitter_fraction: float,
        point_jitter_fraction: float,
        traj_keypoint_range: Sequence[int],
        traj_keypoint_probability: float,
        traj_noise_range: Sequence[float],
        visual_prompt: Optional[Any],
        text_dropout_probability: float,
        traj_vertex_mode: str = "arc_length",
        traj_keypoints_follow_horizon: bool = False,
        traj_noise_mode: str = "smooth",
    ) -> None:
        if traj_num_waypoints < 2:
            raise ValueError("traj_num_waypoints must be >= 2")
        if max_boxes_per_view < 1:
            raise ValueError("max_boxes_per_view must be >= 1")
        if isinstance(traj_horizon_chunks, (int, float)):
            horizon_chunks = (float(traj_horizon_chunks), float(traj_horizon_chunks))
        else:
            horizon_chunks = tuple(float(value) for value in traj_horizon_chunks)
        if (len(horizon_chunks) != 2 or not np.isfinite(horizon_chunks).all()
                or horizon_chunks[0] <= 0 or horizon_chunks[0] > horizon_chunks[1]):
            raise ValueError("traj_horizon_chunks must be a positive number or [min,max]; train samples uniformly")
        keypoint_range = tuple(int(value) for value in traj_keypoint_range)
        if len(keypoint_range) != 2 or keypoint_range[0] < 2 or keypoint_range[0] > keypoint_range[1]:
            raise ValueError("traj_keypoint_range must satisfy 2 <= min <= max")
        noise_range = tuple(float(value) for value in traj_noise_range)
        if len(noise_range) != 2 or noise_range[0] < 0 or noise_range[0] > noise_range[1]:
            raise ValueError("traj_noise_range must satisfy 0 <= min <= max")
        if not 0 <= traj_keypoint_probability <= 1:
            raise ValueError("traj_keypoint_probability must lie in [0,1]")
        if bbox_jitter_fraction < 0 or point_jitter_fraction < 0:
            raise ValueError("bbox/point jitter fractions must be nonnegative")
        tcp_offset = np.asarray(traj_tcp_offset_m, dtype=np.float64)
        if tcp_offset.shape != (3,) or not np.isfinite(tcp_offset).all():
            raise ValueError("traj_tcp_offset_m must contain three finite local xyz values")
        self.traj_tcp_offset_m = tuple(float(value) for value in tcp_offset)
        self.traj_horizon_chunks = horizon_chunks
        self.spatial_condition_augment = bool(spatial_condition_augment) and self.split == "train"
        tcp_aug = traj_tcp_augmentation or {}
        self.traj_tcp_augmentation_enabled = bool(tcp_aug.get("enabled", False)) and self.spatial_condition_augment
        self.traj_tcp_augmentation_probability = float(tcp_aug.get("probability", 0.5))
        tcp_delta = np.asarray(tcp_aug.get("max_delta_m", (0.02, 0.005, 0.005)), dtype=np.float64)
        if tcp_delta.shape != (3,) or not np.isfinite(tcp_delta).all() or (tcp_delta < 0).any():
            raise ValueError("traj_tcp_augmentation.max_delta_m must contain three finite nonnegative values")
        if not 0 <= self.traj_tcp_augmentation_probability <= 1:
            raise ValueError("traj_tcp_augmentation.probability must lie in [0,1]")
        self.traj_tcp_augmentation_max_delta_m = tuple(float(value) for value in tcp_delta)
        self.bbox_jitter_fraction = float(bbox_jitter_fraction)
        self.point_jitter_fraction = float(point_jitter_fraction)
        self.traj_keypoint_range = keypoint_range
        self.traj_keypoint_probability = float(traj_keypoint_probability)
        self.traj_noise_range = noise_range
        if traj_noise_mode not in TRAJ_NOISE_MODES:
            raise ValueError(f"traj_noise_mode must be one of {TRAJ_NOISE_MODES}, got {traj_noise_mode!r}")
        self.traj_noise_mode = traj_noise_mode
        if traj_vertex_mode not in TRAJ_VERTEX_MODES:
            raise ValueError(f"traj_vertex_mode must be one of {TRAJ_VERTEX_MODES}, got {traj_vertex_mode!r}")
        self.traj_vertex_mode = str(traj_vertex_mode)
        self.traj_keypoints_follow_horizon = bool(traj_keypoints_follow_horizon)
        self.max_boxes_per_view = int(max_boxes_per_view)
        self.traj_num_waypoints = int(traj_num_waypoints)
        self.bbox_views = frozenset(bbox_views)
        self.visual_prompt = build_visual_prompt_config(visual_prompt, split=self.split)
        self.text_dropout_probability = float(text_dropout_probability)
        if not 0.0 <= self.text_dropout_probability <= 1.0:
            raise ValueError("text_dropout_probability must lie in [0,1]")
        if self.text_dropout_probability > 0.0 and self.visual_prompt.append_guidance_text:
            raise ValueError(
                "text_dropout_probability would overwrite the appended guidance sentence; "
                "set it to 0 and use visual_prompt.guidance_replace_probability"
            )

    def _sample_traj_tcp_offset(self) -> tuple[float, ...]:
        """One local reference point per arm/window, shared by every future pose."""
        if (not self.traj_tcp_augmentation_enabled
                or random.random() >= self.traj_tcp_augmentation_probability):
            return self.traj_tcp_offset_m
        return tuple(base + random.uniform(-delta, delta)
                     for base, delta in zip(self.traj_tcp_offset_m, self.traj_tcp_augmentation_max_delta_m))

    def _traj_keypoint_length_range(self) -> Optional[tuple[int, int]]:
        if not self.traj_keypoints_follow_horizon:
            return None
        return tuple(max(1, int(round(self.num_frames * chunks))) for chunks in self.traj_horizon_chunks)

    def _trajectory_horizon(self, ep_idx: int, start: int) -> dict[str, Any]:
        """Choose one endpoint for both arms and every frame of this clip."""
        min_chunks, max_chunks = self.traj_horizon_chunks
        horizon_chunks = (
            random.uniform(min_chunks, max_chunks)
            if self.split == "train" and min_chunks < max_chunks
            else max_chunks
        )
        horizon_frames = max(1, int(round(self.num_frames * horizon_chunks)))
        traj_actual_len = min(horizon_frames, self._episode_lengths[ep_idx] - start)
        return {
            "traj_horizon_chunks": horizon_chunks,
            "traj_horizon_mode": "chunks",
            "traj_horizon_length": traj_actual_len,
            "traj_horizon_end_frame": start + traj_actual_len - 1,
        }

    def _spatial_fields(self, ep_idx: int, start: int) -> dict[str, Any]:
        path = self._episode_files[ep_idx]
        actual_len = min(self.num_frames, self._episode_lengths[ep_idx] - start)
        horizon = self._trajectory_horizon(ep_idx, start)
        traj_actual_len = horizon["traj_horizon_length"]
        offsets = self._video_sample_indices
        time_steps = len(offsets)
        boxes_by_frame = {}

        def empty_trajectory():
            source = np.zeros((time_steps, 2, self.traj_num_waypoints, 2), dtype=np.float32)
            return {
                "traj_2d_sequence": source,
                "traj_canvas_sequence": np.zeros_like(source),
                "traj_valid_sequence": np.zeros(source.shape[:-1], dtype=bool),
                "traj_position_canvas_sequence": np.zeros((time_steps, 2, 2), dtype=np.float32),
                "traj_position_valid_sequence": np.zeros((time_steps, 2), dtype=bool),
            }

        def fill(fields, arm_index, projected, trajectory, sequence_valid):
            for time_index, offset in enumerate(offsets):
                if offset < len(projected) and np.isfinite(projected[offset]).all():
                    fields["traj_position_canvas_sequence"][time_index, arm_index] = source_points_to_canvas(
                        projected[offset : offset + 1], self.multiview
                    )[0]
                    fields["traj_position_valid_sequence"][time_index, arm_index] = True
                if offset >= actual_len:
                    continue
                waypoints = trajectory[time_index]
                waypoint_valid = (np.isfinite(waypoints).all(axis=1)
                                  & (waypoints >= 0).all(axis=1) & (waypoints <= 1).all(axis=1))
                source = np.nan_to_num(waypoints)
                fields["traj_2d_sequence"][time_index, arm_index] = source
                fields["traj_canvas_sequence"][time_index, arm_index] = source_points_to_canvas(
                    source, self.multiview
                )
                fields["traj_valid_sequence"][time_index, arm_index] = sequence_valid[time_index] & waypoint_valid

        trajectory_fields, clean_trajectory_fields = empty_trajectory(), empty_trajectory()
        with h5py.File(path, "r") as file:
            for offset in offsets:
                if offset < actual_len:
                    frame = start + offset
                    boxes_by_frame[(ep_idx, frame)] = self._frame_boxes(file, ep_idx, frame)
            calibration, extrinsic, height, width = self._head_calibration(file, ep_idx, start)

            def project(poses, tcp_offset):
                points = robotwin_endpose_to_tcp(poses, tcp_offset)
                homogeneous = np.column_stack((points, np.ones(len(points))))
                camera_points = homogeneous @ extrinsic.T
                depth = camera_points[:, 2]
                pixels = camera_points[:, :3] @ calibration.T
                projected = np.full((len(points), 2), np.nan, dtype=np.float32)
                in_front = np.isfinite(depth) & (depth > 1e-6)
                projected[in_front] = pixels[in_front, :2] / depth[in_front, None]
                projected /= np.array((width, height), dtype=np.float32)
                projected[(projected < 0).any(axis=1) | (projected > 1).any(axis=1)] = np.nan
                return projected

            def prompt_sequence(projected, noise_range, augment):
                return build_prompt_trajectory_sequence(
                    projected, offsets, self.traj_num_waypoints,
                    augment=augment,
                    keypoint_range=self.traj_keypoint_range,
                    noise_range=noise_range,
                    keypoint_probability=self.traj_keypoint_probability,
                    vertex_mode=self.traj_vertex_mode,
                    keypoint_length_range=self._traj_keypoint_length_range(),
                    noise_mode=self.traj_noise_mode,
                )

            for arm_index, arm in enumerate(("left", "right")):
                poses = self._arm_world_poses(file, arm, start, max(traj_actual_len, actual_len))
                projected = project(poses[:traj_actual_len], self._sample_traj_tcp_offset())
                fill(trajectory_fields, arm_index, projected,
                     *prompt_sequence(projected, self.traj_noise_range, self.spatial_condition_augment))
                clean_projected = project(poses[:actual_len], self.traj_tcp_offset_m)
                fill(clean_trajectory_fields, arm_index, clean_projected,
                     *prompt_sequence(clean_projected, (0.0, 0.0), False))

        jitter = self.spatial_condition_augment and (self.bbox_jitter_fraction > 0 or self.point_jitter_fraction > 0)
        fields = {
            **build_bbox_sequence(
                boxes_by_frame, ep_idx, start, offsets, self.max_boxes_per_view, self.multiview,
                bbox_jitter_fraction=self.bbox_jitter_fraction if jitter else 0.0,
                point_jitter_fraction=self.point_jitter_fraction if jitter else 0.0,
            ),
            **horizon,
            **{key: torch.from_numpy(value) for key, value in trajectory_fields.items()},
        }
        attach_clean_future_fields(
            fields,
            {key: torch.from_numpy(value) for key, value in clean_trajectory_fields.items()},
            tuple(clean_trajectory_fields),
        )
        if jitter:
            attach_clean_future_fields(
                fields,
                build_bbox_sequence(
                    boxes_by_frame, ep_idx, start, offsets, self.max_boxes_per_view, self.multiview,
                ),
                CLEAN_FUTURE_BBOX_KEYS,
            )
        return fields

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if not self.visual_prompt.require_input_prompt:
            return self._getitem_with_prompts(idx)
        # Stay inside this task and split, preserving the selected window's
        # own video/action/state pairing. Bound the scan to avoid recursion or
        # an infinite loop when a task has no usable input annotations.
        for offset in range(len(self)):
            try:
                sample = self._getitem_with_prompts((idx + offset) % len(self))
            except MissingInputVisualPrompt:
                continue
            sample["visual_prompt_skipped_windows"] = offset
            return sample
        raise ValueError(f"No windows with a visible input prompt in {self.data_root}")

    def _getitem_with_prompts(self, idx: int) -> dict[str, Any]:
        sample = self._base_sample(idx)
        ep_idx, start = self._window_index[idx]
        sample.update(self._spatial_fields(ep_idx, start))
        sample = pad_spatial_condition_sequences(sample, sample["video_mask"])
        sample = render_visual_prompts(sample, self.visual_prompt, multiview=self.multiview)
        # Future-frame annotations alone are not input-frame cues.
        has_bbox = (sample["visual_prompt_spatial"] == "bbox"
                    and bool(sample["bbox_valid_sequence"][0, 0].any()))
        has_traj = (sample["visual_prompt_traj"]
                    and bool(sample["traj_valid_sequence"][0].any()))
        sample["text_dropout_applied"] = False
        if self.split == "train" and self.text_dropout_probability > 0.0:
            if (has_bbox or has_traj) and random.random() < self.text_dropout_probability:
                if has_bbox and has_traj:
                    instruction = "Follow the trajectory and bounding box in the front view."
                elif has_traj:
                    instruction = "Follow the trajectory in the front view."
                else:
                    instruction = "Follow the bounding box in the front view."
                # Only RoboTwin-family prompts carry the instruction template.
                sample["prompt"] = (format_prompt_for_inference(instruction)
                                    if sample["prompt"].startswith(PROMPT_TEMPLATE_PREFIX) else instruction)
                sample["text_dropout_applied"] = True
        return sample


class RoboTwinBBoxDataset(SpatialPromptMixin, RoboTwinDataset):
    """Add frame-aligned active-object boxes and projected future EEF paths."""

    def __init__(
        self,
        *args,
        instructions_root: Optional[str] = None,
        require_instructions: bool = False,
        bbox_views: tuple[str, ...] = ("head_camera", "left_camera", "right_camera"),
        max_boxes_per_view: int = 4,
        traj_num_waypoints: int = 10,
        traj_tcp_offset_m: Sequence[float] = ROBOTWIN_TCP_OFFSET_M,
        traj_tcp_augmentation: Optional[Any] = None,
        traj_horizon_chunks: float | Sequence[float] = (2, 3),
        spatial_condition_augment: bool = False,
        bbox_jitter_fraction: float = 0.05,
        point_jitter_fraction: float = 0.05,
        traj_keypoint_range: Sequence[int] = (3, 5),
        traj_keypoint_probability: float = 0.5,
        traj_noise_range: Sequence[float] = (0.01, 0.02),
        traj_noise_mode: str = "smooth",
        traj_vertex_mode: str = "arc_length",
        traj_keypoints_follow_horizon: bool = False,
        visual_prompt: Optional[Any] = None,
        text_dropout_probability: float = 0.3,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if self.multiview and self.camera_layout[0] != "head_camera":
            raise ValueError("RoboTwin trajectory prompt requires head_camera in canvas slot 0")
        if not self.multiview and self.target_camera != "head_camera":
            raise ValueError("RoboTwin trajectory prompt requires head_camera in single-view mode")
        self._init_spatial_prompts(
            bbox_views=bbox_views,
            max_boxes_per_view=max_boxes_per_view,
            traj_num_waypoints=traj_num_waypoints,
            traj_tcp_offset_m=traj_tcp_offset_m,
            traj_tcp_augmentation=traj_tcp_augmentation,
            traj_horizon_chunks=traj_horizon_chunks,
            spatial_condition_augment=spatial_condition_augment,
            bbox_jitter_fraction=bbox_jitter_fraction,
            point_jitter_fraction=point_jitter_fraction,
            traj_keypoint_range=traj_keypoint_range,
            traj_keypoint_probability=traj_keypoint_probability,
            traj_noise_range=traj_noise_range,
            traj_noise_mode=traj_noise_mode,
            traj_vertex_mode=traj_vertex_mode,
            traj_keypoints_follow_horizon=traj_keypoints_follow_horizon,
            visual_prompt=visual_prompt,
            text_dropout_probability=text_dropout_probability,
        )

        if instructions_root:
            task = os.path.basename(os.path.dirname(os.path.dirname(self.data_root)))
            locations = (
                os.path.join(instructions_root, task, self.variant, "instructions"),
                os.path.join(instructions_root, task, "instructions"),
                os.path.join(instructions_root, task, "demo_clean", "instructions"),
                os.path.join(instructions_root, task, "aloha-agilex_clean_50", "instructions"),
            )
            for directory in locations:
                if os.path.isdir(directory):
                    for name in os.listdir(directory):
                        if name.startswith("episode") and name.endswith(".json"):
                            with open(os.path.join(directory, name), encoding="utf-8") as stream:
                                self._instructions[name] = json.load(stream)
                    if self._instructions:
                        break
        if require_instructions:
            missing = [
                os.path.basename(path).replace(".hdf5", ".json")
                for path in self._episode_files
                if os.path.basename(path).replace(".hdf5", ".json") not in self._instructions
            ]
            if missing:
                raise FileNotFoundError(
                    f"Missing {len(missing)} instruction files for {self.data_root}; "
                    f"first missing file: {missing[0]}. Check instructions_root={instructions_root!r}."
                )

    def _base_sample(self, idx: int) -> dict[str, Any]:
        return RoboTwinDataset.__getitem__(self, idx)

    def _arm_world_poses(self, file, arm: str, start: int, length: int) -> np.ndarray:
        return file[f"endpose/{arm}_endpose"][start : start + length]

    def _frame_boxes(self, file, ep_idx: int, frame: int):
        actor_names = {}
        if "segmentation_metadata/actor_ids" in file and "segmentation_metadata/actor_names" in file:
            ids = file["segmentation_metadata/actor_ids"][:]
            names = file["segmentation_metadata/actor_names"][:]
            actor_names = {int(i): n.decode("utf-8") if isinstance(n, bytes) else str(n)
                           for i, n in zip(ids, names)}
        active_ids = file.get("segmentation_metadata/active_object_actor_ids")
        frame_actor_ids = np.asarray(active_ids[frame]).reshape(-1) if active_ids is not None else []
        views = [[], [], []]
        for view_index, camera in enumerate(self.cameras):
            if camera not in self.bbox_views:
                continue
            observation = file.get(f"observation/{camera}")
            if observation is None or "active_object_bbox" not in observation:
                continue
            raw_boxes = np.asarray(observation["active_object_bbox"][frame], dtype=np.float32).reshape(-1, 4)
            height, width = observation["active_object_mask"].shape[1:3]
            for box_index, box in enumerate(raw_boxes[:self.max_boxes_per_view]):
                if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
                    continue
                normalized = box / np.array((width, height, width, height), dtype=np.float32)
                actor_id = int(frame_actor_ids[box_index]) if box_index < len(frame_actor_ids) else -1
                views[view_index].append(GroundingBox(
                    phrase=actor_names.get(actor_id, "active object"),
                    xyxy=tuple(float(value) for value in normalized),
                    confidence=1.0,
                    track_id=actor_id,
                ))
        return tuple(tuple(view) for view in views)

    def _head_calibration(self, file, ep_idx: int, start: int):
        camera = file["observation/head_camera"]
        height, width = camera["active_object_mask"].shape[1:3]
        return (camera["intrinsic_cv"][start].astype(np.float64),
                camera["extrinsic_cv"][start].astype(np.float64), height, width)


class MultiTaskRoboTwinBBoxDataset(MultiTaskRoboTwinDataset):
    """All available RoboTwin ``demo_clean`` tasks with spatial prompts."""

    _TASK_DATASET_CLASS = RoboTwinBBoxDataset

    @classmethod
    def from_config(cls, config, split: str = "train"):
        def get(key, default=None):
            value = config.get(key, default)
            return default if value is None else value

        return cls(
            dataset_dir=get("dataset_dir"),
            embodiment="",
            variant="demo_clean",
            tasks=get("tasks"),
            normalization_stats_path=get("normalization_stats_path"),
            action_mode=get("action_mode", "eef"),
            action_frame=get("action_frame", "canonical"),
            normalize_mode=config.get("normalize_mode", "min-max"),
            num_frames=int(get("num_frames", 33)),
            height=int(get("height", 384)),
            width=int(get("width", 320)),
            split=split,
            target_camera=get("target_camera", "head_camera"),
            window_stride=int(get("window_stride", 1)),
            video_stride=int(get("video_stride", 4)),
            multiview=bool(get("multiview", True)),
            camera_layout=list(get("camera_layout", ["head_camera", "left_camera", "right_camera"])),
            unify_action=bool(get("unify_action", True)),
            unify_action_map=get("unify_action_map", ["0-9", "34-43"]),
            unify_state_map=get("unify_state_map"),
            color_jitter=get("color_jitter"),
            val_fraction=float(get("val_fraction", 0.0)),
            split_seed=int(get("split_seed", 42)),
            instructions_root=get("instructions_root"),
            require_instructions=bool(get("require_instructions", False)),
            bbox_views=tuple(get("bbox_views", ["head_camera", "left_camera", "right_camera"])),
            max_boxes_per_view=int(get("max_boxes_per_view", 4)),
            traj_num_waypoints=int(get("traj_num_waypoints", 10)),
            traj_tcp_offset_m=get("traj_tcp_offset_m", ROBOTWIN_TCP_OFFSET_M),
            traj_tcp_augmentation=get("traj_tcp_augmentation"),
            traj_horizon_chunks=get("traj_horizon_chunks", (2, 3)),
            spatial_condition_augment=bool(get("spatial_condition_augment", True)),
            bbox_jitter_fraction=float(get("bbox_jitter_fraction", 0.05)),
            point_jitter_fraction=float(get("point_jitter_fraction", 0.05)),
            traj_keypoint_range=get("traj_keypoint_range", (3, 5)),
            traj_keypoint_probability=float(get("traj_keypoint_probability", 0.5)),
            traj_noise_range=get("traj_noise_range", (0.01, 0.02)),
            traj_noise_mode=get("traj_noise_mode", "smooth"),
            traj_vertex_mode=get("traj_vertex_mode", "arc_length"),
            traj_keypoints_follow_horizon=bool(get("traj_keypoints_follow_horizon", False)),
            visual_prompt=get("visual_prompt"),
            text_dropout_probability=float(get("text_dropout_probability", 0.3)),
            gripper_phase_sampling=get("gripper_phase_sampling"),
        )
