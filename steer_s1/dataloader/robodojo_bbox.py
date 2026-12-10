"""RoboDojo sim episodes with SAM3 active-object boxes and projected TCP trajectory prompts."""

from __future__ import annotations

import dataclasses
import json
import random
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import h5py
import numpy as np

from steer_s1.dataloader.interndata_a1_det import GroundingBox
from steer_s1.dataloader.robodojo import (
    _GRIPPER_KEYS,
    ROBODOJO_SIM_VARIANT,
    MultiTaskRoboDojoDataset,
    RoboDojoDataset,
    _config_get,
    _sanitize_gripper,
)
from steer_s1.dataloader.robotwin_bbox import SpatialPromptMixin, robotwin_endpose_to_tcp
from steer_s1.dataloader.utils.gripper_phase_sampling import detect_gripper_core, window_density
# link6 -> fingertip TCP, the same local offset used by the canonical action.
ROBODOJO_TCP_OFFSET_M = (0.145, 0.0, 0.0)
ROBODOJO_BBOX_CAMERA = "cam_head"
# RoboDojo extrinsic_matrix is camera->world in the OpenGL camera convention.
_GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])
_ANNOTATION_CACHE_SIZE = 64
# Must exceed every subtask index so place-target tracks never merge with active-object tracks.
_PLACE_TARGET_TRACK_OFFSET = 1000


class RoboDojoBBoxDataset(SpatialPromptMixin, RoboDojoDataset):
    """One RoboDojo task plus ``<bbox_root>/<task>/<embodiment>/annotations`` boxes."""

    def __init__(
        self,
        *args,
        bbox_root: Optional[str] = None,
        bbox_views: Sequence[str] = (ROBODOJO_BBOX_CAMERA,),
        max_boxes_per_view: int = 5,
        traj_num_waypoints: int = 10,
        traj_tcp_offset_m: Sequence[float] = ROBODOJO_TCP_OFFSET_M,
        traj_tcp_augmentation: Optional[Any] = None,
        traj_horizon_chunks: float | Sequence[float] = (2, 3),
        traj_low_motion: Optional[Any] = None,
        spatial_condition_augment: bool = False,
        bbox_jitter_fraction: float = 0.05,
        point_jitter_fraction: float = 0.05,
        traj_keypoint_range: Sequence[int] = (3, 5),
        traj_keypoint_probability: float = 0.5,
        traj_noise_range: Sequence[float] = (0.01, 0.02),
        traj_vertex_mode: str = "arc_length",
        traj_keypoints_follow_horizon: bool = False,
        visual_prompt: Optional[Any] = None,
        text_dropout_probability: float = 0.3,
        gripper_phase_sampling: Optional[Any] = None,
        visual_prompt_disabled_tasks: Sequence[str] = (),
        bbox_trajectory_joint_probability_by_task: Optional[Mapping[str, Any]] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        phase = gripper_phase_sampling or {}
        self._gripper_phase: Optional[dict] = None
        if bool(phase.get("enabled", False)) and self.split == "train":
            self._gripper_phase = dict(
                mixture=float(phase.get("mixture", 0.3)),
                max_density_ratio=float(phase.get("max_density_ratio", 3.0)),
            )
        self._gripper_phase_cdfs: dict[int, np.ndarray] = {}
        if self.variant != ROBODOJO_SIM_VARIANT:
            raise ValueError("RoboDojo bbox prompts require the sim variant (world-frame poses and camera extrinsics)")
        if self.multiview and self.camera_layout[0] != ROBODOJO_BBOX_CAMERA:
            raise ValueError("RoboDojo trajectory prompt requires cam_head in canvas slot 0")
        if not self.multiview and self.target_camera != ROBODOJO_BBOX_CAMERA:
            raise ValueError("RoboDojo trajectory prompt requires cam_head in single-view mode")
        unsupported = set(bbox_views) - {ROBODOJO_BBOX_CAMERA}
        if unsupported:
            raise ValueError(f"RoboDojo SAM3 boxes exist only for cam_head, got bbox_views={sorted(unsupported)}")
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
            traj_vertex_mode=traj_vertex_mode,
            traj_keypoints_follow_horizon=traj_keypoints_follow_horizon,
            visual_prompt=visual_prompt,
            text_dropout_probability=text_dropout_probability,
        )
        if self.task_name in set(visual_prompt_disabled_tasks):
            # Text-only task: nothing is drawn, so no guidance sentence is appended either.
            self.visual_prompt = dataclasses.replace(
                self.visual_prompt,
                spatial_weights=(1.0, 0.0, 0.0),
                trajectory_probability=0.0,
                bbox_trajectory_joint_probability=None,
                require_input_prompt=False,
            )
        joint_by_task = {
            str(name): float(value)
            for name, value in dict(bbox_trajectory_joint_probability_by_task or {}).items()
        }
        if self.task_name in joint_by_task:
            if self.task_name in set(visual_prompt_disabled_tasks):
                raise ValueError(
                    f"{self.task_name}: cannot set bbox_trajectory_joint_probability_by_task "
                    "on a visual_prompt_disabled_tasks entry"
                )
            joint = joint_by_task[self.task_name]
            if not 0.0 <= joint <= 1.0:
                raise ValueError(
                    f"bbox_trajectory_joint_probability_by_task[{self.task_name}] "
                    f"must lie in [0,1], got {joint}"
                )
            # Match build_visual_prompt_config: one draw gives bbox+traj together.
            self.visual_prompt = dataclasses.replace(
                self.visual_prompt,
                bbox_trajectory_joint_probability=joint,
                spatial_weights=(1.0 - joint, joint, 0.0),
                trajectory_probability=joint,
            )
        low_motion = traj_low_motion or {}
        self.traj_low_motion_enabled = bool(low_motion.get("enabled", False))
        self.traj_low_motion_max_path_m = float(low_motion.get("max_path_length_m", 0.02))
        self.traj_low_motion_max_displacement_m = float(low_motion.get("max_displacement_m", 0.01))
        for name, value in (
            ("max_path_length_m", self.traj_low_motion_max_path_m),
            ("max_displacement_m", self.traj_low_motion_max_displacement_m),
        ):
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"traj_low_motion.{name} must be finite and nonnegative")
        self.views = self.camera_layout if self.multiview else (self.target_camera,)

        root = Path(bbox_root) if bbox_root else Path(self.dataset_root) / "sam3_dojo"
        self.annotation_dir = root / self.task_name / self.embodiment / "annotations"
        if not self.annotation_dir.is_dir():
            raise FileNotFoundError(f"RoboDojo bbox annotations do not exist: {self.annotation_dir}")
        available = {path.name for path in self.annotation_dir.glob("episode_*.json")}
        missing = [Path(path).with_suffix(".json").name for path in self._episode_files
                   if Path(path).with_suffix(".json").name not in available]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} RoboDojo bbox annotations in {self.annotation_dir}; first: {missing[0]}"
            )
        self._annotation_cache: OrderedDict[int, dict[str, Any]] = OrderedDict()

    def _base_sample(self, idx: int) -> dict[str, Any]:
        return RoboDojoDataset.__getitem__(self, idx)

    def _trajectory_horizon(self, ep_idx: int, start: int) -> dict[str, Any]:
        horizon = super()._trajectory_horizon(ep_idx, start)
        horizon["traj_sampled_horizon_chunks"] = horizon["traj_horizon_chunks"]
        horizon["traj_low_motion_applied"] = False
        horizon["traj_low_motion_idle"] = False
        if not self.traj_low_motion_enabled:
            return horizon
        length = min(self.num_frames, self._episode_lengths[ep_idx] - start)
        paths, displacements = [], []
        with h5py.File(self._episode_files[ep_idx], "r") as file:
            for arm in ("left", "right"):
                # Match the action TCP before normalization and prompt augmentation.
                points = robotwin_endpose_to_tcp(
                    self._arm_world_poses(file, arm, start, length), self.traj_tcp_offset_m
                )
                if len(points) < 2 or not np.isfinite(points).all():
                    # Missing observations are not evidence of a stationary arm.
                    return horizon
                paths.append(float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()))
                displacements.append(float(np.linalg.norm(points - points[:1], axis=1).max()))
        horizon["traj_tcp_path_length_m"] = paths
        horizon["traj_tcp_max_displacement_m"] = displacements
        low_motion = (
            max(paths) <= self.traj_low_motion_max_path_m
            and max(displacements) <= self.traj_low_motion_max_displacement_m
        )
        horizon["traj_low_motion_idle"] = low_motion
        if low_motion and horizon["traj_horizon_chunks"] > 1.0:
            horizon.update(
                traj_horizon_chunks=1.0,
                traj_horizon_length=length,
                traj_horizon_end_frame=start + length - 1,
                traj_low_motion_applied=True,
            )
        return horizon

    def _read_gripper_track(self, ep_idx: int) -> np.ndarray:
        with h5py.File(self._episode_files[ep_idx], "r") as file:
            return np.stack([
                _sanitize_gripper(file[key][()], source=key, variant=self.variant).ravel()
                for key in _GRIPPER_KEYS
            ], axis=-1)

    def resample_window(self, idx: int, u: float) -> int:
        """Redraw ``idx`` within its episode by gripper-event density; episode mass is unchanged."""
        if self._gripper_phase is None:
            return idx
        ep_idx, start = self._window_index[idx]
        ep_len = self._episode_lengths[ep_idx]
        if ep_idx not in self._gripper_phase_cdfs:
            core = detect_gripper_core(self._read_gripper_track(ep_idx)[:ep_len])
            starts = np.arange(0, ep_len - 1, self.window_stride)
            density = window_density(core, starts, self.num_action_steps, **self._gripper_phase)
            self._gripper_phase_cdfs[ep_idx] = np.cumsum(density)
        cdf = self._gripper_phase_cdfs[ep_idx]
        first = idx - start // self.window_stride
        return first + min(int(np.searchsorted(cdf, u * cdf[-1], side="right")), len(cdf) - 1)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self._gripper_phase is not None:
            # Worker RNG streams are shared across ranks; mixing in idx decorrelates them.
            idx = self.resample_window(idx, np.random.default_rng([random.getrandbits(32), int(idx)]).random())
        return super().__getitem__(idx)

    def _annotation(self, ep_idx: int) -> dict[str, Any]:
        cached = self._annotation_cache.get(ep_idx)
        if cached is not None:
            self._annotation_cache.move_to_end(ep_idx)
            return cached
        path = self.annotation_dir / Path(self._episode_files[ep_idx]).with_suffix(".json").name
        with open(path, encoding="utf-8") as stream:
            raw = json.load(stream)
        if raw.get("camera_name") != ROBODOJO_BBOX_CAMERA or raw.get("bbox_format") != "xyxy_exclusive":
            raise ValueError(f"{path}: expected cam_head xyxy_exclusive boxes")
        num_frames = self._episode_lengths[ep_idx]
        active_boxes = np.asarray(raw["active_object_bbox"], dtype=np.float32).reshape(-1, 4)
        if len(active_boxes) != num_frames:
            raise ValueError(f"{path}: {len(active_boxes)} boxes for an episode of {num_frames} frames")
        frame_valid = np.asarray(raw["bbox_valid"], dtype=bool)
        height, width = (int(value) for value in raw["image_shape"])
        subtasks = raw.get("subtasks", [])
        objects = raw.get("objects") or []
        if objects:
            # Bimanual annotations: one box per object whose subtask span covers the frame.
            boxes = np.stack([np.asarray(obj["resolved_bbox"], np.float32).reshape(-1, 4) for obj in objects], axis=1)
            if len(boxes) != num_frames:
                raise ValueError(f"{path}: object boxes do not match the episode length {num_frames}")
            valid = np.stack([np.asarray(obj["resolved_bbox_valid"], bool) for obj in objects], axis=1)
            in_span = np.zeros_like(valid)
            object_index = {str(obj["object_id"]): index for index, obj in enumerate(objects)}
            for subtask in subtasks:
                index = object_index.get(str(subtask.get("object_id")))
                if index is not None:
                    in_span[int(subtask["start_frame"]) : int(subtask["end_frame"]) + 1, index] = True
            valid &= in_span & frame_valid[:, None]
            track_ids = np.broadcast_to(np.arange(len(objects), dtype=np.int64), valid.shape)
            phrases = {index: str(obj["object_id"]).replace("_", " ") for index, obj in enumerate(objects)}
        else:
            boxes = active_boxes[:, None]
            valid = frame_valid[:, None]
            track_ids = np.asarray(raw["active_subtask_index"], dtype=np.int64)[:, None]
            phrases = {
                int(subtask["index"]): str(subtask.get("object_id") or "active object").replace("_", " ")
                for subtask in subtasks
            }
            if "place_target_bbox" in raw:
                invalid = raw.get("invalid_bbox", [-1, -1, -1, -1])
                place_boxes = np.asarray(
                    [invalid if box is None else box for box in raw["place_target_bbox"]], np.float32
                ).reshape(-1, 4)
                place_valid = np.asarray(raw["place_target_bbox_valid"], dtype=bool)
                if len(place_boxes) != num_frames or len(place_valid) != num_frames:
                    raise ValueError(f"{path}: place-target boxes do not match the episode length {num_frames}")
                boxes = np.concatenate([boxes, place_boxes[:, None]], axis=1)
                valid = np.concatenate([valid, place_valid[:, None]], axis=1)
                track_ids = np.concatenate([track_ids, track_ids + _PLACE_TARGET_TRACK_OFFSET], axis=1)
                for subtask in subtasks:
                    target = subtask.get("place_target") or {}
                    phrases[_PLACE_TARGET_TRACK_OFFSET + int(subtask["index"])] = str(
                        target.get("target_ref") or target.get("kind") or "place target"
                    ).replace("_", " ")
        cached = {
            "boxes": boxes,
            "valid": valid,
            "track_ids": track_ids,
            "phrases": phrases,
            "height": height,
            "width": width,
        }
        self._annotation_cache[ep_idx] = cached
        if len(self._annotation_cache) > _ANNOTATION_CACHE_SIZE:
            self._annotation_cache.popitem(last=False)
        return cached

    def _frame_boxes(self, file, ep_idx: int, frame: int):
        annotation = self._annotation(ep_idx)
        views = [[] for _ in self.views]
        if ROBODOJO_BBOX_CAMERA not in self.bbox_views:
            return tuple(tuple(view) for view in views)
        width, height = annotation["width"], annotation["height"]
        scale = np.array((width, height, width, height), np.float32)
        view = views[self.views.index(ROBODOJO_BBOX_CAMERA)]
        for box, valid, track_id in zip(
            annotation["boxes"][frame], annotation["valid"][frame], annotation["track_ids"][frame]
        ):
            if len(view) >= self.max_boxes_per_view:
                break
            if valid and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height:
                view.append(GroundingBox(
                    phrase=annotation["phrases"].get(int(track_id), "active object"),
                    xyxy=tuple(float(value) for value in box / scale),
                    confidence=1.0,
                    track_id=int(track_id),
                ))
        return tuple(tuple(view) for view in views)

    def _head_calibration(self, file, ep_idx: int, start: int):
        camera = file[f"vision/{ROBODOJO_BBOX_CAMERA}"]
        height, width = (int(value) for value in camera["shape"][:2])
        world_to_camera = _GL_TO_CV @ np.linalg.inv(camera["extrinsic_matrix"][start].astype(np.float64))
        return camera["intrinsic_matrix"][...].astype(np.float64), world_to_camera[:3], height, width

    def _arm_world_poses(self, file, arm: str, start: int, length: int) -> np.ndarray:
        return file[f"state/{arm}_ee_poses"][start : start + length]


class MultiTaskRoboDojoBBoxDataset(MultiTaskRoboDojoDataset):
    """All RoboDojo sim tasks with SAM3 box and TCP trajectory prompts."""

    _TASK_DATASET_CLASS = RoboDojoBBoxDataset

    def __init__(
        self,
        *args,
        visual_prompt_disabled_tasks: Sequence[str] = (),
        bbox_trajectory_joint_probability_by_task: Optional[Mapping[str, Any]] = None,
        **kwargs,
    ):
        disabled = tuple(str(task) for task in visual_prompt_disabled_tasks)
        joint_by_task = {
            str(name): float(value)
            for name, value in dict(bbox_trajectory_joint_probability_by_task or {}).items()
        }
        super().__init__(
            *args,
            visual_prompt_disabled_tasks=disabled,
            bbox_trajectory_joint_probability_by_task=joint_by_task,
            **kwargs,
        )
        unknown = sorted(set(disabled) - set(self.tasks))
        if unknown:
            raise ValueError(f"visual_prompt_disabled_tasks names unknown RoboDojo tasks: {unknown}")
        unknown_joint = sorted(set(joint_by_task) - set(self.tasks))
        if unknown_joint:
            raise ValueError(
                f"bbox_trajectory_joint_probability_by_task names unknown RoboDojo tasks: {unknown_joint}"
            )
        self.visual_prompt_disabled_tasks = disabled
        self.bbox_trajectory_joint_probability_by_task = joint_by_task

    @classmethod
    def _config_kwargs(cls, config) -> dict[str, Any]:
        def get(key, default=None):
            value = _config_get(config, key, default)
            return default if value is None else value

        return {
            **super()._config_kwargs(config),
            "bbox_root": get("bbox_root"),
            "bbox_views": tuple(get("bbox_views", [ROBODOJO_BBOX_CAMERA])),
            "max_boxes_per_view": int(get("max_boxes_per_view", 5)),
            "traj_num_waypoints": int(get("traj_num_waypoints", 10)),
            "traj_tcp_offset_m": get("traj_tcp_offset_m", ROBODOJO_TCP_OFFSET_M),
            "traj_tcp_augmentation": get("traj_tcp_augmentation"),
            "traj_horizon_chunks": get("traj_horizon_chunks", (2, 3)),
            "traj_low_motion": get("traj_low_motion"),
            "spatial_condition_augment": bool(get("spatial_condition_augment", True)),
            "bbox_jitter_fraction": float(get("bbox_jitter_fraction", 0.05)),
            "point_jitter_fraction": float(get("point_jitter_fraction", 0.05)),
            "traj_keypoint_range": get("traj_keypoint_range", (3, 5)),
            "traj_keypoint_probability": float(get("traj_keypoint_probability", 0.5)),
            "traj_noise_range": get("traj_noise_range", (0.01, 0.02)),
            "traj_vertex_mode": get("traj_vertex_mode", "arc_length"),
            "traj_keypoints_follow_horizon": bool(get("traj_keypoints_follow_horizon", False)),
            "visual_prompt": get("visual_prompt"),
            "text_dropout_probability": float(get("text_dropout_probability", 0.3)),
            "gripper_phase_sampling": get("gripper_phase_sampling"),
            "visual_prompt_disabled_tasks": tuple(get("visual_prompt_disabled_tasks", ())),
            "bbox_trajectory_joint_probability_by_task": dict(
                get("bbox_trajectory_joint_probability_by_task", {}) or {}
            ),
        }


__all__ = [
    "MultiTaskRoboDojoBBoxDataset",
    "ROBODOJO_TCP_OFFSET_M",
    "RoboDojoBBoxDataset",
]
