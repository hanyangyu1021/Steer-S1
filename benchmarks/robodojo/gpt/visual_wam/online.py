"""XPolicyLab-facing RoboDojo policy: GPT visual planning -> steerable WAM."""

from __future__ import annotations

import base64
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.robodojo.prompt_template import format_prompt_for_inference
from ..backend import resolve_backend
from ..codex_backend import EFFORT, MODEL
from ..visual.planner import LLMBudgetExceeded
from benchmarks.utils import (
    WSPolicyClient,
    eef20d_to_robodojo_link6_16d,
    encode_numpy_b64,
    robodojo_link6_to_eef20d,
)

from ..visual import create_robodojo_visual_controller
from ..task_recipe import build_task_recipe, detailed_instruction

def _control_step(obs, fallback):
    """Use the simulator step when intermediate renders were skipped."""
    raw = obs.get("control_step") if isinstance(obs, Mapping) else None
    if raw is None:
        return fallback
    step = int(raw)
    if step < 0:
        raise ValueError("control_step must be nonnegative")
    return step


_EEF20_DIM = 20
_CAMERA_TO_PAYLOAD = {
    "cam_head": "head_camera",
    "cam_left_wrist": "left_wrist_camera",
    "cam_right_wrist": "right_wrist_camera",
}
_STATE_KEYS = (
    "left_ee_pose",
    "left_ee_joint_state",
    "right_ee_pose",
    "right_ee_joint_state",
)
_GIVE_UP_REPROMPT = (
    "You returned give_up. The robot will not move, and give_up is not accepted. "
    "Look at this same image again. Check carefully whether the task success "
    "conditions are already satisfied. If they are visibly satisfied, return complete. "
    "If anything is unfinished, misplaced, unstable, or still needs adjustment, "
    "return guide for that adjustment. Do not return give_up."
)


def _trajectory_prefix(points: list[list[float]] | None, fraction: float):
    if points is None or fraction >= 1.0:
        return points
    values = np.asarray(points, dtype=np.float64)
    lengths = np.linalg.norm(np.diff(values, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total = float(cumulative[-1])
    if total <= 0.0:
        return [values[0].tolist(), values[-1].tolist()]
    cutoff = total * fraction
    segment = min(
        int(np.searchsorted(cumulative, cutoff, side="right") - 1),
        len(values) - 2,
    )
    ratio = (
        0.0 if lengths[segment] <= 0.0 else (cutoff - cumulative[segment]) / lengths[segment]
    )
    endpoint = values[segment] + ratio * (values[segment + 1] - values[segment])
    prefix = [*values[: segment + 1].tolist(), endpoint.tolist()]
    return prefix if len(prefix) >= 2 else [values[0].tolist(), endpoint.tolist()]


def _decode_instruction(value: Any, fallback: str) -> str:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if isinstance(value, np.ndarray):
        value = value.item() if value.shape == () else (
            value.reshape(-1)[0] if value.size else None
        )
    if isinstance(value, (bytes, np.bytes_)):
        value = bytes(value).decode("utf-8")
    if value is None:
        return fallback
    text = str(value).strip()
    return text if text else fallback


def _to_rgb_uint8(value: Any, ctx: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 3 or array.shape[2] < 3 or 0 in array.shape:
        raise ValueError(f"{ctx}: expected HxWx3 RGB, got {array.shape}")
    array = array[:, :, :3]
    if np.issubdtype(array.dtype, np.floating):
        scale = 255.0 if float(np.nanmax(array)) <= 1.5 else 1.0
        array = np.clip(array * scale, 0, 255).astype(np.uint8)
    elif array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def _native_action(link6: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "left_ee_pose": link6[:7].astype(np.float32),
        "left_ee_joint_state": link6[7:8].astype(np.float32),
        "right_ee_pose": link6[8:15].astype(np.float32),
        "right_ee_joint_state": link6[15:16].astype(np.float32),
    }


def _tcp_poses(state: np.ndarray) -> np.ndarray:
    # Each EEF10 arm has XYZ, rotation6D, then the gripper opening.
    return state.reshape(2, 10)[:, :9].copy()


def _gripper_positions(state: np.ndarray) -> np.ndarray:
    # Observation channels, not the gripper commands returned by WAM.
    return state.reshape(2, 10)[:, 9].copy()


def _gripper_summary(samples: np.ndarray) -> dict[str, Any]:
    """Summarize observed aperture changes, never grasp or release success.

    A reversal needs 0.1 of the full opening range to suppress sensor noise.
    Partial closing onto an object still counts; no fully-closed threshold is
    used. Keep the first four direction changes and count all of them.
    """
    result = {}
    for i, arm in enumerate(("left", "right")):
        values = np.clip(samples[:, i], 0.0, 1.0)
        low = high = float(values[0])
        direction = 0
        events = []
        count = 0
        for value in values[1:]:
            previous = direction
            if direction == 0:
                low, high = min(low, value), max(high, value)
                if value - low >= 0.1 - 1e-6:
                    direction, high = 1, value
                elif high - value >= 0.1 - 1e-6:
                    direction, low = -1, value
            elif direction == 1:
                high = max(high, value)
                if high - value >= 0.1 - 1e-6:
                    direction, low = -1, value
            else:
                low = min(low, value)
                if value - low >= 0.1 - 1e-6:
                    direction, high = 1, value
            if direction != previous:
                count += 1
                if len(events) < 4:
                    events.append("opening" if direction == 1 else "closing")
        result[arm] = {
            "start": round(float(values[0]), 2),
            "end": round(float(values[-1]), 2),
            "range": [round(float(values.min()), 2), round(float(values.max()), 2)],
            "events": events,
            "event_count": count,
        }
    return result


def _evidence_offsets(samples: np.ndarray) -> list[int]:
    displacement = samples[1:, :, :3] - samples[0, :, :3]
    height = displacement[:, :, 2].min(axis=1)
    farthest = int(np.linalg.norm(displacement, axis=2).max(axis=1).argmax()) + 1
    offsets = {farthest}
    if height.min() < 0:
        offsets.add(int(height.argmin()) + 1)
    return sorted(offsets)


@dataclass
class _PendingExecution:
    env_idx: int
    chunk: dict[str, Any]
    start_poses: np.ndarray
    start_grippers: np.ndarray
    observations: list[np.ndarray] = field(default_factory=list)
    gripper_observations: list[np.ndarray] = field(default_factory=list)
    evidence_images: dict[int, np.ndarray] = field(default_factory=dict)
    farthest_offset: int = 0
    lowest_offset: int = 0
    max_distance: float = -1.0
    min_height: float = 0.0

    def observe(self, poses: np.ndarray, rgb: np.ndarray, grippers: np.ndarray) -> None:
        self.observations.append(poses)
        self.gripper_observations.append(grippers)
        offset = len(self.observations)
        delta = poses[:, :3] - self.start_poses[:, :3]
        distance = float(np.linalg.norm(delta, axis=1).max())
        height = float(delta[:, 2].min())
        if distance > self.max_distance:
            self.max_distance, self.farthest_offset = distance, offset
        if height < self.min_height:
            self.min_height, self.lowest_offset = height, offset
        keep = {self.farthest_offset, self.lowest_offset} - {0}
        if offset in keep:
            self.evidence_images[offset] = rgb.copy()
        for old in list(self.evidence_images):
            if old not in keep:
                del self.evidence_images[old]


def _motion_summary(samples: np.ndarray) -> dict[str, Any]:
    """Fixed-size observations, never a claim of contact or task completion."""
    delta = (samples[:, :, :3] - samples[0, :, :3]) * 100.0
    result = {}
    for i, arm in enumerate(("left", "right")):
        distance = np.linalg.norm(delta[:, i], axis=1)
        z = delta[:, i, 2]
        result[arm] = {
            "max_cm": round(float(distance.max()), 1),
            "net_cm": round(float(distance[-1]), 1),
            "z_end_cm": round(float(z[-1]), 1),
            "down_cm": round(float(-z.min()), 1),
            "rise_after_low_cm": round(float((z - np.minimum.accumulate(z)).max()), 1),
        }
    return result


class RoboDojoGPTVisualWAMPolicy:
    """Speak XPolicyLab's ModelTemplate surface; call GPT + a sync WAM server."""

    def __init__(
        self,
        planner,
        wam,
        *,
        chunk_size: int = 32,
        trajectory_fraction: float = 1.0,
        max_give_ups: int = 3,
        default_instruction: str = "follow the instruction",
        default_task: str = "robodojo",
    ) -> None:
        if int(chunk_size) <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0.0 < float(trajectory_fraction) <= 1.0:
            raise ValueError("trajectory_fraction must lie in (0, 1]")
        if int(max_give_ups) <= 0:
            raise ValueError("max_give_ups must be positive")
        self.planner = planner
        self.wam = wam
        self.chunk_size = int(chunk_size)
        self.trajectory_fraction = float(trajectory_fraction)
        self.max_give_ups = int(max_give_ups)
        self.default_instruction = default_instruction
        self.default_task = default_task
        self._batch: dict[int, dict[str, Any]] = {}
        self._order: list[int] = []
        self._task_name = default_task
        self._stopped = False
        self._ready = False
        self._episode_has_observation = False
        self._history_enabled = False
        self._observation_step = 0
        self._history_env_idx = None
        self._pending_execution: _PendingExecution | None = None
        self._last_motion_intent = None

    @property
    def episode_summary(self):
        return self.planner.episode_summary

    def prepare_case(self, case_meta: Mapping[str, Any] | None = None) -> None:
        meta = dict(case_meta or {})
        task = meta.get("task_name") or meta.get("task") or meta.get("bench_task")
        if task:
            self._task_name = str(task)

    def reset(self) -> None:
        self._finish_execution()
        self._last_motion_intent = None
        capabilities = self.wam.ping()
        self._history_enabled = bool(capabilities.get("history_enabled", False))
        if self._history_enabled and not callable(getattr(self.wam, "observe", None)):
            raise RuntimeError("History-enabled WAM requires an observe-capable client")
        if capabilities.get("representation") != "eef":
            raise RuntimeError("RoboDojo GPT-WAM requires an EEF checkpoint")
        if capabilities.get("visual_prompt_version") != 2:
            raise RuntimeError("WAM server lacks visual_prompt v2")
        if (getattr(self.planner, "vlm_image_layout", "separate") == "tshape"
                and "vlm_tshape" not in capabilities.get("visual_prompt_coordinate_frames", [])):
            raise RuntimeError("WAM server lacks full T-shape coordinates; restart it with the updated harness")
        if capabilities.get("inference_mode") != "sync":
            raise RuntimeError("RoboDojo GPT-WAM requires WAM --inference-mode sync")
        if self.wam.reset().get("type") != "reset_ack":
            raise RuntimeError("WAM server did not acknowledge episode reset")
        # Connection setup and the first simulator episode can both reset us.
        # Until an observation arrives, keep the same planner episode number.
        if not self._ready or self._episode_has_observation:
            self.planner.reset()
        self.planner.episode_summary["wam_trajectory_fraction"] = (
            self.trajectory_fraction
        )
        self._batch = {}
        self._order = []
        self._stopped = False
        self._ready = True
        self._episode_has_observation = False
        self._observation_step = 0
        self._history_env_idx = None

    def close(self) -> None:
        try:
            self._finish_execution()
        finally:
            self.wam.close()
            close = getattr(self.planner.client, "close", None)
            if callable(close):
                close()

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        if isinstance(obs_list, Mapping):
            obs_list = [obs_list]
        if not obs_list:
            raise ValueError("update_obs_batch received an empty observation list")
        if len(obs_list) != 1:
            raise ValueError(
                "RoboDojo GPT-WAM v1 is single-env only; got "
                f"{len(obs_list)} observations. Launch Isaac with --num_envs 1."
            )
        self._batch = {}
        self._order = []
        for index, obs in enumerate(obs_list):
            env_idx = int(obs.get("env_idx", index))
            if self._history_enabled and self._history_env_idx not in (None, env_idx):
                raise ValueError("Reset before switching the history-enabled RoboDojo environment")
            self._batch[env_idx] = self._encode_obs(obs)
            encoded = self._batch[env_idx]
            pending = self._pending_execution
            if pending is not None and pending.env_idx == env_idx:
                pending.observe(
                    _tcp_poses(encoded["state"]), encoded["images"]["head_camera"],
                    _gripper_positions(encoded["state"]),
                )
            if self._history_enabled:
                encoded = self._batch[env_idx]
                step = _control_step(obs, self._observation_step)
                encoded["observation_step"] = step
                acknowledgement = self.wam.observe(self._wam_payload(encoded))
                if acknowledgement.get("type") != "observe_ack":
                    raise RuntimeError("WAM did not acknowledge the history observation")
                self._observation_step = step + 1
                self._history_env_idx = env_idx
            self._order.append(env_idx)
        self._episode_has_observation = True

    def get_action(self):
        env_idx = self._order[0] if self._order else 0
        return self.get_action_batch([env_idx])[0]

    def get_action_batch(self, env_idx_list=None):
        if not self._ready:
            raise RuntimeError("call reset() before get_action_batch")
        if env_idx_list is None:
            env_idx_list = list(self._order)
        elif isinstance(env_idx_list, np.ndarray):
            env_idx_list = env_idx_list.reshape(-1).tolist()
        elif isinstance(env_idx_list, (int, np.integer)):
            env_idx_list = [int(env_idx_list)]
        else:
            env_idx_list = list(env_idx_list)
        env_idx_list = [int(item) for item in env_idx_list]
        if len(env_idx_list) != 1:
            raise ValueError(
                "RoboDojo GPT-WAM v1 is single-env only; got "
                f"env_idx_list={env_idx_list}. Launch Isaac with --num_envs 1."
            )
        missing = [item for item in env_idx_list if item not in self._batch]
        if missing:
            raise ValueError(
                f"No stored observation for env_idx {missing}; call update_obs first"
            )
        env_idx = env_idx_list[0]
        receipt = self._finish_execution()
        if receipt is not None and receipt["env_idx"] != env_idx:
            receipt = None
            self._last_motion_intent = None
        return [self._plan_chunk(env_idx, self._batch[env_idx], receipt)]

    def _encode_obs(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        vision = obs.get("vision")
        if not isinstance(vision, Mapping):
            raise ValueError("obs['vision'] must be a mapping of camera name -> color")
        images: dict[str, np.ndarray] = {}
        for camera_name, payload_name in _CAMERA_TO_PAYLOAD.items():
            camera = vision.get(camera_name)
            if not isinstance(camera, Mapping) or "color" not in camera:
                if camera_name == "cam_head":
                    raise KeyError("missing required camera vision/cam_head/color")
                continue
            images[payload_name] = _to_rgb_uint8(
                camera["color"], ctx=f"vision/{camera_name}/color"
            )
        state = obs.get("state")
        if not isinstance(state, Mapping):
            raise ValueError("obs['state'] must be a mapping")
        missing = [key for key in _STATE_KEYS if key not in state]
        if missing:
            raise KeyError(f"obs['state'] is missing required field(s): {missing}")
        eef20 = robodojo_link6_to_eef20d(
            state["left_ee_pose"],
            state["right_ee_pose"],
            state["left_ee_joint_state"],
            state["right_ee_joint_state"],
        )
        if eef20.shape != (_EEF20_DIM,) or not np.isfinite(eef20).all():
            raise ValueError("RoboDojo proprio must be finite EEF20")
        instruction = _decode_instruction(
            obs.get("instruction", obs.get("task_instruction")),
            self.default_instruction,
        )
        return {
            "images": images,
            "instruction": instruction,
            "detailed_instruction": detailed_instruction(obs),
            "state": eef20.astype(np.float32),
        }

    def _planner_observation(self, encoded: Mapping[str, Any]) -> dict[str, Any]:
        """Default for all tasks: head plus available wrists, with head-only outputs."""
        return {
            "observation": {
                camera_name: {"rgb": encoded["images"][payload_name]}
                for camera_name, payload_name in _CAMERA_TO_PAYLOAD.items()
                if payload_name in encoded["images"]
            }
        }

    def _hold_chunk(self, encoded: Mapping[str, Any]) -> list[dict[str, np.ndarray]]:
        return [_native_action(eef20d_to_robodojo_link6_16d(encoded["state"]))]

    def _wam_payload(self, encoded: Mapping[str, Any]) -> dict[str, Any]:
        images = encoded["images"]
        encode_image = encode_numpy_b64
        if getattr(self.wam, "supports_pil_images", False) is True:
            from PIL import Image

            # RGB fromarray owns its pixels, just as decoding the old PNG did.
            # Keep all resizing, composition and guidance in ObsPreprocessor.
            encode_image = Image.fromarray
        payload = {
            "images": {
                "head_camera": encode_image(images["head_camera"]),
                "left_wrist_camera": (
                    encode_image(images["left_wrist_camera"])
                    if "left_wrist_camera" in images else None
                ),
                "right_wrist_camera": (
                    encode_image(images["right_wrist_camera"])
                    if "right_wrist_camera" in images else None
                ),
            },
            "prompt": format_prompt_for_inference(encoded["instruction"]),
            "state": encoded["state"].tolist(),
        }
        if "observation_step" in encoded:
            payload["observation_step"] = encoded["observation_step"]
        return payload

    def _wam_actions(
        self,
        encoded: Mapping[str, Any],
        guidance: Mapping[str, Any] | None,
    ) -> list[np.ndarray]:
        payload = self._wam_payload(encoded)
        actions: list[np.ndarray] = []
        remaining = None
        for index in range(self.chunk_size):
            request = dict(payload)
            if index == 0 and guidance is not None:
                request["visual_prompt"] = {
                    "camera": "head_camera",
                    "coordinate_frame": guidance.get("coordinate_frame", "head_camera"),
                    "target_bboxes": guidance["target_bboxes"],
                    "coarse_trajectories": {
                        arm: _trajectory_prefix(points, self.trajectory_fraction)
                        for arm, points in guidance["coarse_trajectories"].items()
                    },
                }
                if not guidance["target_bboxes"]:
                    request["visual_prompt"]["prompt_mode"] = "traj_only"
            response = self.wam.predict_once(request)
            next_remaining = response.get("actions_remaining")
            if type(next_remaining) is not int or next_remaining < 0:
                raise RuntimeError("WAM response lacks a valid synchronous chunk boundary")
            if remaining is not None and next_remaining != remaining - 1:
                raise RuntimeError("WAM chunk changed unexpectedly while draining guidance")
            remaining = next_remaining
            action = np.asarray(response.get("action"), dtype=np.float32).reshape(-1)
            if action.shape != (_EEF20_DIM,) or not np.isfinite(action).all():
                raise ValueError(
                    f"WAM must return finite RoboDojo EEF20 actions; got {action.shape}"
                )
            if index == 0 and guidance is not None:
                rendered = response.get("visual_prompt_image")
                if not isinstance(rendered, str):
                    raise RuntimeError("WAM did not return the rendered visual prompt image")
                episode_dir = (
                    Path(self.planner.log_dir) / f"episode_{self.planner.episode:04d}"
                )
                episode_dir.mkdir(parents=True, exist_ok=True)
                path = episode_dir / (
                    f"decision_{self.planner.decision - 1:04d}_wam_input.png"
                )
                path.write_bytes(base64.b64decode(rendered, validate=True))
            actions.append(action)
            if remaining == 0:
                break
        return actions

    def _finish(self, status: str) -> None:
        if self.episode_summary is not None:
            self.planner.finish_episode(status=status)
        self._stopped = True

    def _finish_execution(self) -> dict[str, Any] | None:
        pending = self._pending_execution
        if pending is None:
            return None
        chunk = pending.chunk
        samples = np.stack([pending.start_poses, *pending.observations])
        grippers = np.stack([pending.start_grippers, *pending.gripper_observations])
        evidence_frames = [
            {
                "observation_offset": offset,
                "head_image": self.planner.save_execution_frame(
                    chunk["decision"], offset, pending.evidence_images[offset],
                ),
            }
            for offset in (_evidence_offsets(samples) if pending.observations else ())
        ]
        receipt = {
            "env_idx": pending.env_idx,
            "decision": chunk["decision"],
            "mode": chunk["mode"],
            "subtask": chunk["subtask"][:64],
            "arm_intent": chunk["arm_intent"],
            "returned_steps": chunk["returned_steps"],
            "observations_after_return": len(pending.observations),
            "observed_tcp_motion": _motion_summary(samples) if pending.observations else None,
            "observed_gripper_motion": _gripper_summary(grippers) if pending.observations else None,
            "native_success": None,
        }
        if "feedback" in chunk:
            receipt["feedback"] = chunk["feedback"]
        # Detailed samples and frame paths stay on disk, not in replayed history.
        chunk["evidence_frames"] = evidence_frames
        fingerprint = (chunk["subtask"].strip().casefold(), tuple(chunk["arm_intent"].items()))
        moving = [arm for arm, intent in chunk["arm_intent"].items() if intent == "move"]
        motion = receipt["observed_tcp_motion"]
        if (fingerprint == self._last_motion_intent and moving and motion is not None
                and all(motion[arm]["max_cm"] < 1.0 for arm in moving)):
            receipt["review"] = "Repeated intent with little TCP translation; inspect evidence and reconsider."
        self._last_motion_intent = fingerprint
        # Codex has local file tools; expose one compact manifest reference, no image attachment.
        save_evidence = getattr(self.planner, "save_execution_evidence", None)
        if evidence_frames and callable(save_evidence):
            reference = save_evidence(chunk["decision"], evidence_frames)
            if reference is not None:
                receipt["evidence"] = reference
        chunk["execution_receipt"] = receipt
        chunk["observed_tcp_poses"] = {
            "format": "canonical_xyz_m_rot6d",
            "arms": ["left", "right"],
            "samples": samples.tolist(),
        }
        chunk["observed_gripper_states"] = {
            "format": "opening_fraction_0_closed_1_open",
            "arms": ["left", "right"],
            "samples": grippers.tolist(),
        }
        self.planner.record_wam_chunk(chunk=chunk)
        self._pending_execution = None
        return receipt

    def _return_chunk(
        self, env_idx: int, encoded: Mapping[str, Any], chunk: dict[str, Any],
        guidance: Mapping[str, Any], native_actions: list[dict[str, np.ndarray]],
    ) -> list[dict[str, np.ndarray]]:
        arm_intent = {}
        for arm, path in guidance["coarse_trajectories"].items():
            if guidance["mode"] != "guide":
                arm_intent[arm] = "hold"
            elif path is None:
                arm_intent[arm] = "unguided"
            else:
                arm_intent[arm] = "hold" if all(point == path[0] for point in path) else "move"
        chunk.update(
            mode=guidance["mode"], subtask=guidance["subtask"], arm_intent=arm_intent,
            returned_steps=len(native_actions),
        )
        self.planner.record_wam_chunk(chunk=chunk)
        self._pending_execution = _PendingExecution(
            env_idx, chunk, _tcp_poses(encoded["state"]), _gripper_positions(encoded["state"]),
        )
        return native_actions

    def _new_chunk(self) -> dict[str, Any]:
        return {
            "decision": self.planner.decision,
            "requested_steps": self.chunk_size,
            "actions": [],
            "returned_steps": 0,
            "native_success": None,
            "planner_rejected": False,
            # XPolicyLab does not expose native step or success at this interface.
            "end_step": None,
        }

    def _plan_chunk(
        self, env_idx: int, encoded: Mapping[str, Any],
        previous_execution: Mapping[str, Any] | None,
    ) -> list[dict[str, np.ndarray]]:
        if self._stopped:
            return self._hold_chunk(encoded)
        instruction = str(encoded["instruction"])
        task_name = self._task_name
        from benchmarks.robodojo.paper_case import case_recipe
        self.planner.set_episode_context(
            task=task_name,
            instruction=instruction,
            task_recipe=case_recipe(task_name, build_task_recipe(encoded["detailed_instruction"], task_name)),
        )
        chunk = self._new_chunk()
        try:
            guidance = self.planner.predict(
                self._planner_observation(encoded),
                instruction,
                chunk_index=self.planner.decision,
                camera_name="cam_head",
                auxiliary_camera_names=("cam_left_wrist", "cam_right_wrist"),
                previous_execution=previous_execution,
            )
            print(
                f"[RoboDojo GPT-WAM] decision={chunk['decision']} "
                f"mode={guidance['mode']} subtask={guidance['subtask']}",
                flush=True,
            )
            reprompts = 0
            while guidance["mode"] == "give_up":
                chunk["feedback"] = _GIVE_UP_REPROMPT
                chunk["give_up_reprompt"] = True
                chunk["planner_rejected"] = True
                summary = self.episode_summary
                summary["give_up_reprompts"] = int(summary.get("give_up_reprompts", 0)) + 1
                reprompts += 1
                print(
                    f"[RoboDojo GPT-WAM] give_up rejected {reprompts}/"
                    f"{self.max_give_ups}; asking again on the same image",
                    flush=True,
                )
                if reprompts >= self.max_give_ups:
                    return self._return_chunk(env_idx, encoded, chunk, guidance, self._hold_chunk(encoded))
                self.planner.record_wam_chunk(chunk=chunk)
                chunk = self._new_chunk()
                guidance = self.planner.predict(
                    self._planner_observation(encoded),
                    instruction,
                    chunk_index=chunk["decision"],
                    camera_name="cam_head",
                    auxiliary_camera_names=("cam_left_wrist", "cam_right_wrist"),
                    reconsider=_GIVE_UP_REPROMPT,
                    previous_execution=previous_execution,
                )
                print(
                    f"[RoboDojo GPT-WAM] decision={chunk['decision']} "
                    f"mode={guidance['mode']} subtask={guidance['subtask']}",
                    flush=True,
                )
            if guidance["mode"] == "complete":
                chunk["feedback"] = (
                    "You reported complete, but RoboDojo has not confirmed success. "
                    "A hold-position action was returned so the episode can continue. "
                    "Reassess the next image and propose a small purposeful adjustment "
                    "instead of repeating complete."
                )
                return self._return_chunk(env_idx, encoded, chunk, guidance, self._hold_chunk(encoded))
            actions = self._wam_actions(encoded, guidance)
            chunk["actions"] = [action.tolist() for action in actions]
            native_actions = [_native_action(eef20d_to_robodojo_link6_16d(action)) for action in actions]
            return self._return_chunk(env_idx, encoded, chunk, guidance, native_actions)
        except LLMBudgetExceeded as exc:
            print(f"[RoboDojo GPT-WAM] ending episode: {exc}", flush=True)
            self._finish("llm_call_budget_exhausted")
            return self._hold_chunk(encoded)
        except Exception as exc:
            self.planner.record_error(chunk_index=chunk["decision"], error=exc)
            self._finish("runtime_error")
            raise


def create_policy(cfg: dict[str, Any], *, wam=None) -> RoboDojoGPTVisualWAMPolicy:
    backend = resolve_backend(os.environ.get("GPT_BACKEND") or cfg.get("gpt_backend"))
    planner = create_robodojo_visual_controller(
        task_name=str(cfg.get("task_name") or "robodojo"),
        model=os.environ.get("GPT_MODEL", MODEL),
        base_url=os.environ.get("OPENAI_BASE_URL") or cfg.get("gpt_base_url"),
        reasoning_effort=os.environ.get("GPT_REASONING_EFFORT", EFFORT),
        codex_bin=os.environ.get("CODEX_BIN") or cfg.get("gpt_codex_bin", "codex"),
        gpt_backend=backend,
        timeout_s=float(cfg.get("gpt_timeout_s", 900)),
        live_image_window=int(cfg.get("gpt_live_image_window", 8)),
        visual_replay_images=int(cfg.get("gpt_visual_replay_images", 8)),
        max_retries=int(cfg.get("gpt_max_retries", 2)),
        max_llm_calls=int(cfg.get("gpt_max_llm_calls", 80)),
        max_image_edge=int(cfg.get("gpt_max_image_edge", 768)),
        jpeg_quality=int(cfg.get("gpt_jpeg_quality", 90)),
        log_dir=cfg.get("gpt_log_dir"),
    )
    wam = wam if wam is not None else WSPolicyClient(
        f"ws://{cfg.get('wam_host', '127.0.0.1')}:{int(cfg.get('wam_port', 8848))}",
        timeout=float(cfg.get("wam_timeout_s", 300)),
    )
    return RoboDojoGPTVisualWAMPolicy(
        planner,
        wam,
        chunk_size=int(cfg.get("chunk_size", 32)),
        trajectory_fraction=float(cfg.get("wam_trajectory_fraction", 1.0)),
        max_give_ups=int(cfg.get("max_give_ups", 3)),
        default_instruction=str(
            cfg.get("default_instruction") or "follow the instruction"
        ),
        default_task=str(cfg.get("task_name") or "robodojo"),
    )


__all__ = ["RoboDojoGPTVisualWAMPolicy", "create_policy"]
