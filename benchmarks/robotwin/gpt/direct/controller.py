"""Codex-only controller for direct RoboTwin EEF control."""

from __future__ import annotations

import json
import math
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..codex_backend import CodexAPIError, CodexAppServerClient, EFFORT, MODEL
from ..image_utils import encode_rgb
from ..task_recipe import build_task_recipe


ARMS = ("left", "right")
DEFAULT_SUMMARY_INTERVAL = 16
DEFAULT_HISTORY_TAIL = 12
DEFAULT_MEMORY_MAX_CHARS = 1200

ACTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["request_id", "mode", "reason", "target", "memory_update"],
    "properties": {
        "request_id": {"type": "string"},
        "mode": {"type": "string", "enum": ["act", "give_up"]},
        "reason": {"type": "string"},
        "memory_update": {
            "anyOf": [
                {"type": "string", "maxLength": DEFAULT_MEMORY_MAX_CHARS},
                {"type": "null"},
            ]
        },
        "target": {
            "anyOf": [
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": list(ARMS),
                    "properties": {
                        arm: {
                            "type": "object",
                            "additionalProperties": False,
                            "required": [
                                "position",
                                "quaternion_wxyz",
                                "gripper_closed",
                            ],
                            "properties": {
                                "position": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 3,
                                    "maxItems": 3,
                                },
                                "quaternion_wxyz": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 4,
                                    "maxItems": 4,
                                },
                                "gripper_closed": {"type": "boolean"},
                            },
                        }
                        for arm in ARMS
                    },
                },
                {"type": "null"},
            ],
        },
    },
}

class ActionValidationError(ValueError):
    """The model response is unsafe or does not match the active request."""


class LLMBudgetExceeded(RuntimeError):
    """The episode exhausted its configured model-call budget."""


def _as_vector(value: Any, size: int, field: str) -> np.ndarray:
    try:
        vector = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ActionValidationError(f"{field} must be a numeric {size}-vector") from exc
    if vector.shape != (size,):
        raise ActionValidationError(f"{field} must have length {size}, got {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ActionValidationError(f"{field} contains a non-finite value")
    return vector


def _quaternion_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return 2.0 * math.acos(float(np.clip(abs(np.dot(a, b)), -1.0, 1.0)))


def _slerp_wxyz(q0: np.ndarray, q1: np.ndarray, fraction: float) -> np.ndarray:
    """Spherical linear interpolation for wxyz unit quaternions."""
    start = q0 / np.linalg.norm(q0)
    end = q1 / np.linalg.norm(q1)
    t = float(np.clip(fraction, 0.0, 1.0))
    dot = float(np.dot(start, end))
    if dot < 0.0:
        end = -end
        dot = -dot
    if dot > 0.9995:
        result = start + t * (end - start)
        return result / np.linalg.norm(result)
    theta_0 = math.acos(float(np.clip(dot, -1.0, 1.0)))
    theta = theta_0 * t
    sin_theta_0 = math.sin(theta_0)
    s0 = math.sin(theta_0 - theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    return (s0 * start) + (s1 * end)


def advance_toward_target(
    current_eef: Mapping[str, Mapping[str, Any]],
    target: Mapping[str, Mapping[str, Any]],
    *,
    max_translation_m: float,
    max_rotation_rad: float,
) -> tuple[np.ndarray, dict[str, Any], bool]:
    """Advance both arms one closed-loop micro-step toward a validated GPT target.

    Each arm independently moves at most ``max_translation_m`` and
    ``max_rotation_rad`` from the latest measured pose. The returned action is
    RoboTwin's 16-D EE vector. ``done`` is true when both arms are already within
    those same tolerances of the final target.
    """
    if max_translation_m <= 0 or max_rotation_rad <= 0:
        raise ValueError("closed-loop execution bounds must be positive")

    action_parts = []
    step_meta: dict[str, Any] = {}
    done = True
    for arm in ARMS:
        current = current_eef[arm]
        final = target[arm]
        current_position = _as_vector(current["position"], 3, f"current_eef.{arm}.position")
        current_quaternion = _as_vector(
            current["quaternion_wxyz"], 4, f"current_eef.{arm}.quaternion_wxyz"
        )
        final_position = _as_vector(final["position"], 3, f"target.{arm}.position")
        final_quaternion = _as_vector(
            final["quaternion_wxyz"], 4, f"target.{arm}.quaternion_wxyz"
        )
        final_quaternion = final_quaternion / np.linalg.norm(final_quaternion)

        delta = final_position - current_position
        translation = float(np.linalg.norm(delta))
        rotation = _quaternion_distance(current_quaternion, final_quaternion)
        if translation <= max_translation_m + 1e-9 and rotation <= max_rotation_rad + 1e-9:
            next_position = final_position
            next_quaternion = final_quaternion
            frac = 1.0
        else:
            done = False
            t_frac = 1.0 if translation < 1e-9 else min(1.0, max_translation_m / translation)
            r_frac = 1.0 if rotation < 1e-9 else min(1.0, max_rotation_rad / rotation)
            frac = min(t_frac, r_frac)
            next_position = current_position + frac * delta
            next_quaternion = _slerp_wxyz(current_quaternion, final_quaternion, frac)

        gripper_closed = bool(final["gripper_closed"])
        gripper = 0.0 if gripper_closed else 1.0
        action_parts.extend(
            (next_position, next_quaternion, np.array([gripper], dtype=np.float64))
        )
        step_meta[arm] = {
            "position": next_position.tolist(),
            "quaternion_wxyz": next_quaternion.tolist(),
            "gripper_closed": gripper_closed,
            "remaining_translation_m": translation,
            "remaining_rotation_rad": rotation,
            "step_fraction": frac,
        }

    action = np.concatenate(action_parts).astype(np.float32)
    if action.shape != (16,):
        raise AssertionError(f"internal micro-step action shape error: {action.shape}")
    return action, step_meta, done


def validate_action(
    payload: Any,
    *,
    request_id: str,
    current_eef: Mapping[str, Mapping[str, Any]],
    max_translation_m: float,
    max_rotation_rad: float,
    memory_update_requested: bool = False,
    memory_max_chars: int = DEFAULT_MEMORY_MAX_CHARS,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Validate a GPT response and convert it to RoboTwin's 16-D EE action."""
    if not isinstance(payload, dict):
        raise ActionValidationError("response must be a JSON object")
    if payload.get("request_id") != request_id:
        raise ActionValidationError("response request_id does not match the current observation")
    if not isinstance(payload.get("reason"), str) or not payload["reason"].strip():
        raise ActionValidationError("reason must be a non-empty string")
    memory_update = payload.get("memory_update")
    if memory_update_requested:
        if not isinstance(memory_update, str) or not memory_update.strip():
            raise ActionValidationError(
                "memory_update must be a non-empty string when requested"
            )
        memory_update = memory_update.strip()
        if len(memory_update) > memory_max_chars:
            raise ActionValidationError(
                f"memory_update exceeds {memory_max_chars} characters"
            )
    elif memory_update is not None:
        raise ActionValidationError(
            "memory_update must be null when no update was requested"
        )

    mode = payload.get("mode")
    if mode not in {"act", "give_up"}:
        raise ActionValidationError("mode must be act or give_up")
    targets = payload.get("target")
    if mode == "give_up":
        if targets is not None:
            raise ActionValidationError("target must be null when mode is give_up")
        return None, {
            "request_id": request_id,
            "mode": "give_up",
            "reason": payload["reason"].strip(),
            "target": None,
            "memory_update": memory_update,
        }
    if not isinstance(targets, dict) or set(targets) != set(ARMS):
        raise ActionValidationError(
            "target must contain exactly left and right when mode is act"
        )

    action_parts = []
    normalized_targets: dict[str, Any] = {}
    for arm in ARMS:
        target = targets[arm]
        current = current_eef[arm]
        if not isinstance(target, dict):
            raise ActionValidationError(f"target.{arm} must be an object")

        position = _as_vector(target.get("position"), 3, f"target.{arm}.position")
        quaternion = _as_vector(
            target.get("quaternion_wxyz"), 4, f"target.{arm}.quaternion_wxyz"
        )
        current_position = _as_vector(current["position"], 3, f"current_eef.{arm}.position")
        current_quaternion = _as_vector(
            current["quaternion_wxyz"], 4, f"current_eef.{arm}.quaternion_wxyz"
        )

        translation = float(np.linalg.norm(position - current_position))
        if translation > max_translation_m + 1e-9:
            raise ActionValidationError(
                f"target.{arm} translation {translation:.4f} m exceeds "
                f"{max_translation_m:.4f} m"
            )

        quat_norm = float(np.linalg.norm(quaternion))
        current_quat_norm = float(np.linalg.norm(current_quaternion))
        if not 0.95 <= quat_norm <= 1.05:
            raise ActionValidationError(
                f"target.{arm}.quaternion_wxyz norm {quat_norm:.4f} is not near 1"
            )
        if current_quat_norm < 1e-8:
            raise ActionValidationError(f"current_eef.{arm} quaternion has zero norm")
        quaternion = quaternion / quat_norm

        rotation = _quaternion_distance(quaternion, current_quaternion)
        if rotation > max_rotation_rad + 1e-9:
            raise ActionValidationError(
                f"target.{arm} rotation {rotation:.4f} rad exceeds "
                f"{max_rotation_rad:.4f} rad"
            )

        gripper_closed = target.get("gripper_closed")
        if not isinstance(gripper_closed, bool):
            raise ActionValidationError(f"target.{arm}.gripper_closed must be boolean")
        gripper = 0.0 if gripper_closed else 1.0
        action_parts.extend((position, quaternion, np.array([gripper], dtype=np.float64)))
        normalized_targets[arm] = {
            "position": position.tolist(),
            "quaternion_wxyz": quaternion.tolist(),
            "gripper_closed": gripper_closed,
            "translation_m": translation,
            "rotation_rad": rotation,
        }

    action = np.concatenate(action_parts).astype(np.float32)
    if action.shape != (16,):
        raise AssertionError(f"internal action shape error: {action.shape}")
    return action, {
        "request_id": request_id,
        "mode": "act",
        "reason": payload["reason"].strip(),
        "target": normalized_targets,
        "memory_update": memory_update,
    }


def extract_current_eef(observation: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    endpose = observation.get("endpose")
    if not isinstance(endpose, Mapping):
        raise KeyError(
            "GPT Direct requires task_config.data_type.endpose=true and observation['endpose']"
        )

    result: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        pose = _as_vector(endpose[f"{arm}_endpose"], 7, f"endpose.{arm}_endpose")
        grip = float(np.asarray(endpose[f"{arm}_gripper"]).reshape(-1)[0])
        result[arm] = {
            "position": pose[:3].tolist(),
            "quaternion_wxyz": pose[3:].tolist(),
            "gripper": grip,
        }
    return result


def extract_current_tcp(task_env: Any) -> dict[str, dict[str, Any]]:
    """Read the measured gripper-center poses in RoboTwin's world frame."""
    robot = getattr(task_env, "robot", None)
    if robot is None:
        raise KeyError("TASK_ENV.robot is required for current TCP geometry")

    result: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        getter = getattr(robot, f"get_{arm}_tcp_pose", None)
        if not callable(getter):
            raise AttributeError(f"robot.get_{arm}_tcp_pose() is unavailable")
        pose = _as_vector(getter(), 7, f"current_tcp.{arm}")
        result[arm] = {
            "position": pose[:3].tolist(),
            "quaternion_wxyz": pose[3:].tolist(),
        }
    return result


def _compact_eef(
    current_eef: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    compact: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        state = current_eef[arm]
        compact[arm] = {
            "position": np.round(
                _as_vector(state["position"], 3, f"current_eef.{arm}.position"), 5
            ).tolist(),
            "quaternion_wxyz": np.round(
                _as_vector(
                    state["quaternion_wxyz"],
                    4,
                    f"current_eef.{arm}.quaternion_wxyz",
                ),
                5,
            ).tolist(),
            "gripper": round(float(state["gripper"]), 4),
        }
    return compact


def _compact_tcp(
    current_tcp: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    compact: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        state = current_tcp[arm]
        compact[arm] = {
            "position": np.round(
                _as_vector(state["position"], 3, f"current_tcp.{arm}.position"), 5
            ).tolist(),
            "quaternion_wxyz": np.round(
                _as_vector(
                    state["quaternion_wxyz"],
                    4,
                    f"current_tcp.{arm}.quaternion_wxyz",
                ),
                5,
            ).tolist(),
        }
    return compact


def _pose_dict_from_sapien(pose: Any) -> dict[str, Any]:
    """Pack a Sapien pose using the same 7-vector convention as RoboTwin endpose."""
    position = np.asarray(pose.p, dtype=np.float64).reshape(3)
    quaternion = np.asarray(pose.q, dtype=np.float64).reshape(4)
    if not np.all(np.isfinite(position)) or not np.all(np.isfinite(quaternion)):
        raise ValueError("pose contains a non-finite value")
    norm = float(np.linalg.norm(quaternion))
    if norm < 1e-8:
        raise ValueError("pose quaternion has zero norm")
    quaternion = quaternion / norm
    return {
        "position": position.tolist(),
        "quaternion_wxyz": quaternion.tolist(),
    }


def _camera_pose_from_sapien_camera(camera: Any) -> dict[str, Any]:
    if hasattr(camera, "get_pose") and callable(camera.get_pose):
        return _pose_dict_from_sapien(camera.get_pose())
    entity = getattr(camera, "entity", None)
    if entity is None:
        raise AttributeError("camera has neither get_pose() nor entity")
    if hasattr(entity, "get_pose") and callable(entity.get_pose):
        return _pose_dict_from_sapien(entity.get_pose())
    return _pose_dict_from_sapien(entity.pose)


def extract_world_frame_context(task_env: Any) -> dict[str, Any]:
    """Collect dual-arm bases and camera poses in the shared world frame."""
    robot = getattr(task_env, "robot", None)
    if robot is None:
        raise KeyError("TASK_ENV.robot is required for world-frame geometry")

    left_base = getattr(robot, "left_entity_origion_pose", None)
    right_base = getattr(robot, "right_entity_origion_pose", None)
    if left_base is None or right_base is None:
        raise KeyError("robot arm base poses are unavailable")

    cameras_obj = getattr(task_env, "cameras", None)
    if cameras_obj is None:
        raise KeyError("TASK_ENV.cameras is required for camera world poses")

    camera_pose: dict[str, Any] = {}
    left_cam = getattr(cameras_obj, "left_camera", None)
    right_cam = getattr(cameras_obj, "right_camera", None)
    if left_cam is not None:
        camera_pose["left_camera"] = _camera_pose_from_sapien_camera(left_cam)
    if right_cam is not None:
        camera_pose["right_camera"] = _camera_pose_from_sapien_camera(right_cam)

    static_list = getattr(cameras_obj, "static_camera_list", None) or []
    static_names = getattr(cameras_obj, "static_camera_name", None) or []
    for camera, name in zip(static_list, static_names):
        if name == "head_camera":
            camera_pose["head_camera"] = _camera_pose_from_sapien_camera(camera)
            break

    return {
        "frame": "world",
        "arm_base": {
            "left": _pose_dict_from_sapien(left_base),
            "right": _pose_dict_from_sapien(right_base),
        },
        "camera_pose": camera_pose,
    }


class GPTDirectController:
    """Codex-only policy with persistent per-episode agent context."""

    def __init__(
        self,
        *,
        model: str,
        client: Any | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
        codex_bin: str = "codex",
        timeout_s: float = 900.0,
        step_timeout_s: int = 1200,
        live_image_window: int = 8,
        visual_replay_images: int = 8,
        max_retries: int = 2,
        transport_retry_delays_s: tuple[float, ...] | list[float] = (5.0, 15.0, 30.0),
        max_decisions: int = 200,
        max_llm_calls: int = 60,
        max_image_edge: int = 512,
        jpeg_quality: int = 85,
        max_translation_m: float = 0.10,
        max_rotation_rad: float = 0.5,
        exec_translation_m: float = 0.02,
        exec_rotation_rad: float = 0.1,
        max_exec_steps: int = 8,
        summary_interval: int = DEFAULT_SUMMARY_INTERVAL,
        history_tail: int = DEFAULT_HISTORY_TAIL,
        include_wrist_cameras: bool = True,
        log_dir: str | os.PathLike[str] | None = None,
        sleep_fn: Any = time.sleep,
    ) -> None:
        if not model:
            raise ValueError("GPT model is required; set GPT_MODEL or gpt_model")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if step_timeout_s <= 0:
            raise ValueError("step_timeout_s must be positive")
        if not 1 <= live_image_window <= 16:
            raise ValueError("live_image_window must be in 1..16")
        if not 0 <= visual_replay_images <= 12:
            raise ValueError("visual_replay_images must be in 0..12")
        retry_delays = tuple(float(value) for value in transport_retry_delays_s)
        if any(value < 0 for value in retry_delays):
            raise ValueError("transport retry delays must be >= 0")
        if max_decisions <= 0:
            raise ValueError("max_decisions must be positive")
        if max_llm_calls <= 0:
            raise ValueError("max_llm_calls must be positive")
        if max_image_edge <= 0:
            raise ValueError("max_image_edge must be positive")
        if not 1 <= jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be in 1..100")
        if max_translation_m <= 0 or max_rotation_rad <= 0:
            raise ValueError("action bounds must be positive")
        if exec_translation_m <= 0 or exec_rotation_rad <= 0:
            raise ValueError("closed-loop execution bounds must be positive")
        if exec_translation_m > max_translation_m + 1e-9:
            raise ValueError("exec_translation_m must be <= max_translation_m")
        if exec_rotation_rad > max_rotation_rad + 1e-9:
            raise ValueError("exec_rotation_rad must be <= max_rotation_rad")
        if max_exec_steps <= 0:
            raise ValueError("max_exec_steps must be positive")
        if summary_interval <= 0:
            raise ValueError("summary_interval must be positive")
        if history_tail <= 0:
            raise ValueError("history_tail must be positive")

        if log_dir is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_dir = Path("eval_result") / "gpt_direct_api_logs" / f"{stamp}_{os.getpid()}"
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        if client is None:
            if model != MODEL or reasoning_effort != EFFORT:
                raise ValueError(
                    f"Codex-only policy requires {MODEL} with reasoning effort {EFFORT}"
                )
            client = CodexAppServerClient(
                executable=codex_bin,
                api_key=api_key or os.environ.get("OPENAI_API_KEY", ""),
                base_url=base_url or os.environ.get("OPENAI_BASE_URL", ""),
                run_dir=self.log_dir,
                skill_root=Path(__file__).parent
                / "skills"
                / "robotwin-gpt-only",
                timeout_s=timeout_s,
                live_image_window=live_image_window,
                visual_replay_images=visual_replay_images,
            )

        self.client = client
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_retries = max_retries
        self.step_timeout_s = int(step_timeout_s)
        self.transport_retry_delays_s = retry_delays
        self.max_decisions = max_decisions
        self.max_llm_calls = int(max_llm_calls)
        self.max_image_edge = max_image_edge
        self.jpeg_quality = jpeg_quality
        self.max_translation_m = max_translation_m
        self.max_rotation_rad = max_rotation_rad
        self.exec_translation_m = float(exec_translation_m)
        self.exec_rotation_rad = float(exec_rotation_rad)
        self.max_exec_steps = int(max_exec_steps)
        self.summary_interval = int(summary_interval)
        self.history_tail = int(history_tail)
        self.camera_names = (
            ("head_camera", "left_camera", "right_camera")
            if include_wrist_cameras
            else ("head_camera",)
        )
        self.sleep_fn = sleep_fn
        self.accepted_history: list[dict[str, Any]] = []
        self.last_execution_feedback: dict[str, Any] | None = None
        self.memory_summary: str | None = None
        self.memory_summary_through_decision = -1
        self.task_recipe: str | None = None
        self.episode = -1
        self.decision = 0

        self.run_summary: dict[str, Any] = {
            "schema": "robotwin.gpt_direct.codex.run.v1",
            "started_at": datetime.now().astimezone().isoformat(),
            "api_parameters": {
                "endpoint": getattr(client, "url", None),
                "transport": "codex_app_server_responses",
                "codex_version": getattr(client, "version", None),
                "step_timeout_s": self.step_timeout_s,
                "live_image_window": live_image_window,
                "visual_replay_images": visual_replay_images,
                "requested_model": model,
                "reasoning_effort": reasoning_effort,
                "output_schema": ACTION_SCHEMA,
                "max_retries": max_retries,
                "transport_retry_delays_s": list(retry_delays),
                "max_image_edge": max_image_edge,
                "jpeg_quality": jpeg_quality,
                "max_translation_m": max_translation_m,
                "max_rotation_rad": max_rotation_rad,
                "exec_translation_m": self.exec_translation_m,
                "exec_rotation_rad": self.exec_rotation_rad,
                "max_exec_steps": self.max_exec_steps,
                "max_decisions": max_decisions,
                "max_llm_calls": self.max_llm_calls,
                "summary_interval": self.summary_interval,
                "history_tail": self.history_tail,
                "camera_names": list(self.camera_names),
            },
            "totals": {
                "codex_turns": 0,
                "api_calls": 0,
                "api_errors": 0,
                "api_retries": 0,
                "unreported_token_calls": 0,
                "accepted_decisions": 0,
                "give_ups": 0,
                "invalid_responses": 0,
                "executed_actions": 0,
                "token_usage": {},
            },
            "episodes": [],
        }
        self.episode_summary: dict[str, Any] | None = None
        self._write_summary()

    def reset(self) -> None:
        if self.episode_summary is not None and self.episode_summary["status"] == "running":
            self.episode_summary["status"] = "ended_without_success"
            self.episode_summary["ended_at"] = datetime.now().astimezone().isoformat()
        reset_episode = getattr(self.client, "reset_episode", None)
        if callable(reset_episode):
            reset_episode()
        self.accepted_history = []
        self.last_execution_feedback = None
        self.memory_summary = None
        self.memory_summary_through_decision = -1
        self.task_recipe = None
        self.episode += 1
        self.decision = 0
        self.episode_summary = {
            "episode": self.episode,
            "started_at": datetime.now().astimezone().isoformat(),
            "ended_at": None,
            "status": "running",
            "task": None,
            "instruction": None,
            "task_recipe": None,
            "memory_summary": None,
            "memory_summary_through_decision": -1,
            "video_path": None,
            "codex_turns": 0,
            "api_calls": 0,
            "api_errors": 0,
            "api_retries": 0,
            "unreported_token_calls": 0,
            "accepted_decisions": 0,
            "give_ups": 0,
            "invalid_responses": 0,
            "executed_actions": 0,
            "token_usage": {},
            "retry_events": [],
            "last_take_action_cnt": 0,
            "step_limit": None,
        }
        self.run_summary["episodes"].append(self.episode_summary)
        self._write_summary()

    @staticmethod
    def _add_usage(target: dict[str, Any], usage: Any) -> None:
        if not isinstance(usage, Mapping):
            return
        for name, value in usage.items():
            if name.endswith("_tokens") and isinstance(value, (int, float)):
                target[name] = target.get(name, 0) + value

    def _record_api_response(self, response: Mapping[str, Any]) -> None:
        totals = self.run_summary["totals"]
        model_calls = max(1, int(response.get("model_calls", 1)))
        usage = response.get("usage")
        totals["codex_turns"] += 1
        totals["api_calls"] += model_calls
        self._add_usage(totals["token_usage"], usage)
        if not isinstance(usage, Mapping) or not usage:
            totals["unreported_token_calls"] += model_calls
        if self.episode_summary is not None:
            self.episode_summary["codex_turns"] += 1
            self.episode_summary["api_calls"] += model_calls
            self._add_usage(self.episode_summary["token_usage"], usage)
            if not isinstance(usage, Mapping) or not usage:
                self.episode_summary["unreported_token_calls"] += model_calls
        self._write_summary()

    def _record_api_error(
        self, error: CodexAPIError, *, retrying: bool, delay_s: float | None
    ) -> None:
        totals = self.run_summary["totals"]
        totals["codex_turns"] += 1
        totals["api_calls"] += 1
        totals["api_errors"] += 1
        totals["unreported_token_calls"] += 1
        if retrying:
            totals["api_retries"] += 1
        if self.episode_summary is not None:
            self.episode_summary["codex_turns"] += 1
            self.episode_summary["api_calls"] += 1
            self.episode_summary["api_errors"] += 1
            self.episode_summary["unreported_token_calls"] += 1
            self.episode_summary["last_error"] = str(error)
            if retrying:
                self.episode_summary["api_retries"] += 1
            else:
                self.episode_summary["status"] = "api_error"
                self.episode_summary["ended_at"] = datetime.now().astimezone().isoformat()
            self.episode_summary["retry_events"].append(
                {
                    "at": datetime.now().astimezone().isoformat(),
                    "error": str(error),
                    "status_code": error.status_code,
                    "retrying": retrying,
                    "delay_s": delay_s,
                }
            )
        self._write_summary()

    def _record_invalid_response(self, error: Exception) -> None:
        totals = self.run_summary["totals"]
        totals["invalid_responses"] += 1
        if self.episode_summary is not None:
            self.episode_summary["invalid_responses"] += 1
            self.episode_summary["last_validation_error"] = str(error)
        self._write_summary()

    def set_episode_context(
        self,
        *,
        task: str,
        instruction: str,
        video_path: str | None,
        task_recipe: str | None = None,
    ) -> None:
        if self.episode_summary is None:
            raise RuntimeError("reset_model must be called before GPT inference")
        recipe = str(task_recipe).strip() if task_recipe else build_task_recipe(
            task, instruction=instruction
        )
        self.task_recipe = recipe
        self.episode_summary.update(
            task=str(task),
            instruction=str(instruction),
            video_path=video_path,
            task_recipe=recipe,
        )
        start_episode = getattr(self.client, "start_episode", None)
        if callable(start_episode):
            start_episode(
                self.episode,
                str(task),
                str(instruction),
                task_recipe=recipe,
            )
        self._write_summary()

    def record_execution_feedback(self, feedback: Mapping[str, Any]) -> None:
        """Store compact host-side execution feedback for the next GPT turn."""
        compact = {
            key: feedback[key]
            for key in (
                "decision",
                "micro_steps",
                "take_action_delta",
                "native_success",
                "planner_rejected",
            )
            if key in feedback
        }
        self.last_execution_feedback = compact
        if self.accepted_history:
            self.accepted_history[-1]["execution"] = dict(compact)
        self._write_summary()

    def record_execution(
        self,
        *,
        success: bool,
        take_action_cnt: int,
        step_limit: int,
        status: str | None = None,
    ) -> None:
        if self.episode_summary is None:
            return
        totals = self.run_summary["totals"]
        totals["executed_actions"] += 1
        self.episode_summary["executed_actions"] += 1
        self.episode_summary["last_take_action_cnt"] = int(take_action_cnt)
        self.episode_summary["step_limit"] = int(step_limit)
        if success:
            self.episode_summary["status"] = "success"
            self.episode_summary["ended_at"] = datetime.now().astimezone().isoformat()
        elif status:
            self.episode_summary["status"] = status
            self.episode_summary["ended_at"] = datetime.now().astimezone().isoformat()
        self._write_summary()

    def record_stop(self, *, status: str, take_action_cnt: int, step_limit: int) -> None:
        if self.episode_summary is None:
            return
        self.episode_summary.update(
            status=status,
            ended_at=datetime.now().astimezone().isoformat(),
            last_take_action_cnt=int(take_action_cnt),
            step_limit=int(step_limit),
        )
        self._write_summary()

    def _history_for_replay(self) -> dict[str, Any]:
        if self.memory_summary is None:
            recent = list(self.accepted_history)
        else:
            recent = [
                record
                for record in self.accepted_history
                if int(record["decision"]) > self.memory_summary_through_decision
            ][-self.history_tail :]
        return {
            "summary_through_decision": self.memory_summary_through_decision,
            "stage_summary": self.memory_summary,
            "recent_actions": recent,
        }

    def _create_response(self, content: list[dict[str, Any]]) -> dict[str, Any]:
        return self.client.decide(
            content, ACTION_SCHEMA, history=self._history_for_replay()
        )

    def remaining_llm_calls(self) -> int:
        used = (
            int(self.episode_summary.get("api_calls", 0))
            if self.episode_summary is not None
            else 0
        )
        return max(0, self.max_llm_calls - used)

    def _require_llm_budget(self) -> None:
        if self.remaining_llm_calls() <= 0:
            raise LLMBudgetExceeded(
                f"episode LLM-call budget exhausted ({self.max_llm_calls})"
            )

    def _create_response_with_retry(
        self, content: list[dict[str, Any]]
    ) -> dict[str, Any]:
        for retry_index in range(len(self.transport_retry_delays_s) + 1):
            self._require_llm_budget()
            try:
                response = self._create_response(content)
            except CodexAPIError as exc:
                retrying = exc.retryable and retry_index < len(
                    self.transport_retry_delays_s
                )
                delay_s = (
                    self.transport_retry_delays_s[retry_index] if retrying else None
                )
                if retrying and exc.status_code == 429:
                    # Codex app-server rate-limit events often omit Retry-After
                    # and even the numeric HTTP status. Give Azure's TPM/RPM
                    # window enough time to recover before starting a new turn.
                    delay_s = max(float(delay_s or 0), 30.0 * (2**retry_index))
                self._record_api_error(exc, retrying=retrying, delay_s=delay_s)
                if not retrying:
                    raise
                recover = getattr(self.client, "recover", None)
                if callable(recover):
                    recover()
                print(
                    f"[GPT Direct] Codex error; retrying in {delay_s:g}s "
                    f"({retry_index + 1}/{len(self.transport_retry_delays_s)}): {exc}",
                    flush=True,
                )
                self.sleep_fn(delay_s)
                continue
            self._record_api_response(response)
            return response
        raise AssertionError("unreachable API retry state")

    def predict(
        self,
        observation: Mapping[str, Any],
        instruction: str,
        *,
        current_tcp: Mapping[str, Mapping[str, Any]] | None = None,
        world_frame: Mapping[str, Any] | None = None,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        current_eef = extract_current_eef(observation)
        request_id = uuid.uuid4().hex
        memory_update_requested = (
            (self.decision + 1) % self.summary_interval == 0
        )
        cameras = observation.get("observation", {})
        image_content = []
        image_meta = {}
        for camera_name in self.camera_names:
            camera = cameras.get(camera_name)
            if not isinstance(camera, Mapping) or "rgb" not in camera:
                if camera_name == "head_camera":
                    raise KeyError("GPT Direct requires head_camera RGB")
                continue
            data_url, metadata = encode_rgb(
                camera["rgb"], self.max_image_edge, self.jpeg_quality
            )
            save_image = getattr(self.client, "save_observation_image", None)
            if callable(save_image):
                saved_path = save_image(self.decision, camera_name, data_url)
                if saved_path is not None:
                    metadata["workspace_path"] = saved_path
            image_content.extend(
                [
                    {"type": "text", "text": f"Current {camera_name}:"},
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url, "detail": "high"},
                        "decision": self.decision,
                        "camera_name": camera_name,
                    },
                ]
            )
            image_meta[camera_name] = metadata

        state = {
            "request_id": request_id,
            "decision": self.decision,
            "current_eef": _compact_eef(current_eef),
            "current_tcp": _compact_tcp(current_tcp) if current_tcp is not None else None,
            "last_execution": self.last_execution_feedback,
            "budgets": {
                "llm_calls_remaining": self.remaining_llm_calls(),
                "environment_steps_remaining": getattr(
                    self, "environment_steps_remaining", None
                ),
            },
            "memory_update": {
                "requested": memory_update_requested,
                "summarize_through_decision": (
                    self.decision - 1 if memory_update_requested else None
                ),
                "max_chars": DEFAULT_MEMORY_MAX_CHARS,
            },
        }
        content = [
            {
                "type": "text",
                "text": "Choose the next direct action from this current state:\n"
                + json.dumps(state, separators=(",", ":")),
            },
            *image_content,
        ]

        started = time.monotonic()
        errors = []
        raw_text = ""
        response_id = None
        original_content = content
        for attempt in range(self.max_retries + 1):
            if attempt:
                content = original_content + [
                    {
                        "type": "text",
                        "text": (
                            "The previous response executed nothing because validation failed: "
                            f"{errors[-1]}. Return a corrected action for request_id={request_id}."
                        ),
                    }
                ]
            response = self._create_response_with_retry(content)
            response_id = response.get("id")
            try:
                raw_text = response["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise RuntimeError(
                    f"Codex returned an unexpected response: {response}"
                ) from exc
            try:
                payload = json.loads(raw_text)
                action, validated = validate_action(
                    payload,
                    request_id=request_id,
                    current_eef=current_eef,
                    max_translation_m=self.max_translation_m,
                    max_rotation_rad=self.max_rotation_rad,
                    memory_update_requested=memory_update_requested,
                )
                break
            except (json.JSONDecodeError, ActionValidationError, KeyError, TypeError) as exc:
                errors.append(str(exc))
                self._record_invalid_response(exc)
        else:
            if self.episode_summary is not None:
                self.episode_summary["status"] = "action_validation_failed"
                self.episode_summary["ended_at"] = datetime.now().astimezone().isoformat()
                self._write_summary()
            self._write_log(
                request_id,
                {
                    "status": "rejected",
                    "instruction": instruction,
                    "world_frame": world_frame,
                    "current_eef": current_eef,
                    "current_tcp": current_tcp,
                    "images": image_meta,
                    "response_id": response_id,
                    "raw_response": raw_text,
                    "errors": errors,
                },
            )
            raise ActionValidationError(
                f"GPT action remained invalid after {self.max_retries + 1} attempts: "
                + "; ".join(errors)
            )

        latency_ms = (time.monotonic() - started) * 1000.0
        metadata = {
            **validated,
            "model": self.model,
            "api_model": response.get("model", self.model),
            "response_id": response_id,
            "usage": response.get("usage"),
            "model_calls": response.get("model_calls", 1),
            "latency_ms": latency_ms,
            "attempts": len(errors) + 1,
        }
        context_refresh = getattr(self.client, "last_context_refresh", None)
        if isinstance(context_refresh, Mapping):
            metadata["context_refresh"] = dict(context_refresh)
        gave_up = validated["mode"] == "give_up"
        if validated["memory_update"] is not None:
            self.memory_summary = str(validated["memory_update"])
            self.memory_summary_through_decision = self.decision - 1
            if self.episode_summary is not None:
                self.episode_summary["memory_summary"] = self.memory_summary
                self.episode_summary[
                    "memory_summary_through_decision"
                ] = self.memory_summary_through_decision
        counter = "give_ups" if gave_up else "accepted_decisions"
        self.run_summary["totals"][counter] += 1
        if self.episode_summary is not None:
            self.episode_summary[counter] += 1
        self._write_log(
            request_id,
            {
                "status": "give_up" if gave_up else "accepted",
                "instruction": instruction,
                "world_frame": world_frame,
                "current_eef": current_eef,
                "current_tcp": current_tcp,
                "images": image_meta,
                "raw_response": raw_text,
                **metadata,
            },
        )
        self._write_summary()
        compact_target = None
        if validated["target"] is not None:
            compact_target = {
                arm: {
                    "p": np.round(validated["target"][arm]["position"], 4).tolist(),
                    "q": np.round(
                        validated["target"][arm]["quaternion_wxyz"], 4
                    ).tolist(),
                    "closed": validated["target"][arm]["gripper_closed"],
                }
                for arm in ARMS
            }
        self.accepted_history.append(
            {
                "decision": self.decision,
                "mode": validated["mode"],
                "reason": validated["reason"][:240],
                "target": compact_target,
            }
        )
        self.decision += 1
        if not gave_up and action is None:
            raise AssertionError("act response produced no action")
        return action, metadata

    def _write_log(self, request_id: str, record: dict[str, Any]) -> None:
        episode_dir = self.log_dir / f"episode_{max(self.episode, 0):04d}"
        episode_dir.mkdir(parents=True, exist_ok=True)
        path = episode_dir / f"decision_{self.decision:04d}_{request_id}.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        temp.replace(path)

    def _write_summary(self) -> None:
        run_path = self.log_dir / "run_summary.json"
        run_temp = run_path.with_suffix(".tmp")
        run_temp.write_text(
            json.dumps(self.run_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        run_temp.replace(run_path)
        if self.episode_summary is not None:
            episode_dir = self.log_dir / f"episode_{self.episode:04d}"
            episode_dir.mkdir(parents=True, exist_ok=True)
            episode_path = episode_dir / "episode_summary.json"
            episode_temp = episode_path.with_suffix(".tmp")
            episode_temp.write_text(
                json.dumps(self.episode_summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            episode_temp.replace(episode_path)
