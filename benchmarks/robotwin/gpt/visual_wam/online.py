"""RoboTwin policy: GPT visual planning → steerable WAM → environment feedback.

The WAM repository must be on PYTHONPATH. Only its light benchmark transport
and action-conversion utilities are imported in the simulator process.
"""

from __future__ import annotations

import base64
import json
import os
from typing import Any

import numpy as np

from benchmarks.robotwin.prompt_template import format_prompt_for_inference
from benchmarks.utils import WSPolicyClient, action_conversion, client
from ..backend import resolve_backend
from ..codex_backend import EFFORT, MODEL
from ..task_recipe import build_task_recipe
from ..visual.controller import GPTVisualController, LLMBudgetExceeded, _robotwin_wam_planner_prompt

def _trajectory_prefix(points, fraction):
    """Return the requested arc-length prefix while preserving two endpoints."""
    if points is None or fraction >= 1.0:
        return points
    values = np.asarray(points, dtype=np.float64)
    segment_lengths = np.linalg.norm(np.diff(values, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    total = float(cumulative[-1])
    if total <= 0.0:
        return [values[0].tolist(), values[-1].tolist()]
    cutoff = total * fraction
    segment = min(int(np.searchsorted(cumulative, cutoff, side="right") - 1), len(values) - 2)
    span = segment_lengths[segment]
    ratio = 0.0 if span <= 0.0 else (cutoff - cumulative[segment]) / span
    endpoint = values[segment] + ratio * (values[segment + 1] - values[segment])
    prefix = [*values[: segment + 1].tolist(), endpoint.tolist()]
    return prefix if len(prefix) >= 2 else [values[0].tolist(), endpoint.tolist()]


class GPTVisualWAMPolicy:
    def __init__(
        self,
        planner,
        wam,
        *,
        chunk_size=32,
        action_type="ee",
        action_frame="canonical",
        step_timeout_s=1800,
        trajectory_fraction=1.0,
        prompt_mode="bbox_traj",
    ):
        if int(chunk_size) <= 0:
            raise ValueError("chunk_size must be positive")
        if action_type not in {"ee", "qpos"}:
            raise ValueError("action_type must be 'ee' or 'qpos'")
        if action_frame not in action_conversion.ROBOTWIN_ACTION_FRAMES:
            raise ValueError(
                f"action_frame must be one of {action_conversion.ROBOTWIN_ACTION_FRAMES}, "
                f"got {action_frame!r}"
            )
        if not 0.0 < float(trajectory_fraction) <= 1.0:
            raise ValueError("trajectory_fraction must lie in (0, 1]")
        if prompt_mode not in {"bbox_traj", "bbox_only", "traj_only"}:
            raise ValueError("prompt_mode must be bbox_traj, bbox_only, or traj_only")
        self.planner = planner
        self.wam = wam
        self.chunk_size = int(chunk_size)
        self.action_type = action_type
        self.action_frame = action_frame
        self.step_timeout_s = int(step_timeout_s)
        self.trajectory_fraction = float(trajectory_fraction)
        self.prompt_mode = prompt_mode
        self._stopped = False

    @property
    def episode_summary(self):
        return self.planner.episode_summary

    def reset(self):
        capabilities = self.wam.ping()
        if capabilities.get("visual_prompt_version") != 2:
            raise RuntimeError("WAM server lacks visual_prompt v2; restart it from the updated Steer-S1 repository")
        if capabilities.get("inference_mode") != "sync":
            raise RuntimeError("GPT visual rollouts require WAM --inference-mode sync")
        if self.wam.reset().get("type") != "reset_ack":
            raise RuntimeError("WAM server did not acknowledge episode reset")
        self.planner.reset()
        self.planner.episode_summary["wam_trajectory_fraction"] = self.trajectory_fraction
        self.planner.episode_summary["wam_prompt_mode"] = self.prompt_mode
        self._stopped = False

    def record_stop(self, *, status, take_action_cnt, step_limit):
        if self.episode_summary is not None:
            self.episode_summary.update(
                take_action_cnt=int(take_action_cnt), step_limit=int(step_limit),
            )
            self.planner.finish_episode(status=status)
        self._stopped = True

    def close(self):
        self.wam.close()
        close = getattr(self.planner.client, "close", None)
        if callable(close):
            close()

    def _state(self, observation):
        if self.action_type == "qpos":
            state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
            expected = 14
        else:
            endpose = observation["endpose"]
            state = action_conversion.robotwin_endpose_to_eef20d(
                endpose["left_endpose"], endpose["right_endpose"],
                endpose["left_gripper"], endpose["right_gripper"],
                self.action_frame,
            )
            expected = 20
        if state.shape != (expected,) or not np.isfinite(state).all():
            raise ValueError(f"Expected finite {expected}D {self.action_type} proprio")
        return state.tolist()

    def _predict(self, observation, instruction, guidance=None):
        cameras = observation["observation"]
        payload = client.build_payload(
            head=client.encode_numpy_b64(cameras["head_camera"]["rgb"]),
            left_wrist=(client.encode_numpy_b64(cameras["left_camera"]["rgb"])
                        if cameras.get("left_camera", {}).get("rgb") is not None else None),
            right_wrist=(client.encode_numpy_b64(cameras["right_camera"]["rgb"])
                         if cameras.get("right_camera", {}).get("rgb") is not None else None),
            prompt=format_prompt_for_inference(instruction), state=self._state(observation),
        )
        if guidance is not None:
            payload["visual_prompt"] = {
                "camera": "head_camera", "target_bboxes": guidance["target_bboxes"],
                "coarse_trajectories": {
                    arm: _trajectory_prefix(points, self.trajectory_fraction)
                    for arm, points in guidance["coarse_trajectories"].items()
                },
            }
            if self.prompt_mode == "bbox_only":
                payload["visual_prompt"].update(
                    prompt_mode="bbox_only",
                    coarse_trajectories={"left": None, "right": None},
                )
            elif self.prompt_mode == "traj_only":
                payload["visual_prompt"].update(
                    prompt_mode="traj_only",
                    target_bboxes=[],
                )
        # Retrying an ambiguous obs could silently skip an action in the server buffer.
        response = self.wam.predict_once(payload)
        remaining = response.get("actions_remaining")
        if type(remaining) is not int or remaining < 0:
            raise RuntimeError("WAM response lacks a valid synchronous chunk boundary")
        action = np.asarray(response.get("action"), dtype=np.float32)
        expected = 20 if self.action_type == "ee" else 14
        if action.shape != (expected,) or not np.isfinite(action).all():
            raise ValueError(f"WAM must return finite {expected}D actions for action_type={self.action_type}; got {action.shape}")
        if guidance is not None:
            image = response.get("visual_prompt_image")
            if not isinstance(image, str):
                raise RuntimeError("WAM did not return the rendered visual prompt image")
            directory = self.planner.log_dir / f"episode_{self.planner.episode:04d}"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"decision_{self.planner.decision - 1:04d}_wam_input.png").write_bytes(
                base64.b64decode(image, validate=True)
            )
            (directory / f"decision_{self.planner.decision - 1:04d}_wam_guidance.json").write_text(
                json.dumps(payload["visual_prompt"], indent=2) + "\n", encoding="utf-8",
            )
        if self.action_type == "ee":
            action = action_conversion.eef20d_to_robotwin_ee16d(action, self.action_frame)
        if not np.isfinite(action).all():
            raise ValueError("WAM action conversion produced non-finite values")
        return action, remaining

    def _execute_chunk(self, task, observation, instruction, guidance, horizon, step_limit, chunk):
        current = observation
        remaining = None
        for index in range(horizon):
            if task.eval_success or task.take_action_cnt >= step_limit:
                break
            action, next_remaining = self._predict(
                current, instruction, guidance if index == 0 else None,
            )
            if remaining is not None and next_remaining != remaining - 1:
                raise RuntimeError("WAM chunk changed unexpectedly while executing guidance")
            remaining = next_remaining
            chunk["actions"].append(action.tolist())
            before = int(task.take_action_cnt)
            result = task.take_action(action, action_type=self.action_type)
            if result is False:
                chunk["planner_rejected"] = True
                break
            if int(task.take_action_cnt) <= before:
                raise RuntimeError("RoboTwin take_action made no step progress")
            chunk["executed_steps"] += 1
            if remaining == 0 or task.eval_success or task.take_action_cnt >= step_limit:
                break
            if index + 1 < horizon:
                current = task.get_obs()

    def step(self, task, observation):
        step_limit = int(task.step_lim)
        if self._stopped or task.take_action_cnt >= step_limit or task.eval_success:
            return
        instruction = str(task.get_instruction())
        task_name = str(getattr(task, "task_name", type(task).__name__))
        self.planner.set_episode_context(
            task=task_name, instruction=instruction,
            task_recipe=build_task_recipe(task_name, instruction=instruction),
        )
        start_step = int(task.take_action_cnt)
        horizon = min(self.chunk_size, step_limit - start_step)
        chunk = {
            "decision": self.planner.decision, "start_step": start_step,
            "requested_steps": horizon, "actions": [], "executed_steps": 0,
            "native_success": False, "planner_rejected": False, "end_step": start_step,
        }
        accepted = False
        try:
            guidance = self.planner.predict(
                observation, instruction, chunk_index=self.planner.decision,
                frame_index=start_step, camera_name="head_camera",
            )
            print(
                f"[GPT Visual WAM] decision={chunk['decision']} step={start_step} "
                f"mode={guidance['mode']} subtask={guidance['subtask']}", flush=True,
            )
            if guidance["mode"] == "complete":
                chunk["feedback"] = (
                    "You reported complete, but the environment has not confirmed success. "
                    "No actions were executed for this decision. The task may look close "
                    "to complete; reassess the current image and recent execution, and "
                    "return guide with a small, purposeful adjustment toward the task goal. "
                    "Do not assume which condition is missing or simply repeat complete."
                )
                self.planner.record_wam_chunk(chunk=chunk)
                print(
                    "[GPT Visual WAM] complete not confirmed by environment; "
                    "requesting further guidance", flush=True,
                )
                return
            if guidance["mode"] == "give_up":
                # Giving up never ends the episode while steps remain: WAM runs
                # one unguided chunk from the current view and GPT is asked again.
                summary = self.episode_summary
                summary["give_up_overrides"] = int(summary.get("give_up_overrides", 0)) + 1
                chunk["unguided_fallback"] = True
                chunk["feedback"] = (
                    "You returned give_up, but giving up is disabled while environment steps "
                    "remain. Instead, WAM executed this chunk without visual guidance from the "
                    "current view. Reassess the new image and return guide. If the target is "
                    "hidden or occluded, guide the occluding arm away or move toward the "
                    "target's last known location so it becomes visible again."
                )
                if self.wam.reset().get("type") != "reset_ack":
                    raise RuntimeError("WAM server did not acknowledge chunk reset")
                print("[GPT Visual WAM] give_up overridden; executing an unguided WAM chunk", flush=True)
            accepted = True
            self._execute_chunk(
                task, observation, instruction,
                None if guidance["mode"] == "give_up" else guidance,
                horizon, step_limit, chunk,
            )
        except LLMBudgetExceeded as exc:
            self.record_stop(
                status="llm_call_budget_exhausted",
                take_action_cnt=task.take_action_cnt, step_limit=step_limit,
            )
            print(f"[GPT Visual WAM] ending episode: {exc}", flush=True)
            task.take_action_cnt = step_limit  # normal harness termination, not success
            return
        except Exception as exc:
            self.planner.record_error(chunk_index=chunk["decision"], error=exc)
            self.record_stop(status="runtime_error", take_action_cnt=task.take_action_cnt, step_limit=step_limit)
            raise
        finally:
            if accepted:
                chunk.update(native_success=bool(task.eval_success), end_step=int(task.take_action_cnt))
                self.planner.record_wam_chunk(chunk=chunk)
                print(
                    f"[GPT Visual WAM] executed={chunk['executed_steps']}/{horizon} "
                    f"success={chunk['native_success']} rejected={chunk['planner_rejected']}",
                    flush=True,
                )
        if task.eval_success or task.take_action_cnt >= step_limit:
            self.record_stop(
                status="success" if task.eval_success else "environment_step_limit_exhausted",
                take_action_cnt=task.take_action_cnt, step_limit=step_limit,
            )


def get_model(usr_args: dict[str, Any]) -> GPTVisualWAMPolicy:
    model_name = os.environ.get("GPT_MODEL", MODEL)
    gpt_backend = resolve_backend(
        os.environ.get("GPT_BACKEND") or usr_args.get("gpt_backend"),
        model=model_name,
    )
    planner = GPTVisualController(
        model=model_name,
        base_url=os.environ.get("OPENAI_BASE_URL") or usr_args.get("gpt_base_url"),
        reasoning_effort=os.environ.get("GPT_REASONING_EFFORT", EFFORT),
        codex_bin=os.environ.get("CODEX_BIN") or usr_args.get("gpt_codex_bin", "codex"),
        gpt_backend=gpt_backend,
        skill_root=usr_args.get("gpt_skill_root"),
        timeout_s=float(usr_args.get("gpt_timeout_s", 900)),
        live_image_window=int(usr_args.get("gpt_live_image_window", 8)),
        visual_replay_images=int(usr_args.get("gpt_visual_replay_images", 2)),
        replay_visual_history=True,
        history_window=int(usr_args.get("gpt_history_window", 8)),
        max_retries=int(usr_args.get("gpt_max_retries", 2)),
        max_llm_calls=int(usr_args.get("gpt_max_llm_calls", 60)),
        max_image_edge=int(usr_args.get("gpt_max_image_edge", 768)),
        jpeg_quality=int(usr_args.get("gpt_jpeg_quality", 90)),
        log_dir=usr_args.get("gpt_log_dir"),
        planner_prompt_builder=_robotwin_wam_planner_prompt,
    )
    wam = WSPolicyClient(
        f"ws://{usr_args.get('wam_host', '127.0.0.1')}:{int(usr_args.get('wam_port', 8848))}",
        timeout=float(usr_args.get("wam_timeout_s", 300)),
    )
    return GPTVisualWAMPolicy(
        planner, wam, chunk_size=int(usr_args.get("chunk_size", 32)),
        action_type=usr_args.get("action_type", "ee"),
        action_frame=usr_args.get("action_frame", "canonical"),
        step_timeout_s=int(usr_args.get("step_timeout_s", 1800)),
        trajectory_fraction=float(usr_args.get("wam_trajectory_fraction", 1.0)),
        prompt_mode=usr_args.get("wam_prompt_mode", "bbox_traj"),
    )


def reset_model(model):
    model.reset()


def eval(TASK_ENV, model, observation, action_type="ee", use_prior=False):
    if action_type != model.action_type:
        raise ValueError("RoboTwin action_type must match the WAM policy configuration")
    model.step(TASK_ENV, observation)
