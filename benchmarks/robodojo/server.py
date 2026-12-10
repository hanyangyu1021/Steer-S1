"""Serve canonical RoboDojo checkpoints using the current OpenWAM sync API."""
from __future__ import annotations

import argparse
import asyncio
import logging
import json
import os
import time
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks.robodojo.prompt_template import format_prompt_for_inference
from benchmarks.utils import eef20d_to_robodojo_link6_16d, robodojo_link6_to_eef20d


def _control_step(obs, fallback):
    """Use the simulator step when intermediate renders were skipped."""
    raw = obs.get("control_step") if isinstance(obs, dict) else None
    if raw is None:
        return fallback
    step = int(raw)
    if step < 0:
        raise ValueError("control_step must be nonnegative")
    return step


class RoboDojoPolicy:
    """XPolicyLab RPC surface. One simulator environment per server."""

    def __init__(self, server, chunk_size=32):
        self.server = server
        self.chunk_size = chunk_size
        self.obs = None
        self.env_idx = None
        self._history_enabled = bool(getattr(server, "history_enabled", False))
        self._observation_step = 0

    def reset(self):
        self.server.reset()
        self.obs = None
        self.env_idx = None
        self._observation_step = 0

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        if len(obs_list) != 1:
            raise ValueError("Launch this policy with --num_envs 1")
        obs = obs_list[0]
        if self._history_enabled and self.env_idx is not None and int(obs.get("env_idx", 0)) != self.env_idx:
            raise ValueError("Reset before switching the history-enabled RoboDojo environment")
        self.env_idx = int(obs.get("env_idx", 0))
        state = obs["state"]
        proprio = robodojo_link6_to_eef20d(
            state["left_ee_pose"], state["right_ee_pose"],
            state["left_ee_joint_state"], state["right_ee_joint_state"],
        )
        if proprio.shape != (20,) or not np.isfinite(proprio).all():
            raise ValueError("Expected finite canonical EEF20 proprioception")
        proprio[[9, 19]] = np.clip(proprio[[9, 19]], 0.0, 1.0)
        images = {}
        for camera, name in [("cam_head", "head_camera"),
                             ("cam_left_wrist", "left_wrist_camera"),
                             ("cam_right_wrist", "right_wrist_camera")]:
            rgb = np.asarray(obs["vision"][camera]["color"])
            if rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.dtype != np.uint8:
                raise ValueError(f"{camera}: expected decoded uint8 RGB, got {rgb.shape}/{rgb.dtype}")
            images[name] = Image.fromarray(np.ascontiguousarray(rgb[:, :, :3]))
        instruction = obs.get("instruction", obs.get("task_instruction"))
        if isinstance(instruction, (list, tuple, np.ndarray)):
            instruction = np.asarray(instruction).reshape(-1)[0]
        if isinstance(instruction, bytes):
            instruction = instruction.decode("utf-8")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Observation must include its task instruction")
        self.obs = {"images": images, "state": proprio.tolist(),
                    "prompt": format_prompt_for_inference(instruction)}
        if self._history_enabled:
            step = _control_step(obs, self._observation_step)
            self.obs["observation_step"] = step
            self.server.observe(self.obs)
            self._observation_step = step + 1

    def get_action(self):
        if self.obs is None:
            raise RuntimeError("Call update_obs before get_action")
        # Replan from the newest observation, including when chunk_size is shorter
        # than the model's horizon; no stale queue may cross a replan boundary.
        if self._history_enabled:
            self.server.reset_action_queue()
        else:
            self.server.reset()
        actions = []
        remaining = None
        for _ in range(self.chunk_size):
            result = self.server.predict(self.obs)
            next_remaining = result.get("actions_remaining")
            if type(next_remaining) is not int or next_remaining < 0:
                raise RuntimeError("Missing synchronous action queue boundary")
            if remaining is not None and next_remaining != remaining - 1:
                raise RuntimeError("Unexpected new chunk while draining action queue")
            remaining = next_remaining
            eef = np.asarray(result["action"], dtype=np.float32)
            if eef.shape != (20,) or not np.isfinite(eef).all():
                raise ValueError(f"Expected finite EEF20 action, got {eef.shape}")
            native = eef20d_to_robodojo_link6_16d(eef)
            native[[7, 15]] = np.clip(native[[7, 15]], 0.0, 1.0)
            actions.append({"left_ee_pose": native[:7], "left_ee_joint_state": native[7:8],
                            "right_ee_pose": native[8:15], "right_ee_joint_state": native[15:16]})
            if remaining == 0:
                break
        return actions

    def get_action_batch(self, env_idx_list=None):
        if env_idx_list is not None and list(np.asarray(env_idx_list).reshape(-1)) != [self.env_idx]:
            raise ValueError("Expected the single currently observed environment")
        return [self.get_action()]



class InProcessWAMClient:
    """The existing GPT visual controller can use the loaded WAM directly."""

    def __init__(self, server):
        self.server = server
        # PIL inputs are already supported by ObsPreprocessor. Avoid a lossless
        # PNG/base64 round trip when both sides live in this process.
        self.supports_pil_images = os.environ.get("ROBODOJO_INPROCESS_IMAGES", "1") != "0"
        print(f"[RoboDojo WAM] image_transport={'in-process PIL' if self.supports_pil_images else 'PNG/base64'}",
              flush=True)

    def ping(self):
        return {**self.server._ckpt_contract(), **self.server.capabilities()}

    def reset(self):
        self.server.reset()
        return {"type": "reset_ack"}

    def predict_once(self, payload):
        return self.server.predict(payload)

    def observe(self, payload):
        return self.server.observe(payload)

    def reset_action_queue(self):
        self.server.reset_action_queue()

    def close(self):
        pass  # The outer server owns the model's lifetime across tasks.



class RateLimitRetryClient:
    """Wait on the same observation when GPT is throttled; never emit fake actions."""

    def __init__(self, client, status_file, delay_s=300.0, sleep=time.sleep):
        self.client = client
        self.status_file = status_file
        self.delay_s = delay_s
        self.sleep = sleep

    def __getattr__(self, name):
        return getattr(self.client, name)

    def decide(self, *args, **kwargs):
        from benchmarks.robodojo.gpt.backend import GPTAPIError

        attempts = 0
        while True:
            try:
                result = self.client.decide(*args, **kwargs)
                if attempts:
                    self.status_file.write_text(json.dumps({"state": "recovered", "retries": attempts}) + "\n")
                return result
            except GPTAPIError as exc:
                if exc.status_code != 429:
                    raise
                attempts += 1
                self.status_file.write_text(json.dumps({
                    "state": "waiting_for_gpt_rate_limit", "retries": attempts,
                    "retry_delay_seconds": self.delay_s, "next_retry_unix": time.time() + self.delay_s,
                }, indent=2) + "\n")
                print(f"[GPT rate limit] 429; retrying same observation in {self.delay_s:g}s", flush=True)
                self.sleep(self.delay_s)
                recover = getattr(self.client, "recover", None)
                if callable(recover):
                    recover()


class TaskVisualPolicy:
    """Keep WAM loaded while giving each task its own GPT history and artifacts."""

    def __init__(self, wam, task_state_file, log_root, chunk_size, text_only_tasks=()):
        from benchmarks.robodojo.output_layout import RunLayout

        self.server = wam
        self.text_only_tasks = frozenset(text_only_tasks)
        self.wam = InProcessWAMClient(wam)
        self.task_state_file = task_state_file
        self.log_root = log_root
        self.guidance_ready_file = RunLayout.from_run_dir(log_root.parent).guidance_ready
        self.chunk_size = chunk_size
        self.task = None
        self.policy = None

    def reset(self):
        from benchmarks.robodojo.text_only import uses_visual_guidance

        task = json.loads(self.task_state_file.read_text())["task_name"]
        if task != self.task:
            if self.policy is not None and not isinstance(self.policy, RoboDojoPolicy):
                self.policy.close()
            if not uses_visual_guidance(task, self.text_only_tasks):
                # WAM gets the raw instruction without a GPT overlay.
                self.policy = RoboDojoPolicy(self.server, self.chunk_size)
                print(f"[GPT visual] task={task} text-only, no visual guidance", flush=True)
            else:
                from benchmarks.robodojo.gpt.visual_wam.online import create_policy
                from benchmarks.robodojo.output_layout import RunLayout
                import yaml

                config = yaml.safe_load((Path(__file__).parent / "gpt/visual_wam/deploy_policy.yml").read_text())
                chunk_size = self.chunk_size
                task_dir = RunLayout.from_run_dir(self.log_root.parent).gpt_task_dir(task)
                config.update(task_name=task, chunk_size=chunk_size,
                              gpt_log_dir=str(task_dir / f"attempt_{time.time_ns()}"))
                self.policy = create_policy(config, wam=self.wam)
                self.policy.planner.client = RateLimitRetryClient(
                    self.policy.planner.client, Path(config["gpt_log_dir"]) / "rate_limit_status.json")
                print(f"[GPT visual] task={task} chunk_size={chunk_size} artifacts={config['gpt_log_dir']}",
                      flush=True)
            self.task = task
        self.policy.reset()

    def update_obs(self, obs):
        self.policy.update_obs(obs)

    def update_obs_batch(self, obs_list):
        self.policy.update_obs_batch(obs_list)

    def _mark_guidance_ready(self):
        if isinstance(self.policy, RoboDojoPolicy):
            return
        if self.policy.episode_summary.get("accepted_guidance", 0):
            self.guidance_ready_file.touch()

    def get_action(self):
        actions = self.policy.get_action()
        self._mark_guidance_ready()
        return actions

    def get_action_batch(self, env_idx_list=None):
        actions = self.policy.get_action_batch(env_idx_list)
        self._mark_guidance_ready()
        return actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--ckpt-name", default=None,
                        help="Specific .safetensors filename inside --ckpt-dir (default: latest)")
    parser.add_argument("--robodojo-root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=19000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--denoise-steps", type=int, default=10)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--gpt-visual", action="store_true")
    parser.add_argument("--task-state-file", type=Path)
    parser.add_argument("--gpt-log-root", type=Path)
    args = parser.parse_args()
    if args.chunk_size < 1 or args.denoise_steps < 1:
        parser.error("chunk-size and denoise-steps must be positive")
    sys.path[:0] = [str(args.robodojo_root), str(args.robodojo_root / "XPolicyLab")]
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    from omegaconf import OmegaConf
    from steer_s1.deploy.server import _load_deploy_yaml, build_server_from_config

    training = OmegaConf.load(args.ckpt_dir / "config.yaml")
    if training.dataloader.action_frame != "canonical" or training.dataloader.action_mode != "eef":
        raise ValueError("This server requires a canonical EEF checkpoint")
    cfg = _load_deploy_yaml()
    cfg.inference.inference_mode = "sync"
    cfg.inference.denoise_mode = "sync"
    cfg.inference.denoise_steps = args.denoise_steps
    cfg.optimization.dit_cache.enabled = False
    cfg.optimization.compile.enabled = False
    cfg.optimization.decode_video = False
    logging.basicConfig(level=logging.INFO)
    wam = build_server_from_config(cfg, str(args.ckpt_dir), device="cuda:0", ckpt_name=args.ckpt_name)
    wam._init_policy()

    if args.gpt_visual:
        from benchmarks.robodojo.text_only import text_only_tasks

        policy = TaskVisualPolicy(wam, args.task_state_file, args.gpt_log_root, args.chunk_size,
                                  text_only_tasks=text_only_tasks(args.ckpt_dir))
    else:
        policy = RoboDojoPolicy(wam, args.chunk_size)
    server = PolicyServer(policy,
                          PolicyServerConfig(host=args.host, port=args.port, ws_ping_timeout_s=120))

    async def serve():
        await server.start()
        if args.ready_file:
            args.ready_file.write_text(f"{args.host}:{args.port}\n")
        await asyncio.Future()

    try:
        asyncio.run(serve())
    finally:
        wam.shutdown()
        if args.ready_file:
            args.ready_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
