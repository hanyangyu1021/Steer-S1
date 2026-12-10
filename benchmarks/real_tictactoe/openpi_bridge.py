"""OpenPI-protocol front end for the real tic-tac-toe WAM.

The xtrainer2 ROS2 client (``launch.sh probe|eval``) speaks OpenPI: msgpack over a
websocket, a metadata frame on connect, then ``{images, state, prompt, request_id}``
-> ``{actions: (32, 16), request_id}``. This bridge decides the subtask and guidance
(GPT planner + snapped boxes/trajectory) and asks the SteerableWAM policy server
(started with ``--return-chunk``) for the chunk. ``--controller gpt`` asks GPT again
after every chunk (agent.py); ``--controller harness`` runs the proprioceptive state
machine of game.py.

GPT calls take seconds while the client waits at most 3 s, so the planner runs on a
worker thread. A request that arrives while a planner call is still running gets a
chunk holding the current pose; the WAM is asked only once the subtask is known. The
client's prompt is ignored: the WAM gets the planner's subtask.

    python -m benchmarks.real_tictactoe.openpi_bridge --env-file vlm.env \\
        --ckpt-dir <run dir> --wam-url ws://127.0.0.1:5929 --port 5909
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import hashlib
import http
import json
import logging
import math
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from pathlib import Path

import cv2
import msgpack
import numpy as np

from benchmarks.utils.transport import WSPolicyClient
from benchmarks.utils.xtrainer_openpi import openpi_obs_to_wam_payload, wam_action_to_openpi

from .agent import AGENT_PROMPT, GptAgent
from .game import Proprio, TicTacToeHarness
from .offline_eval import right_tcp_pixels
from .offline_replay import X_RED_PX
from .recipe import OBSERVE, PICK, geometry
from .vlm import SYSTEM_PROMPT, TicTacToePlanner, load_env_file

logger = logging.getLogger("tictactoe_bridge")

HORIZON = 32
# Planner and TCP projection constants are for the 848x480 training frames.
FRAME_SIZE = (848, 480)
OPENPI_GRIPPER_MAX_M = 0.095
HARNESS_GRIPPER_MAX_M = 0.09
MAX_TRAJECTORY_POINTS = 12

# What bridge.check_metadata on the robot requires. "task" stays pack_phone because the
# client only knows that task; its prompt is replaced by the harness subtask.
METADATA = {
    "env": "xtrainer2", "protocol_version": "sego_pi_xtrainer2_v1",
    "camera_order": ["cam_high", "cam_left_wrist", "cam_right_wrist"],
    "state_dim": 16, "action_dim": 16, "model_state_dim": 32, "model_action_dim": 32,
    "action_horizon": HORIZON, "policy_rate_hz": 10, "robot_quaternion_format": "xyzw",
    "pose_frame": "TorsoEE", "action_type": "absolute_ee_pose", "image_format": "HWC_RGB_uint8",
    "server_normalizes_state": True, "depth_condition_source": "none", "task": "pack_phone",
    "quaternion_output": "unit_norm_sign_continuous",
}


def _pack_array(obj):
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=_pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array)


def fingerprints(ckpt_dir: Path) -> dict:
    """Stable 64-hex ids for the client's fingerprint check, cheap enough to compute per start.

    The checkpoint id hashes config.yaml with the weight file's name, size and mtime
    instead of its 25 GB of bytes.
    """
    weights = sorted(ckpt_dir.glob("*.safetensors"))[-1]
    stat = weights.stat()
    checkpoint = hashlib.sha256((ckpt_dir / "config.yaml").read_bytes())
    checkpoint.update(f"{weights.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    statistics = hashlib.sha256((ckpt_dir / "normalization_stats.npy").read_bytes())
    return {"checkpoint_fingerprint": checkpoint.hexdigest(), "statistics_fingerprint": statistics.hexdigest()}


def visual_prompt(guidance: dict | None) -> dict | None:
    """Harness guidance (848x480 head pixels) -> the policy server's normalized visual_prompt."""
    if guidance is None:
        return None
    boxes = []
    for _, box in guidance["boxes_normalized"]:
        box = np.clip(np.asarray(box, np.float64), 0.0, 1.0)
        if box[2] > box[0] and box[3] > box[1]:
            boxes.append(box.round(4).tolist())
    path = guidance.get("right_trajectory_px")
    if path is not None:
        path = np.asarray(path, np.float64) / FRAME_SIZE
        if len(path) > MAX_TRAJECTORY_POINTS:
            keep = np.linspace(0, len(path) - 1, MAX_TRAJECTORY_POINTS).round().astype(int)
            path = path[keep]
        path = path.round(4).tolist() if len(path) >= 2 else None
    if not boxes and path is None:
        return None
    mode = "bbox_traj" if boxes and path else "bbox_only" if boxes else "traj_only"
    return {"camera": "head_camera", "prompt_mode": mode, "target_bboxes": boxes,
            "coarse_trajectories": {"left": None, "right": path}}


def canvas_slots(ckpt_dir: Path) -> dict:
    """(width, height) of each camera's slot in the checkpoint's T-shape canvas."""
    import yaml

    loader = yaml.safe_load((ckpt_dir / "config.yaml").read_text())["dataloader"]
    width, height = int(loader["width"]), int(loader["height"])
    top = int(round(height * 2 / 3))
    head, left, right = loader["camera_layout"]
    return {head: (width, top), left: (width // 2, height - top), right: (width - width // 2, height - top)}


def slot_resize(rgb: np.ndarray, size: tuple) -> np.ndarray:
    """Training decodes each camera straight to its slot with LANCZOS (video_io.decode_video_frames);
    doing the same here leaves the server's BILINEAR slot resize a no-op."""
    from PIL import Image

    return np.asarray(Image.fromarray(rgb).resize(size, Image.LANCZOS))


def continuous_quaternions(actions: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Flip each xyzw quaternion onto the hemisphere of the previous step, starting from the state."""
    actions = actions.copy()
    for offset in (3, 11):
        previous = state[offset:offset + 4]
        for row in actions:
            if np.dot(row[offset:offset + 4], previous) < 0:
                row[offset:offset + 4] *= -1
            previous = row[offset:offset + 4]
    return actions


class Session:
    """One robot connection: a fresh game and a fresh WAM episode."""

    def __init__(self, args, planner, log_dir: Path):
        self.args = args
        self.planner = planner
        self.wam = WSPolicyClient(args.wam_url, timeout=args.wam_timeout)
        self.wam.reset()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="planner")
        self.harness = None
        self.agent = (GptAgent(planner, args.reasoning_effort, log_dir / "planner_images")
                      if args.controller == "gpt" else None)
        self.pending = None
        self.frame = 0
        self.last_poll = -math.inf
        self.logged_calls = 0
        self.slots = canvas_slots(args.ckpt_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.requests_log = open(log_dir / "requests.jsonl", "a", encoding="utf-8")
        self.calls_log = open(log_dir / "planner_calls.jsonl", "a", encoding="utf-8")
        period = args.control_period_s
        self.lookback_frames = max(1, round(1.0 / period))
        self.retreat_frames = max(1, math.ceil(1.3 / period))

    def close(self):
        self.worker.shutdown(wait=False, cancel_futures=True)
        self.wam.close()
        self.requests_log.close()
        self.calls_log.close()

    def _new_harness(self, head_bgr: np.ndarray) -> bool:
        corners = geometry.detect_board(head_bgr)
        if corners is None:
            return False
        self.harness = TicTacToeHarness(self.planner, corners, X_RED_PX)
        self.harness.lookback_frames = self.lookback_frames
        self.harness.retreat_frames = self.retreat_frames
        self.harness.grasp_floor_cm = 0.0
        logger.info("board found: %s", np.round(corners, 1).tolist())
        return True

    def _advance_planner(self, head_bgr, wrist_bgr, proprio) -> bool:
        """Submit one harness step if idle; True when the harness is idle afterwards."""
        if self.pending is not None and not self.pending.done():
            return False
        if self.pending is not None:
            if self.pending.exception() is not None:
                logger.error("planner step failed: %s", self.pending.exception())
            self._flush_calls()
        now = time.monotonic()
        poll = self.harness.subtask == OBSERVE and now - self.last_poll >= self.args.poll_interval_s
        if poll:
            self.last_poll = now
        self.pending = self.worker.submit(self.harness.step, self.frame, head_bgr, wrist_bgr, proprio, poll)
        self.frame += 1
        wait_futures([self.pending], timeout=self.args.plan_wait_s)
        if not self.pending.done():
            return False
        self._flush_calls()
        return True

    def _advance_agent(self, head_bgr, wrist_bgr, proprio) -> tuple[bool, dict | None]:
        """The robot holds while GPT decides; each decision drives exactly one chunk."""
        if self.pending is None:
            self.pending = self.worker.submit(self.agent.step, self.frame, head_bgr, wrist_bgr, proprio)
            self.frame += 1
            wait_futures([self.pending], timeout=self.args.plan_wait_s)
        if not self.pending.done():
            return False, None
        future, self.pending = self.pending, None
        self._flush_calls()
        if future.exception() is not None:
            logger.error("planner call failed: %s", future.exception())
            return False, None
        return True, future.result()

    def _flush_calls(self):
        calls = (self.agent or self.harness).calls
        for call in calls[self.logged_calls:]:
            self.calls_log.write(json.dumps(call, ensure_ascii=False, default=str) + "\n")
            logger.info("planner [%s] %.1fs -> %s cell %s: %s", call["reason"], call.get("latency_s", -1),
                        call["decision"]["subtask"], call["decision"]["target_cell"], call["decision"]["reason"])
        self.logged_calls = len(calls)
        self.calls_log.flush()

    def infer(self, obs: dict) -> dict:
        started = time.monotonic()
        images = {}
        for name in METADATA["camera_order"]:
            image = np.asarray(obs["images"][name])
            if image.shape[:2] != FRAME_SIZE[::-1]:
                image = cv2.resize(image, FRAME_SIZE, interpolation=cv2.INTER_AREA)
            images[name] = np.ascontiguousarray(image)
        state = np.asarray(obs["state"], np.float64).reshape(16)
        head_bgr = np.ascontiguousarray(images["cam_high"][..., ::-1])
        # training_view rotated the right wrist 180; the planner wants fingers at the bottom.
        wrist_bgr = np.ascontiguousarray(images["cam_right_wrist"][::-1, ::-1, ::-1])
        proprio = Proprio(opening=float(state[15]) * OPENPI_GRIPPER_MAX_M / HARNESS_GRIPPER_MAX_M,
                          z_m=float(state[10]), tcp_px=right_tcp_pixels(state[None])[0])

        status, subtask, guidance = "hold", None, None
        if self.agent is not None:
            ready, guidance = self._advance_agent(head_bgr, wrist_bgr, proprio)
            if ready:
                subtask = self.agent.subtask
            else:
                status = "planning"
        elif self.harness is None and not self._new_harness(head_bgr):
            status = "no_board"
        elif self._advance_planner(head_bgr, wrist_bgr, proprio):
            subtask, guidance = self.harness.subtask, self.harness.guidance
        else:
            status = "planning"

        wam_ms = None
        execute_steps = HORIZON
        # The harness counts requests as fixed control periods, so only the GPT controller
        # shortens chunks.
        gpt = self.agent is not None
        if gpt and (subtask is None or subtask == OBSERVE):
            # No WAM and no motion: empty chunk. A 1-step "hold" at the noisy observed
            # state was making the EE jitter while GPT thinks; re-observe instead.
            actions = np.tile(state, (HORIZON, 1))
            execute_steps = 0
            status = "observe" if subtask == OBSERVE else status
        else:
            if gpt and subtask == PICK:
                execute_steps = self.args.pick_steps
            status = "wam"
            slotted = {name: slot_resize(image, self.slots[name]) for name, image in images.items()}
            payload = openpi_obs_to_wam_payload({"images": slotted, "state": state}, prompt=subtask)
            prompt = visual_prompt(guidance) if subtask != OBSERVE else None
            if prompt is not None:
                payload["visual_prompt"] = prompt
            wam_started = time.monotonic()
            result = self.wam.predict(payload)
            wam_ms = round((time.monotonic() - wam_started) * 1000, 1)
            if "actions" not in result:
                raise RuntimeError("WAM server returned one action; start it with --return-chunk")
            actions = continuous_quaternions(wam_action_to_openpi(np.asarray(result["actions"])), state)
            if actions.shape != (HORIZON, 16):
                raise RuntimeError(f"WAM chunk is {actions.shape}, expected ({HORIZON}, 16); "
                                   "start the WAM server with --inference-horizon 32")

        latency_ms = round((time.monotonic() - started) * 1000, 1)
        memory = self.agent or self.harness
        record = {"request_id": obs.get("request_id"), "time": time.time(), "status": status,
                  "subtask": subtask, "execute_steps": execute_steps, "frame": self.frame, "latency_ms": latency_ms, "wam_ms": wam_ms,
                  "board": None if memory is None else "".join(c or "." for c in memory.board),
                  "guidance": None if subtask in (None, OBSERVE) else guidance,
                  "state": np.round(state, 4).tolist()}
        self.requests_log.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self.requests_log.flush()
        logger.info("request %s: %s %s board=%s %.0f ms", record["request_id"], status, subtask or "-",
                    record["board"], latency_ms)
        return {"actions": actions.astype(np.float32), "request_id": obs.get("request_id"),
                "execute_steps": execute_steps,
                "status": status, "subtask": subtask or ""}


def warmup(wam: WSPolicyClient) -> None:
    """Compile both request shapes (guided and plain) before the robot's 3 s timeout applies."""
    images = {name: np.zeros((*FRAME_SIZE[::-1], 3), np.uint8) for name in METADATA["camera_order"]}
    state = np.zeros(16)
    state[[6, 14, 7, 15]] = 1.0
    guidance = {"boxes_normalized": [("piece", [0.5, 0.6, 0.55, 0.68])],
                "right_trajectory_px": [[420, 220], [450, 300], [430, 260]]}
    for prompt in (visual_prompt(guidance), None):
        payload = openpi_obs_to_wam_payload({"images": images, "state": state}, prompt=OBSERVE)
        if prompt is not None:
            payload["visual_prompt"] = prompt
        started = time.monotonic()
        result = wam.predict(payload)
        if "actions" not in result:
            raise RuntimeError("WAM server returned one action; start it with --return-chunk")
        logger.info("WAM warmup (%s): %.1fs", "guided" if prompt else "plain", time.monotonic() - started)
    wam.reset()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt-dir", type=Path, required=True, help="run dir with config.yaml and stats")
    parser.add_argument("--wam-url", default="ws://127.0.0.1:5929")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5909)
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--model", default=None, help="override GPT_MODEL / VLM_MODEL")
    parser.add_argument("--vlm-proxy", default=None,
                        help="HTTP(S) proxy for GPT calls, overriding the env file (e.g. an ssh -R tunnel)")
    parser.add_argument("--control-period-s", type=float, default=3.2,
                        help="harness only: seconds between client requests (--steps-per-chunk / --policy-hz)")
    parser.add_argument("--poll-interval-s", type=float, default=1.6, help="harness only: GPT poll period while observing")
    parser.add_argument("--controller", choices=("gpt", "harness"), default="gpt",
                        help="gpt: GPT decides after every chunk; harness: proprioceptive state machine")
    parser.add_argument("--reasoning-effort", default="low",
                        help="reasoning_effort for every GPT call (sol: low/medium/high/xhigh)")
    parser.add_argument("--pick-steps", type=int, default=24,
                        help="steps the client executes from a pick chunk (clients honouring execute_steps)")
    parser.add_argument("--plan-wait-s", type=float, default=2.0,
                        help="how long a request waits for GPT before returning an empty chunk "
                             "(must stay under the client's 3 s request timeout)")
    parser.add_argument("--wam-timeout", type=float, default=60.0)
    parser.add_argument("--vlm-timeout", type=float, default=60.0)
    parser.add_argument("--log-dir", type=Path, default=Path("logs/real_tictactoe_bridge"))
    return parser


async def serve(args, planner, metadata: dict):
    import websockets.asyncio.server

    def health(connection, request):
        if request.path == "/healthz":
            return connection.respond(http.HTTPStatus.OK, "OK\n")
        return None

    async def handler(websocket):
        logger.info("client %s connected", websocket.remote_address)
        log_dir = args.log_dir / time.strftime("%Y%m%d-%H%M%S")
        session = await asyncio.to_thread(Session, args, planner, log_dir)
        logger.info("logging to %s", log_dir)
        try:
            await websocket.send(packb(metadata))
            async for message in websocket:
                try:
                    obs = unpackb(message)
                    if not isinstance(obs, dict) or "images" not in obs:
                        await websocket.send(packb({}))
                        continue
                    result = await asyncio.to_thread(session.infer, obs)
                    await websocket.send(packb(result))
                except Exception:
                    logger.exception("request failed")
                    await websocket.send(traceback.format_exc())
                    await websocket.close(code=1011, reason="Internal server error. Traceback in previous frame.")
                    break
        except websockets.ConnectionClosed:
            pass
        finally:
            logger.info("client %s disconnected", websocket.remote_address)
            await asyncio.to_thread(session.close)

    async with websockets.asyncio.server.serve(handler, args.host, args.port, compression=None,
                                               max_size=None, process_request=health) as server:
        logger.info("OpenPI bridge on ws://%s:%d -> WAM %s", args.host, args.port, args.wam_url)
        await server.serve_forever()


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.vlm_proxy:
        for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            os.environ[key] = args.vlm_proxy
    if args.env_file is not None:
        load_env_file(args.env_file)
    planner = TicTacToePlanner(model=args.model, timeout_s=args.vlm_timeout, retries=2,
                               system_prompt=AGENT_PROMPT if args.controller == "gpt" else SYSTEM_PROMPT)
    with WSPolicyClient(args.wam_url, timeout=600) as wam:
        pong = wam.ping()
        logger.info("WAM server: %s", {k: pong.get(k) for k in ("inference_mode", "visual_prompt_version")})
        warmup(wam)
    metadata = {**METADATA, **fingerprints(args.ckpt_dir)}
    logger.info("export OPENPI_CHECKPOINT_SHA256=%s", metadata["checkpoint_fingerprint"])
    logger.info("export OPENPI_STATISTICS_SHA256=%s", metadata["statistics_fingerprint"])
    asyncio.run(serve(args, planner, metadata))


if __name__ == "__main__":
    main()
