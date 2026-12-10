"""RoboDojo head-camera GPT planner for online WAM execution."""

from __future__ import annotations

import base64
import json
from copy import deepcopy
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping

import cv2
import numpy as np

from ..backend import CodexAPIError, create_gpt_client, resolve_backend
from ..codex_backend import EFFORT, MODEL
from ..image_utils import encode_rgb
from .guidance import (
    ROBODOJO_GUIDANCE_SCHEMA,
    GuidanceValidationError,
    validate_robodojo_guidance,
)


class LLMBudgetExceeded(RuntimeError):
    """The episode exhausted its configured GPT-call budget."""


GuidanceValidator = Callable[..., dict[str, Any]]
PlannerPromptBuilder = Callable[[Mapping[str, Any], str, int], str]

_TSHAPE_WIDTH = 640
_TSHAPE_HEIGHT = 768
_TSHAPE_HEAD_HEIGHT = 512


def _validate_tshape_locations(guidance: Mapping[str, Any]) -> None:
    """Validate head-panel locations without changing full-mosaic coordinates."""
    bottom = _TSHAPE_HEAD_HEIGHT / _TSHAPE_HEIGHT
    boxes = (box for box in guidance["target_bboxes"] if box is not None)
    endpoints = (
        point
        for points in guidance["coarse_trajectories"].values() if points is not None
        for point in (points[0], points[-1])
    )
    if any(box[3] > bottom for box in boxes) or any(p[1] > bottom for p in endpoints):
        raise GuidanceValidationError(
            "T-shape bbox and trajectory endpoints must be in the HEAD panel "
            "(full-image y in [0, 2/3]), never wrist panels"
        )


class GPTVisualController:
    """Persistent GPT visual planner with JSON and overlay debug logs."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str | None,
        api_key: str | None = None,
        reasoning_effort: str | None = None,
        codex_bin: str = "codex",
        gpt_backend: str | None = None,
        client: Any | None = None,
        timeout_s: float = 900.0,
        live_image_window: int = 8,
        visual_replay_images: int = 4,
        max_retries: int = 2,
        retry_delays_s: tuple[float, ...] | list[float] = (60.0,),
        max_llm_calls: int = 30,
        max_image_edge: int = 768,
        jpeg_quality: int = 90,
        log_dir: str | os.PathLike[str] | None = None,
        sleep_fn: Any = time.sleep,
        skill_root: str | os.PathLike[str] | None = None,
        guidance_schema: Mapping[str, Any] | None = None,
        guidance_validator: GuidanceValidator = validate_robodojo_guidance,
        planner_prompt_builder: PlannerPromptBuilder,
        episode_schema: str = "robodojo.gpt_visual_wam.episode.v1",
        lock_bbox_count: bool = True,
        replay_visual_history: bool = False,
        vlm_image_layout: str = "separate",
    ) -> None:
        self.gpt_backend = resolve_backend(gpt_backend, model=model)
        if self.gpt_backend == "responses" and reasoning_effort != EFFORT:
            raise ValueError(
                f"GPT Visual requires reasoning effort {EFFORT}"
            )
        if self.gpt_backend == "codex" and reasoning_effort != EFFORT:
            raise ValueError(f"GPT Visual Codex requires reasoning effort {EFFORT}")
        if max_retries < 0 or max_llm_calls <= 0:
            raise ValueError("retry count must be non-negative and call budget positive")
        if max_image_edge <= 0 or not 1 <= jpeg_quality <= 100:
            raise ValueError("invalid image encoding settings")
        if not retry_delays_s:
            raise ValueError("retry_delays_s must not be empty")

        if log_dir is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_dir = Path("eval_result") / "gpt_visual_logs" / f"{stamp}_{os.getpid()}"
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if skill_root is None:
            skill_root = Path(__file__).parent / "skills" / "robodojo-visual-wam"
        self.guidance_schema = deepcopy(guidance_schema or ROBODOJO_GUIDANCE_SCHEMA)
        self.guidance_validator = guidance_validator
        self.planner_prompt_builder = planner_prompt_builder
        self.episode_schema = str(episode_schema)
        self.lock_bbox_count = lock_bbox_count
        # Stateless API backends need prior images included explicitly.
        self.visual_replay_count = (
            int(visual_replay_images) if replay_visual_history and self.gpt_backend != "codex" else 0
        )
        self.visual_history: list[list[dict[str, Any]]] = []
        if vlm_image_layout not in {"separate", "tshape"}:
            raise ValueError("vlm_image_layout must be separate or tshape")
        self.vlm_image_layout = vlm_image_layout
        if self.vlm_image_layout == "tshape":
            if "coordinate_frame" not in self.guidance_schema["required"]:
                self.guidance_schema["required"].append("coordinate_frame")
            self.guidance_schema["properties"]["coordinate_frame"] = {
                "type": "string", "enum": ["vlm_tshape"],
                "description": "Coordinates normalized over the entire 640x768 input mosaic.",
            }

        if client is None:
            client = create_gpt_client(
                self.gpt_backend,
                api_key=api_key or os.environ.get("OPENAI_API_KEY", ""),
                base_url=base_url or os.environ.get("OPENAI_BASE_URL", ""),
                run_dir=self.log_dir,
                skill_root=Path(skill_root),
                timeout_s=timeout_s,
                codex_bin=codex_bin,
                live_image_window=live_image_window,
                visual_replay_images=visual_replay_images,
                model=model,
            )
        self.client = client
        self.model = model
        self.reasoning_effort = None if self.gpt_backend == "chat" else reasoning_effort
        self.max_retries = int(max_retries)
        self.retry_delays_s = tuple(float(value) for value in retry_delays_s)
        self.max_llm_calls = int(max_llm_calls)
        self.max_image_edge = int(max_image_edge)
        self.jpeg_quality = int(jpeg_quality)
        self.sleep_fn = sleep_fn

        self.episode = -1
        self.decision = 0
        self.api_calls = 0
        self.history: list[dict[str, Any]] = []
        self.bbox_count: int | None = None
        self.episode_summary: dict[str, Any] | None = None

    def reset(self) -> None:
        if self.episode_summary is not None and self.episode_summary["status"] == "running":
            self.episode_summary["status"] = "reset_before_finish"
            self.episode_summary["ended_at"] = datetime.now().astimezone().isoformat()
            self._write_summary()
        reset_episode = getattr(self.client, "reset_episode", None)
        if callable(reset_episode):
            reset_episode()
        self.episode += 1
        self.decision = 0
        self.api_calls = 0
        self.history = []
        self.visual_history = []
        self.bbox_count = None
        self.episode_summary = {
            "schema": self.episode_schema,
            "gpt_backend": self.gpt_backend,
            "visual_replay_observations": self.visual_replay_count,
            "vlm_image_layout": self.vlm_image_layout,
            "episode": self.episode,
            "started_at": datetime.now().astimezone().isoformat(),
            "ended_at": None,
            "status": "running",
            "task": None,
            "instruction": None,
            "bbox_count": None,
            "api_calls": 0,
            "accepted_guidance": 0,
            "token_usage": {},
            "latency_ms": 0.0,
            "mode_counts": {"guide": 0, "complete": 0, "give_up": 0},
            "errors": [],
        }
        self._write_summary()

    def set_episode_context(
        self,
        *,
        task: str,
        instruction: str,
        task_recipe: str,
    ) -> None:
        assert self.episode_summary is not None
        if self.episode_summary["task"] is not None:
            return
        self.episode_summary.update(task=task, instruction=instruction)
        self.client.start_episode(
            self.episode,
            task,
            instruction,
            task_recipe=task_recipe,
        )
        self._write_summary()

    def _call_model(self, content: list[dict[str, Any]]) -> Mapping[str, Any]:
        last_error: CodexAPIError | None = None
        for attempt in range(self.max_retries + 1):
            if self.api_calls >= self.max_llm_calls:
                raise LLMBudgetExceeded(
                    f"episode GPT-call budget exhausted ({self.max_llm_calls})"
                )
            self.api_calls += 1
            assert self.episode_summary is not None
            self.episode_summary["api_calls"] = self.api_calls
            try:
                response = self.client.decide(
                    content,
                    self.guidance_schema,
                    history={"recent_guidance": self.history[-16:]},
                )
                usage = response.get("usage") if isinstance(response, Mapping) else None
                if isinstance(usage, Mapping):
                    totals = self.episode_summary["token_usage"]
                    for name, value in usage.items():
                        if name.endswith("_tokens") and isinstance(value, (int, float)):
                            totals[name] = totals.get(name, 0) + value
                self._write_summary()
                return response
            except CodexAPIError as exc:
                last_error = exc
                if not exc.retryable or attempt >= self.max_retries:
                    raise
                delay = self.retry_delays_s[min(attempt, len(self.retry_delays_s) - 1)]
                recover = getattr(self.client, "recover", None)
                if callable(recover):
                    recover()
                self.sleep_fn(delay)
        assert last_error is not None
        raise last_error

    def predict(
        self,
        observation: Mapping[str, Any],
        instruction: str,
        *,
        chunk_index: int,
        frame_index: int | None = None,
        camera_name: str = "head_camera",
        auxiliary_camera_names: tuple[str, ...] = (),
        reconsider: str | None = None,
        previous_execution: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        cameras = observation.get("observation", {})
        camera = cameras.get(camera_name)
        if not isinstance(camera, Mapping) or "rgb" not in camera:
            raise KeyError(f"GPT Visual requires observation.{camera_name}.rgb")
        rgb = np.asarray(camera["rgb"])
        data_url, image_meta = encode_rgb(
            rgb, self.max_image_edge, self.jpeg_quality
        )
        save_image = getattr(self.client, "save_observation_image", None)
        if callable(save_image):
            saved = save_image(self.decision, camera_name, data_url)
            if saved is not None:
                image_meta["workspace_path"] = saved

        request_id = uuid.uuid4().hex
        state = {
            "request_id": request_id,
            "decision": self.decision,
            "camera_name": camera_name,
            "coordinate_convention": (
                "normalized front-view coordinates; origin top-left; x right; y down"
            ),
            "episode_bbox_count": self.bbox_count,
            "execution_mode": "wam",
            "chunk_index": int(chunk_index),
            "environment_step": frame_index,
        }
        if previous_execution is not None:
            state["previous_execution"] = dict(previous_execution)
        if self.vlm_image_layout == "tshape":
            state.update(
                coordinate_frame="vlm_tshape",
                coordinate_convention=(
                    "Normalize over the ENTIRE 640x768 attached mosaic: x/640, y/768; "
                    "origin top-left, x right, y down. Locate targets and TCPs in "
                    "the HEAD panel only (0 <= y <= 2/3). Do not renormalize to "
                    "the head panel. History, overlay and WAM use this same frame."
                ),
            )
        content = [
            {
                "type": "text",
                "text": self.planner_prompt_builder(state, camera_name, int(chunk_index)),
            },
            {"type": "text", "text": f"Current {camera_name} (front view):"},
            {
                "type": "image_url",
                "image_url": {"url": data_url, "detail": "high"},
                "decision": self.decision,
                "camera_name": camera_name,
            },
        ]

        image_metadata = {camera_name: image_meta}
        for auxiliary_name in dict.fromkeys(auxiliary_camera_names):
            if auxiliary_name == camera_name:
                continue
            auxiliary = cameras.get(auxiliary_name)
            if not isinstance(auxiliary, Mapping) or "rgb" not in auxiliary:
                continue
            auxiliary_url, auxiliary_meta = encode_rgb(
                np.asarray(auxiliary["rgb"]), self.max_image_edge, self.jpeg_quality
            )
            if callable(save_image):
                saved = save_image(self.decision, auxiliary_name, auxiliary_url)
                if saved is not None:
                    auxiliary_meta["workspace_path"] = saved
            image_metadata[auxiliary_name] = auxiliary_meta
            content.extend([
                {"type": "text", "text": (
                    f"Current {auxiliary_name} (same observation; auxiliary wrist view). "
                    f"Use for object identity, grasp/release state and occlusion reasoning. "
                    f"Output ALL bboxes and trajectory points in normalized {camera_name} "
                    "front-view coordinates only, never wrist-view coordinates. "
                    "Do not invent front-view locations that cannot be grounded."
                )},
                {"type": "image_url", "image_url": {"url": auxiliary_url, "detail": "high"},
                 "decision": self.decision, "camera_name": auxiliary_name},
            ])

        if self.vlm_image_layout == "tshape":
            # VLM and debug overlay share this canvas. WAM composes its camera
            # streams at model resolution and paints the same normalized geometry.
            mosaic = np.zeros((_TSHAPE_HEIGHT, _TSHAPE_WIDTH, 3), dtype=np.uint8)
            mosaic[:_TSHAPE_HEAD_HEIGHT] = cv2.resize(
                rgb, (_TSHAPE_WIDTH, _TSHAPE_HEAD_HEIGHT), interpolation=cv2.INTER_AREA
            )
            for name, x in zip(auxiliary_camera_names[:2], (0, 320)):
                auxiliary = cameras.get(name)
                if isinstance(auxiliary, Mapping) and "rgb" in auxiliary:
                    mosaic[_TSHAPE_HEAD_HEIGHT:, x:x + 320] = cv2.resize(
                        np.asarray(auxiliary["rgb"]), (320, 256), interpolation=cv2.INTER_AREA
                    )
            mosaic_url, mosaic_meta = encode_rgb(mosaic, _TSHAPE_HEIGHT, self.jpeg_quality)
            mosaic_meta["head_panel_xyxy"] = [0, 0, _TSHAPE_WIDTH, _TSHAPE_HEAD_HEIGHT]
            if callable(save_image):
                saved = save_image(self.decision, "vlm_tshape", mosaic_url)
                if saved is not None:
                    mosaic_meta["workspace_path"] = saved
            image_metadata["vlm_tshape"] = mosaic_meta
            content[1:] = [
                {"type": "text", "text": (
                    "Current 640x768 T-shape observation: HEAD is the top 640x512 "
                    "panel; LEFT WRIST is bottom-left 320x256; RIGHT WRIST is "
                    "bottom-right 320x256. Black wrist panels are unavailable. "
                    "Return coordinate_frame=vlm_tshape. Normalize ALL output "
                    "coordinates over the ENTIRE attached image: x/640, y/768. "
                    "Locate bboxes and trajectory endpoints in the HEAD panel "
                    "(y from 0 to 2/3); wrist panels are auxiliary evidence only. "
                    "For example, head-panel center is [0.5, 0.333333], and "
                    "its bottom edge is y=0.666667. Do NOT divide y by 512. "
                    "History, overlay and WAM use these same full-image coordinates."
                )},
                {"type": "image_url", "image_url": {"url": mosaic_url, "detail": "high"},
                 "decision": self.decision, "camera_name": "vlm_tshape"},
            ]

        if reconsider:
            content.append({"type": "text", "text": reconsider})

        current_images = [item for item in content if item.get("type") == "image_url"]
        if self.visual_replay_count:
            replay = []
            for images in self.visual_history:
                for item in images:
                    replay.extend([
                        {"type": "text", "text": (
                            f"Historical observation decision {item['decision']}, "
                            f"camera {item['camera_name']} (past state, not current):"
                        )},
                        item,
                    ])
            content[1:1] = replay

        started = time.monotonic()
        validation_errors: list[str] = []
        raw_text = ""
        response: Mapping[str, Any] | None = None
        for validation_attempt in range(self.max_retries + 1):
            retry_content = content
            if validation_errors:
                retry_content = [
                    *content,
                    {
                        "type": "text",
                        "text": (
                            "Your previous response was rejected without execution: "
                            f"{validation_errors[-1]}. Correct it for request_id={request_id}."
                        ),
                    },
                ]
            response = self._call_model(retry_content)
            try:
                raw_text = str(response["choices"][0]["message"]["content"])
                payload = json.loads(raw_text)
                if self.vlm_image_layout == "tshape" and (
                    not isinstance(payload, dict)
                    or payload.get("coordinate_frame") != "vlm_tshape"
                ):
                    raise GuidanceValidationError(
                        "T-shape output requires coordinate_frame=vlm_tshape "
                        "and coordinates normalized over the full image (x/640, y/768)"
                    )
                guidance = self.guidance_validator(
                    payload,
                    request_id=request_id,
                    expected_bbox_count=self.bbox_count if self.lock_bbox_count else None,
                )
                if self.vlm_image_layout == "tshape":
                    _validate_tshape_locations(guidance)
                    guidance["coordinate_frame"] = "vlm_tshape"
                break
            except (
                KeyError,
                IndexError,
                TypeError,
                json.JSONDecodeError,
                GuidanceValidationError,
            ) as exc:
                validation_errors.append(str(exc))
        else:
            raise GuidanceValidationError(
                "GPT guidance remained invalid: " + "; ".join(validation_errors)
            )
        if guidance["mode"] == "guide" and (self.bbox_count is None or not self.lock_bbox_count):
            self.bbox_count = guidance["bbox_count"]
            assert self.episode_summary is not None
            self.episode_summary["bbox_count"] = self.bbox_count

        latency_ms = (time.monotonic() - started) * 1000.0
        if self.visual_replay_count:
            self.visual_history.append(current_images)
            self.visual_history = self.visual_history[-self.visual_replay_count:]
        record = {
            **guidance,
            "model": response.get("model", self.model) if response else self.model,
            "response_id": response.get("id") if response else None,
            "usage": response.get("usage") if response else None,
            "model_calls": response.get("model_calls", 1) if response else None,
            "latency_ms": latency_ms,
            "image": image_metadata["vlm_tshape"] if self.vlm_image_layout == "tshape" else image_meta,
            "images": image_metadata,
            "vlm_input_images": [item["camera_name"] for item in current_images],
            "raw_response": raw_text,
            "validation_errors": validation_errors,
        }
        if previous_execution is not None:
            record["previous_execution"] = dict(previous_execution)
        decision_index = self.decision
        self._write_decision(decision_index, request_id, record)
        overlay_rgb = mosaic if self.vlm_image_layout == "tshape" else rgb
        overlay_path = self._write_overlay(decision_index, overlay_rgb, guidance)
        record["overlay_path"] = str(overlay_path)
        self.history.append(
            {
                "decision": decision_index,
                "mode": guidance["mode"],
                "subtask": guidance["subtask"],
                "reason": guidance.get("reason", ""),
                "bbox_count": guidance["bbox_count"],
                "target_labels": guidance["target_labels"],
                "target_bboxes": guidance["target_bboxes"],
                "coarse_trajectories": guidance["coarse_trajectories"],
                **({"coordinate_frame": "vlm_tshape"}
                   if self.vlm_image_layout == "tshape" else {}),
            }
        )
        self.decision += 1
        assert self.episode_summary is not None
        self.episode_summary["accepted_guidance"] = self.decision
        self.episode_summary["latency_ms"] += latency_ms
        mode_counts = self.episode_summary["mode_counts"]
        mode_counts[guidance["mode"]] = mode_counts.get(guidance["mode"], 0) + 1
        self._write_summary()
        return record

    def save_execution_frame(self, decision: int, offset: int, rgb: np.ndarray) -> str:
        """Save a historical head view and return a path for the execution receipt."""
        name = f"execution_head_{offset:04d}"
        data_url, _ = encode_rgb(rgb, self.max_image_edge, self.jpeg_quality)
        save_image = getattr(self.client, "save_observation_image", None)
        if callable(save_image):
            saved = save_image(decision, name, data_url)
            if saved is not None:
                path = Path(saved).resolve()
                workspace = getattr(self.client, "workspace", None)
                if workspace is not None and path.is_relative_to(Path(workspace).resolve()):
                    return str(path.relative_to(Path(workspace).resolve()))
                return str(path)
        path = self._episode_dir() / "execution_observations" / f"decision_{decision:04d}" / f"{name}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(data_url.split(",", 1)[1], validate=True))
        return str(path.resolve())

    def save_execution_evidence(self, decision: int, frames: list[dict[str, Any]]) -> str | None:
        """Only file-capable agents receive a reference; never attach process images."""
        workspace = getattr(self.client, "workspace", None)
        if workspace is None:
            return None
        relative = Path("execution") / f"{decision:04d}.json"
        path = Path(workspace) / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(frames, separators=(",", ":")), encoding="utf-8")
        return str(relative)

    def record_wam_chunk(self, *, chunk: Mapping[str, Any]) -> None:
        """Persist the returned commands, adding observed motion when available."""
        index = chunk.get("decision", self.decision - 1)
        path = self._episode_dir() / f"chunk_{index:04d}_wam.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(dict(chunk), indent=2, ensure_ascii=False), encoding="utf-8",
        )
        temporary.replace(path)
        entry = next((item for item in reversed(self.history)
                      if item.get("decision", index) == index), None)
        if entry is not None:
            entry["execution"] = {
                key: chunk[key] for key in (
                    "returned_steps", "executed_steps", "native_success",
                    "planner_rejected", "end_step", "feedback",
                ) if key in chunk
            }

    def record_error(self, *, chunk_index: int, error: Exception) -> None:
        assert self.episode_summary is not None
        self.episode_summary["errors"].append(
            {
                "chunk_index": int(chunk_index),
                "type": type(error).__name__,
                "message": str(error),
            }
        )
        self._write_summary()

    def finish_episode(
        self,
        *,
        success: bool | None = None,
        status: str | None = None,
    ) -> None:
        assert self.episode_summary is not None
        if status is None:
            status = "success" if success else "expert_failed"
        self.episode_summary["status"] = status
        self.episode_summary["ended_at"] = datetime.now().astimezone().isoformat()
        self._write_summary()

    def _write_overlay(
        self,
        decision: int,
        rgb: np.ndarray,
        guidance: Mapping[str, Any],
    ) -> Path:
        image = np.asarray(rgb)
        if image.dtype != np.uint8:
            image = np.clip(
                image * 255.0 if image.max() <= 1.0 else image, 0, 255
            ).astype(np.uint8)
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        height, width = bgr.shape[:2]
        wrist_pixels = None
        if guidance.get("coordinate_frame") == "vlm_tshape":
            head_height = round(height * _TSHAPE_HEAD_HEIGHT / _TSHAPE_HEIGHT)
            wrist_pixels = bgr[head_height:].copy()
        labels = guidance["target_labels"]
        bboxes = guidance["target_bboxes"]
        trajectories = guidance["coarse_trajectories"]
        bbox_color = (48, 48, 255)  # #ff3030 in RGB
        text_color = (255, 255, 255)
        text_scale = 0.4
        text_thickness = 1
        font = cv2.FONT_HERSHEY_SIMPLEX

        def wrap_text(value: str, max_width: int) -> list[str]:
            lines: list[str] = []
            line = ""
            for word in str(value).split():
                while word:
                    candidate = f"{line} {word}" if line else word
                    if cv2.getTextSize(candidate, font, text_scale, text_thickness)[0][0] <= max_width:
                        line = candidate
                        break
                    if line:
                        lines.append(line)
                        line = ""
                        continue
                    split = len(word)
                    while split > 1 and cv2.getTextSize(word[:split], font, text_scale, text_thickness)[0][0] > max_width:
                        split -= 1
                    lines.append(word[:split])
                    word = word[split:]
            if line:
                lines.append(line)
            return lines or [""]
        trajectory_colors = {
            "left": (255, 229, 0),   # #00e5ff in RGB
            "right": (0, 157, 255),  # #ff9d00 in RGB
        }
        end_color = (0, 230, 255)  # #ffe600 in RGB
        for label, bbox in zip(labels, bboxes):
            if bbox is None:
                continue
            x1, y1, x2, y2 = bbox
            pt1 = (round(x1 * (width - 1)), round(y1 * (height - 1)))
            pt2 = (round(x2 * (width - 1)), round(y2 * (height - 1)))
            cv2.rectangle(bgr, pt1, pt2, bbox_color, 2)
        for arm in ("left", "right"):
            trajectory = trajectories[arm]
            if trajectory is None:
                continue
            trajectory_color = trajectory_colors[arm]
            points = np.asarray(
                [
                    [round(x * (width - 1)), round(y * (height - 1))]
                    for x, y in trajectory
                ],
                dtype=np.int32,
            )
            cv2.polylines(
                bgr, [points], False, trajectory_color, 3, cv2.LINE_AA
            )
            for point in points[1:-1]:
                center = tuple(int(value) for value in point)
                cv2.circle(bgr, center, 2, trajectory_color, -1, cv2.LINE_AA)

            start = tuple(int(value) for value in points[0])
            cv2.circle(bgr, start, 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(bgr, start, 4, trajectory_color, -1, cv2.LINE_AA)
            cv2.putText(
                bgr,
                arm[0].upper(),
                (min(max(0, start[0] + 6), max(0, width - 12)), max(12, start[1] - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                text_scale,
                text_color,
                text_thickness,
                cv2.LINE_AA,
            )

            end = tuple(int(value) for value in points[-1])
            cv2.rectangle(
                bgr,
                (end[0] - 5, end[1] - 5),
                (end[0] + 5, end[1] + 5),
                trajectory_color,
                -1,
            )
            cv2.rectangle(
                bgr,
                (end[0] - 3, end[1] - 3),
                (end[0] + 3, end[1] + 3),
                end_color,
                -1,
            )
        # Draw labels last so trajectory lines cannot obscure their text.
        for label, bbox in zip(labels, bboxes):
            if bbox is None:
                continue
            label_lines = wrap_text(str(label), max(1, width - 8))
            line_height = 16
            label_width = min(width, max(cv2.getTextSize(line, font, text_scale, text_thickness)[0][0] for line in label_lines) + 6)
            label_height = len(label_lines) * line_height + 2
            lx = max(0, min(round(bbox[0] * (width - 1)), width - label_width))
            ly = max(0, round(bbox[1] * (height - 1)) - label_height)
            cv2.rectangle(bgr, (lx, ly), (lx + label_width - 1, min(height - 1, ly + label_height)), (0, 0, 0), -1)
            for i, line in enumerate(label_lines):
                cv2.putText(bgr, line, (lx + 3, ly + 12 + i * line_height), font, text_scale, text_color, text_thickness, cv2.LINE_AA)
        if wrist_pixels is not None:
            bgr[head_height:] = wrist_pixels
        header_lines = wrap_text(f"{guidance['mode']}: {guidance['subtask']}", max(1, width - 16))
        header = np.zeros((len(header_lines) * 17 + 8, width, 3), dtype=np.uint8)
        for i, line in enumerate(header_lines):
            cv2.putText(header, line, (8, 15 + i * 17), font, text_scale, text_color, text_thickness, cv2.LINE_AA)
        bgr = np.vstack((header, bgr))
        path = self._episode_dir() / f"decision_{decision:04d}_overlay.jpg"
        if not cv2.imwrite(str(path), bgr):
            raise OSError(f"failed to save guidance overlay: {path}")
        return path

    def _episode_dir(self) -> Path:
        path = self.log_dir / f"episode_{self.episode:04d}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _write_decision(
        self, decision: int, request_id: str, record: Mapping[str, Any]
    ) -> None:
        path = self._episode_dir() / f"decision_{decision:04d}_{request_id}.json"
        path.write_text(
            json.dumps(record, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _write_summary(self) -> None:
        if self.episode_summary is None:
            return
        path = self._episode_dir() / "episode_summary.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(self.episode_summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        temp.replace(path)
