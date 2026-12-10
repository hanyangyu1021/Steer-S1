"""Front-view GPT planner for online WAM execution."""

from __future__ import annotations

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


MIN_TRAJECTORY_POINTS = 4
MAX_TRAJECTORY_POINTS = 10

_ARM_TRAJECTORY_SCHEMA = {
    "anyOf": [
        {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 2,
            },
            "minItems": MIN_TRAJECTORY_POINTS,
            "maxItems": MAX_TRAJECTORY_POINTS,
        },
        {"type": "null"},
    ]
}


VISUAL_GUIDANCE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "request_id",
        "mode",
        "subtask",
        "bbox_count",
        "target_labels",
        "target_bboxes",
        "coarse_trajectories",
        "reason",
    ],
    "properties": {
        "request_id": {"type": "string"},
        "mode": {
            "type": "string",
            "enum": ["guide", "complete", "give_up"],
        },
        "subtask": {"type": "string"},
        "bbox_count": {"type": "integer", "minimum": 0, "maximum": 2},
        "target_labels": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 2,
        },
        "target_bboxes": {
            "type": "array",
            "items": {
                "anyOf": [
                    {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    {"type": "null"},
                ]
            },
            "maxItems": 2,
        },
        "coarse_trajectories": {
            "type": "object",
            "additionalProperties": False,
            "required": ["left", "right"],
            "properties": {
                "left": _ARM_TRAJECTORY_SCHEMA,
                "right": _ARM_TRAJECTORY_SCHEMA,
            },
        },
        "reason": {"type": "string"},
    },
}


class GuidanceValidationError(ValueError):
    """The visual guidance response is malformed or stale."""


class LLMBudgetExceeded(RuntimeError):
    """The episode exhausted its configured GPT-call budget."""


GuidanceValidator = Callable[..., dict[str, Any]]
PlannerPromptBuilder = Callable[[Mapping[str, Any], str, int], str]

def _robotwin_wam_planner_prompt(
    state: Mapping[str, Any], camera_name: str, chunk_index: int
) -> str:
    """Per-arm first-grasp entry rules live in the robotwin-visual-wam skill."""
    return (
        "Plan the next high-level manipulation subtask from the CURRENT "
        "front-camera image. Return target-object bboxes and separate "
        "left/right coarse image-plane trajectories. Use both trajectories "
        "when the current subtask requires coordinated bimanual motion; "
        "otherwise set the inactive arm to null. Default to exactly ONE "
        "bbox. Select TWO only when the task recipe explicitly requires two "
        "persistent bbox targets. The first guide decision locks bbox_count "
        "for the episode. Do not output robot actions."
        + "\n"
        + json.dumps(dict(state), separators=(",", ":"))
    )


def _trajectory_point(value: Any, field: str) -> list[float]:
    try:
        point = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise GuidanceValidationError(f"{field} must be a numeric [x, y] point") from exc
    if point.shape != (2,) or not np.all(np.isfinite(point)):
        raise GuidanceValidationError(f"{field} must be a finite [x, y] point")
    return point.tolist()


def _normalized_trajectory(
    value: Any, field: str
) -> list[list[float]] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not (
        MIN_TRAJECTORY_POINTS <= len(value) <= MAX_TRAJECTORY_POINTS
    ):
        raise GuidanceValidationError(
            f"{field} must contain {MIN_TRAJECTORY_POINTS}..{MAX_TRAJECTORY_POINTS} "
            "points or be null"
        )
    points = [
        _trajectory_point(point, f"{field}[{index}]")
        for index, point in enumerate(value)
    ]
    for endpoint, name in ((points[0], "start"), (points[-1], "target")):
        if np.any(np.asarray(endpoint) < 0.0) or np.any(np.asarray(endpoint) > 1.0):
            raise GuidanceValidationError(f"{field} {name} must lie in [0, 1]")
    return points


def validate_guidance(
    payload: Any,
    *,
    request_id: str,
    expected_bbox_count: int | None = None,
) -> dict[str, Any]:
    """Validate normalized front-camera bbox and per-arm trajectory guidance."""
    if not isinstance(payload, dict):
        raise GuidanceValidationError("response must be a JSON object")
    if payload.get("request_id") != request_id:
        raise GuidanceValidationError("request_id does not match the current image")

    mode = payload.get("mode")
    if mode not in {"guide", "complete", "give_up"}:
        raise GuidanceValidationError("mode must be guide, complete, or give_up")
    subtask = payload.get("subtask")
    reason = payload.get("reason")
    if not isinstance(subtask, str) or not subtask.strip():
        raise GuidanceValidationError("subtask must be a non-empty string")
    if not isinstance(reason, str) or not reason.strip():
        raise GuidanceValidationError("reason must be a non-empty string")

    bbox_count = payload.get("bbox_count")
    labels = payload.get("target_labels")
    bboxes = payload.get("target_bboxes")
    trajectories = payload.get("coarse_trajectories")
    if not isinstance(trajectories, dict) or set(trajectories) != {"left", "right"}:
        raise GuidanceValidationError(
            "coarse_trajectories must contain exactly left and right"
        )
    normalized_trajectories = {
        arm: _normalized_trajectory(
            trajectories[arm], f"coarse_trajectories.{arm}"
        )
        for arm in ("left", "right")
    }
    if mode == "guide":
        if type(bbox_count) is not int or bbox_count not in {1, 2}:
            raise GuidanceValidationError("guide mode requires bbox_count 1 or 2")
        if expected_bbox_count is not None and bbox_count != expected_bbox_count:
            raise GuidanceValidationError(
                f"bbox_count must remain {expected_bbox_count} for this episode"
            )
        if not isinstance(labels, list) or len(labels) != bbox_count:
            raise GuidanceValidationError(
                "target_labels length must equal bbox_count"
            )
        if not all(isinstance(label, str) and label.strip() for label in labels):
            raise GuidanceValidationError(
                "target_labels must contain non-empty strings"
            )
        if not isinstance(bboxes, list) or len(bboxes) != bbox_count:
            raise GuidanceValidationError(
                "target_bboxes length must equal bbox_count"
            )
        normalized_bboxes: list[list[float] | None] = []
        for index, bbox in enumerate(bboxes):
            if bbox is None:
                normalized_bboxes.append(None)
                continue
            try:
                box = np.asarray(bbox, dtype=np.float64).reshape(-1)
            except (TypeError, ValueError) as exc:
                raise GuidanceValidationError(
                    f"target_bboxes[{index}] must be [x_min,y_min,x_max,y_max] or null"
                ) from exc
            if box.shape != (4,) or not np.all(np.isfinite(box)):
                raise GuidanceValidationError(
                    f"target_bboxes[{index}] must contain four finite numbers"
                )
            if np.any(box < 0.0) or np.any(box > 1.0):
                raise GuidanceValidationError(
                    f"target_bboxes[{index}] must be normalized to [0, 1]"
                )
            if not box[0] < box[2] or not box[1] < box[3]:
                raise GuidanceValidationError(
                    f"target_bboxes[{index}] corners are not ordered"
                )
            normalized_bboxes.append(box.tolist())
        if all(value is None for value in normalized_trajectories.values()):
            raise GuidanceValidationError(
                "guide mode requires at least one non-null arm trajectory"
            )
        normalized_labels = [label.strip() for label in labels]
    else:
        if (
            bbox_count != 0
            or labels != []
            or bboxes != []
            or any(value is not None for value in normalized_trajectories.values())
        ):
            raise GuidanceValidationError(
                f"{mode} mode requires bbox_count=0, empty target labels/bboxes, "
                "and null arm trajectories"
            )
        normalized_labels = []
        normalized_bboxes = []

    return {
        "request_id": request_id,
        "mode": mode,
        "subtask": subtask.strip(),
        "bbox_count": int(bbox_count),
        "target_labels": normalized_labels,
        "target_bboxes": normalized_bboxes,
        "coarse_trajectories": normalized_trajectories,
        "reason": reason.strip(),
    }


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
        guidance_validator: GuidanceValidator = validate_guidance,
        planner_prompt_builder: PlannerPromptBuilder | None = None,
        episode_schema: str = "robotwin.gpt_visual.episode.v1",
        replay_visual_history: bool = False,
        history_window: int = 8,
    ) -> None:
        self.gpt_backend = resolve_backend(gpt_backend, model=model)
        if self.gpt_backend == "responses" and reasoning_effort != EFFORT:
            raise ValueError(f"GPT Visual requires reasoning effort {EFFORT}")
        if self.gpt_backend == "codex" and reasoning_effort != EFFORT:
            raise ValueError(f"GPT Visual Codex requires reasoning effort {EFFORT}")
        if max_retries < 0 or max_llm_calls <= 0:
            raise ValueError("retry count must be non-negative and call budget positive")
        if max_image_edge <= 0 or not 1 <= jpeg_quality <= 100:
            raise ValueError("invalid image encoding settings")
        if not retry_delays_s:
            raise ValueError("retry_delays_s must not be empty")
        if history_window < 0:
            raise ValueError("history_window must be non-negative")

        if log_dir is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_dir = Path("eval_result") / "gpt_visual_logs" / f"{stamp}_{os.getpid()}"
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if skill_root is None:
            skill_root = Path(__file__).parent / "skills" / "robotwin-visual-wam"
        self.guidance_schema = deepcopy(guidance_schema or VISUAL_GUIDANCE_SCHEMA)
        self.guidance_validator = guidance_validator
        self.planner_prompt_builder = planner_prompt_builder or _robotwin_wam_planner_prompt
        self.episode_schema = str(episode_schema)
        # Stateless API backends need prior images included explicitly.
        self.visual_replay_count = (
            int(visual_replay_images) if replay_visual_history and self.gpt_backend != "codex" else 0
        )
        self.visual_history: list[list[dict[str, Any]]] = []
        self.history_window = int(history_window)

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
        attempt = 0
        while attempt <= self.max_retries:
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
                    history=(
                        {"recent_guidance": self.history[-self.history_window:]}
                        if self.history_window else None
                    ),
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
                # Rate limits are an infra condition: retry forever without spending the episode budget.
                rate_limited = exc.status_code == 429
                if rate_limited:
                    self.api_calls -= 1
                    self.episode_summary["api_calls"] = self.api_calls
                    self.episode_summary["rate_limited_calls"] = (
                        self.episode_summary.get("rate_limited_calls", 0) + 1
                    )
                elif not exc.retryable or attempt >= self.max_retries:
                    raise
                delay = self.retry_delays_s[min(attempt, len(self.retry_delays_s) - 1)]
                recover = getattr(self.client, "recover", None)
                if callable(recover):
                    recover()
                self.sleep_fn(delay)
                if not rate_limited:
                    attempt += 1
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
            "instruction": instruction,
            "coordinate_convention": (
                "normalized front-view coordinates; origin top-left; x right; y down"
            ),
            "episode_bbox_count": self.bbox_count,
            "execution_mode": "wam",
            "chunk_index": int(chunk_index),
            "environment_step": frame_index,
        }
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
                guidance = self.guidance_validator(
                    payload,
                    request_id=request_id,
                    expected_bbox_count=self.bbox_count,
                )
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
        if guidance["mode"] == "guide" and self.bbox_count is None:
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
            "image": image_meta,
            "images": {camera_name: image_meta},
            "vlm_input_images": [item["camera_name"] for item in current_images],
            "raw_response": raw_text,
            "validation_errors": validation_errors,
        }
        decision_index = self.decision
        self._write_decision(decision_index, request_id, record)
        overlay_path = self._write_overlay(decision_index, rgb, guidance)
        record["overlay_path"] = str(overlay_path)
        self.history.append(
            {
                "decision": decision_index,
                "mode": guidance["mode"],
                "subtask": guidance["subtask"],
                "bbox_count": guidance["bbox_count"],
                "target_labels": guidance["target_labels"],
                "target_bboxes": guidance["target_bboxes"],
                "coarse_trajectories": guidance["coarse_trajectories"],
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

    def record_wam_chunk(self, *, chunk: Mapping[str, Any]) -> None:
        """Persist executed model actions and expose their outcome to the next plan."""
        index = self.decision - 1
        (self._episode_dir() / f"chunk_{index:04d}_wam.json").write_text(
            json.dumps(dict(chunk), indent=2, ensure_ascii=False), encoding="utf-8",
        )
        if self.history:
            self.history[-1]["execution"] = {
                key: chunk[key] for key in (
                    "executed_steps", "native_success", "planner_rejected", "end_step"
                )
            }
            if "feedback" in chunk:
                self.history[-1]["execution"]["feedback"] = chunk["feedback"]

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

    def finish_episode(self, *, status: str) -> None:
        assert self.episode_summary is not None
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
