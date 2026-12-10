"""RoboDojo's own GPT guidance contract, independent of the RoboTwin planner's."""

from __future__ import annotations

from typing import Any

import numpy as np


class GuidanceValidationError(ValueError):
    """The visual guidance response is malformed or stale."""


# The arc checkpoints were trained on 4-6 keypoint trajectory prompts.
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

ROBODOJO_GUIDANCE_SCHEMA = {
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
        "mode": {"type": "string", "enum": ["guide", "complete", "give_up"]},
        "subtask": {"type": "string"},
        "bbox_count": {"type": "integer", "minimum": 0, "maximum": 2},
        "target_labels": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
        "target_bboxes": {
            "type": "array",
            "items": {
                "anyOf": [
                    {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                    {"type": "null"},
                ]
            },
            "maxItems": 2,
        },
        "coarse_trajectories": {
            "type": "object",
            "additionalProperties": False,
            "required": ["left", "right"],
            "properties": {"left": _ARM_TRAJECTORY_SCHEMA, "right": _ARM_TRAJECTORY_SCHEMA},
        },
        "reason": {"type": "string"},
    },
}


def _point(value: Any, field: str) -> list[float]:
    try:
        point = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise GuidanceValidationError(f"{field} must be a numeric [x, y] point") from exc
    if point.shape != (2,) or not np.all(np.isfinite(point)):
        raise GuidanceValidationError(f"{field} must be a finite [x, y] point")
    return point.tolist()


def _trajectory(value: Any, field: str) -> list[list[float]] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not MIN_TRAJECTORY_POINTS <= len(value) <= MAX_TRAJECTORY_POINTS:
        raise GuidanceValidationError(
            f"{field} must contain {MIN_TRAJECTORY_POINTS}..{MAX_TRAJECTORY_POINTS} points "
            "(a waiting arm repeats its current TCP) or be null"
        )
    points = [_point(point, f"{field}[{index}]") for index, point in enumerate(value)]
    for endpoint, name in ((points[0], "start"), (points[-1], "target")):
        if min(endpoint) < 0.0 or max(endpoint) > 1.0:
            raise GuidanceValidationError(f"{field} {name} must lie in [0, 1]")
    return points


def _bbox(value: Any, index: int) -> list[float] | None:
    if value is None:
        return None
    try:
        box = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise GuidanceValidationError(
            f"target_bboxes[{index}] must be [x_min,y_min,x_max,y_max] or null"
        ) from exc
    if box.shape != (4,) or not np.all(np.isfinite(box)):
        raise GuidanceValidationError(f"target_bboxes[{index}] must contain four finite numbers")
    if np.any(box < 0.0) or np.any(box > 1.0):
        raise GuidanceValidationError(f"target_bboxes[{index}] must be normalized to [0, 1]")
    if not box[0] < box[2] or not box[1] < box[3]:
        raise GuidanceValidationError(f"target_bboxes[{index}] corners are not ordered")
    return box.tolist()


def validate_robodojo_guidance(
    payload: Any,
    *,
    request_id: str,
    expected_bbox_count: int | None = None,
) -> dict[str, Any]:
    """Validate normalized head-camera bboxes and per-arm trajectory guidance."""
    if not isinstance(payload, dict):
        raise GuidanceValidationError("response must be a JSON object")
    if payload.get("request_id") != request_id:
        raise GuidanceValidationError("request_id does not match the current image")
    mode = payload.get("mode")
    if mode not in {"guide", "complete", "give_up"}:
        raise GuidanceValidationError("mode must be guide, complete, or give_up")
    subtask, reason = payload.get("subtask"), payload.get("reason")
    if not isinstance(subtask, str) or not subtask.strip():
        raise GuidanceValidationError("subtask must be a non-empty string")
    if not isinstance(reason, str) or not reason.strip():
        raise GuidanceValidationError("reason must be a non-empty string")

    bbox_count = payload.get("bbox_count")
    labels, bboxes = payload.get("target_labels"), payload.get("target_bboxes")
    trajectories = payload.get("coarse_trajectories")
    if not isinstance(trajectories, dict) or set(trajectories) != {"left", "right"}:
        raise GuidanceValidationError("coarse_trajectories must contain exactly left and right")
    trajectories = {arm: _trajectory(trajectories[arm], f"coarse_trajectories.{arm}")
                    for arm in ("left", "right")}

    if mode == "guide":
        if type(bbox_count) is not int or bbox_count not in {0, 1, 2}:
            raise GuidanceValidationError("guide mode requires bbox_count 0, 1 or 2")
        if bbox_count == 0 and (trajectories["left"] is None or trajectories["right"] is None):
            # Box-free guide is the training's wait phase: both arms are drawn.
            raise GuidanceValidationError(
                "guide mode with bbox_count=0 requires both arm trajectories"
            )
        if expected_bbox_count is not None and bbox_count != expected_bbox_count:
            raise GuidanceValidationError(f"bbox_count must remain {expected_bbox_count} for this episode")
        if not isinstance(labels, list) or len(labels) != bbox_count:
            raise GuidanceValidationError("target_labels length must equal bbox_count")
        if not all(isinstance(label, str) and label.strip() for label in labels):
            raise GuidanceValidationError("target_labels must contain non-empty strings")
        if not isinstance(bboxes, list) or len(bboxes) != bbox_count:
            raise GuidanceValidationError("target_bboxes length must equal bbox_count")
        if trajectories["left"] is None and trajectories["right"] is None:
            raise GuidanceValidationError("RoboDojo guide mode requires at least one arm trajectory")
        labels = [label.strip() for label in labels]
        bboxes = [_bbox(box, index) for index, box in enumerate(bboxes)]
    elif bbox_count != 0 or labels != [] or bboxes != [] or any(
            value is not None for value in trajectories.values()):
        raise GuidanceValidationError(
            f"{mode} mode requires bbox_count=0, empty target labels/bboxes, and null arm trajectories"
        )

    return {
        "request_id": request_id,
        "mode": mode,
        "subtask": subtask.strip(),
        "bbox_count": int(bbox_count),
        "target_labels": labels,
        "target_bboxes": bboxes,
        "coarse_trajectories": trajectories,
        "reason": reason.strip(),
    }
