"""Dual-arm RoboDojo specialization of the shared GPT visual planner."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from .guidance import ROBODOJO_GUIDANCE_SCHEMA, validate_robodojo_guidance
from .planner import GPTVisualController


def build_robodojo_planner_prompt(
    state: Mapping[str, Any], camera_name: str, chunk_index: int
) -> str:
    del camera_name, chunk_index
    # The full rules live in SKILL.md (developer instructions); this per-turn text only
    # repeats the reminders most often violated.
    coordinate_instruction = (
        "Normalize over the ENTIRE 640x768 T-shape image (x/640, y/768) and "
        "locate everything in the HEAD panel. "
        if state.get("coordinate_frame") == "vlm_tshape" else
        "Output all bboxes and trajectory points in normalized head/front "
        "image coordinates. "
    )
    return (
        "Plan from the CURRENT image following the skill and task description. "
        + coordinate_instruction
        + "Wrist panels are auxiliary; never use wrist-image coordinates. "
        "Re-localize every path start, including decision 0, at the CURRENT "
        "grasp center between the fingertips; the first [x,y] point must be "
        "this TCP location. A waiting arm gets four identical points at its "
        "current TCP, unless that TCP is directly over an object; then move it clear. "
        "Box the active object; box its destination only if the task "
        "description says this task boxes place targets. "
        "previous_execution summarizes observed TCP translation in cm, not contact or success. "
        "observed_gripper_motion uses actual opening fractions (0 closed, 1 open); "
        "events lists the first four opening/closing motions of at least 0.1, with event_count counting all. "
        "Opening does not prove release, and closing does not prove a grasp. "
        "Use these events and the current image to recognize repeated grasp/release cycles. "
        "null success means unknown, not failure. Advance when the process and current image "
        "support completion; adjust on visible failure. Do not repeat merely because success is unknown. "
        "If uncertain or flagged for review, inspect the evidence manifest and at most two process "
        "images when file tools are available. It describes past motion; draw on the CURRENT image.\n"
        + json.dumps(dict(state), separators=(",", ":"))
    )


def create_robodojo_visual_controller(*, task_name: str | None = None, **kwargs: Any) -> GPTVisualController:
    del task_name
    kwargs.setdefault("visual_replay_images", 8)
    kwargs.setdefault("vlm_image_layout", "tshape")
    skill_root = Path(
        os.environ.get("ROBODOJO_SKILL_ROOT") or Path(__file__).parent / "skills" / "robodojo-visual-wam"
    )
    return GPTVisualController(
        **kwargs,
        skill_root=skill_root,
        guidance_schema=ROBODOJO_GUIDANCE_SCHEMA,
        guidance_validator=validate_robodojo_guidance,
        planner_prompt_builder=build_robodojo_planner_prompt,
        lock_bbox_count=False,
        replay_visual_history=True,
        episode_schema="robodojo.gpt_visual_wam.episode.v1",
    )


__all__ = [
    "build_robodojo_planner_prompt",
    "create_robodojo_visual_controller",
    "validate_robodojo_guidance",
]
