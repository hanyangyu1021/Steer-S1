"""RoboTwin policy plugin for GPT-only direct EEF control."""

from __future__ import annotations

import os
from typing import Any

from ..codex_backend import CodexAPIError, EFFORT, MODEL
from ..task_recipe import build_task_recipe
from .controller import (
    ActionValidationError,
    GPTDirectController,
    LLMBudgetExceeded,
    advance_toward_target,
    extract_current_eef,
    extract_current_tcp,
    extract_world_frame_context,
)


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "null"}:
        return None
    return text


def _parse_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def get_model(usr_args: dict[str, Any]) -> GPTDirectController:
    """Construct the API controller using secrets only from the environment."""
    model = _optional_text(os.environ.get("GPT_MODEL")) or _optional_text(
        usr_args.get("gpt_model")
    ) or MODEL
    if model != MODEL:
        raise ValueError(f"Codex-only policy requires GPT_MODEL={MODEL}")

    base_url = _optional_text(os.environ.get("OPENAI_BASE_URL")) or _optional_text(
        usr_args.get("gpt_base_url")
    )
    effort = _optional_text(os.environ.get("GPT_REASONING_EFFORT")) or _optional_text(
        usr_args.get("gpt_reasoning_effort")
    ) or EFFORT
    if effort != EFFORT:
        raise ValueError(f"Codex-only policy requires GPT_REASONING_EFFORT={EFFORT}")
    log_dir = _optional_text(os.environ.get("GPT_DIRECT_LOG_DIR")) or _optional_text(
        usr_args.get("gpt_log_dir")
    )

    return GPTDirectController(
        model=model,
        base_url=base_url,
        reasoning_effort=effort,
        codex_bin=_optional_text(os.environ.get("CODEX_BIN"))
        or _optional_text(usr_args.get("gpt_codex_bin"))
        or "codex",
        timeout_s=float(usr_args.get("gpt_timeout_s", 900)),
        step_timeout_s=int(usr_args.get("gpt_step_timeout_s", 1200)),
        live_image_window=int(usr_args.get("gpt_live_image_window", 8)),
        visual_replay_images=int(usr_args.get("gpt_visual_replay_images", 8)),
        max_retries=int(usr_args.get("gpt_max_retries", 2)),
        transport_retry_delays_s=usr_args.get(
            "gpt_transport_retry_delays_s", [5, 15, 30]
        ),
        max_decisions=int(usr_args.get("gpt_max_decisions", 200)),
        max_llm_calls=int(usr_args.get("gpt_max_llm_calls", 60)),
        max_image_edge=int(usr_args.get("gpt_max_image_edge", 512)),
        jpeg_quality=int(usr_args.get("gpt_jpeg_quality", 85)),
        max_translation_m=float(usr_args.get("gpt_max_translation_m", 0.10)),
        max_rotation_rad=float(usr_args.get("gpt_max_rotation_rad", 0.5)),
        exec_translation_m=float(usr_args.get("gpt_exec_translation_m", 0.02)),
        exec_rotation_rad=float(usr_args.get("gpt_exec_rotation_rad", 0.1)),
        max_exec_steps=int(usr_args.get("gpt_max_exec_steps", 8)),
        summary_interval=int(usr_args.get("gpt_summary_interval", 16)),
        history_tail=int(usr_args.get("gpt_history_tail", 12)),
        include_wrist_cameras=_parse_bool(
            usr_args.get("gpt_include_wrist_cameras", True), "gpt_include_wrist_cameras"
        ),
        log_dir=log_dir,
    )


def reset_model(model: GPTDirectController) -> None:
    """Start a fresh API conversation at each RoboTwin episode."""
    model.reset()


def eval(
    TASK_ENV,
    model: GPTDirectController,
    observation: dict[str, Any],
    action_type: str = "ee",
    use_prior: bool = False,
) -> None:
    """Choose and execute one validated GPT-authored EEF target."""
    del use_prior
    if action_type != "ee":
        raise ValueError("GPT Direct only supports --action_type ee")
    step_limit = int(getattr(model, "episode_step_limit", TASK_ENV.step_lim))
    model.environment_steps_remaining = max(
        0, step_limit - int(TASK_ENV.take_action_cnt)
    )
    TASK_ENV.reject_partial_ee_action = True
    if model.decision >= model.max_decisions:
        print(f"\n[GPT Direct] decision budget {model.max_decisions} exhausted")
        model.record_stop(
            status="decision_budget_exhausted",
            take_action_cnt=TASK_ENV.take_action_cnt,
            step_limit=step_limit,
        )
        TASK_ENV.take_action_cnt = step_limit
        return

    task_name = str(getattr(TASK_ENV, "task_name", type(TASK_ENV).__name__))
    instruction = str(TASK_ENV.get_instruction())
    video_path = None
    if TASK_ENV.eval_video_path is not None:
        video_path = str(
            TASK_ENV.eval_video_path / f"episode{TASK_ENV.test_num}.mp4"
        )
    model.set_episode_context(
        task=task_name,
        instruction=instruction,
        video_path=video_path,
        task_recipe=build_task_recipe(
            task_name,
            instruction=instruction,
            table_surface_z_m=0.74
            + float(getattr(TASK_ENV, "table_z_bias", 0.0)),
        ),
    )
    try:
        current_tcp = extract_current_tcp(TASK_ENV)
        world_frame = extract_world_frame_context(TASK_ENV)
        _action, metadata = model.predict(
            observation,
            instruction,
            current_tcp=current_tcp,
            world_frame=world_frame,
        )
    except (
        CodexAPIError,
        ActionValidationError,
        LLMBudgetExceeded,
        KeyError,
        AttributeError,
        ValueError,
    ) as exc:
        status = (
            "api_error"
            if isinstance(exc, CodexAPIError)
            else (
                "llm_call_budget_exhausted"
                if isinstance(exc, LLMBudgetExceeded)
                else (
                    "missing_world_frame"
                    if isinstance(exc, (KeyError, AttributeError))
                    else "action_validation_failed"
                )
            )
        )
        print(f"\n[GPT Direct] ending episode after {status}: {exc}", flush=True)
        model.record_stop(
            status=status,
            take_action_cnt=TASK_ENV.take_action_cnt,
            step_limit=step_limit,
        )
        TASK_ENV.take_action_cnt = step_limit
        return
    print(
        f"\n[GPT Direct] decision={model.decision - 1} "
        f"latency={metadata['latency_ms']:.0f}ms reason={metadata['reason']}"
    )
    if metadata["mode"] == "give_up":
        print(
            f"[GPT Direct] model gave up: {metadata['reason']}",
            flush=True,
        )
        model.record_stop(
            status="model_gave_up",
            take_action_cnt=TASK_ENV.take_action_cnt,
            step_limit=step_limit,
        )
        TASK_ENV.take_action_cnt = step_limit
        return

    target = metadata["target"]
    current_obs = observation
    executed_micro_steps = 0
    planner_rejected = False
    take_action_before = int(TASK_ENV.take_action_cnt)
    for _micro_step in range(model.max_exec_steps):
        if TASK_ENV.take_action_cnt >= step_limit or TASK_ENV.eval_success:
            break
        current_eef = extract_current_eef(current_obs)
        micro_action, _step_meta, within_one_step = advance_toward_target(
            current_eef,
            target,
            max_translation_m=model.exec_translation_m,
            max_rotation_rad=model.exec_rotation_rad,
        )
        plan_result = TASK_ENV.take_action(micro_action, action_type="ee")
        if plan_result is False:
            planner_rejected = True
            break
        executed_micro_steps += 1
        if TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= step_limit:
            break
        if within_one_step:
            # Commanded the final GPT target from the latest measured pose.
            break
        current_obs = TASK_ENV.get_obs()

    model.record_execution_feedback(
        {
            "decision": model.decision - 1,
            "micro_steps": executed_micro_steps,
            "take_action_delta": int(TASK_ENV.take_action_cnt) - take_action_before,
            "native_success": bool(TASK_ENV.eval_success),
            "planner_rejected": planner_rejected,
            "note": (
                "If planner_rejected is true, neither arm nor gripper moved for "
                "that micro-step. Use the next current_eef and RGB to reassess."
            ),
        }
    )
    print(
        f"[GPT Direct] closed-loop micro-steps={executed_micro_steps}/"
        f"{model.max_exec_steps} "
        f"(exec≤{model.exec_translation_m:.3f}m/"
        f"{model.exec_rotation_rad:.3f}rad) "
        f"planner_rejected={planner_rejected}",
        flush=True,
    )
    model.record_execution(
        success=bool(TASK_ENV.eval_success),
        take_action_cnt=TASK_ENV.take_action_cnt,
        step_limit=step_limit,
    )


__all__ = ["eval", "get_model", "reset_model"]
