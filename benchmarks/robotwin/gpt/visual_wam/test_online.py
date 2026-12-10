"""Offline contract tests; put the Steer-S1 repository on PYTHONPATH."""

import base64
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.robotwin.gpt.backend import BACKEND_RESPONSES, build_developer_instructions
from benchmarks.robotwin.gpt.codex_backend import CodexAPIError, EFFORT, MODEL
from benchmarks.robotwin.gpt.responses_backend import ResponsesAPIClient
from benchmarks.robotwin.gpt.visual.controller import GPTVisualController
from benchmarks.utils import action_conversion
from benchmarks.robotwin.gpt.visual_wam.online import GPTVisualWAMPolicy, get_model


class GPT:
    def __init__(self, mode="guide"):
        self.requests = []
        self.mode = mode

    def reset_episode(self):
        pass

    def start_episode(self, *args, **kwargs):
        pass

    def decide(self, content, schema, history):
        state = json.loads(content[0]["text"].split("\n", 1)[1])
        self.requests.append((state, content, history))
        guide = self.mode == "guide"
        return {"choices": [{"message": {"content": json.dumps({
            "request_id": state["request_id"], "mode": self.mode,
            "subtask": "approach", "reason": "visible object",
            "bbox_count": 1 if guide else 0,
            "target_labels": ["bottle"] if guide else [],
            "target_bboxes": [[0.2, 0.2, 0.8, 0.8]] if guide else [],
            "coarse_trajectories": {
                "left": [[0.1, 0.1], [0.2, 0.2], [0.3, 0.3], [0.5, 0.5]] if guide else None, "right": None,
            },
        })}}]}


class WAM:
    def __init__(self, chunk_length=4):
        self.chunk_length = chunk_length
        self.remaining = 0
        self.calls = []
        self.generations = 0
        self.mode = "sync"
        self.version = 2

    def ping(self):
        return {"visual_prompt_version": self.version, "inference_mode": self.mode}

    def reset(self):
        self.remaining = 0
        self.fresh = True
        return {"type": "reset_ack"}

    def predict_once(self, payload):
        self.calls.append(payload)
        if "visual_prompt" in payload or getattr(self, "fresh", False):
            self.remaining = self.chunk_length
            self.generations += 1
        self.fresh = False
        assert self.remaining > 0, "client must replan before buffer exhaustion"
        self.remaining -= 1
        # Valid EEF20 with identity orientations.
        action = [0, 0, 0.5, 1, 0, 0, 0, 1, 0, 1] * 2
        response = {"action": action, "actions_remaining": self.remaining}
        if "visual_prompt" in payload:
            response["visual_prompt_image"] = base64.b64encode(b"test-image").decode()
        return response


class Task:
    task_name = "adjust_bottle"
    step_lim = 20
    eval_success = False

    def __init__(self, success_at=None, reject=False):
        self.take_action_cnt = 0
        self.actions = []
        self.success_at = success_at
        self.reject = reject

    def get_instruction(self):
        return "adjust the bottle"

    def get_obs(self):
        pose = np.array([0, 0, 0.5, 0, 0, 0, 1], dtype=np.float32)
        return {
            "observation": {"head_camera": {"rgb": np.full((24, 32, 3), self.take_action_cnt, np.uint8)}},
            "endpose": {"left_endpose": pose, "right_endpose": pose,
                        "left_gripper": 1.0, "right_gripper": 1.0},
        }

    def take_action(self, action, action_type):
        self.actions.append(action)
        if self.reject:
            return False
        self.take_action_cnt += 1
        self.eval_success = self.take_action_cnt == self.success_at


def policy(tmp_path, mode="guide", chunk_size=2, chunk_length=4, trajectory_fraction=1.0,
           prompt_mode="bbox_traj"):
    gpt = GPT(mode)
    planner = GPTVisualController(
        model=MODEL, reasoning_effort=EFFORT, base_url=None, client=gpt,
        log_dir=tmp_path,
    )
    model = GPTVisualWAMPolicy(
        planner,
        WAM(chunk_length),
        chunk_size=chunk_size,
        trajectory_fraction=trajectory_fraction,
        prompt_mode=prompt_mode,
    )
    model.reset()
    return model, gpt


def test_trajectory_point_limits_match_schema():
    from benchmarks.robotwin.gpt.visual.controller import (
        VISUAL_GUIDANCE_SCHEMA, GuidanceValidationError, validate_guidance,
    )

    arm = VISUAL_GUIDANCE_SCHEMA["properties"]["coarse_trajectories"]["properties"]["left"]
    assert (arm["anyOf"][0]["minItems"], arm["anyOf"][0]["maxItems"]) == (4, 10)
    payload = {
        "request_id": "r", "mode": "guide", "subtask": "approach", "reason": "visible",
        "bbox_count": 1, "target_labels": ["bottle"], "target_bboxes": [[0.2, 0.2, 0.8, 0.8]],
        "coarse_trajectories": {"left": [[0.1, 0.1]] * 4, "right": None},
    }
    validate_guidance(payload, request_id="r")
    for count in (3, 11):
        payload["coarse_trajectories"]["left"] = [[0.1, 0.1]] * count
        with pytest.raises(GuidanceValidationError, match="4..10 points"):
            validate_guidance(payload, request_id="r")


def test_token_usage_counts_rejected_validation_attempts(tmp_path):
    class RetryGPT(GPT):
        def decide(self, content, schema, history):
            response = super().decide(content, schema, history)
            if len(self.requests) == 1:
                response["choices"][0]["message"]["content"] = "not json"
            response["usage"] = {"input_tokens": 100, "output_tokens": 10}
            return response

    model, _ = policy(tmp_path)
    model.planner.client = RetryGPT()
    record = model.planner.predict(Task().get_obs(), "adjust the bottle", chunk_index=0)
    assert len(record["validation_errors"]) == 1
    summary = model.planner.episode_summary
    assert summary["api_calls"] == 2
    assert summary["token_usage"] == {"input_tokens": 200, "output_tokens": 20}


def test_global_wam_skill_limits_boundary_rule_to_each_arms_first_grasp():
    skill = Path(__file__).resolve().parents[1] / "visual/skills/robotwin-visual-wam"
    instructions = build_developer_instructions(skill, task="blocks_ranking_rgb", instruction="rank blocks")
    assert "Only on each arm's first grasp approach in the episode" in instructions
    assert "Never reapply these rules for retries, regrasping, a new object" in instructions
    assert "On every decision" not in instructions
    assert "0.55 <= ymax < 0.7" in instructions
    assert "xmax <= 0.30" in instructions and "xmin >= 0.70" in instructions
    assert "4–10 ordered `[x,y]` points" in instructions
    assert "pregrasp above the intended grasp site" in instructions
    assert "use a smooth\n  upward arch" in instructions
    assert "(0, 0.5)" in instructions and "(1, 0.5)" in instructions
    assert "When A and B both hold" in instructions
    assert "When only A holds, enter at (0, 0.3) for LEFT or (1, 0.3) for RIGHT" in instructions
    assert "When only B holds, enter at (0, 0.5)" in instructions
    assert "When exactly one holds" not in instructions
    assert "On the first decision only" not in instructions


def test_closed_loop_replans_with_new_observation_and_clears_previous_tail(tmp_path):
    model, gpt = policy(tmp_path)
    task = Task()
    model.step(task, task.get_obs())
    model.step(task, task.get_obs())
    assert len(task.actions) == 4 and model.wam.generations == 2
    assert ["visual_prompt" in call for call in model.wam.calls] == [True, False, True, False]
    assert [entry[0]["environment_step"] for entry in gpt.requests] == [0, 2]
    assert all("gt_chunk_size" not in entry[0] for entry in gpt.requests)
    assert all("execution_chunk_size" not in entry[0] for entry in gpt.requests)
    assert gpt.requests[0][1][-1]["image_url"] != gpt.requests[1][1][-1]["image_url"]
    assert "First decision only" not in gpt.requests[0][1][0]["text"]
    assert "First decision only" not in gpt.requests[1][1][0]["text"]
    assert gpt.requests[1][2]["recent_guidance"][0]["execution"]["executed_steps"] == 2
    expected = action_conversion.eef20d_to_robotwin_ee16d(
        np.asarray([0, 0, 0.5, 1, 0, 0, 0, 1, 0, 1] * 2, dtype=np.float32),
        "canonical",
    )
    np.testing.assert_allclose(task.actions[0], expected)
    assert task.actions[0].shape == (16,)
    assert len(model.wam.calls[0]["state"]) == 20
    assert model.action_frame == "canonical"
    assert (tmp_path / "episode_0000/decision_0000_wam_input.png").is_file()
    assert (tmp_path / "episode_0000/chunk_0001_wam.json").is_file()
    assert not list(tmp_path.rglob("*expert*"))


def test_short_trajectory_uses_arc_length_prefix(tmp_path):
    model, _ = policy(tmp_path, trajectory_fraction=0.25)
    task = Task()
    model.step(task, task.get_obs())
    sent = model.wam.calls[0]["visual_prompt"]["coarse_trajectories"]["left"]
    np.testing.assert_allclose(sent, [[0.1, 0.1], [0.2, 0.2]])
    assert model.episode_summary["wam_trajectory_fraction"] == 0.25


def test_bbox_only_strips_gpt_paths_and_preserves_replanning(tmp_path):
    model, gpt = policy(tmp_path, prompt_mode="bbox_only")
    task = Task()
    model.step(task, task.get_obs())
    model.step(task, task.get_obs())
    assert len(task.actions) == 4 and model.wam.generations == 2
    assert len(gpt.requests) == 2
    for call in model.wam.calls:
        if "visual_prompt" in call:
            cue = call["visual_prompt"]
            assert cue["prompt_mode"] == "bbox_only"
            assert cue["coarse_trajectories"] == {"left": None, "right": None}
            assert cue["target_bboxes"] == [[0.2, 0.2, 0.8, 0.8]]
    assert model.episode_summary["wam_prompt_mode"] == "bbox_only"


def test_traj_only_strips_gpt_boxes_and_preserves_replanning(tmp_path):
    model, gpt = policy(tmp_path, prompt_mode="traj_only")
    task = Task()
    model.step(task, task.get_obs())
    model.step(task, task.get_obs())
    assert len(task.actions) == 4 and model.wam.generations == 2
    assert len(gpt.requests) == 2
    for call in model.wam.calls:
        if "visual_prompt" in call:
            cue = call["visual_prompt"]
            assert cue["prompt_mode"] == "traj_only"
            assert cue["target_bboxes"] == []
            assert cue["coarse_trajectories"]["left"] is not None
    assert model.episode_summary["wam_prompt_mode"] == "traj_only"


def test_short_server_chunk_returns_to_gpt_before_another_generation(tmp_path):
    model, gpt = policy(tmp_path, chunk_size=8, chunk_length=2)
    task = Task()
    model.step(task, task.get_obs())
    assert task.take_action_cnt == 2 and len(gpt.requests) == 1
    model.step(task, task.get_obs())
    assert task.take_action_cnt == 4 and len(gpt.requests) == 2


def test_retryable_codex_error_waits_one_minute_and_continues(tmp_path):
    class RetryGPT(GPT):
        def __init__(self):
            super().__init__()
            self.attempts = 0
            self.recoveries = 0

        def decide(self, content, schema, history):
            self.attempts += 1
            if self.attempts == 1:
                raise CodexAPIError("temporary high demand", retryable=True)
            return super().decide(content, schema, history)

        def recover(self):
            self.recoveries += 1

    delays = []
    gpt = RetryGPT()
    planner = GPTVisualController(
        model=MODEL,
        reasoning_effort=EFFORT,
        base_url=None,
        client=gpt,
        log_dir=tmp_path,
        sleep_fn=delays.append,
    )
    model = GPTVisualWAMPolicy(planner, WAM(), chunk_size=2)
    model.reset()
    task = Task()

    model.step(task, task.get_obs())

    assert gpt.attempts == 2
    assert gpt.recoveries == 1
    assert delays == [60.0]
    assert task.take_action_cnt == 2


def test_rate_limit_retries_forever_without_spending_budget(tmp_path):
    class RateLimitedGPT(GPT):
        def __init__(self):
            super().__init__()
            self.attempts = 0

        def decide(self, content, schema, history):
            self.attempts += 1
            if self.attempts <= 15:
                raise CodexAPIError("Chat API HTTP 429: 限流为: 50/min", retryable=True)
            return super().decide(content, schema, history)

    delays = []
    gpt = RateLimitedGPT()
    planner = GPTVisualController(
        model=MODEL,
        reasoning_effort=EFFORT,
        base_url=None,
        client=gpt,
        log_dir=tmp_path,
        sleep_fn=delays.append,
        max_retries=2,
        max_llm_calls=3,
    )
    model = GPTVisualWAMPolicy(planner, WAM(), chunk_size=2)
    model.reset()
    task = Task()

    model.step(task, task.get_obs())

    assert gpt.attempts == 16
    assert delays == [60.0] * 15
    assert planner.api_calls == 1
    assert planner.episode_summary["rate_limited_calls"] == 15
    assert task.take_action_cnt == 2


def test_give_up_runs_unguided_chunk_and_replans_with_feedback(tmp_path):
    model, gpt = policy(tmp_path, "give_up")
    task = Task()
    model.step(task, task.get_obs())
    assert task.take_action_cnt == 2 and not model._stopped
    assert not any("visual_prompt" in call for call in model.wam.calls)
    assert model.episode_summary["status"] == "running"
    assert model.episode_summary["give_up_overrides"] == 1
    saved = json.loads((tmp_path / "episode_0000/chunk_0000_wam.json").read_text())
    assert saved["unguided_fallback"] and saved["executed_steps"] == 2
    assert "giving up is disabled" in saved["feedback"]

    gpt.mode = "guide"
    model.step(task, task.get_obs())
    execution = gpt.requests[1][2]["recent_guidance"][0]["execution"]
    assert execution["feedback"] == saved["feedback"]
    assert "visual_prompt" in model.wam.calls[2] and task.take_action_cnt == 4


def test_repeated_give_up_runs_to_step_limit_without_success(tmp_path):
    model, _ = policy(tmp_path, "give_up")
    task = Task()
    while not model._stopped:
        model.step(task, task.get_obs())
    assert task.take_action_cnt == task.step_lim and not task.eval_success
    assert model.episode_summary["status"] == "environment_step_limit_exhausted"
    assert model.episode_summary["give_up_overrides"] == task.step_lim // 2


def test_unconfirmed_complete_replans_with_feedback_then_reaches_success(tmp_path):
    model, gpt = policy(tmp_path, "complete")
    task = Task(success_at=1)
    model.step(task, task.get_obs())
    assert task.take_action_cnt == 0 and not task.eval_success
    assert not model.wam.calls and not model._stopped
    assert model.episode_summary["status"] == "running"
    saved = json.loads((tmp_path / "episode_0000/chunk_0000_wam.json").read_text())
    assert saved["executed_steps"] == 0 and not saved["native_success"]
    assert "not confirmed success" in saved["feedback"]

    gpt.mode = "guide"
    model.step(task, task.get_obs())
    execution = gpt.requests[1][2]["recent_guidance"][0]["execution"]
    assert execution["feedback"] == saved["feedback"]
    assert task.eval_success and len(task.actions) == 1
    assert model.episode_summary["status"] == "success"


def test_repeated_complete_is_bounded_by_call_budget(tmp_path):
    model, gpt = policy(tmp_path, "complete")
    model.planner.max_llm_calls = 2
    task = Task()
    for _ in range(3):
        model.step(task, task.get_obs())
    assert len(gpt.requests) == 2
    assert not task.actions and not task.eval_success
    assert model.episode_summary["status"] == "llm_call_budget_exhausted"
    assert model.episode_summary["take_action_cnt"] == 0
    assert task.take_action_cnt == task.step_lim


def test_native_success_stops_mid_chunk(tmp_path):
    model, _ = policy(tmp_path, chunk_size=4)
    task = Task(success_at=1)
    model.step(task, task.get_obs())
    assert task.take_action_cnt == 1
    assert model.episode_summary["status"] == "success"


def test_rejected_action_replans_instead_of_consuming_tail(tmp_path):
    model, gpt = policy(tmp_path)
    task = Task(reject=True)
    model.step(task, task.get_obs())
    assert len(model.wam.calls) == 1
    model.step(task, task.get_obs())
    assert model.wam.generations == 2
    assert gpt.requests[-1][2]["recent_guidance"][0]["execution"]["planner_rejected"]


@pytest.mark.parametrize("field,value", [("version", None), ("mode", "async")])
def test_incompatible_server_fails_before_gpt(tmp_path, field, value):
    model, gpt = policy(tmp_path)
    setattr(model.wam, field, value)
    with pytest.raises(RuntimeError):
        model.reset()
    assert not gpt.requests


def test_invalid_action_is_not_executed(tmp_path):
    model, _ = policy(tmp_path)
    predict = model.wam.predict_once

    def malformed(payload):
        response = predict(payload)
        response["action"][0] = float("nan")
        return response

    model.wam.predict_once = malformed
    task = Task()
    with pytest.raises(ValueError, match="finite"):
        model.step(task, task.get_obs())
    assert not task.actions
    assert model.episode_summary["status"] == "runtime_error"


@pytest.mark.parametrize("chunk_size", [1, 8])
def test_environment_limit_caps_execution_without_limiting_gpt(tmp_path, chunk_size):
    model, gpt = policy(tmp_path, chunk_size=chunk_size)
    task = Task()
    task.step_lim = 1
    model.step(task, task.get_obs())
    assert "execution_chunk_size" not in gpt.requests[0][0]
    assert "gt_chunk_size" not in gpt.requests[0][0]
    assert len(task.actions) == 1


@pytest.mark.parametrize("model_name,expected_backend", [
    (MODEL, "chat"),
    ("gpt-5.2", "chat"),
    ("gemini-2.5-pro", "chat"),
])
@pytest.mark.parametrize("backend_config", [None, "auto"])
def test_get_model_defaults_by_model(monkeypatch, tmp_path, model_name, expected_backend, backend_config):
    created = {}

    def fake_create(backend, **kwargs):
        created["backend"] = backend
        created["kwargs"] = kwargs
        return GPT()

    class FakeWS:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.delenv("GPT_BACKEND", raising=False)
    monkeypatch.delenv("GPT_CODEX_AUTH_HOME", raising=False)
    monkeypatch.setenv("GPT_MODEL", model_name)
    monkeypatch.setenv("GPT_REASONING_EFFORT", EFFORT)
    monkeypatch.setattr(
        "benchmarks.robotwin.gpt.visual.controller.create_gpt_client", fake_create
    )
    monkeypatch.setattr("benchmarks.robotwin.gpt.visual_wam.online.WSPolicyClient", FakeWS)
    model = get_model(
        {
            "gpt_log_dir": str(tmp_path),
            "wam_host": "127.0.0.1",
            "wam_port": 1,
            "chunk_size": 2,
            "gpt_backend": backend_config,
        }
    )
    assert created["backend"] == expected_backend
    assert created["kwargs"]["model"] == model_name
    assert created["kwargs"]["live_image_window"] == 8
    assert created["kwargs"]["visual_replay_images"] == 2
    assert model.planner.gpt_backend == expected_backend
    assert model.action_frame == "canonical"
    assert model.planner.episode_summary is None  # not reset yet
    model.planner.reset()
    assert model.planner.episode_summary["gpt_backend"] == expected_backend


def test_get_model_selects_responses_from_env(monkeypatch, tmp_path):
    created = {}

    def fake_create(backend, **kwargs):
        created["backend"] = backend
        return GPT()

    class FakeWS:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setenv("GPT_BACKEND", "responses")
    monkeypatch.setenv("GPT_MODEL", MODEL)
    monkeypatch.setenv("GPT_REASONING_EFFORT", EFFORT)
    monkeypatch.setattr(
        "benchmarks.robotwin.gpt.visual.controller.create_gpt_client", fake_create
    )
    monkeypatch.setattr("benchmarks.robotwin.gpt.visual_wam.online.WSPolicyClient", FakeWS)
    model = get_model({"gpt_log_dir": str(tmp_path), "gpt_backend": "codex"})
    # Env wins when get_model resolves GPT_BACKEND first.
    assert created["backend"] == BACKEND_RESPONSES
    assert model.planner.gpt_backend == BACKEND_RESPONSES


def test_robotwin_chat_replays_two_front_observations(tmp_path, monkeypatch):
    client = GPT()
    monkeypatch.setenv("GPT_BACKEND", "chat")
    monkeypatch.setattr("benchmarks.robotwin.gpt.visual.controller.create_gpt_client",
                        lambda *args, **kwargs: client)
    monkeypatch.setattr("benchmarks.robotwin.gpt.visual_wam.online.WSPolicyClient",
                        lambda *args, **kwargs: object())
    planner = get_model({"gpt_log_dir": str(tmp_path)}).planner
    planner.reset()
    assert planner.visual_replay_count == 2
    observation = {"observation": {
        name: {"rgb": np.zeros((8, 8, 3), np.uint8)}
        for name in ("head_camera", "left_camera", "right_camera")
    }}
    for step in range(7):
        planner.predict(observation, "move", chunk_index=step)
        images = [item for item in client.requests[-1][1] if item["type"] == "image_url"]
        assert [(item["decision"], item["camera_name"]) for item in images] == [
            (i, "head_camera") for i in range(max(0, step - 2), step + 1)
        ]
    planner.reset()
    planner.predict(observation, "move", chunk_index=0)
    assert len([item for item in client.requests[-1][1] if item["type"] == "image_url"]) == 1


def test_robotwin_chat_token_knobs(tmp_path, monkeypatch):
    client = GPT()
    monkeypatch.setenv("GPT_BACKEND", "chat")
    monkeypatch.setattr("benchmarks.robotwin.gpt.visual.controller.create_gpt_client",
                        lambda *args, **kwargs: client)
    monkeypatch.setattr("benchmarks.robotwin.gpt.visual_wam.online.WSPolicyClient",
                        lambda *args, **kwargs: object())
    observation = {"observation": {"head_camera": {"rgb": np.zeros((8, 8, 3), np.uint8)}}}

    planner = get_model({"gpt_log_dir": str(tmp_path / "default")}).planner
    planner.reset()
    for step in range(10):
        planner.predict(observation, "move", chunk_index=step)
    assert len(client.requests[-1][2]["recent_guidance"]) == 8

    planner = get_model({"gpt_log_dir": str(tmp_path / "short"), "gpt_history_window": 3}).planner
    planner.reset()
    for step in range(5):
        planner.predict(observation, "move", chunk_index=step)
    assert [entry["decision"] for entry in client.requests[-1][2]["recent_guidance"]] == [1, 2, 3]

    planner = get_model({"gpt_log_dir": str(tmp_path / "none"), "gpt_history_window": 0}).planner
    planner.reset()
    for step in range(2):
        planner.predict(observation, "move", chunk_index=step)
    assert client.requests[-1][2] is None


def test_controller_factory_builds_responses_client(tmp_path, monkeypatch):
    monkeypatch.delenv("GPT_BACKEND", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    planner = GPTVisualController(
        model=MODEL,
        reasoning_effort=EFFORT,
        base_url="https://example.test/v1",
        api_key="test-key",
        gpt_backend="responses",
        log_dir=tmp_path,
    )
    assert isinstance(planner.client, ResponsesAPIClient)
    assert planner.gpt_backend == BACKEND_RESPONSES
    planner.client.close()


@pytest.mark.parametrize("invalid_response", [False, True])
def test_call_budget_ends_episode_and_reset_allows_next_episode(tmp_path, invalid_response):
    model, gpt = policy(tmp_path)
    model.planner.max_llm_calls = 1
    decide = gpt.decide
    if invalid_response:
        def invalid(*args, **kwargs):
            response = decide(*args, **kwargs)
            response["choices"][0]["message"]["content"] = "not json"
            return response
        gpt.decide = invalid

    task = Task()
    model.step(task, task.get_obs())
    if not invalid_response:
        model.step(task, task.get_obs())

    executed = 0 if invalid_response else 2
    assert len(task.actions) == executed
    assert len(model.wam.calls) == executed
    assert len(gpt.requests) == 1
    assert task.take_action_cnt == task.step_lim and not task.eval_success
    assert model.episode_summary["status"] == "llm_call_budget_exhausted"
    assert model.episode_summary["take_action_cnt"] == executed
    assert not model.episode_summary["errors"]
    saved = json.loads((tmp_path / "episode_0000/episode_summary.json").read_text())
    assert saved["status"] == "llm_call_budget_exhausted"

    gpt.decide = decide
    model.reset()
    next_task = Task()
    model.step(next_task, next_task.get_obs())
    assert len(next_task.actions) == 2
    assert model.episode_summary["status"] == "running"
