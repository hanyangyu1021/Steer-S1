import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.robotwin.gpt.codex_backend import CodexAPIError, CodexAppServerClient
from benchmarks.robotwin.gpt.codex_backend.client import (
    _codex_input,
    _is_retryable,
    _status_code,
)
from benchmarks.robotwin.gpt.direct.controller import (
    ACTION_SCHEMA,
    ActionValidationError,
    GPTDirectController,
    LLMBudgetExceeded,
    advance_toward_target,
    extract_current_tcp,
    extract_world_frame_context,
    validate_action,
)
from benchmarks.robotwin.gpt.task_recipe import build_task_recipe


REQUEST_ID = "request-1"
CURRENT = {
    "left": {
        "position": [0.30, 0.20, 0.40],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "gripper": 1.0,
    },
    "right": {
        "position": [0.30, -0.20, 0.40],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
        "gripper": 1.0,
    },
}
CURRENT_TCP = {
    "left": {
        "position": [0.42, 0.20, 0.40],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
    },
    "right": {
        "position": [0.42, -0.20, 0.40],
        "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
    },
}


def response(request_id=REQUEST_ID):
    return {
        "request_id": request_id,
        "mode": "act",
        "reason": "Move the left gripper slightly toward the visible bottle.",
        "memory_update": None,
        "target": {
            "left": {
                "position": [0.32, 0.20, 0.40],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                "gripper_closed": False,
            },
            "right": {
                "position": [0.30, -0.20, 0.40],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
                "gripper_closed": True,
            },
        },
    }


def test_validate_action_builds_robotwin_ee16():
    action, metadata = validate_action(
        response(),
        request_id=REQUEST_ID,
        current_eef=CURRENT,
        max_translation_m=0.05,
        max_rotation_rad=0.35,
    )
    assert action.shape == (16,)
    assert action.dtype == np.float32
    assert action[7] == 1.0
    assert action[15] == 0.0
    assert metadata["target"]["left"]["translation_m"] == pytest.approx(0.02)


def test_validate_action_requires_memory_only_on_summary_turn():
    payload = response()
    payload["memory_update"] = "Stage summary."
    with pytest.raises(ActionValidationError, match="must be null"):
        validate_action(
            payload,
            request_id=REQUEST_ID,
            current_eef=CURRENT,
            max_translation_m=0.05,
            max_rotation_rad=0.35,
        )

    _, metadata = validate_action(
        payload,
        request_id=REQUEST_ID,
        current_eef=CURRENT,
        max_translation_m=0.05,
        max_rotation_rad=0.35,
        memory_update_requested=True,
    )
    assert metadata["memory_update"] == "Stage summary."


def test_advance_toward_target_caps_exec_step_and_closes_loop():
    current = {
        "left": {
            "position": [0.0, 0.0, 0.0],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "gripper": 1.0,
        },
        "right": {
            "position": [0.0, 0.0, 0.0],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "gripper": 1.0,
        },
    }
    target = {
        "left": {
            "position": [0.05, 0.0, 0.0],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "gripper_closed": False,
        },
        "right": {
            "position": [0.0, 0.0, 0.0],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "gripper_closed": True,
        },
    }
    first, meta, done = advance_toward_target(
        current,
        target,
        max_translation_m=0.02,
        max_rotation_rad=0.1,
    )
    assert not done
    assert first[:3] == pytest.approx([0.02, 0.0, 0.0])
    assert meta["left"]["remaining_translation_m"] == pytest.approx(0.05)

    mid = {
        "left": {
            "position": first[:3].tolist(),
            "quaternion_wxyz": first[3:7].tolist(),
            "gripper": float(first[7]),
        },
        "right": {
            "position": first[8:11].tolist(),
            "quaternion_wxyz": first[11:15].tolist(),
            "gripper": float(first[15]),
        },
    }
    second, meta2, done2 = advance_toward_target(
        mid,
        target,
        max_translation_m=0.02,
        max_rotation_rad=0.1,
    )
    assert not done2
    assert second[:3] == pytest.approx([0.04, 0.0, 0.0])

    mid2 = {
        "left": {
            "position": second[:3].tolist(),
            "quaternion_wxyz": second[3:7].tolist(),
            "gripper": float(second[7]),
        },
        "right": {
            "position": second[8:11].tolist(),
            "quaternion_wxyz": second[11:15].tolist(),
            "gripper": float(second[15]),
        },
    }
    final, meta3, done3 = advance_toward_target(
        mid2,
        target,
        max_translation_m=0.02,
        max_rotation_rad=0.1,
    )
    assert done3
    assert final[:3] == pytest.approx([0.05, 0.0, 0.0])
    assert final[15] == 0.0
    assert meta3["left"]["remaining_translation_m"] == pytest.approx(0.01)


def test_codex_input_uses_current_app_server_variants():
    converted = _codex_input(
        [
            {"type": "text", "text": "observe"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,AA==", "detail": "high"},
            },
        ]
    )
    assert converted == [
        {"type": "text", "text": "observe"},
        {
            "type": "image",
            "url": "data:image/jpeg;base64,AA==",
            "detail": "high",
        },
    ]


def test_codex_refreshes_thread_before_live_image_window():
    class FakeTransport:
        def request(self, method, params, timeout_s):
            assert method == "turn/start"
            return {"turn": {"id": "turn-after-refresh"}}

    client = object.__new__(CodexAppServerClient)
    client.thread_id = "old-thread"
    client.transport = FakeTransport()
    client.workspace = None
    client.timeout_s = 10
    client.live_image_window = 8
    client.visual_replay_images = 8
    client._live_image_groups = 8
    client._needs_history_replay = False
    client._recent_image_groups = []
    client._pending_replay_images = []
    client.last_context_refresh = None
    refreshes = []

    def refresh(reason):
        refreshes.append(reason)
        client.thread_id = "new-thread"
        client._live_image_groups = 0
        client._needs_history_replay = True

    client._restart_episode_thread = refresh
    client._wait_for_turn = lambda turn_id, started: {"id": turn_id}
    result = client.decide(
        [
            {"type": "text", "text": "observe"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,AA=="},
            },
        ],
        ACTION_SCHEMA,
    )

    assert refreshes == ["live_image_window"]
    assert client._live_image_groups == 1
    assert result["id"] == "turn-after-refresh"


def test_codex_refresh_replays_only_eight_selected_recent_images():
    class FakeTransport:
        def __init__(self):
            self.params = None

        def request(self, method, params, timeout_s):
            assert method == "turn/start"
            self.params = params
            return {"turn": {"id": "turn-with-visual-replay"}}

    client = object.__new__(CodexAppServerClient)
    client.thread_id = "new-thread"
    client.transport = FakeTransport()
    client.workspace = None
    client.timeout_s = 10
    client.live_image_window = 8
    client.visual_replay_images = 8
    client._live_image_groups = 0
    client._needs_history_replay = True
    client.last_context_refresh = {"reason": "live_image_window"}
    cameras = ("head_camera", "left_camera", "right_camera")
    client._recent_image_groups = [
        [
            {
                "url": f"data:image/jpeg;base64,{decision}{camera_index}==",
                "detail": "high",
                "decision": decision,
                "camera_name": camera,
            }
            for camera_index, camera in enumerate(cameras)
        ]
        for decision in range(3)
    ]
    selected = client._select_replay_images()
    client._pending_replay_images = selected
    client._recent_image_groups = []
    client._wait_for_turn = lambda turn_id, started: {"id": turn_id}

    assert len(selected) == 8
    assert [(item["decision"], item["camera_name"]) for item in selected[:2]] == [
        (0, "head_camera"),
        (0, "left_camera"),
    ]

    result = client.decide(
        [
            {"type": "text", "text": "current state"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,current=="},
                "decision": 3,
                "camera_name": "head_camera",
            },
        ],
        ACTION_SCHEMA,
        history={"stage_summary": "holding"},
    )

    assert result["id"] == "turn-with-visual-replay"
    sent = client.transport.params["input"]
    assert sum(item["type"] == "image" for item in sent) == 9
    assert any("RETAINED VISUAL HISTORY" in item.get("text", "") for item in sent)
    assert client._pending_replay_images == []
    assert client._recent_image_groups[0][0]["decision"] == 3


def test_validate_action_rejects_stale_and_out_of_bounds_targets():
    with pytest.raises(ActionValidationError, match="request_id"):
        validate_action(
            response("stale"),
            request_id=REQUEST_ID,
            current_eef=CURRENT,
            max_translation_m=0.05,
            max_rotation_rad=0.35,
        )

    invalid = response()
    invalid["target"]["left"]["position"] = [0.36, 0.20, 0.40]
    with pytest.raises(ActionValidationError, match="translation"):
        validate_action(
            invalid,
            request_id=REQUEST_ID,
            current_eef=CURRENT,
            max_translation_m=0.05,
            max_rotation_rad=0.35,
        )


def test_validate_action_rejects_rotation_and_bad_quaternion():
    rotated = response()
    rotated["target"]["right"]["quaternion_wxyz"] = [0.9682458, 0.0, 0.0, 0.25]
    with pytest.raises(ActionValidationError, match="rotation"):
        validate_action(
            rotated,
            request_id=REQUEST_ID,
            current_eef=CURRENT,
            max_translation_m=0.05,
            max_rotation_rad=0.35,
        )

    malformed = response()
    malformed["target"]["right"]["quaternion_wxyz"] = [2.0, 0.0, 0.0, 0.0]
    with pytest.raises(ActionValidationError, match="norm"):
        validate_action(
            malformed,
            request_id=REQUEST_ID,
            current_eef=CURRENT,
            max_translation_m=0.05,
            max_rotation_rad=0.35,
        )


class FakeClient:
    def __init__(self):
        self.calls = []

    def decide(self, content, output_schema, history=None):
        self.calls.append(
            {"content": content, "output_schema": output_schema, "history": history}
        )
        state_text = content[0]["text"]
        state = json.loads(state_text.split("\n", 1)[1])
        request_id = state["request_id"]
        payload = response(request_id)
        return {
            "id": f"response-{len(self.calls)}",
            "model": "test-model-versioned",
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
            "choices": [{"message": {"content": json.dumps(payload)}}],
        }


class FakeMemoryClient(FakeClient):
    def decide(self, content, output_schema, history=None):
        self.calls.append(
            {"content": content, "output_schema": output_schema, "history": history}
        )
        state = json.loads(content[0]["text"].split("\n", 1)[1])
        payload = response(state["request_id"])
        if state["memory_update"]["requested"]:
            payload["memory_update"] = (
                "Stage: approaching the target. No grasp is confirmed. "
                "Continue visual alignment."
            )
        return {
            "id": f"response-{len(self.calls)}",
            "model": "test-model-versioned",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "choices": [{"message": {"content": json.dumps(payload)}}],
        }


class FakeRetryClient(FakeClient):
    def __init__(self, failures):
        super().__init__()
        self.failures = failures

    def decide(self, content, output_schema, history=None):
        if self.failures:
            self.calls.append(
                {"content": content, "output_schema": output_schema, "history": history}
            )
            self.failures -= 1
            raise CodexAPIError(
                "Codex Responses HTTP 500: temporary gateway error", retryable=True
            )
        return super().decide(content, output_schema, history)

    def recover(self):
        pass


class FakeRateLimitClient(FakeRetryClient):
    def decide(self, content, output_schema, history=None):
        if self.failures:
            self.calls.append(
                {"content": content, "output_schema": output_schema, "history": history}
            )
            self.failures -= 1
            raise CodexAPIError(
                "Codex turn failed: rate limit exceeded; "
                "codexErrorInfo=rateLimitExceeded",
                retryable=True,
            )
        return FakeClient.decide(self, content, output_schema, history)


class FakeGiveUpClient(FakeClient):
    def decide(self, content, output_schema, history=None):
        self.calls.append(
            {"content": content, "output_schema": output_schema, "history": history}
        )
        state = json.loads(content[0]["text"].split("\n", 1)[1])
        payload = {
            "request_id": state["request_id"],
            "mode": "give_up",
            "reason": "The object has remained outside every camera after repeated searches.",
            "target": None,
            "memory_update": None,
        }
        return {
            "id": "give-up-response",
            "model": "test-model-versioned",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "choices": [{"message": {"content": json.dumps(payload)}}],
        }


def observation():
    image = np.zeros((12, 16, 3), dtype=np.uint8)
    return {
        "observation": {
            "head_camera": {"rgb": image},
            "left_camera": {"rgb": image},
            "right_camera": {"rgb": image},
        },
        "endpose": {
            "left_endpose": [0.30, 0.20, 0.40, 1.0, 0.0, 0.0, 0.0],
            "left_gripper": 1.0,
            "right_endpose": [0.30, -0.20, 0.40, 1.0, 0.0, 0.0, 0.0],
            "right_gripper": 1.0,
        },
    }


def test_extract_world_frame_context_uses_wxyz_pose_order():
    class Pose:
        def __init__(self, p, q):
            self.p = np.asarray(p)
            self.q = np.asarray(q)

    class Entity:
        def __init__(self, pose):
            self._pose = pose

        def get_pose(self):
            return self._pose

    class Camera:
        def __init__(self, pose):
            self.entity = Entity(pose)

    left_base = Pose([-0.3, -0.6, 0.0], [1.0, 0.0, 0.0, 0.0])
    right_base = Pose([0.3, -0.6, 0.0], [0.0, 0.0, 0.0, 2.0])
    head = Camera(Pose([0.0, 0.0, 1.5], [1.0, 0.0, 0.0, 0.0]))
    env = type(
        "Env",
        (),
        {
            "robot": type(
                "Robot",
                (),
                {
                    "left_entity_origion_pose": left_base,
                    "right_entity_origion_pose": right_base,
                },
            )(),
            "cameras": type(
                "Cameras",
                (),
                {
                    "left_camera": None,
                    "right_camera": None,
                    "static_camera_list": [head],
                    "static_camera_name": ["head_camera"],
                },
            )(),
        },
    )()

    context = extract_world_frame_context(env)
    assert context["frame"] == "world"
    assert context["arm_base"]["left"]["position"] == [-0.3, -0.6, 0.0]
    assert context["arm_base"]["right"]["quaternion_wxyz"] == [0.0, 0.0, 0.0, 1.0]
    assert context["camera_pose"]["head_camera"]["position"] == [0.0, 0.0, 1.5]


def test_extract_current_tcp_reads_gripper_centers():
    class Robot:
        @staticmethod
        def get_left_tcp_pose():
            return [0.42, 0.20, 0.40, 1.0, 0.0, 0.0, 0.0]

        @staticmethod
        def get_right_tcp_pose():
            return [0.42, -0.20, 0.40, 1.0, 0.0, 0.0, 0.0]

    current_tcp = extract_current_tcp(type("Env", (), {"robot": Robot()})())
    assert current_tcp == CURRENT_TCP


def test_adjust_bottle_recipe_is_static_and_has_no_live_object_state():
    recipe = build_task_recipe(
        "adjust_bottle",
        instruction="Pick up the bottle using the correct arm",
    )
    assert "check_success" in recipe
    assert "bottle_pose[0] < -0.15" in recipe
    assert "bottle_pose[0] > 0.15" in recipe
    assert "bottle_pose[2] > target_hight" in recipe
    assert "0.306" not in recipe
    assert "do not assume access to hidden object coordinates" in recipe.lower()
    assert "Live instruction: Pick up the bottle using the correct arm" in recipe
    assert "def check_success(self):" in recipe
    assert "self.bottle.get_functional_point(0)" in recipe


def test_generic_recipe_automatically_loads_native_success_checker():
    recipe = build_task_recipe(
        "shake_bottle",
        instruction="Shake the bottle.",
        table_surface_z_m=0.74,
    )
    assert "# Task recipe: shake_bottle" in recipe
    assert "Table surface: world-frame z = 0.7400 m." in recipe
    assert "Native success checker (automatically loaded)" in recipe
    assert "def check_success(self):" in recipe
    assert "bottle_pose[2] > 0.8 + self.table_z_bias" in recipe


def test_codex_developer_instructions_include_task_recipe_once(tmp_path):
    skill_root = (
        Path(__file__).resolve().parent / "skills" / "robotwin-gpt-only"
    )
    client = CodexAppServerClient.__new__(CodexAppServerClient)
    client.skill_root = skill_root
    recipe = build_task_recipe("adjust_bottle", instruction="Lift the bottle.")
    prompt = CodexAppServerClient._developer_instructions(
        client,
        "adjust_bottle",
        "Lift the bottle.",
        tmp_path / "workspace",
        task_recipe=recipe,
    )
    assert prompt.count("# Task recipe: adjust_bottle") == 1
    assert "bottle_pose[0] < -0.15" in prompt
    assert "public success conditions only" in prompt
    assert "hidden-state leak" in prompt
    assert "canonical straight down: `[-0.5, 0.5, -0.5, -0.5]`" in prompt
    assert "test lift of at most 1 cm" in prompt
    assert "Measure this clearance from the nearest edge" in prompt
    assert "not merely from the gripper" in prompt
    assert "not only for immediate ease of grasping" in prompt


class FakeEpisodeClient(FakeClient):
    def __init__(self):
        super().__init__()
        self.starts = []

    def start_episode(self, episode, task, instruction, task_recipe=None):
        self.starts.append(
            {
                "episode": episode,
                "task": task,
                "instruction": instruction,
                "task_recipe": task_recipe,
            }
        )


def test_set_episode_context_injects_task_recipe_once(tmp_path):
    client = FakeEpisodeClient()
    controller = GPTDirectController(
        model="test-model", client=client, log_dir=tmp_path
    )
    controller.reset()
    recipe = build_task_recipe("adjust_bottle", instruction="Lift the bottle.")
    controller.set_episode_context(
        task="adjust_bottle",
        instruction="Lift the bottle.",
        video_path="/tmp/episode0.mp4",
        task_recipe=recipe,
    )
    controller.set_episode_context(
        task="adjust_bottle",
        instruction="Lift the bottle.",
        video_path="/tmp/episode0.mp4",
        task_recipe=recipe,
    )
    assert len(client.starts) == 2
    assert client.starts[0]["task_recipe"] == recipe
    assert "bottle_pose[0] < -0.15" in client.starts[0]["task_recipe"]
    summary = json.loads(
        (tmp_path / "episode_0000" / "episode_summary.json").read_text()
    )
    assert summary["task_recipe"] == recipe


def test_last_execution_feedback_is_sent_on_next_decision(tmp_path):
    client = FakeClient()
    controller = GPTDirectController(
        model="test-model", client=client, log_dir=tmp_path, max_image_edge=8
    )
    controller.reset()
    controller.predict(observation(), "Adjust the bottle.")
    controller.record_execution_feedback(
        {
            "decision": 0,
            "micro_steps": 3,
            "take_action_delta": 3,
            "native_success": False,
        }
    )
    controller.predict(observation(), "Adjust the bottle.")
    second_state = json.loads(client.calls[1]["content"][0]["text"].split("\n", 1)[1])
    assert second_state["last_execution"]["micro_steps"] == 3
    assert "pose_error" not in second_state["last_execution"]
    assert (
        client.calls[1]["history"]["recent_actions"][0]["execution"]["micro_steps"]
        == 3
    )


def test_controller_enforces_per_episode_llm_call_budget(tmp_path):
    client = FakeClient()
    controller = GPTDirectController(
        model="test-model",
        client=client,
        log_dir=tmp_path,
        max_image_edge=8,
        max_llm_calls=1,
    )
    controller.reset()
    controller.predict(observation(), "Adjust the bottle.")
    assert controller.remaining_llm_calls() == 0
    with pytest.raises(LLMBudgetExceeded, match="budget exhausted"):
        controller.predict(observation(), "Adjust the bottle.")
    assert len(client.calls) == 1


def test_controller_accepts_structured_give_up_without_action(tmp_path):
    controller = GPTDirectController(
        model="test-model", client=FakeGiveUpClient(), log_dir=tmp_path
    )
    controller.reset()
    action, metadata = controller.predict(observation(), "Adjust the bottle.")

    assert action is None
    assert metadata["mode"] == "give_up"
    assert metadata["target"] is None
    summary = json.loads((tmp_path / "run_summary.json").read_text())
    assert summary["totals"]["give_ups"] == 1
    assert summary["totals"]["accepted_decisions"] == 0


def test_controller_uses_codex_schema_and_compact_recovery_history(tmp_path):
    client = FakeClient()
    controller = GPTDirectController(
        model="test-model", client=client, log_dir=tmp_path, max_image_edge=8
    )
    world_frame = {
        "frame": "world",
        "arm_base": {
            "left": {
                "position": [-0.3, -0.6, 0.0],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            },
            "right": {
                "position": [0.3, -0.6, 0.0],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            },
        },
        "camera_pose": {
            "head_camera": {
                "position": [0.0, 0.0, 1.5],
                "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            }
        },
    }
    controller.reset()
    first_action, first_meta = controller.predict(
        observation(),
        "Adjust the bottle.",
        current_tcp=CURRENT_TCP,
        world_frame=world_frame,
    )
    second_action, _ = controller.predict(
        observation(),
        "Adjust the bottle.",
        current_tcp=CURRENT_TCP,
        world_frame=world_frame,
    )

    assert first_action.shape == second_action.shape == (16,)
    assert first_meta["model"] == "test-model"
    first_content = client.calls[0]["content"]
    first_state = json.loads(first_content[0]["text"].split("\n", 1)[1])
    second_state = json.loads(client.calls[1]["content"][0]["text"].split("\n", 1)[1])
    assert len(first_content) == 7
    assert set(first_state) == {
        "request_id",
        "decision",
        "current_eef",
        "current_tcp",
        "last_execution",
        "budgets",
        "memory_update",
    }
    assert first_state["current_tcp"] == CURRENT_TCP
    assert "instruction" not in first_state
    assert "arm_base" not in first_state
    assert "camera_pose" not in first_state
    assert not second_state["memory_update"]["requested"]
    assert client.calls[1]["history"]["recent_actions"][0]["decision"] == 0
    assert client.calls[0]["output_schema"]["required"] == [
        "request_id",
        "mode",
        "reason",
        "target",
        "memory_update",
    ]
    assert len(list(tmp_path.rglob("decision_*.json"))) == 2
    summary = json.loads((tmp_path / "run_summary.json").read_text())
    assert summary["totals"]["codex_turns"] == 2
    assert summary["totals"]["api_calls"] == 2
    assert summary["totals"]["accepted_decisions"] == 2
    assert summary["totals"]["token_usage"] == {
        "prompt_tokens": 20,
        "completion_tokens": 10,
        "total_tokens": 30,
    }

    controller.reset()
    controller.predict(observation(), "Adjust the bottle.")
    assert client.calls[2]["history"] == {
        "summary_through_decision": -1,
        "stage_summary": None,
        "recent_actions": [],
    }


def test_controller_replaces_memory_and_bounds_replay_history(tmp_path):
    client = FakeMemoryClient()
    controller = GPTDirectController(
        model="test-model",
        client=client,
        log_dir=tmp_path,
        max_image_edge=8,
        summary_interval=2,
        history_tail=1,
    )
    controller.reset()

    controller.predict(observation(), "Adjust the bottle.")
    controller.record_execution_feedback(
        {
            "decision": 0,
            "micro_steps": 2,
            "take_action_delta": 2,
            "native_success": False,
            "planner_rejected": False,
            "note": "This verbose note must not be replayed.",
        }
    )
    controller.predict(observation(), "Adjust the bottle.")
    summary_state = json.loads(
        client.calls[1]["content"][0]["text"].split("\n", 1)[1]
    )
    assert summary_state["memory_update"] == {
        "requested": True,
        "summarize_through_decision": 0,
        "max_chars": 1200,
    }

    controller.predict(observation(), "Adjust the bottle.")
    replay = client.calls[2]["history"]
    assert replay["summary_through_decision"] == 0
    assert replay["stage_summary"].startswith("Stage: approaching")
    assert [item["decision"] for item in replay["recent_actions"]] == [1]
    assert "note" not in client.calls[1]["history"]["recent_actions"][0]["execution"]

    summary = json.loads(
        (tmp_path / "episode_0000" / "episode_summary.json").read_text()
    )
    assert summary["memory_summary_through_decision"] == 0
    assert summary["memory_summary"].startswith("Stage: approaching")


def test_episode_summary_records_video_execution_and_success(tmp_path):
    controller = GPTDirectController(
        model="test-model", client=FakeClient(), log_dir=tmp_path
    )
    controller.reset()
    controller.set_episode_context(
        task="adjust_bottle",
        instruction="Adjust the bottle.",
        video_path="/tmp/episode0.mp4",
    )
    controller.predict(observation(), "Adjust the bottle.")
    controller.record_execution(success=True, take_action_cnt=1, step_limit=1000)

    summary = json.loads(
        (tmp_path / "episode_0000" / "episode_summary.json").read_text()
    )
    assert summary["status"] == "success"
    assert summary["video_path"] == "/tmp/episode0.mp4"
    assert summary["codex_turns"] == 1
    assert summary["api_calls"] == 1
    assert summary["executed_actions"] == 1
    assert summary["token_usage"]["total_tokens"] == 15


def test_controller_retries_transient_api_errors_and_tracks_unknown_usage(tmp_path):
    sleeps = []
    client = FakeRetryClient(failures=2)
    controller = GPTDirectController(
        model="test-model",
        client=client,
        log_dir=tmp_path,
        transport_retry_delays_s=(5, 15, 30),
        sleep_fn=sleeps.append,
    )
    controller.reset()
    controller.predict(observation(), "Adjust the bottle.")

    assert len(client.calls) == 3
    assert sleeps == [5, 15]
    summary = json.loads((tmp_path / "run_summary.json").read_text())
    assert summary["totals"]["codex_turns"] == 3
    assert summary["totals"]["api_calls"] == 3
    assert summary["totals"]["api_errors"] == 2
    assert summary["totals"]["api_retries"] == 2
    assert summary["totals"]["unreported_token_calls"] == 2
    assert summary["totals"]["token_usage"]["total_tokens"] == 15


def test_controller_can_send_head_camera_without_wrist_views(tmp_path):
    client = FakeClient()
    controller = GPTDirectController(
        model="test-model",
        client=client,
        log_dir=tmp_path,
        max_image_edge=8,
        include_wrist_cameras=False,
    )
    controller.reset()
    controller.predict(observation(), "Adjust the bottle.")

    content = client.calls[0]["content"]
    labels = [
        item["text"]
        for item in content
        if item.get("type") == "text" and item.get("text", "").startswith("Current ")
    ]
    assert labels == ["Current head_camera:"]
    summary = json.loads((tmp_path / "run_summary.json").read_text())
    assert summary["api_parameters"]["camera_names"] == ["head_camera"]


def test_rate_limit_text_is_429_and_uses_longer_backoff(tmp_path):
    message = (
        "Your requests to gpt-5.2 have exceeded rate limit; "
        "codexErrorInfo=rateLimitExceeded"
    )
    assert _is_retryable(message)
    assert _status_code(message) == 429

    sleeps = []
    controller = GPTDirectController(
        model="test-model",
        client=FakeRateLimitClient(failures=2),
        log_dir=tmp_path,
        transport_retry_delays_s=(5, 15, 30),
        sleep_fn=sleeps.append,
    )
    controller.reset()
    controller.predict(observation(), "Adjust the bottle.")

    assert sleeps == [30.0, 60.0]
    summary = json.loads((tmp_path / "run_summary.json").read_text())
    assert summary["totals"]["api_retries"] == 2
    assert summary["episodes"][0]["retry_events"][0]["status_code"] == 429


def test_controller_stops_after_transport_retry_budget(tmp_path):
    sleeps = []
    controller = GPTDirectController(
        model="test-model",
        client=FakeRetryClient(failures=4),
        log_dir=tmp_path,
        transport_retry_delays_s=(5, 15, 30),
        sleep_fn=sleeps.append,
    )
    controller.reset()

    with pytest.raises(CodexAPIError, match="HTTP 500"):
        controller.predict(observation(), "Adjust the bottle.")

    assert sleeps == [5, 15, 30]
    summary = json.loads((tmp_path / "run_summary.json").read_text())
    assert summary["totals"]["api_calls"] == 4
    assert summary["totals"]["api_retries"] == 3
    assert summary["totals"]["unreported_token_calls"] == 4
    assert summary["episodes"][0]["status"] == "api_error"


@pytest.mark.parametrize(
    ("value", "expected"),
    [(True, True), (False, False), ("false", False), ("False", False), ("0", False),
     ("true", True), ("1", True)],
)
def test_include_wrist_cameras_parses_strings(value, expected):
    from benchmarks.robotwin.gpt.direct import _parse_bool

    assert _parse_bool(value, "gpt_include_wrist_cameras") is expected


def test_include_wrist_cameras_rejects_unknown_text():
    from benchmarks.robotwin.gpt.direct import _parse_bool

    with pytest.raises(ValueError, match="gpt_include_wrist_cameras"):
        _parse_bool("maybe", "gpt_include_wrist_cameras")
