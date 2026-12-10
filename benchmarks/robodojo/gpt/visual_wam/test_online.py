import base64

import numpy as np
import pytest

from benchmarks.robodojo.gpt.visual.controller import validate_robodojo_guidance
from benchmarks.robodojo.gpt.visual_wam.online import RoboDojoGPTVisualWAMPolicy
from benchmarks.robodojo.gpt.visual.guidance import GuidanceValidationError
from benchmarks.utils import eef20d_to_robodojo_link6_16d, robodojo_link6_to_eef20d


def guidance(request_id="request"):
    return {
        "request_id": request_id,
        "mode": "guide",
        "subtask": "sweep the blocks",
        "bbox_count": 1,
        "target_labels": ["block"],
        "target_bboxes": [[0.2, 0.3, 0.5, 0.7]],
        "coarse_trajectories": {
            "left": [[0.2, 0.8], [0.25, 0.6], [0.3, 0.5], [0.35, 0.4]],
            "right": None,
        },
        "reason": "the block is visible",
    }


class Planner:
    def __init__(self, log_dir, mode="guide"):
        self.log_dir = log_dir
        self.mode = mode
        self.episode = -1
        self.decision = 0
        self.client = object()
        self.episode_summary = None
        self.chunks = []

    def reset(self):
        self.episode += 1
        self.decision = 0
        self.episode_summary = {"status": "running"}

    def set_episode_context(self, **kwargs):
        self.context = kwargs

    def predict(self, observation, instruction, **kwargs):
        self.observation = observation
        self.predict_kwargs = kwargs
        self.calls = getattr(self, "calls", 0) + 1
        self.decision += 1
        payload = guidance()
        payload["mode"] = self.mode
        if self.mode != "guide":
            payload.update(
                bbox_count=0,
                target_labels=[],
                target_bboxes=[],
                coarse_trajectories={"left": None, "right": None},
            )
        return payload

    def save_execution_frame(self, decision, offset, rgb):
        from PIL import Image
        path = self.log_dir / f"execution_{self.episode}_{decision}_{offset}.jpg"
        Image.fromarray(rgb).save(path)
        return str(path)

    def record_wam_chunk(self, *, chunk):
        self.chunks.append(dict(chunk))

    def record_error(self, **kwargs):
        raise AssertionError(kwargs)

    def finish_episode(self, *, status):
        self.episode_summary["status"] = status


class WAM:
    def __init__(self):
        self.remaining = 0
        self.payloads = []
        self.resets = 0

    def ping(self):
        return {
            "type": "pong",
            "representation": "eef",
            "visual_prompt_version": 2,
            "visual_prompt_coordinate_frames": ["head_camera", "vlm_tshape"],
            "inference_mode": "sync",
        }

    def reset(self):
        self.resets += 1
        self.remaining = 0
        return {"type": "reset_ack"}

    def predict_once(self, payload):
        self.payloads.append(payload)
        if "visual_prompt" in payload or self.remaining <= 0:
            self.remaining = 2
        self.remaining -= 1
        action = np.array(
            [0.1, 0.0, 0.2, 1, 0, 0, 0, 1, 0, 0.4, 0.3, 0.0, 0.2, 1, 0, 0, 0, 1, 0, 0.5],
            dtype=np.float32,
        )
        response = {"action": action.tolist(), "actions_remaining": self.remaining}
        if "visual_prompt" in payload:
            response["visual_prompt_image"] = base64.b64encode(b"png").decode()
        return response

    def close(self):
        pass


def _pose(xyz, grip):
    return {
        "left_ee_pose": np.array([*xyz, 1, 0, 0, 0], np.float32),
        "left_ee_joint_state": np.array([grip], np.float32),
        "right_ee_pose": np.array([0.2, -0.1, 0.3, 1, 0, 0, 0], np.float32),
        "right_ee_joint_state": np.array([0.8], np.float32),
    }


def observation(env_idx=0):
    pose = _pose((0.05, -0.2, 0.15), 0.3)
    return {
        "env_idx": env_idx,
        "instruction": "sweep the blocks into the dustpan",
        "extra_info": {"detailed_instruction": "## Description\n\nSweep every block into the dustpan."},
        "vision": {
            "cam_head": {"color": np.full((240, 320, 3), 40, np.uint8)},
            "cam_left_wrist": {"color": np.full((128, 128, 3), 80, np.uint8)},
            "cam_right_wrist": {"color": np.full((128, 128, 3), 90, np.uint8)},
        },
        "state": pose,
    }


def test_validator_accepts_single_active_arm():
    validate_robodojo_guidance(guidance(), request_id="request")


def test_memory_records_real_observations_not_chunk_drain_requests(tmp_path):
    class HistoryWAM(WAM):
        def __init__(self):
            super().__init__()
            self.observed = []

        def ping(self):
            return {**super().ping(), "history_enabled": True}

        def observe(self, payload):
            self.observed.append(payload)
            return {"type": "observe_ack"}

    wam = HistoryWAM()
    policy = RoboDojoGPTVisualWAMPolicy(Planner(tmp_path), wam, chunk_size=4)
    policy.reset()
    policy.update_obs(observation())
    assert len(policy.get_action()) == 2
    assert [p["observation_step"] for p in wam.observed] == [0]
    assert [p["observation_step"] for p in wam.payloads] == [0, 0]
    assert "visual_prompt" not in wam.observed[0]
    policy.update_obs(observation())  # intermediate executed step
    policy.update_obs(observation())  # next replan
    policy.get_action()
    assert [p["observation_step"] for p in wam.observed] == [0, 1, 2]
    assert [p["observation_step"] for p in wam.payloads[-2:]] == [2, 2]
    policy.reset()
    policy.update_obs(observation())
    assert wam.observed[-1]["observation_step"] == 0


def test_control_step_keeps_history_index_when_renders_are_skipped(tmp_path):
    class HistoryWAM(WAM):
        def __init__(self):
            super().__init__()
            self.observed = []

        def ping(self):
            return {**super().ping(), "history_enabled": True}

        def observe(self, payload):
            self.observed.append(payload)
            return {"type": "observe_ack"}

    wam = HistoryWAM()
    policy = RoboDojoGPTVisualWAMPolicy(Planner(tmp_path), wam, chunk_size=4)
    policy.reset()
    policy.update_obs({**observation(), "control_step": 0})
    policy.get_action()
    policy.update_obs({**observation(), "control_step": 7})
    policy.update_obs({**observation(), "control_step": 32})
    assert [p["observation_step"] for p in wam.observed] == [0, 7, 32]
    assert policy._observation_step == 33


def test_tshape_planner_rejects_legacy_server_before_inference(tmp_path):
    class LegacyWAM(WAM):
        def ping(self):
            capabilities = super().ping()
            capabilities.pop("visual_prompt_coordinate_frames")
            return capabilities

    planner = Planner(tmp_path)
    planner.vlm_image_layout = "tshape"
    wam = LegacyWAM()
    policy = RoboDojoGPTVisualWAMPolicy(planner, wam)
    with pytest.raises(RuntimeError, match="full T-shape coordinates"):
        policy.reset()
    assert wam.payloads == []


def test_first_and_later_plans_use_current_tcp():
    from benchmarks.robodojo.gpt.visual.controller import build_robodojo_planner_prompt

    for decision in [0, 1, 10]:
        prompt = build_robodojo_planner_prompt({"decision": decision}, "cam_head", decision)
        assert "first [x,y] point must be this TCP location" in prompt
        assert "between the fingertips" in prompt
        assert "(0.000,0.624)" not in prompt
        assert "First decision only" not in prompt


def test_validator_rejects_both_arms_null():
    value = guidance()
    value["coarse_trajectories"] = {"left": None, "right": None}
    with pytest.raises(GuidanceValidationError, match="at least one"):
        validate_robodojo_guidance(value, request_id="request")


def test_waiting_arm_contract_matches_validator_and_schema():
    from benchmarks.robodojo.gpt.visual.controller import build_robodojo_planner_prompt
    from benchmarks.robodojo.gpt.visual.guidance import ROBODOJO_GUIDANCE_SCHEMA

    value = guidance()
    value["coarse_trajectories"]["right"] = [[0.8, 0.4]] * 2
    with pytest.raises(GuidanceValidationError, match="4..10 points"):
        validate_robodojo_guidance(value, request_id="request")
    value["coarse_trajectories"]["right"] = [[0.8, 0.4]] * 4
    validate_robodojo_guidance(value, request_id="request")
    arm = ROBODOJO_GUIDANCE_SCHEMA["properties"]["coarse_trajectories"]["properties"]["right"]
    assert (arm["anyOf"][0]["minItems"], arm["anyOf"][0]["maxItems"]) == (4, 10)
    assert "four identical points" in build_robodojo_planner_prompt({}, "cam_head", 0)


def wait_guidance(request_id="request"):
    value = guidance(request_id)
    value.update(
        subtask="wait for the target",
        bbox_count=0,
        target_labels=[],
        target_bboxes=[],
        coarse_trajectories={"left": [[0.2, 0.5]] * 4, "right": [[0.8, 0.5]] * 4},
    )
    return value


def test_validator_accepts_box_free_wait_only_with_both_arms():
    validate_robodojo_guidance(wait_guidance(), request_id="request")
    value = wait_guidance()
    value["coarse_trajectories"]["right"] = None
    with pytest.raises(GuidanceValidationError, match="bbox_count=0 requires both"):
        validate_robodojo_guidance(value, request_id="request")


def test_box_free_wait_sends_traj_only_prompt(tmp_path):
    class WaitPlanner(Planner):
        def predict(self, observation, instruction, **kwargs):
            self.decision += 1
            return wait_guidance()

    wam = WAM()
    policy = RoboDojoGPTVisualWAMPolicy(WaitPlanner(tmp_path), wam, chunk_size=4)
    policy.reset()
    policy.update_obs(observation())
    assert policy.get_action()
    visual_prompt = wam.payloads[0]["visual_prompt"]
    assert visual_prompt["prompt_mode"] == "traj_only"
    assert visual_prompt["target_bboxes"] == []


def test_boxed_guide_keeps_default_prompt_mode(tmp_path):
    wam = WAM()
    policy = RoboDojoGPTVisualWAMPolicy(Planner(tmp_path), wam, chunk_size=4)
    policy.reset()
    policy.update_obs(observation())
    policy.get_action()
    assert "prompt_mode" not in wam.payloads[0]["visual_prompt"]


def test_get_action_drains_sync_chunk_and_converts_link6(tmp_path):
    planner = Planner(tmp_path)
    wam = WAM()
    policy = RoboDojoGPTVisualWAMPolicy(planner, wam, chunk_size=4)
    policy.reset()
    policy.update_obs(observation())
    actions = policy.get_action()

    assert "The LEFT arm appears on the image left" in planner.context["task_recipe"]
    assert "Sweep every block into the dustpan." in planner.context["task_recipe"]
    assert "sweep the blocks into the dustpan" not in planner.context["task_recipe"]
    assert len(actions) == 2
    assert set(planner.observation["observation"]) == {
        "cam_head", "cam_left_wrist", "cam_right_wrist"
    }
    assert planner.predict_kwargs["camera_name"] == "cam_head"
    assert planner.predict_kwargs["auxiliary_camera_names"] == (
        "cam_left_wrist", "cam_right_wrist"
    )
    assert set(actions[0]) == {
        "left_ee_pose",
        "left_ee_joint_state",
        "right_ee_pose",
        "right_ee_joint_state",
    }
    assert actions[0]["left_ee_pose"].shape == (7,)
    assert len(wam.payloads) == 2
    assert "visual_prompt" in wam.payloads[0]
    assert "visual_prompt" not in wam.payloads[1]
    assert len(wam.payloads[0]["state"]) == 20
    assert planner.chunks[0]["returned_steps"] == 2
    assert (tmp_path / "episode_0000/decision_0000_wam_input.png").is_file()


@pytest.mark.parametrize("with_wrists", [False, True])
def test_real_planner_views_and_episode_numbering(tmp_path, with_wrists):
    import json
    from benchmarks.robodojo.gpt.visual.controller import create_robodojo_visual_controller

    class Client:
        def reset_episode(self):
            pass

        def start_episode(self, *args, **kwargs):
            pass

        def decide(self, content, output_schema, history):
            self.content = content
            state = json.loads(content[0]["text"].rsplit("\n", 1)[1])
            payload = guidance(state["request_id"])
            payload["coordinate_frame"] = "vlm_tshape"
            for box in payload["target_bboxes"]:
                box[1] *= 2 / 3
                box[3] *= 2 / 3
            for points in payload["coarse_trajectories"].values():
                if points is not None:
                    for point in points:
                        point[1] *= 2 / 3
            self.payload = payload
            return {"choices": [{"message": {"content": json.dumps(
                payload
            )}}]}

    client = Client()
    planner = create_robodojo_visual_controller(
        model="gemini-2.5-pro", base_url=None, gpt_backend="chat",
        client=client, log_dir=tmp_path,
    )
    policy = RoboDojoGPTVisualWAMPolicy(planner, WAM(), chunk_size=4)
    policy.reset()
    policy.reset()  # connection setup followed by first simulator reset
    policy.reset()  # further unused resets must also be idempotent
    assert planner.episode == 0
    obs = observation()
    if not with_wrists:
        del obs["vision"]["cam_left_wrist"]
        del obs["vision"]["cam_right_wrist"]
    policy.update_obs(obs)
    assert policy.get_action()
    images = [item for item in client.content if item["type"] == "image_url"]
    expected = ["cam_head", "cam_left_wrist", "cam_right_wrist"] if with_wrists else ["cam_head"]
    assert [item["camera_name"] for item in images] == ["vlm_tshape"]
    record = json.loads(next((tmp_path / "episode_0000").glob("decision_*.json")).read_text())
    assert list(record["images"]) == [*expected, "vlm_tshape"]
    assert record["vlm_input_images"] == ["vlm_tshape"]
    assert record["images"]["vlm_tshape"]["sent_shape"] == [768, 640, 3]
    # The VLM composite must not replace the three camera streams for WAM.
    import io
    from PIL import Image
    wam_images = policy.wam.payloads[0]["images"]
    np.testing.assert_array_equal(
        np.asarray(Image.open(io.BytesIO(base64.b64decode(wam_images["head_camera"])))),
        obs["vision"]["cam_head"]["color"],
    )
    assert (wam_images["left_wrist_camera"] is not None) == with_wrists
    assert (wam_images["right_wrist_camera"] is not None) == with_wrists
    assert record["target_bboxes"] == client.payload["target_bboxes"]
    assert record["coarse_trajectories"] == client.payload["coarse_trajectories"]
    assert record["coarse_trajectories"]["right"] is None
    assert record["coordinate_frame"] == "vlm_tshape"
    visual_prompt = policy.wam.payloads[0]["visual_prompt"]
    assert visual_prompt["coordinate_frame"] == "vlm_tshape"
    assert visual_prompt["target_bboxes"] == client.payload["target_bboxes"]
    assert visual_prompt["coarse_trajectories"] == client.payload["coarse_trajectories"]
    assert "never use wrist-image coordinates" in client.content[0]["text"]

    for episode in (1, 2):
        policy.reset()
        previous = json.loads((tmp_path / f"episode_{episode - 1:04d}" / "episode_summary.json").read_text())
        assert previous["status"] == "reset_before_finish"
        assert previous["ended_at"] is not None
        policy.reset()
        assert planner.episode == episode
        policy.update_obs(obs)
        assert policy.get_action()
        assert list((tmp_path / f"episode_{episode:04d}").glob("decision_0000_*.json"))

    planner.finish_episode(status="success")
    policy.reset()
    completed = json.loads((tmp_path / "episode_0002/episode_summary.json").read_text())
    assert completed["status"] == "success"
    assert completed["ended_at"] is not None
    assert planner.episode == 3


@pytest.mark.parametrize("mode", ["guide", "complete", "give_up"])
def test_chunk_works_with_real_controller_history(tmp_path, mode):
    from types import MethodType
    from benchmarks.robodojo.gpt.visual.planner import GPTVisualController

    planner = Planner(tmp_path, mode=mode)
    planner.history = [{}]
    planner._episode_dir = lambda: tmp_path
    planner.record_wam_chunk = MethodType(GPTVisualController.record_wam_chunk, planner)
    policy = RoboDojoGPTVisualWAMPolicy(planner, WAM(), chunk_size=4)
    policy.reset()
    policy.update_obs(observation())
    assert policy.get_action()
    assert planner.history[-1]["execution"]["end_step"] is None
    assert (tmp_path / "chunk_0000_wam.json").is_file()


def test_complete_returns_hold_without_wam(tmp_path):
    planner = Planner(tmp_path, mode="complete")
    wam = WAM()
    policy = RoboDojoGPTVisualWAMPolicy(planner, wam, chunk_size=4)
    policy.reset()
    obs = observation()
    policy.update_obs(obs)
    actions = policy.get_action()
    assert len(actions) == 1
    assert wam.payloads == []
    expected = eef20d_to_robodojo_link6_16d(
        robodojo_link6_to_eef20d(
            obs["state"]["left_ee_pose"],
            obs["state"]["right_ee_pose"],
            obs["state"]["left_ee_joint_state"],
            obs["state"]["right_ee_joint_state"],
        )
    )
    np.testing.assert_allclose(actions[0]["left_ee_pose"], expected[:7], atol=1e-5)


def test_give_up_reasks_without_moving_until_guide(tmp_path):
    planner = Planner(tmp_path, mode="give_up")
    wam = WAM()
    policy = RoboDojoGPTVisualWAMPolicy(
        planner, wam, chunk_size=4, max_give_ups=3
    )
    policy.reset()
    resets_after_setup = wam.resets

    def predict(observation, instruction, **kwargs):
        planner.observation = observation
        planner.predict_kwargs = kwargs
        planner.calls = getattr(planner, "calls", 0) + 1
        planner.decision += 1
        planner.mode = "guide" if planner.calls == 2 else "give_up"
        payload = guidance()
        payload["mode"] = planner.mode
        if planner.mode != "guide":
            payload.update(
                bbox_count=0,
                target_labels=[],
                target_bboxes=[],
                coarse_trajectories={"left": None, "right": None},
            )
        return payload

    planner.predict = predict
    policy.update_obs(observation())
    assert len(policy.get_action()) == 2
    assert planner.calls == 2
    assert "success conditions" in planner.predict_kwargs["reconsider"]
    assert planner.chunks[0]["give_up_reprompt"] is True
    assert planner.chunks[0]["returned_steps"] == 0
    assert planner.chunks[-1]["returned_steps"] == 2
    assert planner.episode_summary["give_up_reprompts"] == 1
    assert wam.resets == resets_after_setup
    assert "visual_prompt" in wam.payloads[0]
    assert planner.episode_summary["status"] == "running"


def test_persistent_give_up_holds_without_ending(tmp_path):
    planner = Planner(tmp_path, mode="give_up")
    wam = WAM()
    policy = RoboDojoGPTVisualWAMPolicy(
        planner, wam, chunk_size=4, max_give_ups=2
    )
    policy.reset()
    policy.update_obs(observation())
    assert len(policy.get_action()) == 1
    assert planner.calls == 2
    assert wam.payloads == []
    assert planner.episode_summary["status"] == "running"
    assert planner.episode_summary["give_up_reprompts"] == 2

    policy.update_obs(observation())
    assert len(policy.get_action()) == 1
    assert planner.episode_summary["status"] == "running"
    assert planner.episode_summary["give_up_reprompts"] == 4


def test_rejects_multi_env_batch(tmp_path):
    policy = RoboDojoGPTVisualWAMPolicy(Planner(tmp_path), WAM())
    policy.reset()
    with pytest.raises(ValueError, match="single-env"):
        policy.update_obs_batch([observation(0), observation(1)])
