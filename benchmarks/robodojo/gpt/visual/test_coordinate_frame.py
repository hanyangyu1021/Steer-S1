"""Regression coverage for one full-mosaic frame across planner, logs and WAM."""

import json
from copy import deepcopy

import numpy as np
import pytest

from benchmarks.robodojo.gpt.visual.controller import build_robodojo_planner_prompt
from benchmarks.robodojo.gpt.visual.guidance import (
    ROBODOJO_GUIDANCE_SCHEMA,
    GuidanceValidationError,
)
from benchmarks.robodojo.gpt.visual.planner import GPTVisualController


def build_tower_response():
    # Actual decision_0000 from the 2026-10-30 build_tower failure.
    return {
        "coordinate_frame": "vlm_tshape",
        "mode": "guide",
        "subtask": "Pick the left inner white block",
        "bbox_count": 1,
        "target_labels": ["left_inner_white_block"],
        "target_bboxes": [[0.345, 0.281, 0.402, 0.338]],
        "coarse_trajectories": {
            "left": [[0.181, 0.371], [0.26, 0.27], [0.373, 0.25],
                     [0.373, 0.309], [0.373, 0.24], [0.435, 0.26], [0.435, 0.31]],
            "right": [[0.816, 0.371]] * 4,
        },
        "reason": "The white block is visible in the head panel",
    }


class Client:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def decide(self, content, schema, history):
        self.calls.append(deepcopy((content, schema, history)))
        state = json.loads(content[0]["text"].rsplit("\n", 1)[1])
        payload = deepcopy(self.responses[min(len(self.calls) - 1, len(self.responses) - 1)])
        payload["request_id"] = state["request_id"]
        return {"choices": [{"message": {"content": json.dumps(payload)}}]}


def planner(tmp_path, responses, *, layout="tshape", retries=0):
    controller = GPTVisualController(
        model="gemini-2.5-pro", base_url=None, gpt_backend="chat",
        client=Client(responses), log_dir=tmp_path, vlm_image_layout=layout,
        max_retries=retries, planner_prompt_builder=build_robodojo_planner_prompt,
    )
    controller.reset()
    return controller


def predict(controller):
    return controller.predict(
        {"observation": {"head_camera": {"rgb": np.zeros((480, 640, 3), np.uint8)}}},
        "Build a tower", chunk_index=controller.decision,
    )


def test_build_tower_same_coordinates_in_overlay_and_history(tmp_path):
    raw = build_tower_response()
    controller = planner(tmp_path, [raw])
    overlays = []
    write_overlay = controller._write_overlay
    def capture_overlay(decision, rgb, guidance):
        assert rgb.shape == (768, 640, 3)
        overlays.append(deepcopy(guidance))
        return write_overlay(decision, rgb, guidance)
    controller._write_overlay = capture_overlay
    result = predict(controller)
    expected_box = raw["target_bboxes"]
    np.testing.assert_allclose(result["target_bboxes"], expected_box)
    for arm, points in raw["coarse_trajectories"].items():
        assert result["coarse_trajectories"][arm] == points
    assert result["coordinate_frame"] == "vlm_tshape"
    assert result["image"]["sent_shape"] == [768, 640, 3]
    from PIL import Image
    with Image.open(result["overlay_path"]) as overlay:
        assert overlay.width == 640 and overlay.height > 768  # text header
    np.testing.assert_allclose(overlays[0]["target_bboxes"], expected_box)
    assert overlays[0]["coarse_trajectories"] == result["coarse_trajectories"]
    assert json.loads(result["raw_response"])["target_bboxes"] == raw["target_bboxes"]
    saved = json.loads(next((tmp_path / "episode_0000").glob("decision_*.json")).read_text())
    assert saved["target_bboxes"] == result["target_bboxes"]
    schema = controller.client.calls[0][1]
    assert "coordinate_frame" in schema["required"]
    assert schema["properties"]["coordinate_frame"]["enum"] == ["vlm_tshape"]
    assert "coordinate_frame" not in ROBODOJO_GUIDANCE_SCHEMA["required"]

    history_before = deepcopy(controller.history)
    second = predict(controller)
    recent = controller.client.calls[1][2]["recent_guidance"][0]
    assert recent["coordinate_frame"] == "vlm_tshape"
    np.testing.assert_allclose(recent["target_bboxes"], raw["target_bboxes"])
    for arm in ("left", "right"):
        np.testing.assert_allclose(recent["coarse_trajectories"][arm], raw["coarse_trajectories"][arm])
    assert controller.history[0] == history_before[0]
    assert second["target_bboxes"] == result["target_bboxes"]


@pytest.mark.parametrize("invalid", ["missing_frame", "head_frame", "wrist_bbox", "wrist_start", "wrist_end"])
def test_rejects_ambiguous_frame_or_wrist_locations(tmp_path, invalid):
    raw = build_tower_response()
    if invalid == "missing_frame":
        raw.pop("coordinate_frame")
    elif invalid == "head_frame":
        raw["coordinate_frame"] = "head_camera"
    elif invalid == "wrist_bbox":
        raw["target_bboxes"][0][3] = 0.8
    else:
        index = 0 if invalid == "wrist_start" else -1
        raw["coarse_trajectories"]["left"][index][1] = 0.8
    controller = planner(tmp_path, [raw])
    with pytest.raises(GuidanceValidationError, match="T-shape"):
        predict(controller)
    assert controller.decision == 0
    assert controller.history == []
    assert not list((tmp_path / "episode_0000").glob("decision_*.json"))


def test_retry_keeps_only_the_accepted_response(tmp_path):
    bad = build_tower_response()
    bad["target_bboxes"][0][3] = 0.8
    controller = planner(tmp_path, [bad, build_tower_response()], retries=1)
    result = predict(controller)
    assert len(controller.client.calls) == 2
    assert "HEAD panel" in controller.client.calls[1][0][-1]["text"]
    assert result["target_bboxes"] == build_tower_response()["target_bboxes"]
    assert controller.decision == 1


def test_null_bbox_arm_and_offscreen_clearance_are_preserved(tmp_path):
    raw = build_tower_response()
    raw["target_bboxes"] = [None]
    raw["coarse_trajectories"]["right"] = None
    raw["coarse_trajectories"]["left"][1] = [0.26, -0.1]
    result = predict(planner(tmp_path, [raw]))
    assert result["target_bboxes"] == [None]
    assert result["coarse_trajectories"]["right"] is None
    assert result["coarse_trajectories"]["left"][1] == [0.26, -0.1]


@pytest.mark.parametrize("mode", ["complete", "give_up"])
def test_terminal_decisions_have_no_geometry(tmp_path, mode):
    raw = build_tower_response()
    raw.update(mode=mode, bbox_count=0, target_labels=[], target_bboxes=[],
               coarse_trajectories={"left": None, "right": None})
    result = predict(planner(tmp_path, [raw]))
    assert result["mode"] == mode
    assert result["target_bboxes"] == []
    assert result["coarse_trajectories"] == {"left": None, "right": None}


def test_separate_camera_contract_is_unchanged(tmp_path):
    raw = build_tower_response()
    raw.pop("coordinate_frame")
    controller = planner(tmp_path, [raw], layout="separate")
    result = predict(controller)
    assert result["target_bboxes"] == raw["target_bboxes"]
    assert result["coarse_trajectories"] == raw["coarse_trajectories"]
    assert "coordinate_frame" not in controller.guidance_schema["required"]
