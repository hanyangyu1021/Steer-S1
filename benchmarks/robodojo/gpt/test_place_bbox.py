from pathlib import Path

from benchmarks.robodojo.gpt.visual import controller

SKILL = Path(controller.__file__).parent / "skills" / "robodojo-visual-wam" / "SKILL.md"


def test_bbox_rules_are_task_agnostic(monkeypatch):
    monkeypatch.setattr(controller, "GPTVisualController", lambda **kwargs: kwargs)
    for task in [None, "build_tower", "classify_objects", "fill_pen_holder"]:
        assert controller.create_robodojo_visual_controller(task_name=task)["lock_bbox_count"] is False
    prompt = controller.build_robodojo_planner_prompt({}, "cam_head", 0)
    assert "only if the task description says this task boxes place targets" in prompt
    assert "recipe" not in prompt
    skill = SKILL.read_text()
    assert "recipe" not in skill
    assert "never box a place target" in skill
    assert "task description says this task boxes place targets" in skill
    assert "use one box per object" in skill
