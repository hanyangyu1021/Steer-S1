import numpy as np
import pytest

from benchmarks.robodojo.gpt.task_recipe import build_task_recipe, detailed_instruction


def test_detailed_instruction_is_passed_verbatim():
    text = "## Description\n\nPlace every object.\n\n## Scoring\n\n- 100: done."
    for value in [text, [text], np.array([text]), text.encode()]:
        assert detailed_instruction({"extra_info": {"detailed_instruction": value}}) == text
    recipe = build_task_recipe(text)
    assert recipe.endswith(text)
    assert "Task notes" not in recipe
    noted = build_task_recipe(text, "organize_table")
    assert noted.index(text) < noted.index("# Task notes")
    assert "alarm clock stands upright" in noted
    assert "marked frame" in noted
    assert "Task notes" not in build_task_recipe(text, "stack_bowls_random")
    assert "Task notes" not in build_task_recipe(text, "cover_blocks")
    assert "boxes place targets" not in recipe
    assert "boxes place targets" not in build_task_recipe(text, "stack_blocks")
    assert "boxes place targets" not in build_task_recipe(text, "stack_blocks_by_language")
    assert "boxes place targets" not in build_task_recipe(text, "pick_from_conveyor_by_image")
    assert "boxes place targets" in build_task_recipe(text, "pour_by_language")
    assert "boxes place targets" in build_task_recipe(text, "stack_bowls_random")
    assert "boxes place targets" in build_task_recipe(text, "classify_objects_by_language")


def test_missing_detailed_instruction_fails_loudly():
    for obs in [{}, {"extra_info": {}}, {"extra_info": {"detailed_instruction": " "}}]:
        with pytest.raises(KeyError, match="detailed_instruction"):
            detailed_instruction(obs)
