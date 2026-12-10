"""Select which RoboDojo tasks receive GPT visual guidance."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# An explicit list replaces the evaluation default; checkpoint restrictions
# still apply. An empty list enables guidance on all eligible tasks.
EXTRA_ENV = "ROBODOJO_TEXT_ONLY_TASKS"
DEFAULT_TEXT_ONLY_TASKS = frozenset({
    "fill_pen_holder",
    "insert_key",
    "insert_tubes",
    "play_Xylophone",
    "pour_balls_into_vase",
    "press_by_number",
    "swap_T",
})


def uses_visual_guidance(task: str, text_only: set[str] | frozenset[str]) -> bool:
    return task not in text_only and (EXTRA_ENV in os.environ or task not in DEFAULT_TEXT_ONLY_TASKS)


def text_only_tasks(ckpt_dir: str | Path) -> list[str]:
    from omegaconf import OmegaConf

    config = OmegaConf.load(Path(ckpt_dir) / "config.yaml")
    tasks = OmegaConf.select(config, "dataloader.visual_prompt_disabled_tasks", default=None) or []
    extra = (task.strip() for task in os.environ.get(EXTRA_ENV, "").split(","))
    return sorted({str(task) for task in tasks} | {task for task in extra if task})


if __name__ == "__main__":
    # run_eval.py runs under a launcher python without omegaconf; it calls this via --policy-python.
    print(json.dumps(text_only_tasks(sys.argv[1])))
