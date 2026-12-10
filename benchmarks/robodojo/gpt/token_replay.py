"""Replay recorded RoboDojo planner observations to compare GPT token use across session settings.

Every setting sees the same saved camera images in the same order, so differences in
token usage come only from the Codex session window and the number of replayed images.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image

from .backend import resolve_backend
from .codex_backend import EFFORT, MODEL
from .task_recipe import build_task_recipe
from .visual import create_robodojo_visual_controller

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


class _UsageRecorder:
    """Record every model call, including ones the validator rejects and retries."""

    def __init__(self, client):
        self.client = client
        self.calls: list[dict] = []

    def __getattr__(self, name):
        return getattr(self.client, name)

    def decide(self, *args, **kwargs):
        response = self.client.decide(*args, **kwargs)
        self.calls.append(dict(response.get("usage") or {}))
        return response


def _setting(text: str) -> tuple[int, int]:
    window, replay = (int(value) for value in text.split(":"))
    return window, replay


def _observation(source: Path, decision: int) -> dict:
    directory = source / "codex_workspace" / "observations" / f"decision_{decision:04d}"
    return {"observation": {
        camera: {"rgb": np.asarray(Image.open(directory / f"{camera}.jpg").convert("RGB"))}
        for camera in CAMERAS if (directory / f"{camera}.jpg").is_file()
    }}


def replay(source: Path, out: Path, task: str, decisions: int, window: int, replay_images: int) -> dict:
    notes = (source / "codex_workspace" / "NOTES.md").read_text(encoding="utf-8")
    instruction = re.search(r"^Instruction: (.+)$", notes, re.MULTILINE).group(1).strip()
    planner = create_robodojo_visual_controller(
        task_name=task,
        model=os.environ.get("GPT_MODEL", MODEL),
        base_url=os.environ.get("OPENAI_BASE_URL"),
        reasoning_effort=os.environ.get("GPT_REASONING_EFFORT", EFFORT),
        codex_bin=os.environ.get("CODEX_BIN", "codex"),
        gpt_backend=resolve_backend(os.environ.get("GPT_BACKEND")),
        timeout_s=900.0,
        live_image_window=window,
        visual_replay_images=replay_images,
        max_retries=2,
        max_llm_calls=10 * decisions,
        max_image_edge=768,
        jpeg_quality=90,
        log_dir=str(out),
    )
    recorder = _UsageRecorder(planner.client)
    planner.client = recorder
    recipe_file = source / "codex_workspace" / "TASK_RECIPE.md"
    task_recipe = (
        recipe_file.read_text(encoding="utf-8").strip()
        if recipe_file.is_file()
        else build_task_recipe(instruction, task)
    )
    rows = []
    try:
        planner.reset()
        planner.set_episode_context(task=task, instruction=instruction,
                                    task_recipe=task_recipe)
        for decision in range(decisions):
            before = len(recorder.calls)
            record = planner.predict(_observation(source, decision), instruction, chunk_index=decision,
                                     camera_name="cam_head",
                                     auxiliary_camera_names=("cam_left_wrist", "cam_right_wrist"))
            chunk_file = source / f"chunk_{decision:04d}_wam.json"
            if chunk_file.is_file():
                planner.record_wam_chunk(chunk=json.loads(chunk_file.read_text()))
            rows.append({"decision": decision, "mode": record["mode"], "calls": recorder.calls[before:],
                         "context_refresh": getattr(recorder.client, "last_context_refresh", None)})
            print(f"[window={window} replay={replay_images}] decision {decision}: "
                  f"{[call.get('prompt_tokens') for call in recorder.calls[before:]]}", flush=True)
        planner.finish_episode(status="token_replay")
    finally:
        close = getattr(recorder.client, "close", None)
        if callable(close):
            close()

    calls = [call for row in rows for call in row["calls"]]
    total = {key: sum(int(call.get(key, 0)) for call in calls)
             for key in ("prompt_tokens", "cached_input_tokens", "completion_tokens", "reasoning_tokens")}
    total["uncached_input_tokens"] = total["prompt_tokens"] - total["cached_input_tokens"]
    summary = {
        "live_image_window": window,
        "visual_replay_images": replay_images,
        "decisions": len(rows),
        "model_calls": len(calls),
        "context_refreshes": sum(1 for row in rows if row["context_refresh"]),
        "total": total,
        "per_decision": {key: round(value / max(len(rows), 1)) for key, value in total.items()},
        "rows": rows,
    }
    (out / "token_replay.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Recorded episode directory containing codex_workspace/observations")
    parser.add_argument("--task", required=True)
    parser.add_argument("--decisions", type=int, default=16)
    parser.add_argument("--setting", type=_setting, action="append", required=True,
                        help="WINDOW:REPLAY, e.g. 8:8; repeat to compare settings")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for window, replay_images in args.setting:
        out = args.output_dir / f"window{window}_replay{replay_images}"
        out.mkdir(parents=True, exist_ok=True)
        result = replay(args.source, out, args.task, args.decisions, window, replay_images)
        results.append({key: value for key, value in result.items() if key != "rows"})
        (args.output_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    for result in results:
        per = result["per_decision"]
        print(f"window={result['live_image_window']} replay={result['visual_replay_images']}: "
              f"calls={result['model_calls']} refreshes={result['context_refreshes']} "
              f"prompt/decision={per['prompt_tokens']} uncached/decision={per['uncached_input_tokens']} "
              f"output/decision={per['completion_tokens']}", flush=True)


if __name__ == "__main__":
    main()
