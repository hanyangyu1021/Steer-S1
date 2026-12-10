"""Replay whole recorded games through the stateful harness (game.py), frame by frame.

Proprioception and images come from the recording, so the robot's motion does not
depend on the harness; what is scored is whether the harness says the right subtask at
every frame, how late it starts each pick after the human's move, and whether its board
memory ends up with the X cells the robot actually played (bbox_cam_high.npz "cells").

    python -m benchmarks.real_tictactoe.offline_replay --env-file <vlm.env> \\
        --model gpt-4o --episodes 4 --output logs/real_tictactoe_planner/<run>
"""

from __future__ import annotations

import argparse
import collections
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import h5py
import numpy as np

from .game import Proprio, TicTacToeHarness
from .offline_eval import DATASET, right_tcp_pixels
from .recipe import OBSERVE, PICK, PLACE, SUBTASKS, geometry
from .vlm import TicTacToePlanner, load_env_file

POLL_FRAMES = 16  # VLM poll period while observing: 1.6 s at 10 Hz
# annotate_xtrainer_v3_bbox_red.MIN_CELL_RED_GAIN_PX is for 1280x800 frames.
X_RED_PX = geometry.MIN_CELL_RED_GAIN_PX * (848 / 1280) ** 2
SHORT = {PICK: "pick", PLACE: "place", OBSERVE: "observe"}
COLORS = {PICK: (60, 180, 60), PLACE: (200, 80, 200), OBSERVE: (160, 160, 160)}


def read_video(path: Path, rotate: bool = False) -> list[np.ndarray]:
    capture, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = capture.read()
        if not ok:
            return frames
        frames.append(cv2.rotate(frame, cv2.ROTATE_180) if rotate else frame)


def segment_starts(labels: list[str | None], subtask: str) -> list[int]:
    return [index for index, label in enumerate(labels)
            if label == subtask and (index == 0 or labels[index - 1] != subtask)]


def timeline(gt: list[str | None], predicted: list[str], calls: list[dict], path: Path) -> None:
    width, row = len(gt), 26
    image = np.full((row * 2 + 30, width, 3), 255, np.uint8)
    for index, (truth, guess) in enumerate(zip(gt, predicted)):
        if truth is not None:
            image[:row, index] = COLORS[truth]
        image[row + 4:2 * row + 4, index] = COLORS[guess]
    for call in calls:
        cv2.line(image, (call["frame"], 2 * row + 6), (call["frame"], 2 * row + 18), (0, 0, 0), 1)
    cv2.putText(image, "GT", (2, 18), 0, 0.5, (0, 0, 0), 1)
    cv2.putText(image, "harness", (2, row + 22), 0, 0.5, (0, 0, 0), 1)
    cv2.imwrite(str(path), cv2.resize(image, (width * 2, image.shape[0]), interpolation=cv2.INTER_NEAREST))


def replay(episode: Path, planner, output: Path) -> dict:
    meta = json.loads((episode / "meta.json").read_text())
    with h5py.File(episode / "episode.hdf5") as handle:
        eep = handle["observations/state_eep"][:]
        opening = handle["observations/state_qpos"][:, 13]
    with np.load(episode / "bbox_cam_high.npz") as payload:
        played_cells = payload["cells"].tolist()
    tcp = right_tcp_pixels(eep)
    heads = read_video(episode / "cam_high.mp4")
    wrists = read_video(episode / "cam_right_wrist.mp4", rotate=True)
    count = min(len(heads), len(wrists), len(eep))

    gt: list[str | None] = [None] * count
    for segment in meta["subtasks"]:
        for frame in range(segment["start_frame"], min(segment["end_frame"] + 1, count)):
            gt[frame] = segment["text"]

    corners = geometry.detect_board(heads[0])
    harness = TicTacToeHarness(planner, corners, X_RED_PX)
    predicted, boards = [], []
    for frame in range(count):
        proprio = Proprio(float(opening[frame]), float(eep[frame, 10]), tcp[frame])
        predicted.append(harness.step(frame, heads[frame], wrists[frame], proprio,
                                      poll=frame % POLL_FRAMES == 0))
        boards.append("".join(cell or "." for cell in harness.board))

    name = episode.name[8:13]
    timeline(gt, predicted, harness.calls, output / f"{name}_timeline.png")
    scored = [(truth, guess) for truth, guess in zip(gt, predicted) if truth is not None]
    lags = {}
    for subtask in SUBTASKS:
        truth_starts, guess_starts = segment_starts(gt, subtask), segment_starts(predicted, subtask)
        lags[SHORT[subtask]] = [min(guess_starts, key=lambda g: abs(g - t)) - t if guess_starts else None
                                for t in truth_starts]
    result = {
        "episode": episode.name, "frames": len(scored),
        "frame_accuracy": float(np.mean([truth == guess for truth, guess in scored])),
        "confusion": collections.Counter(f"{SHORT[t]} -> {SHORT[g]}" for t, g in scored),
        "start_lag_frames": lags,
        "played_x_cells": played_cells,
        "harness_x_cells": [cell for cell in range(9) if harness.board[cell] == "X"],
        "final_board": boards[-1], "vlm_calls": len(harness.calls),
        "board_changes": [(frame, board) for frame, board in enumerate(boards)
                          if frame == 0 or board != boards[frame - 1]],
    }
    with open(output / f"{name}_calls.jsonl", "w") as handle:
        for call in harness.calls:
            handle.write(json.dumps(call, ensure_ascii=False) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "board_changes"}), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    if args.env_file is not None:
        load_env_file(args.env_file)
    planner = TicTacToePlanner(model=args.model)
    episodes = sorted(path for path in args.dataset_dir.glob("episode_*") if path.is_dir())
    episodes = episodes[:: max(1, len(episodes) // args.episodes)][: args.episodes]
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(episodes)) as pool:
        results = list(pool.map(lambda episode: replay(episode, planner, args.output), episodes))

    confusion = collections.Counter()
    for result in results:
        confusion.update(result["confusion"])
    lags = collections.defaultdict(list)
    for result in results:
        for subtask, values in result["start_lag_frames"].items():
            lags[subtask] += [value for value in values if value is not None]
    summary = {
        "model": planner.model,
        "frame_accuracy": float(np.mean([r["frame_accuracy"] for r in results])),
        "confusion_frames": dict(sorted(confusion.items())),
        "median_start_lag_frames": {key: float(np.median(values)) for key, values in lags.items() if values},
        "x_cells_match": [sorted(r["played_x_cells"]) == r["harness_x_cells"] for r in results],
        "vlm_calls": sum(r["vlm_calls"] for r in results),
        "episodes": results,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({key: value for key, value in summary.items() if key != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
