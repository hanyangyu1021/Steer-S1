"""Score the tic-tac-toe planner on recorded episodes before running it on the robot.

Frames come from the converted 10 Hz episodes (the WAM's own inputs). Ground truth:

  subtask     meta.json subtask annotation at the frame
  pick box    "red game piece" track from bbox_cam_high.npz (pick and place subtasks)
  place box   "target board cell" track (the cell the operator actually chose)
  gripper     right TCP projected with the xtrainer_tictactoe.yaml calibration

The operator's cell is one legal move among several, so cell agreement is a lower
bound on planner quality; inspect the overlays for the rest.

    VLM_BASE_URL=... VLM_API_KEY=... VLM_MODEL=... \\
    python -m benchmarks.real_tictactoe.offline_eval --episodes 10 \\
        --output outputs/real_tictactoe_planner/<run>
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from .recipe import OBSERVE, PHRASES, SUBTASKS, geometry, iou, snap, state_text, user_content
from .vlm import PlannerError, TicTacToePlanner, load_env_file

DATASET = Path(os.environ.get("XTRAINER_TICTACTOE_ROOT", "/path/to/xtrainer_tictactoe/tic_tac_toe"))
K = np.array([[406.786, 0, 418.671], [0, 406.617, 232.814], [0, 0, 1]])
D = np.array([-0.02408488, 0.01882093, -0.00020444, -0.00007784, -0.00271023])
C2R = np.array([[-0.01897023, 0.87151409, -0.49000339, 0.49334547],
                [0.99966445, 0.00788731, -0.02467323, -0.51951947],
                [-0.01763826, -0.49030703, -0.87137128, 0.84959556], [0, 0, 0, 1]])
RIGHT_TCP_OFFSET = np.array([0.0, 0.0, 0.24])
# Eval-time trajectory prompt: traj_horizon_chunks max (2) x 33 frames at 10 Hz.
HORIZON_FRAMES = 66
STATE_LOOKBACK_FRAMES = 10


def read_frames(path: Path, wanted: set[int], rotate: bool = False) -> dict[int, np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames, index = {}, 0
    while index <= max(wanted):
        ok, frame = capture.read()
        if not ok:
            break
        if index in wanted:
            frames[index] = cv2.rotate(frame, cv2.ROTATE_180) if rotate else frame
        index += 1
    return frames


def right_tcp_pixels(eep: np.ndarray) -> np.ndarray:
    tcp = eep[:, 8:11] + Rotation.from_quat(eep[:, 11:15]).as_matrix() @ RIGHT_TCP_OFFSET
    camera = (np.linalg.inv(C2R) @ np.c_[tcp, np.ones(len(tcp))].T).T[:, :3]
    return cv2.projectPoints(camera, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)


def sample_cases(episodes: list[Path], per_segment: tuple[float, ...]) -> list[dict]:
    cases = []
    for episode in episodes:
        meta = json.loads((episode / "meta.json").read_text())
        with h5py.File(episode / "episode.hdf5") as handle:
            eep = handle["observations/state_eep"][:]
            opening = handle["observations/state_qpos"][:, 13]
        tcp = right_tcp_pixels(eep)
        with np.load(episode / "bbox_cam_high.npz") as payload:
            boxes, valid = payload["boxes"], payload["valid"]
        width, height = 848, 480
        frames = []
        for segment in meta["subtasks"]:
            start, end = segment["start_frame"], segment["end_frame"]
            for fraction in per_segment:
                frame = int(round(start + fraction * (end - start)))
                gt = {"subtask": segment["text"], "tcp_px": tcp[frame].round(1).tolist(),
                      "trajectory_px": tcp[frame:frame + HORIZON_FRAMES].round(1).tolist()}
                for slot, phrase in enumerate(PHRASES):
                    gt[phrase] = ((boxes[frame, slot] * [width, height, width, height]).round(1).tolist()
                                  if valid[frame, slot] else None)
                before = max(0, frame - STATE_LOOKBACK_FRAMES)
                state = state_text(opening[frame], eep[frame, 10], opening[before], eep[before, 10])
                frames.append({"episode": episode, "frame": frame, "gt": gt, "state": state})
        wanted = {case["frame"] for case in frames}
        heads = read_frames(episode / "cam_high.mp4", wanted)
        wrists = read_frames(episode / "cam_right_wrist.mp4", wanted, rotate=True)
        board = geometry.detect_board(heads[min(wanted)])
        for case in frames:
            case.update(head=heads[case["frame"]], wrist=wrists[case["frame"]], board=board)
        cases.extend(frames)
    return cases


class OraclePlanner:
    """Ground truth in VLM output format, boxes jittered by up to 3% of the image."""

    model = "oracle"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def decide(self, case: dict) -> tuple[dict, dict]:
        gt = case["gt"]
        height, width = case["head"].shape[:2]
        scale = np.array([width, height, width, height]) / 1000.0

        def to_vlm(box):
            if box is None or gt["subtask"] == OBSERVE:
                return None
            return (np.asarray(box) / scale + self.rng.integers(-30, 31, 4)).clip(0, 1000).astype(int).tolist()

        path = None
        if gt["subtask"] != OBSERVE:
            path = np.asarray(gt["trajectory_px"])[np.linspace(0, len(gt["trajectory_px"]) - 1, 5).astype(int)]
            path = (path / scale[:2] + self.rng.integers(-30, 31, path.shape)).clip(0, 1000).astype(int).tolist()
        cell = -1
        if gt["target board cell"] is not None and case["board"] is not None:
            box = np.asarray(gt["target board cell"])
            cell = int(geometry.board_cell(case["board"], (box[:2] + box[2:]) / 2)[0])
        decision = {
            "board": [""] * 9, "human_hand_in_workspace": False,
            "gripper_holding_piece": gt["subtask"] == SUBTASKS[1], "game_over": False,
            "subtask": gt["subtask"], "target_cell": cell if gt["subtask"] != OBSERVE else -1,
            "pick_bbox": to_vlm(gt["red game piece"]), "place_bbox": to_vlm(gt["target board cell"]),
            "right_gripper_point": (np.asarray(gt["tcp_px"]) / scale[:2]).astype(int).tolist(),
            "right_trajectory": path, "reason": "oracle",
        }
        return decision, {"latency_s": 0.0, "usage": None, "attempt": 1}


def draw(case: dict, decision: dict, guidance: dict) -> np.ndarray:
    head = case["head"].copy()
    gt = case["gt"]
    for phrase, color in zip(PHRASES, ((0, 160, 0), (160, 0, 160))):
        if gt[phrase] is not None:
            x1, y1, x2, y2 = np.asarray(gt[phrase]).astype(int)
            cv2.rectangle(head, (x1, y1), (x2, y2), color, 1)
    for (phrase, box), color in zip(guidance["boxes_px"], ((0, 255, 0), (255, 0, 255))):
        x1, y1, x2, y2 = np.asarray(box).astype(int)
        cv2.rectangle(head, (x1, y1), (x2, y2), color, 3)
    cv2.polylines(head, [np.asarray(gt["trajectory_px"]).astype(np.int32)], False, (255, 160, 0), 1, cv2.LINE_AA)
    if guidance["raw_right_trajectory_px"] is not None:
        cv2.polylines(head, [np.asarray(guidance["raw_right_trajectory_px"]).astype(np.int32)], False,
                      (0, 200, 255), 1, cv2.LINE_AA)
        path = np.asarray(guidance["right_trajectory_px"]).astype(np.int32)
        cv2.polylines(head, [path], False, (0, 255, 255), 2, cv2.LINE_AA)
        for point in path:
            cv2.circle(head, tuple(point), 3, (0, 255, 255), -1)
    cv2.circle(head, tuple(np.asarray(gt["tcp_px"]).astype(int)), 6, (255, 120, 0), -1)
    if guidance["right_gripper_point_px"] is not None:
        cv2.drawMarker(head, tuple(np.asarray(guidance["right_gripper_point_px"]).astype(int)),
                       (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
    ok = "OK" if decision["subtask"] == gt["subtask"] else "WRONG"
    wrist_height = head.shape[0] // 2
    wrist = cv2.resize(case["wrist"], (round(case["wrist"].shape[1] * wrist_height / case["wrist"].shape[0]),
                                       wrist_height))
    column = np.zeros((head.shape[0], wrist.shape[1], 3), np.uint8)
    column[:wrist_height] = wrist
    head = np.hstack([head, column])
    header = np.full((54, head.shape[1], 3), 20, np.uint8)
    cv2.putText(header, f"{case['episode'].name[8:13]} f{case['frame']}  GT: {gt['subtask']}",
                (6, 20), 0, 0.55, (255, 255, 255), 1)
    cv2.putText(header, f"VLM: {decision['subtask']} [{ok}] cell={guidance['target_cell']}  "
                f"board={''.join(c or '.' for c in decision['board'])}", (6, 44), 0, 0.55,
                (0, 255, 0) if ok == "OK" else (0, 0, 255), 1)
    return np.vstack([header, head])


def resample(path: np.ndarray, count: int = 16) -> np.ndarray:
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if lengths[-1] < 1e-6:
        return np.repeat(path[:1], count, axis=0)
    samples = np.linspace(0, lengths[-1], count)
    return np.stack([np.interp(samples, lengths, path[:, axis]) for axis in range(2)], axis=1)


def score(case: dict, decision: dict, guidance: dict) -> dict:
    gt = case["gt"]
    boxes = dict(guidance["boxes_px"])
    raw = {PHRASES[0]: guidance["raw_pick_px"], PHRASES[1]: guidance["raw_place_px"]}
    result = {"subtask_correct": decision["subtask"] == gt["subtask"]}
    for phrase in PHRASES:
        if gt[phrase] is not None and gt["subtask"] != OBSERVE:
            target = np.asarray(gt[phrase])
            result[f"{phrase} iou"] = iou(np.asarray(boxes[phrase]) if phrase in boxes else None, target)
            result[f"{phrase} raw iou"] = iou(None if raw[phrase] is None else np.asarray(raw[phrase]), target)
    truth = np.asarray(gt["trajectory_px"])
    for name, key in (("trajectory", "right_trajectory_px"), ("raw trajectory", "raw_right_trajectory_px")):
        if gt["subtask"] != OBSERVE and guidance[key] is not None:
            path = np.asarray(guidance[key])
            result[f"{name} mean error px"] = float(np.linalg.norm(resample(path) - resample(truth), axis=1).mean())
            result[f"{name} end error px"] = float(np.linalg.norm(path[-1] - truth[-1]))
    if guidance["right_gripper_point_px"] is not None:
        result["gripper_point_error_px"] = float(np.linalg.norm(
            np.asarray(guidance["right_gripper_point_px"]) - np.asarray(gt["tcp_px"])))
    if gt["target board cell"] is not None and case["board"] is not None:
        box = np.asarray(gt["target board cell"])
        result["gt_cell"] = geometry.board_cell(case["board"], (box[:2] + box[2:]) / 2)[0]
        result["cell_agrees"] = result["gt_cell"] == guidance["target_cell"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--segment-fractions", type=float, nargs="+", default=[0.15, 0.6])
    parser.add_argument("--no-wrist", action="store_true")
    parser.add_argument("--no-state", action="store_true", help="Withhold gripper opening and height")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-json-schema", action="store_true",
                        help="Use response_format json_object for providers without json_schema")
    parser.add_argument("--env-file", type=Path, default=None,
                        help="RoboDojo-style env file with OPENAI_API_KEY / OPENAI_BASE_URL / proxies")
    parser.add_argument("--model", default=None, help="Overrides VLM_MODEL / GPT_MODEL, e.g. gpt-4o")
    parser.add_argument("--oracle", action="store_true",
                        help="Answer with jittered ground truth to test snapping and scoring offline")
    args = parser.parse_args()

    if args.env_file is not None:
        load_env_file(args.env_file)
    planner = OraclePlanner() if args.oracle else TicTacToePlanner(
        model=args.model, json_schema=not args.no_json_schema)
    episodes = sorted(path for path in args.dataset_dir.glob("episode_*") if path.is_dir())
    episodes = episodes[:: max(1, len(episodes) // args.episodes)][: args.episodes]
    cases = sample_cases(episodes, tuple(args.segment_fractions))
    out = args.output
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    print(f"{len(cases)} frames from {len(episodes)} episodes, model={planner.model}", flush=True)

    def run(case):
        if args.oracle:
            decision, metadata = planner.decide(case)
        else:
            content = user_content(case["head"], None if args.no_wrist else case["wrist"],
                                   None if args.no_state else case["state"])
            decision, metadata = planner.decide(content)
        guidance = snap(decision, case["head"], case["board"], np.asarray(case["gt"]["tcp_px"]))
        return case, decision, guidance, metadata

    records, failures = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run, case) for case in cases]
        for future in as_completed(futures):
            try:
                case, decision, guidance, metadata = future.result()
            except PlannerError as error:
                failures += 1
                print("FAIL", error, flush=True)
                continue
            metrics = score(case, decision, guidance)
            name = f"{case['episode'].name[8:13]}_f{case['frame']:04d}"
            cv2.imwrite(str(out / "overlays" / f"{name}.jpg"), draw(case, decision, guidance))
            records.append({"id": name, "episode": case["episode"].name, "frame": case["frame"],
                            "gt": case["gt"], "state": case["state"], "decision": decision, "guidance": guidance,
                            "metrics": metrics, **metadata})
            print(name, "GT", case["gt"]["subtask"][:12], "VLM", decision["subtask"][:12],
                  {key: round(value, 2) if isinstance(value, float) else value
                   for key, value in metrics.items()}, flush=True)

    records.sort(key=lambda record: record["id"])
    with open(out / "decisions.jsonl", "w") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    confusion = collections.Counter((r["gt"]["subtask"], r["decision"]["subtask"]) for r in records)
    summary = {
        "model": planner.model, "frames": len(records), "failures": failures,
        "subtask_accuracy": float(np.mean([r["metrics"]["subtask_correct"] for r in records])),
        "confusion": {f"{gt} -> {pred}": count for (gt, pred), count in sorted(confusion.items())},
        "median_latency_s": float(np.median([r["latency_s"] for r in records])),
    }
    keys = [f"{phrase}{kind} iou" for phrase in PHRASES for kind in ("", " raw")]
    keys += [f"{name} {kind} error px" for name in ("trajectory", "raw trajectory") for kind in ("mean", "end")]
    for key in keys + ["gripper_point_error_px"]:
        values = [r["metrics"][key] for r in records if key in r["metrics"]]
        if values:
            summary[key] = {"median": float(np.median(values)), "mean": float(np.mean(values)),
                            "n": len(values)}
    agreements = [r["metrics"]["cell_agrees"] for r in records if "cell_agrees" in r["metrics"]]
    if agreements:
        summary["cell_agrees_with_operator"] = float(np.mean(agreements))
    for gt_subtask in SUBTASKS:
        subset = [r for r in records if r["gt"]["subtask"] == gt_subtask]
        if subset:
            summary[f"accuracy[{gt_subtask}]"] = float(np.mean(
                [r["metrics"]["subtask_correct"] for r in subset]))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
