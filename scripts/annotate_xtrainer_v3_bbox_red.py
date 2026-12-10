#!/usr/bin/env python3
"""Annotate cam_high boxes for converted XTrainer v3 tic-tac-toe episodes.

Two objects per frame:

  0  "red game piece"     the X the right arm is manipulating
  1  "target board cell"  the board cell that piece is placed into (pick + place subtasks)

Only the right arm manipulates, so the right gripper width segments the episode into
grasp/release rounds. The right TCP is projected into cam_high with the calibration that
``add_xtrainer_v3_calibration.py`` wrote into meta.json. Per round:

  pick box   red component under the grasp TCP, read at the last frame before the grasp
             where the arm is far away (the gripper occludes the piece when closed)
  carry      pick box translated by the TCP pixel motion since the grasp
  cell       the wooden board is segmented once per episode (warm LAB b, red removed)
             and split into a 3x3 grid; the cell that gained the most red between the end
             of the previous and of this round's observe step (arm home, operator's hand
             gone) is the target
  place box  red component in that cell at the end of the observe step; otherwise the
             red component under the carried box once the arm has moved away, or the
             carried box itself when that detection disagrees (operator's hand in view)

Outputs, consumed by ``XTrainerDataset``:

  bbox_cam_high.npz   boxes (N,2,4) normalized xyxy, valid (N,2), stage (N,),
                      phrases (2,), cells (R,) row*3+col per round (-1 if unknown)
  bbox_cam_high.json  board quad, rounds, keyframes and boxes in pixels
  bbox_cam_high_preview.mp4  optional overlay for spot checks

Usage:

    python scripts/annotate_xtrainer_v3_bbox_red.py \\
        --dataset-dir /path/to/xtrainer_real_data \\
        --tasks tic_tac_toe --preview-every 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

PHRASES = ("red game piece", "target board cell")
PIECE, CELL = 0, 1
RIGHT_GRIPPER_DIM = 15
RIGHT_TCP_DIMS = slice(8, 11)
# Right gripper width is bimodal: ~0.090 open, ~0.015 closed.
CLOSED_FRACTION = 0.25
MIN_HOLD_FRAMES = 15
# Red X pieces on a white table; red wraps around the hue circle. The pieces sit at
# S >= 180 while the operator's skin is S 90-140, H ~8, so the saturation floor matters.
RED_HSV_RANGES = ((0, 160, 70, 10, 255, 255), (165, 160, 70, 180, 255, 255))
# Red pixels this close to the projected TCP seed the piece. The arms of neighbouring
# pieces can touch, so a component larger than one piece falls back to the seed box.
SEED_RADIUS_PX = 50
MIN_SEED_PIXELS = 100
MAX_PIECE_SIZE_PX = 120
# A detected place box must agree with the carried pick box this closely; otherwise the
# operator's hand is usually in view and the carried box is the better estimate. The
# carried box drifts 15-35 px (wrist rotation during the carry); board cells are ~75 px.
MAX_PLACE_DISAGREEMENT_PX = 50
# A much smaller place box means the hand is covering most of the piece.
MIN_PLACE_AREA_RATIO = 0.3
# The arm stops occluding the piece once the TCP is this far from the grasp/release point.
CLEAR_DISTANCE_PX = 170
MAX_SETTLE_FRAMES = 120
# The light-wood board is only slightly warmer than the white table.
BOARD_WARMTH = 6
BOARD_AREA_PX = (15_000, 120_000)
BOARD_ASPECT = (0.6, 1.6)
BOARD_ROI = (0.2, 0.22, 0.85, 0.92)  # x1, y1, x2, y2 fractions; excludes people behind
# A newly placed X adds roughly 1000-1500 red pixels to its cell.
MIN_CELL_RED_GAIN_PX = 400
PICK_TEXT = "pick up the game piece"
PLACE_TEXT = "place the game piece on the board"
OBSERVE_TEXT = "hold still and observe"


def camera_from_meta(calibration: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    intrinsics = np.asarray(calibration["intrinsics"], dtype=np.float64).reshape(3, 3)
    distortion = np.asarray(calibration["distortion"], dtype=np.float64)
    base_to_camera = np.linalg.inv(
        np.asarray(calibration["camera_to_base"], dtype=np.float64))
    return intrinsics, distortion, base_to_camera


def project_tcp(
    positions: np.ndarray,
    intrinsics: np.ndarray,
    distortion: np.ndarray,
    base_to_camera: np.ndarray,
) -> np.ndarray:
    """Project base-frame xyz to cam_high pixels; NaN where behind the camera."""

    homogeneous = np.concatenate([positions, np.ones((len(positions), 1))], axis=1)
    in_camera = (base_to_camera @ homogeneous.T).T[:, :3]
    uv = np.full((len(positions), 2), np.nan, dtype=np.float64)
    valid = np.isfinite(in_camera).all(axis=1) & (in_camera[:, 2] > 1e-6)
    if valid.any():
        uv[valid] = cv2.projectPoints(
            in_camera[valid], np.zeros(3), np.zeros(3), intrinsics, distortion
        )[0].reshape(-1, 2)
    return uv


def red_mask(frame_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for h1, s1, v1, h2, s2, v2 in RED_HSV_RANGES:
        mask |= cv2.inRange(hsv, (h1, s1, v1), (h2, s2, v2))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def box_area(box: np.ndarray) -> float:
    return float(max(box[2] - box[0], 0) * max(box[3] - box[1], 0))


def piece_box(frame_bgr: np.ndarray, anchor: np.ndarray) -> tuple[np.ndarray, str] | None:
    """Box of the single red piece under *anchor* in pixels, with how it was found."""

    if not np.isfinite(anchor).all():
        return None
    mask = red_mask(frame_bgr)
    ys, xs = np.nonzero(mask)
    near = np.hypot(xs - anchor[0], ys - anchor[1]) < SEED_RADIUS_PX
    if near.sum() < MIN_SEED_PIXELS:
        return None
    xs, ys = xs[near], ys[near]
    seed_box = np.asarray([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float64)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    seed_labels = labels[ys, xs]
    label = int(np.bincount(seed_labels).argmax())
    if label > 0:
        x, y, width, height, _ = stats[label]
        if width <= MAX_PIECE_SIZE_PX and height <= MAX_PIECE_SIZE_PX:
            return np.asarray([x, y, x + width, y + height], dtype=np.float64), "component"
    return seed_box, "seed"


def detect_board(frame_bgr: np.ndarray) -> np.ndarray | None:
    """Board corners (tl, tr, br, bl) in pixels, or None if no board-like region."""

    height, width = frame_bgr.shape[:2]
    warmth = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)[:, :, 2].astype(np.int16)
    mask = ((warmth > warmth.mean() + BOARD_WARMTH) * 255).astype(np.uint8)
    mask &= cv2.bitwise_not(cv2.dilate(red_mask(frame_bgr), np.ones((15, 15), np.uint8)))
    roi = np.zeros_like(mask)
    x1, y1, x2, y2 = BOARD_ROI
    roi[int(y1 * height):int(y2 * height), int(x1 * width):int(x2 * width)] = 255
    mask &= roi
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    (_, _), (side_a, side_b), _ = rect = cv2.minAreaRect(contour)
    area = side_a * side_b
    if not BOARD_AREA_PX[0] <= area <= BOARD_AREA_PX[1]:
        return None
    if not BOARD_ASPECT[0] <= side_a / max(side_b, 1e-6) <= BOARD_ASPECT[1]:
        return None
    points = cv2.boxPoints(rect)
    sums, diffs = points.sum(axis=1), np.diff(points, axis=1).ravel()
    return np.asarray([
        points[np.argmin(sums)], points[np.argmin(diffs)],
        points[np.argmax(sums)], points[np.argmax(diffs)],
    ], dtype=np.float64)


def board_cell(corners: np.ndarray, point: np.ndarray) -> tuple[int, np.ndarray]:
    """Cell index row*3+col containing *point*, and its board coordinates in [0, 3]."""

    to_grid = cv2.getPerspectiveTransform(
        corners.astype(np.float32), np.float32([[0, 0], [3, 0], [3, 3], [0, 3]]))
    grid = cv2.perspectiveTransform(
        np.asarray(point, dtype=np.float32).reshape(1, 1, 2), to_grid).ravel()
    if not ((-0.25 <= grid) & (grid <= 3.25)).all():
        return -1, grid
    col, row = np.clip(np.floor(grid), 0, 2).astype(int)
    return int(row * 3 + col), grid


def cell_box(corners: np.ndarray, cell: int) -> np.ndarray:
    row, col = divmod(cell, 3)
    tl, tr, br, bl = corners

    def at(u: float, v: float) -> np.ndarray:
        top = tl + (tr - tl) * u
        bottom = bl + (br - bl) * u
        return top + (bottom - top) * v

    quad = np.asarray([at(col / 3, row / 3), at((col + 1) / 3, row / 3),
                       at((col + 1) / 3, (row + 1) / 3), at(col / 3, (row + 1) / 3)])
    return np.concatenate([quad.min(axis=0), quad.max(axis=0)])


def gripper_rounds(width: np.ndarray) -> list[tuple[int, int]]:
    """Frames where the right gripper closes and reopens, as (grasp, release)."""

    low, high = float(width.min()), float(width.max())
    if high - low < 1e-3:
        return []
    closed = width < low + CLOSED_FRACTION * (high - low)
    rounds = []
    start = None
    for index, is_closed in enumerate(closed):
        if is_closed and start is None:
            start = index
        elif not is_closed and start is not None:
            if index - start >= MIN_HOLD_FRAMES:
                rounds.append((start, index - 1))
            start = None
    if start is not None and len(closed) - start >= MIN_HOLD_FRAMES:
        rounds.append((start, len(closed) - 1))
    return rounds


def clear_frames(tcp: np.ndarray, grasp: int, release: int) -> tuple[int, int]:
    """Nearest frames before the grasp and after the release where the arm is out of view."""

    before = grasp
    while before > 0 and np.linalg.norm(tcp[before] - tcp[grasp]) < CLEAR_DISTANCE_PX:
        before -= 1
    after = release
    while (after + 1 < len(tcp) and after - release < MAX_SETTLE_FRAMES
           and np.linalg.norm(tcp[after] - tcp[release]) < CLEAR_DISTANCE_PX):
        after += 1
    return before, after


def observation_frame(subtasks: list[dict], release: int, num_frames: int) -> int:
    """Last frame of the observe step after this placement: arm home, operator done."""

    for index, segment in enumerate(subtasks):
        end = segment["end_frame"]
        end = num_frames - 1 if end is None else int(end)
        if segment["text"] != PLACE_TEXT or not segment["start_frame"] <= release <= end:
            continue
        following = subtasks[index + 1] if index + 1 < len(subtasks) else None
        if following is not None and following["text"] == OBSERVE_TEXT:
            end = following["end_frame"]
            end = num_frames - 1 if end is None else int(end)
        return min(end, num_frames - 1)
    return min(release + MAX_SETTLE_FRAMES, num_frames - 1)


def cell_red_pixels(frame_bgr: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Red pixel count inside each of the 9 board cells."""

    red = red_mask(frame_bgr) > 0
    counts = np.zeros(9, dtype=np.int64)
    for cell in range(9):
        x1, y1, x2, y2 = np.round(cell_box(corners, cell)).astype(int)
        counts[cell] = int(red[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)].sum())
    return counts


def subtask_windows(
    subtasks: list[dict], release: int
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """(pick, place) subtask frame ranges for the round released at *release*."""

    for index, segment in enumerate(subtasks):
        if segment["text"] != PLACE_TEXT:
            continue
        if not segment["start_frame"] <= release <= segment["end_frame"]:
            continue
        place = (int(segment["start_frame"]), int(segment["end_frame"]))
        previous = subtasks[index - 1] if index > 0 else None
        if previous is None or previous["text"] != PICK_TEXT:
            return None
        return (int(previous["start_frame"]), int(previous["end_frame"])), place
    return None


def read_frames(path: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames: dict[int, np.ndarray] = {}
    last = max(wanted)
    index = 0
    while index <= last:
        ok, frame = capture.read()
        if not ok:
            break
        if index in wanted:
            frames[index] = frame
        index += 1
    capture.release()
    return frames


def annotate_episode(episode: Path, preview_every: int) -> dict:
    meta = json.loads((episode / "meta.json").read_text(encoding="utf-8"))
    calibration = meta.get("camera_calibration", {}).get("cam_high")
    if calibration is None:
        raise KeyError(f"{episode}: meta.json has no camera_calibration.cam_high")
    intrinsics, distortion, base_to_camera = camera_from_meta(calibration)
    subtasks = meta.get("subtasks") or []

    with h5py.File(episode / "episode.hdf5", "r") as handle:
        state = handle["observations/state_eep"][:]
    num_frames = len(state)
    width, height = int(calibration["width"]), int(calibration["height"])
    tcp = project_tcp(state[:, RIGHT_TCP_DIMS], intrinsics, distortion, base_to_camera)
    rounds = gripper_rounds(state[:, RIGHT_GRIPPER_DIM])
    keyframes = [(grasp, release, *clear_frames(tcp, grasp, release))
                 for grasp, release in rounds]

    observations = [observation_frame(subtasks, release, num_frames) for _, release in rounds]
    wanted = {0} | set(observations)
    wanted |= {frame for _, _, before, after in keyframes for frame in (before, after)}
    if preview_every > 0:
        wanted |= set(range(0, num_frames, preview_every))
    frames = read_frames(episode / "cam_high.mp4", wanted)
    if 0 not in frames:
        raise ValueError(f"{episode}: cannot decode cam_high.mp4")
    if frames[0].shape[:2] != (height, width):
        raise ValueError(f"{episode}: cam_high is {frames[0].shape[1::-1]}, "
                         f"calibration expects {(width, height)}")

    board = detect_board(frames[0])
    boxes = np.zeros((num_frames, len(PHRASES), 4), dtype=np.float64)
    valid = np.zeros((num_frames, len(PHRASES)), dtype=bool)
    stage = np.full(num_frames, -1, dtype=np.int16)
    cells = []
    rounds_log = []

    previous_end = -1
    for index, (grasp, release, before, after) in enumerate(keyframes):
        observe = observations[index]
        reference = observations[index - 1] if index > 0 else 0
        entry = {"stage": index, "grasp_frame": int(grasp), "release_frame": int(release),
                 "pick_view_frame": int(before), "place_view_frame": int(after),
                 "observe_frame": int(observe), "reference_frame": int(reference)}
        rounds_log.append(entry)
        pick = piece_box(frames[before], tcp[grasp])
        windows = subtask_windows(subtasks, release)
        if pick is None or not np.isfinite(tcp[[grasp, release]]).all():
            entry["skipped"] = "no red piece under the projected TCP"
            cells.append(-1)
            continue

        # The cell that gained red between the observe frames is where this X landed.
        cell, cell_method, place = -1, None, None
        if board is not None:
            gain = (cell_red_pixels(frames[observe], board)
                    - cell_red_pixels(frames[reference], board))
            entry["cell_red_gain_px"] = int(gain.max())
            if gain.max() >= MIN_CELL_RED_GAIN_PX:
                cell, cell_method = int(gain.argmax()), "occupancy"
                target = cell_box(board, cell)
                found = piece_box(frames[observe], (target[:2] + target[2:]) / 2)
                if (found is not None
                        and board_cell(board, (found[0][:2] + found[0][2:]) / 2)[0] == cell):
                    place = (found[0], "observe")

        carried = pick[0] + np.tile(tcp[release] - tcp[grasp], 2)
        if place is None:
            place = piece_box(frames[after], (carried[:2] + carried[2:]) / 2)
        if place is not None and place[1] != "observe":
            disagreement = float(np.abs(place[0] - carried).reshape(2, 2).mean(axis=0).max())
            entry["place_disagreement_px"] = round(disagreement, 1)
            if (disagreement > MAX_PLACE_DISAGREEMENT_PX
                    or box_area(place[0]) < MIN_PLACE_AREA_RATIO * box_area(pick[0])):
                place = None
        if place is None:
            place = (carried, "carried")
        if windows is not None:
            (pick_start, _), (place_start, place_end) = windows
        else:
            pick_start, place_start, place_end = previous_end + 1, grasp, after
        pick_start = max(pick_start, previous_end + 1)
        entry.update(pick_box_px=pick[0].round(1).tolist(), pick_method=pick[1],
                     place_box_px=place[0].round(1).tolist(), place_method=place[1],
                     subtask_aligned=windows is not None)

        for frame in range(pick_start, grasp):
            boxes[frame, PIECE] = pick[0]
        for frame in range(grasp, release + 1):
            shift = tcp[frame] - tcp[grasp]
            boxes[frame, PIECE] = pick[0] + np.tile(shift if np.isfinite(shift).all() else 0, 2)
        for frame in range(release + 1, place_end + 1):
            boxes[frame, PIECE] = place[0]
        valid[pick_start:place_end + 1, PIECE] = True
        stage[pick_start:place_end + 1] = index

        if board is not None:
            center = (place[0][:2] + place[0][2:]) / 2
            place_cell, grid = board_cell(board, center)
            entry["place_grid_uv"] = grid.round(2).tolist()
            if cell < 0:
                cell, cell_method = place_cell, "place_box"
        cells.append(cell)
        entry.update(cell=cell, cell_method=cell_method)
        if cell >= 0:
            entry["cell_box_px"] = cell_box(board, cell).round(1).tolist()
            boxes[pick_start:place_end + 1, CELL] = cell_box(board, cell)
            valid[pick_start:place_end + 1, CELL] = True
        previous_end = place_end

    scale = np.asarray([width, height, width, height], dtype=np.float64)
    normalized = np.clip(boxes / scale, 0.0, 1.0).astype(np.float32)
    normalized[~valid] = 0.0
    np.savez(
        episode / "bbox_cam_high.npz",
        boxes=normalized,
        valid=valid,
        stage=stage,
        phrases=np.asarray(PHRASES, dtype="<U32"),
        cells=np.asarray(cells, dtype=np.int16),
    )
    report = {
        "method": "right-gripper rounds + projected TCP + red HSV component; "
                  "board LAB segmentation + 3x3 grid",
        "phrases": list(PHRASES),
        "num_frames": num_frames,
        "image_size": [width, height],
        "board_corners_px": None if board is None else board.round(1).tolist(),
        "valid_frames": {phrase: int(valid[:, slot].sum()) for slot, phrase in enumerate(PHRASES)},
        "rounds": rounds_log,
    }
    (episode / "bbox_cam_high.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if preview_every > 0:
        write_preview(episode, frames, boxes, valid, stage, tcp, board, preview_every)
    return report


def write_preview(
    episode: Path,
    frames: dict[int, np.ndarray],
    boxes: np.ndarray,
    valid: np.ndarray,
    stage: np.ndarray,
    tcp: np.ndarray,
    board: np.ndarray | None,
    every: int,
) -> None:
    import imageio_ffmpeg

    colors = ((0, 255, 0), (255, 0, 255))
    first = frames[0]
    height, width = first.shape[:2]
    writer = imageio_ffmpeg.write_frames(
        str(episode / "bbox_cam_high_preview.mp4"), (width, height), fps=5, quality=6)
    writer.send(None)
    for index in range(0, len(boxes), every):
        if index not in frames:
            break
        canvas = frames[index].copy()
        if board is not None:
            cv2.polylines(canvas, [board.astype(np.int32)], True, (0, 200, 255), 1)
        for slot, color in enumerate(colors):
            if valid[index, slot]:
                x1, y1, x2, y2 = (int(round(value)) for value in boxes[index, slot])
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        if np.isfinite(tcp[index]).all():
            cv2.circle(canvas, tuple(int(value) for value in tcp[index]), 8, (255, 0, 0), 2)
        cv2.putText(canvas, f"f{index} stage={stage[index]}", (20, 40), 0, 1.2,
                    (0, 0, 255), 3)
        writer.send(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).tobytes())
    writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=["tic_tac_toe"])
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--preview-every", type=int, default=0,
                        help="Write a preview MP4 sampling every Nth frame (0 disables)")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()

    episodes = []
    for task in args.tasks:
        episodes.extend(sorted((args.dataset_dir / task).glob("episode_*/episode.hdf5")))
    episodes = [path.parent for path in episodes][args.shard::args.num_shards]
    if args.skip_existing:
        episodes = [path for path in episodes if not (path / "bbox_cam_high.npz").is_file()]
    if args.max_episodes is not None:
        episodes = episodes[: args.max_episodes]
    print(f"annotating {len(episodes)} episodes", flush=True)

    failures = []
    for done, episode in enumerate(episodes, 1):
        try:
            report = annotate_episode(episode, args.preview_every)
            rounds = report["rounds"]
            skipped = sum(1 for entry in rounds if "skipped" in entry)
            no_cell = sum(1 for entry in rounds if entry.get("cell", -1) < 0)
            print(f"OK {episode.name} rounds={len(rounds)} skipped={skipped} no_cell={no_cell} "
                  f"board={report['board_corners_px'] is not None} "
                  f"valid={report['valid_frames']}", flush=True)
        except Exception as error:  # noqa: BLE001
            failures.append((str(episode), repr(error)))
            print(f"FAIL {episode}: {error!r}", flush=True)
        if done % 10 == 0 or done == len(episodes):
            print(f"{done}/{len(episodes)} done, {len(failures)} failed", flush=True)
    for episode, error in failures:
        print(f"FAILED {episode}: {error}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
