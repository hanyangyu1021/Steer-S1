"""Tic-tac-toe planner recipe for the real XTrainer2 rig.

One VLM call per decision. The VLM reads the board, chooses a trained subtask, and
draws the boxes and right-arm trajectory. ``snap`` only converts coordinates to
pixels and pins the trajectory start to the proprioceptive TCP. Training shows both
boxes through pick and place and none while observing; ``guidance`` follows that rule.
"""

from __future__ import annotations

import base64
import importlib.util
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PICK = "pick up the game piece"
PLACE = "place the game piece on the board"
OBSERVE = "hold still and observe"
SUBTASKS = (PICK, PLACE, OBSERVE)
PHRASES = ("red game piece", "target board cell")
CELLS = ("", "X", "O")

_ANNOTATOR = Path(__file__).resolve().parents[2] / "scripts" / "annotate_xtrainer_v3_bbox_red.py"
_spec = importlib.util.spec_from_file_location("annotate_xtrainer_v3_bbox_red", _ANNOTATOR)
geometry = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(geometry)

TARGET_AND_COORDINATES = """\
Target cell for the robot's X, in priority order:
  1. win: complete three X in a line;
  2. block: take the empty cell of a line where O already has two;
  3. fork: a cell that makes two lines each with two X and an empty third;
  4. threat: a cell that makes a line with two X and an empty third, so the human
     must answer it; prefer the threat whose forced answer lets X fork next move
     and does not give O two in a line;
  5. otherwise follow the opening below, then the centre, a free corner, any cell.
Never waste a move on a cell whose every line already holds an O when a threat is
available.
Opening (perfect play only draws, so set traps the human can fall into):
  first X: a corner, not the centre; only an O in the centre holds against it.
  second X, if O took the centre: the corner opposite the first X; if O then takes a
      corner, X takes the remaining corner with a fork and wins.
  second X, if O did not take the centre: X can force a win. Make a threat whose
      forced answer leaves X a fork: usually the centre (threatening the diagonal),
      or, if O took the opposite corner, one of the two remaining corners.
Cells are
numbered row-major as seen in image 1: 0 1 2 is the row nearest the TOP of the image,
6 7 8 the row nearest the BOTTOM; column 0 is the LEFT of the image.

Coordinates are integers in [0, 1000] on image 1: x to the right, y downwards,
boxes are [x1, y1, x2, y2]. Never give pixel coordinates: (1000, 1000) is the
bottom-right corner of image 1 whatever its resolution.
  pick_bbox   tight box around the red X to manipulate: during pick, the loose X you
              chose (prefer one near the board and the gripper); during place, the X
              held in the gripper. null while observing.
  place_bbox  the inner square of the target cell. null while observing.
  right_gripper_point  the point between the right gripper's fingertips, always given.
  right_trajectory  3 to 8 points tracing where the right fingertips will move over
              the next ~6 seconds, starting at right_gripper_point. During pick it
              reaches the centre of the chosen X within the first half, then lifts and
              heads towards the board; during place it reaches the centre of the target
              cell within the first half, then lifts back away from the board. null
              while observing.
"""

SYSTEM_PROMPT = f"""\
You are the high-level planner of a robot that plays tic-tac-toe against a human.
Only the robot's RIGHT arm moves. The robot plays X with red cross-shaped pieces; the
human plays O with white rings. The board is the light-wood 3x3 grid on the table. The
robot moves first, so it is the robot's turn exactly when the board holds as many X as O.

Image 1 is the head camera looking down at the table. Image 2 (if given) is the right
wrist camera; its gripper fingers are at the bottom of the image.

The robot's own sensors are given as text, now and 1 s ago; trust them over the images:
  gripper opening  1.0 fully open, about 0.17 closed on a piece; values in between
                   mean the fingers are moving
  height           fingertips above the table in cm: about 0 when grasping or
                   releasing on the table, about 13 at rest
Use them to decide what the gripper is doing:
  open and descending, or closing                  -> "pick"
  about 0.17 now but open 1 s ago, near the table  -> "pick" (just grasped)
  about 0.17 and lifted or carrying                -> "place"
  opening (releasing), or open and rising right
    after a release next to the board               -> "place" (retreating)
  open, at rest height and not moving              -> "pick" or "observe" from the
                                                      board and the human

A "Known board" line, when given, is the robot's own record: its X cells are exact and
its O cells are confirmed. Copy them into "board" and only add O rings that are new.

Every call, choose exactly ONE subtask. These are the only skills the low-level policy
was trained on, and the text must match exactly:
  "{PICK}"  the right gripper is empty, it is the robot's turn, no human hand is over
      the board, and the game is not over. Pick a red X that is NOT on the board.
  "{PLACE}"  the right gripper is holding a red X (lifted, or visible between the
      fingers in image 2). Put it into the target cell.
  "{OBSERVE}"  everything else: the robot has just placed and it is the human's turn,
      the human's hand is in the workspace, or the game is over (three in a row or a
      full board).

{TARGET_AND_COORDINATES}
Read the board carefully first, then decide. Keep "reason" to one short sentence.
"""

_BOX = {"anyOf": [
    {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
    {"type": "null"},
]}
OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["board", "human_hand_in_workspace", "gripper_holding_piece", "game_over",
                 "subtask", "target_cell", "pick_bbox", "place_bbox", "right_gripper_point",
                 "right_trajectory", "reason"],
    "properties": {
        "board": {"type": "array", "items": {"type": "string", "enum": list(CELLS)},
                  "minItems": 9, "maxItems": 9},
        "human_hand_in_workspace": {"type": "boolean"},
        "gripper_holding_piece": {"type": "boolean"},
        "game_over": {"type": "boolean"},
        "subtask": {"type": "string", "enum": list(SUBTASKS)},
        "target_cell": {"type": "integer", "minimum": -1, "maximum": 8},
        "pick_bbox": _BOX,
        "place_bbox": _BOX,
        "right_gripper_point": {"type": "array", "items": {"type": "integer"},
                                "minItems": 2, "maxItems": 2},
        "right_trajectory": {"anyOf": [
            {"type": "array", "minItems": 3, "maxItems": 8,
             "items": {"type": "array", "items": {"type": "integer"},
                       "minItems": 2, "maxItems": 2}},
            {"type": "null"},
        ]},
        "reason": {"type": "string"},
    },
}


def image_part(image_bgr: np.ndarray, quality: int = 90) -> dict:
    ok, encoded = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    url = "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


# Right TCP z in its arm base when the fingertips touch the table (median grasp height).
TABLE_TCP_Z_M = 0.29


def state_text(opening_now: float, z_now_m: float, opening_before: float, z_before_m: float) -> str:
    """Right-arm proprioception: gripper opening is width / 0.09 m, z is the TCP in its base."""

    def height(z):
        return max(0.0, (z - TABLE_TCP_Z_M) * 100)

    return (f"Right gripper opening: {opening_now:.2f} now, {opening_before:.2f} 1 s ago. "
            f"Fingertip height above table: {height(z_now_m):.0f} cm now, "
            f"{height(z_before_m):.0f} cm 1 s ago.")


def user_content(head_bgr: np.ndarray, wrist_bgr: np.ndarray | None = None,
                 state: str | None = None) -> list[dict]:
    content = [{"type": "text", "text": "Image 1: head camera."}, image_part(head_bgr)]
    if wrist_bgr is not None:
        content += [{"type": "text", "text": "Image 2: right wrist camera."}, image_part(wrist_bgr)]
    if state is not None:
        content.append({"type": "text", "text": state})
    content.append({"type": "text", "text": "Return the JSON decision for the current moment."})
    return content


def _to_pixels(box: list[int] | None, unit_w: float, unit_h: float,
               width: int, height: int) -> np.ndarray | None:
    """Box in a (unit_w x unit_h) frame -> head-image pixels."""
    if box is None:
        return None
    x1, y1, x2, y2 = (float(value) for value in box)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    return np.asarray([x1 * width / unit_w, y1 * height / unit_h, x2 * width / unit_w, y2 * height / unit_h])


def coordinate_units(decision: dict, width: int, height: int, right_tcp_px: np.ndarray | None) -> str:
    """The VLM is asked for 0-1000 coordinates but sometimes answers in pixels; its
    right_gripper_point read either way tells which, against the TCP from proprioception."""
    point = decision.get("right_gripper_point")
    if point is None or right_tcp_px is None:
        return "normalized"
    point = np.asarray(point, dtype=np.float64)
    tcp = np.asarray(right_tcp_px, dtype=np.float64)
    as_normalized = np.linalg.norm(point * [width / 1000.0, height / 1000.0] - tcp)
    as_pixels = np.linalg.norm(point - tcp)
    return "pixels" if as_pixels < as_normalized else "normalized"


# Held piece relative to the projected right TCP during place, over all 100 training
# episodes (pixels at 848 wide): centre offset median (-12, 16), size median 40x39.
HELD_PIECE_OFFSET_PX = np.array([-12.0, 16.0])
HELD_PIECE_SIZE_PX = 40.0


def _held_piece(right_tcp_px: np.ndarray, width: int) -> np.ndarray:
    scale = width / 848
    center = right_tcp_px + HELD_PIECE_OFFSET_PX * scale
    half = HELD_PIECE_SIZE_PX * scale / 2
    return np.r_[center - half, center + half]


def _piece_at(head_bgr: np.ndarray, anchor: np.ndarray) -> np.ndarray | None:
    """annotate_xtrainer_v3_bbox_red.piece_box, whose pixel constants are for 1280-wide frames."""

    scale = head_bgr.shape[1] / 1280
    mask = geometry.red_mask(head_bgr)
    ys, xs = np.nonzero(mask)
    near = np.hypot(xs - anchor[0], ys - anchor[1]) < geometry.SEED_RADIUS_PX * scale
    if near.sum() < geometry.MIN_SEED_PIXELS * scale ** 2:
        return None
    xs, ys = xs[near], ys[near]
    seed_box = np.asarray([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float64)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    label = int(np.bincount(labels[ys, xs]).argmax())
    if label > 0:
        x, y, width, height, _ = stats[label]
        if max(width, height) <= geometry.MAX_PIECE_SIZE_PX * scale:
            return np.asarray([x, y, x + width, y + height], dtype=np.float64)
    return seed_box


def _center(box: np.ndarray) -> np.ndarray:
    return (box[:2] + box[2:]) / 2


def iou(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    inter = np.clip(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0, None).prod()
    union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - inter
    return float(inter / union) if union > 0 else 0.0


def snap(decision: dict, head_bgr: np.ndarray, board: np.ndarray | None = None,
         right_tcp_px: np.ndarray | None = None) -> dict:
    """VLM boxes as-is; trajectory starts at the proprioceptive TCP and dwells on the target box.

    ``board`` is unused (kept so the old harness call site still type-checks).
    """

    height, width = head_bgr.shape[:2]
    subtask = decision["subtask"]
    units = coordinate_units(decision, width, height, right_tcp_px)
    unit_w, unit_h = (1000, 1000) if units == "normalized" else (width, height)
    scale = np.asarray([width / unit_w, height / unit_h], dtype=np.float64)

    pick = _to_pixels(decision.get("pick_bbox"), unit_w, unit_h, width, height)
    place = _to_pixels(decision.get("place_bbox"), unit_w, unit_h, width, height)
    boxes = [] if subtask == OBSERVE else [
        (phrase, box) for phrase, box in zip(PHRASES, (pick, place)) if box is not None]

    point = decision.get("right_gripper_point")
    point = None if point is None else np.asarray(point, dtype=np.float64) * scale

    raw_path = decision.get("right_trajectory")
    path = None
    if raw_path is not None and subtask != OBSERVE:
        raw_path = np.asarray(raw_path, dtype=np.float64) * scale
        path = raw_path.copy()
        if right_tcp_px is not None:
            path[0] = right_tcp_px
        target = pick if subtask == PICK else place
        if target is not None:
            # TCP sits a little above the piece centre when the piece is on the target.
            grasp = _center(target) - HELD_PIECE_OFFSET_PX * (width / 848)
            dist = np.linalg.norm(raw_path[1:] - grasp, axis=1)
            path[1 + np.flatnonzero(dist <= dist.min() + 1.0)] = grasp

    def px(box):
        return None if box is None else box.round(1).tolist()

    return {
        "subtask": subtask,
        "target_cell": int(decision.get("target_cell", -1)),
        "coordinate_units": units,
        "boxes_px": [(phrase, box.round(1).tolist()) for phrase, box in boxes],
        "boxes_normalized": [(phrase, (box / [width, height, width, height]).round(4).tolist())
                             for phrase, box in boxes],
        "pick_source": "vlm",
        "place_source": "vlm",
        "raw_pick_px": px(pick),
        "raw_place_px": px(place),
        "right_gripper_point_px": None if point is None else point.round(1).tolist(),
        "raw_right_trajectory_px": None if path is None else raw_path.round(1).tolist(),
        "right_trajectory_px": None if path is None else path.round(1).tolist(),
        "board_corners_px": None if board is None else np.asarray(board).round(1).tolist(),
    }
