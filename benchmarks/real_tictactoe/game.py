"""Stateful tic-tac-toe harness: the robot's game memory around the VLM planner.

The VLM no longer re-reads the whole board or decides the subtask from scratch:

  subtask   pick -> place -> observe follows proprioception (grasp, lift, release,
            retreat); only observe -> pick needs the VLM (has the human finished?)
  X cells   red occupancy of the board grid, accumulated (pieces never leave the board)
  O cells   the VLM's reading, accepted after two consecutive agreeing calls
  turn      robot moves first, so it is the robot's turn when #X == #O

The VLM is called while observing, and once when pick or place starts so the WAM gets
fresh boxes and a trajectory.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .recipe import (OBSERVE, PICK, PLACE, TABLE_TCP_Z_M, _center, _piece_at, geometry, snap,
                     state_text, user_content)

HOLDING_OPENING = 0.3  # closed on a piece reads ~0.17, fully open ~1.0
OPEN_OPENING = 0.9
# Medians at the annotated boundaries over the 100 training episodes: pick ends when the
# held piece is ~5 cm above where it was grasped; place ends 13 frames after release.
PLACE_LIFT_CM = 5.0
RETREAT_FRAMES = 13
X_CONFIRM_POLLS = 3  # after this many polls without seeing our X, trust the target cell
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


def winner(board: list[str]) -> str:
    for a, b, c in LINES:
        if board[a] and board[a] == board[b] == board[c]:
            return board[a]
    return ""


def best_move(board: list[str]) -> int:
    """Same priority as the prompt: win, block, centre, corner, any."""

    free = [cell for cell in range(9) if not board[cell]]
    for mark in ("X", "O"):
        for cell in free:
            trial = list(board)
            trial[cell] = mark
            if winner(trial) == mark:
                return cell
    for cell in (4, 0, 2, 6, 8, 1, 3, 5, 7):
        if cell in free:
            return cell
    return -1


@dataclasses.dataclass
class Proprio:
    opening: float  # right gripper width / 0.09 m
    z_m: float  # right TCP z in its arm base
    tcp_px: np.ndarray  # right TCP projected into the head image

    @property
    def height_cm(self) -> float:
        return max(0.0, (self.z_m - TABLE_TCP_Z_M) * 100)


class TicTacToeHarness:
    # Defaults are in 10 Hz frames; a caller stepping less often scales both.
    lookback_frames = 10  # "1 s ago" for the proprioception text and closing test
    retreat_frames = RETREAT_FRAMES
    # Grasps happen at the table. A caller that may first see the piece already lifted sets
    # this to the table height, so the lift is measured from there rather than from that sample.
    grasp_floor_cm = None

    def __init__(self, planner, board_corners: np.ndarray, x_red_px: float):
        self.planner = planner
        self.corners = board_corners
        self.x_red_px = x_red_px
        self.board = [""] * 9
        self.subtask = OBSERVE
        self.target_cell = -1
        self.guidance = None
        self.grasp_height_cm = None
        self.released_frames = 0
        self.awaiting_x = 0  # polls since our release while our X is not yet on the board
        self.x_count_at_pick = 0
        self.x_placed = 0  # completed releases; the game starts from an empty board
        self.pending_o: set[int] = set()
        self.history: list[Proprio] = []
        self.calls: list[dict] = []

    # ---- board memory -------------------------------------------------------------
    def board_text(self) -> str:
        rows = [" ".join(self.board[row * 3 + col] or "." for col in range(3)) for row in range(3)]
        return ("Known board, tracked by the robot (X cells are exact; look for new O rings): "
                + " / ".join(rows) + ".")

    def update_x(self, head_bgr: np.ndarray) -> None:
        # One release adds one X; a piece straddling a grid line must not fill two cells.
        counts = geometry.cell_red_pixels(head_bgr, self.corners)
        while len(self.board_cells("X")) < self.x_placed:
            candidates = [cell for cell in range(9) if not self.board[cell] and counts[cell] >= self.x_red_px]
            if not candidates:
                break
            cell = self.target_cell if self.target_cell in candidates else max(candidates, key=lambda c: counts[c])
            self.board[cell] = "X"
        if self.awaiting_x and len(self.board_cells("X")) > self.x_count_at_pick:
            self.awaiting_x = 0

    def update_o(self, reported: list[str]) -> None:
        seen = {cell for cell in range(9) if reported[cell] == "O" and not self.board[cell]}
        for cell in seen & self.pending_o:
            self.board[cell] = "O"
        self.pending_o = seen - set(self.board_cells("O"))

    def board_cells(self, mark: str) -> list[int]:
        return [cell for cell in range(9) if self.board[cell] == mark]

    def robot_turn(self) -> bool:
        if self.awaiting_x:
            return False
        over = winner(self.board) or all(self.board)
        return not over and len(self.board_cells("X")) == len(self.board_cells("O"))

    # ---- one control step ---------------------------------------------------------
    def _call(self, frame: int, head_bgr, wrist_bgr, proprio: Proprio, reason: str, note: str = "") -> dict:
        before = self.history[max(0, len(self.history) - 1 - self.lookback_frames)]
        state = state_text(proprio.opening, proprio.z_m, before.opening, before.z_m)
        content = user_content(head_bgr, wrist_bgr, " ".join(filter(None, (state, self.board_text(), note))))
        decision, metadata = self.planner.decide(content)
        self.calls.append({"frame": frame, "reason": reason, "decision": decision,
                           "board_before": list(self.board), **metadata})
        return decision

    def _start(self, subtask: str, decision: dict, head_bgr, proprio: Proprio) -> None:
        if subtask == PICK:
            self.x_count_at_pick = len(self.board_cells("X"))
            cell = int(decision.get("target_cell", -1))
            self.target_cell = cell if 0 <= cell <= 8 and not self.board[cell] else best_move(self.board)
        forced = dict(decision, subtask=subtask, target_cell=self.target_cell)
        self.guidance = snap(forced, head_bgr, self.corners, proprio.tcp_px)
        self.subtask = subtask

    def step(self, frame: int, head_bgr, wrist_bgr, proprio: Proprio, poll: bool) -> str:
        """Advance one frame; *poll* says whether the VLM may be asked this frame."""

        self.history.append(proprio)
        before = self.history[max(0, len(self.history) - 1 - self.lookback_frames)]
        if self.subtask == OBSERVE:
            if proprio.opening < OPEN_OPENING and proprio.opening < before.opening - 0.05:
                decision = self._call(frame, head_bgr, wrist_bgr, proprio, "gripper closing")
                self._start(PICK, decision, head_bgr, proprio)
            elif poll:
                self.update_x(head_bgr)
                if self.awaiting_x:
                    self.awaiting_x += 1
                    if self.awaiting_x > X_CONFIRM_POLLS:
                        if 0 <= self.target_cell <= 8 and not self.board[self.target_cell]:
                            self.board[self.target_cell] = "X"
                        self.awaiting_x = 0
                decision = self._call(frame, head_bgr, wrist_bgr, proprio, "observe poll")
                self.update_o(decision["board"])
                if self.robot_turn() and not decision["human_hand_in_workspace"]:
                    self._start(PICK, decision, head_bgr, proprio)
        elif self.subtask == PICK:
            holding = proprio.opening < HOLDING_OPENING
            if holding:
                height = (proprio.height_cm if self.grasp_floor_cm is None
                          else min(proprio.height_cm, self.grasp_floor_cm))
                self.grasp_height_cm = height if self.grasp_height_cm is None else min(self.grasp_height_cm, height)
            if holding and proprio.height_cm - self.grasp_height_cm > PLACE_LIFT_CM:
                row, col = divmod(self.target_cell, 3)
                note = (f"The held piece must go to cell {self.target_cell} (row {row + 1}, column {col + 1}); "
                        f"set target_cell to {self.target_cell} and end the placing path there.")
                decision = self._call(frame, head_bgr, wrist_bgr, proprio, "place start", note)
                self._start(PLACE, decision, head_bgr, proprio)
                self.grasp_height_cm, self.released_frames = None, 0
            elif self.guidance is not None and self.guidance["boxes_px"]:
                piece = np.asarray(self.guidance["boxes_px"][0][1])
                found = _piece_at(head_bgr, _center(piece))
                if found is not None and proprio.opening > HOLDING_OPENING:
                    self.guidance["boxes_px"][0] = (self.guidance["boxes_px"][0][0], found.round(1).tolist())
        elif self.subtask == PLACE:
            if self.released_frames or proprio.opening > OPEN_OPENING:
                self.released_frames += 1
            if self.released_frames > self.retreat_frames:
                self.subtask, self.guidance, self.pending_o = OBSERVE, None, set()
                self.awaiting_x = 1
                self.x_placed += 1
        return self.subtask
