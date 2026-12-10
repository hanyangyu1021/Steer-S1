"""GPT-driven tic-tac-toe controller: no state machine, the VLM keeps the game.

The robot stops after every WAM chunk and the VLM is asked again with both cameras, the
gripper reading and its own recent decisions. It judges what the last chunk achieved,
reads the board and picks the next trained subtask; boxes come from the VLM, the code
only pins the trajectory start to the TCP. The robot picks its next X right after a
place, and only waits (OBSERVE: no WAM, fresh frames) while holding an X before the
human has answered, or once the game is over.
"""

from __future__ import annotations

from pathlib import Path

import cv2

from .game import Proprio
from .recipe import OBSERVE, PLACE, TARGET_AND_COORDINATES, snap, user_content

AGENT_PROMPT = f"""\
You control a robot that plays tic-tac-toe against a human. Nothing else keeps track of
the game: every decision, the board and the robot's progress are yours.

Only the robot's RIGHT arm moves. The robot plays X with red cross-shaped pieces; the
human plays O with white rings. The board is the light-wood 3x3 grid on the table. The
robot moves first, so it is the robot's turn exactly when the board holds as many X as O.

Image 1 is the head camera looking down at the table. Image 2 is the right wrist camera;
its gripper fingers are at the bottom of the image, and a held X sits between them.

A low-level policy executes your subtask for one ~3 s chunk, then the robot stops and
asks you again. Each call also gives the robot's sensors, now and at your previous
decision, and your recent decisions, oldest first:
  gripper opening  1.0 fully open, about 0.17 closed. The gripper is position
                   controlled: it reads about 0.17 when closed whether or not it caught
                   a piece, so it never tells you that a piece is held.
  height           fingertips above the table in cm: about 0 at the table, about 13 at rest

First judge what the last chunk achieved, then choose ONE subtask; the text must match
exactly, these are the only skills the policy was trained on. Whether a piece is held
is decided by image 2: a held X sits right between the two fingertips at the bottom of
the image, centred and large, and moves with the gripper; an X that is only somewhere
ahead of the fingers, or still lying where it was on the table in image 1, is NOT held.
  "pick up the game piece"  the gripper is empty and the game is not over. Pick the next
      X right after your own place, without waiting for the human: the cell is chosen
      later, when placing. Also after a missed grasp (gripper closed or lifted with no X
      between the fingertips): pick again, the policy reopens. Keep choosing it while the
      gripper is still approaching or closing on the X.
  "place the game piece on the board"  the gripper holds a red X and it is the robot's
      turn (as many O as X on the board). Keep choosing it until the X has been released
      on the board and the gripper has moved back up.
  "hold still and observe"  the game is over (three in a row or a full board), a human
      hand is over the board, or the gripper holds an X while the human has not answered
      yet (more X than O): keep holding it until their O appears.
If the X was dropped outside the board it does not count: pick an X again.

Board: read it from image 1 on every call. Pieces never leave the board, so every X and
O of your last reported board is still there; only add pieces you clearly see inside the
wooden 3x3 grid (loose pieces beside the board do not count). White O rings are easy to
miss: scan every empty cell for a ring before saying the human has not moved. Choose
target_cell from the board as it is when placing starts (the human may have moved during
the pick), then keep it until the X is released.

{TARGET_AND_COORDINATES}
Keep "reason" to one short sentence that says what the last chunk achieved and why you
chose the subtask.
"""

HISTORY = 6


def board_text(board: list[str]) -> str:
    return " / ".join(" ".join(board[row * 3 + col] or "." for col in range(3)) for row in range(3))


class GptAgent:
    def __init__(self, planner, reasoning_effort: str = "low", image_dir: Path | None = None):
        self.planner = planner
        self.reasoning_effort = reasoning_effort
        self.image_dir = image_dir
        self.previous: Proprio | None = None
        self.history: list[dict] = []
        self.calls: list[dict] = []
        self.subtask = OBSERVE
        self.board = [""] * 9

    def _sensors(self, proprio: Proprio) -> str:
        before = self.previous or proprio
        return (f"Right gripper opening: {proprio.opening:.2f} now, {before.opening:.2f} at the previous "
                f"decision. Fingertip height above table: {proprio.height_cm:.0f} cm now, "
                f"{before.height_cm:.0f} cm at the previous decision.")

    def _memory(self) -> str:
        if not self.history:
            return "Your recent decisions: none, the game has just started with an empty board."
        lines = [f"{index - len(self.history)}: {item['subtask']} | target cell {item['target_cell']} | "
                 f"board {board_text(item['board'])} | gripper {item['opening']:.2f} | {item['reason']}"
                 for index, item in enumerate(self.history)]
        return "Your recent decisions (oldest first, -1 is the last one):\n" + "\n".join(lines)

    def step(self, frame: int, head_bgr, wrist_bgr, proprio: Proprio) -> dict | None:
        """Ask the VLM once; returns guidance, or None when it chose to observe."""
        if self.image_dir is not None:
            self.image_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.image_dir / f"frame_{frame:04d}_head.jpg"), head_bgr)
            cv2.imwrite(str(self.image_dir / f"frame_{frame:04d}_wrist.jpg"), wrist_bgr)
        content = user_content(head_bgr, wrist_bgr, self._sensors(proprio) + "\n" + self._memory())
        decision, metadata = self.planner.decide(content, reasoning_effort=self.reasoning_effort)
        if decision["subtask"] == PLACE and decision["board"].count("X") > decision["board"].count("O"):
            decision["subtask"] = OBSERVE  # holding the next X; the human has not answered yet
        self.calls.append({"frame": frame, "reason": "chunk", "decision": decision,
                           "board_before": list(self.board), "opening": proprio.opening,
                           "height_cm": proprio.height_cm,
                           "reasoning_effort": self.reasoning_effort, **metadata})
        self.previous = proprio
        self.subtask, self.board = decision["subtask"], list(decision["board"])
        self.history = (self.history + [{"subtask": decision["subtask"], "target_cell": decision["target_cell"],
                                         "board": self.board, "opening": proprio.opening,
                                         "reason": decision["reason"]}])[-HISTORY:]
        if self.subtask == OBSERVE:
            return None
        return snap(decision, head_bgr, right_tcp_px=proprio.tcp_px)
