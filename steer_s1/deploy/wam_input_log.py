"""Save the exact image and text the WAM conditions on, once per generated chunk.

Layout mirrors the GPT visual-WAM benchmark logs::

    <root>/<YYYYmmdd-HHMMSS>/episode_0000/
        chunk_0000_wam_input.png     # model canvas, bbox/trajectory already painted
        chunk_0000_overlay.jpg       # same canvas enlarged, prompt text above it
        chunk_0000.json              # prompt, visual_prompt, state, latency

A new episode directory starts at every ``reset``.
"""

import json
import logging
import textwrap
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_OVERLAY_SCALE = 2
_LINE_HEIGHT = 18
_FONT_SCALE = 0.5


class WamInputLog:
    def __init__(self, root):
        self.root = Path(root) / time.strftime("%Y%m%d-%H%M%S")
        self.episode = 0
        self.chunk = 0
        self._episode_dir().mkdir(parents=True, exist_ok=True)
        logger.info("[wam_input_log] saving WAM inputs under %s", self.root)

    def _episode_dir(self) -> Path:
        return self.root / f"episode_{self.episode:04d}"

    def reset(self):
        if self.chunk:
            self.episode += 1
            self.chunk = 0

    def save(self, image, prompt: str, *, visual_prompt=None, state=None, step=None, latency_ms=None):
        import cv2

        directory = self._episode_dir()
        directory.mkdir(parents=True, exist_ok=True)
        stem = directory / f"chunk_{self.chunk:04d}"
        image.convert("RGB").save(f"{stem}_wam_input.png")

        guided = visual_prompt is not None
        canvas = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        canvas = cv2.resize(
            canvas,
            (canvas.shape[1] * _OVERLAY_SCALE, canvas.shape[0] * _OVERLAY_SCALE),
            interpolation=cv2.INTER_NEAREST,
        )
        width = canvas.shape[1]
        chars_per_line = max(16, int(width / (_FONT_SCALE * 19)))
        title = f"step {step}  chunk {self.chunk}  {'guided' if guided else 'no guidance'}"
        lines = [title] + textwrap.wrap(prompt or "<empty prompt>", chars_per_line)
        header = np.zeros((len(lines) * _LINE_HEIGHT + 10, width, 3), dtype=np.uint8)
        for index, line in enumerate(lines):
            color = (0, 255, 255) if index == 0 else (255, 255, 255)
            cv2.putText(
                header, line, (8, 16 + index * _LINE_HEIGHT),
                cv2.FONT_HERSHEY_SIMPLEX, _FONT_SCALE, color, 1, cv2.LINE_AA,
            )
        if not cv2.imwrite(f"{stem}_overlay.jpg", np.vstack((header, canvas))):
            raise OSError(f"failed to write {stem}_overlay.jpg")

        record = {
            "step": step,
            "chunk": self.chunk,
            "prompt": prompt,
            "visual_prompt": visual_prompt,
            "state": None if state is None else np.asarray(state, dtype=np.float32).round(5).tolist(),
            "latency_ms": latency_ms,
        }
        Path(f"{stem}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        self.chunk += 1
