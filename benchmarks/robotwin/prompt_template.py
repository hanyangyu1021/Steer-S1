"""RoboTwin-specific deploy prompt template.

The OpenWAM policy server is *prompt-agnostic*: it forwards whatever ``prompt``
a client sends straight to the model (see ``steer_s1/deploy/obs_preprocess.py``).
Each benchmark therefore owns the prompt processing its checkpoints were trained
with. This module is RoboTwin's: it must return exactly what the RoboTwin
dataloader (``steer_s1.dataloader.robotwin._resolve_prompt``) trains on, so
eval-time prompts stay in-distribution. A regression test
(``tests/test_robotwin_interface_proprio.py``) pins the two ends together.

New checkpoints are trained on the raw instruction. Evaluating a checkpoint trained
before 2026-11-12 needs the old "A video recorded ..." prefix: set OPENWAM_LEGACY_PROMPT_PREFIX=1.

Deliberately dependency-free (no ``openwam`` / torch / cv2 imports) so it loads
inside the thin RoboTwin eval environment, which only ships numpy / opencv /
Pillow.
"""

import os

# Byte-for-byte identical to steer_s1.dataloader.transforms.multiview.format_prompt_for_inference.
_LEGACY_PROMPT_PREFIX = "A video recorded from a robot's point of view executing the following instruction: "


def format_prompt_for_inference(base_prompt: str) -> str:
    """Return the raw RoboTwin instruction (legacy checkpoints: OPENWAM_LEGACY_PROMPT_PREFIX=1)."""
    if os.environ.get("OPENWAM_LEGACY_PROMPT_PREFIX") == "1":
        return _LEGACY_PROMPT_PREFIX + base_prompt
    return base_prompt


__all__ = ["format_prompt_for_inference"]
