"""RoboDojo deploy prompt template matching the training dataloader."""

# New checkpoints are trained on the raw instruction. Evaluating a checkpoint trained
# before 2026-11-10 needs the old "A video recorded ..." prefix: set OPENWAM_LEGACY_PROMPT_PREFIX=1.

import os

_LEGACY_PROMPT_PREFIX = "A video recorded from a robot's point of view executing the following instruction: "


def format_prompt_for_inference(base_prompt: str) -> str:
    """Return the raw RoboDojo instruction (legacy checkpoints: OPENWAM_LEGACY_PROMPT_PREFIX=1)."""
    if os.environ.get("OPENWAM_LEGACY_PROMPT_PREFIX") == "1":
        return _LEGACY_PROMPT_PREFIX + base_prompt
    return base_prompt


__all__ = ["format_prompt_for_inference"]
