"""VPP2-style episode anchor + sampled observation history (no model weights)."""

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class HistoryConfig:
    enabled: bool = False
    # Includes current observation, excludes the separately retained episode anchor.
    frames: int = 8
    stride: int = 25
    stride_choices: tuple[int, ...] = (21, 23, 25, 27, 29)
    stride_probs: tuple[float, ...] = (0.07, 0.07, 0.72, 0.07, 0.07)
    jitter_probability: float = 0.1
    jitter_max_steps: int = 1

    @classmethod
    def from_config(cls, config=None):
        values = dict(config or {})
        unknown = values.keys() - cls.__dataclass_fields__.keys()
        if unknown:
            raise ValueError(f"Unknown history options: {sorted(unknown)}")
        obj = cls(**values)
        if type(obj.enabled) is not bool:
            raise ValueError("history.enabled must be a boolean")
        if type(obj.frames) is not int or obj.frames <= 0 or obj.frames % 4:
            raise ValueError("history.frames must be a positive multiple of 4")
        if type(obj.stride) is not int or obj.stride <= 0:
            raise ValueError("history.stride must be a positive integer")
        choices, probs = obj.stride_choices, np.asarray(obj.stride_probs, dtype=float)
        if not choices or any(type(s) is not int or s <= 0 for s in choices):
            raise ValueError("history.stride_choices must contain positive integers")
        if probs.shape != (len(choices),) or not np.isfinite(probs).all() or (probs < 0).any() or probs.sum() <= 0:
            raise ValueError("history.stride_probs must be finite nonnegative weights matching stride_choices")
        if not 0 <= obj.jitter_probability <= 1:
            raise ValueError("history.jitter_probability must be in [0, 1]")
        if type(obj.jitter_max_steps) is not int or obj.jitter_max_steps < 0:
            raise ValueError("history.jitter_max_steps must be a nonnegative integer")
        if obj.jitter_probability and (obj.jitter_max_steps == 0 or min(choices) <= 2 * obj.jitter_max_steps):
            raise ValueError("history jitter must preserve strictly increasing observation times")
        return obj

    def indices(self, current: int, *, training=False, rng=None) -> tuple[list[int], list[bool]]:
        """Anchor + seven past + current; padding never reads a future frame."""
        if current < 0:
            raise ValueError("history current step must be nonnegative")
        rng = rng if rng is not None else np.random
        probs = np.asarray(self.stride_probs, dtype=float)
        stride = int(rng.choice(self.stride_choices, p=probs / probs.sum())) if training else self.stride
        offsets = (np.arange(self.frames) - self.frames + 1) * stride
        if training and self.jitter_probability:
            count = self.frames - 1
            jitter = rng.choice([-1, 1], count) * rng.choice(np.arange(1, self.jitter_max_steps + 1), count)
            offsets[:-1] += jitter * (rng.random(count) < self.jitter_probability)
        requested = current + offsets
        return [0, *np.maximum(requested, 0).tolist()], [True, *(requested >= 0).tolist()]


class ObservationHistory:
    """Bounded per-episode buffer; explicit steps make retries/chunk drains idempotent."""

    def __init__(self, config: HistoryConfig):
        self.config = config
        self.frames: deque[tuple[int, Any]] = deque(maxlen=(config.frames - 1) * config.stride + 1)
        self.reset()

    def reset(self):
        self.frames.clear()
        self.anchor = None
        self.step = -1

    def append(self, image, step=None):
        step = self.step + 1 if step is None else step
        if type(step) is not int or step < 0:
            raise ValueError("observation_step must be a nonnegative integer")
        if step < self.step:
            raise ValueError("Observation step moved backwards; reset history for a new episode")
        if step == self.step:
            return
        if self.anchor is None:
            if step != 0:
                raise ValueError("History requires the episode's first observation at step 0")
            self.anchor = image.copy()
        self.frames.append((step, image.copy()))
        self.step = step

    def condition(self, current_image):
        if self.anchor is None:
            raise ValueError("History is empty; record an observation first")
        indices, _ = self.config.indices(self.step)
        selected = [self.anchor]
        for requested in indices[1:-1]:
            selected.append(next((frame for step, frame in reversed(self.frames) if step <= requested), self.anchor))
        # Current image can carry fresh bbox/trajectory guidance; stored history is raw.
        return [*selected, current_image]
