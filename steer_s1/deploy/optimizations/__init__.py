"""Optional deploy-time accelerators (toggled via ``cfg.optimization``).

- :class:`DiTVelocityCache`: Skip redundant DiT forward passes

The sync/async execution mechanisms live in ``steer_s1.deploy.executors``.
"""

from steer_s1.deploy.optimizations.dit_cache import DiTVelocityCache

__all__ = [
    "DiTVelocityCache",
]
