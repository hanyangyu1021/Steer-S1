"""SwanLab logging for the main training process (no model dependencies)."""

import logging
import os
from pathlib import Path

from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


def init_swanlab(cfg, *, output_path=None):
    """Initialize SwanLab and return its log/finish API, or None when disabled.

    The trainer calls this only on rank 0. Historical saved configurations may
    still use project.wandb; their project/run names are accepted, but W&B
    credentials and entity names are never forwarded to SwanLab.
    """
    project_cfg = cfg.get("project", {}) or {}
    if "swanlab" in project_cfg:
        settings = project_cfg["swanlab"]
    else:
        settings = project_cfg.get("wandb")
        if settings:
            logger.warning("Legacy project.wandb config: recording with SwanLab; use project.swanlab for new runs")
    if not settings or not settings.get("project"):
        return None
    mode = settings.get("mode") or os.environ.get("SWANLAB_MODE", "online")
    if mode == "disabled":
        return None
    try:
        import swanlab
    except ImportError as exc:
        raise RuntimeError(
            'SwanLab is required for training logs. Install "swanlab>=0.7.11,<1" '
            "in the training environment, or set SWANLAB_MODE=disabled."
        ) from exc

    logdir = settings.get("logdir") or os.environ.get("SWANLAB_LOGDIR")
    if logdir is None and output_path is not None:
        logdir = str(Path(output_path) / "swanlog")
    resolved = OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else cfg
    swanlab.init(
        project=settings["project"],
        experiment_name=settings.get("run_name"),
        workspace=settings.get("workspace"),
        config=resolved,
        logdir=logdir,
        mode=mode,
    )
    logger.info("SwanLab initialized: %s/%s (mode=%s)", settings["project"], settings.get("run_name"), mode)
    # Use the documented module API for finish(), rather than assuming the
    # returned SwanLabRun has W&B's lifecycle methods.
    return swanlab
