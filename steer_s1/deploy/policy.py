"""WAM policy facade: one obs→action entry point over the two executors.

``WAMPolicy`` is the seam between the server (which hands it preprocessed
observations) and the execution mechanism (which schedules engine calls):

- sync mode (default): :class:`SyncInferenceExecutor` — blocking
  buffer-and-replan with a bounded execution horizon.
- async mode: :class:`AsyncInferenceExecutor` — double-buffered background
  inference overlapping generation with execution.

The executor is chosen once at construction from the normalized async
config; per-step dispatch is plain delegation.
"""

import os
from pathlib import Path

import numpy as np
from PIL import Image

from steer_s1.deploy.engine import BaseInferenceEngine
from steer_s1.deploy.executors import (
    AsyncInferenceExecutor,
    SyncInferenceExecutor,
    normalize_execution_config,
)
from steer_s1.deploy.obs_preprocess import _cfg_select
from steer_s1.history import HistoryConfig, ObservationHistory


class WAMPolicy:
    """Unified policy facade over the sync / async execution mechanisms.

    Args:
        engine: Inference engine that generates action chunks.
        cfg: Root config, retained for policy-level consumers.
        execution_config: ExecutionConfig-like. ``inference_horizon`` applies
            to both modes; ``inference_delay_steps`` applies only to async.
    """

    def __init__(self, engine: BaseInferenceEngine, cfg, execution_config=None):
        self.cfg = cfg
        self.engine = engine

        self._execution_config = normalize_execution_config(execution_config)
        self._async = self._execution_config.enabled
        self.history_config = HistoryConfig.from_config(_cfg_select(cfg, "dataloader.history"))
        self._history = ObservationHistory(self.history_config) if self.history_config.enabled else None
        if self._history is not None:
            if self._async:
                raise ValueError("Observation history currently requires sync inference")
            if (_cfg_select(cfg, "model.video_backbone.name") != "wan22_ti2v_5b"
                    or _cfg_select(cfg, "model.architecture.framework") != "dual_system"
                    or _cfg_select(cfg, "model.architecture.variant") != "joint_self_attn"):
                raise ValueError("Observation history requires Wan2.2 TI2V dual_system/joint_self_attn")
            if _cfg_select(cfg, "model.architecture.correspondence_loss_weight", 0):
                raise ValueError("Observation history requires correspondence_loss_weight=0")
        if self._async:
            self._executor = AsyncInferenceExecutor(
                engine=engine,
                inference_horizon=self._execution_config.inference_horizon,
                inference_delay_steps=self._execution_config.inference_delay_steps,
            )
        else:
            self._executor = SyncInferenceExecutor(
                engine=engine,
                inference_horizon=self._execution_config.inference_horizon,
            )
        pred_dir = os.environ.get("WAM_SAVE_PRED_DIR")
        self._pred_dir = Path(pred_dir) if pred_dir and not self._async else None
        self._pred_episode = 0
        self._pred_chunk = 0

    def _save_prediction(self, obs: dict):
        video = self._executor.last_video
        if not video:
            return
        self._pred_dir.mkdir(parents=True, exist_ok=True)
        stem = self._pred_dir / f"ep{self._pred_episode:04d}_chunk{self._pred_chunk:03d}"
        image = obs.get("image")
        if image is not None:
            image = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
            image.convert("RGB").save(f"{stem}_input.jpg", quality=92)
        import imageio.v2 as imageio

        imageio.mimsave(f"{stem}.mp4", [np.asarray(frame.convert("RGB")) for frame in video], fps=8)
        self._pred_chunk += 1

    def predict_action(self, obs: dict) -> np.ndarray:
        """Return the next action for the given (already preprocessed) observation.

        The final legality projection for two-point command dims
        (``architecture.binary_command_dims``, from the CKPT's dataloader.binary_action_dims) runs
        HERE — after all executor arithmetic. The normalizer already emits exact ±1 for those dims,
        and this final boundary also protects engines or checkpoints that emit
        values between the two legal commands. Threshold 0.5 preserves the
        downstream command contract for the WS server and direct consumers.
        """
        generating = self._pred_dir is not None and not self._executor._action_buffer
        action = self._executor.predict_action(self._build_conditions(obs))
        if generating:
            self._save_prediction(obs)
        return self._project_binary_dims(action)

    def predict_chunk(self, obs: dict) -> np.ndarray:
        """Generate a fresh chunk and return all ``inference_horizon`` actions, ``(N, action_dim)``.

        Sync only; nothing stays buffered, so every call generates again.
        """
        if self._async:
            raise ValueError("predict_chunk requires sync inference")
        self._executor.reset()
        first = self.predict_action(obs)
        rest = [self._project_binary_dims(a) for a in self._executor._action_buffer]
        self._executor._action_buffer.clear()
        return np.stack([first, *rest])

    def _project_binary_dims(self, action) -> np.ndarray:
        dims = getattr(getattr(self.engine, "architecture", None), "binary_command_dims", ()) or ()
        if dims:
            action = np.array(action)
            for d in dims:
                if d >= action.shape[-1]:
                    raise ValueError(
                        f"binary_command_dims includes {d} but the action is {action.shape[-1]}-D; "
                        "the ckpt config and the served action width disagree."
                    )
                action[..., d] = np.where(action[..., d] > 0.5, 1.0, -1.0)
        return action

    def reset(self):
        """Clear executor state between episodes."""
        self._executor.reset()
        if self._history is not None:
            self._history.reset()
        if self._pred_dir is not None and self._pred_chunk:
            self._pred_episode += 1
            self._pred_chunk = 0

    def reset_action_queue(self):
        """Replan without discarding the episode's visual memory."""
        self._executor.reset()

    def observe(self, obs: dict):
        if self._history is not None:
            image = obs.get("history_image", obs.get("image"))
            if image is None:
                raise ValueError("Observation history requires an image")
            self._history.append(image, obs.get("observation_step"))

    @property
    def inference_mode(self) -> str:
        return "async" if self._async else "sync"

    @property
    def actions_remaining(self) -> int:
        if self._async:
            return 0
        return len(self._executor._action_buffer)

    def shutdown(self):
        """Release executor resources (background threads in async mode)."""
        self._executor.shutdown()

    def _build_conditions(self, obs: dict) -> dict:
        """Assemble inference conditions from the current observation.

        Populates the engine-facing fields (``first_frame_image``,
        ``prompt``) from the server-preprocessed observation so the
        pipeline receives images without any further client-side work.
        """
        conditions = {
            "observation": obs,
        }
        img = obs.get("image")
        if img is not None:
            # Single first frame — pipeline expects list[PIL.Image]
            conditions["first_frame_image"] = [img]
            if self._history is not None:
                self.observe(obs)
                conditions["first_frame_image"] = self._history.condition(img)
                conditions["history_frames"] = self.history_config.frames
        if obs.get("prompt"):
            conditions["prompt"] = obs["prompt"]
        if "state" in obs and obs["state"] is not None:
            conditions["proprio"] = obs["state"]
        for key in ("correspondence_masks", "correspondence_types"):
            if key in obs:
                conditions[key] = obs[key]
        return conditions
