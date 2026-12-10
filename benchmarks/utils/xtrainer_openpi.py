"""OpenPI xtrainer2 observations -> SteerableWAM policy-server payloads.

The xtrainer2 client speaks OpenPI: camera names ``cam_high`` /
``cam_left_wrist`` / ``cam_right_wrist``, a 16D flange state with gripper
width / 0.095, and images already passed through ``training_view`` (16:9 crop,
right wrist rotated 180). SteerableWAM wants ``head_camera`` /
``left_wrist_camera`` / ``right_wrist_camera``, a 20D canonical EEF state with
gripper width / 0.09, and the right wrist in the orientation the dataloader
shows the model.

That last part undoes the OpenPI rotation. Training stores the right wrist
rotated 180, then ``camera_rotations_degrees`` rotates it back, so the model
sees the cropped raw frame. Head and left wrist are unchanged.
"""

from __future__ import annotations

import numpy as np

from benchmarks.utils.action_conversion import eef20_to_openpi_eep16, openpi_eep16_to_eef20
from benchmarks.utils.client import build_payload, encode_numpy_b64

OPENPI_TO_WAM_CAMERA = {
    "cam_high": "head_camera",
    "cam_left_wrist": "left_wrist_camera",
    "cam_right_wrist": "right_wrist_camera",
}
# Fraction of sensor rows kept by xtrainer2 ``training_view`` and by
# convert_xtrainer_v3_to_xtrainer2_format (1280x800 -> 1280x720).
SENSOR_ROWS_KEPT = (1280 / 800) / (16 / 9)


def crop_sensor_to_training(rgb: np.ndarray) -> np.ndarray:
    """Centre-crop a 16:10 sensor frame to the 16:9 band the episodes use."""
    image = np.asarray(rgb)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"expected uint8 RGB [H,W,3], got {image.dtype} {image.shape}")
    rows = image.shape[0]
    kept = int(round(rows * SENSOR_ROWS_KEPT))
    top = (rows - kept) // 2
    return np.ascontiguousarray(image[top:top + kept])


def ros_images_to_wam(images: dict) -> dict:
    """Raw ROS RGB frames -> model-facing arrays, keyed for the policy server.

    Crops every camera. Does not rotate: the dataloader's 180 on the stored
    right wrist cancels the 180 applied when the episode was written.
    """
    out = {}
    for source, target in OPENPI_TO_WAM_CAMERA.items():
        if source not in images:
            raise KeyError(source)
        out[target] = crop_sensor_to_training(images[source])
    return out


def openpi_images_to_wam(images: dict) -> dict:
    """OpenPI ``training_view`` images -> model-facing arrays.

    ``training_view`` already cropped and rotated the right wrist 180. Rotate
    that wrist back so it matches the frame the XTrainer reader feeds the model.
    """
    out = {}
    for source, target in OPENPI_TO_WAM_CAMERA.items():
        if source not in images:
            raise KeyError(source)
        image = np.asarray(images[source])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"{source}: expected uint8 RGB [H,W,3], got {image.dtype} {image.shape}")
        if source == "cam_right_wrist":
            image = np.ascontiguousarray(image[::-1, ::-1])
        out[target] = image
    return out


def openpi_obs_to_wam_payload(obs: dict, prompt: str | None = None) -> dict:
    """One OpenPI infer request -> the dict ``WSPolicyClient.predict`` expects.

    ``prompt`` replaces the OpenPI instruction. Tic-tac-toe checkpoints were
    trained on the subtask string, not the OpenPI task sentence.
    """
    images = openpi_images_to_wam(obs["images"])
    encoded = {name: encode_numpy_b64(image) for name, image in images.items()}
    state = openpi_eep16_to_eef20(obs["state"])
    return build_payload(
        head=encoded["head_camera"],
        left_wrist=encoded["left_wrist_camera"],
        right_wrist=encoded["right_wrist_camera"],
        prompt=obs.get("prompt", "") if prompt is None else prompt,
        state=state.reshape(-1).tolist(),
    )


def wam_action_to_openpi(action) -> np.ndarray:
    """One SteerableWAM action (20D) -> the 16D pose ``ros2_commands`` accepts."""
    return eef20_to_openpi_eep16(action)
