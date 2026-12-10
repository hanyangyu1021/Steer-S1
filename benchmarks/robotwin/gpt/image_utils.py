"""Image encoding shared by GPT-based RoboTwin policies."""

from __future__ import annotations

import base64
import hashlib
from typing import Any

import cv2
import numpy as np


def encode_rgb(
    image: Any, max_edge: int, jpeg_quality: int
) -> tuple[str, dict[str, Any]]:
    """Encode an RGB image as a bounded JPEG data URL."""
    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"camera image must be HxWx3, got {rgb.shape}")
    if rgb.dtype != np.uint8:
        rgb = np.clip(
            rgb * 255.0 if rgb.max() <= 1.0 else rgb, 0, 255
        ).astype(np.uint8)

    height, width = rgb.shape[:2]
    scale = min(1.0, float(max_edge) / max(height, width))
    if scale < 1.0:
        rgb = cv2.resize(
            rgb,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(
        ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    )
    if not ok:
        raise ValueError("failed to JPEG-encode camera image")
    payload = encoded.tobytes()
    return "data:image/jpeg;base64," + base64.b64encode(payload).decode("ascii"), {
        "source_shape": [height, width, 3],
        "sent_shape": list(rgb.shape),
        "jpeg_sha256": hashlib.sha256(payload).hexdigest(),
    }
