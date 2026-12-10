"""RoboDojo cam_head calibration and fingertip-TCP projection (numpy only)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


HEAD_CAMERA = "cam_head"
# state/*_ee_poses is link6; the canonical action TCP is 0.145 m along local +X.
TCP_OFFSET_M = (0.145, 0.0, 0.0)
# RoboDojo extrinsic_matrix is camera->world in the OpenGL camera convention.
_GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


@dataclass(frozen=True)
class HeadCamera:
    intrinsic: np.ndarray
    world_to_camera: np.ndarray
    height: int
    width: int

    @classmethod
    def from_hdf5(cls, root: Any, frame: int = 0) -> "HeadCamera":
        camera = root[f"vision/{HEAD_CAMERA}"]
        height, width = (int(value) for value in camera["shape"][:2])
        return cls.from_matrices(
            camera["intrinsic_matrix"][...],
            camera["extrinsic_matrix"][frame],
            height=height,
            width=width,
        )

    @classmethod
    def from_matrices(
        cls,
        intrinsic: Any,
        camera_to_world_gl: Any,
        *,
        height: int,
        width: int,
    ) -> "HeadCamera":
        intrinsic = np.asarray(intrinsic, dtype=np.float64)
        extrinsic = np.asarray(camera_to_world_gl, dtype=np.float64)
        if intrinsic.shape != (3, 3) or extrinsic.shape != (4, 4):
            raise ValueError("cam_head needs a 3x3 intrinsic and 4x4 extrinsic matrix")
        world_to_camera = (_GL_TO_CV @ np.linalg.inv(extrinsic))[:3]
        return cls(intrinsic, world_to_camera, int(height), int(width))

    def project(self, points: Any) -> np.ndarray:
        """Project (N, 3) points to normalized [0, 1] xy; off-image rows are NaN."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        camera = np.column_stack((points, np.ones(len(points)))) @ self.world_to_camera.T
        depth = camera[:, 2]
        pixels = camera @ self.intrinsic.T
        projected = np.full((len(points), 2), np.nan, dtype=np.float64)
        in_front = np.isfinite(depth) & (depth > 1e-6)
        projected[in_front] = pixels[in_front, :2] / depth[in_front, None]
        projected /= np.array((self.width, self.height), dtype=np.float64)
        outside = (projected < 0.0).any(axis=1) | (projected > 1.0).any(axis=1)
        projected[outside] = np.nan
        return projected


def link6_to_tcp(poses: Any, offset_m: Sequence[float] = TCP_OFFSET_M) -> np.ndarray:
    """Convert (N, 7) [xyz, quat_wxyz] link6 poses to fingertip TCP positions."""
    poses = np.asarray(poses, dtype=np.float64).reshape(-1, 7)
    offset = np.asarray(offset_m, dtype=np.float64)
    norms = np.linalg.norm(poses[:, 3:], axis=1)
    valid = np.isfinite(poses).all(axis=1) & (norms > 1e-8)
    points = np.full((len(poses), 3), np.nan, dtype=np.float64)
    q = poses[valid, 3:] / norms[valid, None]
    t = 2.0 * np.cross(q[:, 1:], offset)
    points[valid] = poses[valid, :3] + offset + q[:, :1] * t + np.cross(q[:, 1:], t)
    return points


def project_tcp(camera: HeadCamera, poses: Any) -> np.ndarray:
    return camera.project(link6_to_tcp(poses))


__all__ = ["HEAD_CAMERA", "HeadCamera", "TCP_OFFSET_M", "link6_to_tcp", "project_tcp"]
