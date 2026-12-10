"""Canonical EEF action frame shared by every pretraining source.

Every ``[xyz, rot6d]`` pose uses the same semantics:

* position: the grasp point between the fingers (the same point the trajectory
  prompts draw), not a flange or wrist link;
* scene axes (the frame the pose is written in): x forward, y left, z up;
* tool axes (the gripper's own frame): z along the fingers (approach), y along
  the finger opening direction, x completing a right-handed frame.

A source pose ``(p, R)`` with TCP offset ``t`` (in the source tool frame)
becomes ``(scene @ (p + R @ t), scene @ R @ tool)``. ``scene`` re-expresses the
source base axes and ``tool`` re-labels the gripper axes; both are proper
rotations. Origins remain each dataset's own robot base, so position
statistics stay per dataset.

``benchmarks/utils/action_conversion.py`` keeps pure-numpy copies of the
RoboTwin and RoboDojo frames for evaluation clients; tests pin them together.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ACTION_FRAMES = ("canonical", "legacy")

IDENTITY = np.eye(3)
# Scene: source +Y forward / +X right (RoboTwin and RoboDojo world) -> x forward, y left.
ROT_Z_NEG_90 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
# Scene: base mounted facing backwards (XTrainer right arm).
ROT_Z_180 = np.diag([-1.0, -1.0, 1.0])
# Tool: x along the fingers -> z along the fingers, y unchanged.
ROT_Y_90 = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])


@dataclass(frozen=True)
class ArmFrame:
    scene: np.ndarray = field(default_factory=IDENTITY.copy)
    tool: np.ndarray = field(default_factory=IDENTITY.copy)
    tcp_offset_m: tuple = (0.0, 0.0, 0.0)


def check_action_frame(action_frame: str) -> str:
    if action_frame not in ACTION_FRAMES:
        raise ValueError(f"action_frame must be one of {ACTION_FRAMES}, got {action_frame!r}")
    return action_frame


def stats_action_frame(stats_path) -> str:
    """Frame recorded by a stats ``.npy`` file; files predating this field are ``legacy``."""
    stats = np.load(stats_path, allow_pickle=True)
    stats = stats.item() if stats.dtype == object and stats.shape == () else stats
    return str(stats.get("action_frame", "legacy")) if isinstance(stats, dict) else "legacy"


def check_stats_action_frame(stats_path, action_frame: str) -> None:
    found = stats_action_frame(stats_path)
    if found != action_frame:
        raise ValueError(
            f"EEF stats {stats_path} were computed for action_frame={found!r}, "
            f"but this reader uses {action_frame!r}; recompute them."
        )


def _rotation_from_rot6d(rot6d: np.ndarray) -> np.ndarray:
    c0, c1 = rot6d[..., :3], rot6d[..., 3:6]
    return np.stack([c0, c1, np.cross(c0, c1)], axis=-1)


def _with_pose(arm10: np.ndarray, position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    out = np.asarray(arm10).copy()
    out[..., :3] = position
    out[..., 3:6] = rotation[..., :, 0]
    out[..., 6:9] = rotation[..., :, 1]
    return out


def to_canonical_arm10(arm10: np.ndarray, frame: ArmFrame) -> np.ndarray:
    """Map ``(..., >=9)`` source ``[xyz, rot6d, ...]`` to the canonical frame; trailing dims are kept."""
    values = np.asarray(arm10)
    rotation = _rotation_from_rot6d(values[..., 3:9].astype(np.float64))
    tcp = values[..., :3].astype(np.float64) + rotation @ np.asarray(frame.tcp_offset_m, np.float64)
    return _with_pose(values, tcp @ frame.scene.T, frame.scene @ rotation @ frame.tool)


def from_canonical_arm10(arm10: np.ndarray, frame: ArmFrame) -> np.ndarray:
    """Inverse of :func:`to_canonical_arm10`."""
    values = np.asarray(arm10)
    rotation = frame.scene.T @ _rotation_from_rot6d(values[..., 3:9].astype(np.float64)) @ frame.tool.T
    position = values[..., :3].astype(np.float64) @ frame.scene
    return _with_pose(values, position - rotation @ np.asarray(frame.tcp_offset_m, np.float64), rotation)


def eef20_to_canonical(eef20: np.ndarray, frames, valid: np.ndarray | None = None):
    """Apply ``(left, right)`` frames to ``(N, 20)`` EEF.

    With a per-dimension ``valid`` mask the TCP position also requires a valid
    rotation; invalid entries are zeroed. Returns ``eef`` or ``(eef, valid)``.
    """
    out = np.asarray(eef20, dtype=np.float64).copy()
    mask = None if valid is None else np.asarray(valid, dtype=bool).copy()
    for start, frame in zip((0, 10), frames):
        if mask is not None:
            mask[:, start:start + 3] &= mask[:, start + 3:start + 9].all(axis=1, keepdims=True)
        out[:, start:start + 10] = to_canonical_arm10(out[:, start:start + 10], frame)
    if mask is None:
        return out.astype(np.float32)
    return np.where(mask, out, 0).astype(np.float32), mask


# Source pose -> canonical TCP pose, per dataset (and per arm where they differ).
# RoboTwin endpose sits 0.12 m behind the gripper centre (Robot._trans_endpose).
ROBOTWIN_FRAME = ArmFrame(ROT_Z_NEG_90, ROT_Y_90, (0.12, 0.0, 0.0))
# RoboDojo sim stores link6 (wrist flange), 0.145 m behind the fingertip centre.
ROBODOJO_FRAME = ArmFrame(ROT_Z_NEG_90, ROT_Y_90, (0.145, 0.0, 0.0))
# XDOF hand frame points x along the fingers, ~3 cm behind the TCP (pixel-track fit).
XDOF_FRAME = ArmFrame(IDENTITY, ROT_Y_90, (0.03, 0.0, 0.0))
# InternData-A1 states.*tcp_to_robot_pose minus ee_to_robot_pose, constant per embodiment;
# Genie-1 uses the trajectory-prompt point 5 cm behind its published TCP.
INTERNDATA_FRAMES = {
    "split_aloha": ArmFrame(tcp_offset_m=(0.0, 0.0, 0.135)),
    "lift2": ArmFrame(IDENTITY, ROT_Y_90, (0.16157, 0.0, 0.0)),
    "genie1": ArmFrame(tcp_offset_m=(0.0, 0.0, 0.17)),
    "franka": ArmFrame(tcp_offset_m=(0.0, 0.0, 0.145)),
}
# XTrainer: per-arm bases; the right one faces backwards. Offsets centre each pair of fingers.
XTRAINER_FRAMES = (
    ArmFrame(tcp_offset_m=(0.0, 0.02, 0.22)),
    ArmFrame(ROT_Z_180, IDENTITY, (0.0, -0.02, 0.22)),
)
# AgiBot G2 trajectory-prompt point: 18 cm along the flange z, 5 cm behind the fingertips.
AGIBOT_FRAME = ArmFrame(tcp_offset_m=(0.0, 0.0, 0.18))
# DROID gripper_pose6d is the Robotiq mount; TCP fitted from RoboInter pixel traces.
DROID_FRAME = ArmFrame(tcp_offset_m=(0.0, 0.0, 0.1514))
