"""Base / scaffold Dataset classes used by concrete readers and wrappers.

Three classes live here:

- ``BaseDataset`` — abstract root of every reader. Every dataset
  in this package inherits from it directly or transitively.

- ``LeRobotV3Reader`` — unified single-bucket LeRobot v3 reader base.
  Direct parent of the active OXE reader and
  :class:`~steer_s1.dataloader.robocoin.RoboCOINDataset`, with no
  per-family intermediate base.

- ``MultiLeRobotV3Reader`` — concrete base for the "aggregate N homogeneous
  LeRobot v3 buckets into one Dataset" pattern. Subclassed by
  :class:`~steer_s1.dataloader.robocoin.MultiRobotCOINDataset`.

All are re-exported here so callers can ``from steer_s1.dataloader.bases
import BaseDataset, LeRobotV3Reader, MultiLeRobotV3Reader`` without caring
which file they live in.
"""

from steer_s1.dataloader.bases.dataset import BaseDataset
from steer_s1.dataloader.bases.lerobot_v3_reader import LeRobotV3Reader
from steer_s1.dataloader.bases.multi_lerobot_v3_reader import MultiLeRobotV3Reader

__all__ = ["BaseDataset", "LeRobotV3Reader", "MultiLeRobotV3Reader"]
