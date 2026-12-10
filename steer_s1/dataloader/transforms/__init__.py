"""Transform pipeline for dataset preprocessing.

Provides composable, invertible transforms for actions, rotations, and video
that cleanly separate data loading from preprocessing logic.
"""

from steer_s1.dataloader.transforms.base import (
    ComposedTransform,
    InvertibleModalityTransform,
    ModalityTransform,
)
from steer_s1.dataloader.transforms.builder import build_transforms
from steer_s1.dataloader.transforms.normalize import Normalizer
from steer_s1.dataloader.transforms.pipeline import FirstFrameConditioningTransform
from steer_s1.dataloader.transforms.rotation import RotationTransform, RotationType
from steer_s1.dataloader.transforms.video import (
    VideoColorJitter,
    VideoHorizontalFlip,
    VideoRandomCrop,
    VideoResize,
)

__all__ = [
    "ModalityTransform",
    "InvertibleModalityTransform",
    "ComposedTransform",
    "Normalizer",
    "RotationTransform",
    "RotationType",
    "VideoResize",
    "VideoRandomCrop",
    "VideoColorJitter",
    "VideoHorizontalFlip",
    "FirstFrameConditioningTransform",
    "build_transforms",
]
