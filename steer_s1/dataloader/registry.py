"""Dataset registry for config-driven dataset construction.

Replaces the if-else dispatch chains in ``training/runtime.py`` with a
decorator-based registry pattern (consistent with the architecture registry).

Usage:
    # Register a dataset class
    @register_dataset("droid")
    class DROIDDataset(LeRobotBaseDataset):
        ...

    # Build from config
    dataset = build_dataset(config, split="train")
"""

from typing import Dict, Type

from steer_s1.dataloader.bases import BaseDataset
from steer_s1.dataloader.utils import get_cfg

DATASET_REGISTRY: Dict[str, Type[BaseDataset]] = {}


def register_dataset(name: str):
    """Decorator to register a dataset class by name.

    Args:
        name: Config-level type name (e.g., "droid", "bridge_v2", "oxe").
    """

    def wrapper(cls):
        DATASET_REGISTRY[name] = cls
        return cls

    return wrapper


def build_dataset(config, split: str = "train") -> BaseDataset:
    """Build a dataset from a config dict or DictConfig.

    Looks up the dataset class from ``DATASET_REGISTRY`` using ``config.type``
    and dispatches to ``cls.from_config(config, split)``. Every registered
    class is required to implement ``from_config`` — there is no fallback
    generic-kwargs path.

    Args:
        config: Dict-like config with at least a ``type`` field.
        split: "train" or "val".

    Returns:
        Instantiated dataset.
    """
    dtype = get_cfg(config, "type")
    if dtype not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset type '{dtype}'. Available: {list(DATASET_REGISTRY.keys())}")

    cls = DATASET_REGISTRY[dtype]
    if not hasattr(cls, "from_config"):
        raise TypeError(
            f"Registered dataset class {cls.__name__} (type={dtype!r}) lacks a "
            f"from_config classmethod. All registered datasets must implement it."
        )
    return cls.from_config(config, split=split)


def list_registered_datasets():
    """Return list of registered dataset type names."""
    return sorted(DATASET_REGISTRY.keys())


# ---- Auto-registration of built-in datasets ----
# This runs when the module is first imported.


def _register_builtins():
    """Register all built-in dataset classes."""
    from steer_s1.dataloader.agibotworld2026_det import AgiBotWorld2026DetDataset
    from steer_s1.dataloader.interndata_a1 import InternDataA1Dataset
    from steer_s1.dataloader.interndata_a1_det import InternDataA1DetDataset
    from steer_s1.dataloader.mimicgen_det import MimicGenDetDataset
    from steer_s1.dataloader.mixture import MixtureDataset
    from steer_s1.dataloader.oxe_droid import OxeDroidDataset
    from steer_s1.dataloader.robocoin import MultiRobotCOINDataset
    from steer_s1.dataloader.robodojo import MultiTaskRoboDojoDataset
    from steer_s1.dataloader.robodojo_bbox import MultiTaskRoboDojoBBoxDataset
    from steer_s1.dataloader.robointer_droid_det import RoboInterDroidDetDataset
    from steer_s1.dataloader.robotwin import MultiTaskRoboTwinDataset
    from steer_s1.dataloader.robotwin_bbox import MultiTaskRoboTwinBBoxDataset
    from steer_s1.dataloader.sim_data import SimDataDataset
    from steer_s1.dataloader.xdof_det import XDOFDetDataset
    from steer_s1.dataloader.xtrainer import XTrainerDataset

    register_dataset("robotwin")(MultiTaskRoboTwinDataset)
    register_dataset("robotwin_bbox")(MultiTaskRoboTwinBBoxDataset)
    register_dataset("sim_data")(SimDataDataset)
    register_dataset("robodojo")(MultiTaskRoboDojoDataset)
    register_dataset("robodojo_bbox")(MultiTaskRoboDojoBBoxDataset)
    register_dataset("agibotworld2026_det")(AgiBotWorld2026DetDataset)
    register_dataset("mixture")(MixtureDataset)
    register_dataset("robocoin")(MultiRobotCOINDataset)
    register_dataset("robointer_droid_det")(RoboInterDroidDetDataset)
    register_dataset("mimicgen_det")(MimicGenDetDataset)
    register_dataset("oxe_droid")(OxeDroidDataset)
    # Registered on the SINGLE-bucket class: its from_config returns either one
    # bucket or a MultiInternDataA1Dataset depending on whether dataset_dir
    # points at a bucket or at the dataset root.
    register_dataset("interndata_a1")(InternDataA1Dataset)
    register_dataset("interndata_a1_det")(InternDataA1DetDataset)
    register_dataset("xtrainer")(XTrainerDataset)
    register_dataset("xdof_det")(XDOFDetDataset)


_register_builtins()
