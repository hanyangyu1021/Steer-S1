"""Collected parallel/pick-place episodes using the RoboTwin action contract."""

from __future__ import annotations

import hashlib
import inspect
import json
import random
from pathlib import Path

import h5py
import numpy as np

from steer_s1.dataloader.interndata_a1_det import GroundingBox
from steer_s1.dataloader.robotwin import RoboTwinDataset
from steer_s1.dataloader.robotwin_bbox import RoboTwinBBoxDataset


def read_record_instructions(root, record):
    """Read current HDF5 language variants, or a legacy inline instruction."""
    if record.get("instruction", "").strip():
        return (record["instruction"],)
    relative = Path(record["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Episode path must be relative to dataset_dir: {relative}")
    with h5py.File(Path(root) / relative, "r") as file:
        if "instructions" not in file:
            raise ValueError(f"Missing instructions in {relative}")
        dataset = file["instructions"]
        if dataset.ndim != 1 or not len(dataset):
            raise ValueError(f"Expected nonempty instructions vector in {relative}")
        instructions = tuple(dataset.asstr()[()].tolist())
    if any(not instruction.strip() for instruction in instructions):
        raise ValueError(f"Empty instruction in {relative}")
    return instructions


def select_records(records, split, val_fraction, split_seed, categories=None):
    """Keep all counterfactuals of one layout in the same split."""
    if split not in ("train", "val") or not 0 <= val_fraction < 1:
        raise ValueError("Expected train/val split and 0 <= val_fraction < 1")
    records = [r for r in records if categories is None or r["category"] in categories]
    groups = sorted({r["group_id"] for r in records})
    if val_fraction:
        if len(groups) < 2:
            raise ValueError("Group-based validation requires at least two scene groups")
        count = min(len(groups) - 1, max(1, round(len(groups) * val_fraction)))
        order = np.random.default_rng(split_seed).permutation(len(groups))
        val_groups = {groups[i] for i in order[:count]}
        records = [r for r in records if (r["group_id"] in val_groups) == (split == "val")]
    if not records:
        raise ValueError(f"No sim_data episodes selected for {split}")
    return records


def gripper_transition_frames(values, threshold=0.5):
    """Indices of open/closed state changes in the raw [0,1] gripper signal."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("Gripper values must be finite")
    opened = values >= threshold
    return np.flatnonzero(opened[1:] != opened[:-1]) + 1


class SimDataDataset(RoboTwinBBoxDataset):
    """Use target_bbox (including pick/place phase switches), never all candidates."""

    @classmethod
    def from_config(cls, config, split="train"):
        # Forward only explicit constructor options, keeping the common RoboTwin
        # clip, augmentation and action settings in a single implementation.
        allowed = set(inspect.signature(RoboTwinDataset.__init__).parameters)
        allowed.update(inspect.signature(RoboTwinBBoxDataset.__init__).parameters)
        excluded = {"self", "args", "kwargs", "data_root", "episode_files", "split",
                    "require_instructions", "instructions_root", "val_fraction", "split_seed"}
        options = {key: config[key] for key in allowed - excluded if key in config}
        return cls(
            dataset_dir=config["dataset_dir"], index_path=config.get("index_path"),
            categories=config.get("categories"), split=split,
            val_fraction=float(config.get("val_fraction", 0.04)),
            split_seed=int(config.get("split_seed", 42)),
            traj_horizon_mode=config.get("traj_horizon_mode", "chunks"),
            traj_subtask_probability=float(config.get("traj_subtask_probability", 0.5)),
            traj_gripper_threshold=float(config.get("traj_gripper_threshold", 0.5)), **options,
        )

    def __init__(self, dataset_dir, index_path=None, categories=None, split="train",
                 val_fraction=0.04, split_seed=42, traj_horizon_mode="chunks",
                 traj_subtask_probability=0.5, traj_gripper_threshold=0.5, **kwargs):
        if traj_horizon_mode not in ("chunks", "subtask", "mixed"):
            raise ValueError("traj_horizon_mode must be chunks, subtask, or mixed")
        if not 0 <= traj_subtask_probability <= 1:
            raise ValueError("traj_subtask_probability must lie in [0,1]")
        if not 0 < traj_gripper_threshold < 1:
            raise ValueError("traj_gripper_threshold must lie in (0,1)")
        self.traj_horizon_mode = traj_horizon_mode
        self.traj_subtask_probability = float(traj_subtask_probability)
        self.traj_gripper_threshold = float(traj_gripper_threshold)
        self._traj_split_seed = split_seed
        self._gripper_transition_cache = {}
        root = Path(dataset_dir)
        index = Path(index_path) if index_path else root / "meta/steerable_episodes_v1.json"
        payload = json.loads(index.read_text())
        if payload.get("version") not in (1, 2):
            raise ValueError(f"Unsupported sim_data index version: {index}")
        if payload["version"] == 2 and payload.get("language_storage") != {
                "format": "hdf5", "dataset": "instructions", "sampling": "uniform"}:
            raise ValueError(f"Unsupported language storage in {index}")
        self._instruction_cache = {}
        self.records = select_records(payload["records"], split, val_fraction, split_seed, categories)
        files = []
        for record in self.records:
            relative = Path(record["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Episode path must be relative to dataset_dir: {relative}")
            if payload["version"] == 1 and not record.get("instruction", "").strip():
                raise ValueError(f"Missing instruction for {relative}")
            calibration = record["calibration"]
            intrinsic = np.asarray(calibration["intrinsic_cv"])
            extrinsic = np.asarray(calibration["extrinsic_cv_world_to_camera"])
            if (intrinsic.shape != (3, 3) or extrinsic.shape != (3, 4)
                    or not np.isfinite(intrinsic).all() or not np.isfinite(extrinsic).all()):
                raise ValueError(f"Invalid head calibration for {relative}")
            files.append(str(root / relative))
        if len(files) != len(set(files)):
            raise ValueError(f"Duplicate episode paths in {index}")
        stats = kwargs.get("normalization_stats_path")
        if kwargs.get("normalize_mode", "min-max") is not None:
            if not stats or not Path(stats).is_file():
                raise FileNotFoundError(f"Existing sim normalization_stats_path required: {stats}")
        if stats and Path(stats).is_file():
            metadata = np.load(stats, allow_pickle=True).item()
            if metadata.get("source") == "sim_data":
                if metadata.get("index_sha256") != hashlib.sha256(index.read_bytes()).hexdigest():
                    raise ValueError("Sim index changed: compute a new version of sim normalization statistics")
                if metadata.get("categories") != (sorted(categories) if categories is not None else None):
                    raise ValueError("Sim normalization categories do not match the dataset selection")
        super().__init__(data_root=str(root), episode_files=files, split=split,
                         val_fraction=0.0, require_instructions=False, **kwargs)
        if self.normalize_mode is not None and self._normalizer is None:
            raise ValueError(f"No usable {self.action_mode} statistics in {stats}")

    def _get_prompt(self, ep_idx):
        if ep_idx not in self._instruction_cache:
            self._instruction_cache[ep_idx] = read_record_instructions(
                self.data_root, self.records[ep_idx])
        instructions = self._instruction_cache[ep_idx]
        instruction = random.choice(instructions) if self.split == "train" else instructions[0]
        return instruction

    def _trajectory_horizon(self, ep_idx, start):
        mode = self.traj_horizon_mode
        if mode == "chunks":
            return super()._trajectory_horizon(ep_idx, start)
        # Preserve the mixture during validation without depending on worker
        # count, sample order, or global RNG state.
        rng = random if self.split == "train" else random.Random(
            f"sim-traj:{self._traj_split_seed}:{self.records[ep_idx]['path']}:{start}")
        if mode == "mixed":
            mode = "subtask" if rng.random() < self.traj_subtask_probability else "chunks"
        chunks = None
        if mode == "chunks":
            chunks = rng.uniform(*self.traj_horizon_chunks)
            horizon_frames = max(1, int(round(self.num_frames * chunks)))
            end = min(start + horizon_frames, self._episode_lengths[ep_idx]) - 1
        else:
            if ep_idx not in self._gripper_transition_cache:
                arm = self.records[ep_idx]["active_arm"]
                if arm not in ("left", "right", "both"):
                    raise ValueError(f"Expected left/right/both active arm, got {arm!r}")
                arms = ("left", "right") if arm == "both" else (arm,)
                transitions = []
                with h5py.File(self._episode_files[ep_idx], "r") as file:
                    for active_arm in arms:
                        values = np.asarray(file[f"endpose/{active_arm}_gripper"]).reshape(-1)
                        if len(values) != self._episode_lengths[ep_idx]:
                            raise ValueError("Gripper length must match episode frames")
                        transitions.append(gripper_transition_frames(
                            values, self.traj_gripper_threshold))
                # For handoffs, either gripper can mark the next subtask boundary.
                self._gripper_transition_cache[ep_idx] = np.unique(np.concatenate(transitions))
            transitions = self._gripper_transition_cache[ep_idx]
            following = np.searchsorted(transitions, start, side="right")
            end = (int(transitions[following]) if following < len(transitions)
                   else self._episode_lengths[ep_idx] - 1)
        return {
            "traj_horizon_mode": mode, "traj_horizon_chunks": chunks,
            "traj_horizon_length": end - start + 1, "traj_horizon_end_frame": end,
        }

    def _build_sample(self, ep_idx, start):
        sample = super()._build_sample(ep_idx, start)
        record = self.records[ep_idx]
        sample.update(active_arm=record["active_arm"], task_name=record["category"],
                      group_id=record["group_id"], target_index=record["target_index"])
        return sample

    def _frame_boxes(self, file, ep_idx, frame):
        views = [[], [], []]
        for view_index, camera in enumerate(self.cameras):
            if camera not in self.bbox_views:
                continue
            observation = file[f"observation/{camera}"]
            if not bool(observation["target_visible"][frame]):
                continue
            box = np.asarray(observation["target_bbox"][frame], dtype=np.float32)
            if box.shape != (4,) or not np.isfinite(box).all():
                raise ValueError(f"Invalid target_bbox in {self._episode_files[ep_idx]}")
            if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                continue
            views[view_index].append(GroundingBox(
                phrase="indicated target",
                xyxy=tuple(float(v) for v in box),
                confidence=1.0,
                track_id=int(self.records[ep_idx]["target_index"]),
            ))
        return tuple(tuple(view) for view in views)

    def _head_calibration(self, file, ep_idx, start):
        calibration = self.records[ep_idx]["calibration"]
        # Decode the actual source size; output canvas slots are not camera intrinsics.
        image = self._decode_jpeg(file["observation/head_camera/rgb"][start])
        return (np.asarray(calibration["intrinsic_cv"], dtype=np.float64),
                np.asarray(calibration["extrinsic_cv_world_to_camera"], dtype=np.float64),
                image.height, image.width)
