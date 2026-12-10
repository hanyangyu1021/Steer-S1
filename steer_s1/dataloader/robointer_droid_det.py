"""RoboInter DROID v2.1 reader with object-box and trace grounding."""

from __future__ import annotations

import json
import random
from typing import Any, ClassVar, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from steer_s1.dataloader.bases.lerobot_v3_reader import (
    _HEAD_SLOT_H,
    _HEAD_SLOT_W,
    _WRIST_SLOT_H,
    _WRIST_SLOT_W,
    _decode_video_frames,
    _read_data_table_cached,
)
from steer_s1.dataloader.interndata_a1_det import (
    GroundingBox,
    anchored_trajectory_sequence,
    bbox_centers,
    build_bbox_sequence,
    collect_grounding_phrases,
    format_text_label,
    pad_spatial_condition_sequences,
    source_points_to_canvas,
)
from steer_s1.dataloader.oxe_droid import OxeDroidDataset
from steer_s1.dataloader.utils.action_frame import check_action_frame
from steer_s1.dataloader.utils.lerobotv3 import apply_info_splits
from steer_s1.dataloader.utils.normalization import materialize_eef_stats
from steer_s1.dataloader.utils.visual_prompt import (
    CLEAN_FUTURE_BBOX_KEYS,
    CLEAN_FUTURE_TRAJ_KEYS,
    MissingInputVisualPrompt,
    attach_clean_future_fields,
    build_visual_prompt_config,
    render_visual_prompts,
)


_ANNOTATION_COLUMNS = (
    "annotation.object_box",
    "annotation.trace",
    "annotation.origin_shape",
    "annotation.substask",
    "annotation.instruction_add",
    "Q_annotation.substask",
    "Q_annotation.object_box",
    "Q_annotation.trace",
)
_REQUIRED_QUALITY = "Primary"
_INDEX_VERSION = "3"
_ACCEPTED_SUBTASK_QUALITIES = frozenset(("Primary", "Secondary"))
_SUBTASK_PLACEHOLDERS = frozenset(
    (
        "empty",
        "manipulated object",
        "an empty space",
        "empty space",
        "none",
        "null",
        "n/a",
        "no action",
        "not action",
        "nothing",
        "test",
    )
)


def robointer_stats_filename(action_frame: str) -> str:
    if check_action_frame(action_frame) == "legacy":
        return "robointer_eef_stats.json"
    return "robointer_eef_stats_canonical.json"


def _json_value(value):
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def _is_primary(value) -> bool:
    return isinstance(value, str) and value.strip() == _REQUIRED_QUALITY


def _clean_subtask(value) -> Optional[str]:
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    if not text or text.lower().strip(".-_ /") in _SUBTASK_PLACEHOLDERS:
        return None
    return text


def _subtask_text(row, *, require_quality: bool = True) -> Optional[str]:
    if require_quality:
        quality = row.get("Q_annotation.substask")
        if not isinstance(quality, str) or quality.strip() not in _ACCEPTED_SUBTASK_QUALITIES:
            return None
    return _clean_subtask(row.get("annotation.substask"))


def _normalized_box(row) -> Optional[Tuple[float, float, float, float]]:
    if not _is_primary(row.get("Q_annotation.object_box")):
        return None
    raw_box = _json_value(row.get("annotation.object_box"))
    raw_shape = _json_value(row.get("annotation.origin_shape"))
    if raw_box is None or raw_shape is None:
        return None
    points = np.asarray(raw_box, dtype=np.float32).reshape(-1, 2)
    size = np.asarray(raw_shape[:2], dtype=np.float32)
    if len(points) < 2 or size.shape != (2,) or np.any(size <= 0) or not np.isfinite(points[:2]).all():
        return None
    xyxy = np.clip((points[:2] / size).reshape(-1), 0.0, 1.0)
    return tuple(float(value) for value in xyxy)


def _stitched_trace_path(win: pd.DataFrame, horizon: int) -> Optional[np.ndarray]:
    candidates: list[list[np.ndarray]] = [[] for _ in range(horizon)]
    for source_index in range(min(horizon, len(win))):
        source_row = win.iloc[source_index]
        if not _is_primary(source_row.get("Q_annotation.trace")):
            continue
        trace = _json_value(source_row.get("annotation.trace"))
        shape = _json_value(source_row.get("annotation.origin_shape"))
        if trace is None or shape is None:
            continue
        size = np.asarray(shape[:2], dtype=np.float32)
        if size.shape != (2,) or np.any(size <= 0):
            continue
        for trace_offset, point in enumerate(np.asarray(trace, dtype=np.float32).reshape(-1, 2)):
            target_index = source_index + trace_offset
            if target_index >= horizon or not np.isfinite(point).all():
                break
            candidates[target_index].append(point / size)
    path = np.full((horizon, 2), np.nan, dtype=np.float32)
    for index, votes in enumerate(candidates):
        if votes:
            path[index] = np.median(np.stack(votes), axis=0)
    finite = np.isfinite(path).all(axis=1)
    if not finite.any():
        return None
    known = np.flatnonzero(finite)
    target = np.arange(horizon)
    for axis in range(2):
        path[:, axis] = np.interp(target, known, path[known, axis])
    return path


class RoboInterDroidDetDataset(OxeDroidDataset):
    """Random-access v2.1 DROID with InternData-compatible grounding outputs."""

    DATASET_NAME = "RoboInter-DROID-Det"
    DEFAULT_NORMALIZE_MODE = None
    NEEDED_COLS = tuple(dict.fromkeys((*OxeDroidDataset.NEEDED_COLS, *_ANNOTATION_COLUMNS)))
    CONFIG_KEYS: ClassVar[Tuple[str, ...]] = OxeDroidDataset.CONFIG_KEYS + (
        "max_boxes_per_view",
        "traj_num_waypoints",
        "traj_horizon_chunks",
        "traj_horizon_mode",
        "traj_subtask_probability",
        "spatial_condition_augment",
        "traj_keypoint_range",
        "traj_noise_range",
        "traj_keypoint_probability",
        "bbox_jitter_fraction",
        "point_jitter_fraction",
        "visual_prompt",
    )

    def __init__(
        self,
        dataset_dir: str,
        *,
        max_boxes_per_view: int = 5,
        traj_num_waypoints: int = 10,
        traj_horizon_chunks: Sequence[float] = (1, 3),
        traj_horizon_mode: str = "mixed",
        traj_subtask_probability: float = 0.5,
        spatial_condition_augment: bool = True,
        traj_keypoint_range: Sequence[int] = (2, 4),
        traj_noise_range: Sequence[float] = (0.01, 0.02),
        traj_keypoint_probability: float = 0.5,
        bbox_jitter_fraction: float = 0.05,
        point_jitter_fraction: float = 0.05,
        visual_prompt: Optional[Any] = None,
        **kwargs,
    ):
        if int(kwargs.get("window_stride", 1)) != 1:
            raise ValueError("RoboInter DROID Det requires window_stride=1")
        self._det_max_boxes = int(max_boxes_per_view)
        self._det_traj_waypoints = int(traj_num_waypoints)
        horizon_chunks = tuple(float(value) for value in traj_horizon_chunks)
        if len(horizon_chunks) != 2 or horizon_chunks[0] <= 0 or horizon_chunks[0] > horizon_chunks[1]:
            raise ValueError("traj_horizon_chunks must be [positive_min, max] with min <= max")
        if traj_horizon_mode not in ("subtask", "chunks", "mixed"):
            raise ValueError("traj_horizon_mode must be 'subtask', 'chunks', or 'mixed'")
        if not 0.0 <= float(traj_subtask_probability) <= 1.0:
            raise ValueError("traj_subtask_probability must lie in [0, 1]")
        self._det_traj_horizon_chunks = horizon_chunks
        self._det_traj_horizon_mode = str(traj_horizon_mode)
        self._det_traj_subtask_probability = float(traj_subtask_probability)
        self._det_spatial_augment = bool(spatial_condition_augment)
        self._det_keypoint_range = tuple(int(value) for value in traj_keypoint_range)
        self._det_noise_range = tuple(float(value) for value in traj_noise_range)
        self._det_keypoint_probability = float(traj_keypoint_probability)
        self._det_bbox_jitter = float(bbox_jitter_fraction)
        self._det_point_jitter = float(point_jitter_fraction)
        split = str(kwargs.get("split", "train"))
        self._det_visual_prompt = build_visual_prompt_config(visual_prompt, split=split)
        super().__init__(dataset_dir, **kwargs)

    def _build_episode_index(self, info: dict) -> pd.DataFrame:
        episodes_path = self._dataset_dir / "meta" / "episodes.jsonl"
        rows = []
        dataset_offset = 0
        chunk_size = int(info.get("chunks_size", 1000))
        cameras = (self.HEAD_CAMERA, self.LEFT_WRIST_CAMERA)
        with episodes_path.open(encoding="utf-8") as stream:
            for line in stream:
                payload = json.loads(line)
                episode_index = int(payload["episode_index"])
                length = int(payload["length"])
                chunk_index = episode_index // chunk_size
                row = {
                    "episode_index": episode_index,
                    "length": length,
                    "tasks": payload.get("tasks", []),
                    "dataset_from_index": dataset_offset,
                    "dataset_to_index": dataset_offset + length,
                    "data/chunk_index": chunk_index,
                    "data/file_index": episode_index,
                    "_data_row_offset": 0,
                }
                for camera in cameras:
                    row[f"videos/{camera}/chunk_index"] = chunk_index
                    row[f"videos/{camera}/file_index"] = episode_index
                    row[f"videos/{camera}/from_timestamp"] = 0.0
                    row[f"videos/{camera}/to_timestamp"] = length / float(info["fps"])
                    row[self._video_offset_col(camera)] = 0
                rows.append(row)
                dataset_offset += length
        episodes = pd.DataFrame(rows)
        return apply_info_splits(
            episodes,
            self._split,
            info.get("splits", {}) or {},
            source_name=self.DATASET_NAME,
        )

    def _load_excluded_episode_indices(self) -> set[int]:
        path = self._dataset_dir / "meta" / "excluded_episodes.json"
        if not path.is_file():
            return set()
        payload = json.loads(path.read_text())
        values = payload.get("episode_indices", payload if isinstance(payload, list) else [])
        return {int(value) for value in values}

    def _load_prompts(self) -> None:
        # RoboInter pretraining is conditioned on the current annotated
        # subtask, not the episode-level task vocabulary.
        self._task_idx_to_text = {}

    def _resolve_prompt(self, row, win: pd.DataFrame) -> str:
        prompt = _subtask_text(win.iloc[0], require_quality=True)
        if prompt is None:
            raise ValueError(
                f"{self.DATASET_NAME} index admitted an invalid current substask "
                f"(episode_index={int(row['episode_index'])})"
            )
        return prompt

    def _load_stats(self, info: dict) -> Optional[dict]:
        if not self._normalize_mode or self._normalize_mode in ("none", "null"):
            return None
        path = self._dataset_dir / "meta" / robointer_stats_filename(self.action_frame)
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} missing; prepare RoboInter EEF stats or set normalize_mode=null"
            )
        raw = json.loads(path.read_text())
        if raw.get("action_frame", "legacy") != self.action_frame:
            raise ValueError(
                f"{path} was computed for action_frame={raw.get('action_frame', 'legacy')!r}, "
                f"but this reader uses {self.action_frame!r}; recompute it."
            )
        if (
            raw.get("index_version") != _INDEX_VERSION
            or raw.get("population")
            != "unique source rows covered by accepted 33-frame detection windows"
            or not isinstance(raw.get("index_rows"), int)
        ):
            raise ValueError(f"{path} has stale or incomplete RoboInter index provenance")
        self._robointer_stats_index_rows = int(raw["index_rows"])
        return materialize_eef_stats(
            raw,
            self._normalize_mode,
            dim=10,
            strict_minmax=True,
            source_hint=str(path),
            force_rot6d_identity=True,
        )

    def _load_data_table(self, chunk_idx: int, file_idx: int):
        path = self._dataset_dir / self._data_path_template.format(
            episode_chunk=chunk_idx,
            episode_index=file_idx,
        )
        return _read_data_table_cached(str(path), tuple(self.NEEDED_COLS))

    def _decode_one_camera(self, camera, row, ep_local, offset, real_local_indices, *, kind: str):
        if camera is None:
            return []
        chunk_index = int(row[f"videos/{camera}/chunk_index"])
        episode_index = int(row[f"videos/{camera}/file_index"])
        path = self._dataset_dir / self._video_path_template.format(
            episode_chunk=chunk_index,
            video_key=camera,
            episode_index=episode_index,
        )
        frame_indices = (real_local_indices + offset).tolist()
        if kind == "head":
            height, width = (_HEAD_SLOT_H, _HEAD_SLOT_W) if self._multiview else (self._height, self._width)
            return _decode_video_frames(str(path), frame_indices, height, width)
        try:
            return _decode_video_frames(str(path), frame_indices, _WRIST_SLOT_H, _WRIST_SLOT_W)
        except self.WRIST_DECODE_TOLERATED:
            return []

    def _post_init(self, info: dict) -> None:
        index_paths = sorted((self._dataset_dir / "meta" / "robointer_droid_det_index").glob("chunk-*.parquet"))
        if not index_paths:
            raise FileNotFoundError(
                f"No annotation index below {self._dataset_dir}/meta/robointer_droid_det_index; "
                "run scripts/prepare_robointer_droid_det_index.py first"
            )
        for path in index_paths:
            metadata = pq.read_schema(path).metadata or {}
            version = metadata.get(b"robointer_droid_det_index_version", b"").decode()
            quality = metadata.get(b"quality_filter", b"").decode()
            subtask_quality = metadata.get(b"subtask_quality_filter", b"").decode()
            prompt_source = metadata.get(b"prompt_source", b"").decode()
            if (
                version != _INDEX_VERSION
                or quality != _REQUIRED_QUALITY
                or subtask_quality != "Primary,Secondary"
                or prompt_source != "annotation.substask"
            ):
                raise ValueError(
                    f"{path} has stale RoboInter prompt/index metadata "
                    f"(version={version!r}, quality_filter={quality!r}, "
                    f"subtask_quality_filter={subtask_quality!r}, prompt_source={prompt_source!r}); "
                    "rebuild with scripts/prepare_robointer_droid_det_index.py"
                )
        if (
            hasattr(self, "_robointer_stats_index_rows")
            and sum(pq.read_metadata(path).num_rows for path in index_paths)
            != self._robointer_stats_index_rows
        ):
            raise ValueError(
                "RoboInter stats index population does not match the current annotation index; "
                f"recompute meta/{robointer_stats_filename(self.action_frame)}"
            )
        tables = [pq.read_table(path) for path in index_paths]
        index = pa.concat_tables(tables).to_pandas()
        episode_to_local = {
            int(episode_index): local for local, episode_index in enumerate(self._eps_df["episode_index"].tolist())
        }
        base_indices = []
        episode_indices = []
        frame_indices = []
        phrases = []
        subtask_qualities = []
        for record in index.itertuples(index=False):
            episode_index = int(record.episode_index)
            local = episode_to_local.get(episode_index)
            if local is None:
                continue
            frame_index = int(record.frame_index)
            if frame_index < int(self._ep_valid_start[local]) or frame_index + self._num_frames > int(
                self._ep_valid_end[local]
            ):
                continue
            base_indices.append(int(self._cum_n_starts[local]) + frame_index - int(self._ep_valid_start[local]))
            episode_indices.append(episode_index)
            frame_indices.append(frame_index)
            phrases.append(str(record.phrase))
            subtask_qualities.append(str(record.subtask_quality))
        self._det_base_indices = np.asarray(base_indices, dtype=np.int64)
        self._det_episode_indices = np.asarray(episode_indices, dtype=np.int64)
        self._det_frame_indices = np.asarray(frame_indices, dtype=np.int64)
        self._det_phrases = phrases
        self._det_subtask_qualities = subtask_qualities
        self._episode_to_local = episode_to_local
        if not len(self._det_base_indices):
            raise ValueError("RoboInter DROID annotation index produced no sampleable windows")

    def __len__(self) -> int:
        return len(getattr(self, "_det_base_indices", ()))

    def _trajectory_fields(self, win: pd.DataFrame, augment: bool) -> Dict[str, Any]:
        time_steps = len(self._video_sample_indices)
        source = np.zeros((time_steps, 2, self._det_traj_waypoints, 2), dtype=np.float32)
        valid = np.zeros((time_steps, 2, self._det_traj_waypoints), dtype=bool)
        render_valid = np.zeros_like(valid)
        path = _stitched_trace_path(win, len(win))
        if path is not None:
            sequence, suffix_valid = anchored_trajectory_sequence(
                path,
                self._video_sample_indices,
                self._det_traj_waypoints,
                augment=augment,
                keypoint_range=self._det_keypoint_range,
                noise_range=self._det_noise_range,
                keypoint_probability=self._det_keypoint_probability,
            )
            source[:, 0] = sequence
            render_valid[:, 0] = suffix_valid
            in_frame = (
                np.isfinite(sequence).all(axis=-1)
                & (sequence[..., 0] >= 0.0)
                & (sequence[..., 0] < 1.0)
                & (sequence[..., 1] >= 0.0)
                & (sequence[..., 1] < 1.0)
            )
            valid[:, 0] = suffix_valid & in_frame
        return {
            "traj_2d_sequence": torch.from_numpy(source),
            "traj_canvas_sequence": torch.from_numpy(source_points_to_canvas(source, self._multiview)),
            "traj_valid_sequence": torch.from_numpy(valid),
            "traj_render_valid_sequence": torch.from_numpy(render_valid),
        }

    @staticmethod
    def _table_subtask_text(table: pa.Table, index: int) -> Optional[str]:
        quality = table["Q_annotation.substask"][index].as_py()
        if not isinstance(quality, str) or quality.strip() not in _ACCEPTED_SUBTASK_QUALITIES:
            return None
        return _clean_subtask(table["annotation.substask"][index].as_py())

    @staticmethod
    def _table_trace_is_usable(table: pa.Table, index: int) -> bool:
        return _is_primary(table["Q_annotation.trace"][index].as_py()) and _json_value(
            table["annotation.trace"][index].as_py()
        ) is not None

    def _select_trajectory_window(
        self,
        table: pa.Table,
        frame_index: int,
        valid_end: int,
        indexed_prompt: str,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Sample a continuous chunk horizon or use the current subtask."""

        valid_end = min(int(valid_end), len(table))
        requested_mode = self._det_traj_horizon_mode
        horizon_mode = requested_mode
        if horizon_mode == "mixed":
            horizon_mode = (
                "subtask"
                if self._split == "train"
                and random.random() < self._det_traj_subtask_probability
                else "chunks"
            )

        effective_end = int(frame_index)
        short_subtask_fallback = False
        if horizon_mode == "subtask":
            while (
                effective_end < valid_end
                and self._table_trace_is_usable(table, effective_end)
                and self._table_subtask_text(table, effective_end) == indexed_prompt
            ):
                effective_end += 1
            if effective_end - frame_index < self._num_frames:
                horizon_mode = "chunks"
                short_subtask_fallback = True

        requested_steps: Optional[int] = None
        if horizon_mode == "chunks":
            min_chunks, max_chunks = self._det_traj_horizon_chunks
            steps_per_chunk = self._num_frames - 1
            if short_subtask_fallback:
                requested_steps = steps_per_chunk
            elif self._split == "train" and min_chunks < max_chunks:
                requested_steps = random.randint(
                    int(round(min_chunks * steps_per_chunk)),
                    int(round(max_chunks * steps_per_chunk)),
                )
            else:
                requested_steps = int(round(max_chunks * steps_per_chunk))
            desired_end = min(frame_index + requested_steps + 1, valid_end)
            effective_end = frame_index
            while effective_end < desired_end and self._table_trace_is_usable(
                table, effective_end
            ):
                effective_end += 1

        if effective_end <= frame_index:
            effective_end = min(frame_index + self._num_frames, valid_end)
        window = table.slice(frame_index, effective_end - frame_index).to_pandas()
        return window, {
            "traj_horizon_mode": horizon_mode,
            "traj_horizon_steps": max(0, effective_end - frame_index - 1),
            "traj_horizon_requested_steps": requested_steps,
            "traj_horizon_end_frame": effective_end,
            "traj_short_subtask_fallback": short_subtask_fallback,
        }

    def _getitem_impl(self, idx: int) -> dict:
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        base_index = int(self._det_base_indices[idx])
        episode_index = int(self._det_episode_indices[idx])
        frame_index = int(self._det_frame_indices[idx])
        indexed_prompt = self._det_phrases[idx]
        subtask_quality = self._det_subtask_qualities[idx]
        sample = super()._getitem_impl(base_index)
        if sample["prompt"] != indexed_prompt:
            raise ValueError(
                f"{self.DATASET_NAME} prompt/index mismatch at episode={episode_index} frame={frame_index}: "
                f"{sample['prompt']!r} != {indexed_prompt!r}"
            )
        ep_local = self._episode_to_local[episode_index]
        row = self._eps_df.iloc[ep_local]
        table = self._load_data_table(int(row["data/chunk_index"]), episode_index)
        win = table.slice(frame_index, self._num_frames).to_pandas()
        trajectory_win, trajectory_metadata = self._select_trajectory_window(
            table,
            frame_index,
            int(self._ep_valid_end[ep_local]),
            indexed_prompt,
        )

        boxes_by_frame = {}
        for offset in self._video_sample_indices:
            source_index = int(offset)
            source_row = win.iloc[source_index]
            box = _normalized_box(source_row)
            phrase = _subtask_text(source_row, require_quality=False) or indexed_prompt
            boxes = (GroundingBox(phrase=phrase, xyxy=box, confidence=1.0),) if box is not None else ()
            boxes_by_frame[(episode_index, frame_index + source_index)] = (boxes, (), ())
        augment = self._split == "train" and self._det_spatial_augment
        bbox_jitter = self._det_bbox_jitter if augment else 0.0
        point_jitter = self._det_point_jitter if augment else 0.0
        sequence_fields = build_bbox_sequence(
            boxes_by_frame,
            episode_index,
            frame_index,
            self._video_sample_indices,
            self._det_max_boxes,
            self._multiview,
            bbox_jitter_fraction=bbox_jitter,
            point_jitter_fraction=point_jitter,
        )
        bbox = sequence_fields["bbox_sequence"][0]
        bbox_canvas = sequence_fields["bbox_canvas_sequence"][0]
        bbox_valid = sequence_fields["bbox_valid_sequence"][0]
        bbox_confidence = sequence_fields["bbox_confidence_sequence"][0]
        bbox_phrase = sequence_fields["bbox_phrase_sequence"][0]
        anchor_boxes = boxes_by_frame[(episode_index, frame_index)]
        grounding_phrases = collect_grounding_phrases(anchor_boxes)
        grounding_text = "; ".join(grounding_phrases)
        instruction = indexed_prompt
        trajectory_fields = self._trajectory_fields(trajectory_win, augment)
        if not bool(trajectory_fields["traj_valid_sequence"][0].any()):
            raise MissingInputVisualPrompt(
                "RoboInter window has no visible current-frame trajectory"
            )
        attach_clean_future_fields(
            trajectory_fields,
            self._trajectory_fields(trajectory_win.iloc[: self._num_frames], False),
            CLEAN_FUTURE_TRAJ_KEYS,
        )
        if bbox_jitter > 0 or point_jitter > 0:
            attach_clean_future_fields(
                trajectory_fields,
                build_bbox_sequence(
                    boxes_by_frame,
                    episode_index,
                    frame_index,
                    self._video_sample_indices,
                    self._det_max_boxes,
                    self._multiview,
                ),
                CLEAN_FUTURE_BBOX_KEYS,
            )
        sample.update(
            {
                "prompt": instruction,
                "task": instruction,
                "instruction": instruction,
                "subtask_text": indexed_prompt,
                "subtask_quality": subtask_quality,
                "prompt_source": "current_annotation.substask",
                "grounding_text": grounding_text,
                "grounding_phrases": grounding_phrases,
                "text_label": format_text_label(anchor_boxes),
                "bbox": bbox,
                "bbox_canvas": bbox_canvas,
                "bbox_valid": bbox_valid,
                "bbox_confidence": bbox_confidence,
                "bbox_phrase": bbox_phrase,
                "point": torch.from_numpy(bbox_centers(bbox.numpy(), bbox_valid.numpy())),
                "point_canvas": torch.from_numpy(bbox_centers(bbox_canvas.numpy(), bbox_valid.numpy())),
                "point_valid": bbox_valid.clone(),
                "point_phrase": bbox_phrase,
                "point_source": "bbox_center",
                "bbox_episode_index": episode_index,
                "bbox_frame_index": frame_index,
                **trajectory_metadata,
                **sequence_fields,
                **trajectory_fields,
            }
        )
        render_visual_prompts(sample, self._det_visual_prompt, multiview=self._multiview)
        return pad_spatial_condition_sequences(sample, sample["video_mask"])

    @property
    def effective_hours(self) -> float:
        return float(len(self)) * 4.0 / self._fps / 3600.0


__all__ = ["RoboInterDroidDetDataset"]
