"""Shared visual-prompt sampling and rendering for training and inspection."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageColor, ImageDraw, ImageFilter

from steer_s1.dataloader.transforms.multiview import format_prompt_for_inference, multiview_slot_bounds


@dataclass(frozen=True)
class VisualPromptConfig:
    """Sampling and drawing policy for prompts painted into video frames."""

    enabled: bool = False
    require_input_prompt: bool = False
    spatial_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0)  # none, bbox, point
    trajectory_probability: float = 0.5
    # When set, overrides spatial_weights/trajectory_probability: one draw gives
    # bbox+trajectory together with this probability, otherwise neither.
    bbox_trajectory_joint_probability: Optional[float] = None
    # Paint prompts on the conditioning frame (index 0) only; predicted future
    # frames keep the raw RGB.
    input_frame_only: bool = False
    bbox_colors: Tuple[str, str, str] = ("#ff3030", "#ff3030", "#ff3030")
    point_colors: Tuple[str, str, str] = ("#ff3030", "#00ff66", "#00aaff")
    trajectory_colors: Tuple[str, str] = ("#00e5ff", "#ff9d00")
    bbox_line_width: int = 2
    line_width: int = 4
    point_radius: int = 4
    post_aug_probability: float = 0.0
    post_aug_crop_ratio: float = 1.0
    post_aug_rotation_degrees: float = 0.0
    emit_correspondence_masks: bool = False
    correspondence_mask_downsample: int = 4
    correspondence_bbox_blur_radius: float = 2.0
    correspondence_point_sigma_pixels: float = 16.0
    # Append a "Follow the ..." sentence naming the drawn input-frame cues to the task prompt.
    # Deploy reads the same flag from the checkpoint config, so train and eval prompts match.
    append_guidance_text: bool = False
    # With append_guidance_text, replace the whole prompt by the guidance sentence on this
    # fraction of the samples that carry an input-frame cue (train only).
    guidance_replace_probability: float = 0.0


def _guidance_sentence(has_bbox: bool, has_traj: bool) -> Optional[str]:
    if has_bbox and has_traj:
        return "Follow the trajectory and bounding boxes in the front view."
    if has_traj:
        return "Follow the trajectory in the front view."
    if has_bbox:
        return "Follow the bounding boxes in the front view."
    return None


def append_visual_prompt_guidance(prompt: str, *, has_bbox: bool, has_traj: bool) -> str:
    """Append the sentence naming the drawn cues; return ``prompt`` unchanged when none were drawn."""
    guidance = _guidance_sentence(has_bbox, has_traj)
    if guidance is None:
        return prompt
    prompt = prompt.rstrip()
    if not prompt:
        return guidance
    if prompt[-1] not in ".!?":
        prompt += "."
    return f"{prompt} {guidance}"


PROMPT_TEMPLATE_PREFIX = format_prompt_for_inference("")


def apply_visual_prompt_guidance(
    prompt: str, *, has_bbox: bool, has_traj: bool, replace_probability: float = 0.0,
) -> Tuple[str, bool]:
    """Replace the prompt by the guidance sentence with ``replace_probability``, else append it.

    Returns ``(prompt, replaced)``. A replacement keeps the RoboTwin instruction template
    only when the original prompt used it, so every source stays in its own text format.
    """
    guidance = _guidance_sentence(has_bbox, has_traj)
    if guidance is None:
        return prompt, False
    if replace_probability > 0.0 and random.random() < replace_probability:
        return (format_prompt_for_inference(guidance)
                if prompt.startswith(PROMPT_TEMPLATE_PREFIX) else guidance), True
    return append_visual_prompt_guidance(prompt, has_bbox=has_bbox, has_traj=has_traj), False


def build_visual_prompt_config(config: Any, *, split: str) -> VisualPromptConfig:
    """Parse the shared visual-prompt config; non-train splits never sample overlays."""

    values = config or {}
    get = values.get if hasattr(values, "get") else (lambda _key, default: default)
    spatial = get("spatial_weights", {}) or {}
    spatial_get = spatial.get if hasattr(spatial, "get") else (lambda _key, default: default)
    weights = tuple(float(spatial_get(name, 1.0)) for name in ("none", "bbox", "point"))
    if any(value < 0.0 for value in weights) or sum(weights) <= 0.0:
        raise ValueError("visual_prompt.spatial_weights must be non-negative with a positive sum")
    trajectory_probability = float(get("trajectory_probability", 0.5))
    if not 0.0 <= trajectory_probability <= 1.0:
        raise ValueError("visual_prompt.trajectory_probability must lie in [0,1]")
    joint_probability = get("bbox_trajectory_joint_probability", None)
    if joint_probability is not None:
        joint_probability = float(joint_probability)
        if not 0.0 <= joint_probability <= 1.0:
            raise ValueError("visual_prompt.bbox_trajectory_joint_probability must lie in [0,1]")
        weights = (1.0 - joint_probability, joint_probability, 0.0)
        trajectory_probability = joint_probability
    require_input_prompt = bool(get("require_input_prompt", False))
    if split == "train" and require_input_prompt and (not get("enabled", False)
                                 or (weights[1] + weights[2] == 0 and trajectory_probability == 0)):
        raise ValueError("visual_prompt.require_input_prompt needs an enabled bbox, point or trajectory mode")

    bbox_colors = tuple(str(value) for value in get("bbox_colors", ("#ff3030", "#ff3030", "#ff3030")))
    point_colors = tuple(str(value) for value in get("point_colors", bbox_colors))
    trajectory_colors = tuple(str(value) for value in get("trajectory_colors", ("#00e5ff", "#ff9d00")))
    if len(bbox_colors) != 3 or len(point_colors) != 3:
        raise ValueError("visual_prompt bbox_colors/point_colors must contain one color per camera view")
    if len(trajectory_colors) != 2:
        raise ValueError("visual_prompt.trajectory_colors must contain left/right colors")
    all_colors = (*bbox_colors, *point_colors, *trajectory_colors)
    if any(len(color) != 7 or not color.startswith("#") for color in all_colors):
        raise ValueError("visual_prompt colors must use #RRGGBB strings")

    bbox_line_width = int(get("bbox_line_width", 2))
    line_width = int(get("line_width", 4))
    point_radius = int(get("point_radius", 4))
    if bbox_line_width <= 0 or line_width <= 0 or point_radius <= 0:
        raise ValueError(
            "visual_prompt bbox_line_width, line_width and point_radius must be positive"
        )
    post_aug = get("post_render_augmentation", {}) or {}
    post_aug_get = (
        post_aug.get if hasattr(post_aug, "get") else (lambda _key, default: default)
    )
    post_aug_probability = float(post_aug_get("probability", 0.0))
    post_aug_crop_ratio = float(post_aug_get("crop_ratio", 1.0))
    post_aug_rotation_degrees = float(post_aug_get("rotation_degrees", 0.0))
    if not 0.0 <= post_aug_probability <= 1.0:
        raise ValueError("visual_prompt.post_render_augmentation.probability must lie in [0,1]")
    if not 0.0 < post_aug_crop_ratio <= 1.0:
        raise ValueError("visual_prompt.post_render_augmentation.crop_ratio must lie in (0,1]")
    if post_aug_rotation_degrees < 0.0:
        raise ValueError(
            "visual_prompt.post_render_augmentation.rotation_degrees must be non-negative"
        )
    mask_downsample = int(get("correspondence_mask_downsample", 4))
    bbox_blur_radius = float(get("correspondence_bbox_blur_radius", 2.0))
    point_sigma_pixels = float(get("correspondence_point_sigma_pixels", 16.0))
    if mask_downsample < 1:
        raise ValueError("visual_prompt.correspondence_mask_downsample must be >= 1")
    if bbox_blur_radius < 0.0 or point_sigma_pixels <= 0.0:
        raise ValueError(
            "visual_prompt correspondence blur radius must be non-negative and point sigma positive"
        )
    guidance_replace_probability = float(get("guidance_replace_probability", 0.0))
    if not 0.0 <= guidance_replace_probability <= 1.0:
        raise ValueError("visual_prompt.guidance_replace_probability must lie in [0,1]")
    return VisualPromptConfig(
        enabled=bool(get("enabled", False)) and split == "train",
        require_input_prompt=require_input_prompt and split == "train",
        spatial_weights=weights,
        trajectory_probability=trajectory_probability,
        bbox_trajectory_joint_probability=joint_probability,
        input_frame_only=bool(get("input_frame_only", False)),
        bbox_colors=bbox_colors,
        point_colors=point_colors,
        trajectory_colors=trajectory_colors,
        bbox_line_width=bbox_line_width,
        line_width=line_width,
        point_radius=point_radius,
        post_aug_probability=post_aug_probability,
        post_aug_crop_ratio=post_aug_crop_ratio,
        post_aug_rotation_degrees=post_aug_rotation_degrees,
        emit_correspondence_masks=bool(get("emit_correspondence_masks", False)) and split == "train",
        correspondence_mask_downsample=mask_downsample,
        correspondence_bbox_blur_radius=bbox_blur_radius,
        correspondence_point_sigma_pixels=point_sigma_pixels,
        append_guidance_text=bool(get("append_guidance_text", False)),
        guidance_replace_probability=guidance_replace_probability,
    )


DEFAULT_BBOX_FILL_ALPHA = 0.10


def draw_bbox_rectangle(
    frame: Image.Image,
    pixel_box: Tuple[float, float, float, float],
    *,
    color: str,
    width: int = 2,
    fill_alpha: float = DEFAULT_BBOX_FILL_ALPHA,
) -> None:
    """Paint a translucent box in place, retaining its opaque outline."""

    if not 0.0 <= fill_alpha <= 1.0:
        raise ValueError("bbox fill_alpha must lie in [0,1]")
    if fill_alpha > 0.0:
        fill = (*ImageColor.getrgb(color), round(255 * fill_alpha))
        if frame.mode == "RGB":
            ImageDraw.Draw(frame, "RGBA").rectangle(pixel_box, fill=fill)
        else:
            overlay = Image.new("RGBA", frame.size)
            ImageDraw.Draw(overlay).rectangle(pixel_box, fill=fill)
            blended = Image.alpha_composite(frame.convert("RGBA"), overlay)
            frame.paste(blended.convert(frame.mode))
    ImageDraw.Draw(frame).rectangle(pixel_box, outline=color, width=width)


def draw_bbox_visual_prompt(
    frame: Image.Image,
    boxes: np.ndarray,
    valid: np.ndarray,
    *,
    colors: Tuple[str, str, str] = ("#ff3030", "#ff3030", "#ff3030"),
    width: int = 2,
    fill_alpha: float = DEFAULT_BBOX_FILL_ALPHA,
) -> None:
    """Draw normalized per-view boxes with 10% fill and opaque borders."""

    for view_index in range(min(3, valid.shape[0])):
        for box_index in np.flatnonzero(valid[view_index]):
            x1, y1, x2, y2 = boxes[view_index, box_index]
            draw_bbox_rectangle(
                frame,
                (
                    float(x1) * frame.width,
                    float(y1) * frame.height,
                    float(x2) * frame.width,
                    float(y2) * frame.height,
                ),
                color=colors[view_index],
                width=width,
                fill_alpha=fill_alpha,
            )


def draw_point_visual_prompt(
    frame: Image.Image,
    points: np.ndarray,
    valid: np.ndarray,
    *,
    colors: Tuple[str, str, str] = ("#ff3030", "#00ff66", "#00aaff"),
    radius: int = 4,
) -> None:
    """Draw white-ringed point crosshairs using the dataloader-preview style."""

    draw = ImageDraw.Draw(frame)
    cross_radius = radius + 2
    for view_index in range(min(3, valid.shape[0])):
        color = colors[view_index]
        for point_index in np.flatnonzero(valid[view_index]):
            x, y = points[view_index, point_index]
            px, py = float(x) * frame.width, float(y) * frame.height
            circle = (px - radius, py - radius, px + radius, py + radius)
            draw.ellipse(circle, outline="white", width=3)
            draw.ellipse(circle, outline=color, width=2)
            draw.line((px - cross_radius, py, px + cross_radius, py), fill=color, width=2)
            draw.line((px, py - cross_radius, px, py + cross_radius), fill=color, width=2)


def draw_trajectory_visual_prompt(
    frame: Image.Image,
    trajectory: np.ndarray,
    valid: np.ndarray,
    *,
    colors: Tuple[str, str] = ("#00e5ff", "#ff9d00"),
    width: int = 4,
    multiview: bool = False,
) -> None:
    """Paint a bold path, faint halo, start circle and yellow target square.

    Coordinates and validity runs are preserved. Multiview trajectories belong
    to the top camera; clipping includes the halo and antialiased endpoints.
    """
    if width <= 0:
        raise ValueError("trajectory width must be positive")
    if not np.asarray(valid).any():
        return
    scale = 3
    view_height = multiview_slot_bounds(frame.width, frame.height)[0][3] if multiview else frame.height
    size = (frame.width * scale, view_height * scale)
    overlay = Image.new("RGBA", size)
    for arm_index in range(min(len(colors), trajectory.shape[0], valid.shape[0])):
        points = np.asarray(trajectory[arm_index])
        arm_valid = np.asarray(valid[arm_index], dtype=bool) & np.isfinite(points).all(axis=-1)
        indices = np.flatnonzero(arm_valid)
        if not indices.size:
            continue
        color = colors[arm_index]
        pixels = points * np.array(frame.size) * scale
        runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        mask = Image.new("L", size)
        draw = ImageDraw.Draw(mask)
        radius = width * scale / 2
        for run in runs:
            if len(run) < 2:
                continue
            run_pixels = [tuple(pixels[index]) for index in run]
            draw.line(run_pixels, fill=255, width=width * scale, joint="curve")
            for x, y in run_pixels:
                draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=255)
        halo = mask.filter(ImageFilter.GaussianBlur(1.2 * scale))
        halo = halo.point([round(value * 0.18) for value in range(256)])
        layer = Image.new("RGBA", size, color)
        layer.putalpha(halo)
        overlay = Image.alpha_composite(overlay, layer)
        layer.putalpha(mask)
        overlay = Image.alpha_composite(overlay, layer)
        draw = ImageDraw.Draw(overlay)
        x, y = pixels[indices[0]]
        radius = max(4.5, width) * scale
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color, outline="white", width=scale)
        x, y = pixels[indices[-1]]
        radius = max(4, width) * scale
        draw.rectangle((x-radius, y-radius, x+radius, y+radius), fill="#ffe600", outline=color, width=scale)

    overlay = overlay.resize((frame.width, view_height), Image.Resampling.LANCZOS)
    result = frame.convert("RGBA")
    result.alpha_composite(overlay, (0, 0))
    frame.paste(result.convert(frame.mode))


def rasterize_bbox_mask(boxes, valid, size: tuple[int, int]) -> Image.Image:
    """Union of normalized canvas boxes, as a filled L-mode first-frame mask.

    Use the same pixel convention as draw_bbox_visual_prompt. Token coverage
    is obtained by area pooling this mask, rather than selecting border pixels.
    """
    boxes = np.asarray(boxes, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    if boxes.shape != (*valid.shape, 4):
        raise ValueError("bbox coordinates must have shape [*valid.shape, 4]")
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for x1, y1, x2, y2 in boxes[valid]:
        if not np.isfinite([x1, y1, x2, y2]).all():
            continue
        x1, y1, x2, y2 = np.clip([x1, y1, x2, y2], 0, 1)
        if x2 > x1 and y2 > y1:
            draw.rectangle((x1 * size[0], y1 * size[1], x2 * size[0], y2 * size[1]), fill=255)
    return mask


def _rasterize_one_bbox_relation(
    boxes: np.ndarray,
    valid: np.ndarray,
    track_ids: np.ndarray,
    *,
    relation_key: tuple[str, int, int],
    size: tuple[int, int],
    blur_radius: float,
) -> list[Image.Image]:
    """Rasterize one identity-preserving bbox relation over all frames."""

    masks = []
    kind, first, second = relation_key
    for time_index in range(boxes.shape[0]):
        if kind == "track":
            selected = valid[time_index] & (track_ids[time_index] == first)
        else:
            selected = np.zeros_like(valid[time_index])
            if first < selected.shape[0] and second < selected.shape[1]:
                selected[first, second] = valid[time_index, first, second]
        mask = rasterize_bbox_mask(boxes[time_index], selected, size)
        if blur_radius > 0.0:
            mask = mask.filter(ImageFilter.GaussianBlur(blur_radius))
        masks.append(mask)
    return masks


def _rasterize_point_relation(
    positions: np.ndarray,
    valid: np.ndarray,
    *,
    arm_index: int,
    size: tuple[int, int],
    sigma_pixels: float,
) -> list[Image.Image]:
    """Rasterize one arm's frame-aligned TCP positions as Gaussian masks."""

    width, height = size
    yy, xx = np.mgrid[:height, :width]
    masks = []
    for time_index in range(positions.shape[0]):
        values = np.zeros((height, width), dtype=np.uint8)
        if valid[time_index, arm_index]:
            x, y = positions[time_index, arm_index] * np.asarray((width, height))
            if np.isfinite((x, y)).all():
                squared_distance = (xx - x) ** 2 + (yy - y) ** 2
                values = np.rint(
                    255.0 * np.exp(-0.5 * squared_distance / (sigma_pixels ** 2))
                ).astype(np.uint8)
        masks.append(Image.fromarray(values, mode="L"))
    return masks


def _build_correspondence_masks(
    sample: Dict[str, Any],
    *,
    spatial_mode: str,
    draw_trajectory: bool,
    size: tuple[int, int],
    config: VisualPromptConfig,
) -> tuple[list[list[Image.Image]], list[int], list[str]]:
    """Build per-relation, per-frame masks for cues actually rendered."""

    relations: list[list[Image.Image]] = []
    relation_types: list[int] = []
    relation_labels: list[str] = []

    if spatial_mode == "bbox":
        boxes = _numpy_prompt_value(sample["bbox_canvas_sequence"])
        valid = _numpy_prompt_value(sample["bbox_valid_sequence"]).astype(bool)
        track_ids = _numpy_prompt_value(
            sample.get("bbox_track_id_sequence", np.full(valid.shape, -1))
        ).astype(np.int64)
        keys: list[tuple[str, int, int]] = []
        seen_tracks: set[int] = set()
        for view_index, box_index in np.argwhere(valid[0]):
            track_id = int(track_ids[0, view_index, box_index])
            if track_id >= 0:
                if track_id in seen_tracks:
                    continue
                seen_tracks.add(track_id)
                keys.append(("track", track_id, -1))
            else:
                keys.append(("slot", int(view_index), int(box_index)))
        for key in keys:
            relations.append(
                _rasterize_one_bbox_relation(
                    boxes,
                    valid,
                    track_ids,
                    relation_key=key,
                    size=size,
                    blur_radius=config.correspondence_bbox_blur_radius,
                )
            )
            relation_types.append(0)
            relation_labels.append(
                f"bbox actor_id={key[1]}"
                if key[0] == "track"
                else f"bbox slot={key[1]}:{key[2]}"
            )

    if draw_trajectory and "traj_canvas_sequence" in sample:
        if {
            "traj_position_canvas_sequence", "traj_position_valid_sequence"
        }.issubset(sample):
            positions = _numpy_prompt_value(sample["traj_position_canvas_sequence"])
            valid = _numpy_prompt_value(sample["traj_position_valid_sequence"]).astype(bool)
        else:
            trajectory = _numpy_prompt_value(sample["traj_canvas_sequence"])
            waypoint_valid = _numpy_prompt_value(sample["traj_valid_sequence"]).astype(bool)
            positions = np.zeros(trajectory.shape[:2] + (2,), dtype=np.float32)
            valid = np.zeros(trajectory.shape[:2], dtype=bool)
            for time_index in range(trajectory.shape[0]):
                for arm_index in range(trajectory.shape[1]):
                    indices = np.flatnonzero(waypoint_valid[time_index, arm_index])
                    if indices.size:
                        point = trajectory[time_index, arm_index, indices[0]]
                        if np.isfinite(point).all():
                            positions[time_index, arm_index] = point
                            valid[time_index, arm_index] = True
        for arm_index in range(positions.shape[1]):
            if valid[0, arm_index]:
                relations.append(
                    _rasterize_point_relation(
                        positions,
                        valid,
                        arm_index=arm_index,
                        size=size,
                        sigma_pixels=config.correspondence_point_sigma_pixels,
                    )
                )
                relation_types.append(1)
                relation_labels.append(
                    f"trajectory {'left' if arm_index == 0 else 'right'}"
                )

    return relations, relation_types, relation_labels


def _pack_correspondence_masks(
    relations: list[list[Image.Image]],
    relation_types: list[int],
    *,
    frame_count: int,
    size: tuple[int, int],
    downsample: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert augmented PIL masks to compact ``[R,T,H,W]`` tensors."""

    output_size = (
        max(1, int(round(size[0] / downsample))),
        max(1, int(round(size[1] / downsample))),
    )
    if not relations:
        return (
            torch.empty((0, frame_count, output_size[1], output_size[0]), dtype=torch.float16),
            torch.empty((0,), dtype=torch.long),
        )
    values = np.stack(
        [
            np.stack(
                [
                    np.asarray(mask.resize(output_size, Image.Resampling.BILINEAR), dtype=np.float32)
                    / 255.0
                    for mask in relation
                ],
                axis=0,
            )
            for relation in relations
        ],
        axis=0,
    )
    return torch.from_numpy(values).to(torch.float16), torch.tensor(relation_types, dtype=torch.long)


def _numpy_prompt_value(value: Any) -> np.ndarray:
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def _union_box_constraint(
    values: np.ndarray,
    valid: np.ndarray,
    *,
    margin_xy: tuple[float, float],
    values_are_boxes: bool,
) -> np.ndarray | None:
    """Return one normalized box enclosing every valid point/box."""

    values = np.asarray(values, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    expected_width = 4 if values_are_boxes else 2
    if values.shape != (*valid.shape, expected_width):
        raise ValueError(
            f"prompt constraint values/valid mismatch: {values.shape} versus {valid.shape}"
        )
    selected = values[valid]
    selected = selected[np.isfinite(selected).all(axis=-1)]
    if not len(selected):
        return None
    if values_are_boxes:
        selected = selected[(selected[:, 2:] > selected[:, :2]).all(axis=-1)]
        if not len(selected):
            return None
        lower = selected[:, :2].min(axis=0)
        upper = selected[:, 2:].max(axis=0)
    else:
        lower = selected.min(axis=0)
        upper = selected.max(axis=0)
    margin = np.asarray(margin_xy, dtype=np.float32)
    lower = np.clip(lower - margin, 0.0, 1.0)
    upper = np.clip(upper + margin, 0.0, 1.0)
    if np.any(upper <= lower):
        return None
    return np.concatenate((lower, upper)).astype(np.float32, copy=False)[None]


def _derive_visual_prompt_crop_constraints(
    sample: Dict[str, Any],
    *,
    spatial_mode: str,
    draw_trajectory: bool,
    frame_size: tuple[int, int],
    multiview: bool,
    bbox_line_width: int,
    point_radius: int,
    trajectory_line_width: int,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Build per-camera crop constraints from the prompts actually rendered.

    Trajectory is primary in the head slot. A simultaneously rendered spatial
    cue is secondary there, but remains primary in camera slots without a
    trajectory. With no trajectory, the selected bbox/point cue is primary.
    """

    slots = (
        multiview_slot_bounds(*frame_size)
        if multiview
        else ((0, 0, frame_size[0], frame_size[1]),)
    )
    spatial: dict[int, np.ndarray] = {}
    if spatial_mode == "bbox" and {
        "bbox_sequence", "bbox_valid_sequence"
    }.issubset(sample):
        boxes = _numpy_prompt_value(sample["bbox_sequence"])
        valid = _numpy_prompt_value(sample["bbox_valid_sequence"]).astype(bool)
        for slot_index, (x1, y1, x2, y2) in enumerate(slots):
            if slot_index >= boxes.shape[1]:
                break
            constraint = _union_box_constraint(
                boxes[:, slot_index],
                valid[:, slot_index],
                margin_xy=(
                    (bbox_line_width + 2.0) / (x2 - x1),
                    (bbox_line_width + 2.0) / (y2 - y1),
                ),
                values_are_boxes=True,
            )
            if constraint is not None:
                spatial[slot_index] = constraint
    elif spatial_mode == "point" and {
        "point_sequence", "point_valid_sequence"
    }.issubset(sample):
        points = _numpy_prompt_value(sample["point_sequence"])
        valid = _numpy_prompt_value(sample["point_valid_sequence"]).astype(bool)
        for slot_index, (x1, y1, x2, y2) in enumerate(slots):
            if slot_index >= points.shape[1]:
                break
            constraint = _union_box_constraint(
                points[:, slot_index],
                valid[:, slot_index],
                margin_xy=(
                    (point_radius + 2.0) / (x2 - x1),
                    (point_radius + 2.0) / (y2 - y1),
                ),
                values_are_boxes=False,
            )
            if constraint is not None:
                spatial[slot_index] = constraint

    trajectory: dict[int, np.ndarray] = {}
    if draw_trajectory and {"traj_2d_sequence", "traj_valid_sequence"}.issubset(sample):
        points = _numpy_prompt_value(sample["traj_2d_sequence"])
        valid = _numpy_prompt_value(sample["traj_valid_sequence"]).astype(bool)
        x1, y1, x2, y2 = slots[0]
        constraint = _union_box_constraint(
            points,
            valid,
            margin_xy=(
                max(6.0, trajectory_line_width + 2.0) / (x2 - x1),
                max(6.0, trajectory_line_width + 2.0) / (y2 - y1),
            ),
            values_are_boxes=False,
        )
        if constraint is not None:
            trajectory[0] = constraint

    primary = dict(trajectory)
    secondary: dict[int, np.ndarray] = {}
    for slot_index, constraint in spatial.items():
        if slot_index in primary:
            secondary[slot_index] = constraint
        else:
            primary[slot_index] = constraint
    return primary, secondary


def _boxes_visible_after_transform(
    boxes: np.ndarray,
    *,
    slot_width: int,
    slot_height: int,
    left: int,
    top: int,
    crop_width: int,
    crop_height: int,
    angle: float,
) -> bool:
    """Whether normalized slot-local boxes survive crop, resize and rotation."""

    scale = np.asarray(
        [slot_width, slot_height, slot_width, slot_height], dtype=np.float64
    )
    pixels = np.asarray(boxes, dtype=np.float64) * scale
    if (
        pixels.ndim != 2
        or pixels.shape[1:] != (4,)
        or not len(pixels)
        or not np.isfinite(pixels).all()
        or (pixels[:, 2:] <= pixels[:, :2]).any()
        or (pixels < 0).any()
        or (pixels > scale).any()
    ):
        return False
    if (
        (pixels[:, 0] < left).any()
        or (pixels[:, 1] < top).any()
        or (pixels[:, 2] > left + crop_width).any()
        or (pixels[:, 3] > top + crop_height).any()
    ):
        return False

    x1 = (pixels[:, 0] - left) * slot_width / crop_width
    y1 = (pixels[:, 1] - top) * slot_height / crop_height
    x2 = (pixels[:, 2] - left) * slot_width / crop_width
    y2 = (pixels[:, 3] - top) * slot_height / crop_height
    corners = np.stack(
        (
            np.column_stack((x1, y1)),
            np.column_stack((x2, y1)),
            np.column_stack((x2, y2)),
            np.column_stack((x1, y2)),
        ),
        axis=1,
    )
    radians = np.deg2rad(float(angle))
    cosine, sine = np.cos(radians), np.sin(radians)
    center_x, center_y = slot_width / 2.0, slot_height / 2.0
    dx, dy = corners[..., 0] - center_x, corners[..., 1] - center_y
    # PIL positive angles rotate counter-clockwise in image coordinates.
    transformed_x = center_x + cosine * dx + sine * dy
    transformed_y = center_y - sine * dx + cosine * dy
    epsilon = 1e-6
    return bool(
        (transformed_x >= -epsilon).all()
        and (transformed_x <= slot_width + epsilon).all()
        and (transformed_y >= -epsilon).all()
        and (transformed_y <= slot_height + epsilon).all()
    )


def _sample_preserving_transform(
    slot_width: int,
    slot_height: int,
    crop_ratio: float,
    rotation_degrees: float,
    boxes: np.ndarray,
    secondary_boxes: np.ndarray | None = None,
) -> tuple[int, int, int, int, float]:
    """Keep primary boxes, preferring to keep secondary boxes when feasible."""

    boxes = np.asarray(boxes, dtype=np.float64)
    identity = (0, 0, slot_width, slot_height, 0.0)
    if boxes.ndim != 2 or boxes.shape[1:] != (4,) or not len(boxes):
        return identity
    if (
        not np.isfinite(boxes).all()
        or (boxes[:, 2:] <= boxes[:, :2]).any()
        or (boxes < 0).any()
        or (boxes > 1).any()
    ):
        return identity

    crop_width = max(1, min(slot_width, int(round(slot_width * crop_ratio))))
    crop_height = max(1, min(slot_height, int(round(slot_height * crop_ratio))))
    scale = np.asarray(
        [slot_width, slot_height, slot_width, slot_height], dtype=np.float64
    )

    candidates = [boxes]
    if secondary_boxes is not None:
        secondary = np.asarray(secondary_boxes, dtype=np.float64)
        if (
            secondary.ndim == 2
            and secondary.shape[1:] == (4,)
            and len(secondary)
            and np.isfinite(secondary).all()
            and not (secondary[:, 2:] <= secondary[:, :2]).any()
            and not (secondary < 0).any()
            and not (secondary > 1).any()
        ):
            candidates.insert(0, np.concatenate((boxes, secondary), axis=0))

    for required in candidates:
        pixels = required * scale
        left_low = max(0, int(np.ceil(float(pixels[:, 2].max()) - crop_width)))
        left_high = min(slot_width - crop_width, int(np.floor(float(pixels[:, 0].min()))))
        top_low = max(0, int(np.ceil(float(pixels[:, 3].max()) - crop_height)))
        top_high = min(slot_height - crop_height, int(np.floor(float(pixels[:, 1].min()))))
        if left_low > left_high or top_low > top_high:
            continue

        # Crop and angle are sampled jointly because a legal crop may place a
        # box too close to an edge for the sampled rotation. Angle zero is
        # always safe for a crop admitted by the ranges above.
        fallback = None
        for _ in range(16):
            left = random.randint(left_low, left_high)
            top = random.randint(top_low, top_high)
            angle = random.uniform(-rotation_degrees, rotation_degrees)
            fallback = (left, top, crop_width, crop_height, 0.0)
            if _boxes_visible_after_transform(
                required,
                slot_width=slot_width,
                slot_height=slot_height,
                left=left,
                top=top,
                crop_width=crop_width,
                crop_height=crop_height,
                angle=angle,
            ):
                return left, top, crop_width, crop_height, angle
        if fallback is not None:
            return fallback
    return identity


def _augment_multiview_slots(
    frames: list[Image.Image],
    *,
    probability: float,
    crop_ratio: float,
    rotation_degrees: float,
    multiview: bool = True,
    spatial_masks: list[Image.Image] | None = None,
    preserve_boxes_by_slot: dict[int, np.ndarray] | None = None,
    secondary_preserve_boxes_by_slot: dict[int, np.ndarray] | None = None,
) -> list[Image.Image]:
    """Crop/rotate each camera slot consistently over the clip and masks.

    Optional spatial_masks are updated in place with exactly the same sampled
    geometry; adding masks consumes no additional randomness. Optional
    preserve_boxes_by_slot contains normalized slot-local primary boxes spanning
    the whole clip. secondary_preserve_boxes_by_slot is retained when jointly
    feasible, but never at the expense of a valid primary-only 85% crop. An
    empty or invalid primary array disables geometry for that slot.
    """

    if not frames or random.random() >= probability:
        return frames

    width, height = frames[0].size
    slots = multiview_slot_bounds(width, height) if multiview else ((0, 0, width, height),)
    params = []
    preserve_boxes_by_slot = preserve_boxes_by_slot or {}
    secondary_preserve_boxes_by_slot = secondary_preserve_boxes_by_slot or {}
    if any(
        index < 0 or index >= len(slots)
        for index in (*preserve_boxes_by_slot, *secondary_preserve_boxes_by_slot)
    ):
        raise ValueError("preserve_boxes_by_slot contains an invalid camera-slot index")
    for slot_index, (x1, y1, x2, y2) in enumerate(slots):
        slot_width, slot_height = x2 - x1, y2 - y1
        required_boxes = preserve_boxes_by_slot.get(slot_index)
        if required_boxes is not None:
            params.append(
                _sample_preserving_transform(
                    slot_width,
                    slot_height,
                    crop_ratio,
                    rotation_degrees,
                    required_boxes,
                    secondary_preserve_boxes_by_slot.get(slot_index),
                )
            )
            continue
        crop_width = max(1, min(slot_width, int(round(slot_width * crop_ratio))))
        crop_height = max(1, min(slot_height, int(round(slot_height * crop_ratio))))
        left = random.randint(0, slot_width - crop_width)
        top = random.randint(0, slot_height - crop_height)
        angle = random.uniform(-rotation_degrees, rotation_degrees)
        params.append((left, top, crop_width, crop_height, angle))

    def transform(source, *, is_mask=False):
        frame = source.convert("L" if is_mask else "RGB")
        result = frame.copy()
        for slot, (left, top, crop_width, crop_height, angle) in zip(slots, params):
            x1, y1, x2, y2 = slot
            slot_width, slot_height = x2 - x1, y2 - y1
            view = frame.crop((x1, y1, x2, y2))
            view = view.crop((left, top, left + crop_width, top + crop_height))
            view = view.resize((slot_width, slot_height), resample=Image.Resampling.BILINEAR)
            view = view.rotate(
                angle,
                resample=Image.Resampling.BILINEAR,
                fillcolor=0 if is_mask else (0, 0, 0),
            )
            result.paste(view, (x1, y1))
        return result

    if spatial_masks is not None:
        spatial_masks[:] = [transform(mask, is_mask=True) for mask in spatial_masks]
    return [transform(source) for source in frames]


def input_frame_cues(sample: Dict[str, Any]) -> Tuple[bool, bool]:
    """(has_bbox, has_traj) cues actually drawn on the input frame of a rendered sample."""

    def first(key: str) -> bool:
        value = sample[key]
        value = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
        return bool(value[0].any())

    return (sample.get("visual_prompt_spatial") == "bbox" and first("bbox_valid_sequence"),
            bool(sample.get("visual_prompt_traj")) and first("traj_valid_sequence"))


def reapply_guidance_text(
    sample: Dict[str, Any], config: VisualPromptConfig, cues: Tuple[bool, bool], rendered_prompt: str,
) -> None:
    """Redo the guidance step when a loader replaced the prompt after rendering.

    ``rendered_prompt`` is the prompt right after ``render_visual_prompts``; if the loader left
    it untouched the guidance is already in place and nothing happens.
    """
    if not config.append_guidance_text or sample["prompt"] == rendered_prompt:
        return
    sample["prompt"], _ = apply_visual_prompt_guidance(
        sample["prompt"], has_bbox=cues[0], has_traj=cues[1],
        replace_probability=config.guidance_replace_probability,
    )


class MissingInputVisualPrompt(ValueError):
    """The dataset should skip this window: it cannot provide an input cue."""


# Prompt augmentation (keypoints, noise, TCP offset, box jitter, horizon) applies to the
# input frame only. Every reader queues, under this key, the prompts of the predicted
# frames: unjittered boxes and the dense ground-truth path of the action chunk.
CLEAN_FUTURE_FIELDS_KEY = "clean_future_fields"
CLEAN_FUTURE_TRAJ_KEYS = (
    "traj_2d_sequence",
    "traj_canvas_sequence",
    "traj_valid_sequence",
    "traj_render_valid_sequence",
)
CLEAN_FUTURE_BBOX_KEYS = (
    "bbox_sequence",
    "bbox_canvas_sequence",
    "point_sequence",
    "point_canvas_sequence",
)


def attach_clean_future_fields(sample: Dict[str, Any], fields: Dict[str, Any], keys: Sequence[str]) -> None:
    """Queue clean predicted-frame prompts for ``render_visual_prompts``."""

    sample.setdefault(CLEAN_FUTURE_FIELDS_KEY, {}).update(
        {key: fields[key] for key in keys if key in fields}
    )


def apply_clean_future_fields(sample: Dict[str, Any]) -> None:
    """Replace frames 1.. of each prompt sequence by its queued clean counterpart.

    Frame 0 keeps the augmented prompt. Temporal padding slots repeat the last
    real frame, as ``pad_spatial_condition_sequences`` does.
    """
    clean = sample.pop(CLEAN_FUTURE_FIELDS_KEY, None) or {}
    mask = sample.get("video_mask")
    for key, value in clean.items():
        if key not in sample:
            continue
        current = torch.as_tensor(sample[key])
        replacement = torch.as_tensor(value, dtype=current.dtype)
        if replacement.shape != current.shape:
            raise ValueError(
                f"clean future field {key} has shape {tuple(replacement.shape)}, "
                f"expected {tuple(current.shape)}"
            )
        output = current.clone()
        output[1:] = replacement[1:]
        if mask is not None:
            real = torch.as_tensor(mask, dtype=torch.bool).flatten()
            if len(real) == len(output) and real.any() and not real.all():
                last_real = int(torch.nonzero(real).flatten()[-1])
                if last_real > 0:
                    output[~real] = output[last_real].clone()
        sample[key] = output


def render_visual_prompts(
    sample: Dict[str, Any], config: VisualPromptConfig, *, multiview: bool = True,
) -> Dict[str, Any]:
    """Paint one mutually-exclusive spatial prompt and an independent trajectory prompt."""

    explicit_primary_constraints = sample.pop("_post_aug_preserve_boxes_by_slot", None)
    explicit_secondary_constraints = sample.pop(
        "_post_aug_secondary_preserve_boxes_by_slot", None
    )
    apply_clean_future_fields(sample)
    if not config.enabled or not sample.get("video"):
        sample["visual_prompt_spatial"] = "none"
        sample["visual_prompt_traj"] = False
        return sample

    def _numpy(key: str) -> np.ndarray:
        value = sample[key]
        return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)

    bbox_valid = _numpy("bbox_valid_sequence").astype(bool)
    point_valid = _numpy("point_valid_sequence").astype(bool)
    traj_valid = _numpy("traj_valid_sequence").astype(bool)
    # Visibility controls cue availability; temporal validity preserves segments
    # whose endpoints leave the front view. The renderer clips at its boundary.
    traj_render_valid = (_numpy("traj_render_valid_sequence").astype(bool)
                         if "traj_render_valid_sequence" in sample else traj_valid)
    modes = ("none", "bbox", "point")
    weights = list(config.spatial_weights)
    if not bbox_valid.any():
        weights[1] = 0.0
    if not point_valid.any():
        weights[2] = 0.0
    if sum(weights) == 0:
        # An explicitly requested cue may be unavailable in this sample.
        # Fall back to no spatial cue (trajectory is sampled independently).
        weights[0] = 1.0
    if config.bbox_trajectory_joint_probability is not None:
        joint = random.random() < config.bbox_trajectory_joint_probability
        spatial_mode = "bbox" if joint and bool(bbox_valid.any()) else "none"
        draw_trajectory = joint and bool(traj_valid.any())
    else:
        spatial_mode = random.choices(modes, weights=weights, k=1)[0]
        draw_trajectory = bool(traj_valid.any()) and random.random() < config.trajectory_probability

    has_input_prompt = (
        (spatial_mode == "bbox" and bool(bbox_valid[0].any()))
        or (spatial_mode == "point" and bool(point_valid[0].any()))
        or (draw_trajectory and bool(traj_valid[0].any()))
    )
    if config.require_input_prompt and not has_input_prompt:
        # Repair cue dropout using only enabled annotations available in the
        # input frame. Truly unavailable windows are skipped by the dataset.
        choices, cue_weights = [], []
        for name, valid, weight in (("bbox", bbox_valid, config.spatial_weights[1]),
                                    ("point", point_valid, config.spatial_weights[2]),
                                    ("traj", traj_valid, config.trajectory_probability)):
            if weight > 0 and bool(valid[0].any()):
                choices.append(name)
                cue_weights.append(weight)
        if not choices:
            raise MissingInputVisualPrompt("No enabled visual prompt is available in the input frame")
        selected = random.choices(choices, weights=cue_weights, k=1)[0]
        if selected == "traj":
            draw_trajectory = True
        else:
            spatial_mode = selected

    bbox = _numpy("bbox_canvas_sequence")
    point = _numpy("point_canvas_sequence")
    trajectory = _numpy("traj_canvas_sequence")
    def draw_frame_prompt(frame, time_index):
        if config.input_frame_only and time_index > 0:
            return frame
        if spatial_mode == "bbox" and time_index < len(bbox):
            draw_bbox_visual_prompt(
                frame,
                bbox[time_index],
                bbox_valid[time_index],
                colors=config.bbox_colors,
                width=config.bbox_line_width,
            )
        elif spatial_mode == "point" and time_index < len(point):
            draw_point_visual_prompt(
                frame,
                point[time_index],
                point_valid[time_index],
                colors=config.point_colors,
                radius=config.point_radius,
            )
        if draw_trajectory and time_index < len(trajectory):
            draw_trajectory_visual_prompt(
                frame,
                trajectory[time_index],
                traj_render_valid[time_index],
                colors=config.trajectory_colors,
                width=config.line_width,
                multiview=multiview,
            )
        return frame

    rendered = [draw_frame_prompt(source.convert("RGB").copy(), time_index)
                for time_index, source in enumerate(sample["video"])]
    preserve_boxes_by_slot, secondary_preserve_boxes_by_slot = (
        _derive_visual_prompt_crop_constraints(
            sample,
            spatial_mode=spatial_mode,
            draw_trajectory=draw_trajectory,
            frame_size=rendered[0].size,
            multiview=multiview,
            bbox_line_width=config.bbox_line_width,
            point_radius=config.point_radius,
            trajectory_line_width=config.line_width,
        )
    )
    if explicit_primary_constraints:
        preserve_boxes_by_slot.update(explicit_primary_constraints)
    if explicit_secondary_constraints:
        secondary_preserve_boxes_by_slot.update(explicit_secondary_constraints)

    # Scratch canvas verifies that crop/rotation left an input-frame cue visible.
    visibility_canvas = None
    if config.require_input_prompt:
        visibility_canvas = draw_frame_prompt(Image.new("RGB", rendered[0].size, "black"), 0)
        rendered.append(visibility_canvas)
    correspondence_relations: list[list[Image.Image]] = []
    correspondence_types: list[int] = []
    correspondence_labels: list[str] = []
    if config.emit_correspondence_masks:
        (
            correspondence_relations,
            correspondence_types,
            correspondence_labels,
        ) = _build_correspondence_masks(
            sample,
            spatial_mode=spatial_mode,
            draw_trajectory=draw_trajectory,
            size=rendered[0].size,
            config=config,
        )
    spatial_masks = [
        mask for relation in correspondence_relations for mask in relation
    ]
    rendered_count = len(rendered)
    rendered = _augment_multiview_slots(
        rendered + list(sample.get("history_video", [])),
        probability=config.post_aug_probability,
        crop_ratio=config.post_aug_crop_ratio,
        rotation_degrees=config.post_aug_rotation_degrees,
        multiview=multiview,
        spatial_masks=spatial_masks,
        preserve_boxes_by_slot=preserve_boxes_by_slot,
        secondary_preserve_boxes_by_slot=(
            secondary_preserve_boxes_by_slot if spatial_mode == "bbox" else None
        ),
    )
    if "history_video" in sample:
        sample["history_video"] = rendered[rendered_count:]
    rendered = rendered[:rendered_count]
    if config.require_input_prompt:
        visibility_canvas = rendered.pop()
        if not np.asarray(visibility_canvas).any():
            raise MissingInputVisualPrompt("No visual prompt remains visible after input augmentation")
    sample["video"] = rendered
    sample["first_frame_image"] = [rendered[0]]
    sample["visual_prompt_spatial"] = spatial_mode
    sample["visual_prompt_traj"] = draw_trajectory
    if config.append_guidance_text and "prompt" in sample:
        # Only input-frame cues count; future-frame annotations alone do not.
        sample["prompt"], _ = apply_visual_prompt_guidance(
            sample["prompt"],
            has_bbox=spatial_mode == "bbox" and bool(bbox_valid[0].any()),
            has_traj=draw_trajectory and bool(traj_valid[0].any()),
            replace_probability=config.guidance_replace_probability,
        )
    if config.emit_correspondence_masks:
        frame_count = len(sample["video"])
        if correspondence_relations:
            iterator = iter(spatial_masks)
            correspondence_relations = [
                [next(iterator) for _ in range(frame_count)]
                for _ in correspondence_relations
            ]
        masks, types = _pack_correspondence_masks(
            correspondence_relations,
            correspondence_types,
            frame_count=frame_count,
            size=rendered[0].size,
            downsample=config.correspondence_mask_downsample,
        )
        sample["correspondence_masks"] = masks
        sample["correspondence_types"] = types
        sample["correspondence_labels"] = tuple(correspondence_labels)
    return sample
