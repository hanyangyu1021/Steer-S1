"""Render head-camera or full-T-shape guidance with the training prompt style."""

import numpy as np

from steer_s1.dataloader.utils.visual_prompt import (
    VisualPromptConfig,
    _pack_correspondence_masks,
    _rasterize_point_relation,
    draw_bbox_visual_prompt,
    draw_trajectory_visual_prompt,
    rasterize_bbox_mask,
)


def render_guidance(
    canvas,
    guidance,
    *,
    source_size,
    multiview,
    config=None,
    correspondence_frames=None,
):
    """Paint after composition, using the explicitly declared coordinate frame.

    Legacy requests default to raw head-image coordinates. T-shape requests
    use full-canvas coordinates directly, as training does. In either case
    only the head slot is annotated. Single-view retains center-crop geometry.
    """
    if not isinstance(guidance, dict) or guidance.get("camera") != "head_camera":
        raise ValueError("visual_prompt.camera must be 'head_camera'")
    prompt_mode = guidance.get("prompt_mode", "bbox_traj")
    if prompt_mode not in {"bbox_traj", "bbox_only", "traj_only"}:
        raise ValueError("visual_prompt.prompt_mode must be bbox_traj, bbox_only, or traj_only")
    coordinate_frame = guidance.get("coordinate_frame", "head_camera")
    if coordinate_frame not in {"head_camera", "vlm_tshape"}:
        raise ValueError("visual_prompt.coordinate_frame must be head_camera or vlm_tshape")
    full_canvas = coordinate_frame == "vlm_tshape"
    if full_canvas and not multiview:
        raise ValueError("vlm_tshape coordinates require a multiview T-shape canvas")
    style = config or VisualPromptConfig()
    target_bboxes = guidance.get("target_bboxes")
    if not isinstance(target_bboxes, list):
        raise ValueError("target_bboxes must be a list")
    if prompt_mode == "traj_only":
        if target_bboxes:
            raise ValueError("traj_only requires target_bboxes to be empty")
    elif not 1 <= len(target_bboxes) <= 5:
        raise ValueError("target_bboxes must contain 1–5 boxes")
    parsed_boxes = []
    for index, box in enumerate(target_bboxes):
        if box is None:
            parsed_boxes.append(None)
            continue
        box = _coordinates(box, f"target_bboxes[{index}]", (4,))
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError(
                f"target_bboxes[{index}] corners must be ordered with positive area"
            )
        if full_canvas and box[3] > np.float32(2 / 3):
            raise ValueError("T-shape bbox must be in the head panel (y <= 2/3)")
        parsed_boxes.append(box)
    paths = guidance.get("coarse_trajectories")
    if not isinstance(paths, dict) or set(paths) != {"left", "right"}:
        raise ValueError("coarse_trajectories must contain left and right")
    if prompt_mode == "bbox_only" and any(path is not None for path in paths.values()):
        raise ValueError("bbox_only requires both arm trajectories to be null")

    width, height = canvas.size
    slot_height = int(round(height * 2 / 3)) if multiview else height
    slot = canvas.copy() if full_canvas else canvas.crop((0, 0, width, slot_height))

    def transform(points):
        result = np.array(points, dtype=np.float32, copy=True)
        if not multiview:
            source_w, source_h = source_size
            scale = max(width / source_w, height / source_h)
            resized_w, resized_h = int(source_w * scale), int(source_h * scale)
            offset = ((resized_w - width) // 2, (resized_h - height) // 2)
            result = (result * (resized_w, resized_h) - offset) / (width, height)
        return result

    boxes = np.zeros((3, len(parsed_boxes), 4), dtype=np.float32)
    box_valid = np.zeros((3, len(parsed_boxes)), dtype=bool)
    for index, box in enumerate(parsed_boxes):
        if box is None:
            continue
        box = transform(box.reshape(2, 2)).reshape(4)
        visible = box[2] > 0 and box[3] > 0 and box[0] < 1 and box[1] < 1
        boxes[0, index] = np.clip(box, 0, 1)
        box_valid[0, index] = visible
    draw_bbox_visual_prompt(slot, boxes, box_valid, colors=style.bbox_colors, width=style.bbox_line_width)

    trajectory = np.zeros((2, 12, 2), dtype=np.float32)
    valid = np.zeros((2, 12), dtype=bool)
    active = False
    for index, arm in enumerate(("left", "right")):
        if paths[arm] is None:
            continue
        points = _coordinates(
            paths[arm], f"coarse_trajectories.{arm}", allow_outside=True
        )
        if points.ndim != 2 or points.shape[1] != 2 or not 2 <= len(points) <= 12:
            raise ValueError(f"coarse_trajectories.{arm} must contain 2–12 [x,y] points")
        if full_canvas:
            endpoints = points[[0, -1]]
            if (endpoints < 0).any() or (endpoints[:, 0] > 1).any() or (endpoints[:, 1] > np.float32(2 / 3)).any():
                raise ValueError("T-shape trajectory endpoints must be in the head panel")
        active = True
        points = transform(points)
        trajectory[index, :len(points)] = points
        valid[index, :len(points)] = True
    if not active and prompt_mode != "bbox_only":
        raise ValueError("visual_prompt requires at least one active arm trajectory")
    draw_trajectory_visual_prompt(
        slot, trajectory, valid, colors=style.trajectory_colors, width=style.line_width,
        multiview=full_canvas,
    )
    result = canvas.copy()
    result.paste(slot.crop((0, 0, width, slot_height)), (0, 0))
    correspondence = {}
    if style.emit_correspondence_masks and correspondence_frames is not None:
        relations, relation_types = [], []
        canvas_boxes = boxes.copy()
        canvas_trajectory = trajectory.copy()
        if multiview and not full_canvas:
            slot_fraction = slot_height / height
            canvas_boxes[..., (1, 3)] *= slot_fraction
            canvas_trajectory[..., 1] *= slot_fraction

        for box_index in np.flatnonzero(box_valid[0]):
            selected = np.zeros_like(box_valid)
            selected[0, box_index] = True
            mask = rasterize_bbox_mask(canvas_boxes, selected, result.size)
            if style.correspondence_bbox_blur_radius > 0:
                from PIL import ImageFilter

                mask = mask.filter(
                    ImageFilter.GaussianBlur(style.correspondence_bbox_blur_radius)
                )
            relations.append([mask.copy() for _ in range(correspondence_frames)])
            relation_types.append(0)

        for arm_index in range(2):
            indices = np.flatnonzero(valid[arm_index])
            if not indices.size:
                continue
            points = canvas_trajectory[arm_index, indices]
            source_steps = np.linspace(0.0, 1.0, len(points))
            target_steps = np.linspace(0.0, 1.0, correspondence_frames)
            positions = np.zeros((correspondence_frames, 2, 2), dtype=np.float32)
            position_valid = np.zeros((correspondence_frames, 2), dtype=bool)
            positions[:, arm_index, 0] = np.interp(
                target_steps, source_steps, points[:, 0]
            )
            positions[:, arm_index, 1] = np.interp(
                target_steps, source_steps, points[:, 1]
            )
            position_valid[:, arm_index] = True
            relations.append(
                _rasterize_point_relation(
                    positions,
                    position_valid,
                    arm_index=arm_index,
                    size=result.size,
                    sigma_pixels=style.correspondence_point_sigma_pixels,
                )
            )
            relation_types.append(1)

        masks, types = _pack_correspondence_masks(
            relations,
            relation_types,
            frame_count=correspondence_frames,
            size=result.size,
            downsample=style.correspondence_mask_downsample,
        )
        correspondence = {
            "correspondence_masks": masks,
            "correspondence_types": types,
        }
    return result, correspondence


def _coordinates(value, name, shape=None, *, allow_outside=False):
    try:
        points = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if shape is not None and points.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if not np.isfinite(points).all():
        raise ValueError(f"{name} must contain finite coordinates")
    if not allow_outside and ((points < 0) | (points > 1)).any():
        raise ValueError(f"{name} must contain coordinates in [0,1]")
    return points
