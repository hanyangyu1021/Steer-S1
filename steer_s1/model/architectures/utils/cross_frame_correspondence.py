"""Cross-frame region correspondence (CFRC) attention utilities."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def build_cross_frame_correspondence_target(
    masks: Tensor,
    relation_types: Tensor,
    *,
    grid_frames: int,
    grid_height: int,
    grid_width: int,
    bbox_strength: float,
    point_strength: float,
) -> Tensor | None:
    """Build ``future video Q -> first-frame video K`` alignment targets.

    ``masks`` is ``[B,R,T,H,W]`` and ``relation_types`` is ``[B,R]`` with
    0=bbox, 1=point trajectory and -1=padding. Future RGB frames are max-pooled
    into the causal latent-frame groups so a moving region is not averaged away.
    """

    if bbox_strength == 0.0 and point_strength == 0.0:
        return None
    if masks.ndim != 5 or relation_types.shape != masks.shape[:2]:
        raise ValueError(
            "correspondence masks/types must have shapes [B,R,T,H,W] and [B,R]"
        )
    if grid_frames <= 1:
        return None
    if min(grid_height, grid_width) <= 0:
        raise ValueError("correspondence target grid dimensions must be positive")

    batch, relations, time_steps = masks.shape[:3]
    if relations == 0 or time_steps == 0:
        return None
    resized = F.interpolate(
        masks.flatten(0, 1).unsqueeze(1).float(),
        size=(time_steps, grid_height, grid_width),
        mode="trilinear",
        align_corners=False,
    ).reshape(batch, relations, time_steps, grid_height, grid_width)
    source = resized[:, :, 0].flatten(-2)

    future = resized[:, :, 1:]
    if future.shape[2] == 0:
        return None
    future = F.adaptive_max_pool3d(
        future.flatten(0, 1).unsqueeze(1),
        output_size=(grid_frames - 1, grid_height, grid_width),
    ).reshape(batch, relations, grid_frames - 1, grid_height * grid_width)

    strengths = torch.zeros_like(relation_types, dtype=resized.dtype)
    strengths = torch.where(
        relation_types == 0, torch.as_tensor(bbox_strength, device=masks.device), strengths
    )
    strengths = torch.where(
        relation_types == 1, torch.as_tensor(point_strength, device=masks.device), strengths
    )
    target = torch.einsum("brfp,brq,br->bfpq", future, source, strengths)
    return target.to(dtype=masks.dtype)


def compute_correspondence_alignment_loss(
    q: Tensor,
    k: Tensor,
    attn_mask: Tensor | None,
    correspondence_target: Tensor,
    *,
    num_heads: int,
    video_tokens_per_frame: int,
    prefix_kv_len: int = 0,
    eps: float = 1e-6,
) -> Tensor:
    """Train raw Q/K attention to match CFRC without changing the forward path.

    The loss is a weighted spatial KL over future-video queries and first-frame
    video keys. Attention is normalized over first-frame keys only: CFRC teaches
    *where* to look in the input frame without forcing every head to allocate all
    of its mass to video rather than action/text keys. Heads are averaged before
    the KL so individual heads remain free to specialize.
    """

    if q.ndim != 3 or k.ndim != 3 or q.shape[0] != k.shape[0]:
        raise ValueError("q and k must be [B,S,H*D] tensors with matching batches")
    if q.shape[-1] % num_heads or k.shape[-1] != q.shape[-1]:
        raise ValueError("q/k hidden width must be equal and divisible by num_heads")
    if correspondence_target.ndim != 4:
        raise ValueError("correspondence_target must have shape [B,F-1,P,P]")

    batch, future_frames, query_tokens, source_tokens = correspondence_target.shape
    if batch != q.shape[0] or query_tokens != video_tokens_per_frame:
        raise ValueError("CFRC target batch/query shape does not match q")
    if source_tokens != video_tokens_per_frame:
        raise ValueError("CFRC target source shape does not match video tokens per frame")

    query_start = video_tokens_per_frame
    query_end = query_start + future_frames * video_tokens_per_frame
    source_start = int(prefix_kv_len)
    source_end = source_start + video_tokens_per_frame
    if query_end > q.shape[1] or source_end > k.shape[1]:
        raise ValueError("CFRC target describes tokens outside q/k")

    head_dim = q.shape[-1] // num_heads
    future_q = q[:, query_start:query_end].reshape(
        batch, future_frames, video_tokens_per_frame, num_heads, head_dim
    )
    future_q = future_q.permute(0, 3, 1, 2, 4)
    source_k = k[:, source_start:source_end].reshape(
        batch, video_tokens_per_frame, num_heads, head_dim
    )
    source_k = source_k.permute(0, 2, 1, 3)
    logits = torch.einsum("bhfqd,bhkd->bhfqk", future_q, source_k)
    logits = logits.float() / math.sqrt(head_dim)

    if attn_mask is not None:
        query_mask = attn_mask[..., query_start:query_end, source_start:source_end]
        if query_mask.ndim == 2:
            query_mask = query_mask.reshape(
                1, 1, future_frames, video_tokens_per_frame, video_tokens_per_frame
            )
        elif query_mask.ndim == 3:
            query_mask = query_mask.reshape(
                batch, 1, future_frames, video_tokens_per_frame, video_tokens_per_frame
            )
        elif query_mask.ndim == 4:
            query_mask = query_mask.reshape(
                batch,
                query_mask.shape[1],
                future_frames,
                video_tokens_per_frame,
                video_tokens_per_frame,
            )
        else:
            raise ValueError("attn_mask must be rank 2, 3 or 4")
        if query_mask.dtype == torch.bool:
            logits = logits.masked_fill(~query_mask, float("-inf"))
        else:
            logits = logits + query_mask.float()

    student = torch.softmax(logits, dim=-1).mean(dim=1)
    target = correspondence_target.float().clamp_min(0.0)
    row_mass = target.sum(dim=-1)
    valid = row_mass > eps
    if not bool(valid.any()):
        return q.sum() * 0.0
    target = target / row_mass.clamp_min(eps).unsqueeze(-1)
    # Rows near the centre of the soft future mask carry more weight than its
    # interpolation fringe; each sample is normalized independently.
    row_weight = row_mass / row_mass.amax(dim=(-2, -1), keepdim=True).clamp_min(eps)
    target_log = target.clamp_min(eps).log()
    student_log = student.clamp_min(eps).log()
    row_kl = (target * (target_log - student_log)).sum(dim=-1)
    weights = row_weight * valid
    return (row_kl * weights).sum() / weights.sum().clamp_min(eps)


__all__ = [
    "build_cross_frame_correspondence_target",
    "compute_correspondence_alignment_loss",
]
