"""Dual-backend loss functions: Ranking + BCE, Focal Loss, and Recursive Consistency Loss.

MLX and PyTorch implementations are kept mathematically identical so both backends
converge comparably and avoid importing the unused framework at module import time.
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# MLX Losses
# ---------------------------------------------------------------------------


def bce_with_logits_mlx(logits: Any, targets: Any) -> Any:
    """Numerically stable binary cross-entropy with logits in MLX."""
    import mlx.nn as nn

    return nn.softplus(logits) - logits * targets


def span_ranking_bce_loss_mlx(
    logits: Any,
    labels: Any,
    *,
    margin: float = 0.5,
    ranking_weight: float = 0.5,
    bce_weight: float = 1.0,
) -> tuple[Any, Any, Any]:
    """Combined BCE + Pairwise Margin Ranking Loss for a single sample `(N,)` in MLX."""
    import mlx.core as mx

    bce = mx.mean(bce_with_logits_mlx(logits, labels))

    # Pairwise margin ranking: for every (pos, neg) pair enforce logit_pos - logit_neg >= margin
    pos_mask = labels > 0.5
    neg_mask = labels <= 0.5
    pair_mask = (pos_mask[:, None] & neg_mask[None, :]).astype(mx.float32)
    pair_count = mx.sum(pair_mask)
    diff = logits[:, None] - logits[None, :]
    pair_losses = mx.maximum(margin - diff, 0.0) * pair_mask
    ranking = mx.where(pair_count > 0.0, mx.sum(pair_losses) / mx.maximum(pair_count, 1.0), 0.0)

    total = bce_weight * bce + ranking_weight * ranking
    return total, bce, ranking


def guard_focal_loss_mlx(
    logits: Any,
    targets: Any,
    *,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> Any:
    """Binary Focal Loss with logits for `(B, 2)` guard outputs in MLX."""
    import mlx.core as mx

    bce = bce_with_logits_mlx(logits, targets)
    probs = mx.sigmoid(logits)
    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    focal_weight = alpha_t * mx.power(mx.maximum(1.0 - p_t, 1e-6), gamma)
    return mx.mean(focal_weight * bce)


def recursive_consistency_loss_mlx(level_vecs: list[Any], eps: float = 1e-8) -> Any:
    """Stop-gradient hierarchical cosine consistency loss across adjacent levels in MLX.

    Computes ``mean(1 - cos(vec_lv, stop_gradient(vec_{lv+1})))`` to preserve multi-scale
    alignment without representation collapse.
    """
    import mlx.core as mx

    if len(level_vecs) < 2:
        return mx.array(0.0, dtype=mx.float32)

    losses: list[Any] = []
    for lower, upper in zip(level_vecs[:-1], level_vecs[1:], strict=True):
        target = mx.stop_gradient(upper)
        l_norm = mx.sqrt(mx.sum(lower * lower, axis=-1) + eps)
        u_norm = mx.sqrt(mx.sum(target * target, axis=-1) + eps)
        cos = mx.sum(lower * target, axis=-1) / (l_norm * u_norm + eps)
        losses.append(mx.mean(1.0 - cos))
    return sum(losses) / float(len(losses))


# ---------------------------------------------------------------------------
# PyTorch Losses
# ---------------------------------------------------------------------------


def bce_with_logits_torch(logits: Any, targets: Any) -> Any:
    """Numerically stable binary cross-entropy with logits in PyTorch."""
    import torch.nn.functional as F

    return F.softplus(logits) - logits * targets


def span_ranking_bce_loss_torch(
    logits: Any,
    labels: Any,
    *,
    margin: float = 0.5,
    ranking_weight: float = 0.5,
    bce_weight: float = 1.0,
) -> tuple[Any, Any, Any]:
    """Combined BCE + Pairwise Margin Ranking Loss for a single sample `(N,)` in PyTorch."""
    import torch

    bce = bce_with_logits_torch(logits, labels).mean()

    pos_mask = labels > 0.5
    neg_mask = labels <= 0.5
    pair_mask = (pos_mask.unsqueeze(1) & neg_mask.unsqueeze(0)).float()
    pair_count = pair_mask.sum()
    diff = logits.unsqueeze(1) - logits.unsqueeze(0)
    pair_losses = torch.clamp(margin - diff, min=0.0) * pair_mask
    if pair_count.item() > 0.0:
        ranking = pair_losses.sum() / pair_count
    else:
        ranking = torch.zeros((), dtype=logits.dtype, device=logits.device)

    total = bce_weight * bce + ranking_weight * ranking
    return total, bce, ranking


def guard_focal_loss_torch(
    logits: Any,
    targets: Any,
    *,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> Any:
    """Binary Focal Loss with logits for `(B, 2)` guard outputs in PyTorch."""
    import torch

    bce = bce_with_logits_torch(logits, targets)
    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    focal_weight = alpha_t * torch.pow(torch.clamp(1.0 - p_t, min=1e-6), gamma)
    return (focal_weight * bce).mean()


def recursive_consistency_loss_torch(level_vecs: list[Any], eps: float = 1e-8) -> Any:
    """Stop-gradient hierarchical cosine consistency loss across adjacent levels in PyTorch."""
    import torch

    if len(level_vecs) < 2:
        ref = level_vecs[0] if level_vecs else None
        device = ref.device if ref is not None else torch.device("cpu")
        return torch.zeros((), dtype=torch.float32, device=device)

    losses: list[Any] = []
    for lower, upper in zip(level_vecs[:-1], level_vecs[1:], strict=True):
        target = upper.detach()
        l_norm = torch.sqrt((lower * lower).sum(dim=-1) + eps)
        u_norm = torch.sqrt((target * target).sum(dim=-1) + eps)
        cos = (lower * target).sum(dim=-1) / (l_norm * u_norm + eps)
        losses.append((1.0 - cos).mean())
    return torch.stack(losses).mean()
