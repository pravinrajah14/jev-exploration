"""Hard top-k weights and pre-deferral load balancing."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor


def proposed_expert_mask(
    expert_probs: Tensor, top_k: int, top_expert: Optional[Tensor] = None,
) -> Tensor:
    """Rank raw probabilities, always including the router's reported argmax.

    An explicit argmax prevents ties or finite-precision rounding in
    softmax from disagreeing with the decision used for calibration.
    """
    if not 1 <= top_k <= expert_probs.shape[-1]:
        raise ValueError("top_k must be between 1 and the number of experts")
    if top_expert is None:
        top_expert = expert_probs.argmax(dim=-1)
    mask = torch.zeros_like(expert_probs, dtype=torch.bool)
    mask.scatter_(1, top_expert[:, None], True)
    if top_k > 1:
        remaining = expert_probs.masked_fill(mask, float("-inf"))
        # Stable ranking: prefer lower expert indices at exact ties.
        others = remaining.argsort(dim=-1, descending=True, stable=True)[:, :top_k - 1]
        mask.scatter_(1, others, True)
    return mask


def apply_top_k(
    mix_weights: Tensor,
    top_k: int,
    abstained: Optional[Tensor] = None,
    proposed_mask: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    """Normalize proposed specialist weights; deferred rows execute all experts.

    A precomputed raw-ranking mask makes dispatch independent of post-hoc
    temperature scaling, even at probability-space ties.
    """
    mask = proposed_mask if proposed_mask is not None else proposed_expert_mask(mix_weights, top_k)

    hard = torch.where(mask, mix_weights, torch.zeros_like(mix_weights))
    normalizer = hard.sum(dim=-1, keepdim=True)
    # Avoid 0/0 in reduced precision; normally a valid expert simplex and
    # raw ranking guarantee positive selected mass.
    normalized = hard / torch.where(normalizer > 0, normalizer, torch.ones_like(normalizer))
    fallback = mask.to(hard.dtype) / mask.sum(dim=-1, keepdim=True).clamp_min(1)
    hard = torch.where(normalizer > 0, normalized, fallback)

    if abstained is not None:
        abstained_col = abstained.unsqueeze(-1)
        hard = torch.where(abstained_col, mix_weights, hard)
        mask = torch.where(abstained_col, torch.ones_like(mask), mask)

    return hard, mask


def load_balancing_loss(soft_mix_weights: Tensor, selected_mask: Tensor, num_experts: int) -> Tensor:
    """Switch-Transformer-style auxiliary loss (Fedus et al. 2021, eq. 4):

        L = N * sum_i f_i * P_i

    f_i = fraction of the batch that selected expert i (from the hard
    top-k mask -- the actual discrete routing decision).
    P_i = average *soft* probability mass the router assigned expert i
    across the batch (differentiable, so gradient can reach the router's
    logits even though the selection itself is discrete).

    Equals 1.0 for balanced top-1 assignments and uniform probabilities,
    and N for fully collapsed one-hot assignments. For top-k, f is
    normalized by k so the loss remains on the same scale. Add to the task loss
    with a small coefficient (0.01 is the Switch Transformer default and
    this project's default too) -- too large and it fights the task loss
    directly instead of just discouraging collapse.
    """
    f = selected_mask.float().mean(dim=0)  # (K,)
    f = f / f.sum().clamp_min(1e-8)
    p = soft_mix_weights.mean(dim=0)  # (K,)
    return num_experts * (f * p).sum()
