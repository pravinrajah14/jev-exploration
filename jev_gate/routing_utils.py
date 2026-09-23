"""Hard top-k expert selection and the load-balancing auxiliary loss that
makes it actually train toward specialization instead of collapsing onto
one expert.

Both operate on whatever a Router already returns (`RouterOutput.mix_weights`)
rather than living inside the Router classes -- hard-vs-soft mixing is a
property of how MoEModel combines expert outputs, orthogonal to which router
produced the probabilities. Every existing router (StandardGate,
JevStyleGate, coupled or decoupled) works with this unchanged.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor


def apply_top_k(mix_weights: Tensor, top_k: int, abstained: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
    """Zeros out every expert except the top-k by mix_weight, renormalizing
    the rest to sum to 1. Returns (hard_mix_weights, selected_mask) where
    selected_mask is (B, K) bool -- which experts counted as "selected" for
    this example, used by load_balancing_loss.

    If `abstained` (B,) bool is given, per-example truncation is *skipped*
    wherever abstained is True. JevStyleGate's abstain fallback is a
    uniform distribution -- hard-selecting its top-k would deterministically
    collapse that uniform hedge onto whichever expert torch.topk's tie-break
    happens to prefer (lowest index), silently turning "spread the risk
    across every expert" into "arbitrarily commit to expert 0." Abstained
    examples keep their full (uniform) mix_weights regardless of top_k, and
    count as selecting every expert for the load-balancing loss -- which
    matches what they actually do to the forward pass.
    """
    _, topk_idx = mix_weights.topk(top_k, dim=-1)
    mask = torch.zeros_like(mix_weights, dtype=torch.bool)
    mask.scatter_(1, topk_idx, True)

    hard = torch.where(mask, mix_weights, torch.zeros_like(mix_weights))
    hard = hard / hard.sum(dim=-1, keepdim=True).clamp_min(1e-8)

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

    Minimized at 1.0 when both f and P are uniform (1/N each); grows toward
    N when routing collapses onto a single expert. Add to the task loss
    with a small coefficient (0.01 is the Switch Transformer default and
    this project's default too) -- too large and it fights the task loss
    directly instead of just discouraging collapse.
    """
    f = selected_mask.float().mean(dim=0)  # (K,)
    p = soft_mix_weights.mean(dim=0)  # (K,)
    return num_experts * (f * p).sum()
