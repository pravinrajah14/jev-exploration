"""Small MoE model: embed -> tiny transformer encoder -> pooled state ->
router -> weighted mixture of expert MLPs -> output head.

Routing happens once per example (on the pooled context), not per token --
this mirrors how Jev/System-One itself works (one decision over a whole
"state"), and keeps the routing decision directly tied to the ground-truth
rule_id each example carries for evaluation.

`top_k` switches mixing from soft (every expert contributes, weighted by
the router's full probability distribution -- the original design) to hard
top-k (only the k highest-weight experts contribute, renormalized; the
rest get exactly zero gradient for that example) -- see
jev_gate/routing_utils.py for why abstained examples are exempted from
truncation, and for the load-balancing auxiliary loss `forward` returns
alongside the logits.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
from torch import Tensor, nn

from jev_gate.routers import Router, RouterOutput
from jev_gate.routing_utils import apply_top_k, load_balancing_loss


class Expert(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class MoEModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_experts: int,
        router_factory: Callable[[int, int], Router],
        seq_len: int,
        d_model: int = 32,
        nhead: int = 2,
        expert_hidden: int = 64,
        num_layers: int = 1,
        top_k: Optional[int] = None,
    ):
        super().__init__()
        if top_k is not None and not (1 <= top_k <= num_experts):
            raise ValueError(f"top_k={top_k} must be between 1 and num_experts={num_experts}")
        self.num_experts = num_experts
        self.top_k = top_k
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(seq_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=expert_hidden, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.router = router_factory(d_model, num_experts)
        self.experts = nn.ModuleList([Expert(d_model, expert_hidden) for _ in range(num_experts)])
        self.output_head = nn.Linear(d_model, vocab_size)

    def encode(self, input_ids: Tensor) -> Tensor:
        """Pooled context vector -- the "state" the router and experts act
        on. Exposed separately from forward() so the router's post-hoc
        temperature calibration can be fit on hidden states without needing
        a full forward pass through the (frozen, at that point) experts."""
        batch_size, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, seq_len)
        x = self.embed(input_ids) + self.pos_embed(positions)
        x = self.encoder(x)
        return x.mean(dim=1)

    def forward(self, input_ids: Tensor) -> tuple[Tensor, RouterOutput, Tensor]:
        h = self.encode(input_ids)
        router_out = self.router(h)

        if self.top_k is not None:
            mixing_weights, selected_mask = apply_top_k(router_out.mix_weights, self.top_k, router_out.abstained)
            aux_loss = load_balancing_loss(router_out.mix_weights, selected_mask, self.num_experts)
        else:
            mixing_weights = router_out.mix_weights
            aux_loss = torch.zeros((), device=h.device)

        expert_outs = torch.stack([expert(h) for expert in self.experts], dim=1)  # (B, K, D)
        mixed = (mixing_weights.unsqueeze(-1) * expert_outs).sum(dim=1)  # (B, D)
        logits = self.output_head(mixed)
        return logits, router_out, aux_loss
