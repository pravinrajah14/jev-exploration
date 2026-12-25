"""Pooled-context transformer with per-example expert dispatch."""

from __future__ import annotations

from typing import Callable, Optional

import torch
from torch import Tensor, nn

from jev_gate.routers import Router, RouterOutput
from jev_gate.routing_utils import apply_top_k, load_balancing_loss, proposed_expert_mask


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
            # Use the same raw expert choices for dispatch, aligned labels,
            # and balancing. Calibrated weights may round into exact ties.
            proposed_mask = proposed_expert_mask(
                router_out.expert_probs, self.top_k, router_out.top_expert,
            )
            mixing_weights, selected_mask = apply_top_k(
                router_out.mix_weights, self.top_k, router_out.abstained,
                proposed_mask=proposed_mask,
            )
            # Balance the proposed specialist choices even when deferring.
            aux_loss = load_balancing_loss(router_out.expert_probs, proposed_mask, self.num_experts)
            # Normalized top-1 weights have zero task gradient. Use the
            # selected probability as a straight-through gradient surrogate.
            if self.training and self.top_k == 1:
                selected = selected_mask & ~router_out.abstained[:, None]
                surrogate = router_out.expert_probs * selected
                mixing_weights = mixing_weights + (surrogate - surrogate.detach())
            mixed = torch.zeros_like(h)
            for i, expert in enumerate(self.experts):
                indices = selected_mask[:, i].nonzero(as_tuple=True)[0]
                if indices.numel():
                    contribution = expert(h[indices]) * mixing_weights[indices, i, None]
                    mixed = mixed.index_add(0, indices, contribution)
        else:
            aux_loss = torch.zeros((), device=h.device)
            expert_outs = torch.stack([expert(h) for expert in self.experts], dim=1)
            mixed = (router_out.mix_weights.unsqueeze(-1) * expert_outs).sum(dim=1)
        return self.output_head(mixed), router_out, aux_loss
