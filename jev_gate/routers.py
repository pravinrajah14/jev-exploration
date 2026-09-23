"""Two routers behind one interface, so the model doesn't care which is in
use -- the experimental variable is entirely which router class gets passed
to MoEModel.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class RouterOutput:
    mix_weights: Tensor  # (B, K) -- how expert outputs get combined, sums to 1
    confidence: Tensor  # (B,) -- the router's own stated confidence in its choice
    top_expert: Tensor  # (B,) long -- which expert it would commit to if forced
    abstained: Tensor  # (B,) bool -- whether it declined to commit (always False for StandardGate)


class Router(nn.Module, ABC):
    num_experts: int

    @abstractmethod
    def forward(self, h: Tensor) -> RouterOutput:
        raise NotImplementedError


class StandardGate(Router):
    """The ordinary MoE router: a linear layer + softmax over experts. No
    abstention option, no explicit calibration objective -- whatever
    calibration it ends up with is a side effect of the task loss alone,
    not something the architecture asks for."""

    def __init__(self, hidden_dim: int, num_experts: int):
        super().__init__()
        self.num_experts = num_experts
        self.linear = nn.Linear(hidden_dim, num_experts)

    def forward(self, h: Tensor) -> RouterOutput:
        probs = F.softmax(self.linear(h), dim=-1)
        top_expert = probs.argmax(dim=-1)
        confidence = probs.gather(-1, top_expert.unsqueeze(-1)).squeeze(-1)
        abstained = torch.zeros(h.shape[0], dtype=torch.bool, device=h.device)
        return RouterOutput(mix_weights=probs, confidence=confidence, top_expert=top_expert, abstained=abstained)


class JevStyleGate(Router):
    """Router styled on Jev/System-One's typed-decision design (see the
    jev-harness spec this project grew out of): a full probability
    distribution over experts PLUS an explicit "unsure" option -- the same
    abstention rule jev-harness required on every choice question. When
    "unsure" wins, this falls back to a uniform mixture across all experts
    (standing in for jev-harness's "defer to a stronger/generalist
    fallback") instead of committing to a possibly-wrong specialist.

    Calibration is not assumed. `fit_temperature` performs post-hoc
    temperature scaling on a held-out split -- exactly the mitigation the
    jev-harness spec called for ("apply temperature scaling... on labeled
    traces") -- and must be called before this router's confidence numbers
    mean anything. Before that call, `temperature` is 1.0 (no-op).
    """

    def __init__(self, hidden_dim: int, num_experts: int):
        super().__init__()
        self.num_experts = num_experts
        self.linear = nn.Linear(hidden_dim, num_experts + 1)  # +1 = "unsure"
        self.temperature = nn.Parameter(torch.tensor(1.0), requires_grad=False)

    def forward(self, h: Tensor) -> RouterOutput:
        logits = self.linear(h) / self.temperature
        full_probs = F.softmax(logits, dim=-1)  # (B, K+1), last column = unsure
        expert_probs = full_probs[:, : self.num_experts]
        unsure_prob = full_probs[:, self.num_experts]

        top_expert = expert_probs.argmax(dim=-1)
        top_expert_prob = expert_probs.gather(-1, top_expert.unsqueeze(-1)).squeeze(-1)

        abstained = unsure_prob > top_expert_prob
        uniform = torch.full_like(expert_probs, 1.0 / self.num_experts)
        renormalized = expert_probs / expert_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        mix_weights = torch.where(abstained.unsqueeze(-1), uniform, renormalized)

        confidence = torch.where(abstained, unsure_prob, top_expert_prob)
        return RouterOutput(mix_weights=mix_weights, confidence=confidence, top_expert=top_expert, abstained=abstained)

    def fit_temperature(self, hidden_states: Tensor, rule_ids: Tensor, lr: float = 0.05, steps: int = 200) -> float:
        """Fits a scalar temperature on held-out (pooled hidden state, true
        rule id) pairs by minimizing NLL of the K-expert softmax against the
        true rule -- standard post-hoc calibration. Never touches the
        router's other weights. Returns the final loss."""
        self.temperature.requires_grad_(True)
        opt = torch.optim.Adam([self.temperature], lr=lr)
        loss = torch.tensor(0.0)
        for _ in range(steps):
            opt.zero_grad()
            logits = self.linear(hidden_states) / self.temperature
            expert_logits = logits[:, : self.num_experts]
            loss = F.cross_entropy(expert_logits, rule_ids)
            loss.backward()
            opt.step()
            with torch.no_grad():
                self.temperature.clamp_(min=0.05)
        self.temperature.requires_grad_(False)
        return loss.item()


ROUTER_REGISTRY = {
    "standard": StandardGate,
    "jev": JevStyleGate,
}
