"""Expert mixing, conditional expert confidence, and optional deferral."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class RouterOutput:
    mix_weights: Tensor
    confidence: Tensor  # P(top expert | expert choice); also defined counterfactually on deferrals
    top_expert: Tensor
    abstained: Tensor
    expert_probs: Tensor  # raw expert distribution before deferral / truncation
    calibrated_probs: Tensor


class Router(nn.Module, ABC):
    num_experts: int

    @abstractmethod
    def forward(self, h: Tensor) -> RouterOutput:
        raise NotImplementedError


def _fit_temperature(temperature, linear, num_experts, hidden_states, expert_ids, lr, steps):
    """Fit conditional expert NLL on fixed, aligned validation labels."""
    with torch.no_grad():
        raw = linear(hidden_states)[:, :num_experts].detach()
    temperature.requires_grad_(True)
    opt = torch.optim.Adam([temperature], lr=lr)
    best_temp = temperature.detach().clone()
    best_loss = F.cross_entropy(raw / best_temp, expert_ids).item()
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(raw / temperature, expert_ids)
        loss.backward()
        opt.step()
        with torch.no_grad():
            temperature.clamp_(min=0.05, max=100)
            score = F.cross_entropy(raw / temperature, expert_ids).item()
            if score < best_loss:
                best_loss, best_temp = score, temperature.detach().clone()
    with torch.no_grad():
        temperature.copy_(best_temp)
    temperature.requires_grad_(False)
    return best_loss


class StandardGate(Router):
    def __init__(self, hidden_dim: int, num_experts: int, decouple: bool = False):
        super().__init__()
        self.num_experts = num_experts
        self.decouple = decouple
        self.linear = nn.Linear(hidden_dim, num_experts)
        self.temperature = nn.Parameter(torch.tensor(1.0), requires_grad=False)

    def forward(self, h: Tensor) -> RouterOutput:
        raw = self.linear(h)
        calibrated = F.softmax(raw / self.temperature, dim=-1)
        probs = F.softmax(raw, dim=-1)
        top = raw.argmax(dim=-1)
        confidence = calibrated.gather(-1, top[:, None]).squeeze(-1)
        abstained = torch.zeros(h.shape[0], dtype=torch.bool, device=h.device)
        return RouterOutput(probs if self.decouple or self.training else calibrated, confidence, top, abstained, probs, calibrated)

    def fit_temperature(self, hidden_states, expert_ids, lr=0.05, steps=200):
        return _fit_temperature(self.temperature, self.linear, self.num_experts, hidden_states, expert_ids, lr, steps)


class JevStyleGate(Router):
    """An explicit unsure logit triggers a uniform fallback.

    Fit the unsure logit on validation routing mistakes after task training.
    Conditional expert confidence is distinct from the deferral score.
    """
    def __init__(self, hidden_dim: int, num_experts: int, decouple: bool = False):
        super().__init__()
        self.num_experts = num_experts
        self.decouple = decouple
        # Match standard's expert initialization and downstream RNG exactly.
        base = nn.Linear(hidden_dim, num_experts)
        with torch.random.fork_rng(devices=[]):
            self.linear = nn.Linear(hidden_dim, num_experts + 1)
        with torch.no_grad():
            self.linear.weight[:num_experts].copy_(base.weight)
            self.linear.bias[:num_experts].copy_(base.bias)
            self.linear.weight[-1].zero_()
            self.linear.bias[-1].zero_()
        self.temperature = nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.abstention_enabled = True

    def forward(self, h: Tensor) -> RouterOutput:
        raw = self.linear(h)
        expert_logits = raw[:, :self.num_experts]
        probs = F.softmax(expert_logits, dim=-1)
        calibrated = F.softmax(expert_logits / self.temperature, dim=-1)
        top = expert_logits.argmax(dim=-1)
        confidence = calibrated.gather(-1, top[:, None]).squeeze(-1)
        abstained = raw[:, -1] > expert_logits.max(dim=-1).values
        if not self.abstention_enabled:
            abstained = torch.zeros_like(abstained)
        mixing = probs if self.decouple or self.training else calibrated
        mixing = torch.where(abstained[:, None], torch.full_like(mixing, 1 / self.num_experts), mixing)
        return RouterOutput(mixing, confidence, top, abstained, probs, calibrated)

    def fit_temperature(self, hidden_states, expert_ids, lr=0.05, steps=200):
        return _fit_temperature(self.temperature, self.linear, self.num_experts, hidden_states, expert_ids, lr, steps)

    def fit_abstention(self, hidden_states, expert_ids, steps=200, lr=0.05):
        """Fit P(top expert is wrong) via the unsure-vs-best expert logit margin."""
        with torch.no_grad():
            experts = self.linear(hidden_states)[:, :self.num_experts]
            best, top = experts.max(dim=-1)
            errors = (top != expert_ids).float()
        weight = nn.Parameter(self.linear.weight[-1].detach().clone())
        bias = nn.Parameter(self.linear.bias[-1].detach().clone())
        opt = torch.optim.Adam([weight, bias], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            margin = hidden_states @ weight + bias - best
            loss = F.binary_cross_entropy_with_logits(margin, errors)
            loss.backward()
            opt.step()
        with torch.no_grad():
            self.linear.weight[-1].copy_(weight)
            self.linear.bias[-1].copy_(bias)
        self.abstention_enabled = True


ROUTER_REGISTRY = {
    "standard": StandardGate,
    "standard_calibrated": StandardGate,
    "standard_decoupled": lambda h, k: StandardGate(h, k, decouple=True),
    "jev": JevStyleGate,
    "jev_decoupled": lambda h, k: JevStyleGate(h, k, decouple=True),
}
CALIBRATED_ROUTERS = {"standard_calibrated", "standard_decoupled", "jev", "jev_decoupled"}
