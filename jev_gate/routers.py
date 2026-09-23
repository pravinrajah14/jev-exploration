"""Four router configurations behind one interface, so the model doesn't
care which is in use -- the experimental variable is entirely which router
gets passed to MoEModel.

Originally this compared exactly two routers (StandardGate vs. JevStyleGate)
and found the Jev-style one had ~4x better calibration at a ~7-point
accuracy cost. Digging into *why* surfaced a coupling: JevStyleGate's fitted
temperature was doing two jobs at once -- shaping the confidence number
reported for metrics, and shaping the actual softmax used to mix expert
outputs (dividing logits by a large temperature flattens the whole
distribution toward uniform, which is a real, direct cost to accuracy, not
just to how sharp the reported confidence looks). Two more configurations
below exist specifically to pull that apart:

- `standard_calibrated` isolates calibration from abstention: same
  commit-always behavior as StandardGate, but with the same post-hoc
  temperature fitting JevStyleGate gets. Comparing it against `standard`
  shows how much of the ECE improvement is from calibration alone; against
  `jev`, how much more abstention adds on top.
- `jev_decoupled` isolates operational sharpness from reported confidence:
  routing decisions (which expert, whether to abstain, how the mixture is
  weighted) are made from the *raw* (temperature=1) logits, while the
  *reported* confidence for metrics is read off a separately-computed
  temperature-scaled distribution over the same decision. If this recovers
  most of `standard`'s accuracy while keeping `jev`'s calibration, the
  original tradeoff was mostly a coupling artifact, not something inherent
  to abstention-based routing.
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


def _fit_temperature(
    temperature: nn.Parameter, linear: nn.Linear, num_experts: int,
    hidden_states: Tensor, rule_ids: Tensor, lr: float, steps: int,
) -> float:
    """Shared post-hoc calibration loop: fits a scalar temperature on
    held-out (pooled hidden state, true rule id) pairs by minimizing NLL of
    the K-expert softmax against the true rule. Never touches the linear
    layer's weights -- only `temperature`. Used by both StandardGate and
    JevStyleGate so their calibration is fit identically."""
    temperature.requires_grad_(True)
    opt = torch.optim.Adam([temperature], lr=lr)
    loss = torch.tensor(0.0)
    for _ in range(steps):
        opt.zero_grad()
        logits = linear(hidden_states) / temperature
        expert_logits = logits[:, :num_experts]
        loss = F.cross_entropy(expert_logits, rule_ids)
        loss.backward()
        opt.step()
        with torch.no_grad():
            temperature.clamp_(min=0.05)
    temperature.requires_grad_(False)
    return loss.item()


class StandardGate(Router):
    """The ordinary MoE router: a linear layer + softmax over experts. No
    abstention option. Calibration is opt-in via `fit_temperature` (unused
    by the plain `standard` config, used by `standard_calibrated`) -- unlike
    JevStyleGate there's no operational/reported coupling to worry about
    here, since there's no abstention decision to keep consistent with the
    reported number; the temperature just uniformly shapes both the mixture
    and the confidence together, which is fine when isolating "does
    calibration alone help" as its own variable."""

    def __init__(self, hidden_dim: int, num_experts: int):
        super().__init__()
        self.num_experts = num_experts
        self.linear = nn.Linear(hidden_dim, num_experts)
        self.temperature = nn.Parameter(torch.tensor(1.0), requires_grad=False)

    def forward(self, h: Tensor) -> RouterOutput:
        probs = F.softmax(self.linear(h) / self.temperature, dim=-1)
        top_expert = probs.argmax(dim=-1)
        confidence = probs.gather(-1, top_expert.unsqueeze(-1)).squeeze(-1)
        abstained = torch.zeros(h.shape[0], dtype=torch.bool, device=h.device)
        return RouterOutput(mix_weights=probs, confidence=confidence, top_expert=top_expert, abstained=abstained)

    def fit_temperature(self, hidden_states: Tensor, rule_ids: Tensor, lr: float = 0.05, steps: int = 200) -> float:
        return _fit_temperature(self.temperature, self.linear, self.num_experts, hidden_states, rule_ids, lr, steps)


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

    `decouple=False` (default, the original "jev" config): temperature
    scales the logits used for *everything* -- which expert wins, whether
    it abstains, how the mixture is weighted, and the reported confidence.
    One knob, four jobs.

    `decouple=True` (the "jev_decoupled" config): routing decisions (top
    expert, abstain-or-not, mixture weights) are computed from the *raw*
    logits (temperature has no effect on them -- dividing every logit by
    the same positive constant doesn't change an argmax or a >-comparison,
    so which expert wins and whether it abstains are provably identical
    either way; only the *mixture weights*, which are continuous softmax
    probabilities rather than an argmax, actually change with temperature).
    The *reported* confidence is then read off a temperature-scaled
    distribution, evaluated at whichever decision the raw logits already
    made. This should keep accuracy closer to a plain softmax gate while
    keeping calibrated confidence numbers -- if it doesn't, the original
    tradeoff wasn't just a coupling artifact.
    """

    def __init__(self, hidden_dim: int, num_experts: int, decouple: bool = False):
        super().__init__()
        self.num_experts = num_experts
        self.decouple = decouple
        self.linear = nn.Linear(hidden_dim, num_experts + 1)  # +1 = "unsure"
        self.temperature = nn.Parameter(torch.tensor(1.0), requires_grad=False)

    def forward(self, h: Tensor) -> RouterOutput:
        raw_logits = self.linear(h)
        routing_logits = raw_logits if self.decouple else raw_logits / self.temperature

        full_probs = F.softmax(routing_logits, dim=-1)  # (B, K+1), last column = unsure
        expert_probs = full_probs[:, : self.num_experts]
        unsure_prob = full_probs[:, self.num_experts]

        top_expert = expert_probs.argmax(dim=-1)
        top_expert_prob = expert_probs.gather(-1, top_expert.unsqueeze(-1)).squeeze(-1)

        abstained = unsure_prob > top_expert_prob
        uniform = torch.full_like(expert_probs, 1.0 / self.num_experts)
        renormalized = expert_probs / expert_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        mix_weights = torch.where(abstained.unsqueeze(-1), uniform, renormalized)

        if self.decouple:
            # Report confidence from the calibrated distribution, but at the
            # decision the raw (uncalibrated) logits already committed to --
            # never let calibration change *what* was decided, only how
            # confident we say we are about it.
            calibrated_probs = F.softmax(raw_logits / self.temperature, dim=-1)
            calibrated_expert_prob = calibrated_probs.gather(-1, top_expert.unsqueeze(-1)).squeeze(-1)
            calibrated_unsure_prob = calibrated_probs[:, self.num_experts]
            confidence = torch.where(abstained, calibrated_unsure_prob, calibrated_expert_prob)
        else:
            confidence = torch.where(abstained, unsure_prob, top_expert_prob)

        return RouterOutput(mix_weights=mix_weights, confidence=confidence, top_expert=top_expert, abstained=abstained)

    def fit_temperature(self, hidden_states: Tensor, rule_ids: Tensor, lr: float = 0.05, steps: int = 200) -> float:
        return _fit_temperature(self.temperature, self.linear, self.num_experts, hidden_states, rule_ids, lr, steps)


ROUTER_REGISTRY = {
    "standard": lambda hidden_dim, num_experts: StandardGate(hidden_dim, num_experts),
    "standard_calibrated": lambda hidden_dim, num_experts: StandardGate(hidden_dim, num_experts),
    "jev": lambda hidden_dim, num_experts: JevStyleGate(hidden_dim, num_experts, decouple=False),
    "jev_decoupled": lambda hidden_dim, num_experts: JevStyleGate(hidden_dim, num_experts, decouple=True),
}

# Which registry entries need fit_temperature() called post-training -- both
# StandardGate and JevStyleGate expose the method, but only these configs
# should have it invoked (the plain "standard" baseline deliberately has no
# calibration mechanism applied, to stay a clean no-calibration control).
CALIBRATED_ROUTERS = {"standard_calibrated", "jev", "jev_decoupled"}
