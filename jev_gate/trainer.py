"""Trains one router variant on the synthetic rule-mixture task and
evaluates it: task accuracy, expert-utilization purity, and routing
calibration (ECE against whether the router's top expert matches the
ground-truth-aligned expert for that rule)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from jev_gate.data import NUM_RULES, SEQ_LEN, VOCAB_SIZE, collate, make_splits
from jev_gate.metrics import best_expert_alignment, expected_calibration_error
from jev_gate.model import MoEModel
from jev_gate.routers import CALIBRATED_ROUTERS, ROUTER_REGISTRY

DEFAULT_BATCH_SIZE = 64


def default_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass
class TrainResult:
    router_name: str
    seed: int
    epochs: int
    train_losses: list[float] = field(default_factory=list)
    test_loss: float = 0.0
    test_accuracy: float = 0.0
    expert_alignment: dict[int, int] = field(default_factory=dict)
    expert_purity: float = 0.0  # fraction of examples routed to the "correct" (aligned) expert
    abstain_rate: float = 0.0
    ece: float = 0.0
    ece_table: list[dict] = field(default_factory=list)
    temperature: float = 1.0
    top_k: Optional[int] = None
    final_aux_loss: float = 0.0  # load-balancing loss on the test split; 0 when top_k is None


@torch.no_grad()
def _collect_hidden_states(model: MoEModel, dataset, device: str, batch_size: int = 256):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
    hs, rule_ids = [], []
    for batch in loader:
        h = model.encode(batch["input_ids"].to(device))
        hs.append(h)
        rule_ids.append(batch["rule_id"].to(device))
    return torch.cat(hs), torch.cat(rule_ids)


def train_router(
    router_name: str,
    seed: int = 0,
    epochs: int = 8,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = 1e-3,
    device: str | None = None,
    n_train: int = 4000,
    n_val: int = 500,
    n_test: int = 500,
    top_k: Optional[int] = None,
    aux_loss_weight: float = 0.01,
    log=None,
) -> TrainResult:
    if router_name not in ROUTER_REGISTRY:
        raise ValueError(f"unknown router {router_name!r}, expected one of {list(ROUTER_REGISTRY)}")

    device = device or default_device()
    torch.manual_seed(seed)

    train_ds, val_ds, test_ds = make_splits(seed=seed, n_train=n_train, n_val=n_val, n_test=n_test)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)

    router_factory = ROUTER_REGISTRY[router_name]
    model = MoEModel(
        vocab_size=VOCAB_SIZE, num_experts=NUM_RULES, router_factory=router_factory, seq_len=SEQ_LEN,
        top_k=top_k,
    ).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)

    result = TrainResult(router_name=router_name, seed=seed, epochs=epochs, top_k=top_k)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            target = batch["target"].to(device)
            logits, _, aux_loss = model(input_ids)
            loss = F.cross_entropy(logits, target) + aux_loss_weight * aux_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
            n_batches += 1
        avg_loss = epoch_loss / n_batches
        result.train_losses.append(avg_loss)
        if log:
            log(f"  epoch {epoch + 1}/{epochs}  loss={avg_loss:.4f}")

    # Post-hoc calibration on a held-out split the model never trained on --
    # only for configs registered as calibrated (see CALIBRATED_ROUTERS in
    # routers.py). "standard" deliberately skips this to stay a clean
    # no-calibration control; "standard_calibrated" and both jev configs
    # apply it identically via the same _fit_temperature routine.
    if router_name in CALIBRATED_ROUTERS:
        model.eval()
        h_val, rule_val = _collect_hidden_states(model, val_ds, device)
        model.router.fit_temperature(h_val, rule_val)
        result.temperature = model.router.temperature.item()

    # Evaluation on held-out test split.
    model.eval()
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, collate_fn=collate)
    total_loss = total_correct = total_n = 0
    aux_loss_sum = 0.0
    all_top_expert, all_rule_id, all_confidence, all_abstained = [], [], [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            target = batch["target"].to(device)
            rule_id = batch["rule_id"].to(device)
            logits, router_out, aux_loss = model(input_ids)
            loss = F.cross_entropy(logits, target, reduction="sum")
            total_loss += loss.item()
            total_correct += (logits.argmax(dim=-1) == target).sum().item()
            total_n += input_ids.shape[0]
            aux_loss_sum += aux_loss.item() * input_ids.shape[0]
            all_top_expert.append(router_out.top_expert)
            all_rule_id.append(rule_id)
            all_confidence.append(router_out.confidence)
            all_abstained.append(router_out.abstained)

    result.test_loss = total_loss / total_n
    result.test_accuracy = total_correct / total_n
    result.final_aux_loss = aux_loss_sum / total_n

    top_expert = torch.cat(all_top_expert)
    rule_id = torch.cat(all_rule_id)
    confidence = torch.cat(all_confidence)
    abstained = torch.cat(all_abstained)

    alignment, purity = best_expert_alignment(top_expert, rule_id, NUM_RULES, NUM_RULES)
    result.expert_alignment = alignment
    result.expert_purity = purity
    result.abstain_rate = abstained.float().mean().item()

    aligned_expert_for_example = torch.tensor(
        [alignment[r.item()] for r in rule_id], device=top_expert.device
    )
    correct = (top_expert == aligned_expert_for_example)
    result.ece, result.ece_table = expected_calibration_error(confidence, correct)

    return result
