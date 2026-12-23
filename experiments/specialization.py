"""Controlled follow-up: do task-only gates learn functional specialists?

Run from the repository root:
    OMP_NUM_THREADS=1 python -m experiments.specialization
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from experiments.protocol import fresh_splits
from jev_gate.data import NUM_RULES, RULE_NAMES, SEQ_LEN, VOCAB_SIZE, collate
from jev_gate.metrics import best_expert_alignment
from jev_gate.model import MoEModel
from jev_gate.routers import StandardGate
from jev_gate.routing_utils import load_balancing_loss

VARIANTS = ("shared_single", "task_only", "rule_supervised", "oracle_train")
K = NUM_RULES


def build_model() -> MoEModel:
    return MoEModel(VOCAB_SIZE, K, StandardGate, SEQ_LEN, top_k=1)


def dispatch(model: MoEModel, h: torch.Tensor, chosen: torch.Tensor,
             route_probs: torch.Tensor | None = None) -> torch.Tensor:
    """Exactly one expert per example; optional straight-through gate gradient."""
    mixed = torch.zeros_like(h)
    for i, expert in enumerate(model.experts):
        rows = (chosen == i).nonzero(as_tuple=True)[0]
        if not len(rows):
            continue
        contrib = expert(h[rows])
        if route_probs is not None:
            p = route_probs[rows, i, None]
            contrib = contrib * (1.0 + p - p.detach())
        mixed = mixed.index_add(0, rows, contrib)
    return model.output_head(mixed)


def _forward_training(model, ids, rules, variant):
    h = model.encode(ids)
    raw = model.router.linear(h)
    probs = raw.softmax(-1)
    top = raw.argmax(-1)
    # Keep initialization and batch order paired across conditions; only
    # supervision/route assignment changes.
    if variant == "shared_single":
        return dispatch(model, h, torch.zeros_like(top)), raw.new_zeros(())
    supervision = F.cross_entropy(raw, rules) if variant != "task_only" else raw.new_zeros(())
    if variant == "oracle_train":
        # Ground-truth rule controls which expert trains, but the learned gate
        # still has to predict the expert at test time. Do not backpropagate a
        # selected-probability surrogate for a choice the gate never made.
        return dispatch(model, h, rules), supervision
    mask = F.one_hot(top, K).bool()
    balance = load_balancing_loss(probs, mask, K)
    return dispatch(model, h, top, probs), 0.01 * balance + supervision


@torch.no_grad()
def collect(model, ds):
    """Counterfactual logits for every expert on every context."""
    model.eval()
    h_rows, targets, rules, tops, all_predictions = [], [], [], [], []
    for b in DataLoader(ds, batch_size=256, shuffle=False, collate_fn=collate):
        h = model.encode(b["input_ids"])
        raw = model.router.linear(h)
        preds = torch.stack([model.output_head(expert(h)).argmax(-1)
                             for expert in model.experts], dim=1)
        h_rows.append(h)
        targets.append(b["target"])
        rules.append(b["rule_id"])
        tops.append(raw.argmax(-1))
        all_predictions.append(preds)
    return (torch.cat(h_rows), torch.cat(targets), torch.cat(rules),
            torch.cat(tops), torch.cat(all_predictions))


def frozen_probe(train_h, train_rules, test_h, test_rules):
    """Train a linear rule-ID probe using only frozen training representations."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(747)
        probe = nn.Linear(train_h.shape[-1], K)
        opt = torch.optim.Adam(probe.parameters(), lr=.03)
        # Fixed optimization budget; no tuning on test data.
        for _ in range(150):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(probe(train_h), train_rules)
            loss.backward()
            opt.step()
        with torch.no_grad():
            return (probe(test_h).argmax(-1) == test_rules).float().mean().item()


def summarize_test(train_stats, test_stats, variant):
    train_h, train_y, train_rules, train_top, train_predictions = train_stats
    h, y, rules, top, predictions = test_stats
    row = torch.arange(len(y))
    if variant == "shared_single":
        top = torch.zeros_like(top)
    actual = predictions[row, top] == y
    result = {
        "task_accuracy": actual.float().mean().item(),
        "rule_majority_baseline": torch.bincount(rules, minlength=K).max().item() / len(rules),
        "frozen_encoder_rule_probe_accuracy": frozen_probe(train_h, train_rules, h, rules),
    }
    if variant == "shared_single":
        # The other three experts are untrained, so their forced outputs would
        # not be meaningful counterfactuals.
        return result
    if variant == "task_only":
        route_mapping, _ = best_expert_alignment(train_top, train_rules, K, K)
    else:
        # Rule-supervised experts have predeclared IDs; no permutation fitting.
        route_mapping = {i: i for i in range(K)}
    align = torch.tensor([route_mapping[i] for i in range(K)])
    correct = predictions.eq(y[:, None])
    train_correct = train_predictions.eq(train_y[:, None])
    # Independent functional alignment: select a one-to-one assignment on
    # training task accuracy, not test accuracy or router decisions.
    from itertools import permutations
    def score(p):
        return train_correct[torch.arange(len(train_y)), torch.tensor(p)[train_rules]].float().mean().item()
    functional_perm = max(permutations(range(K)), key=score)
    functional = torch.tensor(functional_perm)
    aligned_acc = correct[row, align[rules]].float().mean().item()
    wrong_expert = (correct.sum(1).float() - correct[row, align[rules]].float()) / (K - 1)
    result.update({
        "route_rule_mapping": route_mapping,
        "route_rule_agreement": (top == align[rules]).float().mean().item(),
        "expert_usage": (torch.bincount(top, minlength=K).float() / len(top)).tolist(),
        "aligned_expert_accuracy": aligned_acc,
        "mean_non_aligned_expert_accuracy": wrong_expert.mean().item(),
        "aligned_specialization_gap": aligned_acc - wrong_expert.mean().item(),
        "random_expert_expected_accuracy": correct.float().mean().item(),
        "functional_alignment": list(functional_perm),
        "train_selected_functional_rule_dispatch_accuracy": correct[row, functional[rules]].float().mean().item(),
        "any_expert_correct_ceiling": correct.any(dim=1).float().mean().item(),
        "per_rule_per_expert_test_accuracy": [
            [correct[rules == r, e].float().mean().item() if (rules == r).any() else None
             for e in range(K)]
            for r in range(K)
        ],
    })
    return result


def run_variant(seed, variant, train, test, epochs):
    torch.manual_seed(seed)
    model = build_model()
    generator = torch.Generator().manual_seed(seed + 122)
    loader = DataLoader(train, batch_size=64, shuffle=True, collate_fn=collate, generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        model.train()
        for b in loader:
            inputs, labels, rules = b["input_ids"], b["target"], b["rule_id"]
            logits, aux = _forward_training(model, inputs, rules, variant)
            loss = F.cross_entropy(logits, labels) + aux
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    result = summarize_test(collect(model, train), collect(model, test), variant)
    result.update({"seed": seed, "variant": variant})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--output", type=Path, default=Path("results/specialization.json"))
    args = p.parse_args()
    train, cal, policy, test = fresh_splits()
    rows = []
    for seed in args.seeds:
        for variant in VARIANTS:
            result = run_variant(seed, variant, train, test, args.epochs)
            rows.append(result)
            print(f"{variant:17s} seed={seed} task={result['task_accuracy']:.3f} "
                  f"rule={result.get('route_rule_agreement', float('nan')):.3f} "
                  f"probe={result['frozen_encoder_rule_probe_accuracy']:.3f}", flush=True)
    summary = {}
    for variant in VARIANTS:
        group = [r for r in rows if r["variant"] == variant]
        summary[variant] = {}
        for k in group[0]:
            if k not in ("seed", "variant") and isinstance(group[0][k], (int, float)):
                values = [r[k] for r in group]
                summary[variant][k] = {"mean": statistics.mean(values),
                                       "std": statistics.stdev(values) if len(values) > 1 else 0.}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"config": {**vars(args), "output": str(args.output),
                                                 "rule_names": RULE_NAMES, "split": "experiments.protocol.fresh_splits",
                                                 "split_seed": 2027, "n_train": len(train),
                                                 "n_calibration_unused": len(cal), "n_policy_unused": len(policy),
                                                 "n_test": len(test),
                                                 "torch_version": torch.__version__,
                                                 "device": "cpu", "aux_rule_weight": 1.,
                                                 "balance_weight": .01,
                                                 "batch_size": 64, "learning_rate": .001},
                                      "runs": rows, "summary": summary}, indent=2))
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
