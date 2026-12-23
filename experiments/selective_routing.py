"""Paired selective-routing experiment on a fresh fixed lockbox.

Run: python -m experiments.selective_routing --seeds 5 --epochs 20
All policies share one trained hard-top1 checkpoint per seed. Only evaluation
computes the counterfactual full-expert fallback; label-free ranking selects
deferrals. The oracle uses test labels and is a non-deployable upper bound.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from experiments.protocol import fresh_splits
from jev_gate.data import VOCAB_SIZE, SEQ_LEN, NUM_RULES, collate
from jev_gate.metrics import best_expert_alignment, expected_calibration_error
from jev_gate.model import MoEModel
from jev_gate.routers import StandardGate

BUDGETS = [0, 0.10, 0.25, 0.50, 0.75, 1]


def fit_temperature(logits, targets):
    # Fixed validation-only grid over positive temperatures.
    temperatures = torch.logspace(-1.3, 2, 201)
    losses = torch.stack([F.cross_entropy(logits / t, targets) for t in temperatures])
    return temperatures[losses.argmin()].item()


def fit_binary(x, y):
    """L2-regularized logistic regression; no test-based selection."""
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=75, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x @ w + b, y.float()) + .01 * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def standardize(calibration, *others):
    mean = calibration.mean(0)
    std = calibration.std(0, unbiased=False).clamp_min(1e-5)
    return [(x - mean) / std for x in (calibration, *others)]


def features(d):
    # All are available from the encoder, gate, and initial top-1 forward.
    q = d["task_logits"].softmax(-1)
    g = d["gate_logits"].softmax(-1)
    return torch.cat([d["h"], q.max(-1).values[:, None], g.max(-1).values[:, None],
                      (q.clamp_min(1e-12).log() * q).sum(1)[:, None]], 1)


def fit_utility(x, gain):
    # Ridge regression on signed change in prediction correctness.
    x = torch.cat([x, torch.ones(len(x), 1)], 1)
    penalty = torch.eye(x.shape[1]) * (.01 * len(x))
    penalty[-1, -1] = 0
    return torch.linalg.solve(x.T @ x + penalty, x.T @ gain.float())


def utility_predict(x, w):
    return x @ w[:-1] + w[-1]


def top1_correct(d):
    return d["task_logits"].argmax(-1) == d["targets"]


def fallback_correct(d):
    return d["fallback_logits"].argmax(-1) == d["targets"]


def budget_mask(score, fraction):
    n = round(len(score) * fraction)
    order = score.argsort(descending=True, stable=True)
    mask = torch.zeros_like(score, dtype=torch.bool)
    mask[order[:n]] = True
    return mask


def threshold_mask(policy_score, test_score, fraction):
    # Interior thresholds fixed on the policy partition, not test labels or scores.
    if fraction == 0:
        return torch.zeros_like(test_score, dtype=torch.bool)
    if fraction == 1:
        return torch.ones_like(test_score, dtype=torch.bool)
    cutoff = torch.quantile(policy_score, 1 - fraction)
    return test_score >= cutoff


def policy_metrics(mask, base_correct, fallback):
    committed = ~mask
    gain = (~base_correct & fallback & mask).sum().item()
    harm = (base_correct & ~fallback & mask).sum().item()
    return {
        "coverage": committed.float().mean().item(),
        "risk": (~base_correct[committed]).float().mean().item() if committed.any() else None,
        "accuracy": torch.where(mask, fallback, base_correct).float().mean().item(),
        "defer_fraction": mask.float().mean().item(),
        "experts_per_example": 1 + (NUM_RULES - 1) * mask.float().mean().item(),
        "fallback_wins": gain, "fallback_harms": harm,
    }


def aurc(score, correct):
    # Commit lowest predicted error first, integral over discrete coverage.
    order = score.argsort(stable=True)
    risk = (~correct[order]).float().cumsum(0) / torch.arange(1, len(score) + 1)
    return risk.mean().item()


def binary_metrics(p_error, error):
    p = p_error.clamp(1e-6, 1 - 1e-6)
    y = error.float()
    ece, _ = expected_calibration_error(p, y)
    return {"brier": (p-y).square().mean().item(),
            "nll": F.binary_cross_entropy(p, y).item(), "ece": ece}


@torch.no_grad()
def collect(model, dataset):
    rows = {k: [] for k in ("h", "gate_logits", "task_logits", "fallback_logits", "targets", "rules")}
    model.eval()
    for b in DataLoader(dataset, batch_size=256, collate_fn=collate):
        h = model.encode(b["input_ids"])
        gate = model.router.linear(h)
        # A shared affine head commutes with averaging expert outputs.
        logits = torch.stack([model.output_head(expert(h)) for expert in model.experts], 1)
        selected = logits[torch.arange(len(h)), gate.argmax(-1)]
        # Verify the counterfactual scorer uses actual model dispatch.
        dispatch, _, _ = model(b["input_ids"])
        if not torch.allclose(dispatch, selected, atol=2e-5, rtol=1e-5):
            raise AssertionError("counterfactual top1 disagrees with dispatch")
        for k,v in zip(rows, (h, gate, selected, logits.mean(1), b["target"], b["rule_id"])):
            rows[k].append(v)
    return {k: torch.cat(v) for k,v in rows.items()}


def train(seed, epochs, training):
    torch.manual_seed(seed)
    model = MoEModel(VOCAB_SIZE, NUM_RULES, StandardGate, SEQ_LEN, top_k=1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(training, batch_size=64, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        model.train()
        for batch in loader:
            logits, _, aux = model(batch["input_ids"])
            loss = F.cross_entropy(logits, batch["target"]) + .01 * aux
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def run_seed(seed, epochs, splits):
    model = train(seed, epochs, splits[0])
    training, cal, policy, test = [collect(model, ds) for ds in splits]
    mapping, _ = best_expert_alignment(training["gate_logits"].argmax(-1),
                                       training["rules"], NUM_RULES, NUM_RULES)
    aligned = torch.tensor([mapping[i] for i in range(NUM_RULES)])
    t_gate = fit_temperature(cal["gate_logits"], aligned[cal["rules"]])
    t_task = fit_temperature(cal["task_logits"], cal["targets"])
    x_cal, x_pol, x_test = standardize(*[features(d) for d in (cal, policy, test)])
    w_rule, b_rule = fit_binary(x_cal, cal["gate_logits"].argmax(-1) != aligned[cal["rules"]])
    w_task, b_task = fit_binary(x_cal, ~top1_correct(cal))
    w_gain = fit_utility(x_cal, fallback_correct(cal).float() - top1_correct(cal).float())

    def score(d, x, random_seed):
        return {
            "random": torch.rand(len(x), generator=torch.Generator().manual_seed(random_seed)),
            "router_msp": 1 - d["gate_logits"].softmax(-1).max(-1).values,
            "router_calibrated": 1 - (d["gate_logits"] / t_gate).softmax(-1).max(-1).values,
            "task_msp": 1 - d["task_logits"].softmax(-1).max(-1).values,
            "task_calibrated": 1 - (d["task_logits"] / t_task).softmax(-1).max(-1).values,
            "aligned_error_head": (x @ w_rule + b_rule).sigmoid(),
            "task_error_head": (x @ w_task + b_task).sigmoid(),
            "fallback_utility": utility_predict(x, w_gain),
        }
    p_scores = score(policy, x_pol, seed + 10091)
    t_scores = score(test, x_test, seed + 20191)
    base, fallback = top1_correct(test), fallback_correct(test)
    t_scores["oracle_utility"] = fallback.float() - base.float()
    result = {"seed": seed, "base_accuracy": base.float().mean().item(),
              "fallback_accuracy": fallback.float().mean().item(),
              "aligned_purity": (test["gate_logits"].argmax(-1) == aligned[test["rules"]]).float().mean().item(),
              "task_temperature": t_task, "router_temperature": t_gate,
              "policies": {}}
    for name, scores in t_scores.items():
        row = {"matched": [policy_metrics(budget_mask(scores, f), base, fallback) for f in BUDGETS]}
        if name != "oracle_utility":
            row["aurc"] = aurc(scores, base)
            row["threshold"] = [policy_metrics(threshold_mask(p_scores[name], scores, f), base, fallback)
                                for f in BUDGETS]
        if name in ("task_msp", "task_calibrated", "task_error_head"):
            row["task_error_calibration"] = binary_metrics(scores, ~base)
        result["policies"][name] = row
    return result


def summarize(runs):
    def avg(vals):
        vals = [v for v in vals if v is not None]
        return statistics.mean(vals) if vals else None
    result = {k: avg([r[k] for r in runs]) for k in ("base_accuracy","fallback_accuracy","aligned_purity")}
    result["policies"] = {}
    for name in runs[0]["policies"]:
        policies = [r["policies"][name] for r in runs]
        entry = {}
        for protocol in ("matched", "threshold"):
            if protocol not in policies[0]:
                continue
            entry[protocol] = []
            for j,f in enumerate(BUDGETS):
                rows = [row[protocol][j] for row in policies]
                row = {k: avg([v[k] for v in rows]) for k in rows[0]}
                row["requested_defer"] = f
                row["accuracy_std"] = statistics.stdev([v["accuracy"] for v in rows]) if len(rows)>1 else 0
                row["paired_accuracy_delta_vs_base"] = avg([v["accuracy"] - r["base_accuracy"] for v,r in zip(rows,runs)])
                entry[protocol].append(row)
        if "aurc" in policies[0]:
            entry["aurc"] = avg([p["aurc"] for p in policies])
        if "task_error_calibration" in policies[0]:
            entry["task_error_calibration"] = {k: avg([p["task_error_calibration"][k] for p in policies])
                                                 for k in policies[0]["task_error_calibration"]}
        result["policies"][name] = entry
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--output", default="results/selective_routing.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    splits = fresh_splits()
    runs = []
    for seed in range(args.seeds):
        r = run_seed(seed, args.epochs, splits)
        runs.append(r)
        print(f"seed {seed}: top1 {r['base_accuracy']:.3f}, fallback {r['fallback_accuracy']:.3f}, purity {r['aligned_purity']:.3f}", flush=True)
    summary = summarize(runs)
    out = Path(args.output)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps({"protocol": "fresh-v3", "split_seed": 2027, "split_sizes": [len(s) for s in splits],
                               "seeds": args.seeds, "epochs": args.epochs, "torch":torch.__version__,
                               "budgets": BUDGETS, "summary": summary, "runs": runs}, indent=2))
    print("wrote", out)
    for name, row in summary["policies"].items():
        p = row["matched"][2]
        print(f"{name:<20} accuracy@25%={p['accuracy']:.3f} risk={p['risk']:.3f} AURC={row.get('aurc')}")


if __name__ == "__main__":
    main()
