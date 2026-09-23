"""Evaluation metrics that only exist because the synthetic dataset carries
ground-truth rule_id per example -- without it, none of these would be
measurable and we'd be back to eyeballing plausibility.
"""

from __future__ import annotations

from itertools import permutations

import torch
from torch import Tensor


def best_expert_alignment(
    top_expert: Tensor, rule_id: Tensor, num_experts: int, num_rules: int
) -> tuple[dict[int, int], float]:
    """The router is never told which expert index should handle which
    rule -- it's free to assign rule 2 to expert 3, say. This brute-forces
    every rule->expert permutation (num_rules! -- fine for the small K used
    here, not a general-purpose method) and returns the one that maximizes
    agreement with the router's actual top_expert choices, plus that
    agreement rate ("purity": how consistently the router sends each rule's
    examples to one specialist, under the best possible relabeling)."""
    best_perm, best_acc = None, -1.0
    for perm in permutations(range(num_experts), num_rules):
        predicted_for_rule = torch.tensor(perm, device=rule_id.device)[rule_id]
        acc = (predicted_for_rule == top_expert).float().mean().item()
        if acc > best_acc:
            best_acc, best_perm = acc, perm
    return {r: e for r, e in enumerate(best_perm)}, best_acc


def expected_calibration_error(
    confidence: Tensor, correct: Tensor, n_bins: int = 10
) -> tuple[float, list[dict]]:
    """Standard ECE: bins by stated confidence, compares to observed
    accuracy in that bin. `correct` should already encode whatever
    "correct" means for the claim being calibrated (see train.py -- here,
    whether top_expert matches the rule's aligned expert)."""
    n = confidence.shape[0]
    bin_ids = (confidence * n_bins).long().clamp(max=n_bins - 1)
    ece = 0.0
    table = []
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum().item())
        if count == 0:
            continue
        avg_conf = confidence[mask].mean().item()
        acc = correct[mask].float().mean().item()
        weight = count / n
        ece += weight * abs(avg_conf - acc)
        table.append({
            "bucket": f"[{b / n_bins:.1f}, {(b + 1) / n_bins:.1f})",
            "n": count,
            "avg_confidence": round(avg_conf, 3),
            "observed_accuracy": round(acc, 3),
        })
    return ece, table
