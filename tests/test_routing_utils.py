import pytest
import torch

from jev_gate.routing_utils import apply_top_k, load_balancing_loss


def test_apply_top_k_zeros_non_selected_and_renormalizes():
    mix_weights = torch.tensor([[0.1, 0.6, 0.2, 0.1], [0.4, 0.1, 0.1, 0.4]])
    hard, mask = apply_top_k(mix_weights, top_k=1)
    # example 0: expert 1 has the highest weight (0.6)
    assert mask[0].tolist() == [False, True, False, False]
    assert torch.allclose(hard[0], torch.tensor([0.0, 1.0, 0.0, 0.0]))
    # example 1: tie between experts 0 and 3 -- topk picks the first by index
    assert mask[1][0] or mask[1][3]
    assert hard[1].sum().item() == 1.0


def test_apply_top_k_2_keeps_two_and_renormalizes_their_relative_weight():
    mix_weights = torch.tensor([[0.1, 0.4, 0.2, 0.3]])
    hard, mask = apply_top_k(mix_weights, top_k=2)
    assert mask.tolist() == [[False, True, False, True]]  # experts 1 (0.4) and 3 (0.3)
    # relative proportion between the two kept experts must be preserved: 0.4:0.3 == 4:3
    kept = hard[0][mask[0]]
    assert torch.allclose(kept / kept.sum(), torch.tensor([0.4, 0.3]) / 0.7, atol=1e-5)


def test_apply_top_k_skips_truncation_for_abstained_examples():
    mix_weights = torch.tensor([[0.25, 0.25, 0.25, 0.25], [0.7, 0.1, 0.1, 0.1]])
    abstained = torch.tensor([True, False])
    hard, mask = apply_top_k(mix_weights, top_k=1, abstained=abstained)
    # abstained example (row 0) keeps its full uniform distribution unchanged
    assert torch.allclose(hard[0], mix_weights[0])
    assert mask[0].all()  # counted as "selecting everything" for the aux loss
    # non-abstained example (row 1) gets truncated normally
    assert mask[1].tolist() == [True, False, False, False]
    assert hard[1][0].item() == 1.0


def test_load_balancing_loss_is_minimized_at_perfect_balance():
    # 4 experts, each selected by exactly 1/4 of a batch of 8, soft probs also uniform.
    n, k = 8, 4
    selected_mask = torch.zeros(n, k, dtype=torch.bool)
    for i in range(n):
        selected_mask[i, i % k] = True
    soft = torch.full((n, k), 1.0 / k)
    loss = load_balancing_loss(soft, selected_mask, num_experts=k)
    assert loss.item() == pytest.approx(1.0, abs=1e-5)


def test_load_balancing_loss_is_maximized_at_full_collapse():
    n, k = 8, 4
    selected_mask = torch.zeros(n, k, dtype=torch.bool)
    selected_mask[:, 0] = True  # every example routes to expert 0
    soft = torch.zeros(n, k)
    soft[:, 0] = 1.0
    loss = load_balancing_loss(soft, selected_mask, num_experts=k)
    assert loss.item() == pytest.approx(float(k), abs=1e-5)
