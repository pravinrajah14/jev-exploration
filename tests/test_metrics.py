import pytest
import torch

from jev_gate.metrics import best_expert_alignment, expected_calibration_error


def test_best_expert_alignment_finds_a_perfect_permutation():
    # rule 0 always goes to expert 2, rule 1 -> expert 0, etc: a clean permutation.
    rule_id = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    top_expert = torch.tensor([2, 2, 0, 0, 3, 3, 1, 1])
    alignment, purity = best_expert_alignment(top_expert, rule_id, num_experts=4, num_rules=4)
    assert purity == 1.0
    assert alignment == {0: 2, 1: 0, 2: 3, 3: 1}


def test_best_expert_alignment_with_noise_finds_best_not_perfect():
    rule_id = torch.tensor([0, 0, 0, 1, 1, 1])
    top_expert = torch.tensor([0, 0, 1, 1, 1, 1])  # rule 0 mostly -> expert 0, rule 1 -> expert 1
    alignment, purity = best_expert_alignment(top_expert, rule_id, num_experts=2, num_rules=2)
    assert alignment == {0: 0, 1: 1}
    assert purity == pytest.approx(5 / 6, abs=1e-6)


def test_ece_zero_when_confidence_matches_accuracy_exactly():
    # 10 examples at confidence 0.7, exactly 7 correct -> perfectly calibrated bucket.
    confidence = torch.tensor([0.7] * 10)
    correct = torch.tensor([True] * 7 + [False] * 3)
    ece, table = expected_calibration_error(confidence, correct, n_bins=10)
    assert ece == pytest.approx(0.0, abs=1e-6)
    assert len(table) == 1


def test_ece_high_when_overconfident():
    # Always 95% confident but only right half the time -- should show up clearly.
    confidence = torch.tensor([0.95] * 20)
    correct = torch.tensor([True] * 10 + [False] * 10)
    ece, _ = expected_calibration_error(confidence, correct, n_bins=10)
    assert ece > 0.4
