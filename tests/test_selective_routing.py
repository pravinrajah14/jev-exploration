import torch
from experiments.selective_routing import budget_mask, threshold_mask, policy_metrics, aurc, standardize


def test_matched_budget_and_fallback_net_gain():
    scores = torch.tensor([0., 3., 2., 1.])
    base = torch.tensor([True, False, True, False])
    fallback = torch.tensor([False, True, False, True])
    mask = budget_mask(scores, .5)
    assert mask.tolist() == [False, True, True, False]
    row = policy_metrics(mask, base, fallback)
    assert row["accuracy"] == .5
    assert row["risk"] == .5
    assert row["fallback_wins"] == row["fallback_harms"] == 1
    assert row["experts_per_example"] == 2.5


def test_policy_threshold_uses_policy_distribution_not_test_quantile():
    policy = torch.tensor([0., 1., 2., 3.])
    test = torch.tensor([10., 11., 12., 13.])
    assert threshold_mask(policy, test, .5).all()
    assert not threshold_mask(policy, test, 0.).any()
    assert threshold_mask(policy, test, 1.).all()


def test_risk_curve_prefers_correct_predictions_at_low_coverage():
    correct = torch.tensor([True, True, False, False])
    assert aurc(torch.tensor([0.,1.,2.,3.]),correct) < aurc(torch.tensor([3.,2.,1.,0.]),correct)


def test_standardization_does_not_fit_on_test():
    cal, test = standardize(torch.tensor([[0.], [2.]]), torch.tensor([[11.]]))
    assert torch.equal(cal, torch.tensor([[-1.],[1.]]))
    assert test.item() == 10.
