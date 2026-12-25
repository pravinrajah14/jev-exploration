import torch
from experiments.protocol import fallback_splits, fresh_splits
from experiments.strong_fallback import allowed_fraction, BASE_MAC, COST, policy_metrics, compute_budget_mask
from jev_gate.data import make_splits


def test_new_lockbox_not_in_previous_experiments():
    splits=fallback_splits()
    keys=[{tuple(e.input_ids.tolist()) for e in d.examples} for d in splits]
    assert [len(k) for k in keys]==[4000,500,500,1000]
    assert len(set.union(*keys))==6000
    prior={tuple(e.input_ids.tolist()) for s in range(3) for d in make_splits(s) for e in d.examples}
    prior.update(tuple(e.input_ids.tolist()) for d in fresh_splits() for e in d.examples)
    assert not set.union(*keys[1:]) & prior


def test_macs_and_matched_budget():
    for c in COST.values():
        f=allowed_fraction(1.5,c)
        assert 1+f*c/BASE_MAC<=1.5+1e-6
    assert COST["large_generalist"]>COST["small_generalist"]>COST["uniform"]


def test_policy_uses_signed_fallback_gain():
    row=policy_metrics(torch.tensor([True,True,False,False]),torch.tensor([False,True,True,False]),
        torch.tensor([True,False,False,True]),BASE_MAC)
    assert row["wins"]==row["harms"]==1
    assert row["accuracy"]==.5
    assert row["relative_macs"]==1.5


def test_compute_budget_never_rounds_up():
    scores=torch.arange(7).float()
    selected=compute_budget_mask(scores,1.30,BASE_MAC)
    assert selected.sum().item()==2
