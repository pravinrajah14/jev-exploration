import torch

from jev_gate.routers import JevStyleGate, StandardGate


def test_standard_gate_output_shapes_and_sums_to_one():
    gate = StandardGate(hidden_dim=16, num_experts=4)
    h = torch.randn(8, 16)
    out = gate(h)
    assert out.mix_weights.shape == (8, 4)
    assert torch.allclose(out.mix_weights.sum(dim=-1), torch.ones(8), atol=1e-5)
    assert out.top_expert.shape == (8,)
    assert not out.abstained.any()


def test_jev_gate_output_shapes_and_sums_to_one():
    gate = JevStyleGate(hidden_dim=16, num_experts=4)
    h = torch.randn(8, 16)
    out = gate(h)
    assert out.mix_weights.shape == (8, 4)
    assert torch.allclose(out.mix_weights.sum(dim=-1), torch.ones(8), atol=1e-5)


def test_jev_gate_abstains_fall_back_to_uniform_mixture():
    gate = JevStyleGate(hidden_dim=4, num_experts=3)
    # Force the "unsure" logit to dominate by hand-setting weights: unsure
    # column gets a large bias, expert columns near zero.
    with torch.no_grad():
        gate.linear.weight.zero_()
        gate.linear.bias.zero_()
        gate.linear.bias[-1] = 10.0  # unsure column
    h = torch.zeros(5, 4)
    out = gate(h)
    assert out.abstained.all()
    expected_uniform = torch.full((5, 3), 1.0 / 3)
    assert torch.allclose(out.mix_weights, expected_uniform, atol=1e-4)


def test_fit_temperature_reduces_nll_on_a_learnable_split():
    torch.manual_seed(0)
    gate = JevStyleGate(hidden_dim=8, num_experts=3)
    # Hidden states with a real (if noisy) linear relationship to rule_id,
    # so there's something for temperature scaling to actually calibrate
    # against -- not just fitting to pure noise.
    n = 200
    rule_id = torch.randint(0, 3, (n,))
    h = torch.randn(n, 8) * 0.1
    h[torch.arange(n), rule_id] += 3.0  # bias each example toward its rule's dim

    import torch.nn.functional as F
    with torch.no_grad():
        pre_logits = gate.linear(h)[:, :3]
    pre_nll = F.cross_entropy(pre_logits, rule_id).item()

    gate.fit_temperature(h, rule_id, steps=100)

    with torch.no_grad():
        post_logits = gate.linear(h)[:, :3] / gate.temperature
    post_nll = F.cross_entropy(post_logits, rule_id).item()

    assert post_nll <= pre_nll + 1e-4
    assert gate.temperature.item() > 0


def test_fit_temperature_does_not_change_argmax_predictions():
    """Temperature scaling is supposed to only reshape confidence, never
    which expert wins -- a real property to check, since a bug that lets it
    change argmax would mean it's silently doing more than calibration."""
    torch.manual_seed(1)
    gate = JevStyleGate(hidden_dim=6, num_experts=4)
    h = torch.randn(50, 6)
    rule_id = torch.randint(0, 4, (50,))

    with torch.no_grad():
        pre_argmax = gate.linear(h)[:, :4].argmax(dim=-1)

    gate.fit_temperature(h, rule_id, steps=50)

    with torch.no_grad():
        post_argmax = (gate.linear(h)[:, :4] / gate.temperature).argmax(dim=-1)

    assert torch.equal(pre_argmax, post_argmax)


def test_standard_gate_fit_temperature_reduces_nll():
    torch.manual_seed(0)
    gate = StandardGate(hidden_dim=8, num_experts=3)
    n = 200
    rule_id = torch.randint(0, 3, (n,))
    h = torch.randn(n, 8) * 0.1
    h[torch.arange(n), rule_id] += 3.0

    import torch.nn.functional as F
    with torch.no_grad():
        pre_nll = F.cross_entropy(gate.linear(h), rule_id).item()

    gate.fit_temperature(h, rule_id, steps=100)

    with torch.no_grad():
        post_nll = F.cross_entropy(gate.linear(h) / gate.temperature, rule_id).item()

    assert post_nll <= pre_nll + 1e-4
    assert gate.temperature.item() > 0


def test_decoupled_gate_routing_decisions_are_temperature_invariant():
    """The whole point of decouple=True: fitting a large/small temperature
    must not change which expert wins or whether the gate abstains --
    dividing every logit by the same positive constant can't change an
    argmax or a pairwise >-comparison. If this ever fails, decoupling is
    broken and confidence would be reported for a different decision than
    the one actually made."""
    torch.manual_seed(2)
    gate = JevStyleGate(hidden_dim=6, num_experts=4, decouple=True)
    h = torch.randn(30, 6)

    with torch.no_grad():
        out_before = gate(h)
        gate.temperature.fill_(0.01)  # extreme temperature
        out_after = gate(h)

    assert torch.equal(out_before.top_expert, out_after.top_expert)
    assert torch.equal(out_before.abstained, out_after.abstained)
    assert torch.allclose(out_before.mix_weights, out_after.mix_weights, atol=1e-5)
    # But the *reported confidence* is free to change with temperature --
    # that's the entire mechanism decoupling is supposed to isolate.
    assert not torch.allclose(out_before.confidence, out_after.confidence, atol=1e-4)


def test_coupled_gate_mixture_does_change_with_temperature():
    """Sanity check on the *other* side of the comparison: decouple=False
    (the original "jev" config) should NOT be temperature-invariant --
    confirming the two configs are actually behaviorally different, not
    just differently named."""
    torch.manual_seed(2)
    gate = JevStyleGate(hidden_dim=6, num_experts=4, decouple=False).eval()
    h = torch.randn(30, 6)

    with torch.no_grad():
        out_before = gate(h)
        gate.temperature.fill_(0.01)
        out_after = gate(h)

    assert not torch.allclose(out_before.mix_weights, out_after.mix_weights, atol=1e-3)


def test_deferral_does_not_change_meaning_of_expert_confidence():
    gate = JevStyleGate(4, 3, decouple=True)
    h = torch.zeros(2, 4)
    with torch.no_grad():
        gate.linear.weight.zero_()
        gate.linear.bias.copy_(torch.tensor([2., 1., 0., -100.]))
        commit = gate(h)
        gate.linear.bias[-1] = 100.
        defer = gate(h)
    assert not commit.abstained.any() and defer.abstained.all()
    assert torch.equal(commit.confidence, defer.confidence)
    assert torch.equal(commit.top_expert, defer.top_expert)


def test_validation_fit_does_not_change_expert_weights():
    gate = JevStyleGate(4, 3)
    h = torch.randn(30, 4)
    labels = torch.arange(30) % 3
    before = gate.linear.weight[:3].detach().clone()
    gate.fit_abstention(h, labels, steps=10)
    assert torch.equal(before, gate.linear.weight[:3])
