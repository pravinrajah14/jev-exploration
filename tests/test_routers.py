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
