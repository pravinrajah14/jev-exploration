import torch

from jev_gate.model import MoEModel
from jev_gate.routers import JevStyleGate, StandardGate


def test_forward_shapes():
    model = MoEModel(vocab_size=12, num_experts=4, router_factory=StandardGate, seq_len=8, d_model=16, expert_hidden=32)
    input_ids = torch.randint(0, 12, (5, 8))
    logits, router_out = model(input_ids)
    assert logits.shape == (5, 12)
    assert router_out.mix_weights.shape == (5, 4)


def test_gradients_flow_to_all_experts_and_router():
    model = MoEModel(vocab_size=12, num_experts=4, router_factory=StandardGate, seq_len=8, d_model=16, expert_hidden=32)
    input_ids = torch.randint(0, 12, (5, 8))
    logits, _ = model(input_ids)
    loss = logits.sum()
    loss.backward()
    assert model.router.linear.weight.grad is not None
    for expert in model.experts:
        assert expert.net[0].weight.grad is not None


def test_works_with_jev_gate_too():
    model = MoEModel(vocab_size=12, num_experts=4, router_factory=JevStyleGate, seq_len=8, d_model=16, expert_hidden=32)
    input_ids = torch.randint(0, 12, (3, 8))
    logits, router_out = model(input_ids)
    assert logits.shape == (3, 12)
    assert router_out.mix_weights.shape == (3, 4)


def test_encode_matches_forwards_internal_pooling():
    model = MoEModel(vocab_size=12, num_experts=4, router_factory=StandardGate, seq_len=8, d_model=16, expert_hidden=32)
    input_ids = torch.randint(0, 12, (2, 8))
    model.eval()
    with torch.no_grad():
        h_direct = model.encode(input_ids)
        _, router_out = model(input_ids)
        expected_router_out = model.router(h_direct)
    assert torch.allclose(router_out.mix_weights, expected_router_out.mix_weights)
