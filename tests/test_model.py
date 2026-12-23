import torch

from jev_gate.model import MoEModel
from jev_gate.routers import JevStyleGate, StandardGate


def test_forward_shapes():
    model = MoEModel(vocab_size=12, num_experts=4, router_factory=StandardGate, seq_len=8, d_model=16, expert_hidden=32)
    input_ids = torch.randint(0, 12, (5, 8))
    logits, router_out, aux_loss = model(input_ids)
    assert logits.shape == (5, 12)
    assert router_out.mix_weights.shape == (5, 4)
    assert aux_loss.shape == ()
    assert aux_loss.item() == 0.0  # top_k=None -- no hard routing, no aux loss


def test_gradients_flow_to_all_experts_and_router():
    model = MoEModel(vocab_size=12, num_experts=4, router_factory=StandardGate, seq_len=8, d_model=16, expert_hidden=32)
    input_ids = torch.randint(0, 12, (5, 8))
    logits, _, _ = model(input_ids)
    loss = logits.sum()
    loss.backward()
    assert model.router.linear.weight.grad is not None
    for expert in model.experts:
        assert expert.net[0].weight.grad is not None


def test_works_with_jev_gate_too():
    model = MoEModel(vocab_size=12, num_experts=4, router_factory=JevStyleGate, seq_len=8, d_model=16, expert_hidden=32)
    input_ids = torch.randint(0, 12, (3, 8))
    logits, router_out, _ = model(input_ids)
    assert logits.shape == (3, 12)
    assert router_out.mix_weights.shape == (3, 4)


def test_encode_matches_forwards_internal_pooling():
    model = MoEModel(vocab_size=12, num_experts=4, router_factory=StandardGate, seq_len=8, d_model=16, expert_hidden=32)
    input_ids = torch.randint(0, 12, (2, 8))
    model.eval()
    with torch.no_grad():
        h_direct = model.encode(input_ids)
        _, router_out, _ = model(input_ids)
        expected_router_out = model.router(h_direct)
    assert torch.allclose(router_out.mix_weights, expected_router_out.mix_weights)


def test_invalid_top_k_rejected():
    import pytest
    with pytest.raises(ValueError):
        MoEModel(vocab_size=12, num_experts=4, router_factory=StandardGate, seq_len=8, top_k=0)
    with pytest.raises(ValueError):
        MoEModel(vocab_size=12, num_experts=4, router_factory=StandardGate, seq_len=8, top_k=5)


def test_top_k_1_uses_exactly_one_expert_when_not_abstaining():
    model = MoEModel(
        vocab_size=12, num_experts=4, router_factory=StandardGate, seq_len=8,
        d_model=16, expert_hidden=32, top_k=1,
    )
    input_ids = torch.randint(0, 12, (10, 8))
    model.eval()
    with torch.no_grad():
        _, router_out, aux_loss = model(input_ids)
    # StandardGate never abstains, so every example should have exactly one
    # nonzero mixing weight -- check by reconstructing what the model used
    # internally via the same apply_top_k call.
    from jev_gate.routing_utils import apply_top_k
    hard, mask = apply_top_k(router_out.mix_weights, 1, router_out.abstained)
    assert (mask.sum(dim=-1) == 1).all()
    assert ((hard > 0).sum(dim=-1) == 1).all()
    assert torch.allclose(hard.sum(dim=-1), torch.ones(10), atol=1e-5)
    # A nonnegative bounded balance statistic.
    assert 0.0 <= aux_loss.item() <= 4.0 + 1e-4


def test_gradients_flow_with_hard_routing_too():
    model = MoEModel(
        vocab_size=12, num_experts=4, router_factory=StandardGate, seq_len=8,
        d_model=16, expert_hidden=32, top_k=1,
    )
    input_ids = torch.randint(0, 12, (8, 8))
    logits, _, aux_loss = model(input_ids)
    (logits.sum() + aux_loss).backward()
    assert model.router.linear.weight.grad is not None
    # Not every expert is guaranteed nonzero grad with hard routing (only
    # selected experts get task-loss gradient for a given example), but at
    # least one expert must have received some gradient.
    assert any(e.net[0].weight.grad is not None and e.net[0].weight.grad.abs().sum() > 0 for e in model.experts)


def test_sparse_dispatch_executes_only_selected_expert_rows():
    model = MoEModel(12, 4, StandardGate, 8, top_k=1)
    counts = []
    hooks = [expert.register_forward_hook(lambda module, args, out: counts.append(args[0].shape[0]))
             for expert in model.experts]
    model.eval()
    model(torch.randint(0, 12, (11, 8)))
    for hook in hooks:
        hook.remove()
    assert sum(counts) == 11


def test_top1_task_loss_reaches_router_without_auxiliary_loss():
    torch.manual_seed(15)
    model = MoEModel(12, 4, StandardGate, 8, top_k=1)
    logits, _, _ = model(torch.randint(0, 12, (8, 8)))
    logits.square().mean().backward()
    assert model.router.linear.weight.grad.abs().sum() > 0


def test_sparse_dispatch_matches_dense_masked_reference():
    from jev_gate.routing_utils import apply_top_k
    model = MoEModel(12, 4, JevStyleGate, 8, top_k=2).eval()
    x = torch.randint(0, 12, (9, 8))
    with torch.no_grad():
        h = model.encode(x)
        route = model.router(h)
        w, _ = apply_top_k(route.mix_weights, 2, route.abstained)
        dense = model.output_head((w.unsqueeze(-1) * torch.stack([e(h) for e in model.experts], 1)).sum(1))
        sparse, _, _ = model(x)
    assert torch.allclose(dense, sparse, atol=1e-6)


def test_deferral_does_not_bypass_balance_objective():
    model = MoEModel(12, 4, JevStyleGate, 8, top_k=1).eval()
    x = torch.randint(0, 12, (7, 8))
    with torch.no_grad():
        model.router.linear.bias[-1] = -100.
        _, commit, loss_commit = model(x)
        model.router.linear.bias[-1] = 100.
        _, defer, loss_defer = model(x)
    assert not commit.abstained.any() and defer.abstained.all()
    assert torch.equal(loss_commit, loss_defer)


def test_tied_router_executes_the_expert_used_for_calibration():
    model = MoEModel(12, 4, StandardGate, 8, top_k=1).eval()
    with torch.no_grad():
        model.router.linear.weight.zero_()
        model.router.linear.bias.zero_()
    counts = [0] * 4
    def record(index):
        def hook(_, args, __):
            counts[index] += args[0].shape[0]
        return hook
    handles = [e.register_forward_hook(record(i)) for i, e in enumerate(model.experts)]
    with torch.no_grad():
        _, route, _ = model(torch.randint(0, 12, (5, 8)))
    for handle in handles:
        handle.remove()
    assert route.top_expert.tolist() == [0] * 5
    assert counts == [5, 0, 0, 0]


def test_sparse_deferral_dispatches_all_experts_for_each_deferred_row():
    model = MoEModel(12, 4, JevStyleGate, 8, top_k=1).eval()
    with torch.no_grad():
        model.router.linear.bias[-1] = 100.
    counts = []
    handles = [e.register_forward_hook(lambda _, args, __: counts.append(args[0].shape[0]))
               for e in model.experts]
    with torch.no_grad():
        _, route, _ = model(torch.randint(0, 12, (5, 8)))
    for handle in handles:
        handle.remove()
    assert route.abstained.all()
    assert counts == [5] * 4
