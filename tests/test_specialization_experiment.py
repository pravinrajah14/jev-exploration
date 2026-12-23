import torch

from experiments.specialization import (
    _forward_training,
    build_model,
    dispatch,
    summarize_test,
)


def test_dispatch_matches_forced_expert_reference_and_executes_single_expert():
    torch.manual_seed(11)
    model = build_model().eval()
    h = torch.randn(8, 32)
    route = torch.arange(len(h)) % len(model.experts)
    rows = [0] * len(model.experts)
    hooks = [
        expert.register_forward_hook(lambda _, args, output, i=i: rows.__setitem__(i, len(args[0])))
        for i, expert in enumerate(model.experts)
    ]
    with torch.no_grad():
        out = dispatch(model, h, route)
    for hook in hooks:
        hook.remove()
    with torch.no_grad():
        expected = torch.cat([model.output_head(model.experts[r](h[i:i+1])) for i, r in enumerate(route)])
    torch.testing.assert_close(out, expected)
    assert rows == [2] * len(model.experts)


def test_rule_supervision_is_training_only_and_task_only_ignores_rule_id():
    model = build_model().eval()
    ids = torch.randint(0, 64, (8, 8))
    rules = torch.arange(8) % 4
    logits_a, loss_a = _forward_training(model, ids, rules, "task_only")
    logits_b, loss_b = _forward_training(model, ids, (rules + 1) % 4, "task_only")
    torch.testing.assert_close(logits_a, logits_b)
    torch.testing.assert_close(loss_a, loss_b)
    # Supervised loss is intentionally label dependent; dispatch chosen by
    # learned gate, not rule ID, until the explicit oracle_train condition.
    logits_a, _ = _forward_training(model, ids, rules, "rule_supervised")
    logits_b, _ = _forward_training(model, ids, (rules + 1) % 4, "rule_supervised")
    torch.testing.assert_close(logits_a, logits_b)


def test_functional_assignment_is_frozen_on_training_data(monkeypatch):
    import experiments.specialization as experiment
    monkeypatch.setattr(experiment, "frozen_probe", lambda *args: 0.25)
    rules = torch.arange(4)
    y = torch.zeros(4, dtype=torch.long)
    top = rules.clone()
    h = torch.zeros(4, 32)
    # Training task quality aligns rule r -> expert r. Testing task quality
    # reverses the mapping; a test-fitted assignment would score perfectly.
    train_pred = torch.ones(4, 4, dtype=torch.long)
    train_pred[rules, rules] = 0
    test_pred = torch.ones(4, 4, dtype=torch.long)
    test_pred[rules, 3 - rules] = 0
    result = summarize_test((h, y, rules, top, train_pred),
                            (h, y, rules, top, test_pred), "task_only")
    assert result["functional_alignment"] == list(range(4))
    assert result["train_selected_functional_rule_dispatch_accuracy"] == 0
    assert result["any_expert_correct_ceiling"] == 1
