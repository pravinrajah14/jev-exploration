"""Fast end-to-end check that training actually reduces loss and produces
sane metrics, for both router variants -- tiny data/epochs, CPU-forced so
it's fast and deterministic in CI."""

from jev_gate.trainer import train_router


SMOKE_CONFIG = dict(epochs=8, n_train=800, n_val=100, n_test=100, device="cpu")


def test_standard_gate_trains_and_loss_decreases():
    result = train_router("standard", seed=0, **SMOKE_CONFIG)
    assert result.train_losses[-1] < result.train_losses[0]
    assert 0.0 <= result.test_accuracy <= 1.0  # smoke test, not a benchmark
    assert 0.0 <= result.expert_purity <= 1.0
    assert result.abstain_rate == 0.0  # StandardGate never abstains


def test_jev_gate_trains_and_calibrates():
    result = train_router("jev", seed=0, **SMOKE_CONFIG)
    assert result.train_losses[-1] < result.train_losses[0]
    assert 0.0 <= result.test_accuracy <= 1.0  # smoke test, not a benchmark
    assert 0.0 <= result.abstain_rate <= 1.0
    assert result.temperature > 0
    assert 0.0 <= result.ece <= 1.0


def test_standard_calibrated_trains_and_calibrates():
    result = train_router("standard_calibrated", seed=0, **SMOKE_CONFIG)
    assert result.train_losses[-1] < result.train_losses[0]
    assert 0.0 <= result.test_accuracy <= 1.0  # smoke test, not a benchmark
    assert result.abstain_rate == 0.0  # no abstain option, same as plain standard
    assert result.temperature != 1.0  # calibration actually ran
    assert 0.0 <= result.ece <= 1.0


def test_jev_decoupled_trains_and_calibrates():
    result = train_router("jev_decoupled", seed=0, **SMOKE_CONFIG)
    assert result.train_losses[-1] < result.train_losses[0]
    assert 0.0 <= result.test_accuracy <= 1.0  # smoke test, not a benchmark
    assert 0.0 <= result.abstain_rate <= 1.0
    assert result.temperature != 1.0
    assert 0.0 <= result.ece <= 1.0


def test_hard_top1_routing_trains_end_to_end():
    result = train_router("standard", seed=0, top_k=1, **SMOKE_CONFIG)
    assert result.train_losses[-1] < result.train_losses[0]
    assert 0.0 <= result.test_accuracy <= 1.0  # smoke test, not a benchmark
    assert result.top_k == 1
    assert 0.0 <= result.final_aux_loss <= 4.0 + 1e-4


def test_hard_routing_combines_with_decoupled_calibration():
    """The actual compound question this project is testing: does hard
    routing work together with jev_decoupled's calibration fix, or does it
    break something about the abstain/calibration machinery."""
    result = train_router("jev_decoupled", seed=0, top_k=1, **SMOKE_CONFIG)
    assert result.train_losses[-1] < result.train_losses[0]
    assert 0.0 <= result.test_accuracy <= 1.0  # smoke test, not a benchmark
    assert result.temperature != 1.0  # calibration still ran
    assert 0.0 <= result.ece <= 1.0
    assert 0.0 <= result.abstain_rate <= 1.0


def test_unknown_router_name_rejected():
    import pytest
    with pytest.raises(ValueError):
        train_router("not-a-real-router", epochs=1, n_train=10, n_val=10, n_test=10)


def test_decoupled_standard_preserves_task_accuracy_and_alignment():
    plain = train_router("standard", seed=1, **SMOKE_CONFIG)
    calibrated = train_router("standard_decoupled", seed=1, **SMOKE_CONFIG)
    assert plain.test_accuracy == calibrated.test_accuracy
    assert plain.expert_alignment == calibrated.expert_alignment
    assert plain.train_losses == calibrated.train_losses


def test_defer_metrics_and_actual_expert_count():
    result = train_router("jev_decoupled", seed=1, top_k=1, **SMOKE_CONFIG)
    assert abs(result.mean_experts_executed - (1 + 3 * result.abstain_rate)) < 1e-5
    if result.abstain_rate == 1:
        assert result.committed_ece is None
    else:
        assert 0 <= result.committed_ece <= 1
    if result.abstain_rate == 0:
        assert result.deferred_task_accuracy is None


def test_hard_standard_temperature_variants_share_training():
    plain = train_router("standard", seed=1, top_k=1, **SMOKE_CONFIG)
    coupled = train_router("standard_calibrated", seed=1, top_k=1, **SMOKE_CONFIG)
    decoupled = train_router("standard_decoupled", seed=1, top_k=1, **SMOKE_CONFIG)
    assert plain.train_losses == coupled.train_losses == decoupled.train_losses
    assert plain.test_accuracy == coupled.test_accuracy == decoupled.test_accuracy
