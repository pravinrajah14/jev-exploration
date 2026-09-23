"""Fast end-to-end check that training actually reduces loss and produces
sane metrics, for both router variants -- tiny data/epochs, CPU-forced so
it's fast and deterministic in CI."""

from jev_gate.trainer import train_router


SMOKE_CONFIG = dict(epochs=8, n_train=800, n_val=100, n_test=100, device="cpu")


def test_standard_gate_trains_and_loss_decreases():
    result = train_router("standard", seed=0, **SMOKE_CONFIG)
    assert result.train_losses[-1] < result.train_losses[0]
    assert result.test_accuracy > 0.25  # 1/12 random-chance floor is ~0.083; this config reliably clears it with margin
    assert 0.0 <= result.expert_purity <= 1.0
    assert result.abstain_rate == 0.0  # StandardGate never abstains


def test_jev_gate_trains_and_calibrates():
    result = train_router("jev", seed=0, **SMOKE_CONFIG)
    assert result.train_losses[-1] < result.train_losses[0]
    assert result.test_accuracy > 0.25
    assert 0.0 <= result.abstain_rate <= 1.0
    assert result.temperature > 0
    assert 0.0 <= result.ece <= 1.0


def test_standard_calibrated_trains_and_calibrates():
    result = train_router("standard_calibrated", seed=0, **SMOKE_CONFIG)
    assert result.train_losses[-1] < result.train_losses[0]
    assert result.test_accuracy > 0.25
    assert result.abstain_rate == 0.0  # no abstain option, same as plain standard
    assert result.temperature != 1.0  # calibration actually ran
    assert 0.0 <= result.ece <= 1.0


def test_jev_decoupled_trains_and_calibrates():
    result = train_router("jev_decoupled", seed=0, **SMOKE_CONFIG)
    assert result.train_losses[-1] < result.train_losses[0]
    assert result.test_accuracy > 0.25
    assert 0.0 <= result.abstain_rate <= 1.0
    assert result.temperature != 1.0
    assert 0.0 <= result.ece <= 1.0


def test_hard_top1_routing_trains_end_to_end():
    result = train_router("standard", seed=0, top_k=1, **SMOKE_CONFIG)
    assert result.train_losses[-1] < result.train_losses[0]
    assert result.test_accuracy > 0.25
    assert result.top_k == 1
    assert 1.0 - 1e-4 <= result.final_aux_loss <= 4.0 + 1e-4  # Switch-style loss range for 4 experts


def test_hard_routing_combines_with_decoupled_calibration():
    """The actual compound question this project is testing: does hard
    routing work together with jev_decoupled's calibration fix, or does it
    break something about the abstain/calibration machinery."""
    result = train_router("jev_decoupled", seed=0, top_k=1, **SMOKE_CONFIG)
    assert result.train_losses[-1] < result.train_losses[0]
    assert result.test_accuracy > 0.25
    assert result.temperature != 1.0  # calibration still ran
    assert 0.0 <= result.ece <= 1.0
    assert 0.0 <= result.abstain_rate <= 1.0


def test_unknown_router_name_rejected():
    import pytest
    with pytest.raises(ValueError):
        train_router("not-a-real-router", epochs=1, n_train=10, n_val=10, n_test=10)
