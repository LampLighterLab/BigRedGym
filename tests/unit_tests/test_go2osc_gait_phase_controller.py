import math
from types import SimpleNamespace

import pytest
import torch

from gym.envs.go2.gait_phase_controller import (
    GAIT_OFFSETS,
    GaitPhaseController,
    RandomizedGaitPhaseController,
    has_continuous_stance,
)
from gym.envs.go2.go2osc_config import Go2OscCfg
from scripts.play import install_gait_keyboard


def test_phase_rate_controller_converges_and_stays_in_policy_range():
    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        phase=torch.tensor([[0.0, 2.0, 4.0, 1.0], [1.0, 5.0, 0.0, 3.0]]),
    )
    controller = GaitPhaseController(env, gait="trot", frequency_hz=2.0)
    for _ in range(500):
        rate = controller.rate(env.phase, torch.full_like(env.phase, 2.0))
        assert torch.all((rate >= 1.0) & (rate <= 3.0))
        env.phase = (env.phase + 2 * math.pi * rate * 0.01).remainder(2 * math.pi)
        controller.advance(0.01)
    desired = controller.reference_phase[:, None] + env.phase.new_tensor(GAIT_OFFSETS["trot"])
    error = torch.atan2(torch.sin(desired - env.phase), torch.cos(desired - env.phase))
    assert error.abs().max() < 0.1


def test_gait_change_and_masked_reset():
    env = SimpleNamespace(num_envs=2, device="cpu", phase=torch.zeros(2, 4))
    controller = GaitPhaseController(env)
    controller.advance(0.1)
    previous = controller.reference_phase[1].clone()
    env.phase[0, 0] = 1.3
    controller.reset(torch.tensor([True, False]))
    assert controller.reference_phase[0] == pytest.approx(1.3)
    assert controller.reference_phase[1] == previous
    controller.set_gait("walk")
    controller.set_frequency(2.3)
    assert controller.gait == "walk" and controller.frequency_hz == 2.3
    with pytest.raises(ValueError):
        controller.set_frequency(3.5)


def test_viewer_keys_change_gait_and_frequency_without_swallowing_teleop():
    forwarded = []
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        phase=torch.zeros(1, 4),
        _backend=SimpleNamespace(_viewer_key_callback=forwarded.append),
    )
    env._update_oscillator_observations = lambda: None
    env.gait_phase_controller = GaitPhaseController(env)
    install_gait_keyboard(env)
    env._backend._viewer_key_callback(ord("2"))
    env._backend._viewer_key_callback(ord("]"))
    env._backend._viewer_key_callback(ord("I"))
    assert env.gait_phase_controller.gait == "walk"
    assert env.gait_phase_controller.frequency_hz == pytest.approx(2.1)
    assert forwarded == [ord("I")]


def test_training_controller_samples_gaits_and_changes_rates_without_phase_jumps():
    torch.manual_seed(7)
    count = 64
    env = SimpleNamespace(
        num_envs=count,
        device="cpu",
        dt=0.02,
        cfg=Go2OscCfg(),
        phase=2 * math.pi * torch.rand(count, 4),
    )
    controller = RandomizedGaitPhaseController(env)
    controller.reset(torch.ones(count, dtype=torch.bool))
    assert torch.allclose(
        controller.offsets,
        (env.phase - env.phase[:, :1]).remainder(2 * math.pi),
    )
    assert controller.frequency_hz.min() >= 1.5
    assert controller.frequency_hz.max() <= 2.5
    assert controller.rate_bias.abs().max() <= 0.15
    assert controller.rate(env.phase, torch.full_like(env.phase, 2.0)).min() >= 1.0
    assert controller.rate(env.phase, torch.full_like(env.phase, 2.0)).max() <= 3.0

    initial_offsets = controller.offsets.clone()
    initial_frequencies = controller.frequency_hz.clone()
    for _ in range(310):
        previous_phase = env.phase.clone()
        controller.after_control_step()
        assert torch.equal(env.phase, previous_phase)  # transitions adjust rates only
    assert (controller.offsets != initial_offsets).any()
    assert has_continuous_stance(controller.offsets).all()
    assert (controller.frequency_hz != initial_frequencies).any()
    assert controller.mpc_rate_delta.abs().max() <= 0.3

    before = controller.frequency_hz.clone()
    mask = torch.zeros(count, dtype=torch.bool)
    mask[0] = True
    controller.reset(mask)
    assert torch.equal(controller.frequency_hz[1:], before[1:])
