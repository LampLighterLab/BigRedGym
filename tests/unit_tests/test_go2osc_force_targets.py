"""Shared vertical amplitude and signed horizontal-force objectives."""
import math
from types import SimpleNamespace

import pytest
import torch

from gym.envs.go2.go2osc import Go2Osc
from go2_deploy.custom_implementation.force_profile import forward_force_target
from gym.envs.go2.go2_oscillators import desired_force
from gym.envs.go2.go2osc_config import Go2OscCfg, Go2OscRunnerCfg


def test_peak_randomization_and_observation_contract():
    torch.manual_seed(7)
    cfg = Go2OscCfg()
    env = SimpleNamespace(cfg=cfg, num_envs=64, device="cpu", dt=0.02,
        episode_length_buf=torch.zeros(64, dtype=torch.long),
        peak_force_command=torch.zeros(64, 1),
        next_force_resample_step=torch.zeros(64, dtype=torch.long))
    mask = torch.ones(64, dtype=torch.bool)
    Go2Osc._resample_peak_force(env, mask, initialize=True)
    low, high = cfg.peak_force_training.range
    assert env.peak_force_command.min() >= low
    assert env.peak_force_command.max() <= high
    initial = env.peak_force_command.clone()
    env.episode_length_buf.fill_(10)
    Go2Osc._resample_peak_force(env, mask)
    assert (env.peak_force_command - initial).abs().max() <= cfg.peak_force_training.command_step + 1e-6
    assert (env.next_force_resample_step == 20).all()
    phase = torch.tensor([[1.5 * math.pi, math.pi / 2, math.pi, 1.5 * math.pi]])
    target = desired_force(phase, env.peak_force_command)
    torch.testing.assert_close(target[:, 0], env.peak_force_command[:, 0])
    torch.testing.assert_close(target[:, 0], target[:, 3])
    assert (target[:, 1] == 0).all()
    assert "peak_force_command" in Go2OscRunnerCfg.actor.obs
    assert "target_force_vector" not in Go2OscRunnerCfg.actor.obs
    assert "commands" not in Go2OscRunnerCfg.actor.obs


def force_task():
    return SimpleNamespace(cfg=Go2OscCfg(), num_envs=1,
        _backend=SimpleNamespace(link_mass=torch.ones(1, 1)),
        contact_forces=torch.tensor([[[0.4905, 0.0, 2.4525]] * 4]),
        feet_indices=torch.arange(4), base_quat=torch.tensor([[0., 0., 0., 1.]]),
        phase=torch.full((1, 4), 1.5 * math.pi),
        reward_phase_frequency=torch.ones(1, 4),
        measured_grf=torch.full((1, 4), 0.25), reward_target_grf=torch.full((1, 4), 0.25))


def test_fixed_peak_reward_matches_magnitude_and_penalizes_both_error_directions():
    task = force_task()
    reward = lambda: Go2Osc._reward_force_forward_tracking(task).item()
    assert reward() == pytest.approx(0, abs=1e-7)
    task.contact_forces[:, :, 0] = 0
    assert reward() == pytest.approx(-0.5, abs=1e-6)
    task.contact_forces[:, :, 0] = 0.981  # twice the target, same sign
    assert reward() == pytest.approx(-0.5, abs=1e-6)
    task.contact_forces[:, :, 0] = -0.4905
    assert reward() == pytest.approx(-1.5)
    task.reward_phase_frequency.neg_()
    assert reward() == pytest.approx(0, abs=1e-7)
    task.reward_phase_frequency.zero_()
    assert reward() == pytest.approx(-0.5, abs=1e-6)
    task.contact_forces[:, :, 0] = 0
    assert reward() == pytest.approx(0)
    task.phase.fill_(math.pi / 2)
    task.reward_phase_frequency.fill_(1)
    assert reward() == pytest.approx(0)
    task.contact_forces.fill_(1e30)
    assert math.isfinite(reward())


def test_fixed_waveform_peak_direction_and_rate_magnitude_independence():
    phase = torch.tensor([[1.5 * math.pi, 1.5 * math.pi, math.pi / 2, 1.5 * math.pi]])
    rate = torch.tensor([[0.1, -2.5, 1., 0.]])
    torch.testing.assert_close(forward_force_target(phase, rate),
                               torch.tensor([[0.05, -0.05, 0., 0.]]))
    torch.testing.assert_close(forward_force_target(phase, rate),
                               forward_force_target(phase, rate * 2))


def test_heading_direction_and_vertical_reward():
    task = force_task()
    expected = Go2Osc._reward_force_forward_tracking(task)
    task.base_quat = torch.tensor([[0., 0., math.sin(math.pi / 4), math.cos(math.pi / 4)]])
    task.contact_forces[:, :, 0] = 0
    task.contact_forces[:, :, 1] = 0.4905
    torch.testing.assert_close(Go2Osc._reward_force_forward_tracking(task), expected)
    assert Go2Osc._reward_force_vertical_tracking(task).item() == 0
    task.measured_grf += 0.1
    assert Go2Osc._reward_force_vertical_tracking(task).item() == pytest.approx(-0.01)


def test_drift_penalties_ignore_forward_speed():
    task = SimpleNamespace(base_lin_vel=torch.tensor([[2., -0.3, 0.]]),
                           base_ang_vel=torch.tensor([[0., 0., -0.4]]))
    assert Go2Osc._reward_lateral_drift(task).item() == pytest.approx(-0.09)
    assert Go2Osc._reward_yaw_drift(task).item() == pytest.approx(-0.16)


def test_reward_uses_executed_commands_after_next_command_changes():
    task = force_task()
    task.phase_frequency = -torch.ones(1, 4)  # next interval reverses
    task.target_grf = torch.zeros(1, 4)       # next interval changes amplitude
    assert Go2Osc._reward_force_forward_tracking(task).item() == pytest.approx(0, abs=1e-7)
    assert Go2Osc._reward_force_vertical_tracking(task).item() == 0


def test_vertical_support_shares_load_and_fades_near_swing():
    task = force_task()
    task.phase = torch.tensor([
        [1.5 * math.pi, 1.5 * math.pi, math.pi / 2, math.pi / 2],
        [math.pi + 0.1, math.pi / 2, math.pi / 2, math.pi / 2],
        [math.pi / 2] * 4,
    ])
    task._force_profile_phase = lambda: task.phase
    executed_peak = task.cfg.osc.amplitude * torch.tensor([[1.1], [1.0], [1.0]])
    task.reward_target_grf = desired_force(task.phase, executed_peak)
    task.peak_force_command = torch.zeros_like(executed_peak)
    task.measured_grf = torch.tensor([
        [0.55, 0.55, 0.0, 0.0],
        [2 * math.sin(0.1), 0.0, 0.0, 0.0],
        [0.0] * 4,
    ])
    reward = Go2Osc._reward_force_vertical_support(task)
    torch.testing.assert_close(reward, torch.zeros_like(reward))
    task.measured_grf[0, 2] = 0.2
    assert Go2Osc._reward_force_vertical_support(task)[0].item() == pytest.approx(-0.01)


def impulse_task():
    task = force_task()
    task.dt = 0.02
    task.cfg = SimpleNamespace(control=SimpleNamespace(decimation=4))
    task.impulse_window_steps = 50
    task.impulse_history_index = 0
    task.forward_impulse_error_history = torch.zeros(1, 50, 4)
    task.forward_impulse_error = torch.zeros(1, 4)
    task.target_forward_grf = torch.full((1, 4), 0.05)
    return task


def test_impulse_window_integrates_physics_samples_and_expires_old_errors():
    task = impulse_task()
    task.contact_forces[:, :, 0] = 0
    for _ in range(50):
        Go2Osc._update_forward_impulse(task)
    torch.testing.assert_close(task.forward_impulse_error, torch.full((1, 4), -0.0125))
    assert Go2Osc._reward_forward_impulse_tracking(task).item() == pytest.approx(-0.5, abs=1e-6)
    task.contact_forces[:, :, 0] = 0.4905
    for _ in range(50):
        Go2Osc._update_forward_impulse(task)
    torch.testing.assert_close(task.forward_impulse_error, torch.zeros(1, 4), atol=1e-7, rtol=0)


def test_impulse_tracks_net_error_per_foot_without_cancelling_between_feet():
    task = impulse_task()
    # Same net whole-body force as requested, but incorrect force allocation.
    task.contact_forces[:, 0, 0] = 0
    task.contact_forces[:, 1, 0] = 0.981
    for _ in range(50):
        Go2Osc._update_forward_impulse(task)
    assert task.forward_impulse_error.sum().abs() < 1e-7
    assert Go2Osc._reward_forward_impulse_tracking(task).item() == pytest.approx(-0.25, abs=1e-6)
