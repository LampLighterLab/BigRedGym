"""Shared vertical amplitude and signed horizontal-force objectives."""
import math
from types import SimpleNamespace

import pytest
import torch

from gym.envs.go2.go2osc import Go2Osc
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
        contact_forces=torch.tensor([[[0.981, 0.0, 2.4525]] * 4]),
        feet_indices=torch.arange(4), base_quat=torch.tensor([[0., 0., 0., 1.]]),
        phase=torch.full((1, 4), 1.5 * math.pi),
        reward_phase_frequency=torch.ones(1, 4),
        measured_grf=torch.full((1, 4), 0.25), reward_target_grf=torch.full((1, 4), 0.25))


def test_direction_reward_positive_negative_zero_swing_and_impulse():
    task = force_task()
    forward = Go2Osc._reward_force_forward_direction(task).item()
    assert 0 < forward <= 1
    task.reward_phase_frequency.neg_()
    assert Go2Osc._reward_force_forward_direction(task).item() == pytest.approx(-forward)
    task.contact_forces[:, :, 0].neg_()
    assert Go2Osc._reward_force_forward_direction(task).item() == pytest.approx(forward)
    task.reward_phase_frequency.zero_()
    assert Go2Osc._reward_force_forward_direction(task).item() == 0
    task.reward_phase_frequency.fill_(1)
    task.phase.fill_(math.pi / 2)
    assert Go2Osc._reward_force_forward_direction(task).item() == 0
    task.phase.fill_(1.5 * math.pi)
    task.contact_forces.fill_(1e30)
    assert Go2Osc._reward_force_forward_direction(task).abs().item() <= 1
    assert torch.isfinite(Go2Osc._vertical_grndforce(task)).all()


def test_heading_direction_and_vertical_reward():
    task = force_task()
    expected = Go2Osc._reward_force_forward_direction(task)
    task.base_quat = torch.tensor([[0., 0., math.sin(math.pi / 4), math.cos(math.pi / 4)]])
    task.contact_forces[:, :, 0] = 0
    task.contact_forces[:, :, 1] = 0.981
    torch.testing.assert_close(Go2Osc._reward_force_forward_direction(task), expected)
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
    assert Go2Osc._reward_force_forward_direction(task).item() > 0
    assert Go2Osc._reward_force_vertical_tracking(task).item() == 0
