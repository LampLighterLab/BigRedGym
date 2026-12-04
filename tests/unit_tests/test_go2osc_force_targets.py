"""Force targets stay observable, bounded, and independent of velocity commands."""

from types import SimpleNamespace

import torch

from gym.envs.go2.go2osc import Go2Osc
from gym.envs.go2.go2osc_config import Go2OscCfg, Go2OscRunnerCfg


def test_force_target_randomization_and_velocity_rewards():
    torch.manual_seed(7)
    cfg = Go2OscCfg()
    env = SimpleNamespace(
        cfg=cfg, num_envs=64, device="cpu", dt=0.02,
        episode_length_buf=torch.zeros(64, dtype=torch.long),
        force_vector_ratios=torch.zeros(64, 4, 3),
        next_force_resample_step=torch.zeros(64, dtype=torch.long),
    )
    Go2Osc._resample_force_vectors(env, torch.ones(64, dtype=torch.bool))
    horizontal = env.force_vector_ratios[:, :, :2]
    assert horizontal.mean(dim=1).abs().max() > 0.05
    assert (horizontal - horizontal.mean(dim=1, keepdim=True)).abs().max() > 0.02
    assert horizontal.norm(dim=-1).max() <= cfg.force_vector_training.horizontal_ratio_limit + 1e-6
    assert env.force_vector_ratios[:, :, 2].min() >= 0.9
    assert env.force_vector_ratios[:, :, 2].max() <= 1.1
    assert env.next_force_resample_step.min() >= 20
    assert env.next_force_resample_step.max() <= 60

    weights = Go2OscRunnerCfg.critic.reward.weights
    assert weights.tracking_lin_vel == 0
    assert weights.tracking_ang_vel == 0
    assert weights.ang_vel_xy == 0
    assert weights.force_tracking == 12
    assert weights.force_vector_tracking == 12
    assert "commands" not in Go2OscRunnerCfg.actor.obs
    assert "target_force_vector" in Go2OscRunnerCfg.actor.obs


def test_force_vector_reward_does_not_use_velocity():
    target = torch.tensor([[[0.05, -0.02, 0.25]] * 4])
    env = SimpleNamespace(
        num_envs=1,
        _backend=SimpleNamespace(link_mass=torch.tensor([[10.0]])),
        contact_forces=torch.tensor([[[4.905, -1.962, 24.525]] * 4]),
        feet_indices=torch.arange(4),
        base_quat=torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        target_force_vector=target.reshape(1, 12),
    )
    reward = Go2Osc._reward_force_vector_tracking(env)
    torch.testing.assert_close(reward, torch.zeros(1), atol=1e-7, rtol=0)
