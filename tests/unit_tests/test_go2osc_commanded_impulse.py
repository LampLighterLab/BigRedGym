from copy import deepcopy

import pytest
import torch

import gym.envs.go2.go2osc_impulse as impulse_module
from go2_deploy.custom_implementation.oscillator_runtime import oscillator_config
from gym.utils.task_registry import task_registry


def test_commanded_impulse_integrates_physics_and_resets_per_environment(monkeypatch):
    task = "go2osc_impulse"
    env_cfg, train_cfg = map(deepcopy, task_registry.get_cfgs(task))
    env_cfg.env.num_envs = 2
    env_cfg.seed = 123
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    env = task_registry.make_env(
        task, env_cfg, device="cpu", headless=True, backend="mujoco"
    )
    try:
        deploy_cfg = oscillator_config(task)
        assert train_cfg.actor.obs == deploy_cfg.obs_vector
        assert sum(getattr(env, name).shape[1] for name in train_cfg.actor.obs) == (
            deploy_cfg.obs_dim()
        )
        torch.testing.assert_close(
            env.phase_frequency, env.phase_frequency[:, :1].expand(-1, 4)
        )

        force = torch.zeros(2, 4, 2)
        force[:, 0, 0] = torch.tensor([0.05, -0.05])
        monkeypatch.setattr(
            impulse_module, "_heading_horizontal_force", lambda _: force
        )
        env.manual_impulse = True
        env._reset_idx(torch.ones(2, dtype=torch.bool))
        expected = env.dt * env.impulse_window_steps * force[:, 0, :1]
        env.impulse_command.copy_(expected)
        env._update_impulse_observations()

        for _ in range(env.impulse_window_steps - 1):
            env.step()
            assert not env.impulse_complete.any()
        env.step()
        assert env.impulse_complete.all()
        torch.testing.assert_close(env.completed_command, expected)
        torch.testing.assert_close(env.completed_impulse, expected)
        torch.testing.assert_close(
            env._reward_commanded_impulse_tracking(), torch.zeros(2)
        )

        env.step()
        other_rate = env.phase_frequency[1].clone()
        env._reset_idx(torch.tensor([True, False]))
        torch.testing.assert_close(env.phase_frequency[1], other_rate)
        assert env.impulse_step.tolist() == [0, 1]
        assert env.measured_impulse[0].item() == 0
        assert env.measured_impulse[1].item() == pytest.approx(-0.05 * env.dt)
    finally:
        env._backend.close()
