import math
from types import SimpleNamespace

import torch
import pytest

from gym.envs.go2.go2osc import Go2Osc
from gym.envs.go2.go2 import Go2
from gym.envs.go2.go2osc_config import Go2OscCfg
from gym.envs.go2.go2_config import Go2RunnerCfg
from gym.envs.go2.go2osc_config import Go2OscRunnerCfg
from gym.utils.task_registry import task_registry, select_backend
from gym.utils.helpers import class_to_dict


def test_yaw_tracking_uses_squared_normalized_error_once():
    cfg = Go2OscCfg()
    task = SimpleNamespace(
        commands=torch.tensor([[0.0, 0.0, 0.6]]),
        base_ang_vel=torch.zeros(1, 3),
        cfg=cfg,
    )
    task._sqrdexp = lambda value: Go2._sqrdexp(task, value)
    expected = math.exp(-((0.6 / 2.5) ** 2) / cfg.reward_settings.tracking_sigma)
    assert Go2._reward_tracking_ang_vel(task).item() == pytest.approx(expected)


def test_oscillator_integration():

    cfg = Go2OscCfg()
    cfg.env.num_envs = 2
    cfg.seed = 1
    cfg.init_state.reset_mode = "reset_to_basic"

    task_registry.convert_frequencies_to_params(cfg, Go2RunnerCfg())

    backend = select_backend(cfg, "cpu")

    env = Go2Osc(cfg, "cpu", True, backend)

    try:
        print("Initial phases:", env.phase)

        for _ in range(50):
            env.step()

        print("Final phases:", env.phase)
        print("Measured forces:", env.measured_grf)
        print("Desired forces:", env.target_grf)
        print("Frequencies:", env.phase_frequency)

        assert env.phase.shape == (2, 4)
        assert torch.isfinite(env.phase).all()
        assert torch.isfinite(env.measured_grf).all()
        assert torch.isfinite(env._reward_force_vertical_tracking()).all()
        assert torch.isfinite(env._reward_force_forward_tracking()).all()
        assert torch.isfinite(env._reward_lateral_drift()).all()
        assert torch.isfinite(env._reward_yaw_drift()).all()
        weights = class_to_dict(Go2OscRunnerCfg.critic.reward.weights)
        positive_terms = {
            "tracking_lin_vel", "tracking_ang_vel", "min_base_height",
            "orientation", "ang_vel_xy",
        }
        total_rate = torch.zeros(env.num_envs)
        for name, weight in weights.items():
            if weight == 0:
                continue
            value = getattr(env, f"_reward_{name}")()
            assert value.shape == (env.num_envs,)
            assert torch.isfinite(value).all(), name
            if name in positive_terms:
                assert (value >= 0).all(), name
            else:
                assert (value <= 0).all(), name
            total_rate += weight * value
        assert (total_rate <= 2.5 + 1e-5).all()
        assert env.proprio_history.shape == (2, 336)
        env.cfg.estimator_sensors.add_noise = False
        env.dof_pos_target.fill_(0.1)
        assert torch.allclose(
            env._proprio_frame()[:, -12:],
            env.dof_pos_target / env.scales["dof_pos_target"],
        )

        env.gait_phase_controller.current_rate.fill_(-2.0)
        env.estimated_grf.fill_(0.5)
        env._update_oscillator_observations()
        assert torch.all(env.phase_frequency == -2.0)
        env.estimated_grf.fill_(1.0)
        env._update_oscillator_observations()
        assert torch.all(env.phase_frequency == -2.0)
        initial = env.phase.clone()
        env._post_physics_step()
        dt = env.dt / env.cfg.control.decimation
        torch.testing.assert_close(env.phase, (initial - 4 * math.pi * dt).remainder(2 * math.pi))

        env.forward_impulse_error_history.fill_(0.01)
        env.forward_impulse_error.fill_(0.5)
        index = env.impulse_history_index
        env._reset_idx(torch.tensor([True, False]))
        assert not env.forward_impulse_error_history[0].any()
        assert not env.forward_impulse_error[0].any()
        assert torch.all(env.forward_impulse_error_history[1] == 0.01)
        assert torch.all(env.forward_impulse_error[1] == 0.5)
        assert env.impulse_history_index == index

        env.projected_gravity[0] = torch.tensor([1.0, 0.0, 0.0])
        env._check_terminations_and_timeouts()
        assert env.terminated[0]

    finally:
        backend.close()
