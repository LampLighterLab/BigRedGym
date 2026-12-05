import math
from types import SimpleNamespace

import torch
import pytest

from gym.envs.go2.go2osc import Go2Osc
from gym.envs.go2.go2 import Go2
from gym.envs.go2.go2osc_config import Go2OscCfg
from gym.envs.go2.go2_config import Go2RunnerCfg
from gym.envs.go2.go2osc_config import Go2OscRunnerCfg
from gym.envs.go2.gait_phase_controller import (
    RandomizedGaitPhaseController,
    has_continuous_stance,
    sample_supported_offsets,
)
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


def test_random_phase_targets_change_without_phase_jumps():
    torch.manual_seed(1)
    phase = 2 * math.pi * torch.rand(32, 4)
    env = SimpleNamespace(
        cfg=Go2OscCfg(), num_envs=32, device="cpu", dt=0.02, phase=phase
    )
    controller = RandomizedGaitPhaseController(env)
    controller.reset(torch.ones(env.num_envs, dtype=torch.bool))
    initial_phase = phase.clone()
    initial_offsets = controller.offsets.clone()

    for _ in range(300):
        controller.after_control_step()

    assert torch.equal(phase, initial_phase)
    assert torch.all(controller.offsets[:, 0] == 0)
    assert torch.all(
        (controller.offsets[:, 1:] >= 0) & (controller.offsets[:, 1:] < 2 * math.pi)
    )
    assert not torch.equal(controller.offsets[:, 1:], initial_offsets[:, 1:])
    assert has_continuous_stance(controller.offsets).all()
    assert controller.mpc_rate_delta.abs().max() <= 0.3


def test_supported_phase_samples_and_mpc_rate_cadence():
    torch.manual_seed(7)
    offsets = sample_supported_offsets(256, "cpu")
    assert has_continuous_stance(offsets).all()
    assert torch.all(offsets[:, 0] == 0)
    env = SimpleNamespace(
        cfg=Go2OscCfg(), num_envs=256, device="cpu", dt=0.02,
        phase=offsets.clone(),
    )
    controller = RandomizedGaitPhaseController(env)
    controller.reset(torch.ones(env.num_envs, dtype=torch.bool))
    for _ in range(9):
        controller.after_control_step()
    assert torch.count_nonzero(controller.mpc_rate_delta) == 0
    controller.after_control_step()
    assert torch.count_nonzero(controller.mpc_rate_delta) > 0
    assert controller.mpc_rate_delta.abs().max() <= 0.1


def test_force_reward_remains_finite_under_contact_impulse():
    cfg = Go2OscCfg()
    task = SimpleNamespace(
        num_envs=1,
        _backend=SimpleNamespace(link_mass=torch.ones(1, 1)),
        contact_forces=torch.full((1, 4, 3), 1e30),
        feet_indices=torch.arange(4),
        base_quat=torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        base_lin_vel=torch.tensor([[1e30, -1e30, 0.0]]),
        commands=torch.zeros(1, 3),
        target_grf=torch.full((1, 4), 0.5),
        target_force_vector=torch.zeros(1, 12),
        cfg=cfg,
    )
    task.measured_grf = Go2Osc._vertical_grndforce(task)
    assert torch.isfinite(task.measured_grf).all()
    assert torch.isfinite(Go2Osc._reward_force_vertical_tracking(task)).all()
    assert torch.isfinite(Go2Osc._reward_force_forward_tracking(task)).all()
    assert torch.isfinite(Go2Osc._reward_force_lateral_tracking(task)).all()


def test_horizontal_force_reward_scales_small_errors_and_bounds_large_ones():
    cfg = Go2OscCfg()
    task = SimpleNamespace(
        num_envs=1,
        _backend=SimpleNamespace(link_mass=torch.ones(1, 1)),
        contact_forces=torch.tensor([[[0.1 * 9.81, 0.0, 0.0]] * 4]),
        feet_indices=torch.arange(4),
        base_quat=torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        target_force_vector=torch.zeros(1, 12),
        cfg=cfg,
    )
    # Smooth L1 of 3 * 0.1 with beta 0.5: (0.3)^2 / (2 * 0.5).
    assert Go2Osc._reward_force_forward_tracking(task).item() == pytest.approx(-0.09)
    assert Go2Osc._reward_force_lateral_tracking(task).item() == pytest.approx(0.0)
    task.contact_forces[:, :, 0] = 3.0 * 9.81
    # Above the transition the loss is linear, despite the large contact.
    assert Go2Osc._reward_force_forward_tracking(task).item() == pytest.approx(-8.75)


def test_vector_force_target_remains_world_up_when_body_tilts():
    cfg = Go2OscCfg()
    task = SimpleNamespace(
        num_envs=1,
        _backend=SimpleNamespace(link_mass=torch.ones(1, 1)),
        contact_forces=torch.tensor([[[0.0, 0.0, 9.81 / 4]] * 4]),
        feet_indices=torch.arange(4),
        base_quat=torch.tensor([[math.sin(math.pi / 8), 0.0, 0.0,
                                 math.cos(math.pi / 8)]]),
        base_lin_vel=torch.zeros(1, 3),
        commands=torch.zeros(1, 3),
        target_grf=torch.full((1, 4), 0.25),
        target_force_vector=torch.tensor([[[0.0, 0.0, 0.25]] * 4]).reshape(1, 12),
        measured_grf=torch.full((1, 4), 0.25),
        cfg=cfg,
    )
    assert Go2Osc._reward_force_vertical_tracking(task).item() == pytest.approx(0.0)
    assert Go2Osc._reward_force_forward_tracking(task).item() == pytest.approx(0.0)
    assert Go2Osc._reward_force_lateral_tracking(task).item() == pytest.approx(0.0)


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
        assert torch.isfinite(env._reward_force_lateral_tracking()).all()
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
        assert (total_rate <= 12.52 + 1e-5).all()
        assert env.proprio_history.shape == (2, 336)
        env.cfg.estimator_sensors.add_noise = False
        env.dof_pos_target.fill_(0.1)
        assert torch.allclose(
            env._proprio_frame()[:, -12:],
            env.dof_pos_target / env.scales["dof_pos_target"],
        )

        env.estimated_grf.fill_(0.5)
        env._update_oscillator_observations()
        expected = env.gait_phase_controller.rate(
            env.phase, 2.0 - 0.5 * env.phase.cos()
        )
        assert torch.allclose(env.phase_frequency, expected)

        env.cfg.estimator_sensors.force_feedback_source = "measured"
        env._vertical_grndforce = lambda: torch.full_like(env.measured_grf, 0.25)
        env._update_oscillator_observations()
        expected = env.gait_phase_controller.rate(
            env.phase, 2.0 - 0.25 * env.phase.cos()
        )
        assert torch.allclose(env.phase_frequency, expected)

        env.projected_gravity[0] = torch.tensor([1.0, 0.0, 0.0])
        env._check_terminations_and_timeouts()
        assert env.terminated[0]

    finally:
        backend.close()
