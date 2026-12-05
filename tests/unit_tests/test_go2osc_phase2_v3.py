"""Check the V3 deployment adapter against its training and sim interfaces."""

import math
from types import SimpleNamespace

import torch

from go2_deploy.custom_implementation.go2osc_custom import (
    CustomDeployConfig,
    _FreePhaseRateMPC,
    _foot_positions,
)
from gym.envs.go2.go2osc_config import Go2OscRunnerCfg
from gym.envs.go2.phase2.kinematics import foot_positions
from gym.envs.go2.phase2.mpc_controller import FreePhaseRateMPC


def test_v3_observation_layout_and_kinematics_match_training():
    cfg = CustomDeployConfig()
    assert cfg.obs_vector == Go2OscRunnerCfg.actor.obs
    sizes = {"base_ang_vel": 3, "projected_gravity": 3,
             "dof_pos_obs": 12, "dof_vel": 12, "dof_pos_target": 12}
    sizes.update(cfg.custom_obs_sizes)
    assert sum(sizes[name] for name in cfg.obs_vector) == 402
    assert "measured_grf" not in cfg.obs_vector
    assert "commands" not in cfg.obs_vector
    assert "target_force_vector" in cfg.obs_vector
    joints = torch.tensor([0.1, 0.7, -1.2] * 4)
    torch.testing.assert_close(_foot_positions(joints), foot_positions(joints))


def test_v3_phase_rate_planner_matches_simulation():
    env = SimpleNamespace(dt=0.02, device="cpu")
    simulation = FreePhaseRateMPC(env)
    deployment = _FreePhaseRateMPC(0.02)
    phase = torch.tensor([0.1, 1.4, 3.2, 5.1])
    feet = foot_positions(torch.tensor([0.0, 0.66, -1.36] * 4))
    velocity = torch.tensor([0.3, -0.05])
    yaw_rate = torch.tensor(0.1)
    target = torch.tensor([0.7, 0.1, -0.2])
    for _ in range(70):
        observed_rate = (2.0 - 0.3 * phase.cos() + simulation.current_rate[0] - 2.0).clamp(1, 3)
        sim_rate = simulation.plan(
            phase, feet, velocity, yaw_rate, target, observed_rate
        )
        simulation.set_rate(sim_rate)
        deploy_rate = deployment.plan(
            phase, feet, velocity, yaw_rate, target, observed_rate
        )
        torch.testing.assert_close(deploy_rate, simulation.current_rate[0])
        torch.testing.assert_close(
            deployment.current_force_command, simulation.current_force_command
        )
        torch.testing.assert_close(deployment.force_ratios(), simulation.force_ratios())
        phase = (phase + 2 * math.pi * observed_rate * 0.02).remainder(2 * math.pi)


def test_mpc_commands_horizontal_force_and_keeps_each_foot_within_training_limit():
    env = SimpleNamespace(dt=0.02, device="cpu")
    mpc = FreePhaseRateMPC(env)
    phase = torch.tensor([4.2, 4.0, 4.5, 4.3])
    feet = foot_positions(torch.tensor([0.0, 0.66, -1.36] * 4))
    for _ in range(80):
        observed_rate = torch.full((4,), 2.0)
        rate = mpc.plan(
            phase, feet, torch.zeros(2), torch.tensor(0.0),
            torch.tensor([1.0, 0.0, 0.0]), observed_rate,
        )
        mpc.set_rate(rate)
    ratios = mpc.force_ratios()
    assert mpc.current_force_command[0] > 0
    assert ratios[:, 0].mean() > 0
    torch.testing.assert_close(ratios, ratios[:1].expand(4, -1))
    assert ratios[:, :2].norm(dim=-1).max() <= 0.25 + 1e-6
    assert ((ratios[:, 2] >= 0.9) & (ratios[:, 2] <= 1.1)).all()


def test_mpc_can_change_shared_vertical_force_and_individual_leg_rates():
    mpc = FreePhaseRateMPC(SimpleNamespace(dt=0.02, device="cpu"))
    mpc.warmup_steps = 0
    mpc.update_interval = 1
    phase = torch.tensor([4.7, 1.5, 1.5, 1.5])
    feet = foot_positions(torch.tensor([0.0, 0.66, -1.36] * 4))
    rate = mpc.plan(
        phase, feet, torch.zeros(2), torch.tensor(0.0),
        torch.zeros(3), torch.full((4,), 2.0),
    )
    assert mpc.current_force_command[2] != 1.0
    assert not torch.allclose(rate, rate[:1].expand(4))
    torch.testing.assert_close(
        mpc.force_ratios(), mpc.force_ratios()[:1].expand(4, -1)
    )


def test_mpc_supports_backward_horizontal_force():
    mpc = FreePhaseRateMPC(SimpleNamespace(dt=0.02, device="cpu"))
    phase = torch.tensor([4.2, 4.0, 4.5, 4.3])
    feet = foot_positions(torch.tensor([0.0, 0.66, -1.36] * 4))
    for _ in range(80):
        rate = mpc.plan(
            phase, feet, torch.zeros(2), torch.tensor(0.0),
            torch.tensor([-1.0, 0.0, 0.0]), torch.full((4,), 2.0),
        )
        mpc.set_rate(rate)
    assert (mpc.force_ratios()[:, 0] < 0).all()


def test_v3_custom_buffers_use_estimates_and_keep_commands_in_training_range():
    cfg = CustomDeployConfig()
    msg = SimpleNamespace(
        imu_state=SimpleNamespace(
            gyroscope=[0.0, 0.0, 0.25], quaternion=[1.0, 0.0, 0.0, 0.0]
        ),
        motor_state=[SimpleNamespace(q=q, dq=0.0)
                     for q in [0.0, 0.66, -1.36] * 4],
    )
    controller = SimpleNamespace(
        **cfg.get_custom_buffers_dict(),
        cfg=SimpleNamespace(default_dof_pos=torch.tensor(cfg.default_dof_pos)),
        last_action=torch.zeros(2, 12),
        last_command=torch.tensor([-0.4, 0.2, -0.3]),
        last_lowstate_msg=msg,
        last_lowstate_time=10.02,
        rl_controller=SimpleNamespace(
            last_grf=torch.tensor([0.2, 0.3, 0.4, 0.5]),
            last_velocity=torch.tensor([0.35, -0.1]),
        ),
    )
    cfg.update_custom_buffers(controller, 10.0)
    initial_phase = controller.phase.clone()
    cfg.update_custom_buffers(controller, 10.02)
    torch.testing.assert_close(controller.last_command, torch.tensor([-0.4, 0.2, -0.3]))
    assert not torch.allclose(controller.phase, initial_phase)
    assert torch.allclose(
        controller.phase_rate_mpc.filtered_speed,
        torch.tensor([0.35, -0.1, 0.25]),
    )
    assert controller.proprio_history.shape == (336,)
    assert torch.isfinite(controller.phase_frequency).all()
    assert ((controller.phase_frequency >= 1) & (controller.phase_frequency <= 3)).all()
