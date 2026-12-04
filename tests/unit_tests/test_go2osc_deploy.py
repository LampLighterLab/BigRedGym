import math
from types import SimpleNamespace

import torch

from go2_deploy.custom_implementation.go2osc_custom import (
    CustomDeployConfig,
    get_custom_buffers_dict,
    get_custom_obs_pieces,
    update_custom_buffers,
)
from gym.envs.go2.go2osc_config import Go2OscRunnerCfg


def test_deploy_obs_matches_training_without_foot_sensor():
    cfg = CustomDeployConfig()
    assert cfg.obs_vector == Go2OscRunnerCfg.actor.obs
    sizes = {"base_ang_vel": 3, "projected_gravity": 3,
             "dof_pos_obs": 12, "dof_vel": 12, "dof_pos_target": 12}
    sizes.update(cfg.custom_obs_sizes)
    assert sum(sizes[name] for name in cfg.obs_vector) == 402
    assert "measured_grf" not in cfg.obs_vector
    assert "target_grf" not in cfg.obs_vector
    assert "commands" not in cfg.obs_vector
    assert "target_force_vector" in cfg.obs_vector


def test_oscillator_uses_previous_estimate_and_builds_history():
    cfg = CustomDeployConfig()
    msg = SimpleNamespace(
        imu_state=SimpleNamespace(
            gyroscope=[0.0, 0.0, 0.0], quaternion=[1.0, 0.0, 0.0, 0.0]
        ),
        motor_state=[SimpleNamespace(q=q, dq=0.0)
                     for q in [0.0, 0.66, -1.36] * 4],
    )
    controller = SimpleNamespace(
        **get_custom_buffers_dict(),
        cfg=SimpleNamespace(default_dof_pos=torch.tensor(cfg.default_dof_pos)),
        last_action=(torch.full((12,), 0.1),),
        last_command=torch.tensor([0.5, 0.0, 0.0]),
        last_lowstate_msg=msg,
        last_lowstate_time=10.02,
        rl_controller=SimpleNamespace(
            last_grf=torch.tensor([0.2, 0.3, 0.4, 0.5]),
            last_velocity=torch.zeros(2),
        ),
    )
    initial = controller.phase.clone()
    update_custom_buffers(controller, 10.0)
    update_custom_buffers(controller, 10.02)
    expected_rate = 2.0 - controller.rl_controller.last_grf * controller.phase.cos()

    assert controller.phase.shape == (4,)
    assert not torch.allclose(initial, controller.phase)
    assert torch.allclose(controller.phase_frequency, expected_rate)
    assert controller.proprio_history.shape == (336,)
    assert controller.target_force_vector.shape == (12,)
    assert torch.allclose(
        controller.proprio_history[30:42],
        torch.full((12,), 0.1) / torch.tensor(cfg.DeployScaling.dof_pos_target),
    )
    assert torch.isfinite(controller.proprio_history).all()
    pieces = get_custom_obs_pieces()
    assert pieces["proprio_history"](controller, msg).shape == (336,)
    assert torch.all(controller.phase >= 0)
    assert torch.all(controller.phase < 2 * math.pi)
