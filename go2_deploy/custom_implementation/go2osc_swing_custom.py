"""Fixed-trot Go2Osc policy with shared swing height and stride commands."""

import math

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig


class CustomDeployConfig(CustomConfig):
    task_name = "go2osc_swing"
    policy_run = ("go2osc_swing", "Dec07_10-38-54_go2osc_swing", 1700)
    ctrl_freq = 50
    phase_frequency = 2.0
    kp = 20.0
    kd = 0.5
    exp_moving_avg = False
    default_dof_pos = [0.0, 0.66, -1.36] * 4
    command_limits = {"lin_vel_x": 0.0, "lin_vel_y": 0.0, "yaw_vel": 0.0}
    swing_height_m = 0.05
    swing_length_m = 0.20

    obs_vector = [
        "base_ang_vel",
        "projected_gravity",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
        "phase_obs",
        "phase_frequency",
        "proprio_history",
        "swing_height_command",
        "swing_length_command",
    ]
    custom_obs_sizes = {
        "phase_obs": 8,
        "phase_frequency": 4,
        "proprio_history": 336,
        "swing_height_command": 4,
        "swing_length_command": 4,
    }

    class DeployScaling:
        base_ang_vel = 0.3
        dof_pos_obs = [1.0472, 2.53075, 0.94247] * 4
        dof_vel = [2.0, 2.0, 4.0] * 4
        dof_pos_target = [0.2, 0.3, 0.3] * 4
        swing_height_command = 0.05
        swing_length_command = 0.20

    def get_custom_buffers_dict(self):
        if not getattr(self, "_oscillator_runtime", False):
            raise RuntimeError("Use the oscillator_runtime entry point for this policy")
        phase = torch.tensor([0.0, math.pi, math.pi, 0.0])
        return {
            "phase": phase,
            "phase_obs": torch.cat((phase.sin(), phase.cos())),
            "proprio_history": torch.zeros(336),
            "last_osc_update_t": None,
        }

    @torch.inference_mode()
    def update_custom_buffers(self, controller, t):
        from go2_deploy.utility import deploy_utility

        last_t = controller.last_osc_update_t
        dt = 0.0 if last_t is None else t - last_t
        if not math.isfinite(t) or not 0.0 <= dt <= 0.1:
            raise ValueError("Invalid swing oscillator update interval")

        rate = controller.cfg.phase_frequency
        phase = (controller.phase + math.tau * rate * dt).remainder(math.tau)
        controller.phase = phase
        controller.phase_obs = torch.cat((phase.sin(), phase.cos()))
        controller.last_osc_update_t = t

        msg = controller.last_lowstate_msg
        scales = controller.cfg.DeployScaling
        frame = torch.cat((
            deploy_utility._get_obs_base_ang_vel(controller, msg) / scales.base_ang_vel,
            deploy_utility._get_obs_projected_gravity(controller, msg),
            deploy_utility._get_obs_dof_pos_obs(controller, msg)
            / torch.as_tensor(scales.dof_pos_obs),
            deploy_utility._get_obs_dof_vel(controller, msg)
            / torch.as_tensor(scales.dof_vel),
            deploy_utility._get_obs_dof_pos_target(controller, msg)
            / torch.as_tensor(scales.dof_pos_target),
        ))
        if last_t is None:
            controller.proprio_history = frame.repeat(8)
        else:
            controller.proprio_history = controller.proprio_history.roll(42)
            controller.proprio_history[:42] = frame

    def get_custom_obs_pieces(self):
        return {
            "phase_obs": lambda c, _: c.phase_obs,
            "phase_frequency": lambda c, _: c.phase.new_full(
                (4,), c.cfg.phase_frequency
            ),
            "proprio_history": lambda c, _: c.proprio_history,
            "swing_height_command": lambda c, _: c.phase.new_full(
                (4,), self.swing_height_m
            ),
            "swing_length_command": lambda c, _: c.phase.new_full(
                (4,), self.swing_length_m
            ),
        }


_impl = CustomDeployConfig()
get_custom_buffers_dict = _impl.get_custom_buffers_dict
update_custom_buffers = _impl.update_custom_buffers
get_custom_obs_pieces = _impl.get_custom_obs_pieces
