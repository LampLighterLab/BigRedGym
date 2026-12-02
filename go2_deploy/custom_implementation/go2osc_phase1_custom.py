"""CustomConfig adapter for the estimator-based Go2Osc policy."""

import math

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig


class Go2OscPhase1Custom(CustomConfig):
    task_name = "go2osc"
    ctrl_freq = 50
    kp = 20.0
    kd = 0.5
    exp_moving_avg = False
    command_limits = {"lin_vel_x": 0.7, "lin_vel_y": 0.0, "yaw_vel": 0.0}
    default_dof_pos = [0.0, 0.66, -1.36] * 4

    joint_position_limits = None
    hardware_approved = False
    max_sensor_age_s = 0.1

    obs_vector = [
        "base_ang_vel",
        "projected_gravity",
        "commands",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
        "phase_obs",
        "phase_frequency",
        "proprio_history",
    ]
    custom_obs_sizes = {
        "phase_obs": 8,
        "phase_frequency": 4,
        "proprio_history": 336,
    }

    class DeployScaling:
        base_ang_vel = 0.3
        commands = [3.0, 1.0, 3.0]
        dof_pos_obs = [1.0472, 2.53075, 0.94247] * 4
        dof_vel = [2.0, 2.0, 4.0] * 4
        dof_pos_target = [0.2, 0.3, 0.3] * 4

    def get_custom_buffers_dict(self):
        phase = 2 * math.pi * torch.rand(4)
        return {
            "phase": phase,
            "phase_obs": torch.cat((phase.sin(), phase.cos())),
            "phase_frequency": torch.full((4,), 2.0),
            "proprio_history": torch.zeros(336),
            "last_osc_update_t": None,
        }

    def update_custom_buffers(self, main_controller, t):
        from go2_deploy.utility import deploy_utility

        msg = main_controller.last_lowstate_msg
        if msg is None or t - main_controller.last_lowstate_time > self.max_sensor_age_s:
            raise RuntimeError("Missing or stale LowState data")
        last_t = main_controller.last_osc_update_t
        dt = 0.0 if last_t is None else t - last_t
        if not math.isfinite(t) or not 0.0 <= dt <= 0.1:
            raise ValueError("Invalid oscillator update interval")

        feedback = main_controller.rl_controller.last_grf.clamp(0.0, 1.0)
        phase = main_controller.phase
        substeps = max(1, math.ceil(dt / 0.005))
        for _ in range(substeps):
            rate = 2.0 - feedback * phase.cos()
            phase = (phase + 2 * math.pi * rate * dt / substeps).remainder(2 * math.pi)
        main_controller.phase = phase
        main_controller.phase_obs = torch.cat((phase.sin(), phase.cos()))
        main_controller.phase_frequency = 2.0 - feedback * phase.cos()
        main_controller.last_osc_update_t = t

        frame = torch.cat(
            (
                deploy_utility._get_obs_base_ang_vel(main_controller, msg)
                / self.DeployScaling.base_ang_vel,
                deploy_utility._get_obs_projected_gravity(main_controller, msg),
                deploy_utility._get_obs_dof_pos_obs(main_controller, msg)
                / torch.as_tensor(self.DeployScaling.dof_pos_obs),
                deploy_utility._get_obs_dof_vel(main_controller, msg)
                / torch.as_tensor(self.DeployScaling.dof_vel),
                deploy_utility._get_obs_dof_pos_target(main_controller, msg)
                / torch.as_tensor(self.DeployScaling.dof_pos_target),
            )
        )
        main_controller.proprio_history = main_controller.proprio_history.roll(42)
        main_controller.proprio_history[:42] = frame
        if last_t is None:
            main_controller.proprio_history = frame.repeat(8)

    def validate_hardware(self, cfg):
        self.validate_common_hardware(cfg)

    def validate_common_hardware(self, cfg):
        if (cfg.ctrl_freq, cfg.kp, cfg.kd, cfg.exp_moving_avg) != (
            self.ctrl_freq,
            self.kp,
            self.kd,
            self.exp_moving_avg,
        ) or cfg.command_limits != self.command_limits:
            raise RuntimeError("Deployment settings do not match training")
        if not self.hardware_approved:
            raise RuntimeError("Hardware configuration not approved")
        if self.joint_position_limits is None:
            raise RuntimeError("Robot-specific joint limits are required")
        lower, upper = map(torch.as_tensor, self.joint_position_limits)
        if any(limit.shape != (12,) for limit in (lower, upper)):
            raise ValueError("Expected 12 lower and upper joint limits")
        if (
            not torch.isfinite(torch.cat((lower, upper))).all()
            or not (lower < upper).all()
        ):
            raise ValueError("Invalid joint position limits")

    def validate_action(self, cfg, action):
        lower, upper = map(torch.as_tensor, self.joint_position_limits)
        if action.shape != (12,) or not torch.isfinite(action).all():
            raise ValueError("Invalid Phase 1 actor output")
        target = cfg.default_dof_pos + action
        if not ((target >= lower) & (target <= upper)).all():
            raise ValueError("Phase 1 joint target outside the approved limits")

    def get_custom_obs_pieces(self):
        return {
            "phase_obs": lambda controller, _: controller.phase_obs,
            "phase_frequency": lambda controller, _: controller.phase_frequency,
            "proprio_history": lambda controller, _: controller.proprio_history,
        }
