"""391-input signed-oscillator actor with shared peak-force MPC.

True velocity and foot force remain estimator supervision targets only.
"""

import math

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig


def _foot_positions(joint_positions):
    """Go2 foot origins in body frame, FL/FR/RL/RR hip/thigh/calf order."""
    hip, thigh, calf = joint_positions.reshape(4, 3).unbind(dim=-1)
    front = joint_positions.new_tensor([1, 1, -1, -1])
    side = joint_positions.new_tensor([1, -1, 1, -1])
    thigh_to_foot = thigh + calf
    x = 0.1934 * front - 0.213 * (thigh.sin() + thigh_to_foot.sin())
    y_before_hip = 0.0955 * side
    z_before_hip = -0.213 * (thigh.cos() + thigh_to_foot.cos())
    y = 0.0465 * side + y_before_hip * hip.cos() - z_before_hip * hip.sin()
    z = y_before_hip * hip.sin() + z_before_hip * hip.cos()
    return torch.stack((x, y, z), dim=-1)


from go2_deploy.custom_implementation.signed_phase_mpc import SignedPhaseMPC as _FreePhaseRateMPC


class CustomDeployConfig(CustomConfig):
    task_name = "go2osc"
    ctrl_freq = 50
    kp = 20.0
    kd = 0.5
    exp_moving_avg = False
    command_limits = {"lin_vel_x": 1.0, "lin_vel_y": 0.3, "yaw_vel": 0.6}
    default_dof_pos = [0.0, 0.66, -1.36] * 4

    # Require verified robot-specific limits and approval before hardware use.
    joint_position_limits = None
    hardware_approved = False
    max_sensor_age_s = 0.1

    obs_vector = [
        "base_ang_vel", "projected_gravity", "dof_pos_obs",
        "dof_vel", "dof_pos_target", "peak_force_command", "phase_obs",
        "phase_frequency", "proprio_history",
    ]
    custom_obs_sizes = {
        "phase_obs": 8, "phase_frequency": 4, "proprio_history": 336,
        "peak_force_command": 1,
    }

    class DeployScaling:
        base_ang_vel = 0.3
        commands = [3.0, 1.0, 3.0]
        dof_pos_obs = [1.0472, 2.53075, 0.94247] * 4
        dof_vel = [2.0, 2.0, 4.0] * 4
        dof_pos_target = [0.2, 0.3, 0.3] * 4

    def get_custom_buffers_dict(self):
        if not getattr(self, "_oscillator_runtime", False):
            raise RuntimeError("Use the oscillator_runtime entry point for this policy")
        phase = 2 * math.pi * torch.rand(4)
        mpc = _FreePhaseRateMPC(1 / self.ctrl_freq)
        return {
            "phase": phase,
            "phase_obs": torch.cat((phase.sin(), phase.cos())),
            "phase_frequency": torch.full((4,), 2.0),
            "proprio_history": torch.zeros(336),
            "peak_force_command": mpc.peak_force_command.clone(),
            "last_osc_update_t": None,
            "phase_rate_mpc": mpc,
        }

    @torch.inference_mode()
    def update_custom_buffers(self, controller, t):
        from go2_deploy.utility import deploy_utility

        msg = controller.last_lowstate_msg
        if msg is None or t - controller.last_lowstate_time > self.max_sensor_age_s:
            raise RuntimeError("Missing or stale LowState data")
        last_t = controller.last_osc_update_t
        dt = 0.0 if last_t is None else t - last_t
        if not math.isfinite(t) or not 0.0 <= dt <= 0.1:
            raise ValueError("Invalid oscillator update interval")

        # The MPC target range matches the simulated controller's limits.
        controller.last_command[0].clamp_(-1.0, 1.0)
        controller.last_command[1].clamp_(-0.3, 0.3)
        controller.last_command[2].clamp_(-0.6, 0.6)
        feedback = controller.rl_controller.last_grf.clamp(0.0, 1.0)
        velocity = controller.rl_controller.last_velocity
        if not torch.isfinite(torch.cat((feedback, velocity))).all():
            raise RuntimeError("Nonfinite policy state estimate")

        phase = controller.phase
        mpc = controller.phase_rate_mpc
        substeps = max(1, math.ceil(dt / 0.005))
        for _ in range(substeps):
            actual_rate = mpc.current_rate
            phase = (phase + 2 * math.pi * actual_rate * dt / substeps).remainder(2 * math.pi)

        observed_rate = mpc.current_rate
        joint_pos = (
            deploy_utility._get_obs_dof_pos_obs(controller, msg)
            + controller.cfg.default_dof_pos
        )
        yaw_rate = deploy_utility._get_obs_base_ang_vel(controller, msg)[2]
        chosen = mpc.plan(
            phase, _foot_positions(joint_pos), velocity, yaw_rate,
            controller.last_command, observed_rate,
        )
        controller.phase = phase
        controller.phase_obs = torch.cat((phase.sin(), phase.cos()))
        controller.phase_frequency = chosen.clone()
        controller.peak_force_command = mpc.peak_force_command.clone()
        controller.last_osc_update_t = t

        frame = torch.cat((
            deploy_utility._get_obs_base_ang_vel(controller, msg) / self.DeployScaling.base_ang_vel,
            deploy_utility._get_obs_projected_gravity(controller, msg),
            deploy_utility._get_obs_dof_pos_obs(controller, msg)
            / torch.as_tensor(self.DeployScaling.dof_pos_obs),
            deploy_utility._get_obs_dof_vel(controller, msg)
            / torch.as_tensor(self.DeployScaling.dof_vel),
            deploy_utility._get_obs_dof_pos_target(controller, msg)
            / torch.as_tensor(self.DeployScaling.dof_pos_target),
        ))
        controller.proprio_history = controller.proprio_history.roll(42)
        controller.proprio_history[:42] = frame
        if last_t is None:
            controller.proprio_history = frame.repeat(8)

    def get_custom_obs_pieces(self):
        return {
            "phase_obs": lambda controller, _: controller.phase_obs,
            "phase_frequency": lambda controller, _: controller.phase_frequency,
            "proprio_history": lambda controller, _: controller.proprio_history,
            "peak_force_command": lambda controller, _: controller.peak_force_command,
        }

    def validate_hardware(self, cfg):
        if (cfg.ctrl_freq, cfg.kp, cfg.kd, cfg.exp_moving_avg) != (
            self.ctrl_freq, self.kp, self.kd, self.exp_moving_avg
        ) or cfg.command_limits != self.command_limits:
            raise RuntimeError("Deployment settings do not match Go2Osc training")
        if not self.hardware_approved:
            raise RuntimeError("Hardware configuration not approved")
        if self.joint_position_limits is None:
            raise RuntimeError("Robot-specific joint limits are required")
        lower, upper = map(torch.as_tensor, self.joint_position_limits)
        if any(limit.shape != (12,) for limit in (lower, upper)):
            raise ValueError("Expected 12 lower and upper joint limits")
        if not torch.isfinite(torch.cat((lower, upper))).all() or not (lower < upper).all():
            raise ValueError("Invalid joint position limits")

    def validate_action(self, controller, action):
        if action.shape != (12,) or not torch.isfinite(action).all():
            raise ValueError("Invalid Go2Osc actor output")
        lower, upper = map(torch.as_tensor, self.joint_position_limits)
        target = controller.cfg.default_dof_pos + action
        if not ((target >= lower) & (target <= upper)).all():
            raise ValueError("Go2Osc joint target outside approved limits")


_impl = CustomDeployConfig()
get_custom_buffers_dict = _impl.get_custom_buffers_dict
update_custom_buffers = _impl.update_custom_buffers
get_custom_obs_pieces = _impl.get_custom_obs_pieces
validate_hardware = _impl.validate_hardware
validate_action = _impl.validate_action
