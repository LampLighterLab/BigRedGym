"""Self-contained Phase 2 adapter for the V3 Go2Osc checkpoint.

The actor receives 393 proprioceptive inputs. Estimated vertical foot force
drives the oscillator; estimated planar velocity and IMU yaw rate drive a
phase-rate-only MPC. True velocity and force are training targets only.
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


class _FreePhaseRateMPC:
    """V3 simulation's 11-candidate free-gait planner, for one robot."""

    def __init__(self, dt=0.02):
        self.dt = dt
        self.current_rate = torch.full((4,), 2.0)
        self.filtered_speed = None
        self.control_steps = 0
        self.update_interval = max(1, round(0.20 / dt))
        self.warmup_steps = max(0, round(1.0 / dt))
        self.prediction_times = torch.arange(1, 9) * 0.05
        eye = torch.eye(4)
        self.candidate_offsets = torch.cat((
            torch.zeros(1, 4), 0.10 * torch.ones(1, 4),
            -0.10 * torch.ones(1, 4), 0.10 * eye, -0.10 * eye,
        ))

    def plan(self, phase, feet, velocity_xy, yaw_rate, target, observed_rate):
        state = torch.cat((velocity_xy, yaw_rate.reshape(1)))
        if self.filtered_speed is None:
            self.filtered_speed = state.clone()
        else:
            alpha = self.dt / (0.30 + self.dt)
            self.filtered_speed += alpha * (state - self.filtered_speed)
        self.control_steps += 1
        if self.control_steps <= self.warmup_steps or self.control_steps % self.update_interval:
            return self.current_rate

        current = self.current_rate
        candidates = (current + self.candidate_offsets).clamp(1.5, 2.5)
        effective = (candidates + observed_rate - current).clamp(1.0, 3.0)
        future_phase = phase[None, None, :] + (
            2 * math.pi * self.prediction_times[None, :, None] * effective[:, None, :]
        )
        forces = (math.pi / 4) * (-future_phase.sin()).clamp_min(0.0)
        baseline_phase = phase[None, :] + (
            2 * math.pi * self.prediction_times[:, None] * observed_rate[None, :]
        )
        baseline = (math.pi / 4) * (-baseline_phase.sin()).clamp_min(0.0)
        leg_height = (-feet[:, 2]).clamp_min(0.10)
        slope = (-feet[:, :2] / leg_height[:, None]).clamp(-0.6, 0.6)
        force_delta = forces - baseline[None]
        acceleration = 0.25 * 9.81 * (force_delta @ slope)
        speed_change = (0.05 * acceleration).cumsum(dim=1)
        response = 1 - torch.exp(-self.prediction_times / 0.40)
        shared_change = (0.48 * (candidates.mean(dim=1) - current.mean()))[:, None] * response
        predicted_xy = self.filtered_speed[:2] + speed_change
        predicted_xy[:, :, 0] += shared_change
        yaw_acceleration = 12.0 * (force_delta @ feet[:, 1])
        predicted_yaw = self.filtered_speed[2] + (0.05 * yaw_acceleration).cumsum(dim=1)
        error = predicted_xy - target[:2]
        cost = error[:, :, 0].square().mean(dim=1)
        cost += 3.0 * error[:, :, 1].square().mean(dim=1)
        cost += 0.5 * (predicted_yaw - target[2]).square().mean(dim=1)
        cost += 0.08 * (forces.sum(dim=-1) - 1.0).square().mean(dim=1)
        cost += 0.002 * (candidates - current).square().mean(dim=1)
        self.current_rate = candidates[cost.argmin()].clone()
        return self.current_rate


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
        "base_ang_vel", "projected_gravity", "commands", "dof_pos_obs",
        "dof_vel", "dof_pos_target", "phase_obs", "phase_frequency",
        "proprio_history",
    ]
    custom_obs_sizes = {
        "phase_obs": 8, "phase_frequency": 4, "proprio_history": 336,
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
            "phase_rate_mpc": _FreePhaseRateMPC(1 / self.ctrl_freq),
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

        # The remote's forward axis is signed; V3 was trained on 0–1 m/s.
        controller.last_command[0].clamp_(0.0, 1.0)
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
            natural = 2.0 - feedback * phase.cos()
            actual_rate = (natural + mpc.current_rate - 2.0).clamp(1.0, 3.0)
            phase = (phase + 2 * math.pi * actual_rate * dt / substeps).remainder(2 * math.pi)

        observed_rate = (2.0 - feedback * phase.cos() + mpc.current_rate - 2.0).clamp(1.0, 3.0)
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
        controller.phase_frequency = (2.0 - feedback * phase.cos() + chosen - 2.0).clamp(1.0, 3.0)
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
        }

    def validate_hardware(self, cfg):
        if (cfg.ctrl_freq, cfg.kp, cfg.kd, cfg.exp_moving_avg) != (
            self.ctrl_freq, self.kp, self.kd, self.exp_moving_avg
        ) or cfg.command_limits != self.command_limits:
            raise RuntimeError("Deployment settings do not match V3 training")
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
            raise ValueError("Invalid V3 actor output")
        lower, upper = map(torch.as_tensor, self.joint_position_limits)
        target = controller.cfg.default_dof_pos + action
        if not ((target >= lower) & (target <= upper)).all():
            raise ValueError("V3 joint target outside approved limits")


_impl = CustomDeployConfig()
get_custom_buffers_dict = _impl.get_custom_buffers_dict
update_custom_buffers = _impl.update_custom_buffers
get_custom_obs_pieces = _impl.get_custom_obs_pieces
validate_hardware = _impl.validate_hardware
validate_action = _impl.validate_action
