"""Straight-line MPC deployment adapter for the 61-input Go2Osc actor."""

import math
from pathlib import Path

import torch

from go2_deploy.custom_implementation.go2osc_phase1_custom import Go2OscPhase1Custom
from gym.envs.go2.phase2.kinematics import foot_positions
from gym.envs.go2.phase2.mpc_controller import OscillatorMPC
from gym.envs.go2.phase2.proprio_velocity import ProprioVelocity, velocity_features
from gym.utils.torch_quat import quat_apply


class Phase2Config(Go2OscPhase1Custom):
    policy_phase = "phase2"
    policy_run = ("go2osc_phase2_from_phase1_450_seed123", "Dec01_06-01-49_", 40)
    command_limits = {"lin_vel_x": 0.45, "lin_vel_y": 0.0, "yaw_vel": 0.0}
    obs_vector = [key for key in Go2OscPhase1Custom.obs_vector if key != "measured_grf"]
    custom_obs_sizes = {
        key: size
        for key, size in Go2OscPhase1Custom.custom_obs_sizes.items()
        if key != "measured_grf"
    }
    velocity_estimator_path = None

    def get_custom_buffers_dict(self):
        buffers = super().get_custom_buffers_dict()
        del buffers["measured_grf"]
        buffers["osc_mpc"] = OscillatorMPC(1 / self.ctrl_freq)
        if self.velocity_estimator_path is not None:
            buffers["osc_velocity_estimator"] = ProprioVelocity(
                self.velocity_estimator_path
            )
        return buffers

    @torch.inference_mode()
    def update_custom_buffers(self, controller, t):
        from go2_deploy.utility import deploy_utility

        last_t = controller.last_osc_update_t
        dt = 0.0 if last_t is None else t - last_t
        if not math.isfinite(t) or not 0 <= dt <= 0.1:
            raise ValueError("Invalid oscillator update interval")

        msg = controller.last_lowstate_msg
        offset = deploy_utility._get_obs_dof_pos_obs(controller, msg)
        velocity = controller.osc_velocity_estimator.update(
            velocity_features(
                offset,
                deploy_utility._get_obs_dof_vel(controller, msg),
                deploy_utility._get_obs_base_ang_vel(controller, msg),
                deploy_utility._get_obs_projected_gravity(controller, msg),
            )
        )
        quat = torch.as_tensor(msg.imu_state.quaternion, dtype=torch.float32)
        quat = quat[[1, 2, 3, 0]]
        qx, qy, qz, qw = quat.tolist()
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))
        cosine, sine = math.cos(yaw), math.sin(yaw)
        heading = quat.new_tensor([[cosine, -sine], [sine, cosine]])
        feet = quat_apply(
            quat.repeat(4, 1), foot_positions(offset + controller.cfg.default_dof_pos)
        )
        feet[:, :2] = feet[:, :2] @ heading
        planar_velocity = quat_apply(
            quat, torch.cat((velocity, velocity.new_zeros(1)))
        )[:2] @ heading
        phase = (
            controller.phase + 2 * math.pi * dt * controller.phase_frequency
        ).remainder(2 * math.pi)
        target = controller.last_command[:2].clone()
        target[1] = 0
        rate, peak = controller.osc_mpc.plan_from_geometry(
            phase, 2.0, feet, planar_velocity, target
        )
        controller.phase = phase
        controller.phase_obs = torch.cat((phase.sin(), phase.cos()))
        controller.phase_frequency = rate
        controller.target_grf = peak * (-phase.sin()).clamp_min(0)
        controller.last_osc_update_t = t

    def get_custom_obs_pieces(self):
        pieces = super().get_custom_obs_pieces()
        del pieces["measured_grf"]
        return pieces

    def validate_hardware(self, cfg):
        self.validate_common_hardware(cfg)
        if self.velocity_estimator_path is None or not Path(
            self.velocity_estimator_path
        ).is_file():
            raise RuntimeError(
                "Phase 2 requires a validated forward-velocity estimator"
            )

    def validate_action(self, controller, action):
        self.validate_joint_target(controller.cfg, action)
        vx, vy, yaw = controller.last_command.tolist()
        if not (0.3 - 1e-6 <= vx <= 0.45 + 1e-6 and vy == yaw == 0):
            raise RuntimeError("Phase 2 command outside straight-line training range")


CustomDeployConfig = Phase2Config
_impl = Phase2Config()
get_custom_buffers_dict = _impl.get_custom_buffers_dict
update_custom_buffers = _impl.update_custom_buffers
get_custom_obs_pieces = _impl.get_custom_obs_pieces
validate_hardware = _impl.validate_hardware
validate_action = _impl.validate_action
