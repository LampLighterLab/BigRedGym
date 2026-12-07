"""Fixed-trot deployment for the windowed net fore-aft impulse policy."""

import math

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig
from go2_deploy.custom_implementation.go2osc_custom import (
    CustomDeployConfig as WaveformConfig,
)
from go2_deploy.state import State
from gym.envs.go2.gait_phase_controller import GAIT_OFFSETS
from gym.envs.go2.go2osc_config import Go2OscImpulseCfg


class CustomDeployConfig(CustomConfig):
    task_name = "go2osc_impulse"
    obs_vector = [*WaveformConfig.obs_vector, "impulse_obs"]
    custom_obs_sizes = {**WaveformConfig.custom_obs_sizes, "impulse_obs": 2}
    DeployScaling = WaveformConfig.DeployScaling
    default_dof_pos = WaveformConfig.default_dof_pos
    ctrl_freq = WaveformConfig.ctrl_freq
    kp = WaveformConfig.kp
    kd = WaveformConfig.kd
    exp_moving_avg = WaveformConfig.exp_moving_avg
    command_limits = {"lin_vel_x": 1.0, "lin_vel_y": 0.0, "yaw_vel": 0.0}

    phase_rate_hz = Go2OscImpulseCfg.osc.omega
    phase_frequency = phase_rate_hz  # Recorded in the deployment bundle.
    peak_force_bw = Go2OscImpulseCfg.osc.amplitude
    impulse_limit = Go2OscImpulseCfg.impulse.limit_bw_s
    velocity_error_gain = Go2OscImpulseCfg.impulse.velocity_error_gain
    window_steps = round(Go2OscImpulseCfg.impulse.window_s * ctrl_freq)

    def get_custom_buffers_dict(self):
        phase = torch.tensor(GAIT_OFFSETS["trot"])
        return {
            "phase": phase,
            "phase_obs": torch.cat((phase.sin(), phase.cos())),
            "phase_frequency": torch.full((4,), self.phase_rate_hz),
            "peak_force_command": torch.tensor([self.peak_force_bw]),
            "proprio_history": torch.zeros(336),
            "impulse_obs": torch.zeros(2),
            "impulse_step": 0,
            "last_osc_update_t": None,
        }

    @torch.inference_mode()
    def update_custom_buffers(self, controller, t):
        from go2_deploy.utility import deploy_utility

        last_t = controller.last_osc_update_t
        dt = 0.0 if last_t is None else t - last_t
        if not math.isfinite(t) or not 0.0 <= dt <= 0.1:
            raise ValueError("Invalid oscillator update interval")
        phase = (controller.phase + math.tau * self.phase_rate_hz * dt).remainder(
            math.tau
        )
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
            controller.impulse_step = 0
        else:
            controller.proprio_history = controller.proprio_history.roll(42)
            controller.proprio_history[:42] = frame

        if controller._state != State.CUSTOM_CTRL:
            controller.impulse_step = 0
            controller.impulse_obs.zero_()
            return

        step = controller.impulse_step
        if step == 0:
            target = controller.last_command[0].item()
            estimated = controller.rl_controller.last_velocity[0].item()
            if not (math.isfinite(target) and math.isfinite(estimated)):
                raise RuntimeError("Invalid forward speed command or estimate")
            speed_limit = self.command_limits["lin_vel_x"]
            target = max(-speed_limit, min(speed_limit, target))
            command = self.velocity_error_gain * (target - estimated) / 9.81
            normalized = command / self.impulse_limit
            controller.impulse_obs[0] = max(-1.0, min(1.0, normalized))

        controller.impulse_obs[1] = step / self.window_steps
        controller.impulse_step = (step + 1) % self.window_steps

    def get_custom_obs_pieces(self):
        return {
            "phase_obs": lambda c, _: c.phase_obs,
            "phase_frequency": lambda c, _: c.phase_frequency,
            "proprio_history": lambda c, _: c.proprio_history,
            "peak_force_command": lambda c, _: c.peak_force_command,
            "impulse_obs": lambda c, _: c.impulse_obs,
        }

    def validate_hardware(self, cfg):
        if (cfg.ctrl_freq, cfg.kp, cfg.kd, cfg.exp_moving_avg, cfg.phase_frequency) != (
            self.ctrl_freq, self.kp, self.kd, self.exp_moving_avg, self.phase_rate_hz
        ) or cfg.command_limits != self.command_limits:
            raise ValueError("Deployment settings do not match impulse policy training")
        if not cfg.bundle_meta.get("has_state_estimator"):
            raise ValueError("Impulse deployment requires a velocity estimator")


_impl = CustomDeployConfig()
get_custom_buffers_dict = _impl.get_custom_buffers_dict
update_custom_buffers = _impl.update_custom_buffers
get_custom_obs_pieces = _impl.get_custom_obs_pieces
validate_hardware = _impl.validate_hardware
