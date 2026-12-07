"""Oscillator gait with a commanded net fore-aft impulse per time window."""

import math

import torch
import torch.nn.functional as F

from gym.envs.go2.go2osc import Go2Osc
from gym.envs.go2.go2_oscillators import desired_force
from gym.utils.sampling import masked_update


def _heading_horizontal_force(task):
    """Measured foot force in heading axes, in body weights."""
    weight = 9.81 * task._backend.link_mass.sum(dim=1, keepdim=True)
    world_force = (
        task.contact_forces[:, task.feet_indices, :2] / weight[:, None, :]
    ).clamp(-3.0, 3.0)
    x, y, z, w = task.base_quat.unbind(dim=-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    cos_yaw, sin_yaw = yaw.cos()[:, None], yaw.sin()[:, None]
    world_x, world_y = world_force.unbind(dim=-1)
    measured_heading = torch.stack(
        (cos_yaw * world_x + sin_yaw * world_y, -sin_yaw * world_x + cos_yaw * world_y),
        dim=-1,
    )
    return measured_heading


class Go2OscImpulse(Go2Osc):
    manual_impulse = False

    def _init_buffers(self):
        super()._init_buffers()
        self.trot_offsets = self.phase.new_tensor((0.0, math.pi, math.pi, 0.0))
        self.proprio_history = self.phase.new_zeros((self.num_envs, 8 * 42))
        self.peak_force_command = self.phase.new_full(
            (self.num_envs, 1), self.cfg.osc.amplitude
        )
        self.reward_target_grf = torch.zeros_like(self.phase)
        self.next_rate_sample = torch.zeros_like(self.episode_length_buf)
        self.next_peak_sample = torch.zeros_like(self.episode_length_buf)
        self.impulse_window_steps = max(1, round(self.cfg.impulse.window_s / self.dt))
        self.impulse_step = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.impulse_command = torch.zeros(self.num_envs, 1, device=self.device)
        self.measured_impulse = torch.zeros_like(self.impulse_command)
        self.impulse_progress = torch.zeros_like(self.impulse_command)
        self.completed_impulse = torch.zeros_like(self.impulse_command)
        self.completed_command = torch.zeros_like(self.impulse_command)
        self.impulse_complete = torch.zeros_like(self.impulse_step, dtype=torch.bool)
        self.impulse_obs = torch.zeros(self.num_envs, 2, device=self.device)

    def _resample_commands(self, command_mask):
        self.commands[command_mask] = 0.0

    def _advance_oscillators(self):
        dt = self.dt / self.cfg.control.decimation
        self.phase = (self.phase + math.tau * self.phase_frequency * dt).remainder(
            math.tau
        )

    def _update_oscillator_observations(self):
        self.measured_grf = self._vertical_grndforce().clamp_max(3.0)
        self.target_grf = desired_force(self.phase, self.peak_force_command)
        self.phase_obs = torch.cat((self.phase.sin(), self.phase.cos()), dim=1)

    def _sample_cadence(self, mask):
        rate_lo, rate_hi = self.cfg.impulse.cadence_hz
        rate = torch.empty_like(self.peak_force_command).uniform_(rate_lo, rate_hi)
        masked_update(self.phase_frequency, rate, mask)
        lo, hi = self.cfg.impulse.cadence_interval_s
        delay = torch.randint(
            round(lo / self.dt),
            round(hi / self.dt) + 1,
            self.next_rate_sample.shape,
            device=self.device,
        )
        masked_update(self.next_rate_sample, self.episode_length_buf + delay, mask)

    def _sample_peak(self, mask, *, reset=False):
        cfg = self.cfg.peak_force_training
        lo, hi = cfg.range
        if reset:
            value = torch.empty_like(self.peak_force_command).uniform_(lo, hi)
        else:
            delta = torch.randint(
                -1, 2, self.peak_force_command.shape, device=self.device
            )
            value = (self.peak_force_command + delta * cfg.command_step).clamp(lo, hi)
        masked_update(self.peak_force_command, value, mask)
        next_sample = self.episode_length_buf + round(cfg.interval_s / self.dt)
        masked_update(self.next_peak_sample, next_sample, mask)

    def _proprio_frame(self):
        sensor = self.cfg.estimator_sensors
        gyro, gravity = self.base_ang_vel, self.projected_gravity
        pos, vel = self.dof_pos_obs, self.dof_vel
        if sensor.add_noise:
            gyro = gyro + torch.randn_like(gyro) * sensor.gyro_noise_std
            gravity = gravity + torch.randn_like(gravity) * sensor.gravity_noise_std
            pos = pos + torch.randn_like(pos) * sensor.joint_pos_noise_std
            vel = vel + torch.randn_like(vel) * sensor.joint_vel_noise_std
        return torch.cat(
            (
                gyro / self.scales["base_ang_vel"],
                gravity,
                pos / self.scales["dof_pos_obs"],
                vel / self.scales["dof_vel"],
                self.dof_pos_target / self.scales["dof_pos_target"],
            ),
            dim=1,
        )

    def _check_terminations_and_timeouts(self):
        super()._check_terminations_and_timeouts()
        self.terminated |= self.projected_gravity[:, 2] > -math.cos(
            math.radians(self.cfg.env.max_tilt_deg)
        )

    def _reward_lateral_drift(self):
        return -self.base_lin_vel[:, 1].square()

    def _reward_yaw_drift(self):
        return -self.base_ang_vel[:, 2].square()

    def _reward_force_vertical_support(self):
        stance = (-self.phase.sin()).clamp_min(0)
        target = self.reward_target_grf / stance.sum(dim=1, keepdim=True).clamp_min(0.5)
        error = self.measured_grf - target / self.cfg.osc.amplitude
        return -2 * F.huber_loss(
            error, torch.zeros_like(error), delta=0.25, reduction="none"
        ).mean(dim=1)

    def _update_impulse_observations(self):
        limit = self.cfg.impulse.limit_bw_s
        self.impulse_obs[:, :1] = self.impulse_command / limit
        self.impulse_obs[:, 1] = self.impulse_step / self.impulse_window_steps
        self.impulse_progress.copy_(self.measured_impulse / limit)

    def _sample_impulse(self, mask):
        # Draw a command for each new window, with explicit hold examples.
        sample = torch.rand_like(self.impulse_command) * 2 - 1
        hold = torch.rand_like(sample) < self.cfg.impulse.zero_probability
        command = sample.masked_fill(hold, 0) * self.cfg.impulse.limit_bw_s
        self.impulse_command.copy_(
            torch.where(mask[:, None], command, self.impulse_command)
        )

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        trot = (self.phase[:, :1] + self.trot_offsets).remainder(math.tau)
        masked_update(self.phase, trot, reset_mask)
        self._sample_cadence(reset_mask)
        self._sample_peak(reset_mask, reset=True)
        masked_update(
            self.proprio_history, self._proprio_frame().repeat(1, 8), reset_mask
        )
        self._update_oscillator_observations()
        masked_update(self.reward_target_grf, self.target_grf, reset_mask)
        self.impulse_step[reset_mask] = 0
        self.measured_impulse[reset_mask] = 0
        self.impulse_complete[reset_mask] = False
        if not self.manual_impulse:
            self._sample_impulse(reset_mask)
        self._update_impulse_observations()

    def _post_physics_step(self):
        super()._post_physics_step()
        dt = self.dt / self.cfg.control.decimation
        self.measured_impulse[:, 0] += dt * _heading_horizontal_force(self)[
            :, :, 0
        ].sum(1)

    def _post_decimation_step(self):
        super()._post_decimation_step()
        sensor = self.cfg.estimator_sensors
        frame = self._proprio_frame()
        if sensor.add_noise:
            stale = torch.rand_like(self.phase[:, :1]) < sensor.stale_frame_probability
            frame = torch.where(stale, self.proprio_history[:, :42], frame)
        self.proprio_history = self.proprio_history.roll(42, dims=1)
        self.proprio_history[:, :42] = frame
        # Score the previous peak; resampling affects the next control step.
        self.reward_target_grf.copy_(self.target_grf)
        self._sample_peak(self.episode_length_buf >= self.next_peak_sample)
        self._sample_cadence(self.episode_length_buf >= self.next_rate_sample)
        self._update_oscillator_observations()
        self.impulse_step += 1
        self.impulse_complete.copy_(self.impulse_step == self.impulse_window_steps)
        self.completed_command.copy_(self.impulse_command)
        self.completed_impulse.copy_(self.measured_impulse)
        self.impulse_step.masked_fill_(self.impulse_complete, 0)
        self.measured_impulse.masked_fill_(self.impulse_complete[:, None], 0)
        if not self.manual_impulse:
            self._sample_impulse(self.impulse_complete)
        self._update_impulse_observations()

    def set_velocity_impulse(self, target_speed, current_speed):
        """At a window boundary, request a fraction of the velocity correction."""
        self.set_impulse(
            self.cfg.impulse.velocity_error_gain * (target_speed - current_speed) / 9.81
        )

    def begin_manual_impulse(self):
        """Discard the partial window from the simulator's initialization step."""
        self.manual_impulse = True
        self.impulse_step.zero_()
        self.measured_impulse.zero_()
        self.impulse_complete.zero_()
        self.set_impulse(0.0)

    def set_impulse(self, command):
        if (
            not self.manual_impulse
            or self.num_envs != 1
            or self.impulse_step.item() != 0
        ):
            raise ValueError("Set a manual impulse at a single-env window boundary")
        limit = self.cfg.impulse.limit_bw_s
        self.impulse_command.fill_(max(-limit, min(limit, command)))
        self._update_impulse_observations()

    def _reward_commanded_impulse_tracking(self):
        error = (
            self.completed_impulse - self.completed_command
        ) / self.cfg.impulse.limit_bw_s
        loss = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none")
        # Match the nominal weight of a dense per-step cost over the window.
        return -self.impulse_window_steps * loss[:, 0] * self.impulse_complete
