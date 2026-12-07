"""Oscillator gait with a commanded net fore-aft impulse per time window."""

import torch
import torch.nn.functional as F

from gym.envs.go2.go2osc import Go2Osc, _heading_horizontal_force


class Go2OscImpulse(Go2Osc):
    tracks_forward_force = False
    manual_impulse = False

    def _init_buffers(self):
        super()._init_buffers()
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
