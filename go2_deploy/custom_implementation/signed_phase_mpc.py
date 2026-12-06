"""Shared simulation/deployment shooting planner for signed phase commands."""
import math

import torch

from go2_deploy.custom_implementation.force_profile import forward_force_target


def vertical_support_cost(vertical):
    """Penalize force imbalance and accumulated vertical impulse imbalance."""
    error = vertical.sum(-1) - 1.0
    # 0.20 s of one-body-weight imbalance defines the impulse scale.
    impulse_error = (0.05 * error).cumsum(-1) / 0.20
    return 0.30 * error.square().mean(-1) + 0.30 * impulse_error.square().mean(-1)


class SignedPhaseMPC:
    """Select per-foot signed Hz and one peak vertical force in body weights.

    Horizontal force uses the fixed training waveform, independently of the
    vertical peak. Predicted forces still assume accurate policy tracking.
    """

    def __init__(self, dt=0.02, device="cpu", frequency_hz=2.0):
        if not math.isfinite(frequency_hz) or abs(frequency_hz) > 2.5:
            raise ValueError("Signed frequency must be in [-2.5, 2.5] Hz")
        self.dt = dt
        self.frequency_hz = frequency_hz
        self.current_rate = torch.full((4,), frequency_hz, device=device)
        self.peak_force_command = torch.tensor([math.pi / 4], device=device)
        self.filtered_speed = None
        self.control_steps = 0
        self.update_interval = max(1, round(0.20 / dt))
        self.warmup_steps = max(0, round(1.0 / dt))
        self.prediction_times = torch.arange(1, 9, device=device) * 0.05
        eye = torch.eye(4, device=device)
        self.candidate_offsets = torch.cat((torch.zeros(1, 4, device=device),
            0.1 * torch.ones(1, 4, device=device), -0.1 * torch.ones(1, 4, device=device),
            0.1 * eye, -0.1 * eye))

    def reset(self):
        self.current_rate.fill_(self.frequency_hz)
        self.peak_force_command.fill_(math.pi / 4)
        self.filtered_speed = None
        self.control_steps = 0

    def plan(self, phase, feet, velocity_xy, yaw_rate, target, observed_rate=None):
        state = torch.cat((velocity_xy, yaw_rate.reshape(1)))
        if self.filtered_speed is None:
            self.filtered_speed = state.clone()
        else:
            self.filtered_speed.lerp_(state, self.dt / (0.30 + self.dt))
        self.control_steps += 1
        if self.control_steps <= self.warmup_steps or self.control_steps % self.update_interval:
            return self.current_rate.clone()

        current = self.current_rate
        # Explicit reversals let the search cross zero without requiring a
        # long sequence of locally worse incremental choices. Phases never jump.
        reverse_one = current.expand(4, -1).clone()
        reverse_one[torch.arange(4), torch.arange(4)] *= -1
        candidates = torch.cat(((current + self.candidate_offsets).clamp(-2.5, 2.5),
            reverse_one, -current[None], torch.zeros_like(current)[None]))
        peaks = (self.peak_force_command + current.new_tensor([-0.05, 0, 0.05]) * math.pi / 4).clamp(
            0.9 * math.pi / 4, 1.1 * math.pi / 4)
        future_phase = phase[None, None, :] + 2 * math.pi * (
            self.prediction_times[None, :, None] * candidates[:, None, :])
        vertical = (-future_phase.sin()).clamp_min(0)[:, None] * peaks[None, :, None, None]
        # The fixed horizontal peak is not an MPC decision variable.
        forward = forward_force_target(
            future_phase, candidates[:, None, :]
        )[:, None].expand(-1, len(peaks), -1, -1)
        predicted_x = self.filtered_speed[0] + (9.81 * 0.05 * forward.sum(-1)).cumsum(-1)
        yaw_moment = -(forward * feet[:, 1]).sum(-1)
        predicted_yaw = self.filtered_speed[2] + (12 * 0.05 * yaw_moment).cumsum(-1)
        # There is no lateral force command; keep lateral drift in the score.
        cost = (predicted_x - target[0]).square().mean(-1)
        cost += 3 * (self.filtered_speed[1] - target[1]).square()
        cost += 0.5 * (predicted_yaw - target[2]).square().mean(-1)
        cost += vertical_support_cost(vertical)
        cost += 0.002 * (candidates - current).square().mean(-1)[:, None]
        cost += 0.01 * (peaks - self.peak_force_command).square()[None]
        best = int(cost.argmin())
        self.current_rate = candidates[best // len(peaks)].clone()
        self.peak_force_command = peaks[best % len(peaks)].reshape(1).clone()
        return self.current_rate.clone()
