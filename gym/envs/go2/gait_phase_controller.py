"""Phase-rate controllers for gait-conditioned training and playback."""

import math

import torch


# FL, FR, RL, RR. Offsets are relative to the front-left leg.
GAIT_OFFSETS = {
    "trot": (0.0, math.pi, math.pi, 0.0),
    "walk": (0.0, math.pi, 1.5 * math.pi, 0.5 * math.pi),
    "pace": (0.0, math.pi, 0.0, math.pi),
    "bound": (0.0, 0.0, math.pi, math.pi),
    "pronk": (0.0, 0.0, 0.0, 0.0),
}


def has_continuous_stance(offsets, samples=64):
    """Whether at least one leg is in stance throughout a nominal cycle."""
    clock = 2 * math.pi * torch.arange(samples, device=offsets.device) / samples
    return (torch.sin(clock[None, :, None] + offsets[:, None, :]) <= 0).any(dim=2).all(dim=1)


def sample_supported_offsets(count, device):
    """Draw independent phase offsets, rejecting all-swing schedules."""
    offsets = 2 * math.pi * torch.rand(count, 4, device=device)
    offsets[:, 0] = 0
    valid = has_continuous_stance(offsets)
    for _ in range(32):
        if bool(valid.all()):
            break
        candidate = 2 * math.pi * torch.rand(count, 4, device=device)
        candidate[:, 0] = 0
        offsets[~valid] = candidate[~valid]
        valid = has_continuous_stance(offsets)
    if not bool(valid.all()):
        offsets[~valid] = offsets.new_tensor(GAIT_OFFSETS["trot"])
    return offsets


class GaitPhaseController:
    """Regulate phase rates; leave the RL actor and its joint actions intact."""

    def __init__(self, env, gait="trot", frequency_hz=2.0, gain_hz_per_rad=0.5):
        if gait not in GAIT_OFFSETS:
            raise ValueError(f"Unknown gait {gait!r}")
        if not math.isfinite(frequency_hz) or not 1.5 <= frequency_hz <= 2.5:
            raise ValueError("Gait frequency must be between 1.5 and 2.5 Hz")
        if not math.isfinite(gain_hz_per_rad) or gain_hz_per_rad <= 0:
            raise ValueError("Phase correction gain must be positive and finite")
        self.env = env
        self.gait = gait
        self.frequency_hz = frequency_hz
        self.gain_hz_per_rad = gain_hz_per_rad
        self.reference_phase = torch.zeros(env.num_envs, device=env.device)
        self.reset(torch.ones(env.num_envs, dtype=torch.bool, device=env.device))

    def reset(self, mask):
        self.reference_phase[mask] = self.env.phase[mask, 0]

    def set_gait(self, gait):
        if gait not in GAIT_OFFSETS:
            raise ValueError(f"Unknown gait {gait!r}")
        self.gait = gait

    def set_frequency(self, frequency_hz):
        if not math.isfinite(frequency_hz) or not 1.5 <= frequency_hz <= 2.5:
            raise ValueError("Gait frequency must be between 1.5 and 2.5 Hz")
        self.frequency_hz = frequency_hz

    def advance(self, dt):
        self.reference_phase = (
            self.reference_phase + 2 * math.pi * self.frequency_hz * dt
        ).remainder(2 * math.pi)

    def rate(self, phase, natural_rate_hz):
        offsets = phase.new_tensor(GAIT_OFFSETS[self.gait])
        desired = self.reference_phase[:, None] + offsets
        error = torch.atan2(torch.sin(desired - phase), torch.cos(desired - phase))
        correction = (self.gain_hz_per_rad * error).clamp(-0.5, 0.5)
        return (self.frequency_hz + correction).clamp(0.0, 2.5)


class RandomizedGaitPhaseController:
    """Train independent signed rates, including reversals without phase jumps."""

    def __init__(self, env):
        self.env = env
        self.current_rate = torch.zeros(env.num_envs, 4, device=env.device)
        self.steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.next_resample = torch.zeros_like(self.steps)

    def _sample(self, mask):
        count = int(mask.sum())
        if not count:
            return
        # Full signed range includes slow transitions through zero and holds.
        rates = 5.0 * torch.rand(count, 4, device=self.env.device) - 2.5
        holds = torch.rand(count, 4, device=self.env.device) < 0.05
        self.current_rate[mask] = rates.masked_fill(holds, 0.0)
        low, high = self.env.cfg.gait_training.rate_change_interval_s
        interval = torch.randint(round(low / self.env.dt), round(high / self.env.dt) + 1,
                                 (count,), device=self.env.device)
        self.next_resample[mask] = self.steps[mask] + interval

    def reset(self, mask):
        self.steps[mask] = 0
        self._sample(mask)

    def after_control_step(self):
        self.steps += 1
        self._sample(self.steps >= self.next_resample)

    def advance(self, dt):
        pass

    def rate(self, phase, natural_rate_hz):
        return self.current_rate
