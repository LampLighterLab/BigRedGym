"""Simulation prototype for straight-line Go2 oscillator MPC."""

import math

import torch


class OscillatorMPC:
    """Select a rate and force profile by short-horizon shooting.

    Predict forward acceleration from the recently measured tangential to
    normal force ratio at each foot. This local model is only a hypothesis
    about what the existing vertical-force-conditioned policy can realize.
    """

    def __init__(self, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("A positive control period is required")
        self.dt = dt
        self.traction = torch.zeros(4)
        zero = torch.zeros(1, 4)
        identity = torch.eye(4)
        self.rate_offsets = torch.cat((zero, 0.1 * identity, -0.1 * identity))
        self.amplitude_offsets = torch.cat((zero, 0.05 * identity, -0.05 * identity))
        self.prediction_times = torch.arange(1, 9) * 0.05

    def plan(self, phase, nominal_rate, foot_forces, body_weight, speed, speed_ref):
        """Return per-foot rate in Hz and phase-dependent peak GRF in body weights."""
        normal_force = foot_forces[:, 2]
        contact = normal_force > 0.05 * body_weight
        traction = (foot_forces[:, 0] / normal_force.clamp_min(1e-6)).clamp(-0.6, 0.6)
        self.traction[contact] = 0.8 * self.traction[contact] + 0.2 * traction[contact]

        rates = nominal_rate + self.rate_offsets
        amplitudes = (math.pi / 4) * (1 + self.amplitude_offsets)
        predicted_phase = (
            phase[None, None, :]
            + 2 * math.pi * self.prediction_times[None, :, None] * rates[:, None, :]
        )
        force = amplitudes[:, None, :] * (-predicted_phase.sin()).clamp_min(0)
        acceleration = 9.81 * (force * self.traction).sum(dim=-1)
        predicted_speed = speed + (0.05 * acceleration).cumsum(dim=-1)

        speed_cost = (predicted_speed - speed_ref).square().mean(dim=-1)
        support_cost = (force.sum(dim=-1) - 1).square().mean(dim=-1)
        change_cost = self.rate_offsets.square().sum(dim=-1)
        change_cost += self.amplitude_offsets.square().sum(dim=-1)
        best = (speed_cost + 0.1 * support_cost + 0.1 * change_cost).argmin()
        return rates[best], amplitudes[best]

    def advance(self, phase, rate, amplitude):
        phase = (phase + 2 * math.pi * rate * self.dt).remainder(2 * math.pi)
        return phase, amplitude * (-phase.sin()).clamp_min(0)
