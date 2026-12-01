"""Simulation prototype for straight-line Go2 oscillator MPC."""

import math

import torch


class OscillatorMPC:
    """Select a rate and force profile by short-horizon shooting.

    The Phase 2 model estimates horizontal acceleration from the geometry of
    each support leg and the requested vertical force.
    """

    def __init__(self, dt, lateral_weight=0.0):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("A positive control period is required")
        if not math.isfinite(lateral_weight) or lateral_weight < 0:
            raise ValueError("Lateral tracking weight must be finite and nonnegative")
        self.dt = dt
        self.lateral_weight = lateral_weight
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

        return self._select(
            phase, nominal_rate, self.traction[:, None], speed, speed_ref
        )

    def plan_from_geometry(
        self,
        phase,
        omega,
        feet_relative,
        velocity,
        velocity_ref,
        *,
        stair_approach=None,
    ):
        """Estimate axial leg forces in a gravity-aligned heading frame.

        The model holds momentary fore-aft and lateral leg slopes fixed
        over the prediction horizon.
        """
        leg_height = (-feet_relative[:, 2]).clamp_min(0.10)
        force_ratio = (-feet_relative[:, :2] / leg_height[:, None]).clamp(-0.6, 0.6)
        return self._select(
            phase, omega, force_ratio, velocity, velocity_ref, stair_approach
        )

    def _select(
        self,
        phase,
        nominal_rate,
        force_ratio,
        velocity,
        velocity_ref,
        stair_approach=None,
    ):
        rates = nominal_rate + self.rate_offsets
        amplitudes = (math.pi / 4) * (1 + self.amplitude_offsets)
        predicted_phase = (
            phase[None, None, :]
            + 2 * math.pi * self.prediction_times[None, :, None] * rates[:, None, :]
        )
        force = amplitudes[:, None, :] * (-predicted_phase.sin()).clamp_min(0)
        acceleration = 9.81 * (force @ force_ratio)
        predicted_velocity = velocity + (0.05 * acceleration).cumsum(dim=1)

        error = (predicted_velocity - velocity_ref).square().mean(dim=1)
        speed_cost = error[:, 0]
        if error.shape[-1] == 2:
            speed_cost = speed_cost + self.lateral_weight * error[:, 1]
        support_cost = (force.sum(dim=-1) - 1).square().mean(dim=-1)
        change_cost = self.rate_offsets.square().sum(dim=-1)
        change_cost += self.amplitude_offsets.square().sum(dim=-1)
        cost = speed_cost + 0.1 * support_cost + 0.1 * change_cost
        if stair_approach is not None:
            # Bias feet just short of an uphill edge toward swing. The policy
            # still decides joint motion from its existing oscillator inputs.
            early_stance = force[:, :3].mean(dim=1)
            cost = cost + early_stance @ stair_approach
        best = cost.argmin()
        return rates[best], amplitudes[best]

    def advance(self, phase, rate, amplitude):
        phase = (phase + 2 * math.pi * rate * self.dt).remainder(2 * math.pi)
        return phase, amplitude * (-phase.sin()).clamp_min(0)
