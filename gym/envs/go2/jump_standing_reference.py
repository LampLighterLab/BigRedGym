"""v0.5 ordinary waiting episodes and soft-PD reference generation."""

import torch

from gym.envs.go2.jump_persistent_reference import (
    Go2JumpPersistentReference,
    generate_persistent_bank,
)

TAKEOFF = {
    "triggered": (0, 1),
    "early_descent": (5, 12),
    "crouch": (22, 28),
    "extension": (35, 42),
}
AIR = (47, 52)


def soft_amplitude(tick):
    if tick <= 25:
        u = tick / 25
        return 0.12 * u * u * (3 - 2 * u)
    return 0.12 if tick <= 28 else -0.30


class Go2JumpStandingReference(Go2JumpPersistentReference):
    capture_ticks = {**TAKEOFF, "synthetic_air": AIR}
    training_metric_names = Go2JumpPersistentReference.training_metric_names + (
        "starts_no_trigger",
        "no_trigger_horizon",
        "no_trigger_physical_failure",
    )

    @staticmethod
    def generate_bank(cfg):
        return generate_persistent_bank(
            cfg,
            takeoff_captures=TAKEOFF,
            air_ticks=AIR,
            amplitude=soft_amplitude,
            synthetic_lift_tick=42,
        )

    def _init_buffers(self):
        super()._init_buffers()
        self.no_trigger = torch.zeros_like(self.ready)
        self._wait_rng = torch.Generator(device=self.device).manual_seed(
            self.cfg.seed + 505
        )

    def _assign_waiting(self, mask):
        ids = mask.nonzero().flatten()
        ordinary = (
            torch.ones_like(ids, dtype=torch.bool)
            if self.references is None
            else self.category[ids] == 0
        )
        never = ordinary & (
            torch.rand(ids.shape, generator=self._wait_rng, device=self.device)
            < self.cfg.jump.no_trigger_probability
        )
        self.no_trigger[ids] = never
        # Assisted starts already consumed their event. Ordinary triggered starts
        # use the inherited uniform wait and readiness check.
        self._auto_consumed[ids] = never | ~ordinary
        if self.references is not None:
            self.starts_no_trigger.add_(never.sum())

    def enable_reference_initialization(self, iteration, boundaries=(400, 1000)):
        super().enable_reference_initialization(iteration, boundaries)
        self._assign_waiting(torch.ones_like(self.ready))

    def _reset_idx(self, mask):
        if self.references is not None:
            finished = mask & self.no_trigger
            self.no_trigger_horizon.add_((finished & (self.outcome == 3)).sum())
            self.no_trigger_physical_failure.add_(
                (finished & (self.outcome == 2)).sum()
            )
        super()._reset_idx(mask)
        self._assign_waiting(mask)
