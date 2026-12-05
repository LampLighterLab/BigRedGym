"""Persistent R3 takeoff and synthetic airborne landing starts (simulation only)."""

import torch

from gym.envs.go2.jump_complete_reference import (
    Go2JumpCompleteReference,
    generate_complete_bank,
)
from gym.envs.go2.go2jump import Go2Jump
from gym.envs.go2.jump_reference import OUTCOMES

HEIGHTS = (0.45, 0.50, 0.55, 0.60, 0.65)
GROUPS = ("standing", "takeoff", "landing_only")
EXTRA = ("return_sum", "hold1s", "rebound")


def generate_persistent_bank(
    cfg, *, takeoff_captures=None, air_ticks=(86, 90), **script
):
    # Exactly the first 16 original rows, including the original joint histories.
    original = (
        generate_complete_bank(cfg)
        if takeoff_captures is None
        else generate_complete_bank(cfg, captures=takeoff_captures, **script)
    )
    bank = {name: [values[:16]] for name, values in original.items()}
    flight = [
        generate_complete_bank(
            cfg, captures={"air": air_ticks}, flight_roll=roll, **script
        )
        for roll in (-0.025, 0.025)
    ]
    for height in HEIGHTS:
        for branch in flight:
            root = branch["root_states"].clone()
            assert not branch["touchdown"].any() and branch["flight_confirmed"].all()
            assert root[:2, 9].abs().max() < 0.15 and root[2:, 9].max() < -0.4
            offset = height - root[:, 2]
            root[:, 2] = height
            for name, values in branch.items():
                if name == "root_states":
                    values = root
                elif name == "peak_height":
                    values = torch.maximum(values + offset, root[:, 2])
                elif name == "launch_complete":
                    # Translation cannot qualify a jump.
                    values = torch.zeros_like(values)
                elif name == "apex_recorded":
                    values = torch.ones_like(values)  # inherited; never pay apex
                elif name == "_launch_best":
                    values = torch.ones_like(values)  # no remaining launch progress
                bank[name].append(values)
    return {name: torch.cat(parts) for name, parts in bank.items()}


class Go2JumpPersistentReference(Go2JumpCompleteReference):
    categories = (
        "standing",
        "triggered",
        "early_descent",
        "crouch",
        "extension",
        "air",
    )
    heights = HEIGHTS
    capture_ticks = {
        "triggered": (0, 1),
        "early_descent": (6, 13),
        "crouch": (23, 58),
        "extension": (68, 74),
        "synthetic_air": (86, 90),
    }
    probabilities = (
        (0.40, 0.10, 0.08, 0.04, 0.03, 0.35),
        (0.60, 0.08, 0.06, 0.035, 0.025, 0.20),
        (0.75, 0.04, 0.03, 0.0175, 0.0125, 0.15),
    )
    height_weights = (
        (0.55, 0.30, 0.15, 0.0, 0.0),
        (0.30, 0.25, 0.20, 0.15, 0.10),
        (0.20,) * 5,
    )
    generate_bank = staticmethod(generate_persistent_bank)
    training_metric_names = (
        Go2Jump.training_metric_names
        + tuple(f"starts_{name}" for name in categories)
        + tuple(f"air_starts_{int(h * 100)}" for h in HEIGHTS)
        + tuple(f"{group}_{metric}" for group in GROUPS for metric in OUTCOMES + EXTRA)
    )

    def enable_reference_initialization(self, iteration, boundaries=(400, 1000)):
        self._height_cuts = (
            torch.tensor(self.height_weights, device=self.device)
            .cumsum(1)[:, :-1]
            .contiguous()
        )
        self._air = torch.zeros_like(self.ready)
        self._episode_return = torch.zeros_like(self.peak_height)
        self._hold = torch.zeros_like(self.peak_height)
        self._best_hold = torch.zeros_like(self.peak_height)
        self._air_ticks = torch.zeros_like(self.outcome)
        self._rebounded = torch.zeros_like(self.ready)
        self._height_counts = torch.zeros(
            len(HEIGHTS), device=self.device, dtype=torch.long
        )
        for i, h in enumerate(HEIGHTS):
            setattr(self, f"air_starts_{int(h * 100)}", self._height_counts[i])
        self._group_totals = torch.zeros(
            (3, len(OUTCOMES) + len(EXTRA)), device=self.device, dtype=torch.float64
        )
        super().enable_reference_initialization(iteration, boundaries)
        for i, group in enumerate(GROUPS):
            for j, name in enumerate(OUTCOMES + EXTRA):
                setattr(self, f"{group}_{name}", self._group_totals[i, j])

    def _select_starts(self, mask):
        ids = mask.nonzero().flatten()
        update = self.iteration()
        stage = int(update > self.boundaries[0]) + int(update > self.boundaries[1])

        def draw():
            return torch.rand(ids.shape, generator=self.start_rng, device=self.device)

        kinds = torch.bucketize(draw(), self._cuts[stage], right=True)
        heights = torch.bucketize(draw(), self._height_cuts[stage], right=True)
        variant = torch.randint(
            8, ids.shape, generator=self.start_rng, device=self.device
        )
        air = kinds == 5
        self._starts.scatter_add_(0, kinds, torch.ones_like(kinds))
        self._height_counts.scatter_add_(0, heights, air.long())
        self.category[ids] = kinds
        self._air[ids] = air
        self._assisted_ids = ids[kinds != 0]
        self._rows = torch.where(
            air, 16 + 8 * heights + variant, 4 * (kinds - 1) + variant % 4
        )[kinds != 0]
        self._inherited[ids] = False
        for buffer in (
            self._episode_return,
            self._hold,
            self._best_hold,
            self._air_ticks,
            self._rebounded,
        ):
            buffer[ids] = 0

    def record_curriculum_returns(self, rewards):
        if self.references is not None:
            self._episode_return.add_(rewards)

    def _exclude_inherited_events(self, ids, measurements):
        super()._exclude_inherited_events(ids, measurements)
        group = (self.category[ids] != 0).long() + self._air[ids].long()
        extra = torch.stack(
            (
                self._episode_return[ids],
                self._best_hold[ids] >= 1 - 1e-5,
                self._rebounded[ids],
            ),
            1,
        )
        self._group_totals.index_add_(
            0, group, torch.cat((measurements, extra), 1).double()
        )

    def _update_launch_complete(self, airborne):
        super()._update_launch_complete(airborne)
        if self.references is None:
            return
        self.launch_complete &= ~self._air
        post = self.touchdown & ~self._forbidden_step & self.active
        self._air_ticks[:] = torch.where(post & airborne, self._air_ticks + 1, 0)
        subsequent = self._air_ticks >= 2
        # One penalty per landing-only episode for a second confirmed flight.
        self._touchdown_stability_pulse.sub_(
            0.2 * (self._air & subsequent & ~self._rebounded)
        )
        self._rebounded |= subsequent

    def _accumulate_launch_rewards(self, dt, velocity):
        super()._accumulate_launch_rewards(dt, velocity)
        if self.references is not None:
            self._integrals["launch_delay"].masked_fill_(self._air, 0)

    def _update_touchdown_stability_reward(self, dt, running, stable):
        super()._update_touchdown_stability_reward(dt, running, stable)
        if self.references is None:
            return
        eligible = running & self.touchdown & stable
        self._hold[:] = torch.where(eligible, self._hold + dt, 0)
        best = torch.maximum(self._best_hold, self._hold.clamp(max=1))
        # One extra unit of continuous standing, up to +1.5 weighted return.
        self._touchdown_stability_pulse.add_(
            0.30 * self._air * (best - self._best_hold)
        )
        self._best_hold.copy_(best)
