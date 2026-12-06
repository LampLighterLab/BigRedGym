"""Complete, simulation-only counter-movement trajectory for the R2 curriculum."""

from copy import deepcopy

import torch

from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.envs.go2.jump_reference import (
    FIELDS,
    OUTCOMES,
    Go2Jump,
    Go2JumpReferenceInit,
    MuJocoCPUBackend,
)


# Two control ticks per category, each captured independently at both goals.
CAPTURES = {
    "triggered": (0, 1),
    "early_descent": (6, 13),
    "crouch": (23, 58),
    "extension": (68, 74),
    "flight": (78, 87),
    "post_contact": (89, 244),
}
EVENT_FIELDS = (
    "_flight_elapsed",
    "flight_confirmed",
    "ascent_confirmed",
    "apex_recorded",
    "launch_complete",
    "touchdown",
    "_landing_elapsed",
    "_recovery_elapsed",
    "_recovery_complete",
    "_touchdown_stability_elapsed",
    "_touchdown_stability_best",
    "outcome",
)


def _smoothstep(u):
    return u * u * (3 - 2 * u)


def reference_amplitude(tick):
    if tick <= 40:
        return 0.30 * _smoothstep(tick / 40)
    if tick <= 60:
        return 0.30
    if tick <= 180:
        return -0.30
    if tick <= 230:
        return -0.30 * (1 - _smoothstep((tick - 180) / 50))
    return 0.0


def generate_complete_bank(
    training_cfg,
    *,
    captures=CAPTURES,
    flight_roll=None,
    amplitude=reference_amplitude,
    synthetic_lift_tick=None,
):
    cfg = deepcopy(training_cfg)
    cfg.env.num_envs = 2
    apply_domain_randomization_override(cfg, "off")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(17)
        env = Go2Jump(cfg, "cpu", True, MuJocoCPUBackend())
        try:
            env.set_interactive_mode(True)
            env.reset()
            for _ in range(40):
                env.step()
            goals = torch.tensor([[0.45], [0.50]])
            mask = torch.ones(2, dtype=torch.bool)
            env.rearm(mask)
            env.set_pending_goal(mask, goals)
            if not env.trigger(mask, goals).all():
                raise RuntimeError("Reference trigger rejected")
            ticks = [tick for pair in captures.values() for tick in pair]
            bank = {name: [] for name in FIELDS + EVENT_FIELDS}
            for tick in range(max(ticks) + 1):
                if tick:
                    a = amplitude(tick)
                    residual = torch.zeros_like(env.dof_pos)
                    residual[:, 1::3] = a
                    residual[:, 2::3] = -2 * a
                    env.set_state(
                        "dof_pos_target", residual / env.scales["dof_pos_target"]
                    )
                    env.step()
                if env.to_be_reset.any() or env._forbidden_step.any():
                    raise RuntimeError(f"Invalid reference trajectory at tick {tick}")
                if tick == (synthetic_lift_tick or 78) and flight_roll is not None:
                    # Synthetic airborne branch. Translation leaves room to simulate
                    # the falling limb/EMA trajectory beyond nominal touchdown.
                    if (
                        synthetic_lift_tick is None
                        and not (env.flight_confirmed & ~env.touchdown).all()
                    ):
                        raise RuntimeError("Synthetic landing seed is not in flight")
                    env.root_states[:, 2] += 0.30
                    q = env.root_states[:, 3:7].clone()
                    sin, cos = (
                        torch.tensor(flight_roll / 2).sin(),
                        torch.tensor(flight_roll / 2).cos(),
                    )
                    x, y, z, w = q.unbind(1)
                    env.root_states[:, 3:7] = torch.stack(
                        (
                            cos * x + sin * w,
                            cos * y - sin * z,
                            cos * z + sin * y,
                            cos * w - sin * x,
                        ),
                        1,
                    )
                    env.root_states[:, 10] += 5 * flight_roll
                    env._backend.reset_state(mask)
                if tick not in ticks:
                    continue
                if tick == 78 and not (env.flight_confirmed & ~env.touchdown).all():
                    raise RuntimeError("Reference never entered flight")
                if (
                    flight_roll is None
                    and tick >= 89
                    and not (env.apex_recorded & env.touchdown).all()
                ):
                    raise RuntimeError("Reference failed to reach apex and touchdown")
                for name, rows in bank.items():
                    value = getattr(env, name).clone()
                    if name == "root_states":
                        value[:, :3] -= env.env_origins
                    if name == "_trigger_xy":
                        value -= env.env_origins[:, :2]
                    rows.append(value)
            return {k: torch.cat(v) for k, v in bank.items()}
        finally:
            env._backend.close()


class Go2JumpCompleteReference(Go2JumpReferenceInit):
    categories = ("standing", *CAPTURES)
    capture_ticks = CAPTURES
    probabilities = (
        (0.45, 0.22, 0.17, 0.07, 0.04, 0.03, 0.02),
        (0.70, 0.13, 0.09, 0.03, 0.02, 0.02, 0.01),
    )
    fields = FIELDS + EVENT_FIELDS
    generate_bank = staticmethod(generate_complete_bank)
    rows_per_category = 4
    training_metric_names = (
        Go2Jump.training_metric_names
        + tuple(f"starts_{name}" for name in categories)
        + tuple(
            f"{group}_{metric}"
            for group in ("standing", "assisted")
            for metric in OUTCOMES
        )
    )

    def enable_reference_initialization(self, iteration, boundaries=(400, 700)):
        self._inherited = torch.zeros(
            self.num_envs, 3, dtype=torch.bool, device=self.device
        )
        self._cuts = (
            torch.tensor(self.probabilities, device=self.device)
            .cumsum(1)[:, :-1]
            .contiguous()
        )
        super().enable_reference_initialization(iteration, boundaries)

    def _select_starts(self, mask):
        self._inherited[mask] = False
        super()._select_starts(mask)

    def _sample_categories(self, ids, stage):
        draw = torch.rand(ids.shape, device=self.device, generator=self.start_rng)
        return torch.bucketize(
            draw, self._cuts[int(stage > self.boundaries[0])], right=True
        )

    def _set_event_reference(self):
        super()._set_event_reference()
        ids = self._assisted_ids
        # Warp needs post-constraint force assembly after its masked forward.
        # CPU and VSim read contact forces as part of reset_state. The VSim
        # sensor's freshness after a masked commit needs native validation.
        refresh_forces = getattr(self._backend, "refresh_reset_contact_forces", None)
        if refresh_forces is not None and ids.numel():
            refresh_forces(ids)
        for col, name in enumerate(
            ("flight_confirmed", "apex_recorded", "launch_complete")
        ):
            self._inherited[ids, col] = getattr(self, name)[ids]

    def _exclude_inherited_events(self, ids, measurements):
        # A previously recorded apex also excludes its two accuracy counters.
        prior = self._inherited[ids]
        measurements[:, 1] &= ~prior[:, 0]
        measurements[:, 2:5] &= ~prior[:, 1:2]
        measurements[:, 5] &= ~prior[:, 2]
