"""Supported pre-flight states for the simulation-only initialization study."""

from copy import deepcopy

import torch

from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.envs.base.mujoco_cpu_backend import MuJocoCPUBackend
from gym.envs.go2.go2jump import Go2Jump


CATEGORIES = ("standing", "stationary", "descending", "extending")
OUTCOMES = (
    "finished",
    "flight",
    "apex",
    "hits2",
    "hits3",
    "qualified",
    "recovered",
    "unsafe",
    "rejected",
)

# Only pre-flight, already-triggered states are eligible. Other event histories
# and earned reward pulses start at zero in the ordinary masked reset.
FIELDS = (
    "root_states",
    "dof_pos",
    "dof_vel",
    "raw_dof_pos_target",
    "dof_pos_target",
    "dof_pos_history",
    "_previous_action",
    "phase",
    "_software_age",
    "time_since_trigger",
    "goal_height",
    "peak_height",
    "_trigger_xy",
    "_launch_best",
)


def generate_references(training_cfg):
    """Replay three modest bilateral squats at both goals in nominal CPU MuJoCo."""
    cfg = deepcopy(training_cfg)
    cfg.env.num_envs = 6
    apply_domain_randomization_override(cfg, "off")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(17)
        env = Go2Jump(cfg, "cpu", True, MuJocoCPUBackend())
        try:
            return _scripted_states(env)
        finally:
            env._backend.close()


def _scripted_states(env):
    env.set_interactive_mode(True)
    env.reset()
    # Adjacent worlds use the two different goal-specific launch histories.
    goals = torch.tensor([0.45, 0.50] * 3).unsqueeze(1)
    depths = torch.tensor([0.12, 0.12, 0.24, 0.24, 0.36, 0.36]).unsqueeze(1)
    for _ in range(40):
        env.step()
    mask = torch.ones(6, dtype=torch.bool)
    env.rearm(mask)
    env.set_pending_goal(mask, goals)
    if not env.trigger(mask, goals).all():
        raise ValueError("Scripted starting trigger failed")
    reference = {name: [] for name in FIELDS}
    # Each category has three reference poses, each captured at both goals.
    ticks = {
        "stationary": (130, 130, 130),
        "descending": (10, 23, 32),
        "extending": (134, 134, 134),
    }
    records = {}
    for tick in range(1, 135):
        u = min(tick / 40.0, 1.0)
        amplitude = depths * (u * u * (3 - 2 * u)) if tick <= 130 else depths * 0.0
        residual = torch.zeros_like(env.dof_pos)
        residual[:, 1::3] = amplitude
        residual[:, 2::3] = -2 * amplitude
        env.set_state("dof_pos_target", residual / env.scales["dof_pos_target"])
        env.step()
        for category, times in ticks.items():
            for level, capture in enumerate(times):
                if tick != capture:
                    continue
                ix = slice(2 * level, 2 * level + 2)
                feet = env.contact_forces[ix][:, env.feet_indices, 2]
                if (
                    not (feet > env.cfg.jump.support_force).all()
                    or env._forbidden_step[ix].any()
                ):
                    raise ValueError(f"Invalid {category} support at depth {level}")
                if env.to_be_reset[ix].any() or env.flight_confirmed[ix].any():
                    raise ValueError("Reference motion left supported pre-flight phase")
                q = env.dof_pos[ix]
                if (
                    (q < env.dof_pos_limits[:, 0]) | (q > env.dof_pos_limits[:, 1])
                ).any():
                    raise ValueError("Reference exceeds physical joint limits")
                vz = env.root_states[ix, 9]
                if category == "stationary" and (
                    vz.abs().max() > 0.015 or env.dof_vel[ix].abs().max() > 0.08
                ):
                    raise ValueError(f"Unsettled reference at {level}: {vz}")
                if category == "extending" and (vz <= 0.01).any():
                    raise ValueError(f"Extension has insufficient upward motion: {vz}")
                if category == "descending" and (vz >= -0.002).any():
                    raise ValueError(f"Descent has insufficient downward motion: {vz}")
                values = {name: getattr(env, name)[ix].clone() for name in FIELDS}
                values["root_states"][:, :3] -= env.env_origins[ix]
                values["_trigger_xy"] -= env.env_origins[ix, :2]
                for i in range(ix.start, ix.stop):
                    data = env._backend._datas[i]
                    if min((c.dist for c in data.contact), default=0.0) < -0.004:
                        raise ValueError("Excessive penetration in reference pose")
                records[category, level] = values
    for category in CATEGORIES[1:]:
        for level in range(3):
            for name, values in records[category, level].items():
                reference[name].append(values)
    return {k: torch.cat(v) for k, v in reference.items()}


class Go2JumpReferenceInit(Go2Jump):
    """A simulation-only task. Loading a saved config alone gives standing starts."""

    categories = CATEGORIES
    fields = FIELDS
    generate_bank = staticmethod(generate_references)
    rows_per_category = 6

    training_metric_names = (
        Go2Jump.training_metric_names
        + tuple(f"starts_{name}" for name in CATEGORIES)
        + tuple(
            f"{group}_{metric}"
            for group in ("standing", "assisted")
            for metric in OUTCOMES
        )
    )

    def __init__(self, *args, **kwargs):
        self.references = None
        super().__init__(*args, **kwargs)

    def enable_reference_initialization(self, iteration, boundaries=(400, 800)):
        """Training-only opt-in after actor construction, before the first rollout."""
        if self.references is not None or self.active.any():
            raise ValueError("Enable reference initialization only at fresh startup")
        self.references = {
            k: v.to(self.device) for k, v in self.generate_bank(self.cfg).items()
        }
        self.iteration = iteration
        self.boundaries = boundaries
        self.start_rng = torch.Generator(device=self.device).manual_seed(
            self.cfg.seed + 404
        )
        self.category = torch.zeros_like(self.outcome)
        self._starts = torch.zeros(
            len(self.categories), dtype=torch.long, device=self.device
        )
        self._results = torch.zeros(
            2, len(OUTCOMES), dtype=torch.long, device=self.device
        )
        for i, name in enumerate(self.categories):
            setattr(self, f"starts_{name}", self._starts[i])
        for i, group in enumerate(("standing", "assisted")):
            for j, name in enumerate(OUTCOMES):
                setattr(self, f"{group}_{name}", self._results[i, j])
        # The normal worlds keep their actual post-warm-up state and domain draw.
        mask = torch.ones_like(self.ready)
        self._select_starts(mask)
        ids = self._assisted_ids
        self._set_physical_reference()
        self.root_states[ids, :3] += self.env_origins[ids]
        selected = self.category != 0
        self._backend.reset_state(selected)
        self._refresh_base_observations(selected)
        self.dof_pos_obs[ids] = self.dof_pos[ids] - self.default_dof_pos
        self._set_event_reference()

    def disable_reference_initialization(self):
        """Future resets use ordinary standing; call reset to start an evaluation."""
        self.references = None

    def _select_starts(self, mask):
        ids = mask.nonzero().flatten()
        stage = self.iteration()
        if stage > self.boundaries[1]:
            self.category[ids] = 0
            self._starts[0] += ids.numel()
            self._assisted_ids = ids[:0]
            self._rows = ids[:0]
            return
        kinds = self._sample_categories(ids, stage)
        self.category[ids] = kinds
        self._starts.scatter_add_(0, kinds, torch.ones_like(kinds))
        assisted = kinds != 0
        self._assisted_ids = ids[assisted]
        selected_kinds = kinds[assisted]
        width = self.rows_per_category
        self._rows = width * (selected_kinds - 1) + torch.randint(
            width, selected_kinds.shape, generator=self.start_rng, device=self.device
        )

    def _sample_categories(self, ids, stage):
        normal, stationary, descending = (
            (0.50, 0.30, 0.10) if stage <= self.boundaries[0] else (0.75, 0.15, 0.05)
        )
        draw = torch.rand(ids.shape, generator=self.start_rng, device=self.device)
        return (
            (draw >= normal).long()
            + (draw >= normal + stationary)
            + (draw >= normal + stationary + descending)
        )

    def _set_physical_reference(self):
        for name in ("root_states", "dof_pos", "dof_vel"):
            getattr(self, name)[self._assisted_ids] = self.references[name][self._rows]

    def reset_to_basic(self, mask):
        super().reset_to_basic(mask)
        if self.references is not None:
            # Parent adds the environment origin and calls backend.reset_state once.
            self._set_physical_reference()

    def _set_event_reference(self):
        ids, rows = self._assisted_ids, self._rows
        for name in self.fields[3:]:
            getattr(self, name)[ids] = self.references[name][rows]
        self._trigger_xy[ids] += self.env_origins[ids, :2]
        self.pending_goal_height[ids] = self.goal_height[ids]
        self._auto_consumed[ids] = True
        self._actor_triggered[ids] = True
        self.active[ids] = True
        self._touchdown_stability_pulse[ids] = 0.0
        self._ready_completion_paid[ids] = True
        self._readiness_achieved[ids] = True
        self._ready_best[ids] = 1
        self.episode_length_buf[ids] = torch.round(
            self._software_age[ids] / self.dt
        ).long()
        self.phase_obs[ids] = torch.cat(
            (self.phase[ids].sin(), self.phase[ids].cos()), dim=1
        )
        self._update_gait_reference()

    def _reset_idx(self, mask):
        if self.references is None:
            return super()._reset_idx(mask)
        ids = mask.nonzero().flatten()
        if ids.numel():
            # The rollout has already collected rewards. Record the old category
            # before reset overwrites it; a curriculum boundary never relabels it.
            groups = (self.category[ids] != 0).long()
            apex = self.apex_recorded[ids]
            error = (self.peak_height[ids] - self.goal_height[ids, 0]).abs()
            done = self.outcome[ids]
            measurements = torch.stack(
                (
                    torch.ones_like(apex),
                    self.flight_confirmed[ids],
                    apex,
                    apex & (error <= 0.02),
                    apex & (error <= 0.03),
                    self.launch_complete[ids],
                    self._recovery_complete[ids] & (done == 1),
                    done == 2,
                    done == 4,
                ),
                dim=1,
            )
            self._exclude_inherited_events(ids, measurements)
            self._results.index_add_(0, groups, measurements.long())
        self._select_starts(mask)
        super()._reset_idx(mask)
        if self._assisted_ids.numel():
            self._set_event_reference()

    def _exclude_inherited_events(self, ids, measurements):
        # R1 only restores pre-flight starts.
        pass
