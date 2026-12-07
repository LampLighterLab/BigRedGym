"""One in-place, externally triggerable jump per episode on flat ground."""

import math

import torch

from gym.envs.go2.go2trot import Go2Trot


class Go2Jump(Go2Trot):
    """Outcome codes: 0 pending, 1 landed, 2 physical failure, 3 deadline,
    4 scheduled trigger rejected because the world was not ready.

    Success remains physically vulnerable during recovery. Physical failure and
    a rejected scheduled trigger are true terminations; successful recovery and
    deadlines are timeouts.
    """

    LAUNCH_HEIGHT_GUARD = 0.001
    LAUNCH_GRAVITY = 9.81  # Flat-ground Go2's standard gravitational acceleration.
    TOUCHDOWN_STABILITY_TIME = 0.20
    training_metric_names = (
        "metric_ready_progress_units",
        "metric_ready_completions",
        "metric_stable_samples",
        "metric_accepted_triggers",
        "metric_finished_episodes",
        "metric_readiness_deadlines",
        "metric_scheduled_trigger_failures",
    )

    def __init__(self, cfg, device, headless, backend):
        if not hasattr(cfg.jump, "controller_contract"):
            raise ValueError(
                "incompatible old jump artifact: required "
                "cfg.jump.controller_contract is missing"
            )
        if cfg.jump.controller_contract not in ("legacy_v1", "deploy_v1"):
            raise ValueError("unknown jump controller_contract")
        self._deploy_aligned = cfg.jump.controller_contract == "deploy_v1"
        if self._deploy_aligned:
            # Required saved-config fields: old aligned artifacts must not silently
            # acquire a different readiness/landing reward contract.
            if not math.isfinite(cfg.jump.standing_height):
                raise ValueError("standing_height must be finite")
            tolerance = cfg.jump.stable_height_tolerance
            if not math.isfinite(tolerance) or tolerance <= 0:
                raise ValueError("stable_height_tolerance must be finite and positive")
            tau = cfg.control.action_ema_tau
            if not math.isfinite(tau) or tau <= 0:
                raise ValueError("action_ema_tau must be finite and positive")
        self._interactive = False
        self._constructing = True
        self._interface_warmup = False
        # Saved configs predating this field keep their historical behavior.
        mode = getattr(cfg.jump, "scheduled_training_trigger", "permissive")
        self._validate_scheduled_training_trigger(mode)
        self._scheduled_training_trigger = mode
        self._launch_score_form = "concave" if self._deploy_aligned else "quadratic"
        self._launch_reward_accounting = (
            "best_progress" if self._deploy_aligned else "integrated"
        )
        self._launch_exit_mode = (
            "contact_and_velocity" if self._deploy_aligned else "contact"
        )
        self._landing_qualification = (
            "valid_launch" if self._deploy_aligned else "legacy"
        )
        super().__init__(cfg, device, headless, backend)
        self._constructing = False

    @property
    def scheduled_training_trigger(self):
        return self._scheduled_training_trigger

    def set_scheduled_training_trigger(self, mode):
        """Select how the noninteractive deploy_v1 schedule treats unready worlds.

        ``permissive`` preserves the historical software trigger, which accepts a
        scheduled event even when physical readiness is false. ``ready_or_terminate``
        evaluates readiness only at the schedule boundary: ready worlds rearm and
        accept as before, unready worlds end with outcome 4 without arming,
        launching, or retaining a queued attempt for later. Explicit ``trigger``
        and ``rearm`` are never gated. The selector is initialized from
        cfg.jump.scheduled_training_trigger and persists across resets. Runtime
        changes also update the config for serialization. It is not an observation.
        Changes are forbidden during an active event; selecting the current mode
        is a no-op.
        """
        self._validate_scheduled_training_trigger(mode)
        if mode == self._scheduled_training_trigger:
            return
        if self.active.any():
            raise ValueError(
                "cannot change scheduled training trigger during an active event"
            )
        self._scheduled_training_trigger = mode
        self.cfg.jump.scheduled_training_trigger = mode

    def _validate_scheduled_training_trigger(self, mode):
        if not isinstance(mode, str) or mode not in (
            "permissive",
            "ready_or_terminate",
        ):
            raise ValueError(
                "scheduled training trigger must be 'permissive' or "
                "'ready_or_terminate'"
            )
        if mode != "permissive" and not self._deploy_aligned:
            raise ValueError("scheduled training trigger gate requires deploy_v1")

    @property
    def launch_reward_accounting(self):
        return self._launch_reward_accounting

    def set_launch_reward_accounting(self, mode):
        """Select time integration or discrete best-score improvements.

        This runtime-only selector persists across resets and must be saved by
        study callers. Changes are forbidden while any event is active; selecting
        the current mode is a no-op. Selection never clears launch history.
        """
        if not isinstance(mode, str) or mode not in ("integrated", "best_progress"):
            raise ValueError(
                "launch reward accounting must be 'integrated' or 'best_progress'"
            )
        if mode == self._launch_reward_accounting:
            return
        if self.active.any():
            raise ValueError(
                "cannot change launch reward accounting during an active event"
            )
        self._launch_reward_accounting = mode

    @property
    def launch_score_form(self):
        return self._launch_score_form

    def set_launch_score_form(self, form):
        """Select launch shaping between events without rewriting active rewards."""
        if not isinstance(form, str) or form not in ("quadratic", "linear", "concave"):
            raise ValueError(
                "launch score form must be 'quadratic', 'linear', or 'concave'"
            )
        if form == self._launch_score_form:
            return
        if self.active.any():
            raise ValueError("cannot change launch score form during an active event")
        self._launch_score_form = form

    @property
    def launch_exit_mode(self):
        return self._launch_exit_mode

    def set_launch_exit_mode(self, mode):
        """Select a runtime-only launch exit; persist across masked resets.

        ``contact`` preserves the legacy supported-only reward gate. Its exit
        predicate A is current all-foot threshold detachment AND confirmed
        flight. ``velocity`` uses B: current world root vz > 0 and at least
        sqrt(2*g*max(goal-root_z, 0)), without the reward denominator guard.
        ``contact_and_velocity`` requires A and B on the SAME physics sample,
        not independent historical latches. Exit latches before launch reward
        accumulation until reset. It changes landing eligibility only when the
        separate landing qualification selector is ``valid_launch``.

        The opt-in modes shape every active, pending, non-forbidden sample
        until exit, including support gaps, flight and touchdown. Selection is
        global and immutable while any event is active (same-mode is a no-op).
        Callers must persist/restore this runtime selector in study metadata;
        it is neither a config field nor an actor observation.
        """
        if not isinstance(mode, str) or mode not in (
            "contact",
            "contact_and_velocity",
            "velocity",
        ):
            raise ValueError(
                "launch exit mode must be 'contact', 'contact_and_velocity', "
                "or 'velocity'"
            )
        if mode == self._launch_exit_mode:
            return
        if self.active.any():
            raise ValueError("cannot change launch exit mode during an active event")
        self._launch_exit_mode = mode

    @property
    def landing_qualification(self):
        return self._landing_qualification

    def set_landing_qualification(self, mode):
        """Select runtime landing eligibility, persisting across masked resets.

        ``legacy`` retains flight/touchdown-only landing. ``valid_launch`` also
        requires the selected launch exit's ``launch_complete`` latch before
        accumulating the stable hold, paying landing, or advancing recovery.
        Safety and deadlines are independent of qualification. This global,
        runtime-only selector must be persisted/restored by study callers; it
        changes neither config nor observations. Active events forbid changes
        (selecting the current mode is a no-op).
        """
        if not isinstance(mode, str) or mode not in ("legacy", "valid_launch"):
            raise ValueError("landing qualification must be 'legacy' or 'valid_launch'")
        if mode == self._landing_qualification:
            return
        if self.active.any():
            raise ValueError(
                "cannot change landing qualification during an active event"
            )
        self._landing_qualification = mode

    def get_state(self, name):
        if name == "time_since_trigger":
            # Keep raw elapsed time for deadlines and reference restoration.
            cap = getattr(self.cfg.jump, "timer_observation_cap", 5.0)
            return self.time_since_trigger.clamp(max=cap) / self.scales.get(name, 1.0)
        return super().get_state(name)

    def _init_buffers(self):
        super()._init_buffers()
        self.ready = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.active = torch.zeros_like(self.ready)
        self.outcome = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.goal_height = torch.full((self.num_envs, 1), 0.55, device=self.device)
        self.time_since_trigger = torch.full_like(self.goal_height, -1.0)
        self.peak_height = torch.zeros(self.num_envs, device=self.device)
        self._trigger_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self._settle_elapsed = torch.zeros_like(self.peak_height)
        self._readiness_elapsed = torch.zeros_like(self.peak_height)
        self._wait_elapsed = torch.zeros_like(self.peak_height)
        self._auto_wait = torch.zeros_like(self.peak_height)
        self._flight_elapsed = torch.zeros_like(self.peak_height)
        self._landing_elapsed = torch.zeros_like(self.peak_height)
        self._recovery_elapsed = torch.zeros_like(self.peak_height)
        self._recovery_complete = torch.zeros_like(self.ready)
        self._readiness_achieved = torch.zeros_like(self.ready)
        self._ready_best = torch.zeros_like(self.peak_height)
        self._launch_best = torch.zeros_like(self.peak_height)
        self._touchdown_stability_elapsed = torch.zeros_like(self.peak_height)
        self._touchdown_stability_best = torch.zeros_like(self.peak_height)
        self._touchdown_stability_pulse = torch.zeros_like(self.peak_height)
        self._ready_completion_paid = torch.zeros_like(self.ready)
        self._ready_progress_pulse = torch.zeros_like(self.peak_height)
        self._ready_completion_pulse = torch.zeros_like(self.peak_height)
        self._metric_episode_finished = torch.zeros_like(self.ready)
        # Lifetime scalar counters survive masked resets. Unlike episodic reward
        # windows, they retain every preparation/trigger outcome in a run.
        for name in self.training_metric_names:
            dtype = (
                torch.float64 if name == "metric_ready_progress_units" else torch.long
            )
            setattr(self, name, torch.zeros((), dtype=dtype, device=self.device))
        self.flight_confirmed = torch.zeros_like(self.ready)
        self.launch_complete = torch.zeros_like(self.ready)
        self.ascent_confirmed = torch.zeros_like(self.ready)
        self.apex_recorded = torch.zeros_like(self.ready)
        self.touchdown = torch.zeros_like(self.ready)
        self._forbidden_step = torch.zeros_like(self.ready)
        self._apex_pulse = torch.zeros_like(self.peak_height)
        self._landing_pulse = torch.zeros_like(self.peak_height)
        self._integrals = {
            name: torch.zeros_like(self.peak_height)
            for name in (
                "tilt",
                "drift",
                "postmotion",
                "torque",
                "action_change",
                "unsafe",
                "launch_velocity",
                "launch_delay",
                "launch_linear_score",
                "launch_quadratic_score",
                "launch_concave_score",
            )
        }
        self._previous_action = torch.zeros_like(self.dof_pos_target)
        self._action_change = torch.zeros_like(self.peak_height)
        if self._deploy_aligned:
            self.raw_dof_pos_target = torch.zeros_like(self.dof_pos_target)
            self.pending_goal_height = torch.full_like(self.goal_height, 0.55)
            self.jump_armed = torch.zeros_like(self.ready)
            self._actor_triggered = torch.zeros_like(self.ready)
            self._auto_consumed = torch.zeros_like(self.ready)
            self._software_age = torch.zeros_like(self.peak_height)
            self.action_ema_alpha = -math.expm1(
                -self.dt / self.cfg.control.action_ema_tau
            )
        feet = set(self.robot_layout.body_groups["feet"])
        self._nonfoot_indices = torch.tensor(
            [
                i
                for i, name in enumerate(self.robot_layout.body_names)
                if name not in feet
            ],
            dtype=torch.long,
            device=self.device,
        )
        limits = self.dof_pos_limits
        self._joint_range = limits[:, 1] - limits[:, 0]
        center = limits.mean(dim=1)
        self._safe_lower = center - 0.45 * self._joint_range
        self._safe_upper = center + 0.45 * self._joint_range

    def _resample_commands(self, command_mask):
        # The inherited locomotion plumbing still owns this unused buffer.
        self.commands[command_mask] = 0.0

    def reset(self):
        self._interface_warmup = self._deploy_aligned
        super().reset()
        self._interface_warmup = False
        if self._deploy_aligned:
            # Public reset really advances physics; only the observable software
            # origin is rebased. Partial runner resets do not take this path.
            self.phase.zero_()
            self._software_age.zero_()
            self._update_phase_observation()

    def _reset_system(self, reset_mask):
        super()._reset_system(reset_mask)
        if self._deploy_aligned:
            self.phase[reset_mask] = 0.0
            self.phase_frequency[reset_mask] = 2.0

    def set_state(self, name, value):
        if self._deploy_aligned and name == "dof_pos_target":
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != self.raw_dof_pos_target.shape
                or value.device != self.raw_dof_pos_target.device
                or not value.is_floating_point()
                or not torch.isfinite(value).all()
            ):
                raise ValueError("action must be finite float[num_envs, 12] on device")
            self.raw_dof_pos_target.copy_(value * self.scales[name])
            return
        super().set_state(name, value)

    def _reset_idx(self, reset_mask):
        # Snapshot the selection independently of reset bookkeeping.
        reset_mask = reset_mask.clone()
        super()._reset_idx(reset_mask)
        for buffer in (
            self.ready,
            self.active,
            self.outcome,
            self._settle_elapsed,
            self._readiness_elapsed,
            self._wait_elapsed,
            self._flight_elapsed,
            self._landing_elapsed,
            self._recovery_elapsed,
            self._recovery_complete,
            self._readiness_achieved,
            self._ready_best,
            self._launch_best,
            self._touchdown_stability_elapsed,
            self._touchdown_stability_best,
            self._ready_completion_paid,
            self._ready_progress_pulse,
            self._ready_completion_pulse,
            self._metric_episode_finished,
            self.flight_confirmed,
            self.launch_complete,
            self.ascent_confirmed,
            self.apex_recorded,
            self.touchdown,
            self._forbidden_step,
            self._apex_pulse,
            self._landing_pulse,
            self._action_change,
        ):
            buffer[reset_mask] = 0
        for buffer in self._integrals.values():
            buffer[reset_mask] = 0.0
        self.time_since_trigger[reset_mask] = -1.0
        low, high = self.cfg.jump.goal_height_range
        goals = torch.empty_like(self.goal_height).uniform_(low, high)
        self.goal_height[reset_mask] = goals[reset_mask]
        low, high = self.cfg.jump.auto_wait_range
        wait = torch.empty_like(self._auto_wait).uniform_(low, high)
        self._auto_wait[reset_mask] = wait[reset_mask]
        self.peak_height[reset_mask] = self.root_states[reset_mask, 2]
        self._trigger_xy[reset_mask] = self.root_states[reset_mask, :2]
        self._previous_action[reset_mask] = self.dof_pos_target[reset_mask]
        if self._deploy_aligned:
            self.raw_dof_pos_target[reset_mask] = 0.0
            self.pending_goal_height[reset_mask] = 0.55
            self.goal_height[reset_mask] = 0.55
            self.jump_armed[reset_mask] = False
            self._actor_triggered[reset_mask] = False
            self._auto_consumed[reset_mask] = False
            self._software_age[reset_mask] = 0.0
        # The runner reads done flags *after* reset for storage and logging.
        # Leave them intact until the next step's inherited _reset_buffers().
        # Touchdown progress pulses likewise survive reset until the next control
        # step, independently of the cleared per-event hold/best history.

    def set_interactive_mode(self, enabled=True):
        """Disable automatic scheduling, without changing deploy_v1 software state.

        legacy_v1 additionally restarts pending physical settling. Active or
        completed events are not rewritten; reset/rearm them explicitly.
        """
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be bool")
        self._interactive = enabled
        if self._deploy_aligned:
            return
        if not enabled:
            return
        pending = ~self.active & (self.outcome == 0)
        self.ready[pending] = False
        self._settle_elapsed[pending] = 0.0
        self._readiness_elapsed[pending] = 0.0
        self._readiness_achieved[pending] = False
        self._wait_elapsed[pending] = 0.0

    def trigger(self, mask, goal_height):
        """Latch a goal for permitted worlds; bool[N], float[N,1] on device.

        deploy_v1 requires explicit software arming, never physical readiness.
        legacy_v1 retains its readiness gate. Rejected requests are not queued.
        """
        self._validate_mask(mask)
        self._validate_goal(goal_height)
        return self._accept_trigger(mask, goal_height)

    def _validate_mask(self, mask):
        if (
            not isinstance(mask, torch.Tensor)
            or mask.shape != (self.num_envs,)
            or mask.dtype != torch.bool
            or mask.device != self.ready.device
        ):
            raise ValueError("mask must be bool[num_envs] on the environment device")

    def set_pending_goal(self, mask, heights):
        """Edit only the next goal; float[N,1], bounded, on environment device."""
        if not self._deploy_aligned:
            raise ValueError("set_pending_goal requires deploy_v1")
        self._validate_mask(mask)
        self._validate_goal(heights)
        self.pending_goal_height[mask] = heights[mask]

    def _validate_goal(self, heights):
        low, high = self.cfg.jump.goal_height_range
        if (
            not isinstance(heights, torch.Tensor)
            or heights.shape != (self.num_envs, 1)
            or not heights.is_floating_point()
            or heights.device != self.ready.device
            or not torch.isfinite(heights).all()
            or not ((heights >= low) & (heights <= high)).all()
        ):
            raise ValueError(
                f"heights must be finite float[N,1] in [{low}, {high}] on device"
            )

    def rearm(self, mask):
        """Explicit software reset, not physical readiness or a world reset.

        Earned control-step payments survive until the next control-step clear.
        Phase, action histories, goals, episode counters and done flags survive.
        """
        if not self._deploy_aligned:
            raise ValueError("rearm requires deploy_v1")
        self._validate_mask(mask)
        for buffer in (
            self.ready,
            self.active,
            self.outcome,
            self._settle_elapsed,
            self._readiness_elapsed,
            self._wait_elapsed,
            self._flight_elapsed,
            self._landing_elapsed,
            self._recovery_elapsed,
            self._recovery_complete,
            self._readiness_achieved,
            self._ready_best,
            self._launch_best,
            self._touchdown_stability_elapsed,
            self._touchdown_stability_best,
            self._ready_completion_paid,
            self._metric_episode_finished,
            self.flight_confirmed,
            self.launch_complete,
            self.ascent_confirmed,
            self.apex_recorded,
            self.touchdown,
        ):
            buffer[mask] = 0
        self.time_since_trigger[mask] = -1.0
        self._actor_triggered[mask] = False
        self.jump_armed[mask] = True
        self.peak_height[mask] = self.root_states[mask, 2]
        self._trigger_xy[mask] = self.root_states[mask, :2]

    def _accept_trigger(self, mask, goal_height):
        permission = self.jump_armed if self._deploy_aligned else self.ready
        accepted = mask & permission & ~self.active & (self.outcome == 0)
        self.goal_height[accepted] = goal_height[accepted]
        self.time_since_trigger[accepted] = 0.0
        self.peak_height[accepted] = self.root_states[accepted, 2]
        self._trigger_xy[accepted] = self.root_states[accepted, :2]
        self.active |= accepted
        self.ready &= ~accepted
        if self._deploy_aligned:
            self.jump_armed &= ~accepted
            self._actor_triggered |= accepted
            self._auto_consumed |= accepted
        if not self._constructing:
            self.metric_accepted_triggers.add_(accepted.sum())
        return accepted

    def _pre_decimation_step(self):
        if self._deploy_aligned:
            if getattr(self.cfg.control, "action_ema_enabled", True):
                self.dof_pos_target.lerp_(
                    self.raw_dof_pos_target, self.action_ema_alpha
                )
            else:
                self.dof_pos_target.copy_(self.raw_dof_pos_target)
        # Pulses live for a complete control step, not one physics substep.
        self._apex_pulse.zero_()
        self._landing_pulse.zero_()
        self._ready_progress_pulse.zero_()
        self._ready_completion_pulse.zero_()
        self._touchdown_stability_pulse.zero_()
        self._forbidden_step.zero_()
        for buffer in self._integrals.values():
            buffer.zero_()
        change = (self.dof_pos_target - self._previous_action) / self.scales[
            "dof_pos_target"
        ]
        self._action_change[:] = -change.square().mean(dim=1)
        self._previous_action[:] = self.dof_pos_target

    def _post_physics_step(self):
        super()._post_physics_step()
        self._update_jump_state()

    def _post_decimation_step(self):
        if not self._deploy_aligned:
            super()._post_decimation_step()
            return
        history = self.dof_pos_history
        super()._post_decimation_step()
        # Generic history rolls by rebinding. Keep jump's published buffer live.
        history.copy_(self.dof_pos_history)
        self.dof_pos_history = history
        if self._interactive or self._constructing or self._interface_warmup:
            return
        scheduled = (
            ~self._auto_consumed
            & (self.outcome == 0)
            & (
                self._software_age
                >= self.cfg.jump.auto_trigger_delay + self._auto_wait - 1e-6
            )
        )
        if scheduled.any():
            if self._scheduled_training_trigger == "permissive":
                self.rearm(scheduled)
                goals = self._sample_scheduled_goals()
                self.set_pending_goal(scheduled, goals)
                self._accept_trigger(scheduled, self.pending_goal_height)
            else:
                # Readiness is sampled now; the historical _readiness_achieved
                # latch must not authorize an event the policy no longer supports.
                ready = scheduled & self.ready
                unready = scheduled & ~self.ready
                if ready.any():
                    self.rearm(ready)
                    goals = self._sample_scheduled_goals()
                    self.set_pending_goal(ready, goals)
                    self._accept_trigger(ready, self.pending_goal_height)
                # Consume the one scheduled attempt without arming or resetting
                # event state, so no later boundary can launch this world.
                if unready.any():
                    self.outcome[unready] = 4
                    self._auto_consumed |= unready

    def _sample_scheduled_goals(self):
        heights = getattr(self.cfg.jump, "scheduled_goal_heights", None)
        if heights is None:
            return torch.empty_like(self.goal_height).uniform_(
                *self.cfg.jump.goal_height_range
            )
        index = torch.randint(len(heights), self.goal_height.shape, device=self.device)
        return self.goal_height.new_tensor(heights)[index]

    def _jump_measurements(self):
        force = self.contact_forces.norm(dim=-1)
        # Flat ground's normal is world +Z; tangential load must not qualify as
        # support or hide a flight. Non-foot safety still uses force magnitude.
        feet = self.contact_forces[:, self.feet_indices, 2]
        support = (feet > self.cfg.jump.support_force).all(dim=1)
        airborne = ~(feet > self.cfg.jump.support_force).any(dim=1)
        forbidden = (force.index_select(1, self._nonfoot_indices) > 5.0).any(dim=1)
        # Gravity observations are refreshed only once per control step. Use the
        # live scalar-last quaternion here, after every physics step.
        quat = self.root_states[:, 3:7]
        cos_tilt = 1.0 - 2.0 * quat[:, :2].square().sum(dim=1)
        tilt = torch.acos(cos_tilt.clamp(-1.0, 1.0))
        velocity = self.root_states[:, 7:10]
        angular_velocity = self.root_states[:, 10:13]
        stable = (
            support
            & ~forbidden
            & (tilt < math.radians(self.cfg.jump.stable_tilt))
            & (velocity.norm(dim=1) < self.cfg.jump.stable_speed)
            & (angular_velocity.norm(dim=1) < self.cfg.jump.stable_angular_speed)
        )
        if self._deploy_aligned:
            stable &= (
                self.root_states[:, 2] - self.cfg.jump.standing_height
            ).abs() < self.cfg.jump.stable_height_tolerance
        return airborne, forbidden, tilt, velocity, angular_velocity, stable

    def _update_jump_state(self):
        dt = self.dt / self.cfg.control.decimation
        if self._deploy_aligned:
            if self._interface_warmup:
                return
            self._software_age.add_(dt)
            self.time_since_trigger[:, 0].add_(self._actor_triggered * dt)
        airborne, forbidden, tilt, velocity, angular_velocity, stable = (
            self._jump_measurements()
        )
        self._forbidden_step |= forbidden
        pending = ~self.active & (self.outcome == 0) & ~self._forbidden_step
        previously_ready = self.ready.clone()
        self._readiness_elapsed.add_(pending * ~self._readiness_achieved * dt)
        self._settle_elapsed[:] = torch.where(
            pending & stable, self._settle_elapsed + dt, 0.0
        )
        self.ready[:] = pending & (
            self._settle_elapsed >= self.cfg.jump.settle_time - 1e-6
        )
        self._readiness_achieved |= self.ready
        self._update_readiness_reward(pending, stable)
        self._wait_elapsed.add_((self.ready & previously_ready) * dt)

        running = (
            self.active
            & (self.outcome <= 1)
            & ~self._forbidden_step
            & ~self._recovery_complete
        )
        if not self._deploy_aligned:
            self.time_since_trigger[:, 0].add_(running * dt)
        initial_flight = running & ~self.touchdown
        tracking_peak = initial_flight & airborne & ~self.apex_recorded
        first_air_sample = tracking_peak & (self._flight_elapsed == 0)
        self._flight_elapsed[:] = torch.where(
            initial_flight & airborne, self._flight_elapsed + dt, 0.0
        )
        self.flight_confirmed |= initial_flight & (
            self._flight_elapsed >= self.cfg.jump.flight_confirmation_time - 1e-6
        )
        self.peak_height[:] = torch.where(
            tracking_peak,
            torch.where(
                first_air_sample,
                self.root_states[:, 2],
                torch.maximum(self.peak_height, self.root_states[:, 2]),
            ),
            self.peak_height,
        )
        self.ascent_confirmed |= (
            initial_flight
            & airborne
            & self.flight_confirmed
            & (velocity[:, 2] > self.cfg.jump.ascent_speed)
        )
        apex = (
            initial_flight
            & airborne
            & self.ascent_confirmed
            & ~self.apex_recorded
            & (velocity[:, 2] <= 0.0)
        )
        error = (self.peak_height - self.goal_height[:, 0]) / 0.1
        self._apex_pulse.add_(apex * torch.exp(-error.square()))
        self.apex_recorded |= apex
        self.touchdown |= initial_flight & self.flight_confirmed & ~airborne

        # Outcome 1 is still running during recovery. Account before completion
        # so this interval's earned pulse survives a later terminal substep.
        # Launch qualification gates landing below, never this extra guidance.
        self._update_touchdown_stability_reward(dt, running, stable)

        qualified_running = running
        if self._landing_qualification == "valid_launch":
            # Qualification must see this physics sample's launch exit, not the
            # previous sample's latch. Legacy keeps its historical late update.
            self._update_launch_complete(airborne)
            qualified_running = running & self.launch_complete
        landing = qualified_running & self.touchdown & stable
        self._landing_elapsed[:] = torch.where(landing, self._landing_elapsed + dt, 0.0)
        # Advance recovery only for success latched on an earlier substep.
        self._recovery_elapsed.add_((qualified_running & (self.outcome == 1)) * dt)
        landed = (
            (self.outcome == 0)
            & qualified_running
            & (self._landing_elapsed >= self.cfg.jump.landing_time - 1e-6)
        )
        self._landing_pulse.add_(landed)
        self.outcome[landed] = 1
        self._recovery_complete |= (
            qualified_running
            & (self.outcome == 1)
            & (self._recovery_elapsed >= self.cfg.jump.recovery_time - 1e-6)
        )
        readiness_deadline = (
            pending
            & ~self._readiness_achieved
            & (self._readiness_elapsed >= self.cfg.jump.readiness_deadline - 1e-6)
        )
        if self._deploy_aligned:
            readiness_deadline.zero_()
        deadline = readiness_deadline | (
            running
            & ~self._recovery_complete
            & (self.time_since_trigger[:, 0] >= self.cfg.jump.event_deadline - 1e-6)
        )
        self.outcome[deadline] = 3
        # A late physical failure overrides a previously latched landing.
        self.outcome[self._forbidden_step] = 2
        self.ready &= self.outcome == 0
        if self._landing_qualification == "legacy":
            self._update_launch_complete(airborne)
        self._accumulate_rewards(dt, tilt, velocity, angular_velocity)
        # Accept automatic triggers at this sample boundary, after accounting
        # for the preceding physics interval. Match manual triggers' zero clock.
        # Constructor reset may settle but must never consume an event trigger.
        if (
            not self._deploy_aligned
            and not self._interactive
            and not self._constructing
        ):
            auto = self.ready & (self._wait_elapsed >= self._auto_wait)
            self._accept_trigger(auto, self.goal_height)

    def _update_launch_complete(self, airborne):
        contact_exit = airborne & self.flight_confirmed
        if self._launch_exit_mode == "contact":
            launch_exit = contact_exit
        else:
            remaining_rise = (self.goal_height[:, 0] - self.root_states[:, 2]).clamp(
                min=0.0
            )
            required_vz = torch.sqrt(2.0 * self.LAUNCH_GRAVITY * remaining_rise)
            vz = self.root_states[:, 9]
            launch_exit = (vz > 0.0) & (vz >= required_vz)
            if self._launch_exit_mode == "contact_and_velocity":
                launch_exit &= contact_exit
        self.launch_complete |= (
            self.active & (self.outcome == 0) & ~self._forbidden_step & launch_exit
        )

    def _update_touchdown_stability_reward(self, dt, running, stable):
        if self._constructing or self._interface_warmup:
            return
        eligible = running & self.flight_confirmed & self.touchdown
        self._touchdown_stability_elapsed[:] = torch.where(
            eligible & stable, self._touchdown_stability_elapsed + dt, 0.0
        )
        fraction = (
            self._touchdown_stability_elapsed / self.TOUCHDOWN_STABILITY_TIME
        ).clamp(0.0, 1.0)
        best = torch.maximum(self._touchdown_stability_best, fraction)
        # Discrete best-hold progress, not a physics-time-integrated rate.
        self._touchdown_stability_pulse.add_(best - self._touchdown_stability_best)
        self._touchdown_stability_best[:] = best

    def _update_readiness_reward(self, pending, stable):
        if self._constructing:
            return
        self.metric_stable_samples.add_((pending & stable).sum())
        eligible = pending & ~self._ready_completion_paid
        fraction = (self._settle_elapsed / self.cfg.jump.settle_time).clamp(0.0, 1.0)
        # The readiness comparator tolerates float32 accumulation error at the
        # duration boundary; an accepted full hold must earn the full unit.
        fraction = torch.where(self.ready, torch.ones_like(fraction), fraction)
        best = torch.where(
            eligible, torch.maximum(self._ready_best, fraction), self._ready_best
        )
        increment = best - self._ready_best
        self._ready_best[:] = best
        self._ready_progress_pulse.add_(increment)
        first_ready = eligible & self.ready
        self._ready_completion_pulse.add_(first_ready)
        self._ready_completion_paid |= first_ready
        self.metric_ready_progress_units.add_(increment.sum().double())
        self.metric_ready_completions.add_(first_ready.sum())

    def _accumulate_rewards(self, dt, tilt, velocity, angular_velocity):
        self._accumulate_launch_rewards(dt, velocity)
        active = (self.active & ~self._recovery_complete).float()
        self._integrals["tilt"].add_(-active * (tilt / math.radians(20)).square() * dt)
        drift = (self.root_states[:, :2] - self._trigger_xy).norm(dim=1)
        self._integrals["drift"].add_(-active * (drift / 0.2).square() * dt)
        motion = velocity.square().sum(dim=1) / 0.5**2
        motion += angular_velocity.square().sum(dim=1) / 2.0**2
        self._integrals["postmotion"].add_(-active * self.touchdown * motion * dt)
        effort = (self.torques / self.actuated_torque_limits).square().mean(dim=1)
        self._integrals["torque"].add_(-effort * dt)
        self._integrals["action_change"].add_(self._action_change * dt)
        violation = (self._safe_lower - self.dof_pos).clamp(min=0.0)
        violation += (self.dof_pos - self._safe_upper).clamp(min=0.0)
        self._integrals["unsafe"].add_(
            -(violation / (self._safe_upper - self._safe_lower)).square().mean(dim=1)
            * dt
        )

    def _accumulate_launch_rewards(self, dt, velocity):
        if self._launch_exit_mode == "contact":
            supported = (
                self.contact_forces[:, self.feet_indices, 2]
                > self.cfg.jump.support_force
            ).any(dim=1)
            launch = (
                self.active
                & (self.outcome == 0)
                & supported
                & ~self.flight_confirmed
                & ~self.touchdown
                & ~self._forbidden_step
            )
        else:
            launch = (
                self.active
                & (self.outcome == 0)
                & ~self.launch_complete
                & ~self._forbidden_step
            )
        rise = self.goal_height[:, 0] - self.root_states[:, 2]
        required_velocity = torch.sqrt(
            2.0 * self.LAUNCH_GRAVITY * rise.clamp(min=self.LAUNCH_HEIGHT_GUARD)
        )
        ratio = (velocity[:, 2] / required_velocity).clamp(0.0, 1.0)
        linear_score = ratio
        quadratic_score = ratio.square()
        concave_score = 2.0 * ratio - quadratic_score
        if self._launch_score_form == "concave":
            score = concave_score
        else:
            score = (
                linear_score if self._launch_score_form == "linear" else quadratic_score
            )
        # Reaching the requested height while supported is not jump activation.
        eligible = launch & (rise > 0.0)
        best = torch.where(
            eligible, torch.maximum(self._launch_best, ratio), self._launch_best
        )
        if self._launch_reward_accounting == "integrated":
            self._integrals["launch_velocity"].add_(launch * (rise > 0.0) * score * dt)
        else:
            if self._launch_score_form == "concave":
                increment = (2.0 * best - best.square()) - (
                    2.0 * self._launch_best - self._launch_best.square()
                )
            elif self._launch_score_form == "linear":
                increment = best - self._launch_best
            else:
                increment = best.square() - self._launch_best.square()
            # Discrete progress is NOT physics-time integrated. The reader's
            # control-dt division compensates the runner's reward multiplication.
            self._integrals["launch_velocity"].add_(increment)
        # Retain eligible history in either mode; changing selectors cannot
        # rearm credit. Only an episode reset clears the per-world maximum.
        self._launch_best[:] = best
        # Integrate all counterfactual scores at physics frequency, independent
        # of the selected reward. These are diagnostics, not reward readers.
        self._integrals["launch_linear_score"].add_(
            launch * (rise > 0.0) * linear_score * dt
        )
        self._integrals["launch_quadratic_score"].add_(
            launch * (rise > 0.0) * quadratic_score * dt
        )
        self._integrals["launch_concave_score"].add_(
            launch * (rise > 0.0) * concave_score * dt
        )
        # Legacy contact mode pauses on gaps and stops on confirmed flight;
        # opt-in modes keep charging until their selected exit or event end.
        self._integrals["launch_delay"].add_(-launch.float() * dt)

    def _check_terminations_and_timeouts(self):
        # A policy can lose readiness after first settling and postpone the
        # automatic trigger forever. Preserve a bounded training episode, while
        # interactive playback may wait indefinitely for user input once ready.
        if not self._interactive:
            horizon = (self.episode_length_buf >= self.max_episode_length) & (
                (self.outcome != 2) & (self.outcome != 4)
            )
            self.outcome[horizon] = 3
        self.terminated[:] = (self.outcome == 2) | (self.outcome == 4)
        recovered = (self.outcome == 1) & self._recovery_complete
        self.timed_out[:] = (recovered | (self.outcome == 3)) & ~self.terminated
        self.to_be_reset[:] = self.terminated | self.timed_out
        if not self._constructing:
            newly_finished = self.to_be_reset & ~self._metric_episode_finished
            self.metric_finished_episodes.add_(newly_finished.sum())
            self.metric_readiness_deadlines.add_(
                (newly_finished & (self.outcome == 3) & ~self._readiness_achieved).sum()
            )
            self.metric_scheduled_trigger_failures.add_(
                (newly_finished & (self.outcome == 4)).sum()
            )
            self._metric_episode_finished |= newly_finished
        self.active &= ~self.to_be_reset

    def _reward_jump_ready_progress(self):
        return self._ready_progress_pulse / self.dt

    def _reward_jump_ready_completion(self):
        return self._ready_completion_pulse / self.dt

    def _reward_jump_apex(self):
        return self._apex_pulse / self.dt

    def _reward_jump_launch_velocity(self):
        return self._integrals["launch_velocity"] / self.dt

    def _reward_jump_launch_delay(self):
        return self._integrals["launch_delay"] / self.dt

    def _reward_jump_landing(self):
        return self._landing_pulse / self.dt

    def _reward_jump_touchdown_stability(self):
        return self._touchdown_stability_pulse / self.dt

    def _reward_jump_tilt(self):
        return self._integrals["tilt"] / self.dt

    def _reward_jump_drift(self):
        return self._integrals["drift"] / self.dt

    def _reward_jump_postmotion(self):
        return self._integrals["postmotion"] / self.dt

    def _reward_jump_torque(self):
        return self._integrals["torque"] / self.dt

    def _reward_jump_action_change(self):
        return self._integrals["action_change"] / self.dt

    def _reward_jump_unsafe(self):
        return self._integrals["unsafe"] / self.dt

    def _reward_jump_terminal_unsafe(self):
        # Ordinary rewards are masked off on true terminations by the runner.
        return (self._integrals["unsafe"] - 5.0 * self._forbidden_step) / self.dt

    def capture_state(self):
        raise NotImplementedError("Jump event snapshots are not supported")

    def restore_state(self, state):
        raise NotImplementedError("Jump event snapshots are not supported")
