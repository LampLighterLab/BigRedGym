"""One in-place, externally triggerable jump per episode on flat ground."""

import math

import torch

from gym.envs.go2.go2trot import Go2Trot


class Go2Jump(Go2Trot):
    """Outcome codes: 0 pending, 1 landed, 2 physical failure, 3 deadline.

    Success remains physically vulnerable during recovery. Only physical failure
    is a true termination; successful recovery and deadlines are timeouts.
    """

    LAUNCH_HEIGHT_GUARD = 0.001
    LAUNCH_GRAVITY = 9.81  # Flat-ground Go2's standard gravitational acceleration.
    training_metric_names = (
        "metric_ready_progress_units",
        "metric_ready_completions",
        "metric_stable_samples",
        "metric_accepted_triggers",
        "metric_finished_episodes",
        "metric_readiness_deadlines",
    )

    def __init__(self, cfg, device, headless, backend):
        self._interactive = False
        self._constructing = True
        self._launch_score_form = "quadratic"
        self._launch_reward_accounting = "integrated"
        self._launch_exit_mode = "contact"
        self._landing_qualification = "legacy"
        super().__init__(cfg, device, headless, backend)
        self._constructing = False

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
        # The runner reads done flags *after* reset for storage and logging.
        # Leave them intact until the next step's inherited _reset_buffers().

    def set_interactive_mode(self, enabled=True):
        """Toggle manual triggering; enabling rearms pending episodes' settling.

        Active or completed events are not rewritten; reset them explicitly.
        """
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be bool")
        self._interactive = enabled
        if not enabled:
            return
        pending = ~self.active & (self.outcome == 0)
        self.ready[pending] = False
        self._settle_elapsed[pending] = 0.0
        self._readiness_elapsed[pending] = 0.0
        self._readiness_achieved[pending] = False
        self._wait_elapsed[pending] = 0.0

    def trigger(self, mask, goal_height):
        """Accept ready worlds only; inputs must be bool[N], float[N, 1]."""
        if mask.shape != (self.num_envs,) or mask.dtype != torch.bool:
            raise ValueError("mask must be bool[num_envs]")
        if (
            goal_height.shape != (self.num_envs, 1)
            or not goal_height.is_floating_point()
        ):
            raise ValueError("goal_height must be float[num_envs, 1]")
        if mask.device != self.ready.device or goal_height.device != self.ready.device:
            raise ValueError("trigger inputs must be on the environment device")
        low, high = self.cfg.jump.goal_height_range
        if (
            not torch.isfinite(goal_height).all()
            or not ((goal_height >= low) & (goal_height <= high)).all()
        ):
            raise ValueError(f"goal_height must be finite and in [{low}, {high}]")
        return self._accept_trigger(mask, goal_height)

    def _accept_trigger(self, mask, goal_height):
        accepted = mask & self.ready & ~self.active & (self.outcome == 0)
        self.goal_height[accepted] = goal_height[accepted]
        self.time_since_trigger[accepted] = 0.0
        self.peak_height[accepted] = self.root_states[accepted, 2]
        self._trigger_xy[accepted] = self.root_states[accepted, :2]
        self.active |= accepted
        self.ready &= ~accepted
        if not self._constructing:
            self.metric_accepted_triggers.add_(accepted.sum())
        return accepted

    def _pre_decimation_step(self):
        # Pulses live for a complete control step, not one physics substep.
        self._apex_pulse.zero_()
        self._landing_pulse.zero_()
        self._ready_progress_pulse.zero_()
        self._ready_completion_pulse.zero_()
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
        return airborne, forbidden, tilt, velocity, angular_velocity, stable

    def _update_jump_state(self):
        dt = self.dt / self.cfg.control.decimation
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
        deadline = (
            pending
            & ~self._readiness_achieved
            & (self._readiness_elapsed >= self.cfg.jump.readiness_deadline - 1e-6)
        ) | (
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
        if not self._interactive and not self._constructing:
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
                self.outcome != 2
            )
            self.outcome[horizon] = 3
        self.terminated[:] = self.outcome == 2
        recovered = (self.outcome == 1) & self._recovery_complete
        self.timed_out[:] = (recovered | (self.outcome == 3)) & ~self.terminated
        self.to_be_reset[:] = self.terminated | self.timed_out
        if not self._constructing:
            newly_finished = self.to_be_reset & ~self._metric_episode_finished
            self.metric_finished_episodes.add_(newly_finished.sum())
            self.metric_readiness_deadlines.add_(
                (newly_finished & (self.outcome == 3) & ~self._readiness_achieved).sum()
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
