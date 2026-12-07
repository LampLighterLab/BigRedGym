import math

import torch

from gym.envs.go2.go2_se import Go2SE


class Go2SEJump(Go2SE):
    """Go2SE with a jump command (project Step 3: landing on slippery ground).

    A jump is a fixed-length window that starts when triggered: at random
    during training, by the Up arrow in play.py. The policy observes

        jump_command = [active, time remaining in the window / duration]

    During the window, three jump rewards are paid (take-off velocity, all
    feet off the ground, height gained while airborne) and the penalties that
    resist an explosive motion are switched off. Landing is judged by the
    normal walking rewards, which is where velocity estimation matters.
    """

    # * penalties that fight a jump; off while the jump window is open
    _GATED = (
        "air_time",
        "foot_clearance",
        "joint_torque",
        "joint_pos",
        "joint_speed",
        "joint_acc",
        "action_smoothness1",
        "action_smoothness2",
        "base_motion",
        "foot_drag",
        "swing_height",
    )

    def _init_buffers(self):
        super()._init_buffers()
        # * time since the last jump started; large = no jump yet
        self.jump_timer = torch.full((self.num_envs,), 100.0, device=self.device)
        self.jump_start_height = torch.zeros(self.num_envs, device=self.device)
        self.jump_active = torch.zeros(self.num_envs, device=self.device)
        self.jump_command = torch.zeros(self.num_envs, 2, device=self.device)
        # * play.py's teleop turns this off and triggers jumps with Up
        self.random_jumps = True
        # * optional joint-target clip (offsets from the default pose), as on
        # * the robot and in go2_se_jump_real. Without it the jump was learned
        # * with targets far past the limits and lost half its height (0.20
        # * -> 0.11 m) once hardening clipped them (2026-12-07)
        extra = getattr(self.cfg.jump, "target_clip_beyond_limit", None)
        self._jump_clip = extra is not None
        if self._jump_clip:
            limits = self.dof_pos_limits.index_select(0, self.actuated_dof_indices)
            default = self.default_dof_pos.index_select(1, self.actuated_dof_indices)[0]
            self._jclip_lower = limits[:, 0] - default - extra
            self._jclip_upper = limits[:, 1] - default + extra

    def _pre_decimation_step(self):
        super()._pre_decimation_step()
        if self._jump_clip:
            t = self.dof_pos_target
            t.copy_(torch.maximum(torch.minimum(t, self._jclip_upper), self._jclip_lower))

    def trigger_jump(self, mask=None):
        """Start a jump in the envs in mask (all envs if None) not already jumping."""
        if mask is None:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        mask = mask & (self.jump_timer >= self.cfg.jump.duration)
        self.jump_timer.masked_fill_(mask, 0.0)
        self.jump_start_height[:] = torch.where(
            mask, self.root_states[:, 2], self.jump_start_height
        )
        self._update_jump_command()

    def _update_jump_command(self):
        T = self.cfg.jump.duration
        active = self.jump_timer < T
        self.jump_active[:] = active.float()
        self.jump_command[:, 0] = self.jump_active
        self.jump_command[:, 1] = torch.where(
            active, 1.0 - self.jump_timer / T, torch.zeros_like(self.jump_timer)
        )

    def _post_decimation_step(self):
        super()._post_decimation_step()
        self.jump_timer += self.dt
        if self.random_jumps:
            j = self.cfg.jump
            ready = self.jump_timer >= j.duration + j.cooldown
            start = ready & (
                torch.rand(self.num_envs, device=self.device) < self.dt / j.mean_interval
            )
            self.trigger_jump(start)
        self._update_jump_command()

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        self.jump_timer.masked_fill_(reset_mask, 100.0)
        self._update_jump_command()

    # * ------------------------------------------------------------------
    # * jump rewards (positive, paid only inside the jump window)
    # * ------------------------------------------------------------------

    def _airborne(self):
        return (self.foot_contact.sum(dim=1) == 0).float()

    def _reward_jump_takeoff(self):
        # * upward (world-frame) base velocity in the first half of the window
        first_half = (self.jump_timer < 0.5 * self.cfg.jump.duration).float()
        vz = self.root_states[:, 9].clip(0.0, self.cfg.jump.max_takeoff_vel)
        return self.jump_active * first_half * vz

    def _reward_jump_flight(self):
        return self.jump_active * self._airborne()

    def _reward_jump_height(self):
        gain = self.root_states[:, 2] - self.jump_start_height
        gain = gain.clip(0.0, self.cfg.jump.max_height)
        return self.jump_active * self._airborne() * gain

    def _reward_jump_overshoot(self):
        # * height gained above max_height, from the jump start until shortly
        # * after the window (a penalty: give it a negative weight)
        j = self.cfg.jump
        near = (self.jump_timer < j.duration + 0.4).float()
        gain = self.root_states[:, 2] - self.jump_start_height
        return near * (gain - j.max_height).clip(min=0.0)

    def _reward_stand_still(self):
        # * zero command and no jump: base drift speed (L2 norm, so even a
        # * slow creep is penalized, unlike the exp tracking term); penalty
        standing = (self.commands.abs().sum(dim=1) < 1e-3).float()
        return standing * (1.0 - self._near_jump()) * self.base_lin_vel[:, :2].norm(dim=1)

    def _near_jump(self):
        return (self.jump_timer < self.cfg.jump.duration + 0.4).float()

    def _reward_jump_tilt(self):
        # * keep the body level through take-off, flight and landing (the
        # * gated base_motion no longer penalizes pitch/roll rates there);
        # * penalty: give it a negative weight
        cos = (-self.projected_gravity[:, 2]).clamp(-1.0, 1.0)
        tilt = torch.acos(cos).square()
        rate = self.base_ang_vel[:, :2].square().sum(dim=1)
        return self._near_jump() * (tilt + 0.05 * rate)

    def _reward_jump_leg_balance(self):
        # * front and rear legs push off and land together: fraction of the
        # * step where one pair is on the ground and the other is not
        # * (feet ordered FL, FR, RL, RR); penalty
        front = self.foot_contact[:, :2].mean(dim=1)
        rear = self.foot_contact[:, 2:].mean(dim=1)
        return self.jump_active * (front - rear).abs()

    def _gate_factor(self):
        # * 0 while the gated penalties are switched off, else 1
        return 1.0 - self.jump_active


def _gate(name):
    def reward(self):
        return getattr(Go2SE, f"_reward_{name}")(self) * self._gate_factor()

    reward.__name__ = f"_reward_{name}"
    return reward


for _name in Go2SEJump._GATED:
    setattr(Go2SEJump, f"_reward_{_name}", _gate(_name))


class Go2SEJumpReal(Go2SEJump):
    """Go2SEJump with extra sim-to-real gaps closed for hardware transfer.

    - action latency: the applied joint target lags the commanded one,
      target = a * previous + (1 - a) * current, with a drawn per episode
      from cfg.sim2real.latency_blend (sim and control both run at 100 Hz,
      so a fraction of a step is approximated by blending)
    - motor torque-speed curve: full torque up to knee * max joint speed,
      then falling linearly to zero at max speed (URDF velocity limits)
    Pushes, wider friction and larger sensor noise are set in the configs.
    """

    def _init_buffers(self):
        super()._init_buffers()
        n_act = self.num_actuators
        self._last_cmd_target = torch.zeros(self.num_envs, n_act, device=self.device)
        self._applied_target = torch.zeros(self.num_envs, n_act, device=self.device)
        self.latency_blend = torch.zeros(self.num_envs, 1, device=self.device)
        self._blown_up = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # * joint-target bounds (offsets from the default pose). Hardware
        # * 2026-12-04: the policy commanded the knees up to 5.7 rad past
        # * the URDF limit, so they sat on the mechanical stop at full torque
        # * through flight and touchdown (stiff-legged landings). Targets are
        # * clipped a little past the limit (enough to keep the push-off
        # * torque) and penalized past the limit away from the take-off.
        limits = self.dof_pos_limits.index_select(0, self.actuated_dof_indices)
        default = self.default_dof_pos.index_select(1, self.actuated_dof_indices)[0]
        extra = self.cfg.sim2real.target_clip_beyond_limit
        self._target_lower = limits[:, 0] - default
        self._target_upper = limits[:, 1] - default
        self._clip_lower = self._target_lower - extra
        self._clip_upper = self._target_upper + extra
        self._target_overshoot = torch.zeros(self.num_envs, device=self.device)
        # * calf joints (FL, FR, RL, RR; hip, thigh, calf) and their upper
        # * (fully straight) limit, for the landing knee penalty
        self._calf_ids = self.actuated_dof_indices[2::3]
        self._calf_upper = self.dof_pos_limits[self._calf_ids, 1]
        # * landing: first touchdown after a flight in the jump window
        self._flight_seen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._air_timer = torch.zeros(self.num_envs, device=self.device)
        # * all-feet-off time summed over the jump window (not reset by a
        # * brief toe tap)
        self._air_total = torch.zeros(self.num_envs, device=self.device)
        self._landed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.land_timer = torch.full((self.num_envs,), 100.0, device=self.device)
        # * highest base rise of the current jump, and this episode's friction
        # * (1.0 when friction is not resampled, e.g. evals)
        self._jump_peak = torch.zeros(self.num_envs, device=self.device)
        self._friction = torch.ones(self.num_envs, device=self.device)

    def _sample_latency(self, mask):
        lo, hi = self.cfg.sim2real.latency_blend
        a = lo + (hi - lo) * torch.rand(self.num_envs, 1, device=self.device)
        self.latency_blend[:] = torch.where(mask.unsqueeze(1), a, self.latency_blend)

    def trigger_jump(self, mask=None):
        # * no jumps while running fast: jumps at 2 m/s on ice mostly fell,
        # * which taught it to stand still for fast commands (real9-real12)
        if mask is None:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        mask = mask & (self.commands[:, 0].abs() <= self.cfg.sim2real.max_jump_vel_x)
        started = mask & (self.jump_timer >= self.cfg.jump.duration)
        super().trigger_jump(mask)
        self._flight_seen &= ~started
        self._air_total.masked_fill_(started, 0.0)
        self._landed &= ~started
        self.land_timer.masked_fill_(started, 100.0)
        self._jump_peak.masked_fill_(started, 0.0)

    def _pre_decimation_step(self):
        self.commands[:, 0].clamp_(max=self.cfg.sim2real.max_vel_x)
        super()._pre_decimation_step()
        # * overshoot of the policy's (unclipped) target past the joint limits
        target = self.dof_pos_target
        over = (target - self._target_upper).clip(min=0.0)
        over += (self._target_lower - target).clip(min=0.0)
        self._target_overshoot[:] = over.mean(dim=1)
        target.copy_(torch.maximum(torch.minimum(target, self._clip_upper), self._clip_lower))
        a = self.latency_blend
        self._applied_target[:] = a * self._last_cmd_target + (1 - a) * self.dof_pos_target
        self._last_cmd_target[:] = self.dof_pos_target

    def _compute_torques(self):
        commanded = self.dof_pos_target.clone()
        self.dof_pos_target[:] = self._applied_target
        torques = super()._compute_torques().view(self.num_envs, -1)
        self.dof_pos_target[:] = commanded
        # * torque-speed curve
        vel = self.dof_vel.index_select(1, self.actuated_dof_indices).abs()
        vmax = self.dof_vel_limits.index_select(0, self.actuated_dof_indices)
        knee = self.cfg.sim2real.torque_speed_knee
        frac = ((vmax - vel) / ((1.0 - knee) * vmax)).clip(0.0, 1.0)
        lim = self.actuated_torque_limits * frac
        return torch.maximum(torch.minimum(torques, lim), -lim).view(self.torques.shape)

    # * ------------------------------------------------------------------
    # * physics blow-up guard: real6 crashed with NaN actions after a
    # * value-loss spike of 1e14; an env whose state goes non-finite or
    # * absurd is zeroed (so obs/rewards stay finite) and terminated
    # * ------------------------------------------------------------------

    def _post_decimation_step(self):
        rs = self.root_states
        bad = ~(
            torch.isfinite(rs).all(dim=1)
            & torch.isfinite(self.dof_pos).all(dim=1)
            & torch.isfinite(self.dof_vel).all(dim=1)
        )
        bad |= rs[:, 7:13].nan_to_num(1e9).abs().amax(dim=1) > 30.0
        bad |= self.dof_vel.nan_to_num(1e9).abs().amax(dim=1) > 100.0
        self._blown_up = bad
        if bad.any():
            m = bad.unsqueeze(1)
            identity = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device)
            rs[:, 0:3] = torch.where(m, rs[:, 0:3].nan_to_num(0.0).clip(-1e3, 1e3), rs[:, 0:3])
            rs[:, 3:7] = torch.where(m, identity, rs[:, 3:7])
            rs[:, 7:13].masked_fill_(m, 0.0)
            self.base_quat[:] = rs[:, 3:7]
            self.base_lin_vel.masked_fill_(m, 0.0)
            self.base_ang_vel.masked_fill_(m, 0.0)
            self.dof_vel.masked_fill_(m, 0.0)
            self.dof_pos[:] = torch.where(m, self.default_dof_pos, self.dof_pos)
            self.contact_forces.masked_fill_(bad.view(-1, 1, 1), 0.0)
            self._rigid_body_pos[:] = torch.where(
                bad.view(-1, 1, 1), rs[:, None, 0:3], self._rigid_body_pos
            )
            if hasattr(self, "_rigid_body_lin_vel"):
                self._rigid_body_lin_vel.masked_fill_(bad.view(-1, 1, 1), 0.0)
            self.torques.masked_fill_(m, 0.0)
        super()._post_decimation_step()
        self._track_landing()
        self._track_fast_commands()
        gain = self.root_states[:, 2] - self.jump_start_height
        self._jump_peak[:] = torch.where(
            self.jump_active > 0, torch.maximum(self._jump_peak, gain), self._jump_peak
        )

    # * ------------------------------------------------------------------
    # * soft landing. Hardware 2026-12-04: touchdown at 3-4 g and 4x the
    # * standing foot force with the knees straight. The gated penalties
    # * stayed off until the end of the 0.6 s window, i.e. through most
    # * landings; now they return at the first touchdown after a flight,
    # * and for landing_s after it straight knees and impact are penalized.
    # * ------------------------------------------------------------------

    def _track_landing(self):
        # * a flight is all feet off for min_flight_s in the jump window (the
        # * feet leave one by one at take-off, so a single all-off step
        # * followed by a trailing toe is not a landing)
        in_air = self.foot_contact.sum(dim=1) == 0
        self._air_timer[:] = torch.where(
            in_air, self._air_timer + self.dt, torch.zeros_like(self._air_timer)
        )
        touchdown = self._flight_seen & ~in_air & ~self._landed
        self._landed |= touchdown
        self.land_timer[:] = torch.where(
            touchdown, torch.zeros_like(self.land_timer), self.land_timer + self.dt
        )
        # * scratch3: a toe tapped mid-hop kept resetting _air_timer, so the
        # * flight (and every landing penalty) went undetected; count the
        # * total airborne time in the window instead
        self._air_total += in_air.float() * self.dt * (self.jump_active > 0).float()
        self._flight_seen |= (self._air_total >= self.cfg.sim2real.min_flight_s) & (
            self.jump_active > 0
        )

    def _landing_window(self):
        return (self._landed & (self.land_timer < self.cfg.sim2real.landing_s)).float()

    def _gate_factor(self):
        # * penalties come back at touchdown instead of at the window's end;
        # * scratch3: they also stay off while still airborne after the
        # * window (high jumps outlast it; foot_clearance -60 then hit the
        # * tucked feet and hardening shrank jumps from 7-8 in to 2-4 in)
        late_flight = (self._flight_seen & ~self._landed).float()
        open_ = torch.maximum(self.jump_active * (1.0 - self._landed.float()), late_flight)
        return 1.0 - open_

    def _smooth_gate(self):
        # * leg-smoothness penalties stay partly on through the jump so the
        # * legs don't flail in the air (sim2real.jump_smooth_frac; 0 = off)
        g = self._gate_factor()
        frac = getattr(self.cfg.sim2real, "jump_smooth_frac", 0.0)
        return g + (1.0 - g) * frac

    def _reward_target_limit(self):
        # * mean target overshoot past the joint limits [rad]; free only
        # * during the take-off (jump window, until all feet are off)
        lifted = self._flight_seen | (self._air_timer > 0)
        takeoff = self.jump_active * (1.0 - lifted.float())
        return (1.0 - takeoff) * self._target_overshoot

    def _reward_landing_knee_extension(self):
        # * 1 with every knee on its straight-leg limit, 0 once each is bent
        # * landing_knee_band [rad] or more (standing is ~0.6 rad bent)
        band = self.cfg.sim2real.landing_knee_band
        calf = self.dof_pos.index_select(1, self._calf_ids)
        straight = ((calf - (self._calf_upper - band)) / band).clip(0.0, 1.0)
        # * also while falling toward touchdown: hipland 7700 still touched
        # * down on straight knees (0 of 9 bent) with the penalty only after
        # * touchdown, too late to bend them
        falling = (
            self._flight_seen & ~self._landed & (self.root_states[:, 9] < 0.0)
        ).float()
        return (self._landing_window() + falling) * straight.mean(dim=1)

    def _reward_jump_no_flight(self):
        # * second half of the jump window with no flight yet; penalty.
        # * softland3 learned to skip jumps to avoid the landing penalties
        late = (self.jump_timer > 0.5 * self.cfg.jump.duration).float()
        return self.jump_active * late * (1.0 - self._flight_seen.float())

    def _reward_landing_prep(self):
        # * reward: knees bent (landing_knee_band from straight or more)
        # * while falling after a flight, before touchdown. The landing
        # * penalties start at touchdown, too late to teach pre-bending
        band = self.cfg.sim2real.landing_knee_band
        calf = self.dof_pos.index_select(1, self._calf_ids)
        bent = ((self._calf_upper - calf) / band).clip(0.0, 1.0).mean(dim=1)
        in_air = (self.foot_contact.sum(dim=1) == 0).float()
        falling = (self.root_states[:, 9] < 0.0).float()
        return self._flight_seen.float() * ~self._landed * in_air * falling * bent

    def _reward_jump_low(self):
        # * once per jump, at the end of the window: how far the base rise
        # * fell short of jump_min_height, as a fraction; grippy floors only
        # * (8 in is required on normal ground only). scratch_real traded
        # * height for soft landings: 8-11 in at 2900 -> 2.4-3.6 in at 3200
        s = self.cfg.sim2real
        T = self.cfg.jump.duration
        ended = (self.jump_timer >= T) & (self.jump_timer - self.dt < T)
        grippy = self._friction >= s.jump_low_min_friction
        short = ((s.jump_min_height - self._jump_peak) / s.jump_min_height).clip(0.0, 1.0)
        return (ended & grippy).float() * short

    def _walk_only(self):
        return (1.0 - self.jump_active) * self._gate_factor() * (1.0 - self._landing_window())


    def _reward_foot_drag(self):
        # * walking only: back on at touchdown, the landing slide and the
        # * settling steps cost a jump ~2x what skipping it did (scratch_real
        # * from 3100: jump_no_flight -0.2 -> -0.8 in 200 its). landing_slip
        # * covers the landing.
        return Go2SE._reward_foot_drag(self) * self._walk_only()

    def _reward_swing_height(self):
        return Go2SE._reward_swing_height(self) * self._walk_only()

    def _reward_foot_clearance(self):
        return Go2SE._reward_foot_clearance(self) * self._walk_only()

    def _reward_diagonal_balance(self):
        return Go2SE._reward_diagonal_balance(self) * self._walk_only()

    def _reward_landing_slip(self):
        # * horizontal speed of the feet in contact after touchdown [m/s]
        slip = (self.foot_contact * self.foot_vel_xy).sum(dim=1)
        return self._landing_window() * slip

    def _reward_landing_impact(self):
        # * total foot force above landing_force_free x body weight, in body
        # * weights
        s = self.cfg.sim2real
        force = torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1).sum(dim=1)
        excess = (force / s.body_weight - s.landing_force_free).clip(min=0.0)
        return self._landing_window() * excess

    # * ------------------------------------------------------------------
    # * adaptive speed curriculum: widen lin_vel_x only once commands near
    # * the current top are tracked, so it never trains mostly on speeds it
    # * cannot reach (that taught it to stand still, real9-real17)
    # * ------------------------------------------------------------------

    def _track_fast_commands(self):
        if not hasattr(self, "_v_max"):
            self._v_max = self.cfg.commands.curriculum.v_start
            self._fast_sum = 0.0
            self._fast_n = 0
        s = self.cfg.sim2real
        cmd = self.commands[:, 0]
        fast = (cmd > self._v_max - s.curriculum_band) & (self._near_jump() == 0)
        n = int(self.cfg.commands.resampling_time / self.dt)
        fast &= (self.episode_length_buf % n) * self.dt > 1.0  # skip the speed-up phase
        if fast.any():
            self._fast_sum += (self.base_lin_vel[fast, 0] / cmd[fast]).sum().item()
            self._fast_n += int(fast.sum().item())

    def _reward_lin_vel_exp(self):
        # * error relative to the command above 1 m/s: with a fixed sigma of
        # * 0.25, running 0.7 m/s short at 3 m/s paid ~nothing while the
        # * running penalties grew, so standing still scored better
        # * (real17-real21). Unchanged for |cmd| <= 1 and for standing.
        error = self.commands[:, :2] - self.base_lin_vel[:, :2]
        scale = self.commands[:, :2].norm(dim=1).clamp(min=1.0)
        sigma = self.cfg.reward_settings.lin_vel_tracking_sigma
        return torch.exp(-error.square().sum(dim=1) / (sigma * scale.square()))

    def update_command_curriculum(self, iteration):
        c = self.cfg.commands.curriculum
        s = self.cfg.sim2real
        if not c.toggle:
            return
        if not hasattr(self, "_v_max"):
            self._track_fast_commands()
        if self._fast_n >= s.curriculum_min_samples:
            ratio = self._fast_sum / self._fast_n
            if ratio > s.curriculum_up:
                self._v_max = min(self._v_max + s.curriculum_step, s.v_max_final)
            elif ratio < s.curriculum_down:
                self._v_max = max(self._v_max - s.curriculum_step, c.v_start)
            if iteration % 10 == 0:
                print(f"[speed curriculum] it={iteration} v_max={self._v_max:.2f} "
                      f"track={ratio:.2f} n={self._fast_n}", flush=True)
            self._fast_sum, self._fast_n = 0.0, 0
        self.command_ranges["lin_vel_x"] = [-c.backward_ratio * self._v_max, self._v_max]

    def _check_terminations_and_timeouts(self):
        super()._check_terminations_and_timeouts()
        self.terminated |= self._blown_up

    def _resample_friction(self, reset_mask):
        # * per-episode friction with extra slippery episodes (real8 fell on
        # * nearly every mu 0.2 landing; startup sampling of 0.2-1.0 left
        # * few envs that slippery). Skipped when the range is fixed (evals).
        lo, hi = self.cfg.domain_randomization.startup.contact_friction_range
        ids = reset_mask.nonzero().flatten()
        if hi <= lo or ids.numel() == 0:
            return
        s = self.cfg.sim2real
        n = ids.numel()
        u = torch.rand(n, device=self.device)
        slip_lo, slip_hi = s.slippery_friction_range
        values = torch.where(
            torch.rand(n, device=self.device) < s.slippery_prob,
            slip_lo + (slip_hi - slip_lo) * u,
            lo + (hi - lo) * u,
        )
        self._backend.set_contact_friction(ids, values)
        self._friction[ids] = values

    def _resample_commands(self, command_mask):
        super()._resample_commands(command_mask)
        # * no fast running on ice: on slippery ground the 2 m/s commands
        # * mostly ended in falls and taught real9 to stand still for any
        # * fast command, so cap forward speed there
        s = self.cfg.sim2real
        # * at speed, cap turning to what the feet can grip (lateral accel
        # * vx * yaw <= max_lat_acc) and shrink sideways commands: 2.4 m/s
        # * with a 2 rad/s turn mostly fell and taught it to stand still
        vx = self.commands[:, 0].abs()
        yaw_max = (s.max_lat_acc / vx.clamp(min=1e-3)).clamp(max=self.command_ranges["yaw_vel"])
        vy_max = (1.0 - s.vy_shrink * (vx - 1.0).clamp(min=0.0)).clamp(min=0.3)
        vy_max = vy_max * self.command_ranges["lin_vel_y"]
        self.commands[:, 2] = torch.where(command_mask, torch.maximum(torch.minimum(self.commands[:, 2], yaw_max), -yaw_max), self.commands[:, 2])
        self.commands[:, 1] = torch.where(command_mask, torch.maximum(torch.minimum(self.commands[:, 1], vy_max), -vy_max), self.commands[:, 1])
        icy = command_mask & (self._backend.contact_friction < s.icy_friction)
        self.commands[:, 0] = torch.where(
            icy, self.commands[:, 0].clamp(max=s.icy_max_vel_x), self.commands[:, 0]
        )

    def _reset_idx(self, reset_mask):
        # * friction first, so the commands drawn on reset see it
        self._resample_friction(reset_mask)
        super()._reset_idx(reset_mask)
        self._sample_latency(reset_mask)
        m = reset_mask.unsqueeze(1)
        self._last_cmd_target.masked_fill_(m, 0.0)
        self._applied_target.masked_fill_(m, 0.0)
        self._flight_seen.masked_fill_(reset_mask, False)
        self._air_timer.masked_fill_(reset_mask, 0.0)
        self._air_total.masked_fill_(reset_mask, 0.0)
        self._landed.masked_fill_(reset_mask, False)
        self.land_timer.masked_fill_(reset_mask, 100.0)
        self._jump_peak.masked_fill_(reset_mask, 0.0)
        self._target_overshoot.masked_fill_(reset_mask, 0.0)


def _smooth(name):
    def reward(self):
        return getattr(Go2SE, f"_reward_{name}")(self) * self._smooth_gate()

    reward.__name__ = f"_reward_{name}"
    return reward


for _name in ("joint_speed", "joint_acc", "action_smoothness1", "action_smoothness2"):
    setattr(Go2SEJumpReal, f"_reward_{_name}", _smooth(_name))


class Go2SEJumpFull(Go2SEJumpReal):
    """go2_se_jump_real trained from scratch in one run. The runner's
    curriculum (Go2SEJumpFullRunnerCfg.runner.phases) calls set_phase() as
    training moves from walking to jumping to sim-to-real hardening; each
    phase sets cfg values by dotted path (e.g. "sim2real.latency_blend")
    and turns random jumps on or off."""

    def set_phase(self, settings):
        for path, value in settings.items():
            if path == "random_jumps":
                self.random_jumps = bool(value)
                continue
            obj = self.cfg
            *parents, name = path.split(".")
            for parent in parents:
                obj = getattr(obj, parent)
            setattr(obj, name, value)
        # * values cached at startup
        self.cfg.push_interval = math.ceil(self.cfg.push_robots.interval_s / self.dt)
        ranges = self.cfg.domain_randomization.episode.scale_ranges
        cached = self.domain_randomizer._episode_scale_ranges
        for name in cached:
            cached[name] = ranges[name]
        everyone = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._sample_latency(everyone)
