# AI-assisted: Go2BoxStep task (buffers, beat clock, reference, observations,
# rewards) written from BOXSTEP_PROJECT_MAP.md. Built on Go2 since 2026-11-20
# (PR review): it only borrows the residual-on-a-reference control from Go2Trot.
import math

import torch

from gym.envs.go2 import boxstep_reference as reference
from gym.envs.go2.go2 import Go2
from gym.utils.sampling import masked_update, torch_rand_float


class Go2BoxStep(Go2):
    """Waltz box step driven by a beat clock (trot pairs forward/back, pace sideways).

    The reference supplies absolute joint angles in gait_reference (default joint
    angles are zero), and the policy adds dof_pos_target corrections on top. All
    beat-clock math lives in boxstep_reference, shared with the deploy code.
    """

    def _init_buffers(self):
        super()._init_buffers()
        self._create_boxstep_buffers()
        self._update_clock_observations()
        self._update_gait_reference()

    def _create_boxstep_buffers(self):
        settings = self.cfg.boxstep

        def create_column(width=1, fill=0.0, dtype=torch.float):
            return torch.full(
                (self.num_envs, width), fill, dtype=dtype, device=self.device
            )

        nominal_tempo_bpm = sum(settings.tempo_bpm_range) / 2.0
        nominal_step_size_m = sum(settings.step_size_range) / 2.0
        # Beat clock state: time since beat 1 of the box, and the beat period.
        self.beat_time = create_column()
        self.beat_period = create_column(fill=60.0 / nominal_tempo_bpm)
        self.step_size = create_column(fill=nominal_step_size_m)
        # Clock observations: music clock (sin, cos), tempo, beat of the box.
        self.beat_clock_obs = create_column(2)
        self.tempo_bpm = create_column(fill=nominal_tempo_bpm)
        self.beat_of_box_obs = create_column(reference.BEATS_PER_BOX)
        # Reference outputs.
        self.gait_reference = torch.zeros_like(self.dof_pos_target)
        self.reference_foot_positions = torch.zeros(
            self.num_envs, 4, 3, dtype=torch.float, device=self.device
        )
        self.scheduled_stance = create_column(4, True, torch.bool)
        self.reference_body_velocity = create_column(2)
        # Touchdown counting.
        self.touchdown_count = create_column(4)
        self.previous_foot_contact = create_column(4, True, torch.bool)
        self.new_touchdown = create_column(4, False, torch.bool)
        # Body position and heading when the current beat started (world xy),
        # and the displacement since then in that start frame (critic only).
        self.beat_start_position = create_column(2)
        self.beat_start_yaw = create_column()
        self.beat_displacement = create_column(2)

        self._actuated_dof_pos_limits = self.dof_pos_limits.index_select(
            0, self.actuated_dof_indices
        )
        # Robot-matched command path (2026-11-30): the deploy stack low-pass
        # filters the policy's corrections and the command reaches the motors
        # after a delay. filtered_correction is the filter state;
        # previous_pd_targets holds the full PD targets of the last two control
        # steps, which stay in force until a newer command has arrived.
        self.filtered_correction = torch.zeros_like(self.dof_pos_target)
        self.previous_pd_targets = torch.zeros(
            2, *self.dof_pos_target.shape, device=self.device
        )
        self.action_delay_substeps = torch.zeros(
            self.num_envs, 1, dtype=torch.long, device=self.device
        )
        self._substep = 0
        neutral_feet = reference.compute_neutral_foot_positions(
            settings.standing_height_m, self.device
        )
        standing_angles = reference.solve_leg_joint_angles(neutral_feet.unsqueeze(0))
        self._standing_dof_pos = torch.zeros(1, self.num_dof, device=self.device)
        self._standing_dof_pos[:, self.actuated_dof_indices] = standing_angles

    # ------------------------------------------------------
    #
    # Clock and reference
    #
    # ------------------------------------------------------

    def _compute_beat_state(self):
        """Return (beat_index, beat_fraction) (N,) from the shared beat clock."""
        return reference.compute_beat_state(
            self.beat_time.squeeze(1), self.beat_period.squeeze(1)
        )

    def _post_physics_step(self):
        super()._post_physics_step()
        # Runs once per physics substep.
        self.beat_time.add_(self.dt / self.cfg.control.decimation)

    def _update_clock_observations(self):
        beat_index, beat_fraction = self._compute_beat_state()
        self.beat_clock_obs[:] = reference.compute_beat_clock(beat_fraction)
        self.beat_of_box_obs[:] = reference.compute_beat_of_box(beat_index)

    def _update_gait_reference(self):
        settings = self.cfg.boxstep
        beat_index, beat_fraction = self._compute_beat_state()
        step_size = self.step_size.squeeze(1)
        self.reference_foot_positions[:] = reference.compute_reference_foot_positions(
            self.beat_time.squeeze(1),
            self.beat_period.squeeze(1),
            settings.swing_fraction,
            step_size,
            settings.standing_height_m,
            settings.swing_clearance_m,
            settings.forward_back_clearance_m,
        )
        # The PD loop gets gain-compensated targets; rewards use the reference.
        command_foot_positions = reference.compute_command_foot_positions(
            self.reference_foot_positions,
            beat_index,
            beat_fraction,
            settings.swing_fraction,
            settings.standing_height_m,
            settings.command_lift_gain,
            settings.stance_push_m,
            settings.command_step_gain,
            step_size,
            settings.swing_reach_fraction,
            settings.swing_clearance_m,
            settings.forward_back_clearance_m,
            settings.swing_lift_fraction,
        )
        self.gait_reference[:] = reference.solve_leg_joint_angles(
            command_foot_positions
        )
        self.scheduled_stance[:] = reference.compute_scheduled_stance(
            beat_index, beat_fraction, settings.swing_fraction
        )
        self.reference_body_velocity[:] = reference.compute_body_velocity(
            beat_index,
            beat_fraction,
            settings.swing_fraction,
            step_size,
            self.beat_period.squeeze(1),
        )

    def _pre_decimation_step(self):
        # Shift the command history: [one step old, two steps old].
        self.previous_pd_targets[1] = self.previous_pd_targets[0]
        self.previous_pd_targets[0] = self._compute_pd_target()
        self._update_gait_reference()
        # Low-pass filter the policy's correction exactly like the deploy stack:
        # filtered = alpha * new + (1 - alpha) * filtered_previous.
        alpha = self._compute_action_filter_alpha()
        self.filtered_correction.mul_(1.0 - alpha).add_(alpha * self.dof_pos_target)
        reference_pos = self.gait_reference + self.default_dof_pos.index_select(
            1, self.actuated_dof_indices
        )
        # Bound the full PD target (reference + correction) to the joint limits;
        # keep the applied correction so observations and action rewards see it.
        self.filtered_correction.clamp_(
            min=self._actuated_dof_pos_limits[:, 0] - reference_pos,
            max=self._actuated_dof_pos_limits[:, 1] - reference_pos,
        )
        # Observations and action-history rewards see the filtered correction,
        # as the deploy stack's dof_pos_target observation does.
        self.dof_pos_target[:] = self.filtered_correction
        self._substep = 0

    def _compute_action_filter_alpha(self):
        time_constant = self.cfg.boxstep.action_filter_time_constant_s
        if time_constant <= 0.0:
            return 1.0
        return 1.0 - math.exp(-self.dt / time_constant)

    def _compute_pd_target(self):
        """Full PD position target: reference + filtered correction + default."""
        default_pos = self.default_dof_pos.index_select(1, self.actuated_dof_indices)
        return self.gait_reference + self.dof_pos_target + default_pos

    def _pre_compute_torques(self):
        self._substep += 1

    def _compute_torques(self):
        """PD on reference + policy correction (+ default, zero for this task)."""
        pos = self.dof_pos.index_select(1, self.actuated_dof_indices)
        vel = self.dof_vel.index_select(1, self.actuated_dof_indices)
        # Command delay of d physics substeps: at substep j (1..D) of this
        # control step, this step's command has arrived if j > d, the previous
        # one if j + D > d, else the one before that (d is at most 2D - 1).
        decimation = self.cfg.control.decimation
        arrived_now = self._substep > self.action_delay_substeps
        arrived_previous = self._substep + decimation > self.action_delay_substeps
        target = torch.where(
            arrived_now,
            self._compute_pd_target(),
            torch.where(
                arrived_previous,
                self.previous_pd_targets[0],
                self.previous_pd_targets[1],
            ),
        )
        torques = (
            self.p_gains * (target - pos)
            + self.d_gains * (self.dof_vel_target - vel)
            + self.tau_ff
        )
        return torch.clip(
            torques, -self.actuated_torque_limits, self.actuated_torque_limits
        ).view(self.torques.shape)

    # ------------------------------------------------------
    #
    # Reset and commands
    #
    # ------------------------------------------------------

    def reset_to_basic(self, reset_mask):
        """Reset to the standing pose (leg IK of the neutral feet)."""
        super().reset_to_basic(reset_mask)
        masked_update(self.dof_pos, self._standing_dof_pos, reset_mask)

    def _reset_system(self, reset_mask):
        super()._reset_system(reset_mask)
        settings = self.cfg.boxstep
        tempo_bpm = torch_rand_float(
            *settings.tempo_bpm_range, (self.num_envs, 1), device=self.device
        )
        step_size = torch_rand_float(
            *settings.step_size_range, (self.num_envs, 1), device=self.device
        )
        starting_beat = torch.randint(
            reference.BEATS_PER_BOX, (self.num_envs, 1), device=self.device
        )
        beat_period = 60.0 / tempo_bpm
        masked_update(self.beat_period, beat_period, reset_mask)
        masked_update(self.tempo_bpm, tempo_bpm, reset_mask)
        masked_update(self.step_size, step_size, reset_mask)
        # Episodes start on a beat boundary of a random beat of the box.
        masked_update(self.beat_time, starting_beat * beat_period, reset_mask)
        # Command delay for this episode, in physics substeps (0 to max).
        substep_s = self.dt / self.cfg.control.decimation
        max_delay = min(
            int(round(settings.max_action_delay_s / substep_s)),
            2 * self.cfg.control.decimation - 1,
        )
        delay = torch.randint(max_delay + 1, (self.num_envs, 1), device=self.device)
        masked_update(self.action_delay_substeps, delay, reset_mask)
        self.touchdown_count.masked_fill_(reset_mask.unsqueeze(1), 0.0)
        self.previous_foot_contact.masked_fill_(reset_mask.unsqueeze(1), True)
        self.new_touchdown.masked_fill_(reset_mask.unsqueeze(1), False)
        self._record_beat_start(reset_mask)

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        # Corrections start at zero, on top of the reference.
        self.dof_pos_target.masked_fill_(reset_mask.unsqueeze(1), 0.0)
        self.filtered_correction.masked_fill_(reset_mask.unsqueeze(1), 0.0)
        self._update_gait_reference()
        current_target = self._compute_pd_target()
        for history in self.previous_pd_targets:
            masked_update(history, current_target, reset_mask)
        masked_update(
            self.dof_pos_history,
            self.dof_pos_target.tile(1, 3),
            reset_mask,
        )
        self._update_clock_observations()

    def _check_terminations_and_timeouts(self):
        super()._check_terminations_and_timeouts()
        # End the episode on large pitch or roll (falling over the front, as the
        # real robot did), before the body or head reaches the ground.
        limit = self.cfg.boxstep.termination_tilt_rad
        tilted = torch.linalg.norm(self.projected_gravity[:, :2], dim=1) > math.sin(
            limit
        )
        self.terminated |= tilted

    def _resample_commands(self, command_mask):
        """No velocity commands in the box step: commands stay zero."""
        return None

    # ------------------------------------------------------
    #
    # Contacts
    #
    # ------------------------------------------------------

    def _post_decimation_step(self):
        super()._post_decimation_step()
        self._update_clock_observations()
        # Refresh the schedule at the new time so rewards and contacts agree.
        self._update_gait_reference()
        self._count_touchdowns()
        self._record_beat_start(self._starts_new_beat())
        self._update_beat_displacement()

    def _starts_new_beat(self):
        """Return (N,) bool: True on the first control step of a beat."""
        _, beat_fraction = self._compute_beat_state()
        return beat_fraction * self.beat_period.squeeze(1) < self.dt

    def _compute_base_yaw(self):
        """Return the body's heading (N,) in rad from base_quat (x, y, z, w)."""
        x, y, z, w = self.base_quat.unbind(dim=1)
        return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def _record_beat_start(self, mask):
        masked_update(self.beat_start_position, self.root_states[:, :2], mask)
        masked_update(self.beat_start_yaw, self._compute_base_yaw().unsqueeze(1), mask)
        self.beat_displacement.masked_fill_(mask.unsqueeze(1), 0.0)

    def _update_beat_displacement(self):
        """Body displacement since the beat started, in the beat-start frame."""
        world_shift = self.root_states[:, :2] - self.beat_start_position
        cos_yaw = torch.cos(self.beat_start_yaw.squeeze(1))
        sin_yaw = torch.sin(self.beat_start_yaw.squeeze(1))
        self.beat_displacement[:, 0] = (
            cos_yaw * world_shift[:, 0] + sin_yaw * world_shift[:, 1]
        )
        self.beat_displacement[:, 1] = (
            -sin_yaw * world_shift[:, 0] + cos_yaw * world_shift[:, 1]
        )

    def _detect_foot_contact(self):
        """Return (N, 4) bool: vertical foot force above the contact threshold."""
        vertical_force = self.contact_forces[:, self.feet_indices, 2]
        return vertical_force > self.cfg.reward_settings.foot_contact_force_n

    def _count_touchdowns(self):
        foot_contact = self._detect_foot_contact()
        self.new_touchdown[:] = foot_contact & ~self.previous_foot_contact
        # The first control step of each beat clears that beat's count.
        self.touchdown_count.masked_fill_(self._starts_new_beat().unsqueeze(1), 0.0)
        self.touchdown_count.add_(self.new_touchdown.float())
        self.previous_foot_contact[:] = foot_contact

    def _count_allowed_touchdowns(self):
        """Return (N, 1): one scheduled touchdown per foot on moving beats."""
        beat_index, _ = self._compute_beat_state()
        is_moving = reference.BEAT_IS_MOVING.to(self.device)[beat_index]
        return is_moving.float().unsqueeze(1)

    # ------------------------------------------------------
    #
    # Rewards
    #
    # ------------------------------------------------------

    def _foot_contact_strength(self):
        """Map upward foot load smoothly from zero to nominal body weight."""
        load = torch.clamp(
            self.contact_forces[:, self.feet_indices, 2]
            / (9.81 * self._backend.link_mass.sum(dim=1, keepdim=True)),
            min=0.0,
            max=1.0,
        )
        return load.square() * (3.0 - 2.0 * load)

    def _reward_scheduled_support(self):
        """1 when every foot scheduled as stance is in contact, else 0.

        All-or-nothing: run Nov13_01-51-32_ held one leg up because the earlier
        fraction-of-feet version still paid 0.75 on three feet.
        """
        missing = self.scheduled_stance & ~self._detect_foot_contact()
        return (~missing.any(dim=1)).float()

    # AI-assisted: rest-phase support (2026-12-01).
    def _reward_rest_support(self):
        """1 when all four feet are down after both swings of a moving beat.

        Zero during the swings and on hold beats (scheduled_support covers
        those). Run Dec01_20-01-31_ lifted planted feet 11 % of the time, 62 %
        of it after the swings while the body still moved over them; raising
        scheduled_support on every phase (run Dec01_06-16-49_) shortened the
        steps instead.
        """
        beat_index, beat_fraction = self._compute_beat_state()
        moving = reference.BEAT_IS_MOVING.to(self.device)[beat_index]
        after_swings = beat_fraction >= 2.0 * self.cfg.boxstep.swing_fraction
        all_down = self._detect_foot_contact().all(dim=1)
        return (moving & after_swings & all_down).float()

    def _reward_swing_contact(self):
        """Penalize load carried by feet scheduled as swing."""
        scheduled_swing = (~self.scheduled_stance).float()
        return -torch.mean(scheduled_swing * self._foot_contact_strength(), dim=1)

    def _reward_tracking_body_velocity(self):
        """Body velocity follows reference_body_velocity (body frame, xy)."""
        error = self.reference_body_velocity - self.base_lin_vel[:, :2]
        width = self.cfg.boxstep.velocity_tracking_width
        return torch.exp(-torch.sum(torch.square(error), dim=1) / width**2)

    def _reward_tracking_beat_displacement(self):
        """Body has moved d * p(s) along this beat's direction since the beat began.

        Position, not velocity: run Nov13_02-32-57_ covered 19-67 % of each step
        because the velocity reward is zero-target most of the time. By the end
        of a moving beat p = 1, so the target is the full step; on hold beats
        the direction is zero, so the target is to stay put.
        """
        width = self.cfg.boxstep.displacement_tracking_width
        return torch.exp(-self._beat_displacement_error() / width**2)

    def _beat_displacement_error(self):
        """Return (N,) squared distance from this beat's displacement target [m^2]."""
        beat_index, beat_fraction = self._compute_beat_state()
        body_progress = reference.compute_body_progress(
            beat_index, beat_fraction, self.cfg.boxstep.swing_fraction
        )
        direction = reference.BEAT_DIRECTIONS.to(self.device)[beat_index]
        target = (self.step_size.squeeze(1) * body_progress).unsqueeze(1) * direction
        return torch.sum(torch.square(self.beat_displacement - target), dim=1)

    # AI-assisted: narrow twin of the displacement reward (run 10).
    def _reward_tracking_beat_displacement_fine(self):
        """Narrow-kernel twin of tracking_beat_displacement (width 0.07 m).

        The wide kernel gives gradient far from the corner; this one rewards
        landing on it. Run Dec01_04-51-26_ stopped 9 cm short of its forward
        steps, where the wide kernel still pays 0.82.
        """
        width = self.cfg.boxstep.displacement_fine_width
        return torch.exp(-self._beat_displacement_error() / width**2)

    def _is_hold_beat(self):
        """Return (N,) bool, True on the box's hold beats."""
        beat_index, _ = self._compute_beat_state()
        return ~reference.BEAT_IS_MOVING.to(self.device)[beat_index]

    def _reward_orientation(self):
        """Reward a level body, strictly on hold beats.

        Moving beats keep Go2's kernel exp(-g_xy^2 / tracking_sigma), which
        allows the sway of a pace step. Hold beats use exp(-(g_xy / width)^2)
        with orientation_width 0.1 (about 6 deg): with Go2's kernel run
        Nov30_22-11-34_ stood 7.7 deg tilted through every hold, and with the
        strict kernel on every beat run Nov30_23-28-26_ held still but
        stopped stepping cleanly.
        """
        gravity_xy = self.projected_gravity[:, :2]
        loose = torch.exp(
            -torch.square(gravity_xy) / self.cfg.reward_settings.tracking_sigma
        )
        strict = torch.exp(
            -torch.square(gravity_xy / self.cfg.boxstep.orientation_width)
        )
        hold = self._is_hold_beat().unsqueeze(1)
        return torch.sum(torch.where(hold, strict, loose), dim=1)

    def _reward_ang_vel_xy(self):
        """Reward low roll/pitch rate on hold beats only (zero on moving beats)."""
        rate = self.base_ang_vel[:, :2] / self.scales["base_ang_vel"]
        return torch.sum(self._sqrdexp(rate), dim=1) * self._is_hold_beat()

    def _reward_swing_height_tracking(self):
        """Swing feet follow the reference lift: exp(-(err / width)^2).

        Error between each scheduled-swing foot's height above the ground and
        the reference lift at that instant, averaged over swinging feet (0 when
        none swing). Two-sided, so it pays for lifting and for not over-lifting.
        Added after the real robot caught its front feet on a forward step.
        """
        settings = self.cfg.boxstep
        reference_lift = (
            self.reference_foot_positions[..., 2] + settings.standing_height_m
        )
        foot_clearance = (
            self._rigid_body_pos[:, self.feet_indices, 2] - settings.foot_radius_m
        )
        error = foot_clearance - reference_lift
        score = torch.exp(-torch.square(error / settings.swing_height_width_m))
        swinging = (~self.scheduled_stance).float()
        return torch.sum(score * swinging, dim=1) / swinging.sum(dim=1).clamp(min=1.0)

    def _reward_stance_foot_placement(self):
        """Feet scheduled as stance sit where the reference puts them under the hip.

        Horizontal (x, y) error in each hip frame, from the measured joint
        angles; exp(-err^2 / width^2), averaged over the stance feet. Run
        Nov13_15-31-54_ left the back-right foot about 20 cm behind its hip and
        22 cm under the body on beats 2-3.
        """
        joint_angles = self.dof_pos.index_select(1, self.actuated_dof_indices)
        feet = reference.compute_foot_positions(joint_angles)
        error = feet[..., :2] - self.reference_foot_positions[..., :2]
        width = self.cfg.boxstep.foot_placement_width
        score = torch.exp(-torch.sum(torch.square(error), dim=2) / width**2)
        stance = self.scheduled_stance.float()
        return torch.sum(score * stance, dim=1) / stance.sum(dim=1).clamp(min=1.0)

    # AI-assisted: hold pose (user, 2026-12-01).
    def _reward_hold_pose(self):
        """Feet on their reference spots once a step has landed, and in holds.

        exp(-|foot_xy - reference_xy|^2 / width^2) averaged over the four
        feet, width hold_pose_width (4 cm), in hip frames. Active on hold
        beats (reference = neutral standing pose) and, since 2026-12-01, after
        both swings of a sideways beat (all feet down). Holds only: run
        Dec02_00-16-11_ settled within 3-4.5 cm, but the back step left the
        diagonal pairs about 3 cm apart front to back, and nothing fixed it
        before the last hold (front-right foot out of place, user). Run
        Dec01_20-54-28_ planted its feet wider than standing; the
        stance_foot_placement width (10 cm) pays 0.9 for 3 cm of error.
        """
        joint_angles = self.dof_pos.index_select(1, self.actuated_dof_indices)
        feet = reference.compute_foot_positions(joint_angles)
        error = feet[..., :2] - self.reference_foot_positions[..., :2]
        width = self.cfg.boxstep.hold_pose_width
        score = torch.exp(-torch.sum(torch.square(error), dim=2) / width**2)
        beat_index, beat_fraction = self._compute_beat_state()
        moving = reference.BEAT_IS_MOVING.to(self.device)[beat_index]
        # Sideways beats only: there the reference is the neutral pose once
        # both pairs have landed. On forward and back beats the body still
        # moves after landing, so the target moves with it, and paying for it
        # rewarded short steps (forward 57 % in Dec02_01-39-36_).
        trot = reference.BEAT_IS_TROT.to(self.device)[beat_index]
        sideways = moving & ~trot
        landed = sideways & (beat_fraction >= 2.0 * self.cfg.boxstep.swing_fraction)
        # AI-assisted: forward and back beats once the body has stopped
        # (s >= body window), where the reference is the neutral pose again.
        # Dec02_16-37-17_ held its rear feet 4-7 cm ahead of/behind their hips
        # (diagonal pairs landing apart on forward/back steps, user: legs
        # spread when standing), and sideways steps do not fix x (2026-12-02).
        window = reference.compute_body_window(
            beat_index, beat_fraction, self.cfg.boxstep.swing_fraction
        )
        settled = moving & trot & (beat_fraction >= window)
        return score.mean(dim=1) * (self._is_hold_beat() | landed | settled)

    # AI-assisted: swing-foot placement (2026-12-01).
    def _reward_swing_foot_placement(self):
        """Swinging feet follow the reference path in the horizontal plane.

        exp(-|foot_xy - reference_xy|^2 / width^2) in hip frames, averaged
        over the feet scheduled as swing (zero when none swing), width
        foot_placement_width (10 cm). Nothing scored where a swing foot went
        horizontally: in Dec02_02-19-51_ the lead feet of the forward and back
        beats landed 7 and 0 cm from the hip along the step instead of 16, and
        the forward step stalled (body moved 0.5 of 3.9 cm in the lead swing).
        """
        joint_angles = self.dof_pos.index_select(1, self.actuated_dof_indices)
        feet = reference.compute_foot_positions(joint_angles)
        error = feet[..., :2] - self.reference_foot_positions[..., :2]
        width = self.cfg.boxstep.foot_placement_width
        score = torch.exp(-torch.sum(torch.square(error), dim=2) / width**2)
        swing = (~self.scheduled_stance).float()
        return torch.sum(score * swing, dim=1) / swing.sum(dim=1).clamp(min=1.0)

    # AI-assisted: flight penalty (2026-12-02).
    def _reward_flight(self):
        """-1 when all four feet are off the ground on a moving beat.

        The box step has no flight phase. With kp 30 the lead pair lands late
        (s = 0.36-0.38 instead of 0.23 in Dec02_04-20-08_) while the follow
        pair lifts on time, so all four feet were off 5-8 % of moving beats
        (stop rule: < 2 %). A vertical phase lead made it worse
        (Dec02_06-10-26_); this lets the policy choose how to avoid it.
        """
        beat_index, _ = self._compute_beat_state()
        moving = reference.BEAT_IS_MOVING.to(self.device)[beat_index]
        airborne = ~self._detect_foot_contact().any(dim=1)
        return -(moving & airborne).float()

    def _reward_tracking_ang_vel(self):
        """Yaw rate held at zero: exp(-(omega_z / width)^2).

        Overrides Go2's version, which squares the error twice, so turning
        at 0.28 rad/s cost 0.06 % of the reward; run Nov13_02-15-31_ drifted
        5-44 deg clockwise over two boxes.
        """
        width = self.cfg.boxstep.yaw_rate_tracking_width
        return torch.exp(-torch.square(self.base_ang_vel[:, 2] / width))

    def _reward_stance_foot_slip(self):
        """Penalize horizontal speed of planted feet (scheduled stance, in contact)."""
        planted = self.scheduled_stance & self._detect_foot_contact()
        foot_speed_squared = torch.sum(
            torch.square(self._rigid_body_lin_vel[:, self.feet_indices, :2]), dim=2
        )
        return -torch.sum(planted * foot_speed_squared, dim=1)

    def _reward_extra_touchdowns(self):
        """Penalize each touchdown beyond the ones scheduled in this beat."""
        extra = self.new_touchdown & (
            self.touchdown_count > self._count_allowed_touchdowns()
        )
        return -extra.sum(dim=1).float()

    def _reward_correction_size(self):
        """Penalize large policy corrections, in units of the action scale."""
        normalized = self.dof_pos_target / self.scales["dof_pos_target"]
        return -torch.mean(torch.square(normalized), dim=1)
