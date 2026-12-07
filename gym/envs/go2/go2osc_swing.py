"""Fixed-trot locomotion with shared swing height and stride targets."""

import math

import torch
import torch.nn.functional as F

from gym.envs.go2.go2osc import Go2Osc
from gym.envs.go2.go2_oscillators import desired_force
from gym.utils.sampling import masked_update
from gym.utils.torch_quat import quat_apply


class Go2OscSwing(Go2Osc):
    swing_observer = None

    def _init_buffers(self):
        super()._init_buffers()
        swing = self.cfg.swing
        self.yaw_rate_sigma = getattr(
            self.cfg.reward_settings, "yaw_rate_sigma_rad_s", 0.25
        )
        # Saved configs without Huber settings keep their original normalized loss.
        height_delta = getattr(swing, "height_huber_delta_m", swing.height_tolerance_m)
        length_delta = getattr(swing, "length_huber_delta_m", swing.length_tolerance_m)
        self.height_huber_delta = height_delta / swing.height_tolerance_m
        self.length_huber_delta = length_delta / swing.length_tolerance_m
        self.swing_tracking_loss_scale = getattr(swing, "tracking_loss_scale", 1.0)

        # Retain one observation slot per foot for existing checkpoints.
        self.swing_height_command = torch.zeros_like(self.phase)
        self.swing_length_command = torch.zeros_like(self.phase)
        self.proprio_history = self.phase.new_zeros((self.num_envs, 8 * 42))
        self.manual_swing_height = None
        self.manual_swing_length = None
        self.swing_start_xy = self.phase.new_zeros((*self.phase.shape, 2))
        self.swing_heading = torch.zeros_like(self.swing_start_xy)
        self.full_swing = torch.zeros_like(self.phase, dtype=torch.bool)
        self.previous_tip = self.phase.new_zeros((*self.phase.shape, 3))
        self.episode_heading = self.phase.new_zeros((self.num_envs, 2))
        self.previous_heading = torch.zeros_like(self.episode_heading)
        self.forward_axis = self.phase.new_tensor((1.0, 0.0, 0.0))
        self.trot_offsets = self.phase.new_tensor((0.0, math.pi, math.pi, 0.0))
        self.foot_center_offset = self.phase.new_tensor(swing.foot_center_offset_m)
        self.foot_bottom_offset = self.phase.new_tensor(
            (0.0, 0.0, -swing.foot_radius_m)
        )

        self.height_cost = torch.zeros_like(self.phase[:, 0])
        self.length_cost = torch.zeros_like(self.height_cost)
        self.slip_cost = torch.zeros_like(self.height_cost)
        self.contact_cost = torch.zeros_like(self.height_cost)

    def _resample_commands(self, command_mask):
        self.commands[command_mask] = 0.0

    def _advance_oscillators(self):
        dt = self.dt / self.cfg.control.decimation
        self.phase = (self.phase + math.tau * self.cfg.osc.omega * dt).remainder(
            math.tau
        )

    def _update_oscillator_observations(self):
        self.measured_grf = self._vertical_grndforce()
        self.target_grf = desired_force(self.phase, self.cfg.osc.amplitude)
        self.phase_obs = torch.cat((self.phase.sin(), self.phase.cos()), dim=1)
        self.phase_frequency.fill_(self.cfg.osc.omega)

    def _vertical_grndforce(self):
        return super()._vertical_grndforce().clamp_max(3.0)

    def _check_terminations_and_timeouts(self):
        super()._check_terminations_and_timeouts()
        upright_limit = -math.cos(math.radians(self.cfg.env.max_tilt_deg))
        self.terminated |= self.projected_gravity[:, 2] > upright_limit

    def _proprio_frame(self):
        sensor = self.cfg.estimator_sensors
        gyro = self.base_ang_vel
        gravity = self.projected_gravity
        pos = self.dof_pos_obs
        vel = self.dof_vel
        if sensor.add_noise:
            gyro = gyro + torch.randn_like(gyro) * sensor.gyro_noise_std
            gravity = gravity + torch.randn_like(gravity) * sensor.gravity_noise_std
            pos = pos + torch.randn_like(pos) * sensor.joint_pos_noise_std
            vel = vel + torch.randn_like(vel) * sensor.joint_vel_noise_std
        return torch.cat(
            (
                gyro / self.scales["base_ang_vel"],
                gravity,
                pos / self.scales["dof_pos_obs"],
                vel / self.scales["dof_vel"],
                self.dof_pos_target / self.scales["dof_pos_target"],
            ),
            dim=1,
        )

    def _post_decimation_step(self):
        super()._post_decimation_step()
        frame = self._proprio_frame()
        sensor = self.cfg.estimator_sensors
        if sensor.add_noise:
            stale = torch.rand_like(self.phase[:, :1]) < sensor.stale_frame_probability
            frame = torch.where(stale, self.proprio_history[:, :42], frame)
        self.proprio_history = self.proprio_history.roll(42, dims=1)
        self.proprio_history[:, :42] = frame

    def _reset_swing_commands(self, reset_mask):
        for target, manual, limits in (
            (
                self.swing_height_command,
                self.manual_swing_height,
                self.cfg.swing.height_range_m,
            ),
            (
                self.swing_length_command,
                self.manual_swing_length,
                self.swing_length_limits,
            ),
        ):
            if manual is None:
                sample = torch.empty_like(target[:, :1]).uniform_(*limits)
                masked_update(target, sample, reset_mask)
            else:
                target.masked_fill_(reset_mask[:, None], manual)

    @property
    def swing_length_limits(self):
        cfg = self.cfg.swing
        if hasattr(cfg, "length_range_m"):
            return cfg.length_range_m
        # Older checkpoints retain their saved command bounds with --original_cfg.
        low, high = cfg.nominal_length_range_m
        return low - cfg.length_jitter_m, high + cfg.length_jitter_m

    def set_swing_amplitudes(self, *, height=None, length=None):
        """Queue one height and one stride in meters for all feet."""
        for value, axis, (lower, upper) in (
            (height, "height", self.cfg.swing.height_range_m),
            (length, "length", self.swing_length_limits),
        ):
            if value is not None and not lower <= value <= upper:
                raise ValueError(
                    f"Expected swing {axis} between {lower:g} and {upper:g} m"
                )
        if height is not None:
            self.manual_swing_height = float(height)
        if length is not None:
            self.manual_swing_length = float(length)

    def _foot_tip_offset(self):
        rotation = self._rigid_body_quat[:, self.feet_indices]
        local_offset = self.foot_center_offset.expand_as(rotation[..., :3])
        center = quat_apply(rotation, local_offset)
        return center + self.foot_bottom_offset

    def _body_heading(self):
        forward = quat_apply(self.base_quat, self.forward_axis.expand(self.num_envs, 3))
        return F.normalize(forward[:, :2], dim=1)

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        trot = (self.phase[:, :1] + self.trot_offsets).remainder(math.tau)
        masked_update(self.phase, trot, reset_mask)
        heading = self._body_heading()
        masked_update(self.episode_heading, heading, reset_mask)
        masked_update(self.previous_heading, heading, reset_mask)
        self.full_swing[reset_mask] = False
        tip = self._rigid_body_pos[:, self.feet_indices] + self._foot_tip_offset()
        masked_update(self.previous_tip, tip, reset_mask)

        masked_update(
            self.proprio_history, self._proprio_frame().repeat(1, 8), reset_mask
        )
        self._reset_swing_commands(reset_mask)
        self._update_oscillator_observations()

    def _pre_decimation_step(self):
        super()._pre_decimation_step()
        self.height_cost.zero_()
        self.length_cost.zero_()
        self.slip_cost.zero_()
        self.contact_cost.zero_()

    def _post_physics_step(self):
        previous_phase = self.phase
        super()._post_physics_step()
        offset = self._foot_tip_offset()
        tip = self._rigid_body_pos[:, self.feet_indices] + offset
        self._score_swing(previous_phase, tip)
        self.previous_tip.copy_(tip)

        foot_velocity = self._rigid_body_lin_vel[:, self.feet_indices]
        angular_velocity = self._rigid_body_ang_vel[:, self.feet_indices]
        tip_velocity = foot_velocity + torch.cross(angular_velocity, offset, dim=-1)
        cfg = self.cfg.swing
        load = self.measured_grf / cfg.contact_threshold_bw
        loaded = load > 1
        slip = tip_velocity[..., :2].norm(dim=-1) / cfg.slip_speed_m_s
        slip_loss = self._swing_loss(slip)
        self.slip_cost.add_((slip_loss * loaded).mean(dim=1))

        sine = previous_phase.sin()
        contact_strength = load.clamp(0.0, 1.0)
        # Fade the contact objective near transitions where contact is ambiguous.
        mismatch = torch.where(sine > 0, contact_strength, 1 - contact_strength)
        self.contact_cost.add_((sine.abs() * mismatch).mean(dim=1))

    def _score_swing(self, previous_phase, tip):
        cfg = self.cfg.swing
        # Detect both diagonal exchanges on the same reference oscillator.
        reference = previous_phase[:, :1]
        new_reference = self.phase[:, :1]
        wrapped = new_reference < reference
        halfway = (reference < math.pi) & (new_reference >= math.pi)
        first_diagonal = self.trot_offsets == 0
        takeoff = torch.where(first_diagonal, wrapped, halfway)
        touchdown = torch.where(first_diagonal, halfway, wrapped)
        peak = (previous_phase < math.pi / 2) & (self.phase >= math.pi / 2)
        advance = math.tau * self.cfg.osc.omega * self.dt / self.cfg.control.decimation

        # Interpolate position and heading at the scheduled diagonal exchange.
        boundary = torch.where(wrapped, math.tau, math.pi)
        exchange_fraction = ((boundary - reference) / advance).clamp(0.0, 1.0)
        exchange_xy = self.previous_tip[..., :2].lerp(
            tip[..., :2], exchange_fraction.unsqueeze(-1)
        )
        heading = self._body_heading()
        exchange_heading = F.normalize(
            self.previous_heading.lerp(heading, exchange_fraction), dim=1
        )
        self.previous_heading.copy_(heading)
        masked_update(self.swing_start_xy, exchange_xy, takeoff)
        masked_update(self.swing_heading, exchange_heading[:, None, :], takeoff)
        self.full_swing |= takeoff

        clearance = self.previous_tip[..., 2].lerp(
            tip[..., 2], ((math.pi / 2 - previous_phase) / advance).clamp(0.0, 1.0)
        )
        swing_xy = exchange_xy - self.swing_start_xy
        displacement = (swing_xy * self.swing_heading).sum(dim=-1)
        height_error = (clearance - self.swing_height_command) / cfg.height_tolerance_m
        length_error = (
            displacement - self.swing_length_command
        ) / cfg.length_tolerance_m

        # Match a dense reward's scale even though each foot scores once per cycle.
        cost_scale = self.swing_tracking_loss_scale / (self.cfg.osc.omega * self.dt)
        height_scored = peak & self.full_swing
        length_scored = touchdown & self.full_swing
        height_loss = self._swing_loss(height_error, self.height_huber_delta)
        length_loss = self._swing_loss(length_error, self.length_huber_delta)
        self.height_cost.add_(cost_scale * (height_loss * height_scored).mean(dim=1))
        self.length_cost.add_(cost_scale * (length_loss * length_scored).mean(dim=1))
        if self.swing_observer is not None:
            episode_displacement = (swing_xy * self.episode_heading[:, None, :]).sum(-1)
            self.swing_observer(
                previous_phase >= math.pi,
                height_scored,
                clearance,
                length_scored,
                displacement,
                episode_displacement,
            )
        self.full_swing &= ~touchdown

        # Score the finishing diagonal before changing either shared command.
        exchange = wrapped | halfway
        if self.manual_swing_height is not None:
            self.swing_height_command.masked_fill_(exchange, self.manual_swing_height)
        if self.manual_swing_length is not None:
            self.swing_length_command.masked_fill_(exchange, self.manual_swing_length)

    @staticmethod
    def _swing_loss(error, delta=1.0):
        return F.huber_loss(
            error, torch.zeros_like(error), delta=delta, reduction="none"
        )

    def _reward_tracking_lin_vel(self):
        # Older saved configs can still contain a nonzero velocity reward weight.
        return torch.zeros_like(self.height_cost)

    def _reward_alive(self):
        # The runner masks this reward on termination and scales it by dt.
        return torch.ones_like(self.height_cost)

    def _reward_lateral_drift(self):
        return -self.base_lin_vel[:, 1].square()

    def _reward_yaw_drift(self):
        normalized_yaw = self.base_ang_vel[:, 2] / self.yaw_rate_sigma
        return torch.expm1(-0.5 * normalized_yaw.square())

    def _reward_swing_height(self):
        return -self.height_cost

    def _reward_swing_length(self):
        return -self.length_cost

    def _reward_foot_slip(self):
        return -self.slip_cost / self.cfg.control.decimation

    def _reward_gait_contact(self):
        return -self.contact_cost / self.cfg.control.decimation
