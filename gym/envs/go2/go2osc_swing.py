"""Fixed-trot locomotion with shared swing height and stride targets."""

import math

import torch
import torch.nn.functional as F

from gym.envs.go2.gait_phase_controller import GAIT_OFFSETS
from gym.envs.go2.go2osc import Go2Osc
from gym.utils.sampling import masked_update
from gym.utils.torch_quat import quat_apply


class Go2OscSwing(Go2Osc):
    tracks_forward_force = False
    peak_force_override = True
    swing_observer = None

    def _init_buffers(self):
        super()._init_buffers()
        swing = self.cfg.swing
        height_cutoff = getattr(swing, "height_huber_delta_m", 0.05)
        length_cutoff = getattr(swing, "length_huber_delta_m", 0.10)
        self.height_huber_delta = height_cutoff / swing.height_tolerance_m
        self.length_huber_delta = length_cutoff / swing.length_tolerance_m
        # Retain one observation slot per foot for existing checkpoints.
        self.swing_height_command = torch.zeros_like(self.phase)
        self.swing_length_command = torch.zeros_like(self.phase)
        self.manual_swing_height = None
        self.manual_swing_length = None
        self.swing_start_forward = torch.zeros_like(self.phase)
        self.full_swing = torch.zeros_like(self.phase, dtype=torch.bool)
        self.previous_tip = self.phase.new_zeros((*self.phase.shape, 3))
        self.heading = self.phase.new_zeros((self.num_envs, 2))
        self.forward_axis = self.phase.new_tensor((1.0, 0.0, 0.0))
        self.trot_offsets = self.phase.new_tensor(GAIT_OFFSETS["trot"])
        self.foot_center_offset = self.phase.new_tensor(swing.foot_center_offset_m)
        self.foot_bottom_offset = self.phase.new_tensor(
            (0.0, 0.0, -swing.foot_radius_m)
        )

        self.height_cost = torch.zeros_like(self.phase[:, 0])
        self.length_cost = torch.zeros_like(self.height_cost)
        self.slip_cost = torch.zeros_like(self.height_cost)
        self.contact_cost = torch.zeros_like(self.height_cost)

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

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        trot = (self.phase[:, :1] + self.trot_offsets).remainder(math.tau)
        masked_update(self.phase, trot, reset_mask)
        forward = quat_apply(self.base_quat, self.forward_axis.expand(self.num_envs, 3))
        heading = F.normalize(forward[:, :2], dim=1)
        masked_update(self.heading, heading, reset_mask)
        self.full_swing[reset_mask] = False
        tip = self._rigid_body_pos[:, self.feet_indices] + self._foot_tip_offset()
        masked_update(self.previous_tip, tip, reset_mask)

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
        slip_loss = F.smooth_l1_loss(slip, torch.zeros_like(slip), reduction="none")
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

        # Interpolate the foot position at the oscillator crossing between samples.
        heading = self.heading[:, None, :]
        previous_forward = (self.previous_tip[..., :2] * heading).sum(dim=-1)
        forward = (tip[..., :2] * heading).sum(dim=-1)
        boundary = torch.where(wrapped, math.tau, math.pi)
        exchange_position = previous_forward.lerp(
            forward, ((boundary - reference) / advance).clamp(0.0, 1.0)
        )
        masked_update(self.swing_start_forward, exchange_position, takeoff)
        self.full_swing |= takeoff

        clearance = self.previous_tip[..., 2].lerp(
            tip[..., 2], ((math.pi / 2 - previous_phase) / advance).clamp(0.0, 1.0)
        )
        displacement = exchange_position - self.swing_start_forward
        height_error = (clearance - self.swing_height_command) / cfg.height_tolerance_m
        length_error = (
            displacement - self.swing_length_command
        ) / cfg.length_tolerance_m

        # Scale by the cycle length and preserve 0.75 * error² below the cutoffs.
        cost_scale = 1.5 / (self.cfg.osc.omega * self.dt)
        height_scored = peak & self.full_swing
        length_scored = touchdown & self.full_swing
        height_loss = F.huber_loss(
            height_error, torch.zeros_like(height_error), delta=self.height_huber_delta,
            reduction="none",
        )
        length_loss = F.huber_loss(
            length_error, torch.zeros_like(length_error), delta=self.length_huber_delta,
            reduction="none",
        )
        self.height_cost.add_(cost_scale * (height_loss * height_scored).mean(dim=1))
        self.length_cost.add_(cost_scale * (length_loss * length_scored).mean(dim=1))
        if self.swing_observer is not None:
            self.swing_observer(
                previous_phase >= math.pi,
                height_scored,
                clearance,
                length_scored,
                displacement,
            )
        self.full_swing &= ~touchdown

        # Score the finishing diagonal before changing either shared command.
        exchange = wrapped | halfway
        if self.manual_swing_height is not None:
            self.swing_height_command.masked_fill_(exchange, self.manual_swing_height)
        if self.manual_swing_length is not None:
            self.swing_length_command.masked_fill_(exchange, self.manual_swing_length)

    def _reward_tracking_lin_vel(self):
        # Older saved configs can still contain a nonzero velocity reward weight.
        return torch.zeros_like(self.height_cost)

    def _reward_swing_height(self):
        return -self.height_cost

    def _reward_swing_length(self):
        return -self.length_cost

    def _reward_foot_slip(self):
        return -self.slip_cost / self.cfg.control.decimation

    def _reward_gait_contact(self):
        return -self.contact_cost / self.cfg.control.decimation
