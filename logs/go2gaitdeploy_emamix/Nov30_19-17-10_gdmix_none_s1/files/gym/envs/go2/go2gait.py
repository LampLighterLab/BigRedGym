import torch

from gym.utils.sampling import masked_update, torch_rand_float

from gym.envs.go2.go2trot import Go2Trot

# Cycle offsets (phase, offset, bound) of each named two-beat gait.
GAIT_OFFSETS = {
    "trot": [0.5, 0.0, 0.0],
    "pace": [0.0, 0.0, 0.5],
    "bound": [0.0, 0.5, 0.0],
    "pronk": [0.0, 0.0, 0.0],
}
FOOT_ORDER = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]


class Go2Gait(Go2Trot):
    """Go2 locomotion conditioned on gait, stepping frequency, body height and
    footswing height.

    There is no joint reference: the commanded gait only enters through the
    contact-schedule rewards and the per-foot clock in the observations.
    """

    def _init_buffers(self):
        foot_names = list(self._backend.robot_layout.body_groups["feet"])
        if foot_names != FOOT_ORDER:
            raise ValueError(f"expected feet {FOOT_ORDER}, got {foot_names}")
        self.gait_offsets = torch.zeros(
            self.num_envs, 3, dtype=torch.float, device=self.device
        )
        self.foot_phase = torch.zeros(
            self.num_envs, 4, dtype=torch.float, device=self.device
        )
        self.gait_clock = torch.zeros(
            self.num_envs, 8, dtype=torch.float, device=self.device
        )
        self.desired_contact = torch.zeros(
            self.num_envs, 4, dtype=torch.float, device=self.device
        )
        # Updated in place only, like base_height_command.
        self.footswing_height_command = torch.full(
            (self.num_envs, 1),
            sum(self.cfg.commands.ranges.footswing_height) / 2,
            dtype=torch.float,
            device=self.device,
        )
        self._gait_table = torch.tensor(
            [GAIT_OFFSETS[name] for name in self.cfg.commands.gaits],
            dtype=torch.float,
            device=self.device,
        )
        super()._init_buffers()

    def _update_phase_observation(self):
        super()._update_phase_observation()
        self._update_foot_phases()

    def _update_foot_phases(self):
        self.foot_phase[:] = foot_phases(self.phase, self.gait_offsets)
        self.gait_clock[:] = gait_clock(self.foot_phase)
        self.desired_contact[:] = smooth_stance(
            self.foot_phase, self.cfg.reward_settings.contact_smoothing
        )

    def _resample_commands(self, command_mask):
        super()._resample_commands(command_mask)
        choice = torch.randint(
            len(self._gait_table), (self.num_envs,), device=self.device
        )
        masked_update(self.gait_offsets, self._gait_table[choice], command_mask)
        frequency = torch_rand_float(
            *self.command_ranges["gait_frequency"],
            shape=self.phase_frequency.shape,
            device=self.device,
        )
        masked_update(self.phase_frequency, frequency, command_mask)
        footswing = torch_rand_float(
            *self.command_ranges["footswing_height"],
            shape=self.footswing_height_command.shape,
            device=self.device,
        )
        masked_update(self.footswing_height_command, footswing, command_mask)
        self._update_foot_phases()

    def _post_physics_step(self):
        super()._post_physics_step()
        self._update_foot_phases()

    def _foot_force(self):
        return torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1)

    def _foot_height(self):
        return self._rigid_body_pos[:, self.feet_indices, 2]

    def _reward_swing_force(self):
        """Penalize load on feet scheduled to be in swing."""
        sigma = self.cfg.reward_settings.swing_force_sigma
        loaded = 1.0 - torch.exp(-torch.square(self._foot_force()) / sigma)
        return -torch.mean((1.0 - self.desired_contact) * loaded, dim=1)

    def _reward_stance_slip(self):
        """Penalize horizontal motion of feet scheduled to be in stance."""
        sigma = self.cfg.reward_settings.stance_slip_sigma
        speed = torch.sum(
            torch.square(self._rigid_body_lin_vel[:, self.feet_indices, :2]), dim=-1
        )
        slipping = 1.0 - torch.exp(-speed / sigma)
        return -torch.mean(self.desired_contact * slipping, dim=1)

    def _reward_footswing_height(self):
        """Track a half-sine foot-height profile peaking at the command."""
        settings = self.cfg.reward_settings
        swing_progress = torch.clamp(2.0 * self.foot_phase - 1.0, min=0.0)
        target = settings.foot_radius + self.footswing_height_command * torch.sin(
            torch.pi * swing_progress
        )
        error = torch.clamp(
            (self._foot_height() - target) / settings.footswing_scale, -2.0, 2.0
        )
        return -torch.mean((1.0 - self.desired_contact) * torch.square(error), dim=1)

    def _reward_raibert_heuristic(self):
        """Penalize feet away from a Raibert-heuristic foothold (Walk These Ways).

        Nominal footholds are the default-stance feet in the yawed base frame.
        Over each cycle the target slides by v / (2 f): ahead at touchdown,
        behind at lift-off. Unlike the paper, vy also moves the target.
        """
        settings = self.cfg.reward_settings
        q = self.base_quat
        yaw = torch.atan2(
            2.0 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]),
            1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2),
        ).unsqueeze(1)
        rel = (
            self._rigid_body_pos[:, self.feet_indices, :2]
            - self.root_states[:, :2].unsqueeze(1)
        )
        cos, sin = torch.cos(yaw), torch.sin(yaw)
        x = cos * rel[..., 0] + sin * rel[..., 1]
        y = -sin * rel[..., 0] + cos * rel[..., 1]

        nominal = torch.tensor(settings.raibert_nominal_footholds, device=self.device)
        # +0.5 at touchdown, -0.5 at lift-off, +0.5 again at the next touchdown.
        sweep = torch.abs(1.0 - 2.0 * self.foot_phase) - 0.5
        half_period = 0.5 / self.phase_frequency
        # Yaw moves the front feet sideways one way and the rear feet the other.
        front = torch.tensor([1.0, 1.0, -1.0, -1.0], device=self.device)
        yaw_speed = self.commands[:, 2:3] * settings.raibert_stance_length / 2
        x_target = nominal[:, 0] + sweep * self.commands[:, 0:1] * half_period
        y_target = nominal[:, 1] + sweep * half_period * (
            self.commands[:, 1:2] + front * yaw_speed
        )
        error = torch.square(x - x_target) + torch.square(y - y_target)
        return -torch.sum(error, dim=1)


def foot_phases(phase, gait_offsets):
    """Per-foot cycle position in [0, 1), feet ordered FL, FR, RL, RR.

    phase is the shared oscillator angle [rad], shape [N, 1]; gait_offsets
    holds (phase, offset, bound) cycle offsets, shape [N, 3]. Stance is the
    first half of each foot's cycle. Shared with go2_deploy so the robot sees
    the same clock as in training.
    """
    a, b, c = gait_offsets.unbind(dim=-1)
    offsets = torch.stack((a + b + c, b, c, a), dim=-1)
    return torch.remainder(phase / (2 * torch.pi) + offsets, 1.0)


def gait_clock(foot_phase):
    """sin and cos of each foot's cycle angle: [sin x4, cos x4]."""
    angle = 2 * torch.pi * foot_phase
    return torch.cat((torch.sin(angle), torch.cos(angle)), dim=-1)


def smooth_stance(foot_phase, kappa):
    """Desired stance weight of each foot, stance being phase in [0, 0.5).

    Normal CDFs soften the edges so the contact rewards do not jump at the
    stance/swing switch; kappa is the standard deviation in cycle fractions.
    """
    normal = torch.distributions.Normal(0.0, kappa)
    rise, fall = normal.cdf(foot_phase), normal.cdf(foot_phase - 0.5)
    # The second pair wraps the next cycle's stance onset back into [0, 1).
    wrap_rise, wrap_fall = normal.cdf(foot_phase - 1.0), normal.cdf(foot_phase - 1.5)
    return rise * (1.0 - fall) + wrap_rise * (1.0 - wrap_fall)
