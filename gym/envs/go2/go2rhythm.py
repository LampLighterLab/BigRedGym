import torch

from gym.utils.sampling import masked_update, torch_rand_float
from gym.utils.torch_quat import quat_rotate_inverse

from gym.envs.go2.go2height import Go2Height

GRAVITY = 9.81


class Go2Rhythm(Go2Height):
    """Go2Height in four-foot stance, tracking a periodic base-height reference.

    h_ref = squat_center - squat_amp * cos(squat_phase) bottoms out at phase 0,
    which marks the beat. The phase advances at squat_freq [Hz] and stays
    continuous across tempo switches. h_ref is written into base_height_command,
    so Go2Height's tracking reward and IK reference posture apply unchanged.
    """

    def _init_buffers(self):
        super()._init_buffers()
        shape = (self.num_envs, 1)
        self.squat_phase = torch.zeros(shape, device=self.device)
        self.squat_phase_obs = torch.zeros(self.num_envs, 2, device=self.device)
        self.squat_freq = torch.ones(shape, device=self.device)
        self.squat_amp = torch.zeros(shape, device=self.device)
        nominal = self.cfg.commands.squat_nominal_center
        self.squat_center = torch.full(shape, nominal, device=self.device)
        # Offsets from the nominal center, so small height changes are salient
        # observations after scaling (absolute heights vary only ~10 %).
        self.squat_center_offset = torch.zeros(shape, device=self.device)
        self.height_target_offset = torch.zeros(shape, device=self.device)
        self._squat_freqs = torch.tensor(
            self.cfg.commands.squat_freqs, dtype=torch.float, device=self.device
        )
        self._thigh_bodies = torch.tensor(
            self.robot_layout.body_group_indices("thighs"),
            dtype=torch.long,
            device=self.device,
        )

    def _amp_cap(self, freq):
        """Largest amplitude [m] with A (2 pi f)^2 / g at the configured cap."""
        omega = 2 * torch.pi * freq
        return self.cfg.commands.max_norm_accel * GRAVITY / omega.square()

    def _random_freq(self):
        idx = torch.randint(
            len(self._squat_freqs), (self.num_envs, 1), device=self.device
        )
        return self._squat_freqs[idx]

    def _sample_rhythm(self, mask):
        """Sample frequency, amplitude, center, and phase for the masked envs."""
        cmd = self.cfg.commands
        shape = (self.num_envs, 1)
        freq = self._random_freq()
        amp = torch_rand_float(*cmd.squat_amp_range, shape, self.device)
        amp = torch.minimum(amp, self._amp_cap(freq))
        still = torch.rand(shape, device=self.device) < cmd.zero_amp_prob
        amp = amp.masked_fill(still, 0.0)
        band_low, band_high = cmd.squat_height_band
        low = torch.clamp(band_low + amp, min=cmd.squat_center_range[0])
        high = torch.clamp(band_high - amp, max=cmd.squat_center_range[1])
        center = low + torch.rand(shape, device=self.device) * (high - low)
        phase = torch_rand_float(0.0, 2 * torch.pi, shape, self.device)
        masked_update(self.squat_freq, freq, mask)
        masked_update(self.squat_amp, amp, mask)
        masked_update(self.squat_center, center, mask)
        masked_update(self.squat_phase, phase, mask)

    def _update_rhythm_reference(self):
        self.squat_phase_obs[:, 0:1] = torch.sin(self.squat_phase)
        self.squat_phase_obs[:, 1:2] = torch.cos(self.squat_phase)
        # In place: observations and teleop hold this tensor.
        self.base_height_command[:] = self.squat_center - self.squat_amp * torch.cos(
            self.squat_phase
        )
        nominal = self.cfg.commands.squat_nominal_center
        self.squat_center_offset[:] = self.squat_center - nominal
        self.height_target_offset[:] = self.base_height_command - nominal

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        self._sample_rhythm(reset_mask)
        self._update_rhythm_reference()

    def _resample_commands(self, command_mask):
        """Stationary squats: zero velocity commands; sometimes switch tempo.

        A switch only changes the phase rate, so the reference stays continuous.
        Switches whose new tempo would exceed the amplitude cap are skipped.
        """
        self.commands.masked_fill_(command_mask.unsqueeze(1), 0.0)
        freq = self._random_freq()
        switch = command_mask.unsqueeze(1) & (
            torch.rand(self.num_envs, 1, device=self.device)
            < self.cfg.commands.tempo_switch_prob
        )
        switch &= self.squat_amp <= self._amp_cap(freq)
        masked_update(self.squat_freq, freq, switch.squeeze(1))

    def _post_decimation_step(self):
        super()._post_decimation_step()
        self.squat_phase.add_(2 * torch.pi * self.squat_freq * self.dt).remainder_(
            2 * torch.pi
        )
        self._update_rhythm_reference()

    def _foot_contact(self):
        loads = self.contact_forces[:, self.feet_indices, 2]
        return loads > self.cfg.reward_settings.foot_contact_threshold

    def _reward_orientation(self):
        """Level base: 2 when flat, each tilt component normalized by orientation_scale.

        Go2Trot's exp(-g^2 / 0.25) cost only 6 % at a 7 deg pitch, which
        stance_v5 kept. The linear term keeps a slope at large tilts.
        """
        scale = self.cfg.reward_settings.orientation_scale
        error = self.projected_gravity[:, :2] / scale
        return (torch.exp(-error.square()) - 0.2 * error.abs()).sum(dim=1)

    def _reward_stance_contact(self):
        """1 only while all four feet carry load: a stationary squat never lifts.

        All-or-nothing, so briefly lifting a pair of feet costs the full reward
        rather than half of it.
        """
        return self._foot_contact().all(dim=1).float()

    def _reward_foot_placement(self):
        """Feet under their thigh joints, at the IK posture's fore-aft offset.

        Measured in the base frame; 1 at the nominal placement, falling off
        over foot_placement_sigma. The linear term keeps a slope far away:
        stance_v3's front feet sat 0.26 m off, where the Gaussian is flat.
        """
        rel = (
            self._rigid_body_pos[:, self.feet_indices]
            - self._rigid_body_pos[:, self._thigh_bodies]
        )
        quat = self.base_quat.unsqueeze(1).expand(-1, rel.shape[1], -1)
        rel = quat_rotate_inverse(quat, rel)
        err_sq = (rel[..., 0] - self._nominal_foot_x).square() + rel[..., 1].square()
        sigma = self.cfg.reward_settings.foot_placement_sigma
        error = err_sq.sqrt() / sigma
        return (torch.exp(-error.square()) - 0.2 * error).mean(dim=1)

    def _reward_foot_slip(self):
        """Penalize the squared horizontal speed [m^2/s^2] of loaded feet."""
        speed_sq = self._rigid_body_lin_vel[:, self.feet_indices, :2].square().sum(2)
        return -(speed_sq * self._foot_contact()).mean(dim=1)
