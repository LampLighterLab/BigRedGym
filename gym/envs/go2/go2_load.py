"""Command-conditioned Go2 locomotion with phase-shaped per-leg loads."""

import math

import torch

from gym.envs.base.legged_robot import LeggedRobot
from gym.envs.go2.gait_phase_controller import GAIT_OFFSETS
from gym.envs.go2.go2osc import Go2Osc
from gym.utils.torch_quat import quat_rotate_inverse


class LoadGait:
    """Slew each oscillator toward its target offset around a common clock."""

    def __init__(self, env):
        self.env = env
        self.training_iteration = 0
        self.reference = torch.zeros_like(env.phase[:, :1])
        self.offsets = torch.zeros_like(env.phase)
        self.frequency = torch.full_like(self.reference, env.cfg.osc.omega)
        self.desired_frequency = self.frequency.clone()
        self.walk = env.phase.new_tensor(GAIT_OFFSETS["walk"])
        self.offsets[:] = self.walk

    @property
    def curriculum_progress(self):
        cfg = self.env.cfg.load_training
        span = cfg.phase_curriculum_end - cfg.phase_curriculum_start
        progress = (self.training_iteration - cfg.phase_curriculum_start) / span
        return min(1.0, max(0.0, progress))

    def _sample_cadence(self, mask):
        low, high = self.env.cfg.load_training.cadence_range_hz
        count = int(mask.sum())
        self.desired_frequency[mask] = low + (high - low) * torch.rand(
            count, 1, device=self.env.device
        )

    def reset(self, mask):
        env = self.env
        self.reference[mask] = env.phase[mask, :1]
        if not env.manual_commands:
            self.offsets[mask] = self.walk
            count = int(mask.sum())
            # Small offset changes preserve at least two scheduled stance legs.
            vary = torch.rand(count, 1, device=env.device) < 0.5 * self.curriculum_progress
            jitter = (2 * torch.rand(count, 4, device=env.device) - 1) * math.radians(15)
            self.offsets[mask] += vary * jitter
            self._sample_cadence(mask)
        self.frequency[mask] = self.desired_frequency[mask]
        env.phase[mask] = (self.reference[mask] + self.offsets[mask]).remainder(2 * math.pi)

    def after_control_step(self):
        env = self.env
        if not env.manual_commands:
            steps = max(1, round(env.cfg.load_training.cadence_resample_s / env.dt))
            self._sample_cadence(env.episode_length_buf % steps == 0)

    def rate(self, phase, nominal_rate):
        error = self.reference + self.offsets - phase
        correction = (0.5 * torch.atan2(error.sin(), error.cos())).clamp(-0.5, 0.5)
        return (self.frequency + correction).clamp(0.5, 2.1)

    def advance(self, dt):
        max_change = self.env.cfg.load_training.cadence_slew_hz_per_s * dt
        self.frequency.add_((self.desired_frequency - self.frequency).clamp(-max_change, max_change))
        self.reference.add_(2 * math.pi * self.frequency * dt).remainder_(2 * math.pi)


class Go2Load(Go2Osc):
    """Track the upward reaction a leg transmits to the torso."""

    tracks_forward_force = False

    def __init__(self, cfg, device, headless, backend):
        if not hasattr(backend, "parent_reaction_forces"):
            raise ValueError("Go2 load tracking requires a MuJoCo backend")
        super().__init__(cfg, device, headless, backend)

    def _init_buffers(self):
        super()._init_buffers()
        self.manual_commands = False
        self.foot_contact_load = torch.zeros_like(self.phase)
        self.hip_reaction_load = torch.zeros_like(self.phase)
        self.peak_force_command = torch.full_like(self.phase, self.cfg.osc.amplitude)
        self.hip_indices = torch.tensor(
            [self._backend.body_names.index(f"{name[:2]}_hip")
             for name in self.robot_layout.body_groups["feet"]],
            dtype=torch.long,
            device=self.device,
        )
        self.gait_phase_controller = LoadGait(self)

    def _resample_commands(self, command_mask):
        if self.manual_commands:
            return
        LeggedRobot._resample_commands(self, command_mask)
        initial = self.cfg.load_training.initial_velocity_fraction
        fraction = initial + (1.0 - initial) * self.gait_phase_controller.curriculum_progress
        self.commands[command_mask] *= fraction
        # Give the policy explicit opportunities to learn to stop.
        stop = torch.rand(self.num_envs, device=self.device) < 0.1
        self.commands[command_mask & stop] = 0

    def _resample_peak_force(self, mask, initialize=False):
        if self.manual_commands:
            return
        count = int(mask.sum())
        if count:
            cfg = self.cfg.peak_force_training
            progress = self.gait_phase_controller.curriculum_progress
            low, high = (
                start + progress * (end - start)
                for start, end in zip(getattr(cfg, "initial_range", cfg.range), cfg.range)
            )
            self.peak_force_command[mask] = low + (high - low) * torch.rand(
                count, 4, device=self.device
            )
            # episode_length_buf is measured in control steps.
            period = max(1, round(self.cfg.load_training.peak_resample_s / self.dt))
            self.next_force_resample_step[mask] = self.episode_length_buf[mask] + period

    def _force_profile_phase(self):
        # Map the short swing and long stance onto their respective half-sines.
        swing_fraction = 1.0 - self.cfg.load_training.stance_fraction
        cycle = self.phase / (2 * math.pi)
        swing = cycle * (math.pi / swing_fraction)
        stance = math.pi + (cycle - swing_fraction) * (math.pi / (1.0 - swing_fraction))
        return torch.where(cycle < swing_fraction, swing, stance)

    def _vertical_grndforce(self):
        # Go2Osc calls this on each physics step. Save both signals so the
        # same rollout can compare hip load with actual foot contact load.
        weight = 9.81 * self._backend.link_mass.sum(dim=1, keepdim=True)
        torso = self.base_quat[:, None, :].expand(-1, 4, -1)
        feet_world = self.contact_forces[:, self.feet_indices]
        self.foot_contact_load = quat_rotate_inverse(torso, feet_world)[..., 2] / weight
        hips_world = self._backend.parent_reaction_forces(self.hip_indices)
        self.hip_reaction_load = quat_rotate_inverse(torso, hips_world)[..., 2] / weight
        measured = (
            self.hip_reaction_load
            if self.cfg.load_training.source == "hip"
            else self.foot_contact_load
        )
        return measured.clamp(-3.0, 3.0)

    def _reward_force_vertical_tracking(self):
        error = (self.measured_grf - self.reward_target_grf).abs()
        # A swinging leg can transmit inertial and gravity loads at the hip.
        tolerance = self.cfg.load_training.swing_tolerance
        in_swing = self.phase < 2 * math.pi * (1.0 - self.cfg.load_training.stance_fraction)
        error = (error - in_swing * tolerance).clamp_min(0)
        return -error.square().mean(dim=1)

    def set_motion_commands(self, velocity, phase_offsets, peak_loads, *, cadence_hz=None):
        """Set playback commands for all environments, in FL/FR/RL/RR order.

        Velocity uses m/s, m/s, rad/s. Offsets use radians relative to the
        common gait clock. Peak loads use fractions of total body weight.
        """
        cadence = self.cfg.osc.omega if cadence_hz is None else cadence_hz
        cadence_low, cadence_high = self.cfg.load_training.cadence_range_hz
        if not math.isfinite(cadence) or not cadence_low <= cadence <= cadence_high:
            raise ValueError(f"Cadence must be between {cadence_low} and {cadence_high} Hz")
        velocity = self.commands.new_tensor(velocity)
        offsets = self.phase.new_tensor(phase_offsets)
        peaks = self.phase.new_tensor(peak_loads)
        for values, length in ((velocity, 3), (offsets, 4), (peaks, 4)):
            if values.shape != (length,) or not torch.isfinite(values).all():
                raise ValueError(f"Expected {length} finite command values")
        ranges = self.command_ranges
        lower = velocity.new_tensor((ranges["lin_vel_x"][0], -ranges["lin_vel_y"], -ranges["yaw_vel"]))
        upper = velocity.new_tensor((ranges["lin_vel_x"][1], ranges["lin_vel_y"], ranges["yaw_vel"]))
        if ((velocity < lower) | (velocity > upper)).any():
            raise ValueError("Velocity command is outside the training range")
        low, high = self.cfg.peak_force_training.range
        if ((peaks < low) | (peaks > high)).any():
            raise ValueError(f"Peak loads must be between {low:.3f} and {high:.3f} body weights")
        self.manual_commands = True
        self.commands[:] = velocity
        self.gait_phase_controller.offsets[:] = offsets.remainder(2 * math.pi)
        self.gait_phase_controller.desired_frequency.fill_(cadence)
        self.peak_force_command[:] = peaks
        self._update_oscillator_observations()
