import torch
import torch.nn.functional as F
from go2_deploy.custom_implementation.force_profile import (
    HORIZONTAL_PEAK_BODY_WEIGHTS, forward_force_target,
)
import math

from gym.envs.go2.go2 import Go2
from gym.envs.go2.go2_oscillators import desired_force
from gym.utils.sampling import masked_update
from gym.envs.go2.gait_phase_controller import sample_supported_offsets


def _heading_horizontal_force(task):
    """Measured foot force in heading axes, in body weights."""
    weight = 9.81 * task._backend.link_mass.sum(dim=1, keepdim=True)
    world_force = (
        task.contact_forces[:, task.feet_indices, :2] / weight[:, None, :]
    ).clamp(-3.0, 3.0)
    x, y, z, w = task.base_quat.unbind(dim=-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    cos_yaw, sin_yaw = yaw.cos()[:, None], yaw.sin()[:, None]
    world_x, world_y = world_force.unbind(dim=-1)
    measured_heading = torch.stack(
        (cos_yaw * world_x + sin_yaw * world_y,
         -sin_yaw * world_x + cos_yaw * world_y), dim=-1,
    )
    return measured_heading


class Go2Osc(Go2):

    proprio_history_steps = 8
    tracks_forward_force = True

    def _resample_commands(self, command_mask):
        # Velocity goals are supplied to MPC only; the force policy has none.
        self.commands[command_mask] = 0.0

    def _init_buffers(self):
        super()._init_buffers()

        foot_names = self.robot_layout.body_groups["feet"]
        self._rear_phase_indices = torch.tensor(
            [foot_names.index(name) for name in ("RL_foot", "RR_foot")],
            dtype=torch.long, device=self.device,
        )
        self._rear_foot_indices = self.feet_indices[self._rear_phase_indices]

        self.phase = torch.zeros(self.num_envs, 4, device=self.device)
        self.phase_obs = torch.zeros(self.num_envs, 8, device=self.device)

        self.phase_frequency = torch.zeros_like(self.phase)
        self.measured_grf = torch.zeros_like(self.phase)
        self.target_forward_grf = torch.zeros_like(self.phase)
        self.target_grf = torch.zeros_like(self.phase)
        self.reward_target_grf = torch.zeros_like(self.phase)
        self.reward_phase_frequency = torch.zeros_like(self.phase)
        if self.tracks_forward_force:
            physics_dt = self.dt / self.cfg.control.decimation
            self.impulse_window_steps = max(1, round(
                self.cfg.reward_settings.forward_impulse_window_s / physics_dt
            ))
            self.forward_impulse_error_history = torch.zeros(
                self.num_envs, self.impulse_window_steps, 4, device=self.device
            )
            self.forward_impulse_error = torch.zeros_like(self.phase)
            self.impulse_history_index = 0

        self.peak_force_command = torch.full(
            (self.num_envs, 1), self.cfg.osc.amplitude, device=self.device
        )
        self.next_force_resample_step = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.estimated_grf = torch.zeros_like(self.phase)
        self.proprio_frame_size = 42
        self.proprio_history = torch.zeros(
            self.num_envs, self.proprio_frame_size * self.proprio_history_steps,
            device=self.device,
        )
        if getattr(getattr(self.cfg, "gait_training", None), "enabled", False):
            from gym.envs.go2.gait_phase_controller import RandomizedGaitPhaseController

            self.gait_phase_controller = RandomizedGaitPhaseController(self)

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

    def _vertical_grndforce(self):

        weight = 9.81 * self._backend.link_mass.sum(
            dim=1, keepdim=True
        )

        forces = self.contact_forces[:, self.feet_indices, 2]

        # Rare contact impulses should not dominate the force reward, critic,
        # or supervised force-estimator target with an unbounded square.
        return (forces / weight).clamp(0.0, 3.0)

    def _force_profile_phase(self):
        return self.phase

    def _update_oscillator_observations(self):
            
        self.measured_grf = self._vertical_grndforce()

        self.target_grf = desired_force(self._force_profile_phase(), self.peak_force_command)

        self.phase_obs = torch.cat((torch.sin(self.phase), torch.cos(self.phase)),dim=1)

        nominal_rate = torch.full_like(self.phase, self.cfg.osc.omega)
        controller = getattr(self, "gait_phase_controller", None)
        self.phase_frequency = (
            nominal_rate if controller is None else controller.rate(self.phase, nominal_rate)
        )
        if self.tracks_forward_force:
            self.target_forward_grf = forward_force_target(self.phase, self.phase_frequency)

    def _post_physics_step(self):
        super()._post_physics_step()
        dt = self.dt / self.cfg.control.decimation
        controller = getattr(self, "gait_phase_controller", None)
        nominal_rate = torch.full_like(self.phase, self.cfg.osc.omega)
        rate = nominal_rate if controller is None else controller.rate(self.phase, nominal_rate)
        self.phase = (self.phase + 2 * math.pi * rate * dt).remainder(2 * math.pi)
        if controller is not None:
            controller.advance(dt)
        self._update_oscillator_observations()
        if self.tracks_forward_force:
            self._update_forward_impulse()

    def _update_forward_impulse(self):
        # Integrate every physics sample, not just the last force in each
        # control interval. Units are body-weight seconds per foot.
        dt = self.dt / self.cfg.control.decimation
        sample = (_heading_horizontal_force(self)[:, :, 0] - self.target_forward_grf) * dt
        history = self.forward_impulse_error_history
        index = self.impulse_history_index
        self.forward_impulse_error += sample - history[:, index]
        history[:, index] = sample
        self.impulse_history_index = (index + 1) % self.impulse_window_steps

    def set_training_iteration(self, iteration):
        controller = getattr(self, "gait_phase_controller", None)
        if hasattr(controller, "training_iteration"):
            controller.training_iteration = iteration

    def _post_decimation_step(self):
        super()._post_decimation_step()
        if not hasattr(self.cfg, "estimator_sensors"):
            return
        frame = self._proprio_frame()
        if self.cfg.estimator_sensors.add_noise:
            stale = torch.rand(self.num_envs, device=self.device) < self.cfg.estimator_sensors.stale_frame_probability
            frame = torch.where(stale[:, None], self.proprio_history[:, :self.proprio_frame_size], frame)
        self.proprio_history = self.proprio_history.roll(self.proprio_frame_size, dims=1)
        self.proprio_history[:, :self.proprio_frame_size] = frame
        # Rewards describe the interval just executed, before sampling the
        # commands exposed to the actor for its next action.
        self.reward_target_grf.copy_(self.target_grf)
        self.reward_phase_frequency.copy_(self.phase_frequency)
        self._resample_peak_force(
            self.episode_length_buf >= self.next_force_resample_step
        )
        controller = getattr(self, "gait_phase_controller", None)
        if hasattr(controller, "after_control_step"):
            controller.after_control_step()
        self._update_oscillator_observations()

    def _resample_peak_force(self, mask, initialize=False):
        if getattr(self, "peak_force_override", False):
            return
        count = int(mask.sum())
        if count == 0:
            return
        cfg = self.cfg.peak_force_training
        low, high = cfg.range
        if initialize:
            self.peak_force_command[mask] = low + (high - low) * torch.rand(
                count, 1, device=self.device
            )
        else:
            delta = torch.randint(-1, 2, (count, 1), device=self.device)
            self.peak_force_command[mask] = (
                self.peak_force_command[mask] + delta * cfg.command_step
            ).clamp(low, high)
        low_s, high_s = cfg.resample_interval_s
        low_steps = max(1, round(low_s / self.dt))
        high_steps = max(low_steps, round(high_s / self.dt))
        interval = torch.randint(
            low_steps, high_steps + 1, (count,), device=self.device
        )
        self.next_force_resample_step[mask] = self.episode_length_buf[mask] + interval

    def _check_terminations_and_timeouts(self):
        super()._check_terminations_and_timeouts()
        if not hasattr(self.cfg.env, "max_tilt_deg"):
            return
        self.terminated |= self.projected_gravity[:, 2] > -math.cos(
            math.radians(self.cfg.env.max_tilt_deg)
        )

    def _reward_orientation(self):
        error = self.projected_gravity.clone()
        error[:, 2] += 1.0

        error = 0.5 * torch.sum(error**2, dim=1)

        return 2.0 * torch.exp(
            -error / self.cfg.reward_settings.tracking_sigma
        )

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)

        random_phases = 2 * math.pi * torch.rand_like(self.phase)
        if getattr(getattr(self.cfg, "gait_training", None), "enabled", False):
            count = int(reset_mask.sum())
            if count:
                reference = 2 * math.pi * torch.rand(count, 1, device=self.device)
                random_phases[reset_mask] = (
                    reference + sample_supported_offsets(count, self.device)
                ).remainder(2 * math.pi)

        masked_update(self.phase, random_phases, reset_mask)
        controller = getattr(self, "gait_phase_controller", None)
        if controller is not None:
            controller.reset(reset_mask)

        self._resample_peak_force(reset_mask, initialize=True)

        # Never mix impulse history across episodes or reset other environments.
        if self.tracks_forward_force:
            self.forward_impulse_error_history[reset_mask] = 0.0
            self.forward_impulse_error[reset_mask] = 0.0
        self.estimated_grf.masked_fill_(reset_mask.unsqueeze(1), 0.0)
        self.dof_pos_target.masked_fill_(reset_mask.unsqueeze(1), 0.0)
        self.dof_pos_history.masked_fill_(reset_mask.unsqueeze(1), 0.0)
        if hasattr(self.cfg, "estimator_sensors"):
            frame = self._proprio_frame().repeat(1, self.proprio_history_steps)
            masked_update(self.proprio_history, frame, reset_mask)

        self._update_oscillator_observations()

    def _reward_rear_swing_clearance(self):
        mid_swing = self._force_profile_phase()[:, self._rear_phase_indices].sin() > 0.5
        height = self._rigid_body_pos[:, self._rear_foot_indices, 2]
        clearance = height - 0.022  # Approximate foot-sphere radius in m.
        shortfall = ((0.020 - clearance) / 0.020).clamp(0.0, 1.0)
        return -(shortfall.square() * mid_swing).mean(dim=1)

    def _reward_force_vertical_tracking(self):
        error = self.measured_grf - self.reward_target_grf
        return -torch.mean(error**2, dim=1)

    def _reward_force_vertical_support(self):
        # Redistribute a body-weight budget using the command's stance envelope.
        # Fade support in when all feet are near swing instead of dividing by
        # a vanishing envelope and asking one near-swing foot for full load.
        envelope = self.reward_target_grf
        # Above the fade-in threshold, preserve the commanded peak relative
        # to nominal. The command used for this interval must precede resampling.
        stance = (-self._force_profile_phase().sin()).clamp_min(0)
        target = envelope / stance.sum(dim=1, keepdim=True).clamp_min(0.5)
        target = target / self.cfg.osc.amplitude
        error = self.measured_grf - target
        return -2 * F.huber_loss(
            error, torch.zeros_like(error), delta=0.25, reduction="none"
        ).mean(dim=1)

    def _reward_force_forward_tracking(self):
        force = _heading_horizontal_force(self)[:, :, 0]
        target = forward_force_target(self.phase, self.reward_phase_frequency)
        # Normalize by the fixed peak: zero force at a stance peak incurs
        # loss 0.5; overshoot and wrong-sign force are penalized as well.
        error = (force - target) / HORIZONTAL_PEAK_BODY_WEIGHTS
        return -F.smooth_l1_loss(
            error, torch.zeros_like(error), beta=1.0, reduction="none"
        ).mean(dim=1)

    def _reward_forward_impulse_tracking(self):
        duration = self.impulse_window_steps * self.dt / self.cfg.control.decimation
        error = self.forward_impulse_error / (HORIZONTAL_PEAK_BODY_WEIGHTS * duration)
        return -F.smooth_l1_loss(
            error, torch.zeros_like(error), beta=1.0, reduction="none"
        ).mean(dim=1)

    def _reward_lateral_drift(self):
        return -self.base_lin_vel[:, 1].square()

    def _reward_yaw_drift(self):
        return -self.base_ang_vel[:, 2].square()
