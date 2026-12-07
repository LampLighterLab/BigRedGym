import torch
import math

from gym.envs.go2.go2 import Go2
from gym.envs.go2.go2_oscillators import phase_rate, step, desired_force
from gym.utils.sampling import masked_update

class Go2Osc(Go2):

    def _init_buffers(self):
        super()._init_buffers()

        foot_names = self.robot_layout.body_groups["feet"]
        self._rear_phase_indices = torch.tensor(
            [foot_names.index(name) for name in ("RL_foot", "RR_foot")],
            dtype=torch.long, device=self.device,
        )
        self._rear_foot_indices = self.feet_indices[self._rear_phase_indices]

        calf_names = [
            f"{leg}_{part}"
            for leg in ("FL", "FR", "RL", "RR")
            for part in ("calf", "calflower", "calflower1")
        ]
        self._calf_contact_indices = torch.tensor(
            [self.robot_layout.body_names.index(name) for name in calf_names],
            dtype=torch.long, device=self.device,
        )

        self.phase = torch.zeros(self.num_envs, 4, device=self.device)
        self.phase_obs = torch.zeros(self.num_envs, 8, device=self.device)

        self.phase_frequency = torch.zeros_like(self.phase)
        self.measured_grf = torch.zeros_like(self.phase)
        self.target_grf = torch.zeros_like(self.phase)

    def _vertical_grndforce(self):

        weight = 9.81 * self._backend.link_mass.sum(
            dim=1, keepdim=True
        )

        forces = self.contact_forces[:, self.feet_indices, 2]

        return forces.clamp_min(0.0) / weight

    def _update_oscillator_observations(self):

        self.measured_grf = self._vertical_grndforce()

        self.target_grf = desired_force(self.phase, self.cfg.osc.amplitude)

        self.phase_obs = torch.cat((torch.sin(self.phase), torch.cos(self.phase)),dim=1)

        self.phase_frequency = phase_rate(self.phase,self.measured_grf.clamp(max=1.0),self.cfg.osc.omega,self.cfg.osc.sigma,self.cfg.osc.xi) / (2 * math.pi)

    def _post_physics_step(self):
        super()._post_physics_step()
        self._advance_oscillators()
        self._update_oscillator_observations()

    def _advance_oscillators(self):
        grf = self._vertical_grndforce().clamp(max=1.0)

        dt = self.dt / self.cfg.control.decimation

        self.phase = step(
            self.phase,
            grf,
            self.cfg.osc.omega,
            self.cfg.osc.sigma,
            self.cfg.osc.xi,
            dt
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

        masked_update(self.phase, random_phases, reset_mask)
        self._reset_oscillator_profiles(reset_mask)

        self.dof_pos_target.masked_fill_(reset_mask.unsqueeze(1), 0.0)
        self.dof_pos_history.masked_fill_(reset_mask.unsqueeze(1), 0.0)

        self._update_oscillator_observations()

    def _reset_oscillator_profiles(self, reset_mask):
        pass

    def _reward_calf_contact(self):
        forces = self.contact_forces[:, self._calf_contact_indices]
        contact = forces.norm(dim=-1) > 0.1
        return -contact.reshape(self.num_envs, 4, 3).any(dim=-1).sum(dim=-1).float()

    def _reward_rear_swing_clearance(self):
        mid_swing = self.phase[:, self._rear_phase_indices].sin() > 0.5
        height = self._rigid_body_pos[:, self._rear_foot_indices, 2]
        clearance = height - 0.022  # Approximate foot-sphere radius in m.
        shortfall = ((0.020 - clearance) / 0.020).clamp(0.0, 1.0)
        return -(shortfall.square() * mid_swing).mean(dim=1)

    def _reward_force_tracking(self):
        error = self.measured_grf - self.target_grf
        return -torch.mean(error**2, dim=1)
