"""Training constraints and rewards for the Go2 handstand."""

import torch

from gym.envs.go2.handstand_command_limits import feasible_target_bounds


class HandstandTrainingSafety:
    def _init_training_safety(self):
        settings = self.cfg.reward_settings
        self._joint_bounds = self.dof_pos_limits.index_select(
            0, self.actuated_dof_indices
        )
        low, high = self._joint_bounds.unbind(-1)
        margin = settings.handstand_joint_margin_rad
        self._safe_target_bounds = torch.stack((low + margin, high - margin), dim=-1)
        self._target_slew = (
            0.7
            * self.dt
            * self.dof_vel_limits.index_select(0, self.actuated_dof_indices)
        )
        self._applied_target = torch.zeros_like(self.dof_pos_target)
        self._request_error = torch.zeros_like(self._applied_target)
        self._head_indices = self._backend.build_contact_indices(
            ["Head_upper", "Head_lower"], self.device
        )
        if self._head_indices.numel() != 2:
            raise ValueError(
                "Handstand training requires both Go2 head collision bodies"
            )
        self._head_contact = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._infeasible_target = torch.zeros_like(self._head_contact)
        self._joint_limit_violation = torch.zeros_like(self._head_contact)
        self._joint_margin_cost = torch.zeros(
            self.num_envs, device=self.device, dtype=self.dof_pos.dtype
        )

    def _apply_training_target(self):
        self._head_contact.zero_()
        self._joint_limit_violation.zero_()
        self._joint_margin_cost.zero_()
        indices = self.actuated_dof_indices
        nominal = self.default_dof_pos.index_select(1, indices)
        previous = self._applied_target + nominal
        lower, upper = feasible_target_bounds(
            self._safe_target_bounds,
            previous,
            self._target_slew,
            self.dof_pos.index_select(1, indices),
            self.dof_vel.index_select(1, indices),
            self.p_gains,
            self.d_gains,
            self.actuated_torque_limits,
        )
        request = self.dof_pos_target + nominal
        feasible = (lower <= upper).all(dim=1) & request.isfinite().all(dim=1)
        applied = torch.where(feasible[:, None], request.clamp(lower, upper), previous)
        self._infeasible_target.copy_(~feasible)
        self._request_error.copy_(torch.nan_to_num(request - applied))
        self._applied_target.copy_(applied - nominal)
        self.dof_pos_target.copy_(self._applied_target)

    def _post_physics_step(self):
        super()._post_physics_step()
        forces = self.contact_forces.index_select(1, self._head_indices)
        # The backend exposes net per-link forces. Count any loaded head
        # contact conservatively, including contact with the floor.
        self._head_contact |= (forces.norm(dim=-1) > 1.0).any(dim=1)
        position = self.dof_pos.index_select(1, self.actuated_dof_indices)
        low, high = self._joint_bounds.unbind(-1)
        distance = torch.minimum(position - low, high - position)
        settings = self.cfg.reward_settings
        self._joint_limit_violation |= (
            distance < -settings.handstand_joint_limit_tolerance_rad
        ).any(dim=1)
        margin = settings.handstand_joint_margin_rad
        cost = ((margin - distance) / margin).clamp_min(0.0).square().mean(dim=1)
        self._joint_margin_cost.copy_(torch.maximum(self._joint_margin_cost, cost))

    def _reward_handstand_request_error(self):
        return -self._request_error.abs().log1p().mean(dim=1)

    def _reward_handstand_joint_margin(self):
        return -self._joint_margin_cost

    def _reward_handstand_head_contact(self):
        return -self._head_contact.float()

    def _reward_handstand_command_failure(self):
        return (
            -(self._infeasible_target | self._joint_limit_violation).float() / self.dt
        )
