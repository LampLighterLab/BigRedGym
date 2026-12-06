"""Bounded torso-pitch feedback for the supported portion of the handstand."""

import math

import torch

from gym.utils.torch_quat import quat_apply


class HandstandPitchFeedback:
    def _init_pitch_feedback(self):
        self.pitch_feedback = getattr(self.cfg.robustness, "pitch_feedback", False)
        if not self.pitch_feedback:
            return

        names = self._backend.body_names
        joints = ("FL_thigh", "FL_calf", "FR_thigh", "FR_calf")
        self._pitch_joint_bodies = torch.tensor(
            [names.index(name) for name in joints], device=self.device
        )
        actuators = self.cfg.asset.robot_layout.actuated_dof_names
        self._pitch_actuators = [actuators.index(f"{name}_joint") for name in joints]
        self._pitch_blend = torch.zeros(self.num_envs, device=self.device)
        self._pitch_local_axis = self.root_states.new_tensor([0, 1, 0])
        self.pitch_feedback_active_fraction = torch.zeros((), device=self.device)
        self.pitch_feedback_mean_rad = torch.zeros((), device=self.device)

    def _apply_pitch_feedback(self):
        cfg = self.cfg.robustness
        loads = self._handstand_loads()
        gravity = self.projected_gravity
        supported = (
            (loads[:, :2].amin(dim=1) >= 0.08)
            & (loads[:, 2:].amax(dim=1) <= 0.025)
            & (self._rear_clearance().amin(dim=1) >= 0.08)
            & ~self._head_contact
        )
        enter = math.cos(math.radians(cfg.pitch_feedback_start_deg))
        full = math.cos(math.radians(cfg.pitch_feedback_full_deg))
        proximity = ((gravity[:, 0] - enter) / (full - enter)).clamp(0, 1)
        ramp = self.dt / cfg.pitch_feedback_ramp_s
        delta = (proximity - self._pitch_blend).clamp(-ramp, ramp)
        self._pitch_blend.copy_(torch.where(supported, self._pitch_blend + delta, 0))

        pitch_error = torch.atan2(gravity[:, 2], gravity[:, 0])
        pitch_rate = self.base_ang_vel[:, 1]
        torso_step = (
            -cfg.pitch_feedback_kp * pitch_error - cfg.pitch_feedback_kd * pitch_rate
        )

        # To rotate the torso about +Y while keeping a foot planted, the
        # leg must move that foot in the opposite direction relative to the torso.
        torso_axis = quat_apply(
            self.base_quat, self._pitch_local_axis.expand_as(self.base_lin_vel)
        )
        foot_pos = self._rigid_body_pos[:, self.feet_indices[:2]]
        radius = foot_pos - self.root_states[:, None, :3]
        direction = -torch.cross(
            torso_axis[:, None, :].expand_as(radius), radius, dim=-1
        )

        # The URDF thigh and calf hinge axes are local +Y. Project their
        # foot Jacobian onto the displacement for an incremental torso pitch.
        joint_pos = self._rigid_body_pos[:, self._pitch_joint_bodies].reshape(
            -1, 2, 2, 3
        )
        joint_quat = self._rigid_body_quat[:, self._pitch_joint_bodies].reshape(
            -1, 2, 2, 4
        )
        axis = quat_apply(joint_quat, self._pitch_local_axis.expand_as(joint_pos))
        jacobian = torch.cross(axis, foot_pos[:, :, None, :] - joint_pos, dim=-1)
        unit_direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(
            1e-6
        )
        projected = (jacobian * unit_direction[:, :, None, :]).sum(dim=-1)
        desired = torso_step[:, None] * direction.norm(dim=-1)
        correction = projected * (
            desired / (projected.square().sum(dim=-1) + 0.05**2)
        ).unsqueeze(-1)

        limit = cfg.pitch_feedback_max_rad
        correction = correction.clamp(-limit, limit).flatten(1)
        # Gate with where to keep invalid measurements out of inactive targets.
        active = self._pitch_blend > 0
        correction = torch.where(
            active[:, None], correction * self._pitch_blend[:, None], 0.0
        )
        self.dof_pos_target[:, self._pitch_actuators] += correction
        self.pitch_feedback_active_fraction.copy_(active.float().mean())
        self.pitch_feedback_mean_rad.copy_(correction.abs().mean())
