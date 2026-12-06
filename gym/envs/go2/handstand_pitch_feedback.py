"""Bounded torso-pitch feedback for the supported portion of the handstand."""

import torch

from gym.utils.go2_pitch_feedback import (
    JOINT_BODIES,
    pitch_feedback_settings,
    pitch_feedback_targets,
)
from gym.utils.torch_quat import quat_apply


class HandstandPitchFeedback:
    def _init_pitch_feedback(self):
        self.pitch_feedback = getattr(self.cfg.robustness, "pitch_feedback", False)
        if not self.pitch_feedback:
            return

        names = self._backend.body_names
        joints = JOINT_BODIES
        self._pitch_settings = pitch_feedback_settings(self.cfg.robustness)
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
        torso_axis = quat_apply(
            self.base_quat, self._pitch_local_axis.expand_as(self.base_lin_vel)
        )
        feet = self._rigid_body_pos[:, self.feet_indices[:2]]
        joint_pos = self._rigid_body_pos[:, self._pitch_joint_bodies].reshape(
            -1, 2, 2, 3
        )
        joint_quat = self._rigid_body_quat[:, self._pitch_joint_bodies].reshape(
            -1, 2, 2, 4
        )
        axis = quat_apply(joint_quat, self._pitch_local_axis.expand_as(joint_pos))
        correction, blend = pitch_feedback_targets(
            self._pitch_settings,
            self.dt,
            self._pitch_blend,
            self.projected_gravity,
            self.base_ang_vel[:, 1],
            self._handstand_loads(),
            self._rear_clearance(),
            self._head_contact,
            feet - self.root_states[:, None, :3],
            feet[:, :, None, :] - joint_pos,
            torso_axis,
            axis,
        )
        self._pitch_blend.copy_(blend)
        self.dof_pos_target[:, self._pitch_actuators] += correction
        self.pitch_feedback_active_fraction.copy_((blend > 0).float().mean())
        self.pitch_feedback_mean_rad.copy_(correction.abs().mean())
