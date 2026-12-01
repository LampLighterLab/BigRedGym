"""go2gait under the course deployment defaults (go2_deploy/deploy_config.py).

The robot smooths each new target with an exponential moving average before
sending it, and the policy observes the smoothed target (main_controller.py):
    target <- alpha * new + (1 - alpha) * target,
    alpha = 1 - exp(-ctrl_dt / ema_time_const).
This environment applies the same smoothing, then the action latency of
TargetClipAndLatencyMixin, so the delay acts on the smoothed target as it
does on the robot.

Before smoothing, a new target is clipped to Go2.dof_pos_target_bounds (the
interval beyond which the PD torque is already saturated), so unbounded
policy outputs cannot feed back through the dof_pos_target observation (in
task 014 they reached 1e8 rad within 50 iterations and the value loss
diverged). The robot does not clip, so the part of the command outside the
interval is also penalized (reward dof_pos_target_excess) to keep the policy
inside it.
"""

import math

import torch

from gym.envs.go2.go2 import TargetClipAndLatencyMixin
from gym.envs.go2.go2gait import Go2Gait


class ActionEMAMixin:
    """control.ema_time_const [s]: smoothing of dof_pos_target, or None.

    control.ema_curriculum_steps = [start, end] (control steps, counted by
    common_step_counter) turns the smoothing on gradually during training:
    the weight on the previous target, 1 - alpha, grows linearly from 0 at
    start to its full value at end. None (default) means full smoothing from
    the first step, as on the robot.

    control.ema_on_probability = p turns the smoothing on in each env with
    probability p, drawn again at every reset, and off in the others
    (alpha = 1: the new target passes unchanged). Course staff may test on
    the robot with or without the smoothing (Ed, 2026-11-25), so the policy
    meets both during training. None (default): on in every env.
    """

    def ema_alpha(self):
        tau = getattr(self.cfg.control, "ema_time_const", None)
        if tau is None:
            return None
        alpha = -math.expm1(-self.dt / tau)
        curriculum = getattr(self.cfg.control, "ema_curriculum_steps", None)
        if curriculum is not None:
            start, end = curriculum
            ramp = min(
                max((self.common_step_counter - start) / (end - start), 0.0), 1.0
            )
            alpha = 1.0 - ramp * (1.0 - alpha)
        return alpha

    def _pre_decimation_step(self):
        if getattr(self.cfg.control, "clip_dof_pos_target", False):
            lower, upper = self.dof_pos_target_bounds()
            clipped = torch.clamp(self.dof_pos_target, lower, upper)
            self._dof_pos_target_excess = self.dof_pos_target - clipped
            self.dof_pos_target = clipped
        alpha = self.ema_alpha()
        if alpha is not None:
            if not hasattr(self, "_ema_target"):
                self._ema_target = torch.zeros_like(self.dof_pos_target)
            alpha = self._ema_alpha_per_env(alpha)
            self._ema_target.mul_(1.0 - alpha).add_(alpha * self.dof_pos_target)
            self.dof_pos_target = self._ema_target.clone()
        super()._pre_decimation_step()

    def _ema_alpha_per_env(self, alpha):
        """alpha, or a [num_envs, 1] column with 1 where the smoothing is off."""
        p = getattr(self.cfg.control, "ema_on_probability", None)
        if p is None:
            return alpha
        if not hasattr(self, "ema_on"):
            self.ema_on = torch.rand(self.num_envs, device=self.device) < p
        return torch.where(self.ema_on, alpha, 1.0).unsqueeze(1)

    def _reward_dof_pos_target_excess(self):
        """Squared part of the commanded target outside the clip interval."""
        excess = getattr(self, "_dof_pos_target_excess", None)
        if excess is None:
            return torch.zeros(self.num_envs, device=self.device)
        return -torch.sum(torch.square(excess), dim=1)

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        if hasattr(self, "_ema_target"):
            # The robot starts from the default posture (zero offset).
            self._ema_target[reset_mask] = 0.0
        if hasattr(self, "ema_on"):
            p = self.cfg.control.ema_on_probability
            draw = torch.rand(self.num_envs, device=self.device) < p
            self.ema_on = torch.where(reset_mask, draw, self.ema_on)


class Go2GaitDeploy(ActionEMAMixin, TargetClipAndLatencyMixin, Go2Gait):
    pass
