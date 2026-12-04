"""The PD-target post-processing go2stand trains with, for the robot.

Mirrors Go2Stand._pre_decimation_step, in its order:

    action * scale -> clip +/-max_dof_pos_target -> keep the absolute target
    control.target_range_margin off the joint stops -> low-pass toward the
    previous target (target_filter_alpha) -> slew limit (target_slew_fraction
    x rated speed x dt)

All targets are offsets from the trained default pose (the handstand pose),
canonical FL, FR, RL, RR joint order. tests/unit_tests/test_go2stand_deploy.py
checks this against the simulator's own implementation.
"""

import torch


class TargetPipeline:
    def __init__(
        self,
        scale,
        max_target,
        lower,
        upper,
        alpha,
        step,
    ):
        """lower/upper: the clamp bounds as OFFSETS (stop +/- margin - default).
        alpha: low-pass weight on the new target, or None for no filter.
        step: per-joint slew limit in radians per control step, or None."""
        self.scale = torch.as_tensor(scale, dtype=torch.float)
        self.max_target = float(max_target)
        self.lower = torch.as_tensor(lower, dtype=torch.float)
        self.upper = torch.as_tensor(upper, dtype=torch.float)
        self.alpha = alpha
        self.step = None if step is None else torch.as_tensor(step, dtype=torch.float)
        self.previous = torch.zeros(12)

    @classmethod
    def from_settings(cls, s, default_dof_pos, dt):
        """From the numbers the deploy config writes out (Go2StandBase.Controller):
        the same arithmetic as from_env, without building an env."""
        default = torch.as_tensor(default_dof_pos, dtype=torch.float)
        lower = torch.as_tensor(s.joint_lower, dtype=torch.float)
        upper = torch.as_tensor(s.joint_upper, dtype=torch.float)
        margin = s.target_range_margin
        speed = torch.as_tensor(s.rated_joint_speed, dtype=torch.float)
        return cls(
            s.action_scale,
            s.max_dof_pos_target,
            lower + margin - default,
            upper - margin - default,
            s.target_filter_alpha,
            s.target_slew_fraction * speed * dt,
        )

    @classmethod
    def from_env(cls, env):
        """Read every constant off a constructed Go2Stand env, the same
        tensors its _pre_decimation_step uses."""
        ctrl = env.cfg.control
        act = env.actuated_dof_indices
        limits = env.dof_pos_limits.index_select(0, act).cpu()
        default = env.default_dof_pos.index_select(1, act)[0].cpu()
        margin = ctrl.target_range_margin
        if margin is None:
            lower = torch.full((12,), -float("inf"))
            upper = torch.full((12,), float("inf"))
        else:
            lower = limits[:, 0] + margin - default
            upper = limits[:, 1] - margin - default
        alpha = ctrl.target_filter_alpha
        if alpha is not None and alpha >= 1.0:
            alpha = None
        fraction = ctrl.target_slew_fraction
        step = None
        if fraction is not None:
            step = fraction * env.dof_vel_limits.index_select(0, act).cpu() * env.dt
        scale = torch.as_tensor(env.scales["dof_pos_target"], dtype=torch.float)
        return cls(scale, ctrl.max_dof_pos_target, lower, upper, alpha, step)

    def reset(self, previous):
        """Set the target the next step filters and slews from: whatever was
        actually commanded last."""
        self.previous = torch.as_tensor(previous, dtype=torch.float).clone()

    def __call__(self, action):
        """Policy output (unscaled) -> PD target offset, in radians."""
        target = (action.detach().float().reshape(12) * self.scale).clamp(
            -self.max_target, self.max_target
        )
        target = torch.maximum(torch.minimum(target, self.upper), self.lower)
        previous = self.previous
        if self.alpha is not None:
            target = self.alpha * target + (1.0 - self.alpha) * previous
        if self.step is not None:
            target = previous + torch.maximum(
                torch.minimum(target - previous, self.step), -self.step
            )
        self.previous = target.clone()
        return target

    def track(self, target):
        """A non-policy phase (stance, kick-up) commanded ``target``: keep it
        off the joint stops and remember it, so the policy's first step
        filters and slews from what the robot was really told."""
        target = torch.maximum(
            torch.minimum(torch.as_tensor(target, dtype=torch.float), self.upper),
            self.lower,
        )
        self.previous = target.clone()
        return target
