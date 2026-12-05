"""Position, slew, and PD effort constraints shared by training and deployment."""

import torch


def feasible_target_bounds(
    position_bounds, previous_target, slew, position, velocity, kp, kd, effort
):
    """Return elementwise bounds. An inverted interval means no feasible target."""
    position_low, position_high = position_bounds.unbind(-1)
    # Assuming zero target velocity, |kp * (target - position) - kd * velocity|
    # must fit within the joint's effort budget.
    effort_center = position + (kd / kp) * velocity
    effort_radius = effort / kp
    lower = torch.maximum(position_low, previous_target - slew)
    upper = torch.minimum(position_high, previous_target + slew)
    return (
        torch.maximum(lower, effort_center - effort_radius),
        torch.minimum(upper, effort_center + effort_radius),
    )
