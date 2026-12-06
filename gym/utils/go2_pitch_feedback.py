"""Feedback geometry shared by Go2 training and deployment."""

import math

import torch


JOINT_BODIES = ("FL_thigh", "FL_calf", "FR_thigh", "FR_calf")
SETTINGS = ("start_deg", "full_deg", "ramp_s", "kp", "kd", "max_rad")


def pitch_feedback_settings(cfg):
    return {name: getattr(cfg, f"pitch_feedback_{name}") for name in SETTINGS}


def pitch_feedback_targets(
    cfg,
    dt,
    blend,
    gravity,
    rate,
    loads,
    rear_clearance,
    head_contact,
    foot_offsets,
    foot_from_joint,
    torso_axis,
    joint_axis,
):
    supported = (
        (loads[:, :2].amin(dim=1) >= 0.08)
        & (loads[:, 2:].amax(dim=1) <= 0.025)
        & (rear_clearance.amin(dim=1) >= 0.08)
        & ~head_contact
    )
    enter = math.cos(math.radians(cfg["start_deg"]))
    full = math.cos(math.radians(cfg["full_deg"]))
    proximity = ((gravity[:, 0] - enter) / (full - enter)).clamp(0, 1)
    ramp = dt / cfg["ramp_s"]
    delta = (proximity - blend).clamp(-ramp, ramp)
    blend = torch.where(supported, blend + delta, 0)
    pitch_error = torch.atan2(gravity[:, 2], gravity[:, 0])
    torso_step = -cfg["kp"] * pitch_error - cfg["kd"] * rate

    # Move each planted foot relative to the torso in the opposite direction of
    # the desired torso rotation. Resolve the displacement along each Jacobian.
    direction = -torch.cross(
        torso_axis[:, None, :].expand_as(foot_offsets), foot_offsets, dim=-1
    )
    jacobian = torch.cross(joint_axis, foot_from_joint, dim=-1)
    radius = direction.norm(dim=-1, keepdim=True)
    projected = (jacobian * (direction / radius.clamp_min(1e-6))[:, :, None, :]).sum(-1)
    desired = torso_step[:, None] * radius.squeeze(-1)
    correction = projected * (
        desired / (projected.square().sum(dim=-1) + 0.05**2)
    ).unsqueeze(-1)
    limit = cfg["max_rad"]
    correction = correction.clamp(-limit, limit).flatten(1)
    return torch.where(blend[:, None] > 0, correction * blend[:, None], 0.0), blend
