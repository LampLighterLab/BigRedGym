"""Deploy settings for the go2stand handstand-balance policy.

Selected by ``python -m go2_deploy.deploy <iface> --task go2stand``, which sets
GO2_DEPLOY_TASK before go2_deploy.deploy_config is imported.

Everything the policy was trained against -- rate, gains, default pose,
observation scales -- is read from Go2StandCfg rather than copied, so the
deploy cannot drift from training. The constructor checks the observation
layout against Go2StandRunnerCfg.actor.obs.
"""

import os

import torch

from gym.envs.go2.go2_config import Go2Cfg
from gym.envs.go2.go2stand_config import Go2StandCfg, Go2StandRunnerCfg

LEGS = ("FL", "FR", "RL", "RR")

# Deploy observation name -> the actor observation it stands in for. The
# robot reports the MEASURED quantities, which is what the *_meas
# observations model in sim (true value + the episode's sensor errors).
SIM_OBS_NAME = {
    "base_ang_vel": "base_ang_vel",
    "projected_gravity": "projected_gravity_meas",
    "dof_pos_obs": "dof_pos_meas",
    "dof_vel": "dof_vel",
    "dof_pos_target": "dof_pos_target",
}


def joint_vector(angles):
    """Canonical FL, FR, RL, RR order; hip, thigh, calf within each leg.
    Accepts per-joint keys ("FL_hip_joint") or per-type keys ("hip")."""
    out = []
    for leg in LEGS:
        for joint in ("hip", "thigh", "calf"):
            key = f"{leg}_{joint}_joint"
            out.append(angles[key] if key in angles else angles[joint])
    return torch.tensor(out, dtype=torch.float)


def _single_gain(gains, name):
    values = set(gains.values())
    if len(values) != 1:
        raise ValueError(f"go2_deploy applies one {name} to every joint: {gains}")
    return float(values.pop())


class Go2StandDeployConfig:
    task_name = "go2stand"

    # The rate and gains the policy was trained at. The D-pad gain tweaks are
    # disabled for this task: the policy only knows these.
    ctrl_freq = Go2StandCfg.control.ctrl_frequency
    kp = _single_gain(Go2StandCfg.control.stiffness, "kp")
    kd = _single_gain(Go2StandCfg.control.damping, "kd")

    # The main loop's EMA is off: go2_deploy.go2stand.pipeline applies the
    # trained clip / range clamp / low-pass / slew instead.
    exp_moving_avg = False
    ema_smoothing_factor = 1.0

    obs_vector = list(SIM_OBS_NAME)
    obs_sizes = {
        "base_ang_vel": 3,
        "projected_gravity": 3,
        "dof_pos_obs": 12,
        "dof_vel": 12,
        "dof_pos_target": 12,
    }

    class DeployScaling:
        # Each deploy observation is divided by the scale its sim counterpart
        # uses; a missing key means 1.0 (TaskSkeleton.get_state).
        base_ang_vel = Go2StandCfg.scaling.base_ang_vel
        dof_pos_obs = Go2StandCfg.scaling.dof_pos_meas
        dof_vel = Go2StandCfg.scaling.dof_vel
        dof_pos_target = Go2StandCfg.scaling.dof_pos_target

    # No velocity command in this task; UnitreeRemoteController still parses
    # the sticks through these.
    command_limits = {"lin_vel_x": 0.0, "lin_vel_y": 0.0, "yaw_vel": 0.0}

    # Action zero = the trained handstand pose.
    default_dof_pos = joint_vector(Go2StandCfg.init_state.default_joint_angles)

    # Four-leg stance the controller eases into when A is pressed. The
    # kick-up starts from here.
    stance_dof_pos = joint_vector(Go2Cfg.init_state.default_joint_angles)
    stance_ramp_s = 2.0

    # A is refused unless the robot is standing still and upright, so the
    # controller never takes over a moving robot (the failure in the
    # teammate's INTERMEDIATE log: captured mid-motion at 4.5 rad/s).
    engage_max_body_rate = 0.3  # rad/s, gyro norm
    engage_max_joint_speed = 0.5  # rad/s, any joint
    engage_min_upright = 0.9  # -projected_gravity z

    # Balance phase: past this tilt from the handstand attitude, the episode
    # would have terminated in training -- the policy has never acted there.
    # E-stop (damping) instead of letting it flail.
    fall_tilt = Go2StandCfg.termination.max_attitude_error

    # Which trained run to load (logs/go2stand/<run>, latest if None).
    load_run = os.environ.get("GO2STAND_LOAD_RUN") or None
    checkpoint = int(os.environ.get("GO2STAND_CHECKPOINT", "-1"))

    # The kick-up plan B plays (experiments/go2_kickup/optimize.py writes
    # it). Missing file: B is refused.
    kickup_plan = os.environ.get("GO2STAND_KICKUP_PLAN") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "kickup_plan.npz"
    )

    terminal_log_period = 2.0

    def __init__(self):
        expected = list(Go2StandRunnerCfg.actor.obs)
        mapped = [SIM_OBS_NAME[name] for name in self.obs_vector]
        if mapped != expected:
            raise ValueError(
                f"deploy observations {mapped} do not match the trained actor's "
                f"{expected}; every actor input must have a deploy counterpart"
            )
        if self.ctrl_freq < 20:
            raise ValueError("ctrl_freq should be > 20")
