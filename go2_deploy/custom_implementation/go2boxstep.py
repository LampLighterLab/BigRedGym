# Started by Abha Bhole (jthomforde/BigRedGym#2) in the CustomConfig format.
# AI-assisted: completed with the beat clock, clock observations and the
# time-varying joint reference. Self-contained per the TA instructions (no
# imports of our env/config files): the math is a one-robot copy of
# gym/envs/go2/boxstep_reference.py, and
# gym/envs/go2/test_boxstep_deploy.py checks the copy matches training.
"""Go2 waltz box step: custom deploy implementation for task "go2boxstep".

Team: James Thomforde (jht224), Max Kinder (dmk299), Abha Bhole (ab2792).

Notes for course staff
----------------------
- Task: go2boxstep. Please use the policy bundle we send with this branch
  (logs/policies/boxstep_Dec02_20-20-19, exported from run Dec02_20-20-19_ at
  commit 83bf6fe) or that run's log folder, rather than retraining.
- **Gait.** Forward and back beats step diagonal pairs (FL+RR, then FR+RL,
  trot); sideways beats step side pairs (both left legs, then both right,
  pace). On forward/back beats the body moves its 20 cm over 0.8 of the beat;
  sideways over the two swings.
- Beat clock: starts when the controller enters CUSTOM_CTRL (press "c" / A on
  beat 1 of the music) and runs at TEMPO_BPM. Before that it holds beat 1, so
  the reference is the standing pose.
- **Action space is customized.** The policy outputs corrections on top of a
  time-varying reference (absolute joint angles), and the training default
  posture is all zeros. The deploy code applies targets as
  ``action + cfg.default_dof_pos``, so update_custom_buffers writes the current
  reference into ``cfg.default_dof_pos`` every control step. For the same reason
  ``dof_pos_obs`` is overridden to the raw joint angles (training observes
  q - 0).
- **Gain-compensated targets.** At kp 30 the stance legs sag and the swing
  foot barely lifts, so the commanded targets double the swing lift and extend
  the stance legs up to 6 cm while the other pair swings (as in training).
  The swing foot's horizontal target also reaches its landing spot at 45 % of
  the swing instead of at touchdown (phase lead for the same lag). The leg IK
  clamps the knee straight where a commanded target is out of reach (about
  6 % of a box, mostly stance legs during the push).
- **PD gains and command path match the DeployConfig defaults.** This branch
  trains at kp = 30, kd = 2 (randomized x0.85-1.15 and x0.75-1.25) with a
  500 Hz physics step, reproduces the 0.095 s EMA on the corrections exactly,
  and randomizes a 0-18 ms command delay. Please run with the default gains
  and filter.
"""

import math

import torch

from go2_deploy.custom_implementation.custom_config import CustomConfig
from go2_deploy.state import State

# ---------------------------------------------------------------------------
# Settings (Go2BoxStepCfg.boxstep at training time)
# ---------------------------------------------------------------------------
TEMPO_BPM = 70.0  # trained at 70 BPM
STEP_SIZE_M = 0.20  # trained on 0.18-0.22 m; deploy the middle
SWING_FRACTION = 0.2 * 70.0 / 60.0  # one pair's swing, fraction of a beat
STANDING_HEIGHT_M = 0.30  # hip joint above the feet
SWING_CLEARANCE_M = 0.06  # swing foot lift, sideways beats
FORWARD_BACK_CLEARANCE_M = 0.10  # swing foot lift, forward and back beats
# Gain compensation of the commanded targets (kp 30 sags the stance legs and
# barely lifts the swing foot): swing lift x COMMAND_LIFT_GAIN, stance legs
# extended by STANCE_PUSH_M * sin(pi * u_other) while the other pair swings.
COMMAND_LIFT_GAIN = 2.0
STANCE_PUSH_M = 0.06
# Horizontal offsets from neutral x COMMAND_STEP_GAIN (stance feet further
# behind, swing foot further ahead), so kp 30 pushes the body along.
COMMAND_STEP_GAIN = 1.0  # 1.3 hopped (Dec01_22-18-19_)
# A swinging foot's horizontal command reaches its landing spot at this
# fraction of the swing (phase lead for the kp 30 lag), then holds it.
SWING_REACH_FRACTION = 0.45
# A swinging foot is commanded back down by this fraction of the swing.
SWING_LIFT_FRACTION = 1.0  # 0.7 tried (Dec02_06-10-26_); off

# ---------------------------------------------------------------------------
# Box schedule and leg geometry (boxstep_reference.py)
# ---------------------------------------------------------------------------
BEATS_PER_BOX = 6
# Body direction (x forward, y left) per beat: forward, right, hold, back,
# left, hold.
BEAT_DIRECTIONS = [
    (1.0, 0.0),
    (0.0, -1.0),
    (0.0, 0.0),
    (-1.0, 0.0),
    (0.0, 1.0),
    (0.0, 0.0),
]
BEAT_LEADS_WITH_LEFT = [True, False, False, False, True, False]
BEAT_IS_MOVING = [True, True, False, True, True, False]
BEAT_IS_FORWARD_BACK = [True, False, False, True, False, False]
# Forward and back beats pair the legs diagonally (trot); sideways by side.
BEAT_IS_TROT = [True, False, False, True, False, False]
# On forward and back beats the body moves its step over this fraction of
# the beat (at least 2 sigma); on sideways beats over the two swings.
BODY_WINDOW_FRACTION = 0.8

HIP_OFFSET_M = 0.0955
LINK_LENGTH_M = 0.213
CALF_STRAIGHTEST_RAD = -0.83776
CALF_MOST_BENT_RAD = -2.7227
LEG_SIDE_SIGN = [1.0, -1.0, 1.0, -1.0]  # FL, FR, RL, RR
# Pair 0 (the pair holding FL) per leg, FL, FR, RL, RR.
LEG_IN_PAIR_0_PACE = [True, False, True, False]  # left legs
LEG_IN_PAIR_0_TROT = [True, False, False, True]  # FL + RR

# Unitree motor order -> canonical FL, FR, RL, RR (same as deploy_utility).
UNITREE_TO_CANONICAL_JOINT_IDX = torch.tensor([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])


def compute_beat_state(beat_time_s, beat_period_s):
    """Return (beat index 0..5, beat fraction in [0, 1))."""
    beats_elapsed = beat_time_s / beat_period_s
    beats_completed = math.floor(beats_elapsed)
    return int(beats_completed % BEATS_PER_BOX), beats_elapsed - beats_completed


def smooth_step(progress):
    """Rest-to-rest profile (1 - cos(pi x)) / 2 for x in [0, 1]."""
    return 0.5 * (1.0 - math.cos(math.pi * progress))


def clamp(value, low, high):
    return min(max(value, low), high)


def compute_foot_offsets(beat_index, beat_fraction):
    """Return each foot's commanded (x, y, z) offset from neutral [m].

    FL, FR, RL, RR. Pairs are diagonal (FL+RR, FR+RL) on forward and back
    beats and by side on sideways beats. Lead pair swings in [0, sigma),
    follow pair in [sigma, 2 sigma). The body moves rest to rest over
    [0, max(2 sigma, W)) on forward and back beats and [0, 2 sigma) sideways.
    Offset = step_gain * d * (q - p) * e; height = gain * g_c * sin(pi * u)
    minus the stance push. Zero on hold beats.
    """
    if not BEAT_IS_MOVING[beat_index]:
        return [(0.0, 0.0, 0.0)] * 4
    sigma = SWING_FRACTION
    lead_progress = clamp(beat_fraction / sigma, 0.0, 1.0)
    follow_progress = clamp((beat_fraction - sigma) / sigma, 0.0, 1.0)
    body_window = 2.0 * sigma
    if BEAT_IS_TROT[beat_index]:
        body_window = max(body_window, BODY_WINDOW_FRACTION)
    body_progress = smooth_step(min(beat_fraction / body_window, 1.0))
    direction_x, direction_y = BEAT_DIRECTIONS[beat_index]
    clearance = (
        FORWARD_BACK_CLEARANCE_M
        if BEAT_IS_FORWARD_BACK[beat_index]
        else SWING_CLEARANCE_M
    )
    offsets = []
    trot = BEAT_IS_TROT[beat_index]
    in_pair_0 = LEG_IN_PAIR_0_TROT if trot else LEG_IN_PAIR_0_PACE
    for leg_in_pair_0 in in_pair_0:
        leads = leg_in_pair_0 == BEAT_LEADS_WITH_LEFT[beat_index]
        swing_progress = lead_progress if leads else follow_progress
        other_progress = follow_progress if leads else lead_progress
        reach_progress = min(swing_progress / SWING_REACH_FRACTION, 1.0)
        relative = (
            COMMAND_STEP_GAIN
            * STEP_SIZE_M
            * (smooth_step(reach_progress) - body_progress)
        )
        lift_progress = min(swing_progress / SWING_LIFT_FRACTION, 1.0)
        lift = clearance * math.sin(math.pi * lift_progress)
        # Commanded (gain-compensated) height, as in
        # boxstep_reference.compute_command_foot_positions.
        swinging = 0.0 < swing_progress < 1.0
        push = 0.0 if swinging else STANCE_PUSH_M * math.sin(math.pi * other_progress)
        height = COMMAND_LIFT_GAIN * lift - push
        offsets.append((relative * direction_x, relative * direction_y, height))
    return offsets


def solve_leg_joint_angles(foot_x, foot_y, foot_z, side_sign):
    """Return (hip, thigh, calf) for a foot target in the hip frame [rad].

    Closed-form leg IK (BOXSTEP_MATH.md 3.3-3.5), knee clamped to its limits.
    """
    side_offset = side_sign * HIP_OFFSET_M
    leg_plane_length = math.sqrt(max(foot_y**2 + foot_z**2 - HIP_OFFSET_M**2, 0.0))
    hip = math.atan2(
        leg_plane_length * foot_y + side_offset * foot_z,
        side_offset * foot_y - leg_plane_length * foot_z,
    )
    knee_cosine = clamp(
        (foot_x**2 + leg_plane_length**2) / (2.0 * LINK_LENGTH_M**2) - 1.0,
        math.cos(CALF_MOST_BENT_RAD),
        math.cos(CALF_STRAIGHTEST_RAD),
    )
    calf = -math.acos(knee_cosine)
    thigh = math.atan2(-foot_x, leg_plane_length) - 0.5 * calf
    return hip, thigh, calf


def compute_reference_angles(beat_time_s):
    """Return the absolute reference joint angles (12,) at beat_time_s."""
    beat_index, beat_fraction = compute_beat_state(beat_time_s, 60.0 / TEMPO_BPM)
    angles = []
    for side_sign, (dx, dy, dz) in zip(
        LEG_SIDE_SIGN, compute_foot_offsets(beat_index, beat_fraction)
    ):
        neutral_y = side_sign * HIP_OFFSET_M
        angles.extend(
            solve_leg_joint_angles(
                dx, neutral_y + dy, -STANDING_HEIGHT_M + dz, side_sign
            )
        )
    return torch.tensor(angles, dtype=torch.float)


class Go2BoxStepDeploy(CustomConfig):
    task_name = "go2boxstep"

    # Must match Go2BoxStepRunnerCfg.actor.obs (52 numbers).
    obs_vector = [
        "base_ang_vel",
        "projected_gravity",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
        "beat_clock_obs",
        "tempo_bpm",
        "beat_of_box_obs",
        "step_size",
    ]

    custom_obs_sizes = {
        "beat_clock_obs": 2,
        "tempo_bpm": 1,
        "beat_of_box_obs": BEATS_PER_BOX,
        "step_size": 1,
    }

    # Training uses zero default joint angles; the gait reference supplies the
    # posture. update_custom_buffers overwrites cfg.default_dof_pos with it.
    default_dof_pos = 12 * [0.0]

    # Go2BoxStepCfg.scaling at training time (observations are divided by these;
    # dof_pos_target is also the action scale).
    class DeployScaling:
        base_ang_vel = 0.3
        base_lin_vel = 0.4
        base_height = 0.3
        commands = [3, 1, 3]
        dof_pos = 4 * [1.0472, 2.53075, 0.94247]
        dof_pos_obs = 4 * [1.0472, 2.53075, 0.94247]
        dof_pos_target = 4 * [0.5236, 1.265375, 0.471235]
        dof_vel = 4 * [2.0, 2.0, 4.0]
        tau_ff = 4 * [23.7, 23.7, 45.43]
        tempo_bpm = 100.0
        reference_body_velocity = 0.4
        beat_displacement = 0.3

    def get_custom_buffers_dict(self):
        return {
            "beat_time": 0.0,  # seconds since beat 1 of the box
            "beat_start_time": -1.0,  # monotonic time of beat 1; -1 = not started
            "tempo_bpm": TEMPO_BPM,
            "step_size": STEP_SIZE_M,
            "gait_reference": compute_reference_angles(0.0),
        }

    def update_custom_buffers(self, main_controller, t):
        running = main_controller._state == State.CUSTOM_CTRL
        if running and main_controller.beat_start_time < 0.0:
            main_controller.beat_start_time = t
        elif not running:
            main_controller.beat_start_time = -1.0
        main_controller.beat_time = (
            t - main_controller.beat_start_time if running else 0.0
        )
        main_controller.gait_reference = compute_reference_angles(
            main_controller.beat_time
        )
        # Targets are applied as action + default_dof_pos: make that the reference.
        main_controller.cfg.default_dof_pos[:] = main_controller.gait_reference

    def get_custom_obs_pieces(self):
        return {
            "dof_pos_obs": self._get_obs_dof_pos_obs,
            "beat_clock_obs": self._get_obs_beat_clock,
            "tempo_bpm": self._get_obs_tempo_bpm,
            "beat_of_box_obs": self._get_obs_beat_of_box,
            "step_size": self._get_obs_step_size,
        }

    @staticmethod
    def _beat_state(main_controller):
        return compute_beat_state(
            main_controller.beat_time, 60.0 / main_controller.tempo_bpm
        )

    # Raw joint angles: the training default posture is zero (see notes above).
    @staticmethod
    def _get_obs_dof_pos_obs(main_controller, lowstate_msg):
        motor_states = lowstate_msg.motor_state
        joint_angles = torch.tensor([motor_states[i].q for i in range(12)])
        return joint_angles[UNITREE_TO_CANONICAL_JOINT_IDX]

    # Music clock: sin crosses zero upward on each beat.
    @staticmethod
    def _get_obs_beat_clock(main_controller, lowstate_msg):
        _, beat_fraction = Go2BoxStepDeploy._beat_state(main_controller)
        beat_phase = 2.0 * math.pi * beat_fraction
        return torch.tensor([math.sin(beat_phase), math.cos(beat_phase)])

    @staticmethod
    def _get_obs_tempo_bpm(main_controller, lowstate_msg):
        return torch.tensor([main_controller.tempo_bpm])

    # Which beat of the six-beat box it is, one-hot.
    @staticmethod
    def _get_obs_beat_of_box(main_controller, lowstate_msg):
        beat_index, _ = Go2BoxStepDeploy._beat_state(main_controller)
        one_hot = torch.zeros(BEATS_PER_BOX)
        one_hot[beat_index] = 1.0
        return one_hot

    @staticmethod
    def _get_obs_step_size(main_controller, lowstate_msg):
        return torch.tensor([main_controller.step_size])
