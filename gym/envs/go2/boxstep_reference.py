# AI-assisted: box-step reference math (beat clock, clock observations, foot
# paths, leg inverse kinematics) written from BOXSTEP_MATH.md Parts 1-3, so the
# training task and the robot deploy code share one copy.
"""Waltz box-step reference for the Go2.

Pure torch, no simulator imports. Every function is batched over N robots.
Symbols follow BOXSTEP_MATH.md:

    T_b  beat period (s)             k  beat within the box, 0..5
    s    beat fraction, 0 <= s < 1   sigma  swing fraction of a beat
    u    swing progress of a leg pair, 0..1
    q    foot progress over ground   p  body progress over ground
    d    step size (m)               h  standing height, g_c swing clearance

Leg order is FL, FR, RL, RR; joint order is hip, thigh, calf. Pair 0 is the
pair holding FL, pair 1 the other: left and right legs on pace beats, FL+RR
and FR+RL on trot beats. Body frame: x forward, y left, z up.
"""

import math

import torch

BEATS_PER_BOX = 6

# Beat schedule, MATH 1.3. Row k is beat k of the box.
BEAT_DIRECTIONS = torch.tensor(
    [
        [1.0, 0.0],  # 0 forward
        [0.0, -1.0],  # 1 right
        [0.0, 0.0],  # 2 hold
        [-1.0, 0.0],  # 3 back
        [0.0, 1.0],  # 4 left
        [0.0, 0.0],  # 5 hold
    ]
)
# True: pair 0 (the pair holding FL) swings first.
BEAT_LEADS_WITH_LEFT = torch.tensor([True, False, False, False, True, False])
BEAT_IS_MOVING = torch.tensor([True, True, False, True, True, False])
# Forward and back beats lift the swing feet higher (front feet caught the
# ground on a forward step on the real robot, 2026-11-30).
BEAT_IS_FORWARD_BACK = torch.tensor([True, False, False, True, False, False])
# AI-assisted: forward and back beats pair the legs diagonally (trot), sideways
# beats by side (pace). With pace pairs on a forward step only one side's legs
# push, and the body yawed and slid sideways instead of moving forward (runs
# Dec01_07-59-30_, Dec01_14-44-43_; user's decision 2026-12-01).
BEAT_IS_TROT = BEAT_IS_FORWARD_BACK.clone()
# AI-assisted: fraction of the beat over which the body moves its step, rest
# to rest (never shorter than the two swings, 2 sigma). Was 2 sigma (0.47 at
# 70 BPM): the body had to reach 0.79 m/s, and at kp 30 trot seed 1
# (Dec01_18-08-51_) covered about 12 of 20 cm. 0.8 gives 0.46 m/s and leaves
# 0.17 s to settle before the next beat (user's go-ahead 2026-12-01). 0.8
# reached 76-87 % of forward/back over two seeds (Dec01_20-01-31_,
# Dec01_20-54-28_), short mostly in the follow swing where the body is
# fastest; 1.0 (Dec01_21-37-53_) reached the same 75-76 % with more feet
# off the ground, so back to 0.8. Forward and back (trot) beats only: on
# sideways beats it slid the body about 6 cm sideways with all four feet
# down after the swings (Dec01_20-54-28_), which looked worse than the
# 2-sigma sidestep (user, 2026-12-01), so sideways beats keep 2 sigma.
BODY_WINDOW_FRACTION = 0.8

# Leg geometry from go2.urdf, MATH 3.1.
HIP_OFFSET_M = 0.0955
LINK_LENGTH_M = 0.213
CALF_STRAIGHTEST_RAD = -0.83776
CALF_MOST_BENT_RAD = -2.7227
LEG_SIDE_SIGN = torch.tensor([1.0, -1.0, 1.0, -1.0])
# Which pair each leg belongs to, FL, FR, RL, RR. Pace: 0 = left, 1 = right.
# Trot: 0 = FL+RR, 1 = FR+RL.
LEG_PAIR_INDEX = torch.tensor([0, 1, 0, 1])
LEG_PAIR_INDEX_TROT = torch.tensor([0, 1, 1, 0])


def compute_beat_state(time_s, beat_period_s):
    """Return (beat_index (N,) long in 0..5, beat_fraction (N,) in [0, 1))."""
    beats_elapsed = time_s / beat_period_s
    beats_completed = torch.floor(beats_elapsed)
    beat_fraction = beats_elapsed - beats_completed
    beat_index = torch.remainder(beats_completed, BEATS_PER_BOX).long()
    return beat_index, beat_fraction


def compute_beat_clock(beat_fraction):
    """Return the music clock (N, 2): sin and cos of 2*pi*s.

    sin crosses zero upward exactly on each beat of the music.
    """
    beat_phase = 2.0 * math.pi * beat_fraction
    return torch.stack((torch.sin(beat_phase), torch.cos(beat_phase)), dim=1)


def compute_beat_of_box(beat_index):
    """Return which beat of the box it is (N, 6) as a one-hot float vector."""
    return torch.nn.functional.one_hot(beat_index, BEATS_PER_BOX).float()


def compute_leg_pair_index(beat_index):
    """Return (N, 4) long: the pair (0 or 1) each leg swings with this beat."""
    device = beat_index.device
    is_trot = BEAT_IS_TROT.to(device)[beat_index].unsqueeze(1)
    return torch.where(
        is_trot, LEG_PAIR_INDEX_TROT.to(device), LEG_PAIR_INDEX.to(device)
    )


def compute_swing_progress(beat_index, beat_fraction, swing_fraction):
    """Return u (N, 2) in [0, 1] for pair 0 and pair 1. Zero on holds."""
    is_moving = BEAT_IS_MOVING.to(beat_index.device)[beat_index]
    leads_with_left = BEAT_LEADS_WITH_LEFT.to(beat_index.device)[beat_index]
    lead_progress = torch.clamp(beat_fraction / swing_fraction, 0.0, 1.0)
    follow_progress = torch.clamp(
        (beat_fraction - swing_fraction) / swing_fraction, 0.0, 1.0
    )
    left_progress = torch.where(leads_with_left, lead_progress, follow_progress)
    right_progress = torch.where(leads_with_left, follow_progress, lead_progress)
    swing_progress = torch.stack((left_progress, right_progress), dim=1)
    return swing_progress * is_moving.unsqueeze(1)


def compute_body_window(beat_index, beat_fraction, swing_fraction):
    """Return (N,) beat fraction over which the body moves this beat.

    max(2 sigma, W) on forward and back (trot) beats, 2 sigma on the others.
    """
    two_sigma = torch.as_tensor(
        2.0 * swing_fraction, dtype=beat_fraction.dtype, device=beat_fraction.device
    ).expand_as(beat_fraction)
    is_trot = BEAT_IS_TROT.to(beat_index.device)[beat_index]
    slow = torch.clamp(two_sigma, min=BODY_WINDOW_FRACTION)
    return torch.where(is_trot, slow, two_sigma)


def compute_body_progress(beat_index, beat_fraction, swing_fraction):
    """Return p (N,) in [0, 1]: rest-to-rest over the body window."""
    window = compute_body_window(beat_index, beat_fraction, swing_fraction)
    window_progress = torch.clamp(beat_fraction / window, max=1.0)
    return 0.5 * (1.0 - torch.cos(math.pi * window_progress))


def compute_foot_offsets(
    beat_index,
    beat_fraction,
    swing_fraction,
    step_size_m,
    swing_clearance_m,
    forward_back_clearance_m=None,
):
    """Return each foot's offset from neutral (N, 4, 3) in metres.

    Horizontal: r = d * (q - p) * e_k. Vertical: g_c * sin(pi * u).
    """
    pair_progress = compute_swing_progress(beat_index, beat_fraction, swing_fraction)
    foot_progress = pair_progress.gather(1, compute_leg_pair_index(beat_index))
    foot_ground_progress = 0.5 * (1.0 - torch.cos(math.pi * foot_progress))
    body_progress = compute_body_progress(beat_index, beat_fraction, swing_fraction)
    direction = BEAT_DIRECTIONS.to(beat_fraction.device)[beat_index]

    relative_progress = foot_ground_progress - body_progress.unsqueeze(1)
    horizontal_offset = (
        step_size_m.reshape(-1, 1, 1)
        * relative_progress.unsqueeze(2)
        * direction.unsqueeze(1)
    )
    clearance = torch.full_like(beat_fraction, swing_clearance_m)
    if forward_back_clearance_m is not None:
        forward_back = BEAT_IS_FORWARD_BACK.to(beat_index.device)[beat_index]
        clearance = torch.where(forward_back, forward_back_clearance_m, clearance)
    lift = clearance.unsqueeze(1) * torch.sin(math.pi * foot_progress)
    return torch.cat((horizontal_offset, lift.unsqueeze(2)), dim=2)


def compute_scheduled_stance(beat_index, beat_fraction, swing_fraction):
    """Return (N, 4) bool, True where a foot is scheduled to be on the ground."""
    is_moving = BEAT_IS_MOVING.to(beat_index.device)[beat_index]
    leads_with_left = BEAT_LEADS_WITH_LEFT.to(beat_index.device)[beat_index]
    lead_swinging = is_moving & (beat_fraction < swing_fraction)
    follow_swinging = (
        is_moving
        & (beat_fraction >= swing_fraction)
        & (beat_fraction < 2.0 * swing_fraction)
    )
    left_swinging = torch.where(leads_with_left, lead_swinging, follow_swinging)
    right_swinging = torch.where(leads_with_left, follow_swinging, lead_swinging)
    pair_swinging = torch.stack((left_swinging, right_swinging), dim=1)
    return ~pair_swinging.gather(1, compute_leg_pair_index(beat_index))


def compute_body_velocity(
    beat_index, beat_fraction, swing_fraction, step_size_m, beat_period_s
):
    """Return the reference body velocity d * dp/dt * e_k (N, 2) in m/s."""
    window = compute_body_window(beat_index, beat_fraction, swing_fraction)
    in_window = beat_fraction < window
    progress_rate_per_beat = (
        (math.pi / (2.0 * window)) * torch.sin(math.pi * beat_fraction / window)
    ) * in_window
    speed = step_size_m * progress_rate_per_beat / beat_period_s
    direction = BEAT_DIRECTIONS.to(beat_fraction.device)[beat_index]
    return speed.unsqueeze(1) * direction


def compute_neutral_foot_positions(standing_height_m, device="cpu"):
    """Return each foot's neutral position (4, 3) in its own hip frame.

    Directly below the thigh joint at the standing height: (0, side * l1, -h).
    """
    side_sign = LEG_SIDE_SIGN.to(device)
    return torch.stack(
        (
            torch.zeros(4, device=device),
            side_sign * HIP_OFFSET_M,
            torch.full((4,), -standing_height_m, device=device),
        ),
        dim=1,
    )


def solve_leg_joint_angles(foot_position_m):
    """Return joint angles (N, 12) for foot targets (N, 4, 3) in each hip frame.

    MATH 3.3-3.5. The knee is clamped to its joint limits, which also caps the
    leg at the reach limit; the leg then points at the target but falls short.
    """
    foot_x, foot_y, foot_z = foot_position_m.unbind(dim=2)
    side_offset = LEG_SIDE_SIGN.to(foot_position_m.device) * HIP_OFFSET_M

    leg_plane_length = torch.sqrt(
        torch.clamp(foot_y**2 + foot_z**2 - HIP_OFFSET_M**2, min=0.0)
    )
    hip_angle = torch.atan2(
        leg_plane_length * foot_y + side_offset * foot_z,
        side_offset * foot_y - leg_plane_length * foot_z,
    )

    thigh_to_foot_squared = foot_x**2 + leg_plane_length**2
    knee_cosine = torch.clamp(
        thigh_to_foot_squared / (2.0 * LINK_LENGTH_M**2) - 1.0,
        min=math.cos(CALF_MOST_BENT_RAD),
        max=math.cos(CALF_STRAIGHTEST_RAD),
    )
    calf_angle = -torch.arccos(knee_cosine)
    thigh_angle = torch.atan2(-foot_x, leg_plane_length) - 0.5 * calf_angle

    joint_angles = torch.stack((hip_angle, thigh_angle, calf_angle), dim=2)
    return joint_angles.reshape(foot_position_m.shape[0], 12)


def compute_foot_positions(joint_angles):
    """Return each foot's position (N, 4, 3) in its hip frame from (N, 12) angles.

    Forward kinematics, MATH 3.2. The inverse of solve_leg_joint_angles.
    """
    hip, thigh, calf = joint_angles.reshape(-1, 4, 3).unbind(dim=2)
    side_offset = LEG_SIDE_SIGN.to(joint_angles.device) * HIP_OFFSET_M
    foot_x = -LINK_LENGTH_M * (torch.sin(thigh) + torch.sin(thigh + calf))
    plane_z = -LINK_LENGTH_M * (torch.cos(thigh) + torch.cos(thigh + calf))
    foot_y = side_offset * torch.cos(hip) - plane_z * torch.sin(hip)
    foot_z = side_offset * torch.sin(hip) + plane_z * torch.cos(hip)
    return torch.stack((foot_x, foot_y, foot_z), dim=2)


def compute_reference_foot_positions(
    time_s,
    beat_period_s,
    swing_fraction,
    step_size_m,
    standing_height_m,
    swing_clearance_m,
    forward_back_clearance_m=None,
):
    """Return the reference foot targets (N, 4, 3), each in its own hip frame.

    swing_fraction is sigma, one pair's swing as a fraction of the beat.
    """
    beat_index, beat_fraction = compute_beat_state(time_s, beat_period_s)
    foot_offsets = compute_foot_offsets(
        beat_index,
        beat_fraction,
        swing_fraction,
        step_size_m,
        swing_clearance_m,
        forward_back_clearance_m,
    )
    neutral_feet = compute_neutral_foot_positions(standing_height_m, time_s.device)
    return neutral_feet.unsqueeze(0) + foot_offsets


def compute_command_foot_positions(
    reference_foot_positions,
    beat_index,
    beat_fraction,
    swing_fraction,
    standing_height_m,
    command_lift_gain=1.0,
    stance_push_m=0.0,
    command_step_gain=1.0,
    step_size_m=None,
    swing_reach_fraction=1.0,
    swing_clearance_m=None,
    forward_back_clearance_m=None,
    swing_lift_fraction=1.0,
):
    """Return the foot targets sent to the PD loop (N, 4, 3), hip frames.

    The reference positions are where the feet should end up; at kp 30 the
    stance legs sag about 6 cm and the swing foot barely leaves the ground
    (run Nov30_19-36-43_). The command scales the swing lift by
    command_lift_gain and extends each stance leg by
    stance_push_m * sin(pi * u_other) while the other pair swings. Rewards
    still score the reference positions. Gains 1 and 0 return the reference.

    command_step_gain scales each foot's horizontal offset from neutral, so
    the stance feet are commanded further behind the body and the swing foot
    further ahead (run 12: at kp 30 the body covered 2 cm of the 10 cm the
    reference moves it during the lead swing).

    swing_reach_fraction < 1 (needs step_size_m, (N,)) moves a swinging
    foot's horizontal command ahead in phase: it reaches its landing spot at
    u = swing_reach_fraction instead of u = 1 and holds it, so the leg that
    lags at kp 30 lands closer to the spot. Planted feet and the landing spot
    itself are unchanged, so nothing jumps at touchdown.

    swing_lift_fraction < 1 (needs the clearances) does the same vertically:
    the commanded lift is g_c * sin(pi * min(u / f, 1)), so the swing foot is
    commanded back down by u = f and the lagging leg lands nearer u = 1.
    """
    pair_progress = compute_swing_progress(beat_index, beat_fraction, swing_fraction)
    pair_index = compute_leg_pair_index(beat_index)
    foot_progress = pair_progress.gather(1, pair_index)
    other_progress = pair_progress.gather(1, 1 - pair_index)
    swinging = (foot_progress > 0.0) & (foot_progress < 1.0)
    lift = reference_foot_positions[..., 2] + standing_height_m
    push = stance_push_m * torch.sin(math.pi * other_progress) * (~swinging)
    command = reference_foot_positions.clone()
    lift_command = lift
    # AI-assisted: vertical phase lead (2026-12-02). Dec02_04-20-08_ landed
    # its lead pairs at s = 0.36-0.38 instead of 0.23 while the follow pairs
    # lifted on time, so all four feet were off at s = 0.20-0.30.
    if swing_lift_fraction < 1.0:
        clearance = torch.full_like(beat_fraction, swing_clearance_m)
        if forward_back_clearance_m is not None:
            forward_back = BEAT_IS_FORWARD_BACK.to(beat_index.device)[beat_index]
            clearance = torch.where(forward_back, forward_back_clearance_m, clearance)
        lead_lift = torch.clamp(foot_progress / swing_lift_fraction, max=1.0)
        lift_command = (
            clearance.unsqueeze(1) * torch.sin(math.pi * lead_lift) * swinging
        ).to(lift.dtype)
    command[..., 2] += command_lift_gain * lift_command - lift - push
    # AI-assisted: horizontal gain compensation (run 12).
    neutral = compute_neutral_foot_positions(
        standing_height_m, reference_foot_positions.device
    ).to(reference_foot_positions.dtype)
    horizontal_offset = reference_foot_positions[..., :2] - neutral[:, :2]
    command[..., :2] += (command_step_gain - 1.0) * horizontal_offset
    # AI-assisted: swing phase lead (2026-12-01). Dec02_02-19-51_ landed its
    # swing feet at about half the reference distance or less on every beat.
    if swing_reach_fraction < 1.0:
        ground = 0.5 * (1.0 - torch.cos(math.pi * foot_progress))
        lead_progress = torch.clamp(foot_progress / swing_reach_fraction, max=1.0)
        lead_ground = 0.5 * (1.0 - torch.cos(math.pi * lead_progress))
        direction = BEAT_DIRECTIONS.to(beat_index.device)[beat_index]
        extra = step_size_m.reshape(-1, 1) * (lead_ground - ground)
        command[..., :2] += extra.unsqueeze(2) * direction.unsqueeze(1).to(
            command.dtype
        )
    return command


def compute_reference_joint_angles(
    time_s,
    beat_period_s,
    swing_fraction,
    step_size_m,
    standing_height_m,
    swing_clearance_m,
    forward_back_clearance_m=None,
    command_lift_gain=1.0,
    stance_push_m=0.0,
    command_step_gain=1.0,
    swing_reach_fraction=1.0,
    swing_lift_fraction=1.0,
):
    """Return the absolute commanded joint angles (N, 12) for the whole robot.

    time_s, beat_period_s and step_size_m are (N,) tensors; swing_fraction,
    standing_height_m and swing_clearance_m are floats. command_lift_gain,
    stance_push_m, command_step_gain, swing_reach_fraction and
    swing_lift_fraction: see compute_command_foot_positions.
    """
    foot_targets = compute_reference_foot_positions(
        time_s,
        beat_period_s,
        swing_fraction,
        step_size_m,
        standing_height_m,
        swing_clearance_m,
        forward_back_clearance_m,
    )
    beat_index, beat_fraction = compute_beat_state(time_s, beat_period_s)
    command = compute_command_foot_positions(
        foot_targets,
        beat_index,
        beat_fraction,
        swing_fraction,
        standing_height_m,
        command_lift_gain,
        stance_push_m,
        command_step_gain,
        step_size_m,
        swing_reach_fraction,
        swing_clearance_m,
        forward_back_clearance_m,
        swing_lift_fraction,
    )
    return solve_leg_joint_angles(command)
