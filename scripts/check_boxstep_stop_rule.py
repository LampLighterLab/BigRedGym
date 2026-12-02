# AI-assisted: scores a go2boxstep run against the train/evaluate loop's stop
# rule, so a run can be judged where it was trained (e.g. MoLab) without
# downloading it.
"""Score a go2boxstep run against the stop rule (robot-matched settings).

Usage:
    uv run --frozen scripts/check_boxstep_stop_rule.py <run> [--num_boxes 4]

Stop rule: 0 falls; all four feet off < 2 % of moving beats; shins/thighs
touching < 1 %; planted feet off < 5 %; each step 85-115 % of commanded;
swing peak lift within 3 cm of target; >= 80 % of hold beats stable.
Also prints the training curve and the signed swing-lift error per beat type.
"""

import argparse
import collections
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scripts.evaluate_boxstep as evaluate  # noqa: E402
from gym.envs.go2 import boxstep_reference as reference  # noqa: E402
from gym.utils.torch_quat import quat_rotate_inverse  # noqa: E402

BEAT_NAMES = {0: "fwd", 1: "right", 3: "back", 4: "left"}
FOOT_NAMES = ["FL", "FR", "RL", "RR"]


def print_training_curve(run):
    path = os.path.join("logs", "go2boxstep", run, "vitals.jsonl")
    if not os.path.exists(path):
        return
    with open(path) as file:
        rows = [json.loads(line) for line in file]
    for iteration in [100, 300, 500, 700, 900, len(rows)]:
        if iteration > len(rows):
            continue
        row = rows[iteration - 1]
        print(
            f"it {iteration:4d} total {row['rewards/total_rewards']:.2f}"
            f" ep {row['episode_time']:.1f} std {row['actor/action_std']:.2f}"
            f" swingH {row['rewards/swing_height_tracking']:.2f}"
            f" sched {row['rewards/scheduled_support']:.2f}"
            f" corr {row['rewards/correction_size']:.2f}"
        )


def roll_out(run, num_envs, num_boxes):
    args = evaluate.get_evaluation_args(
        [
            "--headless",
            f"--num_envs={num_envs}",
            "--seed=2",
            f"--num_boxes={num_boxes}",
            f"--load_run={run}",
        ]
    )
    env, runner, rollout_s = evaluate.build_env_and_runner(args)
    evaluate.restart_box_clock(env)
    feet = env.feet_indices
    leg_bodies = [
        i
        for i, name in enumerate(env._backend.body_names)
        if "calf" in name or "thigh" in name
    ]
    radius = env.cfg.boxstep.foot_radius_m
    log = collections.defaultdict(list)
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for _ in range(int(math.ceil(rollout_s / env.dt))):
        runner.set_actions(
            runner.actor_cfg["actions"],
            runner.get_inference_actions(),
            runner.actor_cfg["disable_actions"],
        )
        env.step()
        alive &= ~env.terminated
        beat_index, beat_fraction = env._compute_beat_state()
        log["k"].append(beat_index.clone())
        log["s"].append(beat_fraction.clone())
        log["alive"].append(alive.clone())
        log["contact"].append(env._detect_foot_contact().clone())
        log["stance"].append(env.scheduled_stance.clone())
        leg_force = env.contact_forces[:, leg_bodies, :].norm(dim=-1)
        log["leg_touch"].append((leg_force > 1.0).any(dim=1))
        log["foot_z"].append(env._rigid_body_pos[:, feet, 2].clone() - radius)
        log["pos"].append(env.root_states[:, :2].clone())
        gravity_xy = env.projected_gravity[:, :2].norm(dim=1)
        log["tilt"].append(torch.asin(torch.clamp(gravity_xy, max=1.0)))
        log["rate"].append(env.base_ang_vel[:, :2].abs().max(dim=1).values)
        world_x = torch.zeros_like(env.root_states[:, :3])
        world_x[:, 0] = 1.0
        world_x_in_body = quat_rotate_inverse(env.base_quat, world_x)
        log["heading"].append(
            torch.atan2(-world_x_in_body[:, 1], world_x_in_body[:, 0])
        )
        joint_angles = env.dof_pos.index_select(1, env.actuated_dof_indices)
        log["foot_hip"].append(reference.compute_foot_positions(joint_angles))
    return env, {key: torch.stack(value).cpu() for key, value in log.items()}


def score(env, log):
    settings = env.cfg.boxstep
    alive_end = log["alive"][-1]
    moving = reference.BEAT_IS_MOVING[log["k"]] & log["alive"]
    all_off = (~log["contact"]).all(dim=2)
    planted_up = log["stance"] & ~log["contact"] & log["alive"].unsqueeze(2)
    planted = log["stance"] & log["alive"].unsqueeze(2)
    step_size = env.step_size.cpu()

    share = collections.defaultdict(list)
    lift_error = []
    signed_lift = collections.defaultdict(list)
    holds = [0, 0]
    steps = log["k"].shape[0]
    for robot in range(env.num_envs):
        t = 1
        while t < steps:
            if log["s"][t, robot] > 0.05 or not log["alive"][t, robot]:
                t += 1
                continue
            beat = int(log["k"][t, robot])
            end = t
            while (
                end < steps
                and int(log["k"][end, robot]) == beat
                and log["alive"][end, robot]
            ):
                end += 1
            if end >= steps or not log["alive"][end - 1, robot]:
                break
            if reference.BEAT_IS_MOVING[beat]:
                moved = log["pos"][end - 1, robot] - log["pos"][t - 1, robot]
                direction = reference.BEAT_DIRECTIONS[beat]
                share[beat].append(float(moved @ direction) / float(step_size[robot]))
                target = (
                    settings.forward_back_clearance_m
                    if reference.BEAT_IS_FORWARD_BACK[beat]
                    else settings.swing_clearance_m
                )
                peak = log["foot_z"][t:end, robot].max(dim=0).values
                lift_error += (peak - target).abs().tolist()
                swing = ~log["stance"][t:end, robot]
                heights = log["foot_z"][t:end, robot]
                for foot in range(4):
                    if swing[:, foot].any():
                        foot_peak = heights[:, foot][swing[:, foot]].max()
                        signed_lift[(beat, foot)].append(float(foot_peak) - target)
            else:
                calm = (
                    log["contact"][t:end, robot].all(dim=1)
                    & (log["tilt"][t:end, robot] < math.radians(3))
                    & (log["rate"][t:end, robot] < 0.2)
                )
                window = 10
                stable = any(
                    bool(calm[i : i + window].all())
                    for i in range(0, max(1, calm.numel() - window + 1))
                )
                holds[0] += stable
                holds[1] += 1
            t = end

    result = {
        "falls (0)": int((~alive_end).sum()),
        "all feet off, moving beats (<2%)": round(
            100 * float(all_off[moving].float().mean()), 1
        ),
        "shin/thigh touching (<1%)": round(
            100 * float(log["leg_touch"].float().sum() / log["alive"].float().sum()), 1
        ),
        "planted feet off (<5%)": round(
            100 * float(planted_up.float().sum() / planted.float().sum()), 1
        ),
        "step share % (85-115)": {
            BEAT_NAMES[beat]: round(100 * sum(v) / len(v))
            for beat, v in sorted(share.items())
        },
        "swing peak lift within 3 cm (% of steps)": round(
            100 * sum(x <= 0.03 for x in lift_error) / max(len(lift_error), 1)
        ),
        "swing peak lift mean |err| cm": round(
            100 * sum(lift_error) / max(len(lift_error), 1), 1
        ),
        "stable holds (>=80%)": f"{holds[0]}/{holds[1]}",
    }
    print(json.dumps(result, indent=1))
    hold = ~reference.BEAT_IS_MOVING[log["k"]] & log["alive"]
    if hold.any():
        feet_down = log["contact"].all(dim=2)[hold].float().mean()
        tilt = log["tilt"][hold]
        rate = log["rate"][hold]
        level = (tilt < math.radians(3)).float().mean()
        still = (rate < 0.2).float().mean()
        print(
            f"hold beats: all feet down {100 * float(feet_down):.0f}%,"
            f" tilt mean {math.degrees(float(tilt.mean())):.1f} deg"
            f" (<3 deg {100 * float(level):.0f}%),"
            f" roll/pitch rate mean {float(rate.mean()):.2f} rad/s"
            f" (<0.2 {100 * float(still):.0f}%)"
        )
    print_hold_pose(env, log)
    print_swing_reach(env, log)
    print_beat_motion(env, log)
    print("signed swing-lift error (peak - target) [cm]:")
    for beat, name in BEAT_NAMES.items():
        cells = []
        for foot, foot_name in enumerate(FOOT_NAMES):
            values = signed_lift.get((beat, foot), [])
            if values:
                cells.append(f"{foot_name} {100 * sum(values) / len(values):+.1f}")
        print(f"  {name:5s} " + "  ".join(cells))


# AI-assisted: hold-pose check (user, 2026-12-01: settle to the same pose at
# every hold, feet not planted wider).
def print_hold_pose(env, log):
    """Feet relative to their neutral spot under the hip, end of each hold.

    Stance width is the mean left-right foot spacing (front and rear pairs)
    minus the neutral spacing, in cm; spread is the std of each foot's
    position over holds, i.e. how much the settled pose changes box to box.
    """
    neutral = reference.compute_neutral_foot_positions(
        env.cfg.boxstep.standing_height_m
    )
    hold = ~reference.BEAT_IS_MOVING[log["k"]] & log["alive"]
    end_of_hold = hold & (log["s"] > 0.9)
    feet = log["foot_hip"][end_of_hold]  # (samples, 4, 3)
    if feet.shape[0] == 0:
        return
    error = feet[..., :2] - neutral[:, :2]
    distance = error.norm(dim=-1)
    width = (feet[:, [0, 2], 1] - feet[:, [1, 3], 1]).mean(dim=1)
    neutral_width = float((neutral[[0, 2], 1] - neutral[[1, 3], 1]).mean())
    spread = error.std(dim=0).norm(dim=-1)
    print(
        "hold pose: foot from neutral cm FL FR RL RR "
        + " ".join(f"{100 * float(d):.1f}" for d in distance.mean(dim=0))
        + f" | stance width {100 * (float(width.mean()) - neutral_width):+.1f} cm"
        + " | spread box-to-box cm "
        + " ".join(f"{100 * float(s):.1f}" for s in spread)
    )


# AI-assisted: swing reach check (2026-12-01: forward steps stalled because the
# swing feet landed 10-16 cm short of the reference).
def print_swing_reach(env, log):
    """Where the swing feet are, along the step, at the end of each swing.

    Hip-frame foot offset from neutral, projected on the beat's direction,
    for the lead pair at s = sigma and the follow pair at s = 2 sigma, next to
    the reference offset d * (1 - p(s)) there. Mean over robots and boxes [cm].
    """
    sigma = env.cfg.boxstep.swing_fraction
    neutral = reference.compute_neutral_foot_positions(
        env.cfg.boxstep.standing_height_m
    )
    step_size = env.step_size.cpu().squeeze(1)
    print("swing reach along the step at touchdown, cm [lead | follow] (reference):")
    for beat, name in BEAT_NAMES.items():
        pair_index = reference.compute_leg_pair_index(torch.tensor([beat]))[0]
        lead_pair = 0 if bool(reference.BEAT_LEADS_WITH_LEFT[beat]) else 1
        direction = reference.BEAT_DIRECTIONS[beat]
        cells = []
        for end_fraction, pair in ((sigma, lead_pair), (2.0 * sigma, 1 - lead_pair)):
            feet = [f for f in range(4) if int(pair_index[f]) == pair]
            reach, target = [], []
            for robot in range(env.num_envs):
                at_end = (
                    (log["k"][:, robot] == beat)
                    & log["alive"][:, robot]
                    & (log["s"][:, robot] < end_fraction)
                )
                steps = torch.nonzero(at_end).flatten()
                if len(steps) == 0:
                    continue
                last = steps[
                    torch.cat([steps[1:] - steps[:-1] > 1, torch.tensor([True])])
                ]
                progress = reference.compute_body_progress(
                    torch.tensor([beat]),
                    torch.tensor([end_fraction], dtype=torch.float64),
                    sigma,
                )
                for t in last.tolist():
                    for f in feet:
                        offset = log["foot_hip"][t, robot, f, :2] - neutral[f, :2]
                        reach.append(float(offset @ direction))
                        target.append(float(step_size[robot]) * (1 - float(progress)))
            if reach:
                cells.append(
                    f"{100 * sum(reach) / len(reach):+5.1f}"
                    f" ({100 * sum(target) / len(target):+5.1f})"
                )
        print(f"  {name:5s} " + " | ".join(cells))


def print_beat_motion(env, log):
    """Mean body motion per beat type, split into lead swing, follow swing, rest.

    World-frame dx, dy [cm] and heading change [deg], averaged over robots and
    boxes, for robots alive at the end.
    """
    sigma = env.cfg.boxstep.swing_fraction
    edges = [0.0, sigma, 2.0 * sigma, 1.0]
    alive = log["alive"][-1]
    print("beat motion, mean dx/dy cm and dyaw deg: [lead swing | follow swing | rest]")
    for beat, name in list(BEAT_NAMES.items()) + [(2, "hold"), (5, "hold2")]:
        cells = []
        for low, high in zip(edges[:-1], edges[1:]):
            dx, dy, dyaw = [], [], []
            for robot in torch.nonzero(alive).flatten().tolist():
                in_window = (
                    (log["k"][:, robot] == beat)
                    & (log["s"][:, robot] >= low)
                    & (log["s"][:, robot] < high)
                )
                steps = torch.nonzero(in_window).flatten()
                if len(steps) < 2:
                    continue
                breaks = torch.nonzero(steps[1:] - steps[:-1] > 1).flatten()
                for run in torch.tensor_split(steps, (breaks + 1).tolist()):
                    start, end = int(run[0]) - 1, int(run[-1])
                    if start < 0:
                        continue
                    moved = log["pos"][end, robot] - log["pos"][start, robot]
                    turned = log["heading"][end, robot] - log["heading"][start, robot]
                    turned = math.atan2(math.sin(turned), math.cos(turned))
                    dx.append(float(moved[0]))
                    dy.append(float(moved[1]))
                    dyaw.append(turned)
            if dx:
                cells.append(
                    f"{100 * sum(dx) / len(dx):+5.1f} {100 * sum(dy) / len(dy):+5.1f}"
                    f" {math.degrees(sum(dyaw) / len(dyaw)):+5.1f}"
                )
        print(f"  {name:5s} " + " | ".join(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--num_boxes", type=float, default=4.0)
    args = parser.parse_args()
    print_training_curve(args.run)
    with torch.no_grad():
        env, log = roll_out(args.run, args.num_envs, args.num_boxes)
        score(env, log)


if __name__ == "__main__":
    main()
