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
    print("signed swing-lift error (peak - target) [cm]:")
    for beat, name in BEAT_NAMES.items():
        cells = []
        for foot, foot_name in enumerate(FOOT_NAMES):
            values = signed_lift.get((beat, foot), [])
            if values:
                cells.append(f"{foot_name} {100 * sum(values) / len(values):+.1f}")
        print(f"  {name:5s} " + "  ".join(cells))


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
