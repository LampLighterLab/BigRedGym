"""Score go2stand checkpoints against the strict handstand gate.

The graded measure, checked on EVERY physics step, deterministically (no
exploration noise) -- training logs are not a substitute: earlier policies
passed training metrics while scoring 0 here. Thresholds follow
handstand_replay.strict_balance (the 67/100 evaluator): rear feet > 0.10 m
clear and < 2% load, both front feet > 5% load, orientation < 10 deg from the
handstand pose, base height and COM height within 6 cm of 0.57 / 0.56, COM
speed < 0.25 m/s, body rate < 0.5 rad/s, COM within 4 cm of the front-foot
segment, front-foot slip < 5 cm/s, front force < 4 x weight, no contact but
feet, joints within speed and range. Success: 5 s unbroken.

--stepping scores a policy that balances by stepping in place: a front foot
may lift and slide, as long as at least one front foot carries the robot;
everything else is unchanged. It also reports how far the front feet wander
from where they started, which is what separates stepping in place from
walking off.

Usage (one or more runs; the reproducibility check is that EVERY seed passes):

    python scripts/go2stand_strict_gate.py --runs <run> [<run> ...] \\
        [--checkpoint -1] [--num_envs 32] [--seconds 10] [--stage 0] [--no_s2r]

A run trained before a config change that alters the actor (e.g. foot_slip
leaving it at the commit after 528aca8) loads only from a checkout of the
commit it was trained on.
"""

import argparse
import collections
import math
import os
import sys

import mujoco
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from play import get_play_args, setup  # noqa: E402

from gym.envs.go2.go2stand_config import Go2StandCfg  # noqa: E402


def score(run, checkpoint, stage, n, seconds, stepping=False):
    args = get_play_args(
        ["--task", "go2stand", "--headless", "--num_envs", str(n), "--seed", "1",
         "--load_run", run, "--checkpoint", str(checkpoint),
         "--curriculum_stage", str(stage), "--no-keyboard"]
    )  # fmt: skip
    with torch.no_grad():
        env, runner = setup(args)
    b = env._backend
    datas = b._datas
    models = b._models or [b._mjm] * n
    m0 = models[0]
    physics_dt = float(m0.opt.timestep)
    bid = {m0.body(i).name: i for i in range(m0.nbody)}
    feet = [bid[f"{leg}_foot"] for leg in ("FL", "FR", "RL", "RR")]
    foot_geom = [
        [g for g in range(m0.ngeom)
         if m0.geom_bodyid[g] == f and m0.geom_contype[g] | m0.geom_conaffinity[g]][0]
        for f in feet
    ]  # fmt: skip
    joints = [m0.joint(j) for j in range(1, m0.njnt)]
    qadr = np.array([j.qposadr[0] for j in joints])
    vadr = np.array([j.dofadr[0] for j in joints])
    rng = np.array([m0.jnt_range[j.id] for j in joints])
    speed = env.dof_vel_limits.cpu().numpy()
    p = env.cfg.reward_settings.handstand_pitch
    R_target = np.array(
        [[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]]
    )
    fails = collections.Counter()
    hold, best, inside = np.zeros(n), np.zeros(n), np.zeros(n)
    safe = np.ones(n, bool)
    home = [None] * n  # front-foot midpoint (x, y) at the first sample
    wander = np.zeros(n)
    samples = [0]

    def check(i):
        m, d = models[i], datas[i]
        W = 9.81 * m.body_mass.sum()
        loads = np.zeros(4)
        illegal = False
        w6 = np.zeros(6)
        for c in range(d.ncon):
            con = d.contact[c]
            if con.dist > 0:
                continue
            b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
            if b1 == b2 == 0:
                continue
            other = b2 if b1 == 0 else (b1 if b2 == 0 else None)
            if other is None or other not in feet:
                illegal = True
                continue
            mujoco.mj_contactForce(m, d, c, w6)
            loads[feet.index(other)] += abs(con.frame.reshape(3, 3)[:, 2] @ w6[:3])
        q, v = d.qpos[qadr], d.qvel[vadr]
        safe[i] &= (
            (not illegal)
            and (np.abs(v) / speed <= 1.001).all()
            and (q >= rng[:, 0] - 1e-3).all()
            and (q <= rng[:, 1] + 1e-3).all()
        )
        mujoco.mj_subtreeVel(m, d)
        fpos = d.geom_xpos[foot_geom]
        com = d.subtree_com[1]
        seg = fpos[1, :2] - fpos[0, :2]
        u = np.clip((com[:2] - fpos[0, :2]) @ seg / max(seg @ seg, 1e-10), 0, 1)
        jac = np.zeros((3, m.nv))
        slip = 0.0
        for g in foot_geom[:2]:
            mujoco.mj_jacGeom(m, d, jac, None, g)
            slip = max(slip, np.linalg.norm((jac @ d.qvel)[:2]))
        mid = fpos[:2, :2].mean(axis=0)
        if home[i] is None:
            home[i] = mid.copy()
        wander[i] = max(wander[i], np.linalg.norm(mid - home[i]))
        R = d.xmat[1].reshape(3, 3)
        rotation = math.acos(np.clip((np.trace(R_target.T @ R) - 1) / 2, -1, 1))
        conds = dict(
            safe=safe[i],
            rear_clearance=fpos[2:, 2].min() - 0.022 > 0.10,
            rear_loads=(loads[2:] / W < 0.02).all(),
            front_support=(loads[:2] > 0.05 * W).all(),
            orientation=rotation < math.radians(10),
            base_height=abs(d.qpos[2] - 0.57) < 0.06,
            com_height=abs(com[2] - 0.56) < 0.06,
            com_speed=np.linalg.norm(d.subtree_linvel[1]) < 0.25,
            angular_speed=np.linalg.norm(d.qvel[3:6]) < 0.5,
            support=np.linalg.norm(com[:2] - fpos[0, :2] - u * seg) < 0.04,
            slip=slip < 0.05,
            force_ratio=loads[:2].sum() / W < 4.0,
        )
        if stepping:
            conds["front_support"] = (loads[:2] > 0.05 * W).any()
            del conds["slip"]
        for k, ok in conds.items():
            if not ok and safe[i]:
                fails[k] += 1
        return all(conds.values())

    original = env._post_physics_step

    def post():
        original()
        samples[0] += 1
        for i in range(n):
            ok = check(i)
            hold[i] = hold[i] + physics_dt if ok else 0.0
            best[i] = max(best[i], hold[i])
            inside[i] += ok

    env._post_physics_step = post
    actions = runner.actor_cfg["actions"]
    with torch.no_grad():
        for _ in range(int(seconds / env.dt)):
            runner.set_actions(
                actions,
                runner.get_inference_actions(),
                runner.actor_cfg["disable_actions"],
            )
            env.step()
    total = samples[0] * n
    passed = int((best >= 5).sum())
    print(
        f"{run} @ {checkpoint}, stage {stage}: 5 s unbroken {passed}/{n}, "
        f"longest unbroken median {np.median(best):.2f} s (min {best.min():.2f}), "
        f"in gate {inside.sum() / total:.1%}, stayed safe {int(safe.sum())}/{n}"
        + (" [stepping allowed]" if stepping else "")
    )
    print(
        f"  front feet wandered: median {100 * np.median(wander):.1f} cm, "
        f"max {100 * wander.max():.1f} cm"
    )
    print(
        "  failing (share of samples):",
        {k: f"{v / total:.1%}" for k, v in fails.most_common(6)},
    )
    return passed, n


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", nargs="+", required=True, help="logs/go2stand runs")
    parser.add_argument("--checkpoint", type=int, default=-1)
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--stage", type=int, default=0)
    parser.add_argument(
        "--no_s2r",
        action="store_true",
        help="Disable the sim-to-real errors (nominal robot). Default: on, "
        "since the real robot has them.",
    )
    parser.add_argument(
        "--stepping",
        action="store_true",
        help="Allow balancing by stepping in place: a front foot may lift and "
        "slide while the other carries the robot.",
    )
    args = parser.parse_args()
    Go2StandCfg.sim2real.enabled = not args.no_s2r
    results = [
        score(run, args.checkpoint, args.stage, args.num_envs, args.seconds,
              args.stepping)
        for run in args.runs
    ]  # fmt: skip
    if len(results) > 1:
        worst = min(p / n for p, n in results)
        print(f"worst run: {worst:.0%} of robots held 5 s unbroken")


if __name__ == "__main__":
    main()
