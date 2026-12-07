"""Record the states the kick-up hands the network, for training to start from.

The curriculum (gym/envs/go2/go2stand_curriculum.py) varies only the trunk's
lean and lean rate, with the legs in the handstand pose and the targets at
rest. A real hand-over is nothing like that: the rear thighs are still
swinging up at ~5 rad/s, the rear calves sit 0.5 rad off the pose and the
deploy's moving average still holds the kick's targets. The first policy that
reached stage 8 at 100 Hz stayed up 9.3 s from the nominal hand-over and in
only 3 of 10 sim-to-real draws, and handing over later made it worse.

So this drives the exact kick-up the robot runs -- the exported policy inside
the course's MainController._control_loop (deploy_sim.DeployedGo2) -- through
the training's sim-to-real errors, and records every control tick from
lift-off until the kick-up would hand over on its own (handover_stage -1, so
only the "worse" and grace rules end the kick). Each state is stored with the
curriculum stage it belongs to; training (Go2Stand.reset_to_curriculum) then
starts a share of its episodes from them. The network plays no part before the
hand-over, so an untrained one records the same states.

    python -m experiments.go2_kickup.handover_states            # 40 draws

Writes gym/envs/go2/go2stand_handover_states.json. Rerun it whenever the
kick-up (go2stand_kickup.py, its plan or cfg.kickup) changes.
"""

import argparse
import json
import math
import os
import tempfile

import numpy as np
import torch

from experiments.go2_kickup.deploy_sim import (
    DeployedGo2,
    Errors,
    export_untrained,
    load_policy,
)

OUT = os.path.join(
    os.path.dirname(__file__), "..", "..", "gym", "envs", "go2",
    "go2stand_handover_states.json",
)  # fmt: skip


def _quat_rotate(q_wxyz, v):
    w, x, y, z = q_wxyz
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    return R @ v


def snapshot(sim):
    """One state in the training's layout: base position relative to the
    front-foot midpoint (x, y) and absolute height, quaternion scalar-LAST,
    linear and angular velocity in the WORLD frame (MuJoCo's free joint keeps
    angular velocity in the body frame), then joint positions, joint
    velocities and the moving average's current target offset, all in the
    canonical FL, FR, RL, RR order."""
    d = sim.data
    mid = sim.front_mid()
    quat = d.qpos[3:7]
    root = [
        d.qpos[0] - mid[0],
        d.qpos[1] - mid[1],
        d.qpos[2],
        quat[1],
        quat[2],
        quat[3],
        quat[0],
        *d.qvel[0:3],
        *_quat_rotate(quat, d.qvel[3:6]),
    ]
    q = d.qpos[sim.J.qpos]
    dq = d.qvel[sim.J.dof]
    target = sim.mc.last_action[0].numpy()
    return [float(v) for v in (*root, *q, *dq, *target)]


def record(policy, cfg, errors, every, max_stage, b_time=2.6):
    sim = DeployedGo2(policy, cfg, errors=errors)
    kick = policy.kickup
    sim.press_a()
    states, stages, tick = [], [], 0
    with torch.no_grad():
        while sim.t < b_time + 6.0:
            sim.press_b(b_time <= sim.t < b_time + 0.1)
            sim.tick()
            phase = sim.phase
            if phase in ("BALANCE", "FALLEN"):
                break
            if phase != "KICK":
                continue
            if sim.t - float(kick.kick_t0) < kick.liftoff:
                continue
            tick += 1
            needed = sim.stage()
            if tick % every == 0 and needed <= max_stage:
                states.append(snapshot(sim))
                stages.append(needed)
    return states, stages


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draws", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--every", type=int, default=2, help="keep every Nth tick")
    parser.add_argument("--max_stage", type=int, default=12)
    parser.add_argument("--out", default=os.path.normpath(OUT))
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        export_untrained(tmp, policy_stage=-1)
        policy, cfg = load_policy(tmp)
        rng = np.random.default_rng(args.seed)
        states, stages = [], []
        for i in range(args.draws + 1):
            errors = None if i == 0 else Errors.draw(rng)
            s, n = record(policy, cfg, errors, args.every, args.max_stage)
            states += s
            stages += n
            print(f"run {i:2d}: {len(s)} states, stages {min(n, default='-')}"
                  f"-{max(n, default='-')}", flush=True)  # fmt: skip

    data = {
        "doc": (
            "Kick-up states after lift-off, recorded through the course "
            "deploy by experiments/go2_kickup/handover_states.py. Each state: "
            "base x, y relative to the front-foot midpoint, base z, "
            "quaternion (x, y, z, w), linear and angular velocity (world), "
            "12 joint positions, 12 joint velocities, 12 filtered target "
            "offsets (canonical FL, FR, RL, RR order); 'stage' is the "
            "curriculum stage each belongs to."
        ),
        "stage": stages,
        "state": [[round(v, 5) for v in s] for s in states],
    }
    with open(args.out, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    counts = np.bincount(stages)
    print(f"wrote {len(states)} states to {args.out}; per stage {counts.tolist()}")
    assert all(math.isfinite(v) for s in states for v in s)


if __name__ == "__main__":
    main()
