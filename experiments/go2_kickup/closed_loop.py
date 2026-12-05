"""Kick-up into the handstand on the simulated Go2, through the course deploy.

What runs is exactly what the robot runs: the exported bundle (policy.pt,
deploy_meta.json) loaded with go2_deploy.policy_bundle.load_bundle, inside
the course's MainController._control_loop with the go2stand CustomConfig
(experiments/go2_kickup/deploy_sim.py). The robot starts standing under
"Unitree's stand"; the script presses A at t = 0 and B at --b_time, then
lets the policy hold.

    # a bundle you exported with scripts/export_go2_policy.py
    python -m experiments.go2_kickup.closed_loop --bundle logs/policies/go2stand_v1

    # checkpoints of a training run (each is exported the same way first)
    python -m experiments.go2_kickup.closed_loop --load_run <run> \
        --checkpoints 6000 12000

    # the kick-up alone, before training: an untrained network that hands
    # over inside --policy_stage
    python -m experiments.go2_kickup.closed_loop --untrained --policy_stage 8

    --draws N        also N random draws of the training's sim-to-real errors
    --video out.mp4  write a video of the nominal run (needs imageio-ffmpeg)

It reports when the kick started, when and in which curriculum stage the
policy took over, whether the robot stayed up, how long it spent in a loose
handstand (within 10 deg of the trained attitude, rear feet clear) and how
far the front feet wandered.
"""

import argparse
import math
import os
import tempfile

import numpy as np
import torch

from experiments.go2_kickup.deploy_sim import (
    DeployedGo2,
    Errors,
    export_checkpoint,
    export_untrained,
    load_policy,
)

UP_TOLERANCE = math.radians(10.0)


def run(
    policy, cfg, balance_s=10.0, b_time=2.6, errors=None, visual=False, on_substep=None
):
    """A -> crouch -> B -> kick-up -> balance. Returns a summary dict."""
    sim = DeployedGo2(policy, cfg, errors=errors, visual=visual, on_substep=on_substep)
    out = dict(kick_t=None, handover_t=None, handover_stage=None, fell_t=None)
    out.update(up_s=0.0, wander=0.0)
    sim.press_a()
    end, home, last = 20.0, None, None
    while sim.t < end:
        if b_time <= sim.t < b_time + 0.1:
            sim.press_b(True)
        elif sim.t >= b_time + 0.1:
            sim.press_b(False)
        sim.tick()
        phase = sim.phase
        if phase != last:
            if phase == "KICK":
                out["kick_t"] = sim.t
            elif phase == "BALANCE":
                out["handover_t"] = sim.t - out["kick_t"]
                out["handover_stage"] = sim.stage()
                end = sim.t + balance_s
                home = sim.front_mid()
            last = phase
        if phase == "BALANCE":
            if sim.handstand_error() < UP_TOLERANCE and sim.rear_clear():
                out["up_s"] += 1.0 / cfg.ctrl_freq
            out["wander"] = max(out["wander"], np.linalg.norm(sim.front_mid() - home))
        fallen = phase == "FALLEN" or (
            phase == "BALANCE" and sim.handstand_error() > 1.0
        )
        if fallen and out["fell_t"] is None:
            out["fell_t"] = sim.t - out["kick_t"] - out["handover_t"]
            end = min(end, sim.t + 1.0)  # keep going a moment so a video shows it
    out["sim"] = sim
    return out


def describe(r, balance_s):
    if r["kick_t"] is None:
        return "never kicked (B pressed, but the robot was not still?)"
    if r["handover_t"] is None:
        return f"kicked at {r['kick_t']:.2f} s, no hand-over"
    fell = "stayed up" if r["fell_t"] is None else f"FELL {r['fell_t']:.1f} s after it"
    return (
        f"kick at {r['kick_t']:.2f} s, hand-over {r['handover_t']:.2f} s later "
        f"in stage {r['handover_stage']}, {fell}; in a handstand "
        f"{r['up_s']:.1f} of {balance_s:.0f} s, front feet wandered "
        f"{100 * r['wander']:.1f} cm"
    )


def score(name, policy, cfg, balance_s, b_time, draws=0, seed=0):
    r = run(policy, cfg, balance_s, b_time)
    print(
        f"{name} (hands over inside stage {r['sim'].handover_stage}): "
        + describe(r, balance_s),
        flush=True,
    )
    rng = np.random.default_rng(seed)
    results = []
    for i in range(draws):
        r = run(policy, cfg, balance_s, b_time, errors=Errors.draw(rng))
        results.append(r)
        print(f"  draw {i:2d}: " + describe(r, balance_s), flush=True)
    if draws:
        held = sum(r["fell_t"] is None and r["handover_t"] is not None for r in results)
        ups = [r["up_s"] for r in results]
        stages = [
            99 if r["handover_stage"] is None else r["handover_stage"] for r in results
        ]
        print(
            f"  with sim-to-real errors: stayed up {held}/{draws}; in a handstand "
            f"median {np.median(ups):.1f} s, worst {min(ups):.1f} s; hand-over "
            f"stage median {np.median(stages):.0f}, worst {max(stages)}",
            flush=True,
        )


def video(name, policy, cfg, path, balance_s, b_time, fps=30, size=(720, 1280)):
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw

    frames, state = [], {"n": 0, "renderer": None, "every": None}
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation, cam.azimuth = 1.9, -12.0, 120.0

    def grab(sim):
        if state["renderer"] is None:
            vis = sim.model.vis.global_
            vis.offwidth, vis.offheight = (
                max(vis.offwidth, size[1]),
                max(vis.offheight, size[0]),
            )
            state["renderer"] = mujoco.Renderer(sim.model, size[0], size[1])
            state["every"] = round(1.0 / (fps * sim.model.opt.timestep))
        state["n"] += 1
        if state["n"] % state["every"]:
            return
        cam.lookat[:] = [sim.data.qpos[0], sim.data.qpos[1], 0.3]
        state["renderer"].update_scene(sim.data, cam)
        img = Image.fromarray(state["renderer"].render())
        label = f"{name}   t = {sim.t:5.2f} s after A   {sim.phase}"
        ImageDraw.Draw(img).text((20, 20), label, fill=(255, 255, 255))
        frames.append(np.asarray(img))

    r = run(policy, cfg, balance_s, b_time, visual=True, on_substep=grab)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    imageio.mimwrite(
        path, frames, fps=fps, codec="libx264", quality=8, macro_block_size=8
    )
    print(f"wrote {path}: {len(frames) / fps:.1f} s; " + describe(r, balance_s))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundle", help="an exported bundle directory")
    source.add_argument("--load_run", help="a run in logs/go2stand/")
    source.add_argument(
        "--untrained", action="store_true", help="the kick-up alone, no training"
    )
    parser.add_argument("--checkpoints", type=int, nargs="+", default=None)
    parser.add_argument("--policy_stage", type=int, default=8)
    parser.add_argument("--balance_s", type=float, default=10.0)
    parser.add_argument("--b_time", type=float, default=2.6, help="s after A")
    parser.add_argument("--draws", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--video", default=None, help="mp4 path, nominal run")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        policies = []
        if args.bundle:
            policies.append((args.bundle, args.bundle))
        elif args.untrained:
            export_untrained(tmp, args.policy_stage)
            policies.append((f"untrained, stage {args.policy_stage}", tmp))
        else:
            if not args.checkpoints:
                parser.error("--load_run needs --checkpoints")
            for ck in args.checkpoints:
                out = os.path.join(tmp, str(ck))
                export_checkpoint(args.load_run, ck, out)
                policies.append((f"{args.load_run} @ {ck}", out))
        for name, bundle in policies:
            policy, cfg = load_policy(bundle)
            if args.video:
                video(name, policy, cfg, args.video, args.balance_s, args.b_time)
                break
            score(name, policy, cfg, args.balance_s, args.b_time, args.draws, args.seed)


if __name__ == "__main__":
    main()
