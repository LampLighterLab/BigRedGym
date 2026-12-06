"""Measure tempo switches, random-phase pushes and ramp-downs in simulation."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import torch

from scripts.evaluate_go2rhythm import (
    CENTER,
    CRITERIA,
    RAMP_S,
    STAND_S,
    bottom_async_v2,
    build_evaluation,
    set_b0_gait,
    simulate,
    trial_conditions,
)
from scripts.go2rhythm.run_proposal import DEFAULT_ARMS, DEFAULT_DIR

SWITCH_S = 10.0
BASE_HZ = 1.0


class Scenario:
    def __init__(self, kind, amp, replicas, seed, dt, announced=False):
        self.kind, self.amp = kind, amp
        self.announced = announced
        self.new_hz = {"up": 1.2, "down": 0.8}.get(kind, BASE_HZ)
        self.dt = dt
        rng = np.random.default_rng(seed)
        if kind == "push":
            self.event_steps = np.rint(rng.uniform(8, 9, replicas) / dt).astype(int)
            direction = rng.uniform(0, math.tau, replicas)
            self.delta_xy = 0.25 * np.column_stack(
                (np.cos(direction), np.sin(direction))
            )
        else:
            self.event_steps = np.full(replicas, round(SWITCH_S / dt))
            self.delta_xy = np.zeros((replicas, 2))

    def reference(self, t, advance=0):
        lookup = t + advance
        switched = lookup >= SWITCH_S and (
            self.kind == "stop" or self.announced or t >= SWITCH_S
        )
        hz = self.new_hz if switched else BASE_HZ
        elapsed = max(lookup - STAND_S, 0.0)
        post = max(lookup - SWITCH_S, 0.0) if switched else 0.0
        phase = math.tau * (BASE_HZ * elapsed + (hz - BASE_HZ) * post)
        scale = min(elapsed / RAMP_S, 1.0)
        if self.kind == "stop":
            scale *= 1 - min(post / RAMP_S, 1.0)
        return phase, hz, self.amp * scale

    def apply_push(self, env, step):
        if self.kind != "push":
            return
        selected = self.event_steps == step
        if selected.any():
            mask = torch.as_tensor(selected)
            env.root_states[mask, 7:9] += torch.as_tensor(
                self.delta_xy[selected], dtype=torch.float
            )
            env._backend.reset_state(mask)

    def beats(self, end):
        if self.kind == "stop":
            end = min(end, SWITCH_S + RAMP_S)
        ticks = np.arange(STAND_S, end + 1e-9, 1 / BASE_HZ)
        if self.kind in {"push", "stop"}:
            return ticks
        return np.concatenate(
            (ticks[ticks < SWITCH_S], np.arange(SWITCH_S, end + 1e-9, 1 / self.new_hz))
        )


def score(trace, situation, i):
    t = (np.arange(len(trace["h"])) + 1) * situation.dt
    event = situation.event_steps[i] * situation.dt
    f = situation.new_hz
    beats = situation.beats(t[-1])
    beats = beats[(beats > event + 1e-9) & (beats + 0.5 / f <= t[-1])]
    if situation.kind == "stop":
        beats = np.array([])
    post = t >= event
    # Full measured context for each post-event beat, including the first one.
    errors = []
    for beat in beats:
        error = bottom_async_v2(t, trace["h"][:, i], f, [beat], situation.dt)
        errors.append(float(1e3 * error[0]) if len(error) else None)
    tol = CRITERIA["abs_mean_async_ms"]
    locked = [e is not None and abs(e) <= tol for e in errors]
    first = next(
        (j for j in range(len(beats) - 1) if locked[j] and locked[j + 1]), None
    )
    cycles = float((beats[first] - event) * f) if first is not None else None
    margin = float(trace["margin"][post, i].min())
    speed = float(trace["speed"][post, i].max())
    torque = float(trace["torque"][post, i].max())
    tilt = float(trace["tilt"][post, i].max())
    min_fz = float(trace["fz"][post, i].min())
    survived = bool(not trace["term"][:, i].any())
    safety = (
        survived
        and tilt <= CRITERIA["max_tilt_deg"]
        and margin >= CRITERIA["min_joint_margin_rad"]
        and speed <= CRITERIA["peak_speed_over_limit"]
        and torque <= CRITERIA["peak_torque_over_limit"]
        and min_fz >= CRITERIA["min_foot_force_over_weight"]
    )
    settle_error = None
    if situation.kind == "stop":
        settle_error = float(np.max(np.abs(trace["h"][t >= t[-1] - 1.0, i] - CENTER)))
    return {
        "replica": i,
        "event_s": event,
        "push_delta_xy_m_s": situation.delta_xy[i].tolist(),
        "post_event_beats_s": beats.tolist(),
        "bottom_errors_ms": errors,
        "relock_cycles": cycles,
        "relock_within_two": cycles is not None and cycles <= 2.0 + 1e-9,
        "final_second_peak_height_error_m": settle_error,
        "settled_within_2cm": settle_error <= 0.02
        if settle_error is not None
        else None,
        "survived": survived,
        "safety_pass": safety,
        "max_tilt_deg": tilt,
        "min_joint_margin_rad": margin,
        "peak_speed_over_limit": speed,
        "peak_torque_over_limit": torque,
        "min_foot_force_over_weight": min_fz,
        "fraction_post_event_all_feet_loaded": float(
            (trace["feet"][post, i] == 4).mean()
        ),
        "peak_loaded_foot_speed_m_s": float(trace["slip"][post, i].max()),
        "rms_joint_target_rate_rad_s": float(
            np.sqrt(trace["target_rate_sq"][post, i].mean())
        ),
    }


def run(arm, spec, args):
    meta = (
        dict(
            controller="ppo",
            checkpoint=-1,
            advance_s=0.0,
            seconds=16.0,
            seed=args.seed,
            dr=args.dr,
        )
        | spec
    )
    opts = SimpleNamespace(**meta)
    env, runner, ckpt, _ = build_evaluation(opts, args.replicas)
    try:
        conditions = trial_conditions(env)
        if opts.task == "go2height":
            phases = np.random.default_rng(args.seed + 1).uniform(
                0, math.tau, args.replicas
            )
            set_b0_gait(env, phases)
            conditions["b0_gait_phase_rad"] = phases.tolist()
        situation = Scenario(
            args.event, args.amp, args.replicas, args.seed, env.dt, args.announced
        )
        trace, dt = simulate(
            env,
            runner,
            None,
            None,
            opts.seconds,
            opts.advance_s,
            scenario=situation,
            record_pose=args.record_pose,
        )
    finally:
        env._backend.close()
    report = {
        "arm": arm,
        "task": opts.task,
        "load_run": opts.load_run,
        "arguments": meta,
        "scenario": args.event,
        "announced": args.announced,
        "amp_m": args.amp,
        "center_m": CENTER,
        "dt": dt,
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "checkpoint_sha256": sha256(ckpt.read_bytes()).hexdigest() if ckpt else None,
        "trial_conditions": conditions,
        "beats_s": situation.beats((len(trace["h"]) - 0.5) * dt).tolist(),
        "results": [score(trace, situation, i) for i in range(args.replicas)],
    }
    suffix = "_preview" if args.announced else ""
    mode = "dr" if args.dr else "nominal"
    stem = (
        f"{arm}_{args.event}{suffix}_{mode}_a{args.amp:.02f}"
        f"_s{args.seed}_n{args.replicas}"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / stem
    path.with_name(stem + ".json").write_text(json.dumps(report, indent=2) + "\n")
    if args.record_pose:
        path = path.with_name(stem + ".npz")
        with path.open("wb") as archive:
            np.savez_compressed(archive, metadata=json.dumps(report), **trace)
    print(stem, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event", choices=("up", "down", "push", "stop"))
    parser.add_argument(
        "--announced",
        action="store_true",
        help="advanced height commands can use the upcoming switch before it occurs",
    )
    parser.add_argument("--only", nargs="+", default=list(DEFAULT_ARMS))
    parser.add_argument("--arms", type=Path)
    parser.add_argument("--amp", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=7300)
    parser.add_argument("--replicas", type=int, default=4)
    parser.add_argument("--dr", action="store_true")
    parser.add_argument("--record-pose", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_DIR / "events")
    args = parser.parse_args()
    if args.announced and args.event not in {"up", "down"}:
        parser.error("announcement applies only to tempo changes")
    arms = (
        json.loads(args.arms.read_text(encoding="utf-8")) if args.arms else DEFAULT_ARMS
    )
    for arm in args.only:
        run(arm, arms[arm], args)


if __name__ == "__main__":
    main()
