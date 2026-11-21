"""Short closed-loop episodes in the real Q2 go2trot environment (MuJoCo Warp).

One evaluation environment, headless, fixed command, no pushes, no command
resampling.  For each seeded initial condition the same snapshot is restored
for the nominal-only episode and the filtered episode, so the two trajectories
start from an identical state.

The JAX controller sees the environment's own qpos/qvel (device-to-device
conversion from the Warp-backed torch mirrors), its phase/frequency, the
previous internal target and the command.  A live observation-parity gate
compares the JAX-built 48-D observation against Q2's own ``get_states``.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath("BigRedGym"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import gym.envs  # noqa: E402,F401
from gym.utils.helpers import set_seed  # noqa: E402
from gym.utils.task_registry import task_registry  # noqa: E402

import q2cbf as C  # noqa: E402
import single_qp as S  # noqa: E402

ART = C.load_weights("artifacts", "artifacts/q/manifest.json")
MODEL = "artifacts/model_env0_diag_nocylbox.mjb"
CKPT = "artifacts/model_600.pt"


def build_env(seed):
    env_cfg, train_cfg = task_registry.get_cfgs("go2trot")
    env_cfg.env.num_envs = 1
    env_cfg.env.episode_length_s = 100
    env_cfg.commands.resampling_time = 9999
    env_cfg.push_robots.toggle = False
    env_cfg.seed = seed
    train_cfg.seed = seed
    train_cfg.runner.device = "cuda:0"
    train_cfg.logging.enable_local_saving = False
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    task_registry.set_log_dir_name(train_cfg)
    set_seed(env_cfg.seed)
    env = task_registry.make_env(
        "go2trot", env_cfg, device="cuda:0", headless=True, backend="mujoco"
    )
    runner = task_registry.make_alg_runner(env, train_cfg)
    runner.load(CKPT)
    runner.switch_to_eval()
    return env, runner, list(runner.actor_cfg["obs"])


SC_T = None


def x_from_env(env):
    bb = env._backend
    qpos = jnp.asarray(bb._qpos_t[0].detach().contiguous())
    qvel = jnp.asarray(bb._qvel_t[0].detach().contiguous())
    sc = SC_T
    return S.X(
        qpos=qpos,
        qvel=qvel,
        phi=jnp.asarray(env.phase[0, 0].detach()),
        freq=jnp.asarray(env.phase_frequency[0, 0].detach()),
        u_prev=jnp.asarray((env.dof_pos_target[0] / sc).detach().contiguous()),
        cmd=jnp.asarray(env.commands[0].detach().contiguous()),
    )


def run_episode(env, runner, obs_names, ctl, steps, filtered, c_thresh, record_latency):
    rows = []
    obs_parity = 0.0
    for t in range(steps):
        with torch.no_grad():
            obs_t = env.get_states(obs_names)
            x = x_from_env(env)
            obs_jax = S.obs_of(x, ART)
            obs_parity = max(
                obs_parity,
                float(
                    np.max(
                        np.abs(np.asarray(obs_jax) - obs_t[0].detach().cpu().numpy())
                    )
                ),
            )
            lat = None
            if filtered:
                t0 = time.perf_counter()
                a_out, diag = ctl.decide_x(x)
                a_out = jax.block_until_ready(a_out)
                lat = 1e3 * (time.perf_counter() - t0)
                a = a_out
                h_val = float(diag["h"])
                info = {
                    "accepted": bool(diag["accepted"]),
                    "converged": int(diag["converged"]),
                    "lin_res": float(diag["lin_res"]),
                    "action_change": float(diag["action_change"]),
                    "row_norm": float(diag["row_norm"]),
                    "rate0": float(diag["rate0"]),
                }
            else:
                a = C.policy(ART, obs_jax)
                h_val = float(ctl.barrier.h(x))
                info = {"accepted": True, "action_change": 0.0}
            # hand the device-resident action to Torch through DLPack (no H2D)
            act = torch.utils.dlpack.from_dlpack(a).float().reshape(1, 12)
            runner.set_actions(runner.actor_cfg["actions"], act)
            env.step()
            rows.append(
                {
                    "t": t,
                    "h": h_val,
                    "q": h_val + c_thresh,
                    "lateral_height": float(env.root_states[0, 2]),
                    "action_max": float(torch.max(torch.abs(act))),
                    "terminated": bool(env.terminated[0]),
                    "latency_ms": lat,
                    **info,
                }
            )
        if bool(env.terminated[0]):
            break
    return rows, obs_parity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=float, default=0.002)
    ap.add_argument("--kappa", type=float, default=10.0)
    ap.add_argument("--c-quantile", type=float, default=0.5)
    ap.add_argument("--trust", type=float, default=None)
    ap.add_argument("--lo", type=float, default=-2.0)
    ap.add_argument("--hi", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seeds", type=str, default="0,1,2")
    ap.add_argument("--measure-latency", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    global SC_T
    SC_T = torch.as_tensor(np.asarray(ART["scale"]["dof_pos_target"]), device="cuda:0")
    ref = np.load("artifacts/torch_ref.npz")
    c = float(np.quantile(ref["q_value"], args.c_quantile))
    qp = S.QPSettings(
        W=jnp.eye(12, dtype=jnp.float64),
        lo=jnp.asarray(args.lo, jnp.float64),
        hi=jnp.asarray(args.hi, jnp.float64),
        trust=args.trust,
    )
    ctl = S.SingleQPController.build(MODEL, ART, args.delta, c, args.kappa, qp)

    out = {"args": vars(args), "c": c, "episodes": {}}
    for seed in [int(s) for s in args.seeds.split(",")]:
        env, runner, obs_names = build_env(seed)
        env.commands[:, 0] = 1.0
        env.commands[:, 1:] = 0.0
        env._refresh_base_observations(
            torch.ones(1, dtype=torch.bool, device=env.device)
        )
        snap = env.capture_state()
        for filtered in (False, True):
            env.restore_state(
                {k: (v.clone() if torch.is_tensor(v) else v) for k, v in snap.items()}
            )
            rows, obs_parity = run_episode(
                env,
                runner,
                obs_names,
                ctl,
                args.steps,
                filtered,
                c,
                args.measure_latency,
            )
            key = f"seed{seed}_{'filtered' if filtered else 'nominal'}"
            lat = [r["latency_ms"] for r in rows if r["latency_ms"] is not None]
            out["episodes"][key] = {
                "steps": len(rows),
                "obs_parity_max_abs": obs_parity,
                "terminated": rows[-1]["terminated"],
                "height_min": min(r["lateral_height"] for r in rows),
                "height_mean": float(np.mean([r["lateral_height"] for r in rows])),
                "h_start": rows[0]["h"],
                "h_end": rows[-1]["h"],
                "q_mean": float(np.mean([r["q"] for r in rows])),
                "q_min": float(np.min([r["q"] for r in rows])),
                "intervened_frac": float(
                    np.mean([r["action_change"] > 1e-6 for r in rows])
                ),
                "action_change_mean": float(
                    np.mean([r["action_change"] for r in rows])
                ),
                "action_change_max": float(np.max([r["action_change"] for r in rows])),
                "accepted_frac": float(np.mean([r["accepted"] for r in rows])),
                "latency_p50": float(np.percentile(lat, 50)) if lat else None,
                "rows": rows,
            }
            print(
                key,
                {k: v for k, v in out["episodes"][key].items() if k != "rows"},
                flush=True,
            )
    json.dump(out, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
