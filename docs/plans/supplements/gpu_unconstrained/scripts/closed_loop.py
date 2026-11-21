"""Short closed-loop episodes in the real Q2 go2trot environment (MuJoCo Warp).

One evaluation environment, headless, fixed command, no pushes, no command
resampling.  For each seeded initial condition the same snapshot is restored
for the nominal-only episode and for the optimized episode, so both start from
an identical state.

Per step we record the residual condition at the decision state, the action
move, the torque-saturation fraction of the executed torques, the height, the
termination flag and the decision latency.  Episodes that terminate are kept
and reported, never dropped.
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
import uncon as U  # noqa: E402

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
    return U.X(
        qpos=jnp.asarray(bb._qpos_t[0].detach().contiguous()),
        qvel=jnp.asarray(bb._qvel_t[0].detach().contiguous()),
        phi=jnp.asarray(env.phase[0, 0].detach()),
        freq=jnp.asarray(env.phase_frequency[0, 0].detach()),
        u_prev=jnp.asarray((env.dof_pos_target[0] / SC_T).detach().contiguous()),
        cmd=jnp.asarray(env.commands[0].detach().contiguous()),
    )


def run_episode(env, runner, obs_names, ctl, steps, filtered, theta):
    # Every expression below used to be eager.  The objective's successor term
    # contains a full mjx.step, i.e. thousands of primitives, so eager dispatch
    # costs seconds per decision; the same work as one jitted call costs
    # milliseconds.  Jitting here only removes dispatch overhead: the numbers are
    # identical, and the *controller* latency is measured separately in
    # latency.py with its own boundary.
    obj = ctl.obj
    nom_f = jax.jit(lambda x: C.policy(ART, U.obs_of(x, ART)))
    h_f = jax.jit(lambda x: obj.h(U.obs_of(x, ART)))
    terms_f = jax.jit(lambda x, a: obj.terms(x, a))
    loss_f = jax.jit(lambda x, a: obj.loss(x, a, a))
    rows = []
    obs_parity = 0.0
    for _t in range(steps):
        with torch.no_grad():
            obs_t = env.get_states(obs_names)
            x = x_from_env(env)
            obs_jax = U.obs_of(x, ART)
            obs_parity = max(
                obs_parity,
                float(np.max(np.abs(np.asarray(obs_jax)
                                    - obs_t[0].detach().cpu().numpy()))),
            )
            a_nom = nom_f(x)
            h_now = float(h_f(x))
            lat = None
            if filtered:
                t0 = time.perf_counter()
                a_out, d = ctl.decide(x)
                a_out = jax.block_until_ready(a_out)
                lat = 1e3 * (time.perf_counter() - t0)
                a = a_out
                info = {
                    "action_change": float(d["action_change"]),
                    "a_off": [float(x) for x in d["a_off"]],
                    "b": float(d["b"]),
                    "c": float(d["c"]),
                    "h_next": float(d["h_next"]),
                    "loss": float(d["loss"]),
                    "loss0": float(d["losses"][0]) if d["losses"].size else 0.0,
                    "fallback": bool(d["fallback"]),
                    "sat_pred": float(d["sat_frac"]),
                }
            else:
                a = a_nom
                d_terms = terms_f(x, a_nom)
                info = {
                    "action_change": 0.0,
                    "b": float(d_terms["b"]),
                    "c": float(d_terms["c"]),
                    "h_next": float(d_terms["h_next"]),
                    "loss": float(loss_f(x, a_nom)),
                    "loss0": None,
                    "fallback": False,
                    "sat_pred": None,
                }
            act = torch.utils.dlpack.from_dlpack(a).float().reshape(1, 12)
            runner.set_actions(runner.actor_cfg["actions"], act)
            env.step()
            tau = env.torques[0].detach()
            lim = env.actuated_torque_limits
            sat = float(torch.mean((torch.abs(tau) >= lim * (1 - 1e-9)).float()))
            # task-level behaviour: base height (the critic's own reward variable)
            # and the commanded forward velocity tracked by the backend state
            height = float((env._backend._qpos_t[0, 2]).item())
            vx = float((env._backend._qvel_t[0, 0]).item())
            # terminal handling: the artifact's own Q at the terminal state, not
            # a value invented by the controller
            h_term = None
            if bool(env.terminated[0]):
                x_term = x_from_env(env)
                o_term = U.obs_of(x_term, ART)
                h_term = float(
                    C.q_value(ART, o_term, C.policy(ART, o_term)) - theta
                )
            rows.append(
                {
                    "t": _t,
                    "h": h_now,
                    "height": height,
                    "vx": vx,
                    "in_band": bool(abs(height - 0.32) <= 0.05),
                    "action_max": float(torch.max(torch.abs(tau))),
                    "a_max": float(torch.max(torch.abs(act))),
                    "sat": sat,
                    "terminated": bool(env.terminated[0]),
                    "h_terminal": h_term,
                    "latency_ms": lat,
                    **info,
                }
            )
        if bool(env.terminated[0]):
            break
    return rows, obs_parity


def episode_summary(rows):
    hs = [r["h"] for r in rows]
    exits = sum(
        1 for i in range(1, len(hs)) if hs[i - 1] >= 0.0 and hs[i] < 0.0
    )
    return {
        "steps": len(rows),
        "terminated": rows[-1]["terminated"],
        "height_min": min(r["height"] for r in rows),
        "height_mean": float(np.mean([r["height"] for r in rows])),
        "h_start": hs[0],
        "h_end": hs[-1],
        "h_mean": float(np.mean(hs)),
        "h_min": float(np.min(hs)),
        "set_exits": exits,
        "in_band_frac": float(np.mean([r["in_band"] for r in rows])),
        "vx_mean": float(np.mean([r["vx"] for r in rows])),
        "vx_first10": float(np.mean([r["vx"] for r in rows[:10]])),
        "vx_last10": float(np.mean([r["vx"] for r in rows[-10:]])),
        "c_ok_frac": float(np.mean([r["c"] >= 0.0 for r in rows])),
        "b_ok_frac": float(np.mean([r["b"] >= 0.0 for r in rows])),
        "c_pred_ok_frac": float(np.mean([r["h_next"] >= 0.0 for r in rows])),
        "intervened_frac": float(np.mean([r["action_change"] > 1e-6 for r in rows])),
        "action_change_mean": float(np.mean([r["action_change"] for r in rows])),
        "action_change_max": float(np.max([r["action_change"] for r in rows])),
        "a_max": float(np.max([r["a_max"] for r in rows])),
        "sat_mean": float(np.mean([r["sat"] for r in rows])),
        "sat_max": float(np.max([r["sat"] for r in rows])),
        "fallbacks": int(sum(r["fallback"] for r in rows)),
        "latency_p50": (
            float(np.percentile([r["latency_ms"] for r in rows
                                 if r["latency_ms"] is not None], 50))
            if rows[0]["latency_ms"] is not None
            else None
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="adam")
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--m", type=float, default=10.0)
    ap.add_argument("--m-b", type=float, default=None)
    ap.add_argument("--m-c", type=float, default=None)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--theta", type=float, default=None)
    ap.add_argument("--theta-q", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seeds", type=str, default="0,1,2")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    global SC_T, ART
    ART = C.load_weights("artifacts", "artifacts/q/manifest.json")
    SC_T = torch.as_tensor(
        np.asarray(ART["scale"]["dof_pos_target"]), device="cuda:0"
    )
    ref = np.load("artifacts/torch_ref.npz")
    theta = (
        float(args.theta)
        if args.theta is not None
        else float(np.quantile(ref["q_value"], args.theta_q))
    )
    m_b = args.m if args.m_b is None else args.m_b
    m_c = args.m if args.m_c is None else args.m_c
    cfg = {"theta": theta, "beta": args.beta, "m_b": m_b, "m_c": m_c,
           "tau": args.tau}
    ctl = U.build(
        MODEL, ART, cfg, kind=args.kind, lr=args.lr, updates=args.k, diagnostics="final"
    )
    out = {
        "args": vars(args),
        "theta": theta,
        "settings": cfg | {"kind": args.kind, "lr": args.lr, "k": args.k},
        "episodes": {},
    }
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
                {k: (v.clone() if torch.is_tensor(v) else v)
                 for k, v in snap.items()}
            )
            rows, obs_parity = run_episode(
                env, runner, obs_names, ctl, args.steps, filtered, theta
            )
            key = f"seed{seed}_{'filtered' if filtered else 'nominal'}"
            out["episodes"][key] = episode_summary(rows) | {
                "obs_parity_max_abs": obs_parity,
                "rows": rows,
            }
            print(key, json.dumps(
                {k: v for k, v in out["episodes"][key].items() if k != "rows"}
            ), flush=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
