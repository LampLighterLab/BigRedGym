"""Cross-check the successor prediction against MuJoCo CPU (reference engine).

The objective differentiates one full control interval of the diagnostic MJX
model.  This script asks the independent MuJoCo CPU engine what that same full
interval actually does, for the nominal action and for the optimized action:

  * one-step parity of qpos/qvel,
  * the successor residual (b, c) recomputed from the CPU successor,
  * the difference between the controller's predicted residual and the CPU one.

Nothing here is an evaluation of the policy; it is a check that "predicted"
means the same thing as "actual" for one control interval.
"""

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

import mujoco

import q2cbf as C
import states as ST
import uncon as U

MODEL = "artifacts/model_env0_diag_nocylbox.mjb"
DT = C.CTRL_DT


class CpuEngine:
    def __init__(self, path, timestep=DT):
        self.m = mujoco.MjModel.from_binary_path(path)
        self.m.opt.timestep = timestep
        self.d = mujoco.MjData(self.m)

    def step(self, qpos, qvel, tau):
        d, m = self.d, self.m
        d.qpos[:] = qpos
        d.qvel[:] = qvel
        d.qacc[:] = 0.0
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[6:] = tau
        mujoco.mj_step(m, d)
        return np.array(d.qpos), np.array(d.qvel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="adam")
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--m", type=float, default=10.0)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--theta", type=float, default=None)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n-states", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    art = C.load_weights("artifacts", "artifacts/q/manifest.json")
    theta = (
        float(args.theta)
        if args.theta is not None
        else float(np.quantile(ST.REF["q_value"], 0.5))
    )
    cfg = {"theta": theta, "beta": args.beta, "m": args.m, "tau": args.tau}
    ctl = U.build(
        MODEL, art, cfg, kind=args.kind, lr=args.lr, updates=args.k, diagnostics="full"
    )
    obj = ctl.obj
    art_np = {
        k: np.asarray(v) if isinstance(v, jnp.ndarray) else v for k, v in art.items()
    }
    cpu = CpuEngine(MODEL)

    states, cat = ST.bank(art)
    names = [f"t{t}" for t in range(0, 100, max(1, 100 // args.n_states))][
        : args.n_states
    ] + ["stand", "satfull", "flight"]
    rows = {}
    for n in names:
        x = states[n]
        a_out, d = ctl.decide(x)
        a_out = np.asarray(a_out, np.float32).astype(np.float64)
        a0 = np.asarray(C.policy(art, U.obs_of(x, art)), np.float32).astype(np.float64)

        # --- predicted (diagnostic MJX model) -----------------------------
        pred = obj.terms(x, a_out)
        pred = {k: float(v) for k, v in pred.items()}

        # --- actual (MuJoCo CPU, same file, same timestep) ----------------
        tau_out = np.clip(
            art_np["p_gains"] * (a_out * art_np["scale"]["dof_pos_target"]
                                 + art_np["default_dof"] - np.asarray(x.qpos)[7:])
            - art_np["d_gains"] * np.asarray(x.qvel)[6:],
            -art_np["tau_lim"], art_np["tau_lim"],
        )
        q1, v1 = cpu.step(np.asarray(x.qpos), np.asarray(x.qvel), tau_out)
        phi1 = float(
            np.mod(float(x.phi) + 2.0 * np.pi * DT * float(x.freq), 2.0 * np.pi)
        )
        obs1 = C.obs_from(
            jnp.asarray(q1), jnp.asarray(v1), jnp.asarray(a_out),
            x.cmd, jnp.asarray(phi1, jnp.float64), x.freq, art,
        )
        h_cpu = float(obj.h(obs1))
        # b is defined at the *current* state: Q(s, a) - theta.  (Using the
        # successor observation here would be a different quantity.)
        b_cpu = float(C.q_value(art, U.obs_of(x, art), jnp.asarray(a_out)) - obj.theta)
        c_cpu = h_cpu - (1.0 - float(obj.beta)) * b_cpu

        # nominal action, same treatment
        tau_nom = np.clip(
            art_np["p_gains"] * (a0 * art_np["scale"]["dof_pos_target"]
                                 + art_np["default_dof"] - np.asarray(x.qpos)[7:])
            - art_np["d_gains"] * np.asarray(x.qvel)[6:],
            -art_np["tau_lim"], art_np["tau_lim"],
        )
        q1n, v1n = cpu.step(np.asarray(x.qpos), np.asarray(x.qvel), tau_nom)
        obs1n = C.obs_from(
            jnp.asarray(q1n), jnp.asarray(v1n), jnp.asarray(a0),
            x.cmd, jnp.asarray(phi1, jnp.float64), x.freq, art,
        )
        h_cpu_nom = float(obj.h(obs1n))
        b_cpu_nom = float(C.q_value(art, U.obs_of(x, art), jnp.asarray(a0)) - obj.theta)

        # --- JAX one-step for a direct qpos/qvel comparison --------------
        q1j, v1j = C.make_step(ctl.model, art)(x.qpos, x.qvel, jnp.asarray(a_out))

        rows[n] = {
            "category": cat[n],
            "qpos_parity": float(np.max(np.abs(q1 - np.asarray(q1j)))),
            "qvel_parity": float(np.max(np.abs(v1 - np.asarray(v1j)))),
            "b_pred": pred["b"],
            "c_pred": pred["c"],
            "b_cpu": b_cpu,
            "c_cpu": c_cpu,
            "h_pred": pred["h_next"],
            "h_cpu": h_cpu,
            "err_b": abs(b_cpu - pred["b"]),
            "err_c": abs(c_cpu - pred["c"]),
            "b_cpu_nominal": b_cpu_nom,
            "h_cpu_nominal": h_cpu_nom,
            "action_change": float(np.max(np.abs(a_out - a0))),
            "both_ok_cpu": (b_cpu >= 0.0) and (c_cpu >= 0.0),
            "both_ok_cpu_nominal": (b_cpu_nom >= 0.0) and (h_cpu_nom >= 0.0),
        }
        print(
            n,
            "parity qpos %.2e qvel %.2e | err_b %.2e err_c %.2e"
            % (rows[n]["qpos_parity"], rows[n]["qvel_parity"],
               rows[n]["err_b"], rows[n]["err_c"]),
            flush=True,
        )

    def agg(sub):
        return {
            "n": len(sub),
            "max_qpos_parity": max(r["qpos_parity"] for r in sub),
            "max_qvel_parity": max(r["qvel_parity"] for r in sub),
            "max_err_b": max(r["err_b"] for r in sub),
            "max_err_c": max(r["err_c"] for r in sub),
            "both_ok_cpu_frac": float(np.mean([r["both_ok_cpu"] for r in sub])),
            "both_ok_cpu_nominal_frac": float(
                np.mean([r["both_ok_cpu_nominal"] for r in sub])
            ),
        }

    out = {
        "args": vars(args),
        "theta": theta,
        "settings": cfg | {"kind": args.kind, "lr": args.lr, "k": args.k},
        "summary": agg(list(rows.values())),
        "rows": rows,
    }
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps(out["summary"], indent=1), flush=True)


if __name__ == "__main__":
    main()
