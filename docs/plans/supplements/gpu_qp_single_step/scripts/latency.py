"""Warmed controller-decision latency in the production-like boundary.

Inside the boundary
    torch CUDA state tensors
      -> device-to-device conversion into the JAX augmented state
      -> nominal policy + barrier value + local tangent gradient
      -> one small-step predictor call (v0)
      -> action Jacobian row (12 forward JVPs of the small step)
      -> one QPax solve
      -> acceptance/fallback selection
      -> device-to-host readback of the action and diagnostics (one sync)

Outside the boundary
    environment construction, artifact loading, compilation, the full-interval
    validation checks (validation only), and advancing the environment.

Runs in the coexist environment (Torch + Warp + JAX) so the Torch/JAX exchange
is the real one.
"""

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import torch

import q2cbf as C
import single_qp as S
import states as ST

ART = C.load_weights("artifacts", "artifacts/q/manifest.json")
ST.prepare(ART)
MODEL = "artifacts/model_env0_diag_nocylbox.mjb"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=float, default=0.002)
    ap.add_argument("--kappa", type=float, default=10.0)
    ap.add_argument("--trust", type=float, default=None)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--n-states", type=int, default=24)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--profile-iters", type=int, default=40)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    c = float(np.median(ST.REF["q_value"]))
    qp = S.QPSettings(
        W=jnp.eye(12, dtype=jnp.float64),
        lo=jnp.asarray(-2.0, jnp.float64),
        hi=jnp.asarray(2.0, jnp.float64),
        trust=args.trust,
    )
    t_build = time.perf_counter()
    ctl = S.SingleQPController.build(MODEL, ART, args.delta, c, args.kappa, qp)
    print("controller build", time.perf_counter() - t_build, flush=True)

    names = [f"t{t}" for t in range(0, 100, max(1, 100 // args.n_states))][
        : args.n_states
    ]
    torch_states = {}
    for n in names:
        x = ST.from_rollout(int(n[1:]))
        torch_states[n] = (
            torch.as_tensor(np.asarray(x.qpos), device="cuda:0"),
            torch.as_tensor(np.asarray(x.qvel), device="cuda:0"),
            torch.as_tensor(np.asarray(x.u_prev), device="cuda:0"),
            torch.as_tensor(np.asarray(x.cmd), device="cuda:0"),
            float(x.phi),
            float(x.freq),
        )

    def build_x(ts):
        qpos, qvel, u_prev, cmd, phi, freq = ts
        return S.X(
            qpos=jnp.asarray(qpos),
            qvel=jnp.asarray(qvel),
            phi=jnp.asarray(phi),
            freq=jnp.asarray(freq),
            u_prev=jnp.asarray(u_prev),
            cmd=jnp.asarray(cmd),
        )

    # --- compile and warm -------------------------------------------------
    t_compile = time.perf_counter()
    for n in names:
        x = build_x(torch_states[n])
        a, _ = ctl.decide_x(x)
        jax.block_until_ready(a)
    print("compile+warm", time.perf_counter() - t_compile, flush=True)

    # --- headline timing --------------------------------------------------
    lat = {n: [] for n in names}
    conv = {n: [] for n in names}
    accepted = {n: [] for n in names}
    for rep in range(args.repeats):
        for n in names:
            ts = torch_states[n]
            t0 = time.perf_counter()
            x = build_x(ts)
            a, diag = ctl.decide_x(x)
            jax.block_until_ready(a)
            dt = 1e3 * (time.perf_counter() - t0)
            lat[n].append(dt)
            conv[n].append(int(diag["converged"]))
            accepted[n].append(bool(diag["accepted"]))
    allv = np.array([v for n in names for v in lat[n]])
    print(
        "headline p50/p95/max",
        np.percentile(allv, 50),
        np.percentile(allv, 95),
        allv.max(),
        flush=True,
    )
    out = {
        "args": vars(args),
        "boundary": (
            "torch state -> conversion -> nominal+h+grad -> v0 -> row -> 1 QP "
            "-> accept/fallback -> readback"
        ),
        "n_states": len(names),
        "repeats": args.repeats,
        "n_decisions": int(allv.size),
        "p50_ms": float(np.percentile(allv, 50)),
        "p95_ms": float(np.percentile(allv, 95)),
        "max_ms": float(np.max(allv)),
        "mean_ms": float(np.mean(allv)),
        "frac_over_50ms": float(np.mean(allv > 50.0)),
        "per_state_p50": {n: float(np.percentile(lat[n], 50)) for n in names},
        "per_state_max": {n: float(np.max(lat[n])) for n in names},
        "converged_frac": float(np.mean([v for n in names for v in conv[n]])),
        "accepted_frac": float(np.mean([v for n in names for v in accepted[n]])),
    }

    # --- stage attribution (separately jitted, same inputs) ---------------
    model, barrier = ctl.model, ctl.barrier
    nom_h_grad_f = jax.jit(
        lambda x: (C.policy(ART, S.obs_of(x, ART)), barrier.h(x), barrier.grad(x))
    )
    v0_f = jax.jit(lambda x, u: model.v(x, u))
    row_f = jax.jit(
        lambda x, u: jax.jacfwd(lambda uu: barrier.grad(x) @ model.v(x, uu))(u)
    )

    def timed(fn, *a):
        fn(*a)
        jax.block_until_ready(fn(*a))
        t0 = time.perf_counter()
        r = fn(*a)
        jax.block_until_ready(r)
        return 1e3 * (time.perf_counter() - t0)

    rate_f = jax.jit(lambda x, u: barrier.grad(x) @ model.v(x, u))
    h_f = jax.jit(barrier.h)
    qp_only_f = jax.jit(lambda rr, ss, aa: S.solve_cbf_qp(rr, ss, aa, qp)[0])
    stages = {"convert": [], "nominal_h_grad": [], "v0": [], "row": [], "qp_only": []}
    for n in names:
        ts = torch_states[n]
        stages["convert"].append(timed(lambda: build_x(ts)))
        x = build_x(ts)
        stages["nominal_h_grad"].append(timed(nom_h_grad_f, x))
        a_nom = C.policy(ART, S.obs_of(x, ART))
        stages["v0"].append(timed(v0_f, x, a_nom))
        stages["row"].append(timed(row_f, x, a_nom))
        r = row_f(x, a_nom)
        rate0 = rate_f(x, a_nom)
        h = h_f(x)
        s = -args.kappa * h - rate0
        qp_only_f(r, s, a_nom).block_until_ready()
        stages["qp_only"].append(timed(qp_only_f, r, s, a_nom))
    out["stages_p50_ms"] = {k: float(np.percentile(v, 50)) for k, v in stages.items()}
    out["stages_p95_ms"] = {k: float(np.percentile(v, 95)) for k, v in stages.items()}

    # --- optional Nsight range -------------------------------------------
    if args.profile:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        for i in range(args.profile_iters):
            n = names[i % len(names)]
            x = build_x(torch_states[n])
            a, _ = ctl.decide_x(x)
            jax.block_until_ready(a)
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()

    json.dump(out, open(args.out, "w"), indent=1)
    print(
        json.dumps(
            {k: v for k, v in out.items() if not k.startswith("per_state")}, indent=1
        )
    )
    print("wrote", args.out)


if __name__ == "__main__":
    main()
