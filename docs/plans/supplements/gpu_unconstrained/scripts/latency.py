"""Warmed decision latency in the production-like Torch + JAX + Warp boundary.

Inside the boundary
    torch CUDA state tensors (qpos, qvel, previous target, command, phase, freq)
      -> device-to-device conversion into the JAX augmented state
      -> nominal action pi(s)
      -> K x (objective value + forward-mode action gradient)
      -> K x (Adam or SGD update, moments reset at the decision)
      -> final objective/residual evaluation
      -> numerical check and action selection (all on device)
      -> action and diagnostics on device  [one synchronisation to time it]

Outside the boundary
    environment construction, artifact loading, compilation, and advancing the
    environment.  A separate variant additionally reads the scalar diagnostics
    back to the host (one extra device-to-host copy) and reports that extra
    cost; it is *not* the headline number.

Runs in the coexist environment so the Torch/JAX exchange is the real one.
"""

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch

import q2cbf as C
import states as ST
import uncon as U

MODEL = "artifacts/model_env0_diag_nocylbox.mjb"


def device_memory():
    try:
        d = jax.devices()[0]
        st = d.memory_stats() or {}
        return {k: int(v) for k, v in st.items() if isinstance(v, (int, float))}
    except Exception as exc:  # pragma: no cover - diagnostics only
        return {"error": str(exc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="adam", choices=["adam", "sgd"])
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--m", type=float, default=10.0)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--theta", type=float, default=None)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--n-states", type=int, default=24)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--diagnostics", default="final", choices=["full", "final"])
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--profile-iters", type=int, default=40)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    art = C.load_weights("artifacts", "artifacts/q/manifest.json")
    theta = (
        float(args.theta)
        if args.theta is not None
        else float(np.quantile(ST.REF["q_value"], 0.5))
    )
    cfg = {"theta": theta, "beta": args.beta, "m": args.m, "tau": args.tau}
    t_build = time.perf_counter()
    ctl = U.build(
        MODEL, art, cfg, kind=args.kind, lr=args.lr, updates=args.k,
        diagnostics=args.diagnostics,
    )
    build_s = time.perf_counter() - t_build

    names = [f"t{t}" for t in range(0, 100, max(1, 100 // args.n_states))][
        : args.n_states
    ]
    # the controller's input is already on the GPU, in Torch
    torch_states = {}
    for n in names:
        x = ST.from_rollout(int(n[1:]))
        torch_states[n] = (
            torch.as_tensor(np.asarray(x.qpos), device="cuda:0"),
            torch.as_tensor(np.asarray(x.qvel), device="cuda:0"),
            torch.as_tensor(np.asarray(x.u_prev), device="cuda:0"),
            torch.as_tensor(np.asarray(x.cmd), device="cuda:0"),
            torch.as_tensor(np.asarray(x.phi), device="cuda:0"),
            torch.as_tensor(np.asarray(x.freq), device="cuda:0"),
        )

    def build_x(ts):
        qpos, qvel, u_prev, cmd, phi, freq = ts
        return U.X(
            qpos=jnp.asarray(qpos),
            qvel=jnp.asarray(qvel),
            phi=jnp.asarray(phi),
            freq=jnp.asarray(freq),
            u_prev=jnp.asarray(u_prev),
            cmd=jnp.asarray(cmd),
        )

    # --- compile and warm one decision per state --------------------------
    t_compile = time.perf_counter()
    for n in names:
        a, d = ctl.decide(build_x(torch_states[n]))
        jax.block_until_ready((a, d["b"], d["c"]))
    compile_s = time.perf_counter() - t_compile

    # --- headline timing: one synchronisation per decision ----------------
    lat = {n: [] for n in names}
    for _ in range(args.repeats):
        for n in names:
            ts = torch_states[n]
            t0 = time.perf_counter()
            a, d = ctl.decide(build_x(ts))
            jax.block_until_ready((a, d["b"], d["c"], d["fallback"]))
            lat[n].append(1e3 * (time.perf_counter() - t0))
    allv = np.array([v for n in names for v in lat[n]])
    out = {
        "args": vars(args),
        "theta": theta,
        "boundary": (
            "torch CUDA state -> d2d convert -> pi(s) -> K x (L, jacfwd) -> "
            "K x optimizer update -> final terms -> select -> device result; "
            "one synchronisation"
        ),
        "build_s": build_s,
        "compile_and_warm_s": compile_s,
        "n_decisions": int(allv.size),
        "repeats": args.repeats,
        "p50_ms": float(np.percentile(allv, 50)),
        "p95_ms": float(np.percentile(allv, 95)),
        "p99_ms": float(np.percentile(allv, 99)),
        "max_ms": float(np.max(allv)),
        "mean_ms": float(np.mean(allv)),
        "min_ms": float(np.min(allv)),
        "frac_over_50ms": float(np.mean(allv > 50.0)),
        "per_state_p50_ms": {n: float(np.percentile(lat[n], 50)) for n in names},
        "per_state_max_ms": {n: float(np.max(lat[n])) for n in names},
        "model_evals_per_decision": 1 + 12 * args.k + 1,
        "optimizer_updates_per_decision": args.k,
    }

    # --- stage attribution: same inputs, separately jitted ----------------
    obj = ctl.obj

    def timed(fn, *a):
        fn(*a)
        jax.block_until_ready(fn(*a))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = fn(*a)
        jax.block_until_ready(r)
        return 1e3 * (time.perf_counter() - t0)

    convert_f = jax.jit(build_x)
    nominal_f = jax.jit(lambda x: C.policy(art, U.obs_of(x, art)))
    a0 = C.policy(art, U.obs_of(build_x(torch_states[names[0]]), art))

    def timed_eager(fn, *a):
        """Time an eager (un-jitted) step; the torch tensors are already on GPU."""
        fn(*a)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = fn(*a)
        jax.block_until_ready(r)
        torch.cuda.synchronize()
        return 1e3 * (time.perf_counter() - t0)

    def one_grad(x, a):
        v, g = U.value_and_jacfwd(lambda aa: obj.loss(x, aa, a), a)
        return v, g

    grad_f = jax.jit(one_grad)
    terms_f = jax.jit(lambda x, a: obj.terms(x, a))
    tx = U.make_tx(args.kind, args.lr)

    def optimizer_step(a, g, st):
        """Adam/GD update and parameter application only, fixed gradient."""
        upd, st = tx.update(g, st, a)
        return optax.apply_updates(a, upd), st

    update_f = jax.jit(optimizer_step)
    stages = {"convert": [], "nominal": [], "grad_eval": [], "terms_final": [],
              "optimizer_step": []}
    for n in names:
        ts = torch_states[n]
        x = build_x(ts)
        stages["convert"].append(timed_eager(build_x, ts))
        stages["nominal"].append(timed(nominal_f, x))
        an = C.policy(art, U.obs_of(x, art))
        stages["grad_eval"].append(timed(grad_f, x, an))
        stages["terms_final"].append(timed(terms_f, x, an))
        st = tx.init(an)
        _, g = one_grad(x, an)
        stages["optimizer_step"].append(timed(update_f, an, g, st))
    out["stages_p50_ms"] = {k: float(np.percentile(v, 50)) for k, v in stages.items()}
    out["stages_p95_ms"] = {k: float(np.percentile(v, 95)) for k, v in stages.items()}

    # --- diagnostics readback variant (extra to the headline) -------------
    if args.diagnostics == "final":
        ctl_full = U.Controller(
            art, ctl.model, cfg, kind=args.kind, lr=args.lr, updates=args.k,
            diagnostics="full",
        )
        rb = []
        for n in names:
            x = build_x(torch_states[n])
            a, d = ctl_full.decide(x)
            jax.block_until_ready((a, d["b"], d["c"]))
        torch.cuda.synchronize()
        for n in names:
            ts = torch_states[n]
            t0 = time.perf_counter()
            a, d = ctl_full.decide(build_x(ts))
            # np.asarray on device scalars does the copy and blocks, which is
            # exactly the cost this variant is meant to include.
            scalars = np.asarray(
                [d["b"], d["c"], d["h_next"], d["loss"], d["action_change"],
                 d["sat_frac"], d["fallback"]]
            )
            rb.append(1e3 * (time.perf_counter() - t0))
        rb = np.asarray(rb)
        out["with_diagnostics_readback_p50_ms"] = float(np.percentile(rb, 50))
        out["with_diagnostics_readback_p95_ms"] = float(np.percentile(rb, 95))
        out["with_diagnostics_readback_max_ms"] = float(np.max(rb))
        out["readback_note"] = (
            "includes the extra initial-terms evaluation and one blocking "
            "device-to-host copy of seven scalars per decision"
        )

    out["memory"] = device_memory()

    # --- optional Nsight Systems range ------------------------------------
    if args.profile:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        for i in range(args.profile_iters):
            n = names[i % len(names)]
            a, d = ctl.decide(build_x(torch_states[n]))
            jax.block_until_ready((a, d["b"], d["c"]))
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        out["profile"] = {
            "iters": args.profile_iters,
            "note": "profiled window; kept separate from headline timings",
        }

    json.dump(out, open(args.out, "w"), indent=1)
    print(
        json.dumps(
            {k: v for k, v in out.items()
             if not k.startswith(("per_state", "stages"))},
            indent=1,
        ),
        flush=True,
    )
    print(json.dumps({"stages_p50_ms": out["stages_p50_ms"]}), flush=True)


if __name__ == "__main__":
    main()
