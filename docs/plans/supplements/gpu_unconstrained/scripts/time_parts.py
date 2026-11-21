"""Where the decision time goes: physics batch scaling and evaluation shapes.

Separate jitted functions, warmed, timed with one synchronisation each:

  step1        one mjx.step at the decision state (batch 1)
  step12       the same step vmapped over 12 lanes (what a batched tangent
               evaluation costs if the solver batches cleanly)
  grad         one primal + 12 forward tangents through L (the unit of work an
               optimiser update consumes)
  terms        one primal objective evaluation (final residual evaluation)
  policy       pi(s) only
"""

import json

import jax
import jax.numpy as jnp
import numpy as np

import q2cbf as C
import states as ST
import uncon as U

MODEL = "artifacts/model_env0_diag_nocylbox.mjb"


def timed(fn, *a, reps=20):
    fn(*a)
    jax.block_until_ready(fn(*a))
    ts = []
    for _ in range(reps):
        t0 = __import__("time").perf_counter()
        r = fn(*a)
        jax.block_until_ready(r)
        ts.append(1e3 * (__import__("time").perf_counter() - t0))
    return float(np.median(ts)), float(np.percentile(ts, 95))


def main():
    art = C.load_weights("artifacts", "artifacts/q/manifest.json")
    theta = float(np.quantile(ST.REF["q_value"], 0.5))
    model, _ = C.build_model(MODEL, C.CTRL_DT)
    obj = U.Objective(art, model, theta, 1.0, 10.0, 10.0, 0.1)
    x = ST.from_rollout(10)
    a0 = C.policy(art, U.obs_of(x, art))

    out = {"theta": theta, "timings_ms": {}}

    def rec(name, fn, *a, reps=20):
        out["timings_ms"][name] = dict(
            zip(("p50", "p95"), timed(fn, *a, reps=reps))
        )

    step = C.make_step(model, art)
    rec("step_batch1", jax.jit(lambda xx, aa: step(xx.qpos, xx.qvel, aa)), x, a0)

    qpos12 = jnp.broadcast_to(x.qpos, (12, x.qpos.shape[0]))
    qvel12 = jnp.broadcast_to(x.qvel, (12, x.qvel.shape[0]))
    a12 = jnp.broadcast_to(a0, (12, 12))
    rec(
        "step_batch12_vmap",
        jax.jit(jax.vmap(lambda q, v, aa: step(q, v, aa))),
        qpos12,
        qvel12,
        a12,
    )

    rec(
        "grad_objective",
        jax.jit(lambda xx, aa: U.value_and_jacfwd(lambda a: obj.loss(xx, a, aa), aa)),
        x,
        a0,
    )
    rec("terms_objective", jax.jit(lambda xx, aa: obj.terms(xx, aa)), x, a0)
    rec("policy", jax.jit(lambda xx: C.policy(art, U.obs_of(xx, art))), x)
    rec(
        "single_jvp",
        jax.jit(lambda xx, aa, tg: jax.jvp(lambda a: obj.loss(xx, a, aa), (aa,), (tg,))),
        x,
        a0,
        jnp.ones(12, jnp.float64),
    )

    json.dump(out, open("results/time_parts.json", "w"), indent=1)
    print(json.dumps(out["timings_ms"], indent=1))


if __name__ == "__main__":
    main()
