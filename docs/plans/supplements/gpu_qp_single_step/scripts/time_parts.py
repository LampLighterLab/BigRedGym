"""Compile/execute timing breakdown for the small-step derivative path."""

import time

import jax
import jax.numpy as jnp

import q2cbf as C
import single_qp as S
import states as ST

ART = C.load_weights("artifacts", "artifacts/q/manifest.json")
ST.prepare(ART)


def t(label, fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    jax.block_until_ready(out)
    t1 = time.perf_counter()
    out = fn(*args)
    jax.block_until_ready(out)
    t2 = time.perf_counter()
    print(
        f"{label:28s} compile {t1 - t0:8.2f}s   run {1e3 * (t2 - t1):8.3f} ms",
        flush=True,
    )


for delta in [0.002]:
    model = S.PredictionModel.build(
        "artifacts/model_env0_diag_nocylbox.mjb", ART, delta
    )
    x = ST.from_rollout(10)
    a0 = C.policy(ART, S.obs_of(x, ART))
    step = jax.jit(model.step)
    vb = jax.jit(jax.vmap(model.v, in_axes=(None, 0)))
    jac = jax.jit(jax.jacfwd(model.v, argnums=1))
    barrier = S.Barrier(ART, -1.068)
    grad = jax.jit(barrier.grad)
    t("step", step, x.qpos, x.qvel, a0)
    U = jnp.concatenate(
        [a0[None, :], a0[None, :] + 0.01 * jnp.eye(12, dtype=jnp.float64)]
    )
    t("vmap v (13)", vb, x, U)
    t("jacfwd v", jac, x, a0)
    t("barrier grad", grad, x)
    full = C.build_model("artifacts/model_env0_diag_nocylbox.mjb", C.CTRL_DT)[0]
    fstep = jax.jit(lambda xx, uu: S.step_full(full, ART, xx, uu))
    fvm = jax.jit(jax.vmap(fstep, in_axes=(None, 0)))
    t("full step", fstep, x, a0)
    t("full vmap (16)", fvm, x, U[:16])
    # full controller decision (jit)
    qp = S.QPSettings(W=jnp.eye(12, dtype=jnp.float64), lo=-2.0, hi=2.0, trust=None)
    ctl = S.SingleQPController.build(
        "artifacts/model_env0_diag_nocylbox.mjb", ART, delta, -1.068, 10.0, qp
    )
    t("controller decide", ctl.decide, x, a0)
