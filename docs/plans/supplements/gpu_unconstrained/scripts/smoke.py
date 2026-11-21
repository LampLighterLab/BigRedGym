"""Smoke: does the forward-mode batch and the scan loop compile and run?"""

import time

import jax
import jax.numpy as jnp
import numpy as np

import uncon as U
import q2cbf as C

ART = C.load_weights("artifacts", "artifacts/q/manifest.json")
REF = np.load("artifacts/torch_ref.npz")
MODEL = "artifacts/model_env0_diag_nocylbox.mjb"


def state(t):
    return U.X(
        qpos=jnp.asarray(REF["qpos_pre"][t], jnp.float64),
        qvel=jnp.asarray(REF["qvel_pre"][t], jnp.float64),
        phi=jnp.asarray(REF["phase"][t, 0], jnp.float64),
        freq=jnp.asarray(REF["phase"][t, 1], jnp.float64),
        u_prev=jnp.asarray(REF["action"][max(t - 1, 0)], jnp.float64),
        cmd=jnp.asarray([1.0, 0.0, 0.0], jnp.float64),
    )


theta = float(np.median(REF["q_value"]))
cfg = {"theta": theta, "beta": 1.0, "m_b": 10.0, "m_c": 10.0, "tau": 0.1}
x = state(10)
a0 = C.policy(ART, U.obs_of(x, ART))
print("a0 absmax", float(jnp.max(jnp.abs(a0))), "theta", theta)

model, _ = C.build_model(MODEL, C.CTRL_DT)
obj = U.Objective(ART, model, theta, 1.0, 10.0, 10.0, 0.1)

t0 = obj.terms(x, a0)
print(
    "nominal b/c/h",
    {k: float(v) for k, v in t0.items()},
)

f = lambda a: obj.loss(x, a, a0)
v, g = U.value_and_jacfwd(f, a0)
print("loss", float(v), "grad", np.asarray(g))
h = 1e-6
fd = (np.asarray(f(a0 + h)) - np.asarray(f(a0 - h))) / (2 * h)
print("fd/12 grad absmax", float(np.max(np.abs(fd))), "absmax diff",
      float(np.max(np.abs(fd - np.asarray(g)))))

for kind in ("adam", "sgd"):
    for k in (1, 2, 4, 8):
        ctl = U.Controller(ART, model, cfg, kind=kind, lr=0.1, updates=k,
                           diagnostics="full")
        t = time.perf_counter()
        a, d = ctl.decide(x)
        jax.block_until_ready(a)
        ct = time.perf_counter() - t
        t = time.perf_counter()
        a, d = ctl.decide(x)
        jax.block_until_ready(a)
        wt = 1e3 * (time.perf_counter() - t)
        print(
            kind,
            k,
            f"compile {ct:.2f}s warm {wt:.1f}ms",
            "b %.4f->%.4f c %.4f->%.4f loss %.5f->%.5f dmax %.4f"
            % (
                float(d["b0"]),
                float(d["b"]),
                float(d["c0"]),
                float(d["c"]),
                float(d["loss0"]),
                float(d["loss"]),
                float(d["action_change"]),
            ),
            "sat %.2f->%.2f fb %s" % (float(d["sat_frac0"]), float(d["sat_frac"]),
                                      bool(d["fallback"])),
        )
