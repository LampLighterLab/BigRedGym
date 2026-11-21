"""Where does the forward-mode gradient disagree with finite differences?

Batched, jitted central differences so the comparison is one compile per
function instead of one per component.
"""

import json
import sys

import jax
import jax.numpy as jnp
import numpy as np

import uncon as U
import q2cbf as C

ART = C.load_weights("artifacts", "artifacts/q/manifest.json")
REF = np.load("artifacts/torch_ref.npz")
MODEL = "artifacts/model_env0_diag_nocylbox.mjb"
DT = C.CTRL_DT
THETA = float(np.median(REF["q_value"]))


def state(t):
    return U.X(
        qpos=jnp.asarray(REF["qpos_pre"][t], jnp.float64),
        qvel=jnp.asarray(REF["qvel_pre"][t], jnp.float64),
        phi=jnp.asarray(REF["phase"][t, 0], jnp.float64),
        freq=jnp.asarray(REF["phase"][t, 1], jnp.float64),
        u_prev=jnp.asarray(REF["action"][max(t - 1, 0)], jnp.float64),
        cmd=jnp.asarray([1.0, 0.0, 0.0], jnp.float64),
    )


def main():
    model, mjm = C.build_model(MODEL, DT)
    obj = U.Objective(ART, model, THETA, 1.0, 10.0, 10.0, 0.1)
    out = {
        "theta": THETA,
        "mjx_solver": str(mjm.opt.solver),
        "mjx_iterations": int(mjm.opt.iterations),
        "mjx_ls_iterations": int(mjm.opt.ls_iterations),
        "mjx_tolerance": float(mjm.opt.tolerance),
        "mjx_timestep": float(mjm.opt.timestep),
        "mjx_cone": str(mjm.opt.cone),
        "mjx_integrator": str(mjm.opt.integrator),
        "rows": {},
    }
    basis = jnp.eye(12, dtype=jnp.float64)

    def make_fd(f, h):
        def g(a):
            def one(e):
                return (f(a + h * e) - f(a - h * e)) / (2.0 * h)

            return jax.vmap(one)(basis)

        return jax.jit(g)

    # the successor physics map as a flat vector
    step = C.make_step(model, ART)

    def qv(x, a):
        q1, v1 = step(x.qpos, x.qvel, a)
        return jnp.concatenate([q1, v1])

    def qs(x, a):
        return C.q_value(ART, U.obs_of(x, ART, a), a)

    def hn(x, a):
        o = obj.successor_obs(x, a)
        return C.q_value(ART, o, C.policy(ART, o))

    def loss(x, a, a0):
        return obj.loss(x, a, a0)

    for t in (10, 40):
        x = state(t)
        a0 = C.policy(ART, U.obs_of(x, ART))
        row = {}
        ad_qv = jax.jit(jax.jacfwd(qv, argnums=1))
        ad_qs = jax.jit(jax.jacfwd(qs, argnums=1))
        ad_hn = jax.jit(jax.jacfwd(hn, argnums=1))
        ad_L = jax.jit(jax.jacfwd(loss, argnums=1))
        j_qv = np.asarray(ad_qv(x, a0))
        j_qs = np.asarray(ad_qs(x, a0))
        j_hn = np.asarray(ad_hn(x, a0))
        j_L = np.asarray(ad_L(x, a0, a0))
        row["ad"] = {
            "qv_absmax": float(np.max(np.abs(j_qv))),
            "qs_absmax": float(np.max(np.abs(j_qs))),
            "hn_absmax": float(np.max(np.abs(j_hn))),
            "L_absmax": float(np.max(np.abs(j_L))),
        }
        for h in (1e-6, 1e-5, 1e-4, 1e-3):
            fd_qv = np.asarray(make_fd(lambda a: qv(x, a), h)(a0)).T  # (37, 12)
            fd_qs = np.asarray(make_fd(lambda a: qs(x, a), h)(a0))
            fd_hn = np.asarray(make_fd(lambda a: hn(x, a), h)(a0))
            fd_L = np.asarray(make_fd(lambda a: loss(x, a, a0), h)(a0))
            row[f"h={h:g}"] = {
                "qv_maxdiff": float(np.max(np.abs(j_qv - fd_qv))),
                "qv_fd_absmax": float(np.max(np.abs(fd_qv))),
                "qs_maxdiff": float(np.max(np.abs(j_qs - fd_qs))),
                "qs_fd_absmax": float(np.max(np.abs(fd_qs))),
                "hn_maxdiff": float(np.max(np.abs(j_hn - fd_hn))),
                "hn_fd_absmax": float(np.max(np.abs(fd_hn))),
                "L_maxdiff": float(np.max(np.abs(j_L - fd_L))),
                "L_fd_absmax": float(np.max(np.abs(fd_L))),
            }
            print(t, h, json.dumps(row[f"h={h:g}"]), flush=True)
        row["a0_absmax"] = float(jnp.max(jnp.abs(a0)))
        out["rows"][str(t)] = row
    json.dump(out, open("results/diagnose_grad.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
