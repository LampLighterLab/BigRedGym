"""Where the local action-affine model stops being exact.

The small-step map a -> v_delta(x, a) is piecewise affine: exactly affine while
the active contact set and the per-joint torque clip are unchanged, and
non-smooth where either switches.  This script measures the distance (in policy
units) from the nominal action to the first breakpoint, along each action
component, and reports the local-affine error just past it.

It also reports whether the *barrier rate* row is still informative there.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np

import q2cbf as C
import single_qp as S
import states as ST

ART = C.load_weights("artifacts", "artifacts/q/manifest.json")
ST.prepare(ART)
MODEL = "artifacts/model_env0_diag_nocylbox.mjb"
KAPPA = 10.0
C_THRESH = float(np.median(ST.REF["q_value"]))


def make(model, delta):
    m = S.PredictionModel.build(MODEL, ART, delta)

    def step_ncon(qpos, qvel, u):
        target = u * ART["scale"]["dof_pos_target"]
        tau = jnp.clip(
            ART["p_gains"] * (target + ART["default_dof"] - qpos[7:])
            - ART["d_gains"] * qvel[6:],
            -ART["tau_lim"],
            ART["tau_lim"],
        )
        import mujoco.mjx as mjx

        data = mjx.make_data(m.mjx_model).replace(
            qpos=qpos,
            qvel=qvel,
            qfrc_applied=jnp.zeros(m.mjx_model.nv, jnp.float64).at[6:].set(tau),
        )
        out = mjx.step(m.mjx_model, data)
        return out.qpos, out.qvel, out._impl.ncon, tau

    vb = jax.jit(jax.vmap(m.v, in_axes=(None, 0)))
    bnc = jax.jit(jax.vmap(step_ncon, in_axes=(None, None, 0)))
    jac = jax.jit(jax.jacfwd(m.v, argnums=1))
    return m, vb, bnc, jac


def main():
    barrier = S.Barrier(ART, C_THRESH)
    grad_f = jax.jit(barrier.grad)
    out = {"c": C_THRESH}
    for delta in [0.002, 0.02]:
        m, vb, bnc, jac = make(None, delta)
        out[str(delta)] = {}
        for name in ["t0", "t1", "t4", "t10", "t28", "t39", "satfull"]:
            x = (
                ST.from_rollout(int(name[1:]))
                if name.startswith("t")
                else ST.probe(name)
            )
            a0 = C.policy(ART, S.obs_of(x, ART))
            v0 = m.v(x, a0)
            B = np.asarray(jac(x, a0))
            grad = np.asarray(grad_f(x))
            grid = np.linspace(-0.5, 0.5, 41)
            eye = jnp.eye(12, dtype=jnp.float64)
            # component-major layout: block j holds the 41 grid values of joint j
            Us = jnp.concatenate(
                [a0[None, :] + grid[:, None] * eye[j][None, :] for j in range(12)]
            )
            va = np.asarray(jax.block_until_ready(vb(x, Us)))
            _, _, ncons, taus = bnc(x.qpos, x.qvel, Us)
            ncons = np.asarray(ncons)
            taus = np.asarray(taus)
            per_comp = {}
            mid = len(grid) // 2
            for j in range(12):
                block = slice(j * len(grid), (j + 1) * len(grid))
                vlin = np.asarray(v0)[None, :] + grid[:, None] * B[:, j][None, :]
                dv = np.abs(va[block] - vlin)
                err = np.max(dv, axis=1)
                scale = max(float(np.max(np.abs(vlin))), 1.0)
                rate_err = np.abs((va[block] - vlin) @ grad)
                # first grid point on each side where the affine model breaks
                brk_pos = np.where(err[mid + 1 :] > 1e-8 * scale)[0]
                brk_neg = np.where(err[:mid][::-1] > 1e-8 * scale)[0]
                d_pos = float(grid[mid + 1 + brk_pos[0]]) if len(brk_pos) else None
                d_neg = float(grid[mid - 1 - brk_neg[0]]) if len(brk_neg) else None
                tau_clip = bool(
                    np.any(
                        np.abs(
                            np.abs(taus[block]) - np.asarray(ART["tau_lim"])[None, :]
                        )
                        < 1e-6
                    )
                )
                per_comp[j] = {
                    "break_plus": d_pos,
                    "break_minus": d_neg,
                    "torque_at_clip_somewhere": tau_clip,
                    "max_abs_err": float(np.max(err)),
                    "max_rate_err_in_range": float(np.max(rate_err)),
                    "err_at_0.05": float(err[mid + 2]),
                    "err_at_0.2": float(err[mid + 8]),
                }
            out[str(delta)][name] = {
                "a_nom_absmax": float(np.max(np.abs(a0))),
                "row_norm": float(np.linalg.norm(grad @ B)),
                "ncon_nominal_padded": int(ncons[20]),
                "per_component": per_comp,
                "any_break_within_0.5": bool(
                    any(
                        v["break_plus"] is not None or v["break_minus"] is not None
                        for v in per_comp.values()
                    )
                ),
            }
            print(
                delta,
                name,
                "ncon",
                int(ncons[20]),
                "anybreak",
                out[str(delta)][name]["any_break_within_0.5"],
                flush=True,
            )
    json.dump(out, open("results/breakpoints.json", "w"), indent=1)
    print("wrote results/breakpoints.json")


if __name__ == "__main__":
    main()
