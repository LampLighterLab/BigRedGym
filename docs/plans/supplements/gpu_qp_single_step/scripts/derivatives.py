"""Delta sweep: small-step derivative accuracy and local-affine prediction error.

For each small-step size delta (relative to the 0.02 s evaluation interval) and
each probe state:

  * the state derivative v_delta and the distance of its position / rotation /
    joint blocks from the analytic tangent (qvel)
  * the action Jacobian B = dv/da against central differences at three
    perturbation sizes (torque clipping included, since it is part of the map)
  * local-affine prediction error of v and of the barrier rate over action
    perturbations of four sizes
  * the barrier after the small step, actual vs h + delta*(grad_h . v)
  * the CBF row r = grad_h . B and the free rate grad_h . v0

Results are written incrementally to the output file so a partial run is still
usable.
"""

import json
import sys

import jax
import jax.numpy as jnp
import numpy as np

import q2cbf as C
import single_qp as S
import states as ST

ART = C.load_weights("artifacts", "artifacts/q/manifest.json")
ST.prepare(ART)
MODEL = "artifacts/model_env0_diag_nocylbox.mjb"
DELTAS = [0.02, 0.01, 0.004, 0.002, 0.001]
EPS_LIST = [1e-4, 1e-3, 1e-2]
PERTURB = [1e-3, 1e-2, 5e-2, 2e-1]
KAPPA = 10.0
C_THRESH = float(np.median(ST.REF["q_value"]))
rng = np.random.default_rng(7)
DIRS = rng.normal(size=(4, 12))
DIRS /= np.linalg.norm(DIRS, axis=1, keepdims=True)
STATE_NAMES = [f"t{t}" for t in ST.STATES] + ["stand", "satfull"]
EYE = jnp.eye(12, dtype=jnp.float64)


def get_state(name):
    if name.startswith("t"):
        return ST.from_rollout(int(name[1:]))
    return ST.probe(name)


def main(out_path):
    barrier = S.Barrier(ART, C_THRESH)
    full_model, _ = C.build_model(MODEL, C.CTRL_DT)
    full_step = jax.jit(lambda xx, uu: S.step_full(full_model, ART, xx, uu))
    full_vm = jax.jit(jax.vmap(full_step, in_axes=(None, 0)))
    h_vm = jax.jit(jax.vmap(barrier.h))
    out = {"delta": DELTAS, "kappa": KAPPA, "c": C_THRESH, "states": {}}
    for delta in DELTAS:
        model = S.PredictionModel.build(MODEL, ART, delta)
        vb = jax.jit(jax.vmap(model.v, in_axes=(None, 0)))
        jac = jax.jit(jax.jacfwd(model.v, argnums=1))
        grad_f = jax.jit(barrier.grad)
        per_state = {}
        for name in STATE_NAMES:
            x = get_state(name)
            a0 = C.policy(ART, S.obs_of(x, ART))
            v0 = model.v(x, a0)
            B = jac(x, a0)
            grad = grad_f(x)
            h = float(barrier.h(x))

            plus = jnp.concatenate([a0[None, :] + eps * EYE for eps in EPS_LIST])
            minus = jnp.concatenate([a0[None, :] - eps * EYE for eps in EPS_LIST])
            vp = np.asarray(jax.block_until_ready(vb(x, plus)))
            vm = np.asarray(jax.block_until_ready(vb(x, minus)))
            Bn = np.asarray(B)
            fd_err = {}
            for k, eps in enumerate(EPS_LIST):
                Bfd = (vp[k * 12 : (k + 1) * 12] - vm[k * 12 : (k + 1) * 12]) / (
                    2 * eps
                )
                fd_err[str(eps)] = float(np.max(np.abs(Bfd.T - Bn)))

            pert = jnp.concatenate([a0[None, :] + d * DIRS for d in PERTURB])
            va = np.asarray(jax.block_until_ready(vb(x, pert)))
            vlin = (
                np.asarray(v0)[None, :] + (Bn @ (np.asarray(pert) - np.asarray(a0)).T).T
            )
            rate_a = va @ np.asarray(grad)
            rate_lin = vlin @ np.asarray(grad)
            xs = full_vm(x, pert)
            h_small = np.asarray(jax.block_until_ready(h_vm(xs)))
            h_lin = h + float(delta) * rate_lin
            dv = np.abs(va - vlin)
            per_state[name] = {
                "h": h,
                "a_nom_absmax": float(np.max(np.abs(a0))),
                "v_pos_minus_qvel": float(
                    np.max(np.abs(np.asarray(v0)[0:3] - np.asarray(x.qvel)[0:3]))
                ),
                "v_rot_minus_qvel": float(
                    np.max(np.abs(np.asarray(v0)[3:6] - np.asarray(x.qvel)[3:6]))
                ),
                "v_joint_minus_qvel": float(
                    np.max(np.abs(np.asarray(v0)[6:18] - np.asarray(x.qvel)[6:18]))
                ),
                "v_accum_absmax": float(np.max(np.abs(np.asarray(v0)[18:36]))),
                "jac_fd_err": fd_err,
                "jac_norm": float(np.max(np.abs(Bn))),
                "jac_pos_block": float(np.max(np.abs(Bn[0:18]))),
                "jac_vel_block": float(np.max(np.abs(Bn[18:36]))),
                "row_norm": float(np.linalg.norm(np.asarray(grad) @ Bn)),
                "rate0": float(np.asarray(grad) @ np.asarray(v0)),
                "v_abs_err_by_pert": {
                    str(p): float(np.max(dv[i])) for i, p in enumerate(PERTURB)
                },
                "v_rel_err_by_pert": {
                    str(p): float(
                        np.linalg.norm(dv[i]) / max(np.linalg.norm(va[i]), 1e-12)
                    )
                    for i, p in enumerate(PERTURB)
                },
                "rate_err_by_pert": {
                    str(p): float(rate_a[i] - rate_lin[i])
                    for i, p in enumerate(PERTURB)
                },
                "h_small_err_by_pert": {
                    str(p): float(h_small[i] - h_lin[i]) for i, p in enumerate(PERTURB)
                },
                "h_small_change": {
                    str(p): float(h_small[i] - h) for i, p in enumerate(PERTURB)
                },
            }
            row_norm = np.linalg.norm(np.asarray(grad) @ Bn)
            vrel = per_state[name]["v_rel_err_by_pert"]
            print(f"  {delta} {name} h={h:+.4f} row={row_norm:.4f}")
            print(f"    fd={fd_err} vrel={vrel}")
        out["states"][str(delta)] = per_state
        json.dump(out, open(out_path, "w"), indent=1)
        print("delta", delta, "done", flush=True)
    print("wrote", out_path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/derivatives.json")
