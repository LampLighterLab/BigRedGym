"""State-probe experiment: one linearisation, one QP, then honest checks.

For each probe state, and for the chosen (delta, kappa, threshold, W, trust):

  nominal      a_nom = pi(obs(x))
  proposal     a_star from the single QP on the locally action-affine row
  accepted     a_star if finite, in box, linear row satisfied; else a_nom
  checks       linear residual, unlinearised small-step rate residual, full
               control-interval barrier change and set membership, action move

The full-interval check uses the *evaluation* model (timestep 0.02, the task's
decimation of 1), never the small-step model.
"""

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

import q2cbf as C
import single_qp as S
import states as ST

ART = C.load_weights("artifacts", "artifacts/q/manifest.json")
ST.prepare(ART)
MODEL_SMALL = "artifacts/model_env0_diag_nocylbox.mjb"


def build(art, delta, kappa, c, trust, lo, hi, solver_tol, max_iter):
    qp = S.QPSettings(
        W=jnp.eye(12, dtype=jnp.float64),
        lo=jnp.asarray(lo, jnp.float64),
        hi=jnp.asarray(hi, jnp.float64),
        trust=trust,
        solver_tol=solver_tol,
        max_iter=max_iter,
    )
    return S.SingleQPController.build(MODEL_SMALL, art, delta, c, kappa, qp)


def evaluate(ctl, full_step, names, states, art, rate_fn, h_fn):
    rows = {}
    lo = jnp.broadcast_to(jnp.asarray(ctl.qp.lo, jnp.float64), (12,))
    hi = jnp.broadcast_to(jnp.asarray(ctl.qp.hi, jnp.float64), (12,))
    for name in names:
        x = states[name]
        o = S.obs_of(x, art)
        a_nom = C.policy(art, o)
        h0 = float(ctl.barrier.h(x))
        a_out, diag = ctl.decide(x, a_nom)
        a_star = diag["a_star"]
        # unlinearised small-step rate at the chosen action
        rate_true = float(rate_fn(x, a_out))
        # unlinearised rate at the *proposal* as well (diagnostic, not accepted)
        rate_star = (
            float(rate_fn(x, a_star))
            if bool(jnp.all(jnp.isfinite(a_star)))
            else float("nan")
        )
        # full evaluation interval
        xs = full_step(x, a_out)
        xn = full_step(x, a_nom)
        h1 = float(h_fn(xs))
        h1_nom = float(h_fn(xn))
        # decompose the frozen-history mismatch
        h1_frozen = float(h_fn(xs._replace(u_prev=x.u_prev)))
        jump = h1 - h1_frozen
        h_immediate = float(h_fn(x._replace(u_prev=a_out)))
        h_immediate_nom = float(h_fn(x._replace(u_prev=a_nom)))
        # the CBF's own prediction over one full control interval, from the
        # locally affine rate at the executed action
        rate_lin_out = float(diag["rate0"] + diag["r"] @ (a_out - a_nom))
        # reference Q of the recorded successor for the rollout states
        rows[name] = {
            "h0": h0,
            "a_nom_absmax": float(jnp.max(jnp.abs(a_nom))),
            "a_out_absmax": float(jnp.max(jnp.abs(a_out))),
            "action_change_max": float(jnp.max(jnp.abs(a_out - a_nom))),
            "box_clip_change": float(jnp.max(jnp.abs(jnp.clip(a_nom, lo, hi) - a_nom))),
            "cbf_extra_change": float(
                jnp.max(jnp.abs(a_out - jnp.clip(a_nom, lo, hi)))
            ),
            "nominal_outside_box": bool(
                jnp.any(a_nom > hi + 1e-9) or jnp.any(a_nom < lo - 1e-9)
            ),
            "row_norm": float(diag["row_norm"]),
            "rate0": float(diag["rate0"]),
            "grad_norm": float(diag["grad_norm"]),
            "s": float(diag["s"]),
            "lin_res": float(diag["lin_res"]),
            "converged": int(diag["converged"]),
            "iters": int(diag["iters"]),
            "accepted": bool(diag["accepted"]),
            "finite": bool(diag["finite"]),
            "in_box": bool(diag["in_box"]),
            "rate_true": rate_true,
            "rate_true_residual": rate_true + float(ctl.kappa) * h0,
            "rate_star": rate_star,
            "rate_star_residual": rate_star + float(ctl.kappa) * h0,
            "h1": h1,
            "h1_nominal": h1_nom,
            "h1_minus_h0": h1 - h0,
            "h1_nominal_minus_h0": h1_nom - h0,
            "full_cond_exp": h1 - h0 * float(np.exp(-float(ctl.kappa) * C.CTRL_DT)),
            "full_cond_exp_nominal": h1_nom
            - h0 * float(np.exp(-float(ctl.kappa) * C.CTRL_DT)),
            "full_cond_euler": h1 - (h0 - float(ctl.kappa) * C.CTRL_DT * h0),
            "full_cond_exp_frozen": h1_frozen
            - h0 * float(np.exp(-float(ctl.kappa) * C.CTRL_DT)),
            "in_set_before": h0 >= 0.0,
            "in_set_after": h1 >= 0.0,
            "in_set_after_nominal": h1_nom >= 0.0,
            "h1_frozen_history": h1_frozen,
            "prev_target_jump": jump,
            "immediate_channel_jump": h_immediate - h0,
            "immediate_channel_jump_nominal": h_immediate_nom - h0,
            "rate_lin_out": rate_lin_out,
            "h_pred_full_frozen": h0 + C.CTRL_DT * rate_lin_out,
            "h_pred_full_err_frozen": h1_frozen - (h0 + C.CTRL_DT * rate_lin_out),
        }
    return rows


def summarise(rows):
    n = len(rows)

    def frac(key):
        return sum(1 for r in rows.values() if r[key]) / n

    inside = {k: r for k, r in rows.items() if r["in_set_before"]}
    outside = {k: r for k, r in rows.items() if not r["in_set_before"]}

    def fr(sub, key):
        return (sum(1 for r in sub.values() if r[key]) / len(sub)) if sub else None

    return {
        "n": n,
        "accepted_frac": frac("accepted"),
        "finite_frac": frac("finite"),
        "in_box_frac": frac("in_box"),
        "qp_converged_frac": frac("converged"),
        "linear_row_ok_frac": sum(1 for r in rows.values() if r["lin_res"] >= -1e-7)
        / n,
        "true_small_rate_ok_frac": sum(
            1 for r in rows.values() if r["rate_true_residual"] >= -1e-9
        )
        / n,
        "full_cond_exp_frac": sum(
            1 for r in rows.values() if r["full_cond_exp"] >= -1e-9
        )
        / n,
        "full_cond_exp_nominal_frac": sum(
            1 for r in rows.values() if r["full_cond_exp_nominal"] >= -1e-9
        )
        / n,
        "set_membership_kept_frac": sum(
            1 for r in rows.values() if (not r["in_set_before"]) or r["in_set_after"]
        )
        / n,
        "set_membership_kept_nominal_frac": sum(
            1
            for r in rows.values()
            if (not r["in_set_before"]) or r["in_set_after_nominal"]
        )
        / n,
        "n_inside": len(inside),
        "n_outside": len(outside),
        "inside_linear_ok": fr(inside, "accepted"),
        "inside_full_ok": (
            sum(1 for r in inside.values() if r["full_cond_exp"] >= -1e-9) / len(inside)
        )
        if inside
        else None,
        "inside_full_ok_nominal": (
            sum(1 for r in inside.values() if r["full_cond_exp_nominal"] >= -1e-9)
            / len(inside)
        )
        if inside
        else None,
        "outside_full_ok": (
            sum(1 for r in outside.values() if r["full_cond_exp"] >= -1e-9)
            / len(outside)
        )
        if outside
        else None,
        "local_pass_true_fail": sum(
            1
            for r in rows.values()
            if r["lin_res"] >= -1e-7 and r["full_cond_exp"] < -1e-9
        ),
        "local_pass_set_fail": sum(
            1
            for r in rows.values()
            if r["lin_res"] >= -1e-7 and r["in_set_before"] and not r["in_set_after"]
        ),
        "mean_action_change": float(
            np.mean([r["action_change_max"] for r in rows.values()])
        ),
        "max_action_change": float(
            np.max([r["action_change_max"] for r in rows.values()])
        ),
        "max_row_norm": float(np.max([r["row_norm"] for r in rows.values()])),
        "median_abs_s": float(np.median([abs(r["s"]) for r in rows.values()])),
        "mean_abs_prev_target_jump": float(
            np.mean([abs(r["prev_target_jump"]) for r in rows.values()])
        ),
        "max_abs_prev_target_jump": float(
            np.max([abs(r["prev_target_jump"]) for r in rows.values()])
        ),
        "mean_abs_immediate_channel_jump": float(
            np.mean([abs(r["immediate_channel_jump"]) for r in rows.values()])
        ),
        "max_abs_immediate_channel_jump": float(
            np.max([abs(r["immediate_channel_jump"]) for r in rows.values()])
        ),
        "mean_h_drop_from_filter": float(
            np.mean([r["h1"] - r["h1_nominal"] for r in rows.values()])
        ),
        "median_abs_full_pred_err_frozen": float(
            np.median([abs(r["h_pred_full_err_frozen"]) for r in rows.values()])
        ),
        "max_abs_full_pred_err_frozen": float(
            np.max([abs(r["h_pred_full_err_frozen"]) for r in rows.values()])
        ),
        "full_cond_exp_frozen_frac": sum(
            1 for r in rows.values() if r["full_cond_exp_frozen"] >= -1e-9
        )
        / n,
        "local_pass_frozen_fail": sum(
            1
            for r in rows.values()
            if r["lin_res"] >= -1e-7 and r["full_cond_exp_frozen"] < -1e-9
        ),
        "local_pass_true_small_rate_fail": sum(
            1
            for r in rows.values()
            if r["lin_res"] >= -1e-7 and r["rate_true_residual"] < -1e-9
        ),
        "fallback_count": sum(1 for r in rows.values() if not r["accepted"]),
        "nominal_outside_box_frac": float(
            np.mean([r["nominal_outside_box"] for r in rows.values()])
        ),
        "mean_box_clip_change": float(
            np.mean([r["box_clip_change"] for r in rows.values()])
        ),
        "mean_cbf_extra_change": float(
            np.mean([r["cbf_extra_change"] for r in rows.values()])
        ),
        "accepted_local_pass_true_fail": sum(
            1
            for r in rows.values()
            if r["accepted"] and r["lin_res"] >= -1e-7 and r["full_cond_exp"] < -1e-9
        ),
        "n_accepted": sum(1 for r in rows.values() if r["accepted"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=float, default=0.002)
    ap.add_argument("--kappa", type=float, default=10.0)
    ap.add_argument("--kappa-set", type=str, default="")
    ap.add_argument("--c-quantile", type=float, default=0.5)
    ap.add_argument("--trust", type=float, default=None)
    ap.add_argument("--lo", type=float, default=-2.0)
    ap.add_argument("--hi", type=float, default=2.0)
    ap.add_argument("--solver-tol", type=float, default=1e-6)
    ap.add_argument("--max-iter", type=int, default=30)
    ap.add_argument("--rollout", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    c = float(np.quantile(ST.REF["q_value"], args.c_quantile))
    names = [f"t{t}" for t in range(args.rollout)] + ["stand", "sat1", "satfull"]
    states = {
        n: (ST.from_rollout(int(n[1:])) if n.startswith("t") else ST.probe(n))
        for n in names
    }
    full_model, _ = C.build_model(MODEL_SMALL, C.CTRL_DT)
    full_step = jax.jit(lambda x, u: S.step_full(full_model, ART, x, u))

    kappas = (
        [float(k) for k in args.kappa_set.split(",")]
        if args.kappa_set
        else [args.kappa]
    )
    out = {"args": vars(args), "c": c, "results": {}}
    for kap in kappas:
        ctl = build(
            ART,
            args.delta,
            kap,
            c,
            args.trust,
            args.lo,
            args.hi,
            args.solver_tol,
            args.max_iter,
        )
        rate_fn = jax.jit(lambda xx, uu: ctl.barrier.grad(xx) @ ctl.model.v(xx, uu))
        h_fn = jax.jit(ctl.barrier.h)
        rows = evaluate(ctl, full_step, names, states, ART, rate_fn, h_fn)
        out["results"][str(kap)] = {"summary": summarise(rows), "rows": rows}
        print(
            kap, json.dumps(out["results"][str(kap)]["summary"], indent=1), flush=True
        )
    json.dump(out, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
