"""One solver setting over the probe-state bank.

For every state: nominal action, fixed-budget Adam or GD, then honest checks of
the resulting residuals and action.  The successor map used in the objective is
the full control interval of the diagnostic MJX model, so predicted and
"actual full-step" residuals on that model coincide by construction; the
independent backends are checked in ``cpu_check.py`` and ``closed_loop.py``.

Output JSON contains per-state rows plus a summary over the declared tuning
split (rollout t < 50) and the held-out remainder.
"""

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

import q2cbf as C
import states as ST
import uncon as U

MODEL = "artifacts/model_env0_diag_nocylbox.mjb"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="adam", choices=["adam", "sgd"])
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--m", type=float, default=10.0)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--theta-q", type=float, default=0.5,
                    help="quantile of rollout Q(obs,pi(obs)) used as theta")
    ap.add_argument("--theta", type=float, default=None)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--states", default="all", choices=["all", "tune"])
    ap.add_argument("--trust-r", type=float, default=None,
                    help="radius on the normalised RMS correction, in sigma")
    ap.add_argument("--trust-lambda", type=float, default=None)
    ap.add_argument("--trust-form", default="hinge", choices=["hinge", "log"])
    ap.add_argument("--m-b", type=float, default=None,
                    help="penalty weight on b; defaults to --m")
    ap.add_argument("--m-c", type=float, default=None,
                    help="penalty weight on c; defaults to --m")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    art = C.load_weights("artifacts", "artifacts/q/manifest.json")
    theta = (
        float(args.theta)
        if args.theta is not None
        else float(np.quantile(ST.REF["q_value"], args.theta_q))
    )
    trust = None
    if args.trust_r is not None:
        if args.trust_lambda is None:
            raise SystemExit("--trust-r requires --trust-lambda")
        trust = (args.trust_form, args.trust_r, args.trust_lambda)
    m_b = args.m if args.m_b is None else args.m_b
    m_c = args.m if args.m_c is None else args.m_c
    cfg = {"theta": theta, "beta": args.beta, "m_b": m_b, "m_c": m_c,
           "tau": args.tau, "trust": trust}
    model, _ = C.build_model(MODEL, C.CTRL_DT)
    ctl = U.Controller(
        art, model, cfg, kind=args.kind, lr=args.lr, updates=args.k,
        diagnostics="full",
    )

    states, cat = ST.bank(art)
    names = list(states)
    tune, held = ST.tuning_mask(names)
    if args.states == "tune":
        names = tune

    t_compile = time.perf_counter()
    x0 = states[names[0]]
    a, _ = ctl.decide(x0)
    jax.block_until_ready(a)
    compile_s = time.perf_counter() - t_compile

    rows = {}
    lat = []
    for n in names:
        x = states[n]
        t0 = time.perf_counter()
        a_out, d = ctl.decide(x)
        jax.block_until_ready(a_out)
        lat.append(1e3 * (time.perf_counter() - t0))
        d = {k: np.asarray(v) for k, v in d.items()}
        b, c = float(d["b"]), float(d["c"])
        b0, c0 = float(d["b0"]), float(d["c0"])
        rows[n] = {
            "category": cat[n],
            "b0": b0,
            "c0": c0,
            "h0": float(d["h0"]),
            "q0": float(d["q0"]),
            "b": b,
            "c": c,
            "h_next": float(d["h_next"]),
            "q": float(d["q"]),
            "loss0": float(d["loss0"]),
            "loss": float(d["loss"]),
            "losses": [float(v) for v in d["losses"]],
            "pb": float(d["pb"]),
            "pc": float(d["pc"]),
            "action_change": float(d["action_change"]),
            "trust_rms": float(d["trust_rms"]),
            "trust_max": float(d["trust_max"]),
            "a0_max": float(d["a0_max"]),
            "a_max": float(d["a_max"]),
            "grad_norm0": float(d["grad_norm0"]),
            "grad_norm": float(d["grad_norm"]),
            "sat0": float(d["sat_frac0"]),
            "sat": float(d["sat_frac"]),
            "fallback": bool(d["fallback"]),
            "b_ok_before": b0 >= 0.0,
            "c_ok_before": c0 >= 0.0,
            "b_ok": b >= 0.0,
            "c_ok": c >= 0.0,
            "both_ok": (b >= 0.0) and (c >= 0.0),
            "both_ok_before": (b0 >= 0.0) and (c0 >= 0.0),
        }

    def summary(sub):
        if not sub:
            return None
        r = list(sub.values())
        return {
            "n": len(r),
            "both_ok_before_frac": float(np.mean([v["both_ok_before"] for v in r])),
            "both_ok_frac": float(np.mean([v["both_ok"] for v in r])),
            "b_ok_frac": float(np.mean([v["b_ok"] for v in r])),
            "c_ok_frac": float(np.mean([v["c_ok"] for v in r])),
            "c_ok_before_frac": float(np.mean([v["c_ok_before"] for v in r])),
            "mean_min_residual": float(np.mean([min(v["b"], v["c"]) for v in r])),
            "mean_min_residual_before": float(
                np.mean([min(v["b0"], v["c0"]) for v in r])
            ),
            "mean_loss": float(np.mean([v["loss"] for v in r])),
            "mean_loss0": float(np.mean([v["loss0"] for v in r])),
            "mean_action_change": float(np.mean([v["action_change"] for v in r])),
            "max_action_change": float(np.max([v["action_change"] for v in r])),
            "mean_amax": float(np.mean([v["a_max"] for v in r])),
            "max_amax": float(np.max([v["a_max"] for v in r])),
            "mean_sat": float(np.mean([v["sat"] for v in r])),
            "max_sat": float(np.max([v["sat"] for v in r])),
            "fallbacks": int(np.sum([v["fallback"] for v in r])),
            "mean_grad_norm": float(np.mean([v["grad_norm"] for v in r])),
            "loss_worse_frac": float(np.mean([v["loss"] > v["loss0"] for v in r])),
            "loss_down_both_up_frac": float(
                np.mean(
                    [
                        (v["loss"] < v["loss0"])
                        and v["b"] > v["b0"]
                        and v["c"] > v["c0"]
                        for v in r
                    ]
                )
            ),
            "loss_down_one_down_frac": float(
                np.mean(
                    [
                        (v["loss"] < v["loss0"])
                        and (
                            (v["b"] < v["b0"] and v["b"] < 0.0)
                            or (v["c"] < v["c0"] and v["c"] < 0.0)
                        )
                        for v in r
                    ]
                )
            ),
        }

    out = {
        "args": vars(args),
        "theta": theta,
        "setting": dict(cfg, kind=args.kind, lr=args.lr, k=args.k),
        "compile_s": compile_s,
        "decision_ms_p50": float(np.percentile(lat, 50)),
        "decision_ms_p95": float(np.percentile(lat, 95)),
        "decision_ms_max": float(np.max(lat)),
        "summary_all": summary(rows),
        "summary_tune": summary({k: v for k, v in rows.items() if k in tune}),
        "summary_held": summary({k: v for k, v in rows.items() if k in held}),
        "rows": rows,
    }
    json.dump(out, open(args.out, "w"), indent=1)
    print(
        json.dumps(
            {
                "setting": out["setting"],
                "theta": theta,
                "compile_s": compile_s,
                "decision_ms_p50": out["decision_ms_p50"],
                "summary_all": {k: round(v, 4) if isinstance(v, float) else v
                                for k, v in out["summary_all"].items()},
            },
            indent=1,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
