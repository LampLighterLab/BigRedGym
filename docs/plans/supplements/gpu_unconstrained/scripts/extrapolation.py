"""How far outside the recorded action distribution does the optimiser move?

The critic was fitted on transitions produced by the policy, so actions far from
that distribution are critic extrapolation, not evidence.  The reference action
range is the recorded rollout's per-joint min/max and standard deviation.  We
report the nominal action's own position relative to that range separately, so
"the policy is already outside the recorded range on this state" is not
confused with "the optimiser pushed the action out".

Writes per-state nominal and optimized action vectors plus the aggregate
fractions.
"""

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

import q2cbf as C
import states as ST
import uncon as U

MODEL = "artifacts/model_env0_diag_nocylbox.mjb"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="adam")
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--m", type=float, default=10.0)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--theta-q", type=float, default=0.5)
    ap.add_argument("--theta", type=float, default=None)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    art = C.load_weights("artifacts", "artifacts/q/manifest.json")
    theta = (
        float(args.theta) if args.theta is not None
        else float(np.quantile(ST.REF["q_value"], args.theta_q))
    )
    cfg = {"theta": theta, "beta": args.beta, "m": args.m, "tau": args.tau}
    ctl = U.build(
        MODEL, art, cfg, kind=args.kind, lr=args.lr, updates=args.k, diagnostics="full"
    )
    states, cat = ST.bank(art)

    ref_a = np.asarray(ST.REF["action"])  # (100, 12) policy units
    lo, hi = ref_a.min(axis=0), ref_a.max(axis=0)
    mu, sd = ref_a.mean(axis=0), ref_a.std(axis=0) + 1e-9

    rows = {}
    for n, x in states.items():
        a0 = np.asarray(C.policy(art, U.obs_of(x, art)))
        a_out, d = ctl.decide(x)
        a_out = np.asarray(a_out)
        rows[n] = {
            "category": cat[n],
            "a0": a0.tolist(),
            "a_out": a_out.tolist(),
            "out0_lo": float(np.mean(a0 < lo)),
            "out0_hi": float(np.mean(a0 > hi)),
            "out_lo": float(np.mean(a_out < lo)),
            "out_hi": float(np.mean(a_out > hi)),
            "max_sd0": float(np.max(np.abs(a0 - mu) / sd)),
            "max_sd": float(np.max(np.abs(a_out - mu) / sd)),
            "amax0": float(np.max(np.abs(a0))),
            "amax": float(np.max(np.abs(a_out))),
            "dc": float(d["action_change"]),
            "b0": float(d["b0"]),
            "b": float(d["b"]),
            "c0": float(d["c0"]),
            "c": float(d["c"]),
        }

    def agg(sub):
        r = list(sub.values())
        return {
            "n": len(r),
            "nominal_outside_range_frac": float(
                np.mean([v["out0_lo"] + v["out0_hi"] for v in r])
            ),
            "optimized_outside_range_frac": float(
                np.mean([v["out_lo"] + v["out_hi"] for v in r])
            ),
            "mean_max_sd_nominal": float(np.mean([v["max_sd0"] for v in r])),
            "mean_max_sd_optimized": float(np.mean([v["max_sd"] for v in r])),
            "max_max_sd_optimized": float(np.max([v["max_sd"] for v in r])),
            "max_amax_nominal": float(np.max([v["amax0"] for v in r])),
            "max_amax_optimized": float(np.max([v["amax"] for v in r])),
            "mean_dc": float(np.mean([v["dc"] for v in r])),
            "states_returned_to_set": int(
                sum(1 for v in r
                    if not (v["b0"] >= 0 and v["c0"] >= 0)
                    and (v["b"] >= 0 and v["c"] >= 0))
            ),
            "states_left_set": int(
                sum(1 for v in r
                    if (v["b0"] >= 0 and v["c0"] >= 0)
                    and not (v["b"] >= 0 and v["c"] >= 0))
            ),
        }

    out = {
        "args": vars(args),
        "theta": theta,
        "settings": cfg | {"kind": args.kind, "lr": args.lr, "k": args.k},
        "reference_action_range": {
            "joint_min": lo.tolist(),
            "joint_max": hi.tolist(),
            "joint_mean": mu.tolist(),
            "joint_std": sd.tolist(),
        },
        "summary": agg(rows),
        "rows": rows,
    }
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps(out["summary"], indent=1), flush=True)


if __name__ == "__main__":
    main()
