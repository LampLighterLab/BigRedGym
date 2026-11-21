"""Pick the best tuning-stage setting from the sweep JSONs.

Selection order (declared before seeing the held-out split):
  1. highest fraction of tuning states with both residuals non-negative,
  2. then highest mean of min(b, c) on tuning states,
  3. then smallest mean action move,
  4. then lowest decision latency.
Only the tuning split is used; held-out states are never consulted here.
"""

import glob
import json
import sys


def key(d):
    s = d["summary_tune"]
    return (
        -round(s["both_ok_frac"], 6),
        -round(s["mean_min_residual"], 6),
        round(s["mean_action_change"], 6),
        d.get("decision_ms_p50") or 1e9,
    )


def main(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no files matching {pattern}")
    best = None
    for p in files:
        d = json.load(open(p))
        k = key(d)
        if best is None or k < best[0]:
            best = (k, p, d)
    d = best[2]
    print(json.dumps({"file": best[1], "setting": d["setting"],
                      "tune": d["summary_tune"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/stage1_*.json")
