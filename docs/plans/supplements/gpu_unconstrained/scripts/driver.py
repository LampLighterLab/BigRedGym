"""Sequential driver for stages 2-4 of the parameter exploration.

Stage 1 (learning rate) is run by ``stage1.sh``.  This driver reads the results
of each stage, selects the best setting on the *tuning* split only, and runs the
next stage with it:

  stage 2  penalty weight m and smoothing tau, at the selected learning rate
  stage 3  beta and theta at the selected (lr, m, tau)
  stage 4  update budget K in 1, 2, 4, 8 over the whole probe bank, for both
           solvers at their selected settings

Existing output files are skipped, so the driver is restartable.
"""

import glob
import json
import os
import subprocess
import sys

PY = "env/bin/python"


def best_setting(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    best = None
    for p in files:
        d = json.load(open(p))
        s = d["summary_tune"]
        key = (
            -round(s["both_ok_frac"], 6),
            -round(s["mean_min_residual"], 6),
            round(s["mean_action_change"], 6),
        )
        if best is None or key < best[0]:
            best = (key, p, d)
    return best[2], best[1]


def run(tag, args):
    out = f"results/{tag}.json"
    if os.path.exists(out) and os.path.getsize(out) > 0:
        print(f"skip {tag}", flush=True)
        return
    cmd = [PY, "-u", "scripts/sweep.py"] + args + ["--out", out]
    log = f"results/log_{tag}.txt"
    print("run", tag, flush=True)
    with open(log, "w") as fh:
        subprocess.run(cmd, check=False, stdout=fh, stderr=subprocess.STDOUT)
    if os.path.exists(out):
        d = json.load(open(out))
        s = d["summary_all"]
        print(
            tag,
            f"both {s['both_ok_before_frac']:.2f}->{s['both_ok_frac']:.2f} "
            f"minres {s['mean_min_residual']:.3f} dc {s['mean_action_change']:.3f}",
            flush=True,
        )
    else:
        print("FAILED", tag, flush=True)


def main():
    # --- stage 2 ---------------------------------------------------------
    for kind in ("adam", "sgd"):
        pick, _ = best_setting(f"results/stage1_{kind}_*.json")
        if pick is None:
            print("no stage1 for", kind, flush=True)
            continue
        lr = pick["setting"]["lr"]
        for m in (1.0, 10.0, 100.0):
            for tau in (0.05, 0.1, 0.25):
                run(
                    f"stage2_{kind}_lr{lr}_m{m:g}_tau{tau:g}",
                    ["--kind", kind, "--lr", str(lr), "--m", str(m),
                     "--tau", str(tau), "--beta", "1.0", "--k", "4",
                     "--states", "tune"],
                )

    # --- stage 3 ---------------------------------------------------------
    for kind in ("adam", "sgd"):
        pick, _ = best_setting(f"results/stage2_{kind}_*.json")
        if pick is None:
            print("no stage2 for", kind, flush=True)
            continue
        st = pick["setting"]
        for beta in (0.5, 0.9, 1.0):
            for tq in (0.5, 0.75, 0.9):
                run(
                    f"stage3_{kind}_lr{st['lr']:g}_m{st['m']:g}"
                    f"_tau{st['tau']:g}_beta{beta:g}_tq{tq:g}",
                    ["--kind", kind, "--lr", str(st["lr"]),
                     "--m-b", str(st["m"]), "--m-c", str(st["m"]),
                     "--tau", str(st["tau"]), "--beta", str(beta),
                     "--theta-q", str(tq), "--k", "4", "--states", "tune"],
                )

    # --- stage 4 ---------------------------------------------------------
    for kind in ("adam", "sgd"):
        pick, _ = best_setting(f"results/stage3_{kind}_*.json")
        if pick is None:
            print("no stage3 for", kind, flush=True)
            continue
        st = pick["setting"]
        tq = pick["args"]["theta_q"]  # stage-3 records the quantile, not the value
        for k in (1, 2, 4, 8):
            run(
                f"stage4_{kind}_lr{st['lr']:g}_m{st['m']:g}_tau{st['tau']:g}"
                f"_beta{st['beta']:g}_tq{tq:g}_k{k}",
                ["--kind", kind, "--lr", str(st["lr"]),
                     "--m-b", str(st["m"]), "--m-c", str(st["m"]),
                 "--tau", str(st["tau"]), "--beta", str(st["beta"]),
                 "--theta-q", str(tq), "--k", str(k),
                 "--states", "all"],
            )
    print("DRIVER_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
