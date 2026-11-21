"""Long-horizon closed-loop analysis: does the controller bring the robot into
the return set and keep it there, or only improve single steps?

Reads results/long_*.json (written by closed_loop.py --steps 1000) and prints a
markdown table plus a JSON summary in results/long_summary.json.
"""
import glob
import json

import numpy as np

P = "results/long_*.json"


def streaks(flags):
    """Longest run of True and the number of runs, in steps."""
    best = cur = 0
    runs = 0
    for f in flags:
        if f:
            cur += 1
            best = max(best, cur)
        else:
            if cur:
                runs += 1
            cur = 0
    if cur:
        runs += 1
    return best, runs


def analyse(ep):
    r = ep["rows"]
    n = len(r)
    h = np.array([x["h"] for x in r])
    vx = np.array([x["vx"] for x in r])
    z = np.array([x["height"] for x in r])
    dc = np.array([x["action_change"] for x in r])
    sat = np.array([x["sat"] for x in r])
    bc = np.array([min(x["b"], x["c"]) >= 0.0 for x in r])
    entry = int(np.argmax(bc)) if bc.any() else -1
    after = bc[entry:] if entry >= 0 else np.zeros(1, dtype=bool)
    best_run, _runs = streaks(bc.tolist())
    # trajectory samples at a fixed grid of steps
    grid = [i for i in (0, 25, 50, 100, 200, 400, 700, 999) if i < n]
    return {
        "steps": n,
        "terminated": bool(ep["terminated"]),
        "h_entry_step": entry,
        "in_set_frac": float(bc.mean()),
        "in_set_frac_after_entry": float(after.mean()) if entry >= 0 else 0.0,
        "longest_run_in_set": int(best_run),
        "set_exits": int(ep["set_exits"]),
        "c_ok_frac": float(ep["c_ok_frac"]),
        "b_ok_frac": float(ep["b_ok_frac"]),
        "h_start": float(h[0]),
        "h_end": float(h[-1]),
        "h_traj": {str(i): round(float(h[i]), 2) for i in grid},
        "h_min": float(h.min()),
        "vx_first100": float(vx[: min(100, n)].mean()),
        "vx_last100": float(vx[-min(100, n):].mean()),
        "height_mean": float(z.mean()),
        "in_band_frac": float(ep["in_band_frac"]),
        "move_mean": float(dc.mean()),
        "move_max": float(dc.max()),
        "sat_mean": float(sat.mean()),
        "sat_max": float(sat.max()),
        "fallbacks": int(ep["fallbacks"]),
        "latency_p50": float(ep["latency_p50"]) if ep["latency_p50"] else 0.0,
    }


def main():
    rows = {}
    for path in sorted(glob.glob(P)):
        d = json.load(open(path))
        tag = path.replace("results/long_", "").replace(".json", "")
        rows[tag] = {name: analyse(ep) for name, ep in d["episodes"].items()}
        rows[tag]["_args"] = d["args"]

    print("| run | seed | steps | term | h start -> end | entry step | in-set "
          "frac (after entry) | longest run | exits | c ok | vx first->last | move mean/max |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for tag, per in rows.items():
        for name, a in per.items():
            if name.startswith("_"):
                continue
            seed = name.split("_")[0].replace("seed", "")
            entry = a["h_entry_step"] if a["h_entry_step"] >= 0 else "never"
            print(
                f"| {tag} | {seed} | {a['steps']} | {'**yes**' if a['terminated'] else 'no'} | "
                f"{a['h_start']:+.2f} -> {a['h_end']:+.2f} | {entry} | "
                f"{a['in_set_frac']:.2f} ({a['in_set_frac_after_entry']:.2f}) | "
                f"{a['longest_run_in_set']} | {a['set_exits']} | {a['c_ok_frac']:.2f} | "
                f"{a['vx_first100']:+.2f} -> {a['vx_last100']:+.2f} | "
                f"{a['move_mean']:.2f} / {a['move_max']:.2f} |"
            )

    print()
    print("| run | seed | h trajectory (steps 0,25,50,100,200,400,700,999) |")
    print("|---|---|---|")
    for tag, per in rows.items():
        for name, a in per.items():
            if name.startswith("_"):
                continue
            seed = name.split("_")[0].replace("seed", "")
            print(f"| {tag} | {seed} | {a['h_traj']} |")

    json.dump(rows, open("results/long_summary.json", "w"), indent=1)
    print("\nWROTE results/long_summary.json")


if __name__ == "__main__":
    main()
