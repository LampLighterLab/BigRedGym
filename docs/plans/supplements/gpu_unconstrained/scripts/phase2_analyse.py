"""Phase-2 grid analysis: 16 arms x 3 seeds, 1000-step closed loop.

Separates the two things that can make a small-m intervention felt over 20 s:
a sustained systematic offset (bias) and per-step jitter (chatter), and reports
residual/retention, locomotion blocks, and the phase-2 outcome class per episode.
"""
import glob
import json
import re

import numpy as np

BLOCKS = [(0, 200), (200, 400), (400, 600), (600, 800), (800, 1000)]


def streaks(flags):
    best = cur = runs = 0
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


def metrics(ep, n_max=1000):
    r = ep["rows"]
    n = len(r)
    h = np.array([x["h"] for x in r])
    b = np.array([x["b"] for x in r])
    c = np.array([x["c"] for x in r])
    vx = np.array([x["vx"] for x in r])
    z = np.array([x["height"] for x in r])
    dc = np.array([x["action_change"] for x in r])
    sat = np.array([x["sat"] for x in r])
    ok = (b >= 0) & (c >= 0)
    off = np.array([x.get("a_off", [np.nan] * 12) for x in r], dtype=float)
    entry = int(np.argmax(ok)) if ok.any() else -1
    # bias: the time-average offset (what compounds through the dynamics)
    # chatter: per-step departure from that average (does not compound)
    bias_vec = np.nanmean(off, axis=0) if np.isfinite(off).any() else np.zeros(12)
    bias = float(np.linalg.norm(bias_vec))
    chatter = float(np.nanmean(np.linalg.norm(off - bias_vec, axis=1))) if np.isfinite(off).any() else 0.0
    return {
        "steps": n,
        "terminated": bool(ep["terminated"]),
        "entry": entry,
        "in_set": float(ok.mean()),
        "b_ok": float((b >= 0).mean()),
        "c_ok": float((c >= 0).mean()),
        "minres_med": float(np.median(np.minimum(b, c))),
        "longest": streaks(ok.tolist())[0],
        "exits": int(ep["set_exits"]),
        "h_start": float(h[0]),
        "h_end": float(h[-1]),
        "h_min": float(h.min()),
        "h_med": float(np.median(h)),
        "vx_blocks": [round(float(vx[a:min(b_, n)].mean()), 2) for a, b_ in BLOCKS if a < n],
        "vx_end": float(vx[-100:].mean()),
        "band": float(ep["in_band_frac"]),
        "z_mean": float(z.mean()),
        "move_mean": float(dc.mean()),
        "move_max": float(dc.max()),
        "sat_mean": float(sat.mean()),
        "sat_max": float(sat.max()),
        "bias": bias,
        "chatter": chatter,
        "bias_vx_signed": float(np.dot(bias_vec, np.ones(12)) / np.sqrt(12)),
        "fallbacks": int(ep["fallbacks"]),
    }


def cls(m, nom):
    """Phase-2 outcome class against the matched nominal episode."""
    if m["terminated"]:
        return "2a crash"
    gain = m["in_set"] - nom["in_set"]
    loss = m["vx_end"] - nom["vx_end"]
    if gain > 0.05 and loss > -0.10:
        return "2c+ kept"       # safety up, performance kept
    if gain > 0.05:
        return "2c- damaged"    # safety up, performance down
    if abs(gain) <= 0.05 and loss > -0.10:
        return "2b no-op"
    if abs(gain) <= 0.05:
        return "cost, no gain"
    return "safety down"


def main():
    arms = {}
    for path in sorted(glob.glob("results/phase2_mb*.json")):
        tag = re.sub(r"^results/phase2_|\.json$", "", path)
        d = json.load(open(path))
        arms[tag] = (d["args"], {k: metrics(e) for k, e in d["episodes"].items()})

    # nominal reference pooled over all 16 arms (48 episodes, same 3 snapshots)
    nom = {}
    for tag, (a, eps) in arms.items():
        for name, m in eps.items():
            if name.endswith("_nominal"):
                nom.setdefault(name, []).append(m)
    nom_mean = {k: {f: float(np.mean([x[f] for x in v])) for f in
                    ("in_set", "c_ok", "vx_end", "band", "h_end", "exits")}
                for k, v in nom.items()}
    print("=== nominal reference (pooled over 48 episodes; spread = max-min)")
    for k in sorted(nom_mean):
        sp = {f: max(x[f] for x in nom[k]) - min(x[f] for x in nom[k])
              for f in ("in_set", "vx_end", "band")}
        print(f"  {k:16s} in_set {nom_mean[k]['in_set']:.2f} c_ok {nom_mean[k]['c_ok']:.2f} "
              f"vx_end {nom_mean[k]['vx_end']:+.2f} band {nom_mean[k]['band']:.2f} "
              f"h_end {nom_mean[k]['h_end']:+.2f}  spread in_set {sp['in_set']:.2f} vx {sp['vx_end']:.2f}")

    print()
    print("| mb | mc | beta | lr | seed | steps | term | in-set | longest | entry | c ok | "
          "min(b,c) med | vx blocks (0-200..800-1000) | band | move mean/max | bias / chatter | class |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for tag, (a, eps) in arms.items():
        for name in sorted(eps):
            if not name.endswith("_filtered"):
                continue
            m = eps[name]
            n = eps[name.replace("_filtered", "_nominal")]
            k = cls(m, n)
            seed = name.split("_")[0].replace("seed", "")
            rows.append((a["m_b"], a["m_c"], a["beta"], a["lr"], int(seed), m, k))
            print(f"| {a['m_b']:g} | {a['m_c']:g} | {a['beta']:g} | {a['lr']:g} | {seed} | "
                  f"{m['steps']} | {'**T**' if m['terminated'] else '-'} | {m['in_set']:.2f} | "
                  f"{m['longest']} | {m['entry']} | {m['c_ok']:.2f} | {m['minres_med']:+.2f} | "
                  f"{m['vx_blocks']} | {m['band']:.2f} | {m['move_mean']:.2f}/{m['move_max']:.1f} | "
                  f"{m['bias']:.2f}/{m['chatter']:.2f} | {k} |")

    print()
    print("=== per cell, averaged over the 3 seeds")
    print("| mb | mc | beta | lr | in-set | gain vs nom | vx_end | dvx vs nom | band | "
          "move | bias | chatter | crashes | classes |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    cells = {}
    for mb, mc, beta, lr, seed, m, k in rows:
        cells.setdefault((mb, mc, beta, lr), []).append((m, k))
    for key in sorted(cells):
        v = cells[key]
        ms = [x[0] for x in v]
        nom_v = [nom_mean[f"seed{s}_nominal"]["vx_end"] for s in (0, 1, 2)
                 if f"seed{s}_nominal" in nom_mean]
        inset = float(np.mean([m["in_set"] for m in ms]))
        vxe = float(np.mean([m["vx_end"] for m in ms]))
        print(f"| {key[0]:g} | {key[1]:g} | {key[2]:g} | {key[3]:g} | {inset:.2f} | "
              f"{inset - nom_mean['seed0_nominal']['in_set']:+.2f} | {vxe:+.2f} | "
              f"{vxe - float(np.mean(nom_v)):+.2f} | {np.mean([m['band'] for m in ms]):.2f} | "
              f"{np.mean([m['move_mean'] for m in ms]):.2f} | "
              f"{np.mean([m['bias'] for m in ms]):.2f} | "
              f"{np.mean([m['chatter'] for m in ms]):.2f} | "
              f"{sum(m['terminated'] for m in ms)} | "
              f"{', '.join(sorted(x[1] for x in v))} |")

    json.dump({"nominal": nom_mean,
               "cells": {f"mb{k[0]}_mc{k[1]}_b{k[2]}_lr{k[3]}":
                         {"in_set": float(np.mean([m["in_set"] for m, _ in v])),
                          "vx_end": float(np.mean([m["vx_end"] for m, _ in v])),
                          "bias": float(np.mean([m["bias"] for m, _ in v])),
                          "chatter": float(np.mean([m["chatter"] for m, _ in v])),
                          "classes": [c for _, c in v]}
                         for k, v in cells.items()}},
              open("results/phase2_summary.json", "w"), indent=1)
    print("\nWROTE results/phase2_summary.json")


if __name__ == "__main__":
    main()
