"""Merge the experiment JSONs into the report tables.

Reads ``results/stage*.json`` (sweeps), ``results/latency*.json``,
``results/cpu_check*.json`` and ``results/closed_loop*.json`` and writes
``results/tables.md``.  Nothing is recomputed; this only formats.
"""

import glob
import json
import os

import numpy as np

RES = "results"


def load(pattern):
    out = []
    for p in sorted(glob.glob(os.path.join(RES, pattern))):
        try:
            with open(p) as fh:
                out.append((os.path.basename(p), json.load(fh)))
        except json.JSONDecodeError:
            continue
    return out


def f(x, n=3):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{float(x):.{n}f}"


def sweep_table(files, title, cols=("both_ok", "min_res", "dc", "amax", "sat")):
    lines = [f"### {title}", ""]
    head = ["setting", "n", "both_ok before→after", "mean min(b,c) before→after"]
    if "dc" in cols:
        head.append("mean |Δa|")
    if "amax" in cols:
        head.append("mean |a|max")
    if "sat" in cols:
        head.append("sat frac")
    head += ["loss↓ both↑", "fallbacks"]
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|" + "---|" * len(head))
    for name, d in files:
        s = d["summary_all"]
        st = d["setting"]
        tag = f"{st['kind']} lr={st['lr']:g} m={st['m']:g} tau={st['tau']:g} " \
              f"beta={st['beta']:g} K={st['k']}"
        row = [
            tag,
            f(s["n"]),
            f"{f(s['both_ok_before_frac'])}→{f(s['both_ok_frac'])}",
            f"{f(s['mean_min_residual_before'])}→{f(s['mean_min_residual'])}",
        ]
        if "dc" in cols:
            row.append(f(s["mean_action_change"]))
        if "amax" in cols:
            row.append(f(s["mean_amax"]))
        if "sat" in cols:
            row.append(f(s["mean_sat"]))
        row += [f(s["loss_down_both_up_frac"]), f(s["fallbacks"])]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return lines


def split_table(files):
    lines = [
        "### Update budget: tuning vs held-out",
        "",
        "| setting | split | n | both ok before→after | c ok before→after | "
        "mean |Δa| | max |a| | sat frac | fallbacks |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, d in files:
        st = d["setting"]
        tag = f"{st['kind']} lr={st['lr']:g} m={st['m']:g} tau={st['tau']:g} K={st['k']}"
        for split in ("summary_tune", "summary_held", "summary_all"):
            s = d.get(split)
            if not s:
                continue
            lines.append(
                "| " + " | ".join([
                    tag,
                    split.replace("summary_", ""),
                    f(s["n"]),
                    f"{f(s['both_ok_before_frac'])}→{f(s['both_ok_frac'])}",
                    f"{f(s['c_ok_before_frac'])}→{f(s['c_ok_frac'])}",
                    f(s["mean_action_change"]),
                    f(s["mean_amax"]),
                    f(s["mean_sat"]),
                    f(s["fallbacks"]),
                ]) + " |"
            )
    lines.append("")
    return lines


def latency_table(files):
    lines = [
        "### Warmed decision latency (coexist env: Torch + Warp + JAX)",
        "",
        "| solver | K | decisions | p50 | p95 | max | >50 ms | compile s | "
        "readback p50 | model evals |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, d in files:
        a = d["args"]
        lines.append(
            "| " + " | ".join([
                a["kind"],
                f(a["k"]),
                f(d["n_decisions"]),
                f(d["p50_ms"], 1),
                f(d["p95_ms"], 1),
                f(d["max_ms"], 1),
                f(d["frac_over_50ms"]),
                f(d["compile_and_warm_s"], 0),
                f(d.get("with_diagnostics_readback_p50_ms"), 1),
                f(d["model_evals_per_decision"]),
            ]) + " |"
        )
    lines.append("")
    return lines


def stage_table(files):
    lines = [
        "### Per-stage p50 cost (ms, separately jitted, same inputs)",
        "",
        "| solver | K | convert | π(s) | grad eval | final terms | update only |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, d in files:
        s = d.get("stages_p50_ms", {})
        lines.append(
            "| " + " | ".join([
                d["args"]["kind"],
                f(d["args"]["k"]),
                f(s.get("convert"), 2),
                f(s.get("nominal"), 2),
                f(s.get("grad_eval"), 1),
                f(s.get("terms_final"), 1),
                f(s.get("update_only"), 2),
            ]) + " |"
        )
    lines.append("")
    return lines


def cpu_table(files):
    lines = [
        "### Successor prediction vs MuJoCo CPU (reference engine)",
        "",
        "| solver | K | n | max qpos parity | max qvel parity | max |b| err | "
        "max |c| err | both ok (cpu) after | both ok (cpu) nominal |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, d in files:
        s = d["summary"]
        st = d["settings"]
        lines.append(
            "| " + " | ".join([
                st["kind"],
                f(st["k"]),
                f(s["n"]),
                f"{s['max_qpos_parity']:.2e}",
                f"{s['max_qvel_parity']:.2e}",
                f"{s['max_err_b']:.2e}",
                f"{s['max_err_c']:.2e}",
                f(s["both_ok_cpu_frac"]),
                f(s["both_ok_cpu_nominal_frac"]),
            ]) + " |"
        )
    lines.append("")
    return lines


def closed_loop_table(files):
    lines = [
        "### Closed-loop episodes (MuJoCo Warp, one env, fixed command)",
        "",
        "| run | episode | steps | term | height mean/min | h start→end | "
        "set exits | c ok frac | mean |Δa| | max |Δa| | sat max | fallbacks | "
        "lat ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, d in files:
        st = d["settings"]
        tag = f"{st['kind']} lr={st['lr']:g} m={st['m']:g} tau={st['tau']:g} " \
              f"beta={st['beta']:g} K={st['k']}"
        for key, e in d["episodes"].items():
            lines.append(
                "| " + " | ".join([
                    tag,
                    key,
                    f(e["steps"]),
                    f(e["terminated"]),
                    f"{f(e['height_mean'])}/{f(e['height_min'])}",
                    f"{f(e['h_start'])}→{f(e['h_end'])}",
                    f(e["set_exits"]),
                    f(e["c_ok_frac"]),
                    f(e["action_change_mean"]),
                    f(e["action_change_max"]),
                    f(e["sat_max"]),
                    f(e["fallbacks"]),
                    f(e["latency_p50"], 1),
                ]) + " |"
            )
    lines.append("")
    return lines


def residue_table(files):
    """Rows for one setting: per-state residual and action table (worst cases)."""
    lines = []
    for name, d in files:
        rows = d["rows"]
        st = d["setting"]
        worst = sorted(rows.items(), key=lambda kv: kv[1]["c"])[:8]
        lines += [
            f"### Worst successor residual, {st['kind']} lr={st['lr']:g} "
            f"m={st['m']:g} tau={st['tau']:g} K={st['k']}",
            "",
            "| state | b before→after | c before→after | h_next | |Δa| | "
            "|a|max | sat before→after |",
            "|---|---|---|---|---|---|---|",
        ]
        for n, r in worst:
            lines.append(
                "| " + " | ".join([
                    n,
                    f"{f(r['b0'])}→{f(r['b'])}",
                    f"{f(r['c0'])}→{f(r['c'])}",
                    f(r["h_next"]),
                    f(r["action_change"]),
                    f(r["a_max"]),
                    f"{f(r['sat0'], 2)}→{f(r['sat'], 2)}",
                ]) + " |"
            )
        lines.append("")
    return lines


def main():
    s1 = load("stage1_*.json")
    s2 = load("stage2_*.json")
    s3 = load("stage3_*.json")
    s4 = load("stage4_*.json")
    lat = load("latency*.json")
    cpu = load("cpu_check*.json")
    cl = load("closed_loop*.json")
    lines = ["# Experiment tables", ""]
    if s1:
        lines += sweep_table(s1, "Stage 1 — learning rate (m=10, tau=0.1, "
                                 "beta=1, K=4, tuning states t<50)")
    if s2:
        lines += sweep_table(s2, "Stage 2 — penalty weight and smoothing "
                                 "(K=4, tuning states)")
    if s3:
        lines += sweep_table(s3, "Stage 3 — beta and theta (K=4, tuning states)")
    if s4:
        lines += split_table(s4)
        lines += residue_table([x for x in s4 if x[1]["setting"]["kind"] == "adam"][:1])
    if lat:
        lines += latency_table(lat)
        lines += stage_table(lat)
    if cpu:
        lines += cpu_table(cpu)
    if cl:
        lines += closed_loop_table(cl)
    text = "\n".join(lines) + "\n"
    open(os.path.join(RES, "tables.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
