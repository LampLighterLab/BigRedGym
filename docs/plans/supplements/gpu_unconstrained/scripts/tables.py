"""Build the markdown tables used by REPORT.md from the result JSONs.

Nothing here recomputes physics; it only formats recorded decisions.  Two
derived quantities deserve a word:

* ``gain_per_s``   = (both_ok_after - both_ok_before) / (p50 decision seconds)
* ``gain_per_eval``= the same divided by the model evaluations of one decision
                     (1 nominal + 12 per update + 1 final)
They are the "improvement per wall-clock and per model evaluation" comparison;
per-iteration numbers alone would flatter large K.
"""

import glob
import json
import os

R = "results"


def load(pattern):
    out = []
    for p in sorted(glob.glob(os.path.join(R, pattern))):
        try:
            out.append(json.load(open(p)))
        except json.JSONDecodeError:
            print(f"(skipping unreadable {p})")
    return out


def row_common(d):
    st, s = d["setting"], d["summary_all"]
    a = d.get("args", {})
    n = s["n"]
    evals = 1 + 12 * st["k"] + 1
    dt = (d.get("decision_ms_p50") or 0) / 1e3
    gain = s["both_ok_frac"] - s["both_ok_before_frac"]
    return dict(
        kind=st["kind"], lr=st["lr"],
        m=st["m"] if "m" in st else f'{st["m_b"]:g}/{st["m_c"]:g}',
        tau=st["tau"],
        beta=st["beta"], k=st["k"], theta=d["theta"], n=n,
        before=s["both_ok_before_frac"], after=s["both_ok_frac"],
        bok=s["b_ok_frac"], cok=s["c_ok_frac"],
        minres0=s["mean_min_residual_before"], minres=s["mean_min_residual"],
        dc=s["mean_action_change"], dcmax=s["max_action_change"],
        amax=s["mean_amax"], amaxmax=s["max_amax"],
        sat=s["mean_sat"], fb=s["fallbacks"],
        loss0=s["mean_loss0"], loss=s["mean_loss"],
        worse=s["loss_worse_frac"], both_up=s["loss_down_both_up_frac"],
        ms=d.get("decision_ms_p50"),
        gain_per_s=(gain / dt) if dt else None,
        gain_per_eval=gain / evals,
        evals=evals,
        tq=a.get("theta_q"),
    )


HEAD = (
    "| solver | lr | m | tau | beta | K | theta | n | both ok (tune) | b ok | c ok "
    "| min(b,c) | mean \\|da\\| | max \\|da\\| | mean \\|a\\|max | sat | fb "
    "| loss | loss up | both up | ms p50 | dfrac/s | dfrac/eval |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
)


def fmt_sweep(rows):
    out = [HEAD]
    for r in rows:
        out.append(
            "| {kind} | {lr:g} | {m:g} | {tau:g} | {beta:g} | {k} | {theta:.3f} "
            "| {n} | {before:.2f} -> {after:.2f} | {bok:.2f} | {cok:.2f} "
            "| {minres0:+.3f} -> {minres:+.3f} | {dc:.3f} | {dcmax:.2f} "
            "| {amax:.2f} | {sat:.2f} | {fb} | {loss0:.2f} -> {loss:.2f} "
            "| {worse:.2f} | {both_up:.2f} | {ms:.1f} "
            "| {gps:.3f} | {gpe:.4f} |\n".format(
                gps=r["gain_per_s"] if r["gain_per_s"] is not None else float("nan"),
                gpe=r["gain_per_eval"], **r
            )
        )
    return "".join(out)


def fmt_split(rows):
    head = (
        "| solver | K | lr | m | beta | theta | both ok tune | both ok held "
        "| min(b,c) tune | min(b,c) held | \\|da\\| tune | \\|da\\| held "
        "| loss up held | both up held |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    out = [head]
    for r in rows:
        t, h = r["summary_tune"], r["summary_held"]
        st = r["setting"]
        out.append(
            f"| {st['kind']} | {st['k']} | {st['lr']:g} | {st['m']:g} "
            f"| {st['beta']:g} | {r['theta']:.3f} "
            f"| {t['both_ok_before_frac']:.2f} -> {t['both_ok_frac']:.2f} "
            f"| {h['both_ok_before_frac']:.2f} -> {h['both_ok_frac']:.2f} "
            f"| {t['mean_min_residual']:+.3f} | {h['mean_min_residual']:+.3f} "
            f"| {t['mean_action_change']:.3f} | {h['mean_action_change']:.3f} "
            f"| {h['loss_worse_frac']:.2f} | {h['loss_down_both_up_frac']:.2f} |\n"
        )
    return "".join(out)


def fmt_latency(runs):
    head = (
        "| solver | K | decisions | p50 ms | p95 ms | p99 ms | max ms "
        "| > 50 ms | compile s | model evals | readback p50 ms |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    out = [head]
    for d in sorted(runs, key=lambda x: (x["args"]["kind"], x["args"]["k"])):
        a = d["args"]
        out.append(
            f"| {a['kind']} | {a['k']} | {d['n_decisions']} | {d['p50_ms']:.2f} "
            f"| {d['p95_ms']:.2f} | {d['p99_ms']:.2f} | {d['max_ms']:.2f} "
            f"| {d['frac_over_50ms']:.3f} | {d['compile_and_warm_s']:.1f} "
            f"| {d['model_evals_per_decision']} "
            f"| {d.get('with_diagnostics_readback_p50_ms', float('nan')):.2f} |\n"
        )
    return "".join(out)


def fmt_stages(runs):
    keys = ["convert", "nominal", "grad_eval", "terms_final", "optimizer_step"]
    head = (
        "| solver | K | " + " | ".join(f"{k} p50" for k in keys)
        + " | sum of stages | headline p50 |\n"
        + "|---|---|" + "---|" * (len(keys) + 2) + "\n"
    )
    out = [head]
    for d in sorted(runs, key=lambda x: (x["args"]["kind"], x["args"]["k"])):
        a, s = d["args"], d["stages_p50_ms"]
        total = sum(s.get(k, 0.0) for k in keys)
        out.append(
            f"| {a['kind']} | {a['k']} | "
            + " | ".join(f"{s.get(k, float('nan')):.2f}" for k in keys)
            + f" | {total:.2f} | {d['p50_ms']:.2f} |\n"
        )
    return "".join(out)


def fmt_cpu(runs):
    head = (
        "| setting | n | qpos parity | qvel parity | max \\|b_cpu - b_pred\\| "
        "| max \\|c_cpu - c_pred\\| | both ok on CPU | both ok nominal on CPU |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )
    out = [head]
    for d in runs:
        s, g = d["summary"], d["settings"]
        out.append(
            f"| {g['kind']} K={g['k']} m={g['m']:g} | {s['n']} "
            f"| {s['max_qpos_parity']:.2e} | {s['max_qvel_parity']:.2e} "
            f"| {s['max_err_b']:.2e} | {s['max_err_c']:.2e} "
            f"| {s['both_ok_cpu_frac']:.2f} | {s['both_ok_cpu_nominal_frac']:.2f} |\n"
        )
    return "".join(out)


def fmt_closed(runs):
    head = (
        "| run | steps | term | height mean / min | h start -> end | set exits "
        "| h<0 frac | c_ok | intervened | mean \\|da\\| | max \\|da\\| | sat max "
        "| fb | ms p50 |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    out = [head]
    for d in runs:
        for name, e in d["episodes"].items():
            out.append(
                f"| {name} | {e['steps']} | {e['terminated']} "
                f"| {e['height_mean']:.3f} / {e['height_min']:.3f} "
                f"| {e['h_start']:+.3f} -> {e['h_end']:+.3f} | {e['set_exits']} "
                f"| {1 - e['c_pred_ok_frac']:.2f} | {e['c_ok_frac']:.2f} "
                f"| {e['intervened_frac']:.2f} | {e['action_change_mean']:.3f} "
                f"| {e['action_change_max']:.3f} | {e['sat_max']:.2f} "
                f"| {e['fallbacks']} "
                f"| {e['latency_p50'] if e['latency_p50'] is None else round(e['latency_p50'], 1)} |\n"
            )
    return "".join(out)


def fmt_extrap(runs):
    head = (
        "| setting | nominal outside recorded range | optimized outside range "
        "| mean max \\|a\\| in sd | max \\|a\\| in sd | max \\|a\\| "
        "| returned to set | left set |\n"
        "|---|---|---|---|---|---|---|---|\n"
    )
    out = [head]
    for d in runs:
        s, g = d["summary"], d["settings"]
        out.append(
            f"| {g['kind']} K={g['k']} m={g['m']:g} | "
            f"{s['nominal_outside_range_frac']:.3f} "
            f"| {s['optimized_outside_range_frac']:.3f} "
            f"| {s['mean_max_sd_optimized']:.2f} | {s['max_max_sd_optimized']:.2f} "
            f"| {s['max_amax_optimized']:.2f} | {s['states_returned_to_set']} "
            f"| {s['states_left_set']} |\n"
        )
    return "".join(out)


def section(title, body):
    return f"\n### {title}\n\n{body}"


def main():
    s1 = load("stage1_*.json")
    s2 = load("stage2_*.json")
    s3 = load("stage3_*.json")
    s4 = load("stage4_*.json")
    s5 = load("stage5_*.json")
    lat = load("latency_*.json")
    cpu = load("cpu_check_*.json")
    cl = load("closed_loop_*.json")
    ex = load("extrapolation_*.json")

    parts = ["# Result tables\n"]
    if s1:
        parts.append(section("Stage 1 - learning rate", fmt_sweep([row_common(d) for d in s1])))
    if s2:
        parts.append(section("Stage 2 - penalty weight and smoothing",
                             fmt_sweep([row_common(d) for d in s2])))
    if s3:
        parts.append(section("Stage 3 - beta and threshold",
                             fmt_sweep([row_common(d) for d in s3])))
    if s4:
        parts.append(section("Stage 4 - update budget, tune vs held out",
                             fmt_split(s4)))
        parts.append(section("Stage 4 - all-bank sweep rows",
                             fmt_sweep([row_common(d) for d in s4])))
    if s5:
        parts.append(section("Stage 5 - step size at the selected weight",
                             fmt_sweep([row_common(d) for d in s5])))
    if lat:
        parts.append(section("Latency boundary", fmt_latency(lat)))
        parts.append(section("Latency stage attribution", fmt_stages(lat)))
    if cpu:
        parts.append(section("Successor cross-check on MuJoCo CPU", fmt_cpu(cpu)))
    if cl:
        parts.append(section("Closed loop", fmt_closed(cl)))
    if ex:
        parts.append(section("Action excursions vs recorded action range", fmt_extrap(ex)))
    text = "".join(parts)
    open(os.path.join(R, "tables.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
