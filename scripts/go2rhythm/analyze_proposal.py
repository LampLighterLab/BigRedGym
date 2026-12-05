"""Analyze proposal v13 results at the checkpoint and simulation-trial levels."""

import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

from scripts.go2rhythm.run_proposal import (
    CORE,
    DEFAULT_ARMS,
    DEFAULT_DIR,
    FINE,
    HARDWARE,
    INTERPOLATION,
    TRAIN,
    V6_REPORT_NAMES,
)

LABEL = dict(zip(DEFAULT_ARMS, ("A", "B0", "B0+adv", "B′", "B′+adv", "C")))
COMPARISONS = (
    ("B0_adv", "B0"),
    ("Bprime_adv", "Bprime"),
    ("C", "A"),
    ("C", "Bprime"),
    ("C", "Bprime_adv"),
)
COLORS = dict(zip(LABEL, plt.get_cmap("tab10").colors))
THRESHOLD = 0.95


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evidence(folder, prior):
    rows, draws = {}, defaultdict(dict)
    for label in LABEL:
        reports = [
            (p, None)
            for p in sorted(folder.glob(f"*/{label}/*.v2.json"))
            if "_video_" not in p.name
        ]
        if label == "B0":
            reports += [(p, None) for p in folder.glob("calibration_B0.v2.json")]
        if prior:
            reports += [
                (p, "core")
                for arm, old in V6_REPORT_NAMES.items()
                if arm == label
                for regime in ("nominal", "dr")
                if (p := prior / f"{old}_{regime}.v2.json").exists()
            ]
        for p, panel in reports:
            v2 = read(p)
            v1 = read(p.with_name(p.name.replace(".v2.json", ".v1.json")))
            args = v2["arguments"]
            regime, seed = ("dr" if args["dr"] else "nominal"), args["seed"]
            panel = panel or next(
                (k for k in ("fine", "gate", "wide") if f"_{k}_" in p.name), "core"
            )
            condition = v2["trial_conditions"]
            for i, (old, new) in enumerate(
                zip(v1["results"], v2["results"], strict=True)
            ):
                freq, amp, replica = (new[k] for k in ("freq_hz", "amp_m", "replica"))
                batch_n = args["replicas"]
                key = label, regime, panel, amp, freq, seed, batch_n, replica
                if key in rows:
                    raise ValueError(f"duplicate trial {key} from {p}")
                for field in (
                    "freq_hz",
                    "amp_m",
                    "gain",
                    "safety_pass",
                    "survived",
                    "lag_ms",
                    "max_tilt_deg",
                    "min_foot_force_over_weight",
                ):
                    if old[field] != new[field]:
                        raise ValueError(f"v1/v2 rollout mismatch {field} in {p}")
                draw_key = regime, panel, amp, freq, seed, batch_n, replica
                draws[draw_key][label] = {
                    name: values[i]
                    if values is not None and len(values) > 1
                    else (values[0] if values is not None else None)
                    for name, values in condition["batch"].items()
                } | {
                    "control_dt_s": condition["control_dt_s"],
                    "physics_dt_s": condition["physics_dt_s"],
                }
                if "b0_gait" in condition:
                    draws[draw_key][label]["gait_phase_rad"] = condition["b0_gait"][
                        "phase_rad"
                    ][i]
                tempo = (
                    "training"
                    if freq in TRAIN
                    else "interpolation"
                    if freq in INTERPOLATION
                    else "extrapolation"
                )
                rows[key] = {
                    "arm": label,
                    "regime": regime,
                    "panel": panel,
                    "seed": seed,
                    "batch_replicas": batch_n,
                    "checkpoint_sha256": v2["checkpoint_sha256"],
                    "advance_ms": 1000 * args["advance_s"],
                    "tempo_class": tempo,
                    "source": str(p),
                    **new,
                    "v1_sync_pass": old["sync_pass"],
                    "v1_mean_async_ms": old["mean_async_ms"],
                    "v1_async_sd_ms": old["async_sd_ms"],
                    "v1_phase_lock_R": old["phase_lock_R"],
                    "pass": new["sync_pass"] and new["safety_pass"],
                    "v1_pass": old["sync_pass"] and old["safety_pass"],
                }
                for field in (
                    "min_joint_margin_rad",
                    "peak_speed_over_limit",
                    "peak_torque_over_limit",
                ):
                    rows[key].update(
                        {
                            f"{field}_{joint}": value
                            for joint, value in new[field].items()
                        }
                    )
    mismatch = []
    for condition, group in draws.items():
        for a, b in COMPARISONS:
            if a in group and b in group and group[a] != group[b]:
                mismatch.append((condition, a, b))
    if mismatch:
        raise ValueError(
            f"{len(mismatch)} mismatched resets or dynamics, first={mismatch[0]}"
        )
    return list(rows.values())


def largest_batches(rows, keys):
    """Avoid counting multiple batch sizes drawn from the same seed as independent."""
    sizes = defaultdict(int)
    for row in rows:
        key = tuple(row[k] for k in keys)
        sizes[key] = max(sizes[key], row["batch_replicas"])
    return [r for r in rows if r["batch_replicas"] == sizes[tuple(r[k] for k in keys)]]


def mean(values):
    values = [x for x in values if x is not None]
    return float(np.mean(values)) if values else None


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def aggregate(rows):
    group_keys = ("arm", "regime", "panel", "amp_m", "freq_hz")
    cells = defaultdict(list)
    for r in largest_batches(rows, (*group_keys, "seed")):
        key = tuple(r[k] for k in group_keys)
        cells[key].append(r)
    summary = {}
    fields = (
        "gain",
        "lag_ms",
        "mean_async_ms",
        "async_sd_ms",
        "phase_lock_R",
        "max_tilt_deg",
        "min_foot_force_over_weight",
        "peak_loaded_foot_speed_m_s",
        "frac_steps_all_feet_down",
        "rms_joint_target_rate_rad_s",
    )
    for key, data in cells.items():
        n = len(data)
        k = sum(r["pass"] for r in data)
        lo, hi = wilson(k, n) if key[1] == "dr" else (None, None)
        summary[key] = {
            **dict(zip(("arm", "regime", "panel", "amp_m", "freq_hz"), key)),
            **{name: mean(r.get(name) for r in data) for name in fields},
            "n": n,
            "k": k,
            "rate": k / n,
            "wilson_lo": lo,
            "wilson_hi": hi,
            "v1_k": sum(r["v1_pass"] for r in data),
            "safe": sum(r["safety_pass"] for r in data),
            "sync": sum(r["sync_pass"] for r in data),
            "survived": sum(r["survived"] for r in data),
            "min_foot_force_observed": min(
                r["min_foot_force_over_weight"] for r in data
            ),
            "worst_tilt_deg": max(r["max_tilt_deg"] for r in data),
            "peak_joint_speed_fraction": max(
                max(r["peak_speed_over_limit"].values()) for r in data
            ),
            "peak_joint_torque_fraction": max(
                max(r["peak_torque_over_limit"].values()) for r in data
            ),
            "foot_load_p05": float(
                np.quantile([r["min_foot_force_over_weight"] for r in data], 0.05)
            ),
            "joint_speed_p95": float(
                np.quantile(
                    [max(r["peak_speed_over_limit"].values()) for r in data], 0.95
                )
            ),
            "joint_torque_p95": float(
                np.quantile(
                    [max(r["peak_torque_over_limit"].values()) for r in data], 0.95
                )
            ),
        }
    return summary


def paired_comparisons(rows):
    arms = defaultdict(dict)
    for r in rows:
        cell = (r["regime"], r["panel"], r["amp_m"], r["freq_hz"])
        arms[cell, r["seed"], r["batch_replicas"], r["replica"]][r["arm"]] = r
    matched = defaultdict(list)
    sizes = defaultdict(int)
    for (cell, seed, batch_n, _), pair in arms.items():
        for a, b in COMPARISONS:
            if a in pair and b in pair:
                key = cell, seed, a, b
                sizes[key] = max(sizes[key], batch_n)
    for (cell, seed, batch_n, _), pair in arms.items():
        for a, b in COMPARISONS:
            if a in pair and b in pair and batch_n == sizes[cell, seed, a, b]:
                matched[cell, a, b].append((pair[a], pair[b]))
    rng = np.random.default_rng(5110)
    out = []
    for ((regime, panel, amp, freq), a, b), data in sorted(matched.items()):
        passed = np.array([[a["pass"], b["pass"]] for a, b in data], dtype=int)
        timing = [
            a["mean_async_ms"] - b["mean_async_ms"]
            for a, b in data
            if a["mean_async_ms"] is not None and b["mean_async_ms"] is not None
        ]
        delta = passed[:, 0] - passed[:, 1]
        row = dict(
            arm_a=a,
            arm_b=b,
            panel=panel,
            amp_m=amp,
            regime=regime,
            freq_hz=freq,
            n=len(data),
            a_pass=int(passed[:, 0].sum()),
            b_pass=int(passed[:, 1].sum()),
            a_v1_pass=sum(a["v1_pass"] for a, _ in data),
            b_v1_pass=sum(b["v1_pass"] for _, b in data),
            pass_delta=float(delta.mean()),
            discordant_pairs=int(np.count_nonzero(delta)),
            timing_n=len(timing),
            mean_paired_async_delta_ms=mean(timing),
        )
        for name, values in (("pass_delta", delta), ("async_delta_ms", timing)):
            if regime == "dr" and len(values) >= 2:
                sample = rng.choice(values, (4000, len(values))).mean(axis=1)
                row[name + "_lo"], row[name + "_hi"] = np.quantile(
                    sample, [0.025, 0.975]
                )
        out.append(row)
    return out


def readiness(summary):
    out = []
    for arm in LABEL:
        for amp in (0.02, 0.03):
            for freq in HARDWARE:
                panel = "core" if amp == 0.02 else "gate"
                s = summary.get((arm, "dr", panel, amp, freq))
                n, safe, joint = (s["n"], s["safe"], s["k"]) if s else (0, 0, 0)
                out.append(
                    dict(
                        arm=arm,
                        amp_m=amp,
                        freq_hz=freq,
                        trials=n,
                        safety_pass=safe,
                        joint_pass=joint,
                        g1_observed=safe >= 60 and safe == n,
                        g2_observed=(
                            freq not in TRAIN and n >= 60 and joint / n >= 59 / 60
                        ),
                    )
                )
    return out


def tempo_summary(rows):
    groups = defaultdict(list)
    keys = ("arm", "regime", "panel", "amp_m", "tempo_class")
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return [
        dict(zip(keys, key))
        | {
            "n": len(data),
            "v1_pass": sum(r["v1_pass"] for r in data),
            "v2_pass": sum(r["pass"] for r in data),
            "v2_only": sum(r["pass"] and not r["v1_pass"] for r in data),
            "v1_only": sum(r["v1_pass"] and not r["pass"] for r in data),
            "v2_timing_n": sum(r["phase_metrics_valid"] for r in data),
            "v2_mean_async_ms": mean(r["mean_async_ms"] for r in data),
            "safety_pass": sum(r["safety_pass"] for r in data),
        }
        for key, data in sorted(groups.items())
    ]


def boundary(freqs, rates):
    for i, rate in enumerate(rates):
        if rate < THRESHOLD:
            return freqs[i - 1] if i else None, freqs[i]
    return freqs[-1], None


def envelopes(summary, include_fine):
    out = []
    bootstrap = {}
    rng = np.random.default_rng(5111)
    for arm in LABEL:
        for regime in ("nominal", "dr"):
            for a in (0.02, 0.04, 0.06):
                grid = (
                    tuple(sorted(CORE + FINE)) if include_fine and a == 0.02 else CORE
                )
                observed = [
                    summary.get((arm, regime, "fine" if f in FINE else "core", a, f))
                    for f in grid
                ]
                available = [s for s in observed if s]
                if not available:
                    continue
                min_n = min(s["n"] for s in available)
                full = len(available) == len(grid)
                rates = [s["rate"] for s in available]
                cutoff, next_f = boundary(grid, rates) if full else (None, None)
                v1_rates = [s["v1_k"] / s["n"] for s in available]
                v1_cutoff, v1_next_f = (
                    boundary(grid, v1_rates) if full else (None, None)
                )
                highest = max(
                    (s["freq_hz"] for s in available if s["rate"] >= THRESHOLD),
                    default=None,
                )
                row = dict(
                    arm=arm,
                    regime=regime,
                    amp_m=a,
                    cells=len(available),
                    planned_cells=len(grid),
                    min_n=min_n,
                    max_n=max(s["n"] for s in available),
                    cells_at_least_60=sum(s["n"] >= 60 for s in available),
                    cutoff_hz=cutoff,
                    next_failed_hz=next_f,
                    v1_cutoff_hz=v1_cutoff,
                    v1_next_failed_hz=v1_next_f,
                    highest_sampled_pass_hz=highest,
                    norm_accel_at_cutoff=a * (math.tau * cutoff) ** 2 / 9.81
                    if cutoff
                    else None,
                    grid="extended" if include_fine else "core",
                )
                if full and regime == "dr":
                    n = np.array([s["n"] for s in observed])
                    samples = rng.binomial(n, rates, size=(4000, len(grid))) / n
                    samples = [boundary(grid, r)[0] for r in samples]
                    bootstrap[arm, a] = np.array(
                        [f if f is not None else np.nan for f in samples]
                    )
                    finite = [f for f in samples if f is not None]
                    row["bootstrap_no_prefix_fraction"] = 1 - len(finite) / len(samples)
                    if finite:
                        row["cutoff_boot_lo_hz"], row["cutoff_boot_hi_hz"] = (
                            np.quantile(finite, [0.025, 0.975])
                        )
                out.append(row)
    return out, bootstrap


def scaling(boundaries, bootstrap):
    rows = []
    for arm in LABEL:
        for regime in ("dr", "nominal"):
            data = [b for b in boundaries if b["arm"] == arm and b["regime"] == regime]
            if len(data) != 3 or any(b["cutoff_hz"] is None for b in data):
                continue
            amp = np.log([b["amp_m"] for b in data])
            cutoff = np.log([b["cutoff_hz"] for b in data])
            coeff = (amp - amp.mean()) / ((amp - amp.mean()) ** 2).sum()
            row = dict(
                arm=arm,
                regime=regime,
                grid=data[0]["grid"],
                slope=float(coeff @ cutoff),
                min_n=min(b["min_n"] for b in data),
            )
            if all(b["next_failed_hz"] for b in data):
                upper = np.log([b["next_failed_hz"] for b in data])
                row["grid_slope_lo"] = float(
                    np.minimum(coeff * cutoff, coeff * upper).sum()
                )
                row["grid_slope_hi"] = float(
                    np.maximum(coeff * cutoff, coeff * upper).sum()
                )
            if regime == "dr":
                draws = np.column_stack([bootstrap[arm, b["amp_m"]] for b in data])
                valid = draws[np.isfinite(draws).all(axis=1)]
                row["bootstrap_fit_fraction"] = len(valid) / len(draws)
                if len(valid):
                    row["slope_boot_lo"], row["slope_boot_hi"] = np.quantile(
                        np.log(valid) @ coeff, [0.025, 0.975]
                    )
            rows.append(row)
    return rows


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(summary, h1, boundaries, out):
    fig, axs = plt.subplots(3, 3, figsize=(13, 9), sharex="col", layout="constrained")
    for j, amp in enumerate((0.02, 0.04, 0.06)):
        for arm, label in LABEL.items():
            data = sorted(
                (
                    s
                    for s in summary.values()
                    if s["arm"] == arm
                    and s["regime"] == "nominal"
                    and s["panel"] in {"core", "fine"}
                    and s["amp_m"] == amp
                ),
                key=lambda s: s["freq_hz"],
            )
            for i, k in enumerate(("gain", "lag_ms", "min_foot_force_observed")):
                axs[i, j].plot(
                    [r["freq_hz"] for r in data],
                    [r[k] for r in data],
                    ".-",
                    color=COLORS[arm],
                    label=label,
                )
        axs[0, j].set_title(f"{amp * 100:g} cm")
        axs[0, j].axhspan(0.8, 1.2, color=".9", zorder=0)
        axs[2, j].axhline(0.30, color=".4", linestyle="--")
        axs[2, j].set_xlabel("Frequency (Hz)")
    for ax, label in zip(
        axs[:, 0], ("Fundamental gain", "Lag (ms)", "Minimum foot load / weight")
    ):
        ax.set_ylabel(label)
    axs[0, 0].legend(ncol=2, fontsize=8)
    fig.savefig(out / "nominal_frequency_response.png", dpi=170)
    plt.close(fig)

    fig, axs = plt.subplots(2, 1, figsize=(9, 7), sharex=True, layout="constrained")
    for arm in ("C", "Bprime_adv"):
        data = sorted(
            (
                s
                for s in summary.values()
                if (s["arm"], s["regime"], s["panel"], s["amp_m"])
                == (arm, "dr", "core", 0.04)
            ),
            key=lambda s: s["freq_hz"],
        )
        if data:
            x, y, lo, hi = (
                np.array([r[k] for r in data])
                for k in ("freq_hz", "rate", "wilson_lo", "wilson_hi")
            )
            yerr = np.maximum(0, np.array([y - lo, hi - y]))
            shift = 0.008 if arm == "C" else -0.008
            axs[0].errorbar(
                x + shift,
                y,
                yerr=yerr,
                fmt="o-",
                label=LABEL[arm],
                color=COLORS[arm],
                capsize=2,
            )
    axs[0].axhline(0.95, c=".4", ls="--")
    axs[0].set(
        ylabel="Joint pass rate",
        ylim=(-0.05, 1.07),
        title="4 cm randomized trials (95% Wilson intervals)",
    )
    axs[0].legend()
    for regime in ("nominal", "dr"):
        data = [
            r
            for r in h1
            if r["regime"] == regime and r["mean_paired_async_delta_ms"] is not None
        ]
        axs[1].plot(
            [r["freq_hz"] for r in data],
            [r["mean_paired_async_delta_ms"] for r in data],
            ".-",
            label="Randomized" if regime == "dr" else "Nominal",
        )
        intervals = [r for r in data if "async_delta_ms_lo" in r]
        if intervals:
            axs[1].fill_between(
                [r["freq_hz"] for r in intervals],
                [r["async_delta_ms_lo"] for r in intervals],
                [r["async_delta_ms_hi"] for r in intervals],
                alpha=0.15,
            )
    axs[1].axhspan(-20, 20, color=".9", zorder=0)
    axs[1].set(xlabel="Frequency (Hz)", ylabel="C minus B′+adv (ms)")
    axs[1].legend()
    fig.savefig(out / "h1_matched_timing_and_success.png", dpi=170)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for arm, label in LABEL.items():
        for regime, style in (("nominal", "--"), ("dr", "-")):
            data = [
                r
                for r in boundaries
                if r["arm"] == arm
                and r["regime"] == regime
                and r["cutoff_hz"] is not None
            ]
            if data:
                x = [100 * r["amp_m"] for r in data]
                for ax, key in zip(axs, ("cutoff_hz", "norm_accel_at_cutoff")):
                    ax.plot(
                        x,
                        [r[key] for r in data],
                        marker="o",
                        linestyle=style,
                        color=COLORS[arm],
                        label=f"{label} {'DR' if regime == 'dr' else regime}",
                    )
                for row in data:
                    if "cutoff_boot_lo_hz" not in row:
                        continue
                    cutoffs = np.array(
                        [row["cutoff_boot_lo_hz"], row["cutoff_boot_hi_hz"]]
                    )
                    amp = row["amp_m"]
                    kappa = amp * (math.tau * cutoffs) ** 2 / 9.81
                    for ax, interval in zip(axs, (cutoffs, kappa)):
                        ax.vlines(100 * amp, *interval, color=COLORS[arm], alpha=0.6)
    axs[0].set(xscale="log", yscale="log", ylabel="Contiguous ≥95% sample cutoff (Hz)")
    axs[0].plot(
        [2, 6],
        [2 * math.sqrt(2 / x) for x in (2, 6)],
        ":",
        c=".3",
        label="slope −½ guide",
    )
    axs[1].axhspan(0.4, 0.8, color=".9", zorder=0)
    axs[1].set_ylabel("Normalized acceleration at cutoff")
    for ax in axs:
        ax.set(xlabel="Amplitude (cm)", xticks=[2, 4, 6], xticklabels=["2", "4", "6"])
        ax.xaxis.set_minor_formatter(NullFormatter())
    ticks = [0.4, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3.25]
    lo, hi = axs[0].get_ylim()
    ticks = [tick for tick in ticks if lo <= tick <= hi]
    axs[0].set_yticks(ticks, [f"{tick:g}" for tick in ticks])
    axs[0].yaxis.set_minor_formatter(NullFormatter())
    axs[0].legend(fontsize=7)
    fig.savefig(out / "h2_amplitude_scaling.png", dpi=170)
    plt.close(fig)

    fig, axs = plt.subplots(2, 3, figsize=(13, 7), sharex=True, layout="constrained")
    for ax, (arm, label) in zip(axs.flat, LABEL.items()):
        for amp in (0.02, 0.04, 0.06):
            data = sorted(
                (
                    r
                    for r in summary.values()
                    if r["arm"] == arm
                    and r["regime"] == "dr"
                    and r["amp_m"] == amp
                    and r["panel"] in {"core", "fine"}
                ),
                key=lambda r: r["freq_hz"],
            )
            ax.plot(
                [r["freq_hz"] for r in data],
                [r["rate"] for r in data],
                ".-",
                label=f"{amp * 100:g} cm",
            )
        ax.axhline(0.95, color=".4", ls="--")
        ax.set(title=label, ylim=(-0.05, 1.05))
    axs[0, 0].legend()
    fig.supxlabel("Frequency (Hz)")
    fig.supylabel("Joint pass rate (DR)")
    fig.savefig(out / "dr_pass_rates.png", dpi=170)
    plt.close(fig)

    fig, axs = plt.subplots(3, 3, figsize=(13, 9), sharex="col", layout="constrained")
    metrics = ("foot_load_p05", "joint_speed_p95", "joint_torque_p95")
    limits = (0.30, 0.80, 0.80)
    for j, amp in enumerate((0.02, 0.04, 0.06)):
        for arm in ("A", "B0_adv", "Bprime_adv", "C"):
            data = sorted(
                (
                    r
                    for r in summary.values()
                    if r["arm"] == arm
                    and r["regime"] == "dr"
                    and r["amp_m"] == amp
                    and r["panel"] in {"core", "fine"}
                ),
                key=lambda r: r["freq_hz"],
            )
            for i, key in enumerate(metrics):
                axs[i, j].plot(
                    [r["freq_hz"] for r in data],
                    [r[key] for r in data],
                    ".-",
                    color=COLORS[arm],
                    label=LABEL[arm],
                )
        axs[0, j].set_title(f"{100 * amp:g} cm")
        axs[2, j].set_xlabel("Frequency (Hz)")
        for i, limit in enumerate(limits):
            axs[i, j].axhline(limit, color=".4", linestyle="--")
    for ax, label in zip(
        axs[:, 0],
        (
            "Min. foot load / weight (p05)",
            "Peak speed / limit (p95)",
            "Peak torque / limit (p95)",
        ),
    ):
        ax.set_ylabel(label)
    axs[0, 0].legend(ncol=2, fontsize=8)
    fig.suptitle("Randomized trial safety metrics")
    fig.savefig(out / "h2_contact_and_actuation.png", dpi=170)
    plt.close(fig)


def make_report(rows, summary, boundaries, slopes, h1, events):
    lines = [
        "# Proposal v13 simulation summary",
        "",
        "Joint passes require sync and safety. "
        "DR cell intervals are 95% Wilson intervals.",
        "Cutoffs are descriptive for the checkpoints evaluated. "
        "The proposal requires three independent training seeds.",
        "Bootstrap intervals are conditional on these checkpoints and observed draws.",
        "Same-seed batches of different sizes are counted once in each aggregate.",
        "The timing difference is signed C minus B′+adv.",
        "",
        "| Arm | Nominal core v1 | Nominal core v2 | DR core v1 | DR core v2 "
        "| DR core cells ≥60/36 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, label in LABEL.items():
        data = [
            [
                r
                for r in rows
                if (r["arm"], r["regime"], r["panel"]) == (arm, regime, "core")
            ]
            for regime in ("nominal", "dr")
        ]
        counts = [
            f"{sum(r[k] for r in group)}/{len(group)}"
            for group in data
            for k in ("v1_pass", "pass")
        ]
        n60 = sum(
            r["n"] >= 60
            for r in summary.values()
            if (r["arm"], r["regime"], r["panel"]) == (arm, "dr", "core")
        )
        lines.append(f"| {label} | {' | '.join(counts)} | {n60}/36 |")
    lines += [
        "",
        "## H1 at 4 cm",
        "",
        "| Regime | Hz | Matched n | C pass | B′+adv pass | Timing difference (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in h1:
        diff = r["mean_paired_async_delta_ms"]
        timing = f"{diff:+.1f}" if diff is not None else "—"
        lines.append(
            f"| {r['regime']} | {r['freq_hz']:g} | {r['n']} | {r['a_pass']} | "
            f"{r['b_pass']} | {timing} |"
        )
    lines += [
        "",
        "## H2 cutoffs",
        "",
        "| Grid | Arm | Regime | Amplitude (cm) | Cells | n/cell "
        "| Cutoff (Hz) | Next fail | κ |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in boundaries:
        lo, hi = (r[k] for k in ("min_n", "max_n"))
        display = [
            f"{r[k]:.3g}" if r[k] is not None else "—"
            for k in ("cutoff_hz", "next_failed_hz", "norm_accel_at_cutoff")
        ]
        lines.append(
            f"| {r['grid']} | {LABEL[r['arm']]} | {r['regime']} | "
            f"{100 * r['amp_m']:g} | {r['cells']}/{r['planned_cells']} | "
            f"{lo}–{hi} | {' | '.join(display)} |"
        )
    lines += [
        "",
        "| Grid | Arm | Regime | Log–log slope | Grid sensitivity | Min n/cell |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for r in slopes:
        span = (
            f"{r['grid_slope_lo']:+.2f} to {r['grid_slope_hi']:+.2f}"
            if "grid_slope_lo" in r
            else "—"
        )
        lines.append(
            f"| {r['grid']} | {LABEL[r['arm']]} | {r['regime']} | "
            f"{r['slope']:+.2f} | {span} | {r['min_n']} |"
        )
    lines += [
        "",
        "## Perturbations",
        "",
        "| Arm | Event | Conditions | n | Safe | Re-lock or settle | Both |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in events:
        lines.append(
            f"| {LABEL[r['arm']]} | {r['scenario']} | {r['conditions']} | "
            f"{r['n']} | {r['safe']} | {r['relocked_or_settled']} | {r['joint_pass']} |"
        )
    return "\n".join(lines) + "\n"


def event_summary(folder):
    out = []
    for path in sorted((folder / "events").glob("*.json")):
        r = read(path)
        data = r["results"]
        assert data
        mode = "DR" if r["arguments"]["dr"] else "nominal"
        announcement = "announced" if r["announced"] else "causal"
        criterion = (
            "settled_within_2cm" if r["scenario"] == "stop" else "relock_within_two"
        )
        joint = sum(t["safety_pass"] and t[criterion] for t in data)
        lo, hi = wilson(joint, len(data)) if r["arguments"]["dr"] else (None, None)
        out.append(
            dict(
                arm=r["arm"],
                scenario=r["scenario"],
                conditions=f"{mode}, {announcement}",
                n=len(data),
                safe=sum(t["safety_pass"] for t in data),
                relocked_or_settled=sum(t[criterion] for t in data),
                joint_pass=joint,
                joint_wilson_lo=lo,
                joint_wilson_hi=hi,
            )
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DIR)
    parser.add_argument(
        "--prior", type=Path, default=DEFAULT_DIR.parent / "stance_v6_matched"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--no-prior",
        action="store_true",
        help="exclude the archived v6 reports for a new checkpoint",
    )
    args = parser.parse_args()
    out = args.out or args.data / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    rows = evidence(args.data, None if args.no_prior else args.prior)
    cells = aggregate(rows)
    comparisons = paired_comparisons(rows)
    h1 = [
        r
        for r in comparisons
        if (r["arm_a"], r["arm_b"], r["panel"], r["amp_m"])
        == ("C", "Bprime_adv", "core", 0.04)
    ]
    core, core_boot = envelopes(cells, False)
    full, full_boot = envelopes(cells, True)
    slopes = scaling(core, core_boot) + scaling(full, full_boot)
    events = event_summary(args.data)
    counted = largest_batches(
        rows, ("arm", "regime", "panel", "amp_m", "freq_hz", "seed")
    )
    for name, data in (
        ("trials", rows),
        ("cells", list(cells.values())),
        ("tempo_summary", tempo_summary(counted)),
        ("h1_pairs", h1),
        ("matched_pairs", comparisons),
        ("readiness", readiness(cells)),
        ("h2_envelopes", core + full),
        ("h2_slopes", slopes),
        ("events", events),
    ):
        write_csv(out / f"{name}.csv", data)
    plot(cells, h1, full, out)
    (out / "summary.md").write_text(
        make_report(counted, cells, core + full, slopes, h1, events), encoding="utf-8"
    )
    print(f"{len(rows)} paired-protocol rollouts; artifacts in {out}")


if __name__ == "__main__":
    main()
