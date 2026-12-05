"""Summarize named Go2 foot loads from fixed-tempo rollout archives."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.evaluate_go2rhythm import CONTACT_N, PROTOCOL_V2, scoring_window
from scripts.go2rhythm.analyze_proposal import LABEL, largest_batches

FEET = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")


def read_trace(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        if "foot_grf_world_n" not in data:
            raise ValueError(f"{path} needs a rollout with named per-foot GRF")
        names = meta["conditions"]["foot_names"]
        if len(names) != len(FEET) or set(names) != set(FEET):
            raise ValueError(f"unexpected Go2 foot names in {path}: {names}")
        fz = data["foot_grf_world_n"][:, :, [names.index(foot) for foot in FEET], 2]
        weight = data["body_weight_n"]
        np.testing.assert_allclose(fz.sum(axis=2) / weight, data["fz"], atol=1e-6)
        np.testing.assert_array_equal((fz > CONTACT_N).sum(axis=2), data["feet"])
        return meta, fz, weight, data["term"]


def longest_run(unloaded, dt):
    edges = np.flatnonzero(np.diff(np.r_[False, unloaded, False]))
    return dt * (edges[1::2] - edges[::2]).max(initial=0)


def trial_rows(path):
    meta, fz, weight, terminated = read_trace(path)
    args, dt = meta["arguments"], meta["dt"]
    regime = "dr" if args["dr"] else "nominal"
    arm, separator, suffix = path.stem.partition(f"_{regime}_")
    if not separator or arm not in LABEL:
        raise ValueError(f"expected a run_proposal-style filename: {path}")
    profile = suffix.split("_", 1)[0]
    t = dt * (np.arange(len(fz)) + 1)
    phases = meta["conditions"].get("b0_gait", {}).get("phase_rad")
    for i, (freq, amp) in enumerate(meta["cells"]):
        _, win = scoring_window(t, freq, PROTOCOL_V2)
        # A terminal trace can contain post-reset samples. Keep its status and
        # omit it from load statistics that describe continuous squats.
        survived = not terminated[:, i].any()
        z = fz[win, i].clip(min=0)
        support = z.sum()
        for j, foot in enumerate(FEET):
            row = {
                "source": path.name,
                "arm": arm,
                "regime": regime,
                "panel": profile,
                "frequency_hz": freq,
                "amplitude_m": amp,
                "seed": args["seed"],
                "batch_replicas": args["replicas"],
                "replica": i % args["replicas"],
                "gait_reset_phase_rad": phases[i] if phases is not None else "",
                "foot": foot,
                "survived": bool(survived),
                "body_weight_n": float(weight[i]),
                "window_start_s": float(t[win][0]),
                "samples": int(win.sum()),
                "mean_fz_n": "",
                "mean_fz_bw": "",
                "p05_fz_bw": "",
                "support_share_pct": "",
                "loaded_pct": "",
                "longest_unloaded_s": "",
                "all_feet_loaded_pct": "",
                "min_total_fz_bw": "",
            }
            if survived:
                foot_z = z[:, j]
                row.update(
                    mean_fz_n=round(float(foot_z.mean()), 4),
                    mean_fz_bw=round(float(foot_z.mean() / weight[i]), 5),
                    p05_fz_bw=round(float(np.quantile(foot_z, 0.05) / weight[i]), 5),
                    support_share_pct=round(float(100 * foot_z.sum() / support), 3)
                    if support > 0
                    else "",
                    loaded_pct=round(float(100 * (foot_z > CONTACT_N).mean()), 3),
                    longest_unloaded_s=round(longest_run(foot_z <= CONTACT_N, dt), 4),
                    all_feet_loaded_pct=round(
                        float(100 * (z > CONTACT_N).all(axis=1).mean()), 3
                    ),
                    min_total_fz_bw=round(float(z.sum(axis=1).min() / weight[i]), 5),
                )
            yield row


def cell_rows(rows):
    groups = defaultdict(list)
    fields = ("arm", "regime", "panel", "frequency_hz", "amplitude_m", "foot")
    for row in largest_batches(rows, (*fields, "seed")):
        groups[tuple(row[k] for k in fields)].append(row)
    for cell, trials in sorted(groups.items()):
        valid = [r for r in trials if r["survived"]]
        out = dict(zip(fields, cell, strict=True))
        out.update(n=len(trials), n_survived=len(valid))
        for field, reduce in (
            ("support_share_pct", min),
            ("support_share_pct", max),
            ("loaded_pct", min),
            ("loaded_pct", max),
            ("longest_unloaded_s", max),
            ("all_feet_loaded_pct", min),
            ("min_total_fz_bw", min),
        ):
            values = [r[field] for r in valid if r[field] != ""]
            out[f"{reduce.__name__}_{field}"] = reduce(values) if values else ""
        yield out


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_video_cell(traces, out):
    series = [(path, *read_trace(path)) for path in traces]
    cells = {tuple(cell) for _, meta, *_ in series for cell in meta["cells"]}
    if len(cells) != 1:
        raise ValueError("the plot needs traces from one frequency and amplitude")
    ((freq, amp),) = cells
    fig, axes = plt.subplots(
        len(traces), 1, sharex=True, sharey=True, figsize=(8, 6.2), squeeze=False
    )
    for ax, (path, meta, fz, weight, _) in zip(axes[:, 0], series, strict=True):
        t = meta["dt"] * (np.arange(len(fz)) + 1)
        _, win = scoring_window(t, freq, PROTOCOL_V2)
        start = t[win][0]
        display = (t >= start) & (t < start + 3 / freq)
        for j, label in enumerate(
            ("Front left", "Front right", "Left hind", "Right hind")
        ):
            ax.plot(
                t[display],
                fz[display, 0, j] / weight[0],
                label=label,
                color=("#6681a0", "#2b8879", "#b14222", "#8a6da3")[j],
                alpha=1 if j == 2 else 0.72,
                linewidth=2 if j == 2 else 1.15,
            )
        ax.axhline(CONTACT_N / weight[0], color="0.60", linestyle=":", linewidth=1)
        arm = path.stem.split("_nominal_", 1)[0]
        ax.set_ylabel(f"{LABEL[arm]}\nFz / BW")
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle(f"Per-foot vertical GRF at {freq:g} Hz · {amp * 100:g} cm", y=0.99)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.96))
    axes[-1, 0].set_xlabel("Simulation time (s) · dotted line is the 5 N threshold")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(out / "video_cell_grf.png", dpi=115)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot-traces", nargs="+", type=Path, default=[])
    args = parser.parse_args()
    rows = [
        row for path in sorted(args.data.rglob("*.npz")) for row in trial_rows(path)
    ]
    if not rows:
        parser.error(f"no rollout archives in {args.data}")
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "grf_trials.csv", rows)
    write_csv(args.out / "grf_cells.csv", list(cell_rows(rows)))
    if args.plot_traces:
        plot_video_cell(args.plot_traces, args.out)
    print(f"{len(rows) // len(FEET)} rollouts, {len(rows)} foot records in {args.out}")


if __name__ == "__main__":
    main()
