"""Episode-unit summaries and paired, seed-stratified bootstrap differences."""

import argparse
import json
from pathlib import Path

import numpy as np
from initial_matching import match_initial_records


def measures(record):
    first = record["first_episode"]
    steps = np.asarray(first["steps"], dtype=float)
    if np.any(steps <= 0):
        raise ValueError("empty first episode")
    values = {
        "mean_height_m": np.asarray(first["height_sum"]) / steps,
        "mean_tracking_error_m_s": np.asarray(first["tracking_sum"]) / steps,
        "contact_exceedance_fraction": np.asarray(first["contact_exceed_steps"])
        / steps,
        "failure_fraction": np.asarray(record["terminated"], dtype=float),
        "observed_episode_seconds": steps * record["dt"],
    }
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("nonfinite physical metric")
    return values


def wilson(events, count):
    z = 1.959963984540054
    rate = events / count
    center = (rate + z * z / (2 * count)) / (1 + z * z / count)
    half = z * np.sqrt(rate * (1 - rate) / count + z * z / (4 * count**2))
    half /= 1 + z * z / count
    return [max(0.0, center - half), min(1.0, center + half)]


def paired_interval(differences, rng, repeats=2000):
    samples = np.zeros(repeats)
    for diff in differences:
        indices = rng.integers(len(diff), size=(repeats, len(diff)))
        samples += diff[indices].mean(axis=1) / len(differences)
    return np.percentile(samples, [2.5, 97.5]).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 23, 31])
    parser.add_argument("--allow-legacy-seed17-height", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(20261119)
    result = {
        "batch": args.batch,
        "seeds": args.seeds,
        "bootstrap_repeats": 2000,
        "bootstrap_seed": 20261119,
        "groups": {},
        "paired_differences": {},
    }
    for reward in ("height", "contact"):
        data = {}
        for method in ("plain", "max_Q", "cbf"):
            records = [
                json.loads(
                    (
                        args.root
                        / (f"stat-seed{seed}-{reward}-{method}-b{args.batch}")
                        / "episodes.json"
                    ).read_text()
                )
                for seed in args.seeds
            ]
            for seed, record in zip(args.seeds, records, strict=True):
                record["_directory"] = str(
                    args.root / f"stat-seed{seed}-{reward}-{method}-b{args.batch}"
                )
            if any(r["summary"]["numerical_failures"] for r in records):
                raise ValueError(
                    "numerical failures require explicit incomplete-run analysis"
                )
            data[method] = records
            metrics = [measures(r) for r in records]
            group = {
                "episodes": sum(len(r["terminated"]) for r in records),
                "censored": sum(sum(r["censored_at_horizon"]) for r in records),
                "per_seed": {
                    str(seed): {k: float(v.mean()) for k, v in m.items()}
                    for seed, m in zip(args.seeds, metrics, strict=True)
                },
                "means": {
                    k: float(np.mean([m[k].mean() for m in metrics]))
                    for k in metrics[0]
                },
                "timing_by_seed": [r["summary"] for r in records],
            }
            events = sum(sum(r["terminated"]) for r in records)
            group["failure_count"] = events
            group["failure_wilson_95"] = wilson(events, group["episodes"])
            result["groups"][f"{reward}/{method}"] = group
        for method in ("max_Q", "cbf"):
            pairs = list(zip(data[method], data["plain"], strict=True))
            matching = [
                match_initial_records(
                    a,
                    b,
                    allow_legacy=(
                        args.allow_legacy_seed17_height
                        and reward == "height"
                        and a["seed"] == 17
                    ),
                )
                for a, b in pairs
            ]
            intervals = {}
            for metric in measures(pairs[0][0]):
                differences = [
                    measures(a)[metric] - measures(b)[metric] for a, b in pairs
                ]
                intervals[metric] = {
                    "mean_difference": float(np.mean([d.mean() for d in differences])),
                    "paired_bootstrap_95": paired_interval(differences, rng),
                }
            result["paired_differences"][f"{reward}/{method}-plain"] = intervals
            result.setdefault("initial_matching", {})[f"{reward}/{method}-plain"] = (
                matching
            )
    result["limits"] = (
        "First 5-second task episodes; bootstrap resamples worlds within each seed. "
        "Intervals are conditional on these three seeds, not across tasks. "
        "Zero-event paired intervals can degenerate; use group Wilson intervals. "
        "Per-episode averages have different exposure durations when failures occur."
    )
    destination = args.output or args.root / "statistical-summary.json"
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
