"""Summarize recorded nominal-policy Q occupancy for first task episodes."""

import argparse
import json
from pathlib import Path

import numpy as np

from summarize_batch import paired_interval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    physical = json.loads((args.root / "statistical-summary.json").read_text())
    rng = np.random.default_rng(20261120)
    result = {}
    for reward in ("height", "contact"):
        for method in ("plain", "max_Q", "cbf"):
            fractions, action_fractions, forward_fractions = [], [], []
            milliseconds, changes = [], []
            ties = 0
            for seed in (17, 23, 31):
                directory = args.root / f"stat-seed{seed}-{reward}-{method}-b512"
                provenance = json.loads((directory / "provenance.json").read_text())
                theta = provenance["arguments"]["threshold"]
                episode = json.loads((directory / "episodes.json").read_text())
                lengths = np.asarray(episode["first_episode"]["steps"])
                counts = np.zeros(len(lengths))
                above = np.zeros_like(counts)
                action_above = np.zeros_like(counts)
                forward_ok = np.zeros_like(counts)
                # Terminal successor Q was replaced by failure_value in the logger.
                # Refuse to call that value a neural Q(s, pi(s)) evaluation.
                if any(episode["terminated"]):
                    raise ValueError(
                        "terminal Q substitution needs separate accounting"
                    )
                with (directory / "steps.jsonl").open() as stream:
                    for line in stream:
                        row = json.loads(line)
                        active = row["step"] < lengths
                        q = np.asarray(row["successor_q"], dtype=float)
                        b = np.asarray(row["actual_current_margin"], dtype=float)
                        c = np.asarray(row["actual_forward_residual"], dtype=float)
                        if not all(np.isfinite(v[active]).all() for v in (q, b, c)):
                            raise ValueError("nonfinite Q metrics")
                        counts += active
                        above += active & (q > theta)
                        action_above += active & (b >= 0)
                        forward_ok += active & (c >= 0)
                        ties += int(np.sum(active & (q == theta)))
                        milliseconds.append(row["decision_ms"])
                        changes.extend(
                            np.asarray(row["diagnostics"]["action_change"])[
                                active
                            ].tolist()
                        )
                np.testing.assert_array_equal(counts, lengths)
                fractions.append(above / counts)
                action_fractions.append(action_above / counts)
                forward_fractions.append(forward_ok / counts)
            key = f"{reward}/{method}"
            result[key] = {
                "threshold": theta,
                "nominal_q_above_fraction": float(np.mean(fractions)),
                "nominal_q_above_bootstrap95": paired_interval(fractions, rng),
                "nominal_q_above_by_seed": [float(v.mean()) for v in fractions],
                "exact_threshold_ties": ties,
                "executed_action_q_ge_fraction": float(np.mean(action_fractions)),
                "actual_forward_residual_ge_fraction": float(
                    np.mean(forward_fractions)
                ),
                "action_change_mean_l2": float(np.mean(changes)),
                "latency_ms_median": float(np.median(milliseconds)),
                "latency_ms_p95": float(np.percentile(milliseconds, 95)),
                "physical": physical["groups"][key]["means"],
                "failures": physical["groups"][key]["failure_count"],
                "episodes": physical["groups"][key]["episodes"],
            }
    destination = args.root / "occupancy-summary.json"
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
