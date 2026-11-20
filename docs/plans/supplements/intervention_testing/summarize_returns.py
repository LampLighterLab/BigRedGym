"""Finite-horizon realized height returns and bounds on unlogged contact returns."""

import argparse
import json
from pathlib import Path

import numpy as np

from summarize_batch import paired_interval


def contact_bounds(counts, length, gamma):
    weights = gamma ** np.arange(length)
    prefix = np.concatenate(([0.0], np.cumsum(weights)))
    # Largest penalty places every exceedance first; smallest places them last.
    return -prefix[counts], -(prefix[length] - prefix[length - counts])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(20261120)
    result = {}
    height_returns = {}
    for reward in ("height", "contact"):
        for method in ("plain", "max_Q", "cbf"):
            returns, lower, upper, counts_all = [], [], [], []
            for seed in (17, 23, 31):
                path = args.root / f"stat-seed{seed}-{reward}-{method}-b512"
                prov = json.loads((path / "provenance.json").read_text())
                manifest = json.loads(
                    (
                        Path(prov["arguments"]["q_artifact"]) / "manifest.json"
                    ).read_text()
                )
                gamma, spec = manifest["gamma"], manifest["reward_spec"]
                episode = json.loads((path / "episodes.json").read_text())
                if any(episode["terminated"]) or any(
                    n != 250 for n in episode["first_episode"]["steps"]
                ):
                    raise ValueError(
                        "this analysis requires complete nonfailure episodes"
                    )
                if reward == "contact":
                    if episode["contact_spec"] != spec:
                        raise ValueError("contact counters use a different reward spec")
                    counts = np.asarray(
                        episode["first_episode"]["contact_exceed_steps"]
                    )
                    if np.any(counts != counts.astype(int)) or np.any(counts > 250):
                        raise ValueError("invalid contact counts")
                    lo, hi = contact_bounds(counts.astype(int), 250, gamma)
                    lower.append(lo)
                    upper.append(hi)
                    counts_all.append(counts)
                    continue
                total = np.zeros(len(episode["terminated"]))
                outside_count = np.zeros_like(total)
                with (path / "steps.jsonl").open() as stream:
                    for step, line in enumerate(stream):
                        row = json.loads(line)
                        if row["step"] != step or step >= 250:
                            raise ValueError("unexpected trajectory geometry")
                        # Reward relabeling in the workspace uses float32 arithmetic.
                        h = np.asarray(row["base_height"], dtype=np.float32)
                        if not np.isfinite(h).all():
                            raise ValueError("nonfinite height")
                        inside = np.abs(
                            h - np.float32(spec["reference_height_m"])
                        ) <= np.float32(spec["bound_m"])
                        r = np.where(
                            inside, spec["inside_reward"], spec["outside_reward"]
                        )
                        total += gamma**step * r
                        outside_count += ~inside
                if step != 249:
                    raise ValueError("incomplete trajectory")
                returns.append(total)
                counts_all.append(outside_count)
            key = f"{reward}/{method}"
            if reward == "height":
                height_returns[method] = returns
                result[key] = {
                    "mean_return": float(np.mean(returns)),
                    "bootstrap95": paired_interval(returns, rng),
                    "mean_violating_steps": float(np.mean(counts_all)),
                }
            else:
                result[key] = {
                    "mean_return_lower_bound": float(np.mean(lower)),
                    "mean_return_upper_bound": float(np.mean(upper)),
                    "mean_undiscounted_return": -float(np.mean(counts_all)),
                    "exact_discounted_return_available": False,
                }
    for method in ("max_Q", "cbf"):
        differences = [
            a - b
            for a, b in zip(
                height_returns[method], height_returns["plain"], strict=True
            )
        ]
        result[f"height/{method}"]["difference_vs_plain"] = float(np.mean(differences))
        result[f"height/{method}"]["paired_difference_bootstrap95"] = paired_interval(
            differences, rng
        )
    result["definition"] = (
        "sum(t=0..249) 0.99**t * post-action reward; no bootstrap or tail"
    )
    result["contact_limitation"] = "Counts only; bounds are not confidence intervals."
    (args.root / "realized-returns.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
