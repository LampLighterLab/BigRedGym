"""Independent NumPy reward/return and successor-feasibility audit."""

import argparse
import json

from retained_paths import retained_path

import numpy as np
import torch


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", type=retained_path)
    args = cli.parse_args()
    root = args.directory
    meta = json.loads((root / "provenance.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    initial = torch.load(
        root / "initial-state.pt", weights_only=True, map_location="cpu"
    )
    source = torch.load(
        retained_path(meta["initial_source"]), weights_only=True, map_location="cpu"
    )
    for key, value in initial.items():
        torch.testing.assert_close(value, source[key][:128], atol=0, rtol=0)
    assert meta["total_worlds"] == 128 and meta["steps"] == 1000
    alive = np.ones(128, dtype=bool)
    returns, lengths, counts, heights, tracking, changes = [
        np.zeros(128) for _ in range(6)
    ]
    feasible_count = misses = direct_count = direct_misses = 0
    feasible_first999 = misses_first999 = 0
    thresholds = np.asarray(meta["reward"]["thresholds_bw"], dtype=np.float32)
    theta = meta["cbf"]["threshold"]
    beta = meta["cbf"]["beta"]
    with (root / "steps.jsonl").open() as stream:
        for step, line in enumerate(stream):
            row = json.loads(line)
            assert row["step"] == step
            np.testing.assert_array_equal(row["active"], alive)
            terminated = np.asarray(row["terminated"], dtype=bool)
            assert step == 999 or not np.any(row["timed_out"])
            load = np.asarray(row["contact_load_bw"], dtype=np.float32)
            assert np.isfinite(load[alive]).all()
            exceed = (load > thresholds).any(-1)
            reward = -(alive & exceed & ~terminated).astype(float)
            np.testing.assert_array_equal(reward, row["reward"])
            returns += meta["gamma"] ** step * reward
            counts += alive & exceed
            lengths += alive
            diag = row["cbf_diagnostics"]
            assert np.asarray(diag["finite"])[alive].all()
            assert np.isfinite(np.asarray(row["action"])[alive]).all()
            for total, value in (
                (heights, row["height"]),
                (tracking, row["tracking_error"]),
                (changes, diag["action_change"]),
            ):
                value = np.asarray(value)
                assert np.isfinite(value[alive]).all()
                total += np.where(alive, value, 0.0)
            b = np.asarray(diag["current_margin"])
            c = np.asarray(diag["forward_margin"])
            q = np.asarray(row["successor_nominal_q"])
            assert q.shape == (128,) and np.isfinite(q[alive]).all()
            valid = alive & ~terminated
            feasible = valid & (b >= 0) & (c >= 0)
            direct = valid & (c + (1 - beta) * b >= 0)
            feasible_count += int(feasible.sum())
            misses += int((feasible & (q < theta)).sum())
            direct_count += int(direct.sum())
            direct_misses += int((direct & (q < theta)).sum())
            if step < 999:
                feasible_first999 += int(feasible.sum())
                misses_first999 += int((feasible & (q < theta)).sum())
            alive &= ~terminated
    assert step == 999
    np.testing.assert_allclose(returns, summary["returns"], rtol=0, atol=1e-12)
    for key, value in (
        ("mean_return", returns.mean()),
        ("mean_steps", lengths.mean()),
        ("contact_exceedance_fraction", (counts / lengths).mean()),
        ("tracking_error", (tracking / lengths).mean()),
        ("mean_height", (heights / lengths).mean()),
        ("mean_action_change", (changes / lengths).mean()),
    ):
        np.testing.assert_allclose(value, summary[key], rtol=0, atol=1e-10)
    assert int((~alive).sum()) == summary["failures"]
    old = json.loads((retained_path(meta["reference"]) / "summary.json").read_text())[
        "groups"
    ]
    draws = np.random.default_rng(20261121).integers(128, size=(10000, 128))
    for name, result in summary["paired_differences"].items():
        diff = returns - np.asarray(old[name]["returns"])
        np.testing.assert_allclose(diff.mean(), result["gain"], atol=1e-12)
        np.testing.assert_allclose(
            np.percentile(diff[draws].mean(1), [2.5, 97.5]),
            result["bootstrap95"],
            atol=1e-12,
        )
    audit = {
        "result": "PASS",
        "steps": 1000,
        "worlds": 128,
        "predicted_feasible": feasible_count,
        "actual_successor_outside": misses,
        "direct_predicted_inside": direct_count,
        "direct_actual_outside": direct_misses,
        "first999_predicted_feasible": feasible_first999,
        "first999_actual_successor_outside": misses_first999,
    }
    (root / "verification.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
