"""Reconstruct stratified metrics and paired uncertainty from raw transitions."""

import argparse
import json

from retained_paths import retained_path

import numpy as np
import torch


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", type=retained_path)
    root = cli.parse_args().directory
    meta = json.loads((root / "provenance.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    snapshot = torch.load(
        root / "initial-state.pt", weights_only=True, map_location="cpu"
    )
    for value in snapshot.values():
        for start in (128, 256):
            torch.testing.assert_close(
                value[:128], value[start : start + 128], atol=0, rtol=0
            )
    friction = np.asarray(meta["friction"])
    assert np.all((friction[:64] >= 0.2) & (friction[:64] <= 0.4))
    assert np.all((friction[64:] >= 1.0) & (friction[64:] <= 1.5))
    np.testing.assert_array_equal(
        snapshot["parameters/geom_friction"][:, 0, 0], np.tile(friction, 3)
    )
    alive = np.ones(384, dtype=bool)
    returns, lengths, counts, heights, tracking, changes = [
        np.zeros(384) for _ in range(6)
    ]
    feasible, misses, direct, direct_misses = [
        np.zeros(256, dtype=int) for _ in range(4)
    ]
    thresholds = np.asarray(meta["reward"]["thresholds_bw"], dtype=np.float32)
    theta, beta = meta["cbf"]["threshold"], meta["cbf"]["beta"]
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
            reward = -(exceed & alive & ~terminated).astype(float)
            np.testing.assert_array_equal(reward, row["reward"])
            returns += meta["gamma"] ** step * reward
            lengths += alive
            counts += alive & exceed
            assert np.isfinite(np.asarray(row["action"])[alive]).all()
            np.testing.assert_array_equal(np.asarray(row["action_change"])[:128], 0.0)
            for total, values in (
                (heights, row["height"]),
                (tracking, row["tracking_error"]),
                (changes, row["action_change"]),
            ):
                values = np.asarray(values)
                assert np.isfinite(values[alive]).all()
                total += np.where(alive, values, 0.0)
            diag = row["cbf_diagnostics"]
            assert np.asarray(diag["finite"])[alive[128:]].all()
            b, c = (
                np.asarray(diag["current_margin"]),
                np.asarray(diag["forward_margin"]),
            )
            q = np.asarray(row["successor_nominal_q"])[128:]
            assert np.isfinite(q[alive[128:]]).all()
            valid = (alive & ~terminated)[128:]
            f = valid & (b >= 0) & (c >= 0)
            d = valid & (c + (1 - beta) * b >= 0)
            feasible += f
            misses += f & (q < theta)
            direct += d
            direct_misses += d & (q < theta)
            alive &= ~terminated
    assert step == 999
    groups = {}
    for i, name in enumerate(meta["controllers"]):
        groups[name] = {}
        for label, lo, hi in (("low", 0, 64), ("high", 64, 128), ("overall", 0, 128)):
            sl = slice(i * 128 + lo, i * 128 + hi)
            recorded = summary["groups"][name][label]
            np.testing.assert_allclose(
                returns[sl], recorded["returns"], rtol=0, atol=1e-12
            )
            metrics = {
                "mean_return": returns[sl].mean(),
                "mean_steps": lengths[sl].mean(),
                "contact_exceedance_fraction": (counts[sl] / lengths[sl]).mean(),
                "mean_height": (heights[sl] / lengths[sl]).mean(),
                "tracking_error": (tracking[sl] / lengths[sl]).mean(),
                "mean_action_change": (changes[sl] / lengths[sl]).mean(),
            }
            for k, v in metrics.items():
                np.testing.assert_allclose(v, recorded[k], rtol=0, atol=1e-10)
            metrics["failures"] = int((~alive[sl]).sum())
            assert metrics["failures"] == recorded["failures"]
            if i:
                cs = slice((i - 1) * 128 + lo, (i - 1) * 128 + hi)
                metrics.update(
                    {
                        "predicted_feasible": int(feasible[cs].sum()),
                        "actual_successor_outside": int(misses[cs].sum()),
                        "direct_predicted_inside": int(direct[cs].sum()),
                        "direct_actual_outside": int(direct_misses[cs].sum()),
                    }
                )
            groups[name][label] = metrics
    paired = {}
    rng = np.random.default_rng(20261121)
    low_draw = rng.integers(64, size=(10000, 64))
    high_draw = rng.integers(64, size=(10000, 64)) + 64
    for label, indices in (
        ("low", low_draw),
        ("high", high_draw),
        ("overall", np.concatenate((low_draw, high_draw), axis=1)),
    ):
        paired[label] = {}
        for first, second in ((1, 0), (2, 0), (1, 2)):
            diff = returns.reshape(3, 128)[first] - returns.reshape(3, 128)[second]
            subset = (
                diff[:64] if label == "low" else diff[64:] if label == "high" else diff
            )
            name = meta["controllers"][first] + " minus " + meta["controllers"][second]
            paired[label][name] = {
                "gain": float(subset.mean()),
                "bootstrap95": np.percentile(
                    diff[indices].mean(1), [2.5, 97.5]
                ).tolist(),
            }
    result = {
        "result": "PASS",
        "groups": groups,
        "paired_return_differences": paired,
        "bootstrap": "10000 draws, seed20261121; paired, overall stratified64+64",
    }
    (root / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
