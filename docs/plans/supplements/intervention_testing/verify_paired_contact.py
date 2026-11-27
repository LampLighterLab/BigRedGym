"""Independently reconstruct recorded contact returns and initial pairing."""

import argparse
import json

from retained_paths import retained_path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=retained_path)
    args = parser.parse_args()
    p = args.directory
    metadata = json.loads((p / "provenance.json").read_text())
    result = json.loads((p / "summary.json").read_text())
    worlds = metadata["total_worlds"]
    names = (
        metadata["controllers"]
        if "controllers" in metadata
        else ["stochastic_plain", "max_Q"]
    )
    snapshot = torch.load(p / "initial-state.pt", map_location="cpu", weights_only=True)
    for name, value in snapshot.items():
        for start in range(128, worlds, 128):
            torch.testing.assert_close(
                value[:128], value[start : start + 128], atol=0, rtol=0, msg=name
            )
    if "initial_source" in metadata and metadata["initial_source"] != "None":
        source = torch.load(
            retained_path(metadata["initial_source"]),
            map_location="cpu",
            weights_only=True,
        )
        for key, value in snapshot.items():
            torch.testing.assert_close(value[:128], source[key][:128], atol=0, rtol=0)
    alive = np.ones(worlds, dtype=bool)
    total = np.zeros(worlds)
    counts = np.zeros(worlds)
    lengths = np.zeros(worlds)
    tracking_sum, height_sum, change_sum, feasible = [
        np.zeros(worlds) for _ in range(4)
    ]
    contact = (
        metadata["contact_reference"]
        if "contact_reference" in metadata
        else metadata["reward"]
    )
    threshold = np.asarray(contact["thresholds_bw"], dtype=np.float32)
    with (p / "steps.jsonl").open() as stream:
        for step, line in enumerate(stream):
            record = json.loads(line)
            assert record["step"] == step
            np.testing.assert_array_equal(record["active"], alive)
            terminated = np.asarray(record["terminated"], dtype=bool)
            loads = np.asarray(record["contact_load_bw"], dtype=np.float32)
            if not np.isfinite(loads[alive]).all():
                raise ValueError("invalid live forces")
            exceed = (loads > threshold).any(axis=1)
            if metadata.get("reward_kind", "contact") == "contact":
                reward = -(exceed & alive & ~terminated).astype(float)
            else:
                spec = metadata["reward"]
                height = np.asarray(record["height"], dtype=np.float32)
                assert np.isfinite(height[alive]).all()
                inside = np.abs(
                    height - np.float32(spec["reference_height_m"])
                ) <= np.float32(spec["bound_m"])
                observed = np.where(
                    inside, spec["inside_reward"], spec["outside_reward"]
                )
                reward = np.where(alive, observed, -1.0)
            np.testing.assert_array_equal(reward, record["reward"])
            if "selected_index" in record:
                indices = np.asarray(record["selected_index"])
                assert np.all(indices[:128] == 0) and np.all(
                    (indices >= 0) & (indices < 8)
                )
            else:
                assert names in (["loose_tolerance", "float32"], ["m1", "m30", "m100"])
                finite = np.concatenate(
                    [d["finite"] for d in record["cbf_diagnostics"]]
                )
                assert finite[alive].all()
                assert np.isfinite(np.asarray(record["action"])[alive]).all()
            total += metadata["gamma"] ** step * reward
            counts += alive & exceed
            lengths += alive
            if "deterministic_plain" in names:
                row_tracking = np.asarray(record["tracking_error"])
                tracking_sum += np.where(alive, row_tracking, 0.0)
                height_sum += np.where(alive, np.asarray(record["height"]), 0.0)
                change = np.asarray(record["action_change"])
                change_sum += np.where(alive, change, 0.0)
                assert np.isfinite(row_tracking[alive]).all()
                assert np.all(change[384:][alive[384:]] == 0)
                q = np.asarray(record["current_nominal_q"], dtype=np.float32)
                feasible += alive & (q >= np.float32(metadata["cbf"]["threshold"]))
            alive &= ~terminated
    assert step == 999
    for i, name in enumerate(names):
        group = result["groups"][name]
        sl = slice(i * 128, (i + 1) * 128)
        np.testing.assert_allclose(total[sl], group["returns"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            (counts[sl] / lengths[sl]).mean(),
            group["contact_exceedance_fraction"],
            atol=1e-12,
        )
        assert int((~alive[sl]).sum()) == group["failures"]
        if "deterministic_plain" in names:
            for values, key in (
                (tracking_sum, "tracking_error"),
                (height_sum, "mean_height"),
                (change_sum, "mean_action_change"),
                (feasible, "nominal_q_above_threshold_fraction"),
            ):
                np.testing.assert_allclose(
                    (values[sl] / lengths[sl]).mean(), group[key], atol=1e-10, rtol=0
                )
    print("PASS: exact pairing, 1000 batched steps, masks, rewards, returns, failures")


if __name__ == "__main__":
    main()
