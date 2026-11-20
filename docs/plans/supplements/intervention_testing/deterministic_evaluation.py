"""One matched deterministic-policy rollout, scoring both recorded rewards."""

import argparse
import copy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import numpy as np
import torch

from paired_contact import pair_worlds
from scripts.test_intervention import strict_json, task_registry
from learning.intervention.helpers.artifacts import TorchPolicyArtifact, file_hash
from learning.intervention.helpers.observations import Go2TrotAdapter
from learning.intervention.interface import ControllerConfig, ControllerInput, Resources
from learning.intervention.plain import PlainController
from gym.utils.helpers import class_to_dict


def reconstruct(path, metadata):
    """CPU reconstruction from recorded float32 features, not controller scores."""
    alive = np.ones(128, dtype=bool)
    total = {name: np.zeros(128) for name in ("height", "contact")}
    height_spec = metadata["rewards"]["height"]
    limits = np.asarray(metadata["rewards"]["contact"]["thresholds_bw"], np.float32)
    with path.open() as stream:
        for step, line in enumerate(stream):
            row = json.loads(line)
            assert row["step"] == step
            np.testing.assert_array_equal(row["active"], alive)
            height = np.asarray(row["height"], np.float32)
            loads = np.asarray(row["contact_load_bw"], np.float32)
            terminal = np.asarray(row["terminated"], bool)
            assert np.isfinite(height[alive]).all()
            assert np.isfinite(loads[alive]).all()
            inside = np.abs(height - np.float32(height_spec["reference_height_m"]))
            inside = inside <= np.float32(height_spec["bound_m"])
            observed = np.where(
                inside, height_spec["inside_reward"], height_spec["outside_reward"]
            )
            rewards = {
                "height": np.where(alive, observed, -1.0),
                "contact": -((loads > limits).any(1) & alive & ~terminal).astype(float),
            }
            for name, values in rewards.items():
                np.testing.assert_array_equal(values, row["rewards"][name])
                total[name] += metadata["gamma"][name] ** step * values
            alive &= ~terminal
    assert step == 999
    return total, alive


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--policy", type=Path, required=True)
    cli.add_argument("--height-artifact", type=Path, required=True)
    cli.add_argument("--contact-artifact", type=Path, required=True)
    cli.add_argument("--height-baseline", type=Path, required=True)
    cli.add_argument("--contact-baseline", type=Path, required=True)
    cli.add_argument("--contact-variants", type=Path, required=True)
    cli.add_argument("--initial-state", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifests = {
        name: json.loads((directory / "manifest.json").read_text())
        for name, directory in (
            ("height", args.height_artifact),
            ("contact", args.contact_artifact),
        )
    }
    spec = manifests["contact"]["policy_spec"]
    cfg, train = task_registry.get_cfgs("go2trot")
    cfg, train = copy.deepcopy(cfg), copy.deepcopy(train)
    cfg.seed, cfg.env.num_envs, cfg.env.episode_length_s = 17, 128, 20.0
    task_registry.convert_frequencies_to_params(cfg, train)
    env = task_registry.make_env("go2trot", cfg, device="cuda:0", headless=True)
    controller = PlainController()
    try:
        assert env.dt == 0.02 and env.max_episode_length == 1000
        env._resample_commands = lambda _: None
        env._push_robots = lambda: None
        env.commands.copy_(torch.tensor([1.0, 0.0, 0.0], device=env.device))
        adapter = Go2TrotAdapter(env)
        initial = pair_worlds(env, adapter, 128, args.initial_state)
        original = torch.load(args.initial_state, map_location="cpu", weights_only=True)
        for key, value in initial.items():
            torch.testing.assert_close(value, original[key][:128], atol=0, rtol=0)
        torch.save(initial, args.output / "initial-state.pt")
        binding = adapter.binding(spec["obs_names"])
        binding.validate(spec)
        policy = TorchPolicyArtifact(
            args.policy, spec["actor_cfg"], binding, device=env.device
        )
        assert policy.checkpoint_sha256 == spec["checkpoint_sha256"]
        controller.build(
            ControllerConfig(tuple(range(128)), str(env.device)), Resources(policy)
        )
        controller.warmup(ControllerInput(env.get_states(binding.obs_names)))
        reference = {
            "height": args.height_baseline,
            "contact": args.contact_baseline,
            "contact_variants": args.contact_variants,
        }
        for name, directory in reference.items():
            prior = json.loads((directory / "provenance.json").read_text())
            assert prior["policy_sha256"] == policy.checkpoint_sha256
            assert prior["steps"] == 1000 and prior["control_dt"] == env.dt
            reward = "height" if name == "height" else "contact"
            assert prior["reward"] == manifests[reward]["reward_spec"]
            assert prior["gamma"] == manifests[reward]["gamma"]
            previous_state = torch.load(
                directory / "initial-state.pt", map_location="cpu", weights_only=True
            )
            for key, value in initial.items():
                torch.testing.assert_close(
                    value, previous_state[key][:128], atol=0, rtol=0
                )
        metadata = {
            "policy_sha256": policy.checkpoint_sha256,
            "controller": "deterministic_plain",
            "seed": 17,
            "worlds": 128,
            "steps": 1000,
            "control_dt": env.dt,
            "config": class_to_dict(cfg),
            "rewards": {k: v["reward_spec"] for k, v in manifests.items()},
            "gamma": {k: v["gamma"] for k, v in manifests.items()},
            "initial_source": str(args.initial_state),
            "reference_hashes": {
                k: file_hash(p / "summary.json") for k, p in reference.items()
            },
            "commands": [1.0, 0.0, 0.0],
            "pushes": False,
            "observation_noise": False,
            "failure": "no reset; contact zero continuation; height -1 to horizon",
            "script_sha256": file_hash(Path(__file__)),
        }
        (args.output / "provenance.json").write_text(strict_json(metadata))
        alive = torch.ones(128, dtype=torch.bool, device=env.device)
        totals = {
            k: torch.zeros(128, dtype=torch.float64, device=env.device)
            for k in manifests
        }
        lengths = torch.zeros_like(totals["contact"])
        counts, height_sum, tracking_sum = [torch.zeros_like(lengths) for _ in range(3)]
        foot_ids = [
            env._backend.body_names.index(n)
            for n in metadata["rewards"]["contact"]["foot_names"]
        ]
        limits = torch.tensor(
            metadata["rewards"]["contact"]["thresholds_bw"], device=env.device
        )
        height_spec = metadata["rewards"]["height"]
        torch.cuda.synchronize()
        start = time.perf_counter()
        with (args.output / "steps.jsonl").open("w") as stream, torch.inference_mode():
            for t in range(1000):
                output = controller.action(
                    ControllerInput(env.get_states(binding.obs_names))
                )
                assert bool(output.diagnostics["finite"][alive].all())
                assert bool(torch.isfinite(output.action[alive]).all())
                env.set_states(
                    binding.action_names,
                    torch.where(alive[:, None], output.action, 0.0),
                )
                env.step()
                if t < 999 and bool(env.timed_out.any()):
                    raise RuntimeError("unexpected timeout")
                height = env.root_states[:, 2]
                loads = (
                    env.contact_forces.reshape(128, -1, 3)[:, foot_ids, 2]
                    / env.bodyweight
                )
                assert bool(
                    torch.isfinite(height[alive]).all()
                    & torch.isfinite(loads[alive]).all()
                )
                exceed = (loads > limits).any(-1)
                inside = (
                    height - height_spec["reference_height_m"]
                ).abs() <= height_spec["bound_m"]
                observed = torch.where(
                    inside, height_spec["inside_reward"], height_spec["outside_reward"]
                )
                rewards = {
                    "height": torch.where(alive, observed, -1.0).to(torch.float64),
                    "contact": -(exceed & alive & ~env.terminated).to(torch.float64),
                }
                for name, reward in rewards.items():
                    totals[name] += metadata["gamma"][name] ** t * reward
                lengths += alive
                counts += alive & exceed
                height_sum += torch.where(alive, height, 0.0)
                tracking_sum += torch.where(
                    alive,
                    torch.linalg.vector_norm(
                        env.base_lin_vel[:, :2] - env.commands[:, :2], dim=-1
                    ),
                    0.0,
                )
                stream.write(
                    strict_json(
                        {
                            "step": t,
                            "active": alive.cpu().tolist(),
                            "terminated": env.terminated.cpu().tolist(),
                            "height": height.cpu().tolist(),
                            "contact_load_bw": loads.cpu().tolist(),
                            "rewards": {
                                k: v.cpu().tolist() for k, v in rewards.items()
                            },
                            "action": output.action.cpu().tolist(),
                        }
                    )
                    + "\n"
                )
                alive &= ~env.terminated
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        reconstructed, survivors = reconstruct(args.output / "steps.jsonl", metadata)
        for name, values in totals.items():
            np.testing.assert_allclose(
                reconstructed[name], values.cpu().numpy(), rtol=0, atol=1e-12
            )
        np.testing.assert_array_equal(survivors, alive.cpu().numpy())
        draws = np.random.default_rng(20261120).integers(128, size=(10000, 128))
        result = {
            "wall_seconds": elapsed,
            "verified": True,
            "failures": int((~alive).sum()),
            "mean_steps": float(lengths.mean()),
            "mean_height": float((height_sum / lengths).mean()),
            "tracking_error": float((tracking_sum / lengths).mean()),
            "contact_exceedance_fraction": float((counts / lengths).mean()),
            "returns": {},
            "comparisons": {},
        }
        for name, values in reconstructed.items():
            result["returns"][name] = {
                "mean": float(values.mean()),
                "values": values.tolist(),
                "bootstrap95": np.percentile(
                    values[draws].mean(1), [2.5, 97.5]
                ).tolist(),
            }
        for category, directory in reference.items():
            reward = "height" if category == "height" else "contact"
            prior = json.loads((directory / "summary.json").read_text())["groups"]
            for method, summary in prior.items():
                difference = reconstructed[reward] - np.asarray(summary["returns"])
                result["comparisons"][category + "/" + method] = {
                    "deterministic_minus_reference": float(difference.mean()),
                    "bootstrap95": np.percentile(
                        difference[draws].mean(1), [2.5, 97.5]
                    ).tolist(),
                }
        (args.output / "summary.json").write_text(strict_json(result))
        compact = dict(result)
        compact["returns"] = {
            k: {key: v for key, v in val.items() if key != "values"}
            for k, val in result["returns"].items()
        }
        print(strict_json(compact))
    finally:
        controller.close()
        env._backend.close()


if __name__ == "__main__":
    main()
