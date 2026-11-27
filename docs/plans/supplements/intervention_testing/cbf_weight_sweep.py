"""One compiled batch, three shared soft-penalty weights, no baseline rerun."""

import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import jax
import numpy as np
import torch

from paired_contact import pair_worlds
from retained_paths import retained_path
from scripts.test_intervention import strict_json, task_registry
from learning.intervention.cbf import CBFController
from learning.intervention.dynamics.mjx import MJXModel, MJXPredictionConfig
from learning.intervention.helpers.artifacts import (
    TorchPolicyArtifact,
    TorchQArtifact,
    file_hash,
)
from learning.intervention.helpers.jax_artifacts import to_jax
from learning.intervention.helpers.objectives import SoftPenaltyObjective, PenaltyConfig
from learning.intervention.helpers.observations import Go2TrotAdapter
from learning.intervention.helpers.solvers import AdamConfig, AdamSolver
from learning.intervention.interface import ControllerConfig, ControllerInput, Resources
from gym.utils.helpers import class_to_dict


class SharedWeightObjective(SoftPenaltyObjective):
    def evaluate(self, context, nominal, action):
        unit = super().evaluate(context, nominal, action)
        return unit._replace(
            loss=unit.distance + context["weight"] * (unit.loss - unit.distance)
        )


def check_weight_equivalence():
    """Check dynamic weights against the existing fixed-weight implementation."""

    def current(c, a):
        return jax.numpy.sin(a).sum()

    def successor(c, a):
        return 0.7 * jax.numpy.cos(a).sum() - 0.3

    nominal = jax.numpy.zeros(12, dtype=jax.numpy.float64)
    action = jax.numpy.linspace(-0.4, 0.5, 12)
    dynamic = SharedWeightObjective(
        PenaltyConfig(-0.1, 0.9, 0.1, 1.0, 1.0), current, successor
    )
    for weight in (1.0, 30.0, 100.0):
        fixed = SoftPenaltyObjective(
            PenaltyConfig(-0.1, 0.9, 0.1, weight, weight), current, successor
        )
        got = dynamic.value_and_grad({"weight": weight}, nominal, action)
        expected = fixed.value_and_grad({}, nominal, action)
        for a, b in zip(got, expected, strict=True):
            np.testing.assert_allclose(
                np.asarray(a), np.asarray(b), atol=1e-11, rtol=1e-11
            )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--policy", type=retained_path, required=True)
    cli.add_argument("--q-artifact", type=retained_path, required=True)
    cli.add_argument("--reference", type=retained_path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    jax.config.update("jax_enable_x64", True)
    check_weight_equivalence()
    baseline = json.loads((args.reference / "provenance.json").read_text())
    manifest = json.loads((args.q_artifact / "manifest.json").read_text())
    assert baseline["cbf"]["prediction_settings"]["dtype"] == "float32"
    assert baseline["cbf"]["weights"] == [10.0, 10.0]
    assert manifest["format"] == "brg-contact-q-v1"
    cfg, train = task_registry.get_cfgs("go2trot")
    cfg, train = copy.deepcopy(cfg), copy.deepcopy(train)
    cfg.seed, cfg.env.num_envs, cfg.env.episode_length_s = 23, 384, 20.0
    task_registry.convert_frequencies_to_params(cfg, train)
    env = task_registry.make_env("go2trot", cfg, device="cuda:0", headless=True)
    controller = CBFController(
        PenaltyConfig(baseline["cbf"]["threshold"], 0.9, 0.1, 1.0, 1.0),
        AdamConfig(2, 0.03),
    )
    try:
        assert env.dt == 0.02 and env.max_episode_length == 1000
        env._resample_commands = lambda _: None
        env._push_robots = lambda: None
        env.commands.copy_(torch.tensor([1.0, 0.0, 0.0], device=env.device))
        adapter = Go2TrotAdapter(env)
        initial_path = args.reference / "initial-state.pt"
        initial = pair_worlds(env, adapter, 128, initial_path)
        torch.save(initial, args.output / "initial-state.pt")
        spec = manifest["policy_spec"]
        binding = adapter.binding(spec["obs_names"])
        binding.validate(spec)
        policy = TorchPolicyArtifact(
            args.policy, spec["actor_cfg"], binding, device=env.device
        )
        q = TorchQArtifact(
            args.q_artifact,
            binding,
            policy_sha256=policy.checkpoint_sha256,
            device=env.device,
        )
        assert baseline["q"] == q.identity
        assert baseline["policy_sha256"] == policy.checkpoint_sha256
        model = MJXModel(adapter, binding, binding, MJXPredictionConfig("float32"))
        assert model.settings == baseline["cbf"]["prediction_settings"]
        controller.build(
            ControllerConfig(tuple(range(384)), str(env.device)),
            Resources(policy, q, model),
        )
        base = controller.objective
        controller.objective = SharedWeightObjective(
            base.config, base.current_q, base.successor_q
        )
        compiled = AdamSolver(controller.adam).compile(controller.objective)
        weights = to_jax(
            torch.tensor(
                [1.0, 30.0, 100.0], dtype=torch.float64, device=env.device
            ).repeat_interleave(128)
        )

        def solve(context, nominal):
            return compiled({**context, "weight": weights}, nominal)

        controller.solve = solve

        def capture():
            obs = env.get_states(binding.obs_names)
            return ControllerInput(obs, obs, adapter.capture())

        inp = capture()
        for start in (128, 256):
            torch.testing.assert_close(
                inp.policy_obs[:128],
                inp.policy_obs[start : start + 128],
                atol=0,
                rtol=0,
            )
        controller.warmup(inp)
        names = ("m1", "m30", "m100")
        provenance = {
            "controllers": names,
            "total_worlds": 384,
            "worlds_per_controller": 128,
            "steps": 1000,
            "seed": 23,
            "control_dt": env.dt,
            "config": class_to_dict(cfg),
            "initial_source": str(initial_path),
            "policy_sha256": policy.checkpoint_sha256,
            "q": q.identity,
            "reward": manifest["reward_spec"],
            "reward_kind": "contact",
            "gamma": manifest["gamma"],
            "model_identity": asdict(model.identity),
            "prediction_settings": model.settings,
            "weights": [1.0, 30.0, 100.0],
            "shared_weights": "each row uses weight_current=weight_forward=m",
            "baseline": str(args.reference),
            "baseline_summary_hash": file_hash(args.reference / "summary.json"),
            "cbf": baseline["cbf"],
            "solver": "one jitted vmapped Adam solve across all384 rows",
            "commands": [1.0, 0.0, 0.0],
            "pushes": False,
            "observation_noise": False,
            "script_sha256": file_hash(Path(__file__)),
        }
        (args.output / "provenance.json").write_text(strict_json(provenance))
        alive = torch.ones(384, dtype=torch.bool, device=env.device)
        returns = torch.zeros(384, dtype=torch.float64, device=env.device)
        lengths, counts, height_sum, tracking_sum, change_sum = [
            torch.zeros_like(returns) for _ in range(5)
        ]
        feet = [
            env._backend.body_names.index(n)
            for n in manifest["reward_spec"]["foot_names"]
        ]
        limits = torch.tensor(
            manifest["reward_spec"]["thresholds_bw"], device=env.device
        )
        torch.cuda.synchronize()
        start = time.perf_counter()
        with (args.output / "steps.jsonl").open("w") as stream, torch.inference_mode():
            for t in range(1000):
                output = controller.action(capture())
                assert bool(output.diagnostics["finite"][alive].all())
                assert bool(torch.isfinite(output.action[alive]).all())
                env.set_states(
                    binding.action_names,
                    torch.where(alive[:, None], output.action, 0.0),
                )
                env.step()
                if t < 999 and bool(env.timed_out.any()):
                    raise RuntimeError("unexpected timeout")
                loads = (
                    env.contact_forces.reshape(384, -1, 3)[:, feet, 2] / env.bodyweight
                )
                assert bool(torch.isfinite(loads[alive]).all())
                exceed = (loads > limits).any(-1)
                reward = -(exceed & alive & ~env.terminated).to(torch.float64)
                returns += manifest["gamma"] ** t * reward
                lengths += alive
                counts += alive & exceed
                height_sum += torch.where(alive, env.root_states[:, 2], 0.0)
                tracking = torch.linalg.vector_norm(
                    env.base_lin_vel[:, :2] - env.commands[:, :2], dim=-1
                )
                tracking_sum += torch.where(alive, tracking, 0.0)
                change_sum += torch.where(
                    alive, output.diagnostics["action_change"], 0.0
                )
                stream.write(
                    strict_json(
                        {
                            "step": t,
                            "active": alive.cpu().tolist(),
                            "reward": reward.cpu().tolist(),
                            "terminated": env.terminated.cpu().tolist(),
                            "height": env.root_states[:, 2].cpu().tolist(),
                            "contact_load_bw": loads.cpu().tolist(),
                            "action": output.action.cpu().tolist(),
                            "tracking_error": tracking.cpu().tolist(),
                            "action_change": output.diagnostics["action_change"]
                            .cpu()
                            .tolist(),
                            "cbf_diagnostics": [
                                {
                                    k: v[i * 128 : (i + 1) * 128].cpu().tolist()
                                    for k, v in output.diagnostics.items()
                                }
                                for i in range(3)
                            ],
                        }
                    )
                    + "\n"
                )
                alive &= ~env.terminated
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        values = returns.cpu().numpy().reshape(3, 128)
        old = json.loads((args.reference / "summary.json").read_text())["groups"]
        draw = np.random.default_rng(20261120).integers(128, size=(10000, 128))
        summary = {"wall_seconds": elapsed, "groups": {}, "paired_differences": {}}
        for i, name in enumerate(names):
            sl = slice(i * 128, (i + 1) * 128)
            summary["groups"][name] = {
                "mean_return": float(values[i].mean()),
                "returns": values[i].tolist(),
                "return_bootstrap95": np.percentile(
                    values[i][draw].mean(1), [2.5, 97.5]
                ).tolist(),
                "failures": int((~alive[sl]).sum()),
                "mean_steps": float(lengths[sl].mean()),
                "mean_height": float((height_sum[sl] / lengths[sl]).mean()),
                "tracking_error": float((tracking_sum[sl] / lengths[sl]).mean()),
                "contact_exceedance_fraction": float((counts[sl] / lengths[sl]).mean()),
                "mean_action_change": float((change_sum[sl] / lengths[sl]).mean()),
            }
            summary["paired_differences"][name] = {}
            for ref in ("cbf", "deterministic_plain"):
                diff = values[i] - np.asarray(old[ref]["returns"])
                summary["paired_differences"][name][ref] = {
                    "gain": float(diff.mean()),
                    "bootstrap95": np.percentile(
                        diff[draw].mean(1), [2.5, 97.5]
                    ).tolist(),
                }
        (args.output / "summary.json").write_text(strict_json(summary))
        print(
            strict_json(
                {
                    "wall_seconds": elapsed,
                    "groups": {
                        name: {k: v for k, v in group.items() if k != "returns"}
                        for name, group in summary["groups"].items()
                    },
                    "paired_differences": summary["paired_differences"],
                }
            )
        )
    finally:
        controller.close()
        env._backend.close()


if __name__ == "__main__":
    main()
