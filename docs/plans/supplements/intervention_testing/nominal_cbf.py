"""Fixed nominal prediction physics against retained seed-23 contact baselines."""

import argparse
import copy
from dataclasses import replace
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
from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.utils.helpers import class_to_dict
from scripts.test_intervention import strict_json, task_registry
from learning.intervention.cbf import CBFController
from learning.intervention.dynamics.mjx import MJXModel, MJXPredictionConfig
from learning.intervention.helpers.artifacts import (
    TorchPolicyArtifact,
    TorchQArtifact,
    file_hash,
)
from learning.intervention.helpers.objectives import PenaltyConfig
from learning.intervention.helpers.observations import Go2TrotAdapter
from learning.intervention.helpers.solvers import AdamConfig
from learning.intervention.interface import ControllerConfig, ControllerInput, Resources


def nominal_state(state, nominal):
    """Replace only physical parameters/gains; never mutate live snapshots."""
    count = state.native.env_ids.numel()
    parameters = {
        k: v.expand(count, *v.shape[1:])
        for k, v in nominal.native.model_parameters.items()
    }
    task = dict(state.task)
    for key in ("p_gains", "d_gains"):
        value = nominal.task[key]
        task[key] = value.expand(count, *value.shape[1:])
    return replace(
        state, native=replace(state.native, model_parameters=parameters), task=task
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
    baseline = json.loads((args.reference / "provenance.json").read_text())
    manifest = json.loads((args.q_artifact / "manifest.json").read_text())
    cfg, train = task_registry.get_cfgs("go2trot")
    cfg, train = copy.deepcopy(cfg), copy.deepcopy(train)
    cfg.seed, cfg.env.num_envs, cfg.env.episode_length_s = 23, 128, 20.0
    task_registry.convert_frequencies_to_params(cfg, train)
    expected = copy.deepcopy(baseline["config"])
    expected["env"]["num_envs"] = 128
    nominal_cfg = copy.deepcopy(cfg)
    nominal_cfg.env.num_envs = 1
    apply_domain_randomization_override(nominal_cfg, "off")
    nominal_env = task_registry.make_env(
        "go2trot", nominal_cfg, device="cuda:0", headless=True
    )
    try:
        nominal = Go2TrotAdapter(nominal_env).capture()
    finally:
        nominal_env._backend.close()
    torch.save(
        {
            **{
                f"parameters/{k}": v.cpu()
                for k, v in nominal.native.model_parameters.items()
            },
            **{f"task/{k}": nominal.task[k].cpu() for k in ("p_gains", "d_gains")},
        },
        args.output / "nominal-parameters.pt",
    )
    env = task_registry.make_env("go2trot", cfg, device="cuda:0", headless=True)
    controller = CBFController(
        PenaltyConfig(baseline["cbf"]["threshold"], 0.9, 0.1, 10.0, 10.0),
        AdamConfig(2, 0.03),
    )
    try:
        assert class_to_dict(cfg) == expected, "config changed since baseline"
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
        assert (
            q.identity == baseline["q"]
            and policy.checkpoint_sha256 == baseline["policy_sha256"]
        )
        assert manifest["format"] == "brg-contact-q-v1"
        model = MJXModel(adapter, binding, binding, MJXPredictionConfig("float32"))
        assert model.settings == baseline["cbf"]["prediction_settings"]
        controller.build(
            ControllerConfig(tuple(range(128)), str(env.device)),
            Resources(policy, q, model),
        )

        def capture():
            obs = env.get_states(binding.obs_names)
            return ControllerInput(obs, obs, nominal_state(adapter.capture(), nominal))

        before = adapter.capture()
        modified = nominal_state(before, nominal)
        assert modified.native.integration is before.native.integration
        differences = {}
        for key, value in modified.native.model_parameters.items():
            torch.testing.assert_close(
                value, value[:1].expand_as(value), atol=0, rtol=0
            )
            differences[key] = (
                float((value - before.native.model_parameters[key]).abs().max())
                if value.numel()
                else 0.0
            )
        for key in before.task:
            if key not in ("p_gains", "d_gains"):
                assert modified.task[key] is before.task[key]
            else:
                differences[key] = float(
                    (modified.task[key] - before.task[key]).abs().max()
                )
        assert differences["body_mass"] > 0 and differences["geom_friction"] > 0
        assert differences["p_gains"] > 0 and differences["d_gains"] > 0
        controller.warmup(capture())
        after = adapter.capture()
        for original, current in (
            (before.native.integration, after.native.integration),
            (before.native.model_parameters, after.native.model_parameters),
            (before.task, after.task),
        ):
            for key in original:
                torch.testing.assert_close(original[key], current[key], atol=0, rtol=0)
        provenance = {
            "controllers": ["nominal_cbf"],
            "total_worlds": 128,
            "worlds_per_controller": 128,
            "steps": 1000,
            "seed": 23,
            "control_dt": env.dt,
            "config": class_to_dict(cfg),
            "nominal_config": class_to_dict(nominal_cfg),
            "initial_source": str(initial_path),
            "initial_source_hash": file_hash(initial_path),
            "policy_sha256": policy.checkpoint_sha256,
            "q": q.identity,
            "reward": manifest["reward_spec"],
            "gamma": manifest["gamma"],
            "cbf": baseline["cbf"],
            "prediction_parameter_override": "nominal-parameters.pt",
            "max_abs_parameter_difference": differences,
            "reference": str(args.reference),
            "reference_summary_hash": file_hash(args.reference / "summary.json"),
            "script_sha256": file_hash(Path(__file__)),
            "warmup_preserves_evaluator": True,
        }
        (args.output / "provenance.json").write_text(strict_json(provenance))
        alive = torch.ones(128, dtype=torch.bool, device=env.device)
        returns = torch.zeros(128, dtype=torch.float64, device=env.device)
        lengths, counts, heights, tracking_sum, changes = [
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
                assert t == 999 or not bool(env.timed_out.any())
                loads = (
                    env.contact_forces.reshape(128, -1, 3)[:, feet, 2] / env.bodyweight
                )
                assert bool(torch.isfinite(loads[alive]).all())
                exceed = (loads > limits).any(-1)
                reward = -(exceed & alive & ~env.terminated).to(torch.float64)
                obs = env.get_states(binding.obs_names)
                successor_q = q.predict(obs, policy.action(obs))
                tracking = torch.linalg.vector_norm(
                    env.base_lin_vel[:, :2] - env.commands[:, :2], dim=-1
                )
                returns += manifest["gamma"] ** t * reward
                lengths += alive
                counts += alive & exceed
                heights += torch.where(alive, env.root_states[:, 2], 0.0)
                tracking_sum += torch.where(alive, tracking, 0.0)
                changes += torch.where(alive, output.diagnostics["action_change"], 0.0)
                stream.write(
                    strict_json(
                        {
                            "step": t,
                            "active": alive.cpu().tolist(),
                            "reward": reward.cpu().tolist(),
                            "terminated": env.terminated.cpu().tolist(),
                            "timed_out": env.timed_out.cpu().tolist(),
                            "height": env.root_states[:, 2].cpu().tolist(),
                            "contact_load_bw": loads.cpu().tolist(),
                            "action": output.action.cpu().tolist(),
                            "tracking_error": tracking.cpu().tolist(),
                            "successor_nominal_q": successor_q.cpu().tolist(),
                            "cbf_diagnostics": {
                                k: v.cpu().tolist()
                                for k, v in output.diagnostics.items()
                            },
                        }
                    )
                    + "\n"
                )
                alive &= ~env.terminated
        torch.cuda.synchronize()
        values = returns.cpu().numpy()
        draw = np.random.default_rng(20261121).integers(128, size=(10000, 128))
        old = json.loads((args.reference / "summary.json").read_text())["groups"]
        summary = {
            "wall_seconds": time.perf_counter() - start,
            "mean_return": float(values.mean()),
            "returns": values.tolist(),
            "failures": int((~alive).sum()),
            "mean_steps": float(lengths.mean()),
            "mean_height": float((heights / lengths).mean()),
            "tracking_error": float((tracking_sum / lengths).mean()),
            "contact_exceedance_fraction": float((counts / lengths).mean()),
            "mean_action_change": float((changes / lengths).mean()),
            "paired_differences": {},
        }
        for name in ("deterministic_plain", "cbf"):
            diff = values - np.asarray(old[name]["returns"])
            summary["paired_differences"][name] = {
                "gain": float(diff.mean()),
                "bootstrap95": np.percentile(diff[draw].mean(1), [2.5, 97.5]).tolist(),
            }
        (args.output / "summary.json").write_text(strict_json(summary))
        print(strict_json({k: v for k, v in summary.items() if k != "returns"}))
    finally:
        controller.close()
        env._backend.close()


if __name__ == "__main__":
    main()
