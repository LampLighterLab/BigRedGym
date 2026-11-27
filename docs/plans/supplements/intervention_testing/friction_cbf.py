"""One matched batch with low/high friction and nominal/privileged CBF."""

import argparse
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import jax
import torch

from paired_contact import pair_worlds
from retained_paths import retained_path
from nominal_cbf import nominal_state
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


def mixed_state(state, nominal):
    """256 CBF rows: fixed nominal first128, privileged final128."""
    native = replace(
        state.native,
        env_ids=state.native.env_ids[128:],
        integration={k: v[128:] for k, v in state.native.integration.items()},
        model_parameters={k: v[128:] for k, v in state.native.model_parameters.items()},
    )
    live = replace(
        state, native=native, task={k: v[128:] for k, v in state.task.items()}
    )
    fixed = nominal_state(live, nominal)
    parameters = {
        k: torch.cat((fixed.native.model_parameters[k][:128], v[128:]))
        for k, v in live.native.model_parameters.items()
    }
    task = dict(live.task)
    for k in ("p_gains", "d_gains"):
        task[k] = torch.cat((fixed.task[k][:128], live.task[k][128:]))
    return replace(live, native=replace(native, model_parameters=parameters), task=task)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--policy", type=retained_path, required=True)
    cli.add_argument("--q-artifact", type=retained_path, required=True)
    cli.add_argument("--reference", type=retained_path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    jax.config.update("jax_enable_x64", True)
    reference = json.loads((args.reference / "provenance.json").read_text())
    manifest = json.loads((args.q_artifact / "manifest.json").read_text())
    cfg, train = task_registry.get_cfgs("go2trot")
    cfg, train = copy.deepcopy(cfg), copy.deepcopy(train)
    cfg.seed, cfg.env.num_envs, cfg.env.episode_length_s = 37, 384, 20.0
    task_registry.convert_frequencies_to_params(cfg, train)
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
        PenaltyConfig(reference["cbf"]["threshold"], 0.9, 0.1, 10.0, 10.0),
        AdamConfig(2, 0.03),
    )
    try:
        expected = copy.deepcopy(reference["config"])
        expected["env"]["num_envs"], expected["seed"] = 384, 37
        assert class_to_dict(cfg) == expected
        assert env.dt == 0.02 and env.max_episode_length == 1000
        env._resample_commands = lambda _: None
        env._push_robots = lambda: None
        env.commands.copy_(torch.tensor([1.0, 0.0, 0.0], device=env.device))
        generator = torch.Generator(device=env.device).manual_seed(37)
        friction = torch.cat(
            (
                0.2 + 0.2 * torch.rand(64, generator=generator, device=env.device),
                1.0 + 0.5 * torch.rand(64, generator=generator, device=env.device),
            )
        )
        env._backend.set_contact_friction(
            torch.arange(384, device=env.device), friction.repeat(3)
        )
        adapter = Go2TrotAdapter(env)
        initial = pair_worlds(env, adapter, 128)
        torch.save(initial, args.output / "initial-state.pt")
        torch.testing.assert_close(
            initial["parameters/geom_friction"][:, 0, 0],
            friction.repeat(3).cpu(),
            atol=0,
            rtol=0,
        )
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
            q.identity == reference["q"]
            and policy.checkpoint_sha256 == reference["policy_sha256"]
        )
        assert manifest["format"] == "brg-contact-q-v1"
        model = MJXModel(adapter, binding, binding, MJXPredictionConfig("float32"))
        assert model.settings == reference["cbf"]["prediction_settings"]
        controller.build(
            ControllerConfig(tuple(range(128, 384)), str(env.device)),
            Resources(policy, q, model),
        )

        def capture():
            obs = env.get_states(binding.obs_names)[128:]
            return ControllerInput(obs, obs, mixed_state(adapter.capture(), nominal))

        before = adapter.capture()
        mixed = mixed_state(before, nominal)
        for k, v in mixed.native.model_parameters.items():
            torch.testing.assert_close(
                v[:128],
                nominal.native.model_parameters[k].expand_as(v[:128]),
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                v[128:], before.native.model_parameters[k][256:], atol=0, rtol=0
            )
        for k, v in mixed.task.items():
            if k in ("p_gains", "d_gains"):
                torch.testing.assert_close(
                    v[:128], nominal.task[k].expand_as(v[:128]), atol=0, rtol=0
                )
            else:
                torch.testing.assert_close(
                    v[:128], before.task[k][128:256], atol=0, rtol=0
                )
            torch.testing.assert_close(v[128:], before.task[k][256:], atol=0, rtol=0)
        controller.warmup(capture())
        after = adapter.capture()
        for a, b in (
            (before.native.integration, after.native.integration),
            (before.native.model_parameters, after.native.model_parameters),
            (before.task, after.task),
        ):
            for k in a:
                torch.testing.assert_close(a[k], b[k], atol=0, rtol=0)
        provenance = {
            "controllers": ["deterministic_plain", "nominal_cbf", "privileged_cbf"],
            "seed": 37,
            "total_worlds": 384,
            "worlds_per_controller": 128,
            "steps": 1000,
            "control_dt": env.dt,
            "friction_ranges": {"low": [0.2, 0.4], "high": [1.0, 1.5]},
            "friction": friction.cpu().tolist(),
            "friction_rng": "separate CUDA generator seed37; first64 low, next64 high",
            "config": class_to_dict(cfg),
            "nominal_config": class_to_dict(nominal_cfg),
            "physical_override": "snapshot friction overrides configured startup range",
            "cbf": reference["cbf"],
            "prediction_override": "nominal first128 CBF rows, live final128",
            "policy_sha256": policy.checkpoint_sha256,
            "q": q.identity,
            "reward": manifest["reward_spec"],
            "gamma": manifest["gamma"],
            "script_sha256": file_hash(Path(__file__)),
            "warmup_preserves_evaluator": True,
            "execution": "one256-row CBF solve plus plain128; one384-world step",
        }
        (args.output / "provenance.json").write_text(strict_json(provenance))
        alive = torch.ones(384, dtype=torch.bool, device=env.device)
        returns = torch.zeros(384, dtype=torch.float64, device=env.device)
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
                obs = env.get_states(binding.obs_names)
                mean = policy.action(obs)
                output = controller.action(capture())
                assert bool(output.diagnostics["finite"][alive[128:]].all())
                action = torch.cat((mean[:128], output.action))
                assert bool(torch.isfinite(action[alive]).all())
                change = torch.linalg.vector_norm(action - mean, dim=-1)
                env.set_states(
                    binding.action_names, torch.where(alive[:, None], action, 0.0)
                )
                env.step()
                assert t == 999 or not bool(env.timed_out.any())
                loads = (
                    env.contact_forces.reshape(384, -1, 3)[:, feet, 2] / env.bodyweight
                )
                assert bool(torch.isfinite(loads[alive]).all())
                exceed = (loads > limits).any(-1)
                reward = -(exceed & alive & ~env.terminated).to(torch.float64)
                obs = env.get_states(binding.obs_names)
                successor = q.predict(obs, policy.action(obs))
                tracking = torch.linalg.vector_norm(
                    env.base_lin_vel[:, :2] - env.commands[:, :2], dim=-1
                )
                returns += manifest["gamma"] ** t * reward
                lengths += alive
                counts += alive & exceed
                heights += torch.where(alive, env.root_states[:, 2], 0.0)
                tracking_sum += torch.where(alive, tracking, 0.0)
                changes += torch.where(alive, change, 0.0)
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
                            "action": action.cpu().tolist(),
                            "action_change": change.cpu().tolist(),
                            "tracking_error": tracking.cpu().tolist(),
                            "successor_nominal_q": successor.cpu().tolist(),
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
        summary = {"wall_seconds": time.perf_counter() - start, "groups": {}}
        for i, name in enumerate(provenance["controllers"]):
            summary["groups"][name] = {}
            for label, start_index, end_index in (
                ("low", 0, 64),
                ("high", 64, 128),
                ("overall", 0, 128),
            ):
                sl = slice(i * 128 + start_index, i * 128 + end_index)
                summary["groups"][name][label] = {
                    "mean_return": float(returns[sl].mean()),
                    "returns": returns[sl].cpu().tolist(),
                    "failures": int((~alive[sl]).sum()),
                    "mean_steps": float(lengths[sl].mean()),
                    "mean_height": float((heights[sl] / lengths[sl]).mean()),
                    "tracking_error": float((tracking_sum[sl] / lengths[sl]).mean()),
                    "contact_exceedance_fraction": float(
                        (counts[sl] / lengths[sl]).mean()
                    ),
                    "mean_action_change": float((changes[sl] / lengths[sl]).mean()),
                }
        (args.output / "summary.json").write_text(strict_json(summary))
        print("Completed 384 worlds x1000 steps; loop seconds", summary["wall_seconds"])
    finally:
        controller.close()
        env._backend.close()


if __name__ == "__main__":
    main()
