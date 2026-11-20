"""Two prediction configurations, simultaneous evaluator worlds; baseline reused."""

import argparse
import copy
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import jax
import numpy as np
import torch

from paired_contact import pair_worlds
from scripts.test_intervention import strict_json, task_registry
from learning.intervention.cbf import CBFController
from learning.intervention.dynamics.interface import PredictionState
from learning.intervention.dynamics.metadata import model_hash
from learning.intervention.dynamics.mjx import MJXModel, MJXPredictionConfig
from learning.intervention.helpers.artifacts import (
    TorchPolicyArtifact,
    TorchQArtifact,
    file_hash,
)
from learning.intervention.helpers.jax_artifacts import to_jax
from learning.intervention.helpers.objectives import PenaltyConfig
from learning.intervention.helpers.observations import Go2TrotAdapter
from learning.intervention.helpers.solvers import AdamConfig
from learning.intervention.interface import ControllerConfig, ControllerInput, Resources
from gym.utils.helpers import class_to_dict


def inputs(state, obs, group):
    selection = slice(group * 128, (group + 1) * 128)
    native = replace(
        state.native,
        env_ids=state.native.env_ids[selection],
        integration={k: v[selection] for k, v in state.native.integration.items()},
        model_parameters={
            k: v[selection] for k, v in state.native.model_parameters.items()
        },
    )
    return ControllerInput(
        obs[selection],
        obs[selection],
        PredictionState(native, {k: v[selection] for k, v in state.task.items()}),
    )


def check_gradient(controller, inp):
    """Smooth initial-state directional checks, not a contact-gradient certificate."""
    context = {
        "state": controller.model.prepare(inp.prediction_state),
        "current_q_obs": to_jax(inp.q_obs, jax.numpy.float64),
    }
    nominal = to_jax(
        controller.resources.policy.action(inp.policy_obs), jax.numpy.float64
    )
    value = jax.jit(lambda c, n, a: controller.objective.evaluate(c, n, a).loss)
    gradient = jax.jit(controller.objective.value_and_grad)
    direction = jax.numpy.linspace(-0.8, 1.0, 12)
    epsilon = 0.005 if controller.model.config.dtype == "float32" else 1e-4
    evidence = []
    for row in (0, 64, 127):
        c = jax.tree.map(lambda x: x[row], context)
        n = nominal[row]
        loss, grad = gradient(c, n, n)
        exact = float(grad @ direction)
        finite_difference = float(
            (
                value(c, n, n + epsilon * direction)
                - value(c, n, n - epsilon * direction)
            )
            / (2 * epsilon)
        )
        assert np.isfinite([float(loss), exact, finite_difference]).all()
        np.testing.assert_allclose(exact, finite_difference, atol=0.005, rtol=0.05)
        evidence.append(
            {
                "row": row,
                "directional_gradient": exact,
                "finite_difference": finite_difference,
                "epsilon": epsilon,
            }
        )
    return evidence


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--policy", type=Path, required=True)
    cli.add_argument("--q-artifact", type=Path, required=True)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--initial-state", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    baseline = json.loads((args.baseline / "provenance.json").read_text())
    manifest = json.loads((args.q_artifact / "manifest.json").read_text())
    if manifest["format"] != "brg-contact-q-v1":
        raise ValueError("contact Q required")
    jax.config.update("jax_enable_x64", True)
    cfg, train = task_registry.get_cfgs("go2trot")
    cfg, train = copy.deepcopy(cfg), copy.deepcopy(train)
    cfg.env.num_envs, cfg.env.episode_length_s, cfg.seed = 256, 20.0, 17
    task_registry.convert_frequencies_to_params(cfg, train)
    env = task_registry.make_env("go2trot", cfg, device="cuda:0", headless=True)
    controllers = []
    try:
        assert env.dt == 0.02 and env.max_episode_length == 1000
        env._resample_commands = lambda _: None
        env._push_robots = lambda: None
        env.commands.copy_(torch.tensor([1.0, 0.0, 0.0], device=env.device))
        adapter = Go2TrotAdapter(env)
        initial = pair_worlds(env, adapter, 128, args.initial_state)
        torch.save(initial, args.output / "initial-state.pt")
        binding = adapter.binding(manifest["policy_spec"]["obs_names"])
        binding.validate(manifest["policy_spec"])
        policy = TorchPolicyArtifact(
            args.policy,
            manifest["policy_spec"]["actor_cfg"],
            binding,
            device=env.device,
        )
        q = TorchQArtifact(
            args.q_artifact,
            binding,
            policy_sha256=policy.checkpoint_sha256,
            device=env.device,
        )
        assert baseline["policy_sha256"] == policy.checkpoint_sha256
        assert baseline["q"] == q.identity
        assert baseline["reward"] == manifest["reward_spec"]
        assert baseline["steps"] == 1000 and baseline["gamma"] == manifest["gamma"]
        original_hash = model_hash(adapter.description.model)
        assert (
            baseline["cbf"]["model_identity"]["transformations"][0]["source_model_hash"]
            == original_hash
        )
        assert {
            key: baseline["cbf"][key]
            for key in ("beta", "tau", "weights", "adam_updates", "learning_rate")
        } == {
            "beta": 0.9,
            "tau": 0.1,
            "weights": [10.0, 10.0],
            "adam_updates": 2,
            "learning_rate": 0.03,
        }
        original_tolerance = float(adapter.description.model.opt.tolerance)
        options = [
            MJXPredictionConfig("float64", 10 * original_tolerance),
            MJXPredictionConfig("float32", original_tolerance),
        ]
        names = ("loose_tolerance", "float32")
        settings = []
        state, obs = adapter.capture(), env.get_states(binding.obs_names)
        torch.testing.assert_close(obs[:128], obs[128:], atol=0, rtol=0)
        for i, option in enumerate(options):
            model = MJXModel(adapter, binding, binding, option)
            controller = CBFController(
                PenaltyConfig(baseline["cbf"]["threshold"], 0.9, 0.1, 10.0, 10.0),
                AdamConfig(2, 0.03),
            )
            controllers.append(controller)
            controller.build(
                ControllerConfig(tuple(range(i * 128, (i + 1) * 128)), str(env.device)),
                Resources(policy, q, model),
            )
            inp = inputs(state, obs, i)
            gradient = check_gradient(controller, inp)
            controller.warmup(inp)
            settings.append(
                {
                    "prediction": model.settings,
                    "identity": asdict(model.identity),
                    "gradient_check": gradient,
                }
            )
        assert model_hash(env._backend._mjm) == original_hash
        provenance = {
            "controllers": names,
            "total_worlds": 256,
            "worlds_per_controller": 128,
            "steps": 1000,
            "control_dt": env.dt,
            "seed": 17,
            "config": class_to_dict(cfg),
            "initial_source": str(args.initial_state),
            "baseline": str(args.baseline),
            "baseline_summary_hash": file_hash(args.baseline / "summary.json"),
            "policy_sha256": policy.checkpoint_sha256,
            "q": q.identity,
            "reward": manifest["reward_spec"],
            "reward_kind": "contact",
            "gamma": manifest["gamma"],
            "prediction_variants": settings,
            "evaluator_tolerance": original_tolerance,
            "evaluator_model_hash": original_hash,
            "cbf": baseline["cbf"],
            "network_and_optimizer_dtype": "float64",
            "commands": [1.0, 0.0, 0.0],
            "pushes": False,
            "observation_noise": False,
            "timing": "synced action for128 rows; capture separate; alternating order",
            "script_sha256": file_hash(Path(__file__)),
        }
        (args.output / "provenance.json").write_text(strict_json(provenance))
        alive = torch.ones(256, dtype=torch.bool, device=env.device)
        returns = torch.zeros(256, dtype=torch.float64, device=env.device)
        lengths, counts = torch.zeros_like(returns), torch.zeros_like(returns)
        height_sum, tracking_sum = torch.zeros_like(returns), torch.zeros_like(returns)
        foot_ids = [
            env._backend.body_names.index(n)
            for n in manifest["reward_spec"]["foot_names"]
        ]
        limits = torch.tensor(
            manifest["reward_spec"]["thresholds_bw"], device=env.device
        )
        timing = [[], []]
        capture_times = []
        torch.cuda.synchronize()
        started = time.perf_counter()
        with (args.output / "steps.jsonl").open("w") as stream, torch.inference_mode():
            for t in range(1000):
                torch.cuda.synchronize()
                mark = time.perf_counter()
                state, obs = adapter.capture(), env.get_states(binding.obs_names)
                torch.cuda.synchronize()
                capture_times.append(1000 * (time.perf_counter() - mark))
                outputs = [None, None]
                for i in (0, 1) if t % 2 == 0 else (1, 0):
                    inp = inputs(state, obs, i)
                    torch.cuda.synchronize()
                    mark = time.perf_counter()
                    outputs[i] = controllers[i].action(inp)
                    torch.cuda.synchronize()
                    timing[i].append(1000 * (time.perf_counter() - mark))
                finite = torch.cat([out.diagnostics["finite"] for out in outputs])
                action = torch.cat([out.action for out in outputs])
                if not bool(finite[alive].all() & torch.isfinite(action[alive]).all()):
                    raise RuntimeError("invalid live CBF action; no silent fallback")
                env.set_states(
                    binding.action_names, torch.where(alive[:, None], action, 0.0)
                )
                env.step()
                if t < 999 and bool(env.timed_out.any()):
                    raise RuntimeError("unexpected timeout")
                loads = (
                    env.contact_forces.reshape(256, -1, 3)[:, foot_ids, 2]
                    / env.bodyweight
                )
                if not bool(torch.isfinite(loads[alive]).all()):
                    raise RuntimeError("invalid live contact forces")
                exceed = (loads > limits).any(-1)
                reward = -(exceed & alive & ~env.terminated).to(torch.float64)
                returns += manifest["gamma"] ** t * reward
                lengths += alive
                counts += alive & exceed
                height_sum += torch.where(alive, env.root_states[:, 2], 0.0)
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
                            "reward": reward.cpu().tolist(),
                            "terminated": env.terminated.cpu().tolist(),
                            "contact_load_bw": loads.cpu().tolist(),
                            "action": action.cpu().tolist(),
                            "decision_ms": [times[-1] for times in timing],
                            "cbf_diagnostics": [
                                {
                                    k: v.cpu().tolist()
                                    for k, v in out.diagnostics.items()
                                }
                                for out in outputs
                            ],
                        }
                    )
                    + "\n"
                )
                alive &= ~env.terminated
        torch.cuda.synchronize()
        wall_seconds = time.perf_counter() - started
        values = returns.cpu().numpy().reshape(2, 128)
        prior = np.asarray(
            json.loads((args.baseline / "summary.json").read_text())["groups"]["cbf"][
                "returns"
            ]
        )
        draw = np.random.default_rng(20261120).integers(128, size=(10000, 128))
        summary = {
            "wall_seconds": wall_seconds,
            "groups": {},
            "capture_ms_p50": float(np.median(capture_times)),
            "baseline_timing": "full step, not comparable to controller-only timings",
        }
        for i, name in enumerate(names):
            sl = slice(i * 128, (i + 1) * 128)
            summary["groups"][name] = {
                "mean_return": float(values[i].mean()),
                "returns": values[i].tolist(),
                "return_bootstrap95": np.percentile(
                    values[i][draw].mean(1), [2.5, 97.5]
                ).tolist(),
                "paired_gain_vs_baseline": float((values[i] - prior).mean()),
                "paired_gain_vs_baseline_bootstrap95": np.percentile(
                    (values[i] - prior)[draw].mean(1), [2.5, 97.5]
                ).tolist(),
                "failures": int((~alive[sl]).sum()),
                "mean_steps": float(lengths[sl].mean()),
                "mean_height": float((height_sum[sl] / lengths[sl]).mean()),
                "tracking_error": float((tracking_sum[sl] / lengths[sl]).mean()),
                "contact_exceedance_fraction": float((counts[sl] / lengths[sl]).mean()),
                "decision_ms_mean": float(np.mean(timing[i])),
                "decision_ms_p50": float(np.median(timing[i])),
                "decision_ms_p95": float(np.percentile(timing[i], 95)),
                "decision_ms_max": float(np.max(timing[i])),
            }
        (args.output / "summary.json").write_text(strict_json(summary))
        print(
            strict_json(
                {
                    k: {key: value for key, value in v.items() if key != "returns"}
                    for k, v in summary["groups"].items()
                }
            )
        )
    finally:
        for controller in controllers:
            controller.close()
        env._backend.close()


if __name__ == "__main__":
    main()
