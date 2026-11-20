"""One lockstep batch: stochastic candidate-zero versus best-of-eight contact Q."""

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import numpy as np
import torch
import warp as wp

from gym.utils.helpers import class_to_dict
from scripts.test_intervention import task_registry, strict_json
from learning.intervention.helpers.artifacts import TorchPolicyArtifact, TorchQArtifact
from learning.intervention.helpers.observations import Go2TrotAdapter
from learning.intervention.q_intervention import select_candidates


def pair_worlds(env, adapter, count, source=None):
    """Duplicate the first half's native/task inputs without reset or model rebuild."""
    snapshot = adapter.capture()
    mapping = torch.arange(count, device=env.device).repeat(env.num_envs // count)
    backend = env._backend
    integration = snapshot.native.integration
    parameters = snapshot.native.model_parameters
    task = snapshot.task
    if source is not None:
        loaded = torch.load(source, map_location=env.device, weights_only=True)
        integration, parameters, task = [
            {
                k.split("/", 1)[1]: v
                for k, v in loaded.items()
                if k.startswith(prefix + "/")
            }
            for prefix in ("integration", "parameters", "task")
        ]

    def assign(target, value):
        paired = value.index_select(0, mapping)
        if target.shape == paired.shape:
            target.copy_(paired)
        elif target.shape[0] == 1 and target.shape[1:] == paired.shape[1:]:
            torch.testing.assert_close(target.expand_as(paired), paired, atol=0, rtol=0)
        else:
            raise ValueError("unsupported shared-field shape")

    for name, value in integration.items():
        assign(wp.to_torch(getattr(backend._d, name)), value)
    for name, value in parameters.items():
        assign(wp.to_torch(getattr(backend._m, name)), value)
    for name, value in task.items():
        if name != "torque_limits":
            target = getattr(env, name)
            if target.ndim == 1 and name != "episode_length_buf":
                target = target.unsqueeze(0)
            assign(target, value)
    # Keep canonical mass/inertia/friction caches consistent with native arrays;
    # bodyweight-based reward reads the canonical mass cache.
    body_map = torch.tensor(
        adapter.description.canonical_to_native_body,
        dtype=torch.long,
        device=env.device,
    )
    assign(backend.link_mass, parameters["body_mass"][:, body_map])
    assign(backend.link_inertia, parameters["body_inertia"][:, body_map])
    assign(backend._contact_friction_t, parameters["geom_friction"][:, 0, 0])
    backend._sync_assembled_states()
    env._refresh_base_observations(
        torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    )
    env.dof_pos_obs.copy_(env.dof_pos - env.default_dof_pos)
    env._update_phase_observation()
    env._update_gait_reference()
    env._reset_buffers()
    actual = adapter.capture()
    saved = {}
    for prefix, before, after in (
        ("integration", integration, actual.native.integration),
        (
            "parameters",
            parameters,
            actual.native.model_parameters,
        ),
        ("task", task, actual.task),
    ):
        for name, value in after.items():
            torch.testing.assert_close(
                value, before[name].index_select(0, mapping), atol=0, rtol=0
            )
            saved[f"{prefix}/{name}"] = value.cpu()
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--q-artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--std-scale", type=float, default=1.0)
    parser.add_argument("--reward", choices=("contact", "height"), default="contact")
    parser.add_argument("--policy-spec", type=Path)
    parser.add_argument("--allow-policy-mismatch", action="store_true")
    parser.add_argument("--contact-reference", type=Path)
    parser.add_argument("--with-cbf", action="store_true")
    parser.add_argument("--four-way", action="store_true")
    parser.add_argument(
        "--mjx-dtype", choices=("float32", "float64"), default="float64"
    )
    parser.add_argument("--initial-state", type=Path)
    parser.add_argument("--threshold", type=float, default=-0.13133063912391663)
    args = parser.parse_args()
    if not np.isfinite(args.std_scale) or args.std_scale <= 0:
        raise ValueError("std-scale must be finite and positive")
    if args.four_way and (not args.with_cbf or args.reward != "contact"):
        raise ValueError("four-way comparison requires --with-cbf and contact reward")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.q_artifact / "manifest.json").read_text())
    spec = (
        manifest["policy_spec"]
        if args.policy_spec is None
        else json.loads(args.policy_spec.read_text())
    )
    contact_spec = (
        manifest["reward_spec"]
        if args.reward == "contact"
        else json.loads(args.contact_reference.read_text())["reward_spec"]
    )
    cfg, train = task_registry.get_cfgs("go2trot")
    cfg, train = copy.deepcopy(cfg), copy.deepcopy(train)
    names = (
        ("stochastic_plain", "max_Q", "cbf")
        if args.with_cbf
        else ("stochastic_plain", "max_Q")
    )
    if args.four_way:
        names += ("deterministic_plain",)
    worlds = 128 * len(names)
    cfg.env.num_envs, cfg.seed = worlds, args.seed
    cfg.env.episode_length_s = 20.0
    task_registry.convert_frequencies_to_params(cfg, train)
    env = task_registry.make_env("go2trot", cfg, device="cuda:0", headless=True)
    cbf = None
    try:
        if env.dt != 0.02 or env.max_episode_length != 1000:
            raise ValueError("expected 1000-step, 20-second episode")
        env._resample_commands = lambda _: None
        env._push_robots = lambda: None
        env.commands.copy_(torch.tensor([1.0, 0.0, 0.0], device=env.device))
        adapter = Go2TrotAdapter(env)
        initial = pair_worlds(env, adapter, 128, args.initial_state)
        binding = adapter.binding(spec["obs_names"])
        binding.validate(spec)
        policy = TorchPolicyArtifact(
            args.policy, spec["actor_cfg"], binding, device=env.device
        )
        if policy.checkpoint_sha256 != spec["checkpoint_sha256"]:
            raise ValueError("policy specification/checkpoint mismatch")
        binding.validate(manifest["policy_spec"])
        q = TorchQArtifact(
            args.q_artifact,
            binding,
            policy_sha256=policy.checkpoint_sha256,
            device=env.device,
            allow_policy_mismatch=args.allow_policy_mismatch,
        )
        if q.manifest["format"] != f"brg-{args.reward}-q-v1":
            raise ValueError("Q format must match requested reward")
        obs = env.get_states(binding.obs_names)
        for start in range(128, worlds, 128):
            torch.testing.assert_close(
                obs[:128], obs[start : start + 128], atol=0, rtol=0
            )
        torch.save(initial, args.output / "initial-state.pt")
        if args.with_cbf:
            import jax
            from learning.intervention.cbf import CBFController
            from learning.intervention.dynamics.mjx import MJXModel, MJXPredictionConfig
            from learning.intervention.dynamics.interface import PredictionState
            from gym.envs.base.mujoco_prediction import MuJocoPredictionSnapshot
            from learning.intervention.interface import (
                ControllerConfig,
                ControllerInput,
                Resources,
            )
            from learning.intervention.helpers.objectives import PenaltyConfig
            from learning.intervention.helpers.solvers import AdamConfig

            jax.config.update("jax_enable_x64", True)
            # Historical studies retain f64 unless the experiment explicitly opts in.
            model = MJXModel(
                adapter, binding, binding, MJXPredictionConfig(args.mjx_dtype)
            )
            cbf = CBFController(
                PenaltyConfig(args.threshold, 0.9, 0.1, 10.0, 10.0),
                AdamConfig(updates=2, learning_rate=0.03),
            )
            cbf.build(
                ControllerConfig(tuple(range(256, 384)), str(env.device)),
                Resources(policy, q, model),
            )

            def cbf_input(observations):
                state = adapter.capture()
                native = MuJocoPredictionSnapshot(
                    state.native.env_ids[256:384],
                    {k: v[256:384] for k, v in state.native.integration.items()},
                    {k: v[256:384] for k, v in state.native.model_parameters.items()},
                )
                return ControllerInput(
                    observations[256:384],
                    observations[256:384],
                    PredictionState(
                        native, {k: v[256:384] for k, v in state.task.items()}
                    ),
                )

            cbf.warmup(cbf_input(obs))
        provenance = {
            "seed": args.seed,
            "worlds_per_controller": 128,
            "total_worlds": worlds,
            "controllers": names,
            "initial_source": str(args.initial_state),
            "cbf": None
            if cbf is None
            else {
                "threshold": args.threshold,
                "beta": 0.9,
                "tau": 0.1,
                "weights": [10.0, 10.0],
                "adam_updates": 2,
                "learning_rate": 0.03,
                "model_identity": asdict(model.identity),
                "prediction_settings": model.settings,
            },
            "steps": 1000,
            "control_dt": env.dt,
            "config": class_to_dict(cfg),
            "q": q.identity,
            "policy_sha256": policy.checkpoint_sha256,
            "reward": manifest["reward_spec"],
            "reward_kind": args.reward,
            "contact_reference": contact_spec,
            "gamma": manifest["gamma"],
            "initial_pairing": "exact exported fields and observations",
            "sampling": "paired Gaussian noise; plain draw0; MaxQ argmax8",
            "std_scale": args.std_scale,
            "policy_sampling_scale": policy.sampling_scale.cpu().tolist(),
            "sampling_scale": (policy.sampling_scale * args.std_scale).cpu().tolist(),
            "commands": [1.0, 0.0, 0.0],
            "pushes": False,
            "observation_noise": False,
            "failure": (
                "terminal reward zero; zero continuation; no resets"
                if args.reward == "contact"
                else "observed failure reward; then -1 to step1000; no resets"
            ),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        (args.output / "provenance.json").write_text(strict_json(provenance))
        generator = torch.Generator(device=env.device).manual_seed(args.seed + 2)
        alive = torch.ones(worlds, dtype=torch.bool, device=env.device)
        returns = torch.zeros(worlds, dtype=torch.float64, device=env.device)
        counts = torch.zeros_like(returns)
        lengths = torch.zeros_like(returns)
        height_sum, tracking_sum = torch.zeros_like(returns), torch.zeros_like(returns)
        change_sum = torch.zeros_like(returns)
        nominal_feasible = torch.zeros_like(returns)
        foot_ids = [
            env._backend.body_names.index(n) for n in contact_spec["foot_names"]
        ]
        limits = torch.tensor(contact_spec["thresholds_bw"], device=env.device)
        # Warm neural paths without consuming draws or stepping either controller.
        with torch.inference_mode():
            q.predict(
                obs.repeat_interleave(8, 0), policy.action(obs).repeat_interleave(8, 0)
            )
        torch.cuda.synchronize()
        started = time.perf_counter()
        with (args.output / "steps.jsonl").open("w") as stream, torch.inference_mode():
            for t in range(1000):
                obs = env.get_states(binding.obs_names)
                nominal = policy.action(obs)
                current_nominal_q = q.predict(obs, nominal)
                if not bool(torch.isfinite(current_nominal_q[alive]).all()):
                    raise RuntimeError("nonfinite live nominal Q")
                noise = torch.randn(
                    (128, 8, 12), device=env.device, generator=generator
                )
                candidates = nominal[:256, None, :] + noise.repeat(2, 1, 1) * (
                    policy.sampling_scale * args.std_scale
                )
                scores = q.predict(
                    obs[:256].repeat_interleave(8, 0), candidates.flatten(0, 1)
                ).reshape(256, 8)
                indices, valid, _, _ = select_candidates(
                    candidates, scores, torch.zeros_like(scores), 0.0, "max_Q"
                )
                if not bool(valid[alive[:256]].all()):
                    raise RuntimeError("nonfinite live candidate; no silent fallback")
                indices[:128] = 0
                action = candidates[torch.arange(256, device=env.device), indices]
                cbf_diagnostics = None
                if cbf is not None:
                    output = cbf.action(cbf_input(obs))
                    if not bool(output.diagnostics["finite"][alive[256:384]].all()):
                        raise RuntimeError("nonfinite live CBF decision")
                    action = torch.cat((action, output.action))
                    cbf_diagnostics = {
                        k: v.cpu().tolist() for k, v in output.diagnostics.items()
                    }
                if args.four_way:
                    action = torch.cat((action, nominal[384:512]))
                change = torch.linalg.vector_norm(action - nominal, dim=-1)
                change_sum += torch.where(alive, change, 0.0)
                nominal_feasible += alive & (current_nominal_q >= args.threshold)
                action = torch.where(alive[:, None], action, 0.0)
                env.set_states(binding.action_names, action)
                env.step()
                if t < 999 and bool(env.timed_out.any()):
                    raise RuntimeError("unexpected administrative timeout")
                loads = (
                    env.contact_forces.reshape(worlds, -1, 3)[:, foot_ids, 2]
                    / env.bodyweight
                )
                if not bool(torch.isfinite(loads[alive]).all()):
                    raise RuntimeError("nonfinite live foot load")
                exceed = (loads > limits).any(-1)
                if args.reward == "contact":
                    reward = -(exceed & ~env.terminated & alive).to(torch.float64)
                else:
                    height = env.root_states[:, 2]
                    if not bool(torch.isfinite(height[alive]).all()):
                        raise RuntimeError("nonfinite live height")
                    spec_r = manifest["reward_spec"]
                    inside = (height - spec_r["reference_height_m"]).abs() <= spec_r[
                        "bound_m"
                    ]
                    observed = torch.where(
                        inside, spec_r["inside_reward"], spec_r["outside_reward"]
                    )
                    reward = torch.where(alive, observed, -1.0).to(torch.float64)
                returns += manifest["gamma"] ** t * reward
                counts += exceed & alive
                lengths += alive
                height_sum += torch.where(alive, env.root_states[:, 2], 0)
                tracking = torch.linalg.vector_norm(
                    env.base_lin_vel[:, :2] - env.commands[:, :2], dim=1
                )
                tracking_sum += torch.where(alive, tracking, 0)
                record = {
                    "step": t,
                    "active": alive.cpu().tolist(),
                    "reward": reward.cpu().tolist(),
                    "height": env.root_states[:, 2].cpu().tolist(),
                    "contact_load_bw": loads.cpu().tolist(),
                    "terminated": env.terminated.cpu().tolist(),
                    "action": action.cpu().tolist(),
                    "selected_index": indices.cpu().tolist(),
                    "cbf_diagnostics": cbf_diagnostics,
                    "tracking_error": tracking.cpu().tolist(),
                    "action_change": change.cpu().tolist(),
                    "current_nominal_q": current_nominal_q.cpu().tolist(),
                }
                stream.write(strict_json(record) + "\n")
                alive &= ~env.terminated
        torch.cuda.synchronize()
        values = returns.cpu().numpy().reshape(len(names), 128)
        rng = np.random.default_rng(20261120)
        draws = rng.integers(128, size=(10000, 128))
        difference = values[1] - values[0]
        summary = {
            "wall_seconds": time.perf_counter() - started,
            "paired_gain": float(difference.mean()),
            "paired_gain_bootstrap95": np.percentile(
                difference[draws].mean(1), [2.5, 97.5]
            ).tolist(),
            "groups": {},
        }
        for i, name in enumerate(names):
            sl = slice(i * 128, (i + 1) * 128)
            summary["groups"][name] = {
                "mean_return": float(values[i].mean()),
                "return_bootstrap95": np.percentile(
                    values[i][draws].mean(1), [2.5, 97.5]
                ).tolist(),
                "failures": int((~alive[sl]).sum()),
                "mean_steps": float(lengths[sl].mean()),
                "mean_height": float((height_sum[sl] / lengths[sl]).mean()),
                "tracking_error": float((tracking_sum[sl] / lengths[sl]).mean()),
                "contact_exceedance_fraction": float((counts[sl] / lengths[sl]).mean()),
                "returns": values[i].tolist(),
                "mean_action_change": float((change_sum[sl] / lengths[sl]).mean()),
                "nominal_q_above_threshold_fraction": float(
                    (nominal_feasible[sl] / lengths[sl]).mean()
                ),
                "paired_gain_vs_plain": float((values[i] - values[0]).mean()),
                "paired_gain_vs_plain_bootstrap95": np.percentile(
                    (values[i] - values[0])[draws].mean(1), [2.5, 97.5]
                ).tolist(),
            }
        if args.four_way:
            metrics = {
                "return": values,
                "contact_exceedance_fraction": (counts / lengths)
                .cpu()
                .numpy()
                .reshape(4, 128),
                "tracking_error": (tracking_sum / lengths)
                .cpu()
                .numpy()
                .reshape(4, 128),
            }
            summary["paired_vs_deterministic"] = {}
            for i, name in enumerate(names[:3]):
                summary["paired_vs_deterministic"][name] = {}
                for metric, samples in metrics.items():
                    difference = samples[i] - samples[3]
                    summary["paired_vs_deterministic"][name][metric] = {
                        "mean_difference": float(difference.mean()),
                        "bootstrap95": np.percentile(
                            difference[draws].mean(1), [2.5, 97.5]
                        ).tolist(),
                    }
        (args.output / "summary.json").write_text(strict_json(summary) + "\n")
        print(strict_json(summary))
    finally:
        if cbf is not None:
            cbf.close()
        env._backend.close()


if __name__ == "__main__":
    main()
