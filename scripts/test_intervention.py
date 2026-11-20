"""Reproducible headless controller evaluation; never trains or relabels Q."""

import argparse
import copy
from contextlib import nullcontext
from dataclasses import asdict
import importlib.metadata
import json
from math import isfinite
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

import gym.envs  # noqa: F401
from gym.utils.task_registry import task_registry
from learning.intervention.helpers.artifacts import (
    TorchPolicyArtifact,
    TorchQArtifact,
    file_hash,
)
from learning.intervention.dynamics.interface import RolloutModel
from learning.intervention.helpers.observations import Go2TrotAdapter
from learning.intervention.interface import ControllerConfig, ControllerInput, Resources
from learning.intervention.plain import PlainController
from learning.intervention.q_intervention import (
    QInterventionController,
    QSelectionConfig,
)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--method",
        required=True,
        choices=(
            "plain",
            "max_Q",
            "nearest_feasible",
            "sequential_rejection",
            "cbf",
            "mppi",
        ),
    )
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument(
        "--policy-spec",
        type=Path,
        help="PolicySpec JSON; otherwise use matching Q's policy_spec",
    )
    p.add_argument("--q-artifact", type=Path)
    p.add_argument("--allow-policy-mismatch", action="store_true")
    p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory; existing results are never overwritten",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--command", type=float, nargs=3, default=(1.0, 0.0, 0.0))
    p.add_argument("--threshold", type=float)
    p.add_argument("--draws", type=int, default=8)
    p.add_argument("--beta", type=float, default=0.9)
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--weight-current", type=float, default=10.0)
    p.add_argument("--weight-forward", type=float, default=10.0)
    p.add_argument("--adam-updates", type=int, default=2)
    p.add_argument("--mjx-dtype", choices=("float32", "float64"), default="float32")
    p.add_argument("--mjx-solver-tolerance", type=float)
    p.add_argument("--learning-rate", type=float, default=0.03)
    p.add_argument("--mppi-samples", type=int, default=64)
    p.add_argument("--mppi-horizon", type=int, default=4)
    p.add_argument("--mppi-proposals", type=int, default=4)
    p.add_argument("--mppi-temperature", type=float, default=0.5)
    p.add_argument("--mppi-noise-std", type=float, default=0.25)
    p.add_argument("--mppi-tracking-weight", type=float, default=0.01)
    p.add_argument(
        "--on-numerical-failure", choices=("stop", "nominal"), default="stop"
    )
    p.add_argument(
        "--require-latency-ms",
        type=float,
        help="Optional B=1 maximum measured decision gate, excluding warmup",
    )
    return p


def strict_json(value):
    """Keep failed numerical diagnostics readable by strict JSON consumers."""

    def clean(item):
        if isinstance(item, dict):
            return {key: clean(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(value) for value in item]
        if isinstance(item, float) and not isfinite(item):
            return None
        return item

    return json.dumps(clean(value), allow_nan=False)


def run(args):
    if args.batch_size < 1 or args.steps < 1:
        raise ValueError("batch size and steps must be positive")
    if args.seed < 0:
        raise ValueError("reproducible trials require an explicit nonnegative seed")
    if not all(isfinite(value) for value in args.command):
        raise ValueError("command components must be finite")
    if args.threshold is not None and not isfinite(args.threshold):
        raise ValueError("threshold must be finite")
    if args.require_latency_ms is not None and (
        not isfinite(args.require_latency_ms) or args.require_latency_ms <= 0
    ):
        raise ValueError("latency gate must be finite and positive")
    if args.method == "mppi" and args.batch_size != 1:
        raise ValueError("MPPI supports B=1 only; run sequential trials")
    needs_model = args.method in ("cbf", "mppi")
    if needs_model and not args.device.startswith("cuda"):
        raise ValueError("initial model-based controllers require CUDA")
    if args.require_latency_ms is not None and args.batch_size != 1:
        raise ValueError(
            "single-robot latency gate cannot be applied to batch evaluation"
        )
    if (
        args.method in ("cbf", "nearest_feasible", "sequential_rejection")
        and args.threshold is None
    ):
        raise ValueError(
            "provide an explicit threshold; evaluation does not calibrate it"
        )
    if args.method != "plain" and args.q_artifact is None:
        raise ValueError("intervention requires --q-artifact")
    if args.method == "cbf":
        import jax

        jax.config.update("jax_enable_x64", True)
    manifest = (
        None
        if args.q_artifact is None
        else json.loads((args.q_artifact / "manifest.json").read_text())
    )
    if args.policy_spec is not None:
        policy_spec = json.loads(args.policy_spec.read_text())
    elif manifest is not None and manifest["policy_spec"][
        "checkpoint_sha256"
    ] == file_hash(args.policy):
        policy_spec = manifest["policy_spec"]
    else:
        raise ValueError(
            "provide --policy-spec for a policy without a matching Q policy_spec"
        )
    if policy_spec["checkpoint_sha256"] != file_hash(args.policy):
        raise ValueError("policy specification hash does not match checkpoint")
    if policy_spec["n_policy_steps"] != 1:
        raise ValueError(
            "tester currently supports one policy action per control interval"
        )
    cfg, train = task_registry.get_cfgs("go2trot")
    cfg, train = copy.deepcopy(cfg), copy.deepcopy(train)
    cfg.env.num_envs, cfg.seed = args.batch_size, args.seed
    task_registry.convert_frequencies_to_params(cfg, train)
    env = task_registry.make_env("go2trot", cfg, device=args.device, headless=True)
    controller, models = None, []
    try:
        # Evaluation and counterfactuals share held commands and no future pushes.
        env._resample_commands = lambda _: None
        env._push_robots = lambda: None
        command = torch.tensor(args.command, device=args.device)
        env.commands.copy_(command)
        adapter = Go2TrotAdapter(env)
        policy_binding = adapter.binding(policy_spec["obs_names"])
        policy_binding.validate(policy_spec)
        policy = TorchPolicyArtifact(
            args.policy, policy_spec["actor_cfg"], policy_binding, device=args.device
        )
        q_binding, q = None, None
        if manifest is not None:
            q_binding = adapter.binding(manifest["policy_spec"]["obs_names"])
            q = TorchQArtifact(
                args.q_artifact,
                q_binding,
                policy_sha256=policy.checkpoint_sha256,
                device=args.device,
                allow_policy_mismatch=args.allow_policy_mismatch,
            )
        if args.method == "plain":
            controller = PlainController()
        elif args.method in ("max_Q", "nearest_feasible", "sequential_rejection"):
            controller = QInterventionController(
                QSelectionConfig(
                    args.method,
                    args.threshold if args.threshold is not None else 0.0,
                    args.draws,
                    args.seed,
                    tuple(policy.sampling_scale.cpu().tolist()),
                )
            )
        elif args.method == "cbf":
            from learning.intervention.cbf import CBFController
            from learning.intervention.dynamics.mjx import MJXModel, MJXPredictionConfig
            from learning.intervention.helpers.objectives import PenaltyConfig
            from learning.intervention.helpers.solvers import AdamConfig

            models.append(
                MJXModel(
                    adapter,
                    policy_binding,
                    q_binding,
                    MJXPredictionConfig(args.mjx_dtype, args.mjx_solver_tolerance),
                )
            )
            controller = CBFController(
                PenaltyConfig(
                    args.threshold,
                    args.beta,
                    args.tau,
                    args.weight_current,
                    args.weight_forward,
                ),
                AdamConfig(args.adam_updates, args.learning_rate),
            )
        else:
            from learning.intervention.dynamics.warp import WarpRolloutModel
            from learning.intervention.mppi import MPPIConfig, MPPIController

            models.append(
                WarpRolloutModel(
                    adapter, policy_binding, q_binding, count=args.mppi_samples
                )
            )
            models.append(
                WarpRolloutModel(
                    adapter, policy_binding, q_binding, count=args.mppi_proposals
                )
            )
            controller = MPPIController(
                models[1],
                MPPIConfig(
                    args.mppi_samples,
                    args.mppi_horizon,
                    args.mppi_proposals,
                    args.mppi_noise_std,
                    args.mppi_temperature,
                    args.mppi_tracking_weight,
                    args.seed,
                ),
            )
        resources = Resources(policy, q, models[0] if models else None)
        controller.build(
            ControllerConfig(tuple(range(args.batch_size)), args.device), resources
        )

        def capture():
            return ControllerInput(
                env.get_states(policy_binding.obs_names),
                None if q is None else env.get_states(q_binding.obs_names),
                adapter.capture() if needs_model else None,
            )

        def synchronize():
            if args.device.startswith("cuda"):
                torch.cuda.synchronize(args.device)

        controller.warmup(capture())
        synchronize()
        args.output.mkdir(parents=True, exist_ok=False)
        provenance = {
            "arguments": {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
            "policy_sha256": policy.checkpoint_sha256,
            "q": None if q is None else q.identity,
            "policy_binding": asdict(policy_binding),
            "q_binding": None if q_binding is None else asdict(q_binding),
            "model_spec": None if not models else asdict(models[0].spec),
            "model_identity": None if not models else asdict(models[0].identity),
            "prediction_settings": models[0].settings if args.method == "cbf" else None,
            "prediction_assumptions": (
                "held commands, no pushes, no predicted autoreset; "
                "task timeout bootstraps Q"
            ),
            "terminal_continuation": None if q is None else q.manifest["failure_value"],
            "revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "dirty": bool(
                subprocess.check_output(["git", "status", "--porcelain"], text=True)
            ),
            "versions": {
                name: importlib.metadata.version(name)
                for name in (
                    ["q2", "torch", "numpy", "mujoco"]
                    + (
                        ["mujoco-warp", "warp-lang"]
                        if args.device.startswith("cuda")
                        else []
                    )
                    + (
                        ["jax", "jaxlib", "mujoco-mjx", "optax"]
                        if args.method == "cbf"
                        else []
                    )
                    + (["pytorch-mppi"] if args.method == "mppi" else [])
                )
            },
            "determinism": (
                "seeded initial/reset/candidate streams; GPU bitwise reproducibility "
                "is measured, not guaranteed"
            ),
            "hardware_deployment": False,
        }
        (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2))
        latencies, changes, failures = [], [], 0
        with (args.output / "steps.jsonl").open("w") as log:
            for step in range(args.steps):
                synchronize()
                start = time.perf_counter()
                with (
                    torch.cuda.nvtx.range("intervention.decision")
                    if args.device.startswith("cuda")
                    else nullcontext()
                ):
                    inputs = capture()
                    output = controller.action(inputs)
                    synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                latencies.append(elapsed)
                finite = output.diagnostics["finite"] & torch.isfinite(
                    output.action
                ).all(dim=-1)
                action = output.action
                if not bool(finite.all()):
                    failures += int((~finite).sum())
                    if args.on_numerical_failure == "stop":
                        (args.output / "failure.json").write_text(
                            strict_json(
                                {
                                    "step": step,
                                    "decision_ms": elapsed,
                                    "failed_environment_ids": (~finite)
                                    .nonzero()
                                    .flatten()
                                    .cpu()
                                    .tolist(),
                                    "evaluator_stepped": False,
                                }
                            )
                            + "\n"
                        )
                        raise RuntimeError(
                            "nonfinite controller result; evaluator was not stepped"
                        )
                    nominal = policy.action(inputs.policy_obs)
                    if not bool(torch.isfinite(nominal).all()):
                        raise RuntimeError("nominal fallback is also nonfinite")
                    action = torch.where(finite[:, None], action, nominal)
                current_q = None if q is None else q.predict(inputs.q_obs, action)
                env.set_states(policy_binding.action_names, action)
                env.step()
                record = {
                    "step": step,
                    "decision_ms": elapsed,
                    "action": action.cpu().tolist(),
                    "base_height": env.root_states[:, 2].cpu().tolist(),
                    "tracking_error": torch.linalg.vector_norm(
                        env.base_lin_vel[:, :2] - env.commands[:, :2], dim=-1
                    )
                    .cpu()
                    .tolist(),
                    "terminated": env.terminated.cpu().tolist(),
                    "timed_out": env.timed_out.cpu().tolist(),
                    "diagnostics": {
                        k: v.cpu().tolist() for k, v in output.diagnostics.items()
                    },
                }
                if q is not None:
                    next_q = q.predict(
                        env.get_states(q_binding.obs_names),
                        policy.action(env.get_states(policy_binding.obs_names)),
                    )
                    next_q = torch.where(
                        env.terminated, q.manifest["failure_value"], next_q
                    )
                    record["current_q"] = current_q.cpu().tolist()
                    record["successor_q"] = next_q.cpu().tolist()
                    if args.threshold is not None:
                        b = current_q - args.threshold
                        record["actual_current_margin"] = b.cpu().tolist()
                        record["actual_forward_residual"] = (
                            (next_q - args.threshold - (1 - args.beta) * b)
                            .cpu()
                            .tolist()
                        )
                changes.extend(output.diagnostics["action_change"].cpu().tolist())
                log.write(strict_json(record) + "\n")
                reset = env.terminated | env.timed_out
                if bool(reset.any()):
                    ids = reset.nonzero().flatten().cpu().tolist()
                    env._reset_idx(reset)
                    env.commands.copy_(command)
                    controller.reset(ids)
        summary = {
            "decisions": args.steps,
            "batch_size": args.batch_size,
            "latency_ms_p50": float(np.percentile(latencies, 50)),
            "latency_ms_p95": float(np.percentile(latencies, 95)),
            "latency_ms_max": max(latencies),
            "decisions_over_50ms": sum(x > 50 for x in latencies),
            "controller_worlds_per_second": args.batch_size
            * args.steps
            / (sum(latencies) / 1000),
            "intervention_fraction": float(np.mean(np.array(changes) > 1e-6)),
            "mean_action_change": float(np.mean(changes)),
            "numerical_failures": failures,
            "latency_gate_passed": (
                None
                if args.require_latency_ms is None
                else max(latencies) <= args.require_latency_ms
            ),
        }
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
        if summary["latency_gate_passed"] is False:
            raise RuntimeError("single-robot latency gate exceeded; see summary.json")
        return summary
    finally:
        if controller is not None:
            controller.close()
        for model in models:
            if isinstance(model, RolloutModel):
                model.close()
        env._backend.close()


if __name__ == "__main__":
    print(json.dumps(run(parser().parse_args()), indent=2))
