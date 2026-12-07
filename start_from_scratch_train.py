"""Train the v0.5 Go2 jump policy from scratch or resume a saved PPO checkpoint."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
from importlib.metadata import version as package_version
import json
import math
from pathlib import Path
from uuid import uuid4

import torch

import gym.envs  # noqa: F401 -- register tasks
from gym.envs.go2.go2jump_config import Go2JumpAlignedRunnerCfg
from gym.utils.helpers import class_to_dict
from gym.utils.task_registry import task_registry
from scripts import train


TASK = "go2jump"


@dataclass(frozen=True)
class TrainingPlan:
    device: str
    worlds: int
    total_updates: int
    save_interval: int
    seed: int


def training_plan(smoke=None, experiment="B", iterations=None):
    if iterations is not None and (smoke or iterations < 1):
        raise ValueError("--iterations requires a positive non-smoke budget")
    settings = Go2JumpAlignedRunnerCfg.submission
    if smoke:
        return TrainingPlan(
            smoke,
            32 if experiment in ("R", "R1", "R2", "R3", "V05") else 4,
            10,
            5,
            settings.seed,
        )
    env, _ = task_registry.get_cfgs(TASK)
    return TrainingPlan(
        "cuda:0",
        env.env.num_envs,
        iterations or (2000 if experiment == "R3" else settings.total_updates),
        settings.save_interval,
        settings.seed,
    )


def finite_state(value):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite_state(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_state(item) for item in value)
    return not isinstance(value, float) or math.isfinite(value)


def resume_checkpoint(path, plan, *, experiment, backend, task, smoke):
    """Validate a launcher checkpoint before allocating a simulator."""
    path = Path(path).expanduser().resolve(strict=True)
    metadata = json.loads((path.parent / "branch_metadata.json").read_text())
    expected = {"experiment": experiment, "requested_backend": backend, "task": task}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Resume {key} mismatch: expected {value!r}")
    if bool(metadata["smoke"]) != bool(smoke):
        raise ValueError("Resume smoke setting does not match the source run")
    env_cfg = metadata["env_cfg"]
    if env_cfg["seed"] != plan.seed or env_cfg["env"]["num_envs"] != plan.worlds:
        raise ValueError("Resume seed or environment count does not match")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "actor_state_dict",
        "critic_state_dict",
        "optimizer_state_dict",
        "critic_optimizer_state_dict",
        "iter",
    }
    if not required.issubset(saved) or not finite_state(saved):
        raise ValueError("Resume requires a finite model and both optimizer states")
    iteration = saved["iter"]
    if type(iteration) is not int or not 0 <= iteration < plan.total_updates:
        raise ValueError("Resume iteration must be below the target total --iterations")
    return path, iteration, metadata


def train_from_scratch(plan, *, smoke, experiment="B", backend="mujoco", resume=None):
    if backend == "vsim" and torch.device(plan.device).type != "cuda":
        raise ValueError("VSim requires a CUDA device. Use --smoke cuda:0.")
    task = {
        "A": "go2jump_sim_reference",
        "B": TASK,
        "R": "go2jump_reference_init",
        "R1": "go2jump_reference_init",
        "V05": "go2jump_standing_reference",
        "R3": "go2jump_persistent_reference",
        "R2": "go2jump_complete_reference",
    }[experiment]
    source = None
    starting_iteration = 0
    if resume is not None:
        resume, starting_iteration, source = resume_checkpoint(
            resume, plan, experiment=experiment, backend=backend, task=task, smoke=smoke
        )
    env_cfg, runner_cfg = deepcopy(task_registry.get_cfgs(task))
    if experiment in ("R3", "V05"):
        runner_cfg.submission.total_updates = plan.total_updates
    version = "v04" if experiment in ("R", "R1", "R2", "R3", "V05") else "v03"
    if experiment == "V05":
        version = "v05"
    label = f"{version}-{experiment}-{'smoke-' if smoke else ''}{uuid4().hex[:12]}"
    if smoke:
        runner_cfg.algorithm.rollout_size = plan.worlds * 32
        runner_cfg.algorithm.batch_size = plan.worlds * 16

    args = [
        "--task",
        task,
        "--experiment_name",
        task,
        "--device",
        plan.device,
        "--backend",
        backend,
        "--num_envs",
        str(plan.worlds),
        "--seed",
        str(plan.seed),
        "--max_iterations",
        str(plan.total_updates),
        "--save_interval",
        str(plan.save_interval),
        "--run_name",
        label,
        "--headless",
        "--disable_wandb",
    ]
    cfg, runner = train.setup(train.get_train_args(args), env_cfg, runner_cfg)
    run = Path(cfg.log_dir)
    try:
        if (
            runner.it != 0
            or runner.env.scheduled_training_trigger
            != env_cfg.jump.scheduled_training_trigger
        ):
            raise RuntimeError(f"Incorrect initial iteration or readiness gate: {run}")
        if resume is not None:
            if source.get("scheduled_training_trigger") != (
                runner.env.scheduled_training_trigger
            ):
                raise ValueError("Resume readiness gate does not match the source run")
            runner.load(str(resume), load_optimizer=True)
            if runner.it != starting_iteration:
                raise RuntimeError("Resume checkpoint iteration changed during loading")
            runner.num_learning_iterations = plan.total_updates - starting_iteration
            # PPO adapts this Python scalar separately from the optimizer state.
            runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
        metadata = {
            "study_kind": (
                "scheduled_trigger_readiness_resume"
                if resume is not None
                else "scheduled_trigger_readiness_fresh"
            ),
            "recipe": "v36-controller-v03",
            "smoke": smoke,
            "experiment": experiment,
            "task": task,
            "requested_backend": backend,
            "actual_backend": type(runner.env._backend).__name__,
            "engine_version": package_version(
                "vlearn" if backend == "vsim" else "mujoco"
            ),
            "branch": "concave_launch",
            "launch_score_form": runner.env.launch_score_form,
            "launch_exit_mode": runner.env.launch_exit_mode,
            "landing_qualification": runner.env.landing_qualification,
            "launch_reward_accounting": runner.env.launch_reward_accounting,
            "scheduled_training_trigger": runner.env.scheduled_training_trigger,
            "starting_iteration": starting_iteration,
            "final_iteration": plan.total_updates,
            "env_cfg": class_to_dict(runner.env.cfg),
            "train_cfg": class_to_dict(cfg),
        }
        if resume is not None:
            metadata["resume"] = {
                "checkpoint": str(resume),
                "restored": ["actor", "critic", "optimizers", "iteration"],
                "reset": ["simulation", "rng", "task_counters", "rollout_storage"],
                "vitals_iteration_offset": starting_iteration,
            }
        if experiment in ("R", "R1", "R2", "R3", "V05"):
            boundaries = (4, 8) if smoke else (400, 800)
            if experiment == "R2":
                boundaries = (4, 7) if smoke else (400, 700)
            if experiment in ("R3", "V05"):
                boundaries = (4, 7) if smoke else (400, 1000)
            runner.env.enable_reference_initialization(
                lambda: max(1, runner.it), boundaries
            )
            metadata["recipe"] = "v36-reference-init-v04"
            metadata["reference_initialization"] = {
                "boundaries": boundaries,
                "training_only": True,
            }
            if experiment in ("R2", "R3", "V05"):
                metadata["recipe"] = "v04-R2-complete-reference"
                metadata["reference_initialization"].update(
                    categories=runner.env.categories,
                    reset_probabilities=runner.env.probabilities,
                    capture_ticks=runner.env.capture_ticks,
                )
            if experiment in ("R3", "V05"):
                metadata["recipe"] = (
                    "v05-standing-reference"
                    if experiment == "V05"
                    else "v04-R3-persistent-reference"
                )
                metadata["reference_initialization"].update(
                    airborne_heights=runner.env.heights,
                    height_weights=runner.env.height_weights,
                )
        (run / "branch_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        train.train(cfg, runner)
    finally:
        runner.env._backend.close()
    endpoint = run / f"model_{plan.total_updates}.pt"
    if runner.it != plan.total_updates or not endpoint.is_file():
        raise RuntimeError(f"Training failed to produce endpoint: {endpoint}")
    saved = torch.load(endpoint, map_location="cpu", weights_only=True)
    if saved["iter"] != runner.it or not finite_state(saved):
        raise RuntimeError(f"Invalid iteration or nonfinite checkpoint: {endpoint}")
    print(f"Final checkpoint: {endpoint}")
    if experiment not in ("B", "V05"):
        print("Simulation reference only.")
        return
    print(
        f"Export: python -m scripts.export_go2_policy --task {task} "
        f"--run_name {run.name} --name {label}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--backend",
        choices=("mujoco", "vsim"),
        default="mujoco",
        help="Training simulator. VSim requires the licensed CUDA installation.",
    )
    parser.add_argument(
        "--smoke",
        nargs="?",
        const="cpu",
        choices=("cpu", "cuda:0"),
        help="Run ten reduced-size continuous updates (default: CPU).",
    )
    parser.add_argument(
        "--experiment",
        choices=("A", "B", "R", "R1", "R2", "R3", "V05"),
        default="V05",
        help="V05: soft PD with waiting episodes (default). R1/R2/R3: prior curricula.",
    )
    parser.add_argument(
        "--iterations", type=int, help="Target total updates (R3: 2000; others: 1000)."
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Launcher checkpoint to continue in a new run directory.",
    )
    args = parser.parse_args()
    try:
        plan = training_plan(args.smoke, args.experiment, args.iterations)
    except ValueError as exc:
        parser.error(str(exc))
    if args.backend == "vsim" and plan.device == "cpu":
        parser.error("VSim requires a CUDA device. Use --smoke cuda:0.")
    if plan.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error(f"CUDA is unavailable for --backend {args.backend}.")
    train_from_scratch(
        plan,
        smoke=args.smoke is not None,
        experiment=args.experiment,
        backend=args.backend,
        **({"resume": args.resume} if args.resume is not None else {}),
    )


if __name__ == "__main__":
    main()
