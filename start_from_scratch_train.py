"""Train the Go2 Jump V36 submission from a fresh initialization."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import torch

import gym.envs  # noqa: F401 -- register tasks
from gym.envs.go2.go2jump_config import Go2JumpAlignedRunnerCfg
from gym.utils.helpers import class_to_dict
from gym.utils.logging_and_saving.local_code_save_helper import (
    save_original_cfg_to_logs,
)
from gym.utils.original_cfg import load_original_cfgs_from_run, original_cfg_source_dir
from gym.utils.task_registry import task_registry
from scripts import train


TASK = "go2jump"
ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "logs" / TASK
GATE = "ready_or_terminate"


@dataclass(frozen=True)
class TrainingPlan:
    device: str
    worlds: int
    total_updates: int
    block_updates: int
    save_interval: int
    seed: int


def training_plan(smoke=None):
    settings = Go2JumpAlignedRunnerCfg.submission
    if smoke:
        return TrainingPlan(smoke, 4, 10, 5, 5, settings.seed)
    env, _ = task_registry.get_cfgs(TASK)
    return TrainingPlan(
        "cuda:0",
        env.env.num_envs,
        settings.total_updates,
        settings.block_updates,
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


def train_block(plan, label, start, parent=None, smoke=False):
    if parent is None:
        env_cfg, runner_cfg = deepcopy(task_registry.get_cfgs(TASK))
    else:
        if not (parent / f"model_{start}.pt").is_file():
            raise FileNotFoundError(f"Missing V36 parent model_{start}.pt in {parent}")
        env_cfg, runner_cfg = load_original_cfgs_from_run(TASK, parent)
    if smoke:
        runner_cfg.algorithm.rollout_size = plan.worlds * 32
        runner_cfg.algorithm.batch_size = plan.worlds * 16

    args = [
        "--task",
        TASK,
        "--device",
        plan.device,
        "--backend",
        "mujoco",
        "--num_envs",
        str(plan.worlds),
        "--seed",
        str(plan.seed),
        "--max_iterations",
        str(plan.block_updates),
        "--save_interval",
        str(plan.save_interval),
        "--run_name",
        label,
        "--headless",
        "--disable_wandb",
    ]
    if parent is not None:
        args += ["--resume", "--load_run", parent.name, "--checkpoint", str(start)]
    cfg, runner = train.setup(train.get_train_args(args), env_cfg, runner_cfg)
    run = Path(cfg.log_dir)
    try:
        runner.env.set_scheduled_training_trigger(GATE)
        if runner.it != start or runner.env.scheduled_training_trigger != GATE:
            raise RuntimeError(
                f"Incorrect V36 checkpoint iteration or readiness gate: {run}"
            )
        parent_digest = None
        restored_lr = None
        if parent is not None:
            restored_lr = runner.alg.optimizer.param_groups[0]["lr"]
            runner.alg.learning_rate = restored_lr
            save_original_cfg_to_logs(str(run), str(original_cfg_source_dir(parent)))
            with (parent / f"model_{start}.pt").open("rb") as checkpoint:
                parent_digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        metadata = {
            "study_kind": (
                "scheduled_trigger_readiness_fresh"
                if parent is None
                else "scheduled_trigger_readiness_plateau"
            ),
            "recipe": "v36-fixed-budget",
            "smoke": smoke,
            "branch": "concave_launch",
            "launch_score_form": runner.env.launch_score_form,
            "launch_exit_mode": runner.env.launch_exit_mode,
            "landing_qualification": runner.env.landing_qualification,
            "launch_reward_accounting": runner.env.launch_reward_accounting,
            "scheduled_training_trigger": runner.env.scheduled_training_trigger,
            "starting_iteration": start,
            "final_iteration": start + plan.block_updates,
            "parent_run": parent.name if parent is not None else None,
            "parent_sha256": parent_digest,
            "restored_actor_lr": restored_lr,
            "env_cfg": class_to_dict(runner.env.cfg),
            "train_cfg": class_to_dict(cfg),
        }
        (run / "branch_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        train.train(cfg, runner)
    finally:
        runner.env._backend.close()
    endpoint = run / f"model_{start + plan.block_updates}.pt"
    if runner.it != start + plan.block_updates or not endpoint.is_file():
        raise RuntimeError(f"V36 block failed to produce endpoint: {endpoint}")
    saved = torch.load(endpoint, map_location="cpu", weights_only=True)
    if saved["iter"] != runner.it or not finite_state(saved):
        raise RuntimeError(f"Invalid iteration or nonfinite V36 checkpoint: {endpoint}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--smoke",
        nargs="?",
        const="cpu",
        choices=("cpu", "cuda:0"),
        help="Run two short blocks with four worlds (CPU unless cuda:0 is specified).",
    )
    parser.add_argument(
        "--block", nargs=2, metavar=("LABEL", "START"), help=argparse.SUPPRESS
    )
    parser.add_argument("--parent", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    plan = training_plan(args.smoke)
    if plan.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("V36 requires CUDA and MuJoCo Warp. Use --smoke for a CPU check.")
    if args.block:
        label, start = args.block
        train_block(plan, label, int(start), args.parent, smoke=args.smoke is not None)
        return
    if args.parent:
        parser.error("--parent is only used by internal block workers")

    tag = f"v36-{'smoke-' if args.smoke else ''}{uuid4().hex[:12]}"
    parent = None
    for start in range(0, plan.total_updates, plan.block_updates):
        label = f"{tag}-{start + plan.block_updates}"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--block",
            label,
            str(start),
        ]
        if args.smoke:
            command += ["--smoke", args.smoke]
        if parent is not None:
            command += ["--parent", str(parent)]
        subprocess.run(command, cwd=ROOT, check=True)
        runs = list(RUNS.glob(f"*_{label}"))
        if len(runs) != 1:
            raise RuntimeError(f"Expected one V36 run for {label}, found {len(runs)}")
        parent = runs[0]
    print(f"Final checkpoint: {parent / f'model_{plan.total_updates}.pt'}")
    print(
        f"Export: python -m scripts.export_go2_policy --task {TASK} "
        f"--run_name {parent.name} --name {tag}"
    )


if __name__ == "__main__":
    main()
