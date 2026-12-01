"""V19: fresh concave go2jump training, never a checkpoint continuation.

Default budget: seed 17, CUDA/4096 worlds, 1000 updates, checkpoint every 100.
CPU/small-world preparation is allowed only with --prepare-only (no learn).
"""

import argparse
import copy
import json
import math
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import torch  # noqa: E402

from docs.plans.supplements.jump_controller.finetune_readiness import (  # noqa: E402
    _require_equal,
    _sha256,
    _source_hashes,
    rollout_geometry,
)
from gym import GYM_ROOT_DIR  # noqa: E402
from gym.envs.go2.go2jump_config import Go2JumpCfg, Go2JumpRunnerCfg  # noqa: E402
from gym.utils.helpers import class_to_dict  # noqa: E402
from gym.utils.original_cfg import (  # noqa: E402
    load_original_cfgs_from_run,
    original_cfg_source_dir,
)
from gym.utils.task_registry import task_registry  # noqa: E402
from scripts import train  # noqa: E402


ROOT = Path(GYM_ROOT_DIR)
SELECTORS = {
    "launch_score_form": "concave",
    "launch_exit_mode": "contact_and_velocity",
    "landing_qualification": "valid_launch",
}
WEIGHTS = {
    "jump_ready_progress": 1.0,
    "jump_ready_completion": 5.0,
    "jump_launch_velocity": 1.0,
    "jump_launch_delay": 1.1,
}
ALGORITHM = {
    "rollout_size": 65536,
    "batch_size": 32768,
    "max_gradient_steps": 24,
    "gamma": 0.99,
    "lam": 0.95,
}


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_envs", "--num-envs", type=int, default=4096)
    parser.add_argument("--max_iterations", "--max-iterations", type=int, default=1000)
    parser.add_argument("--run_name", "--run-name", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    options = parser.parse_args(argv)
    if options.num_envs <= 0 or options.max_iterations <= 0:
        parser.error("--num_envs and --max_iterations must be positive")
    device = torch.device(options.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("device must be cpu or cuda[:index]")
    if not options.prepare_only and (device.type != "cuda" or options.num_envs != 4096):
        parser.error(
            "training requires CUDA and 4096 worlds; use --prepare-only otherwise"
        )
    name = options.run_name
    if not name or name in (".", "..") or Path(name).name != name:
        parser.error("run name must be a nonempty directory label")
    # Labels are study identities, never implicit permission to resume a run.
    if any(
        path.name.endswith(f"_{name}") for path in (ROOT / "logs/go2jump").glob("*")
    ):
        raise FileExistsError(f"Run label already exists: {name}")
    return options


def build_fresh_configs(options):
    """Use current source, with explicit no-resume and only CLI runtime overrides."""
    env_cfg, train_cfg = Go2JumpCfg(), Go2JumpRunnerCfg()
    weights = class_to_dict(train_cfg.critic.reward.weights)
    for name, value in WEIGHTS.items():
        _require_equal(weights[name], value, f"defaults.weights.{name}")
    algorithm = class_to_dict(train_cfg.algorithm)
    for name, value in ALGORITHM.items():
        _require_equal(algorithm[name], value, f"defaults.algorithm.{name}")
    _require_equal(train_cfg.runner.experiment_name, "go2jump", "experiment")
    env_cfg.seed = train_cfg.seed = 17
    env_cfg.env.num_envs = options.num_envs
    runner = train_cfg.runner
    runner.resume = False
    runner.load_run = -1
    runner.checkpoint = -1
    runner.resume_path = None
    runner.device = options.device
    runner.max_iterations = options.max_iterations
    runner.save_interval = 100
    runner.run_name = options.run_name
    return env_cfg, train_cfg


def make_setup_args(options):
    # No resume/load_run/checkpoint/original_cfg flags are accepted by this CLI.
    return train.get_train_args(
        [
            "--task",
            "go2jump",
            "--device",
            options.device,
            "--num_envs",
            str(options.num_envs),
            "--seed",
            "17",
            "--max_iterations",
            str(options.max_iterations),
            "--save_interval",
            "100",
            "--run_name",
            options.run_name,
            "--headless",
            "--disable_wandb",
        ]
    )


def runtime_expectations(env_cfg, train_cfg):
    env_cfg, train_cfg = copy.deepcopy((env_cfg, train_cfg))
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    env_cfg.push_interval = math.ceil(
        env_cfg.push_robots.interval_s / env_cfg.control.ctrl_dt
    )
    return class_to_dict(env_cfg), class_to_dict(train_cfg)


def audit_fresh_runner(runner, train_cfg, expected_env, expected_train, options):
    """Select runtime behavior and reject restored/incorrect startup state."""
    runner.env.set_launch_score_form(SELECTORS["launch_score_form"])
    runner.env.set_launch_exit_mode(SELECTORS["launch_exit_mode"])
    runner.env.set_landing_qualification(SELECTORS["landing_qualification"])
    actual_selectors = {
        "launch_score_form": runner.env.launch_score_form,
        "launch_exit_mode": runner.env.launch_exit_mode,
        "landing_qualification": runner.env.landing_qualification,
    }
    _require_equal(actual_selectors, SELECTORS, "runtime_selectors")
    _require_equal(class_to_dict(runner.env.cfg), expected_env, "active.env")
    active = class_to_dict(train_cfg)
    active.pop("log_dir")
    active["runner"].pop("replay")
    expected = copy.deepcopy(expected_train)
    expected.pop("log_dir", None)
    expected["runner"].pop("replay", None)
    _require_equal(active, expected, "active.train")
    _require_equal(runner.actor_cfg, expected["actor"], "runner.actor")
    _require_equal(runner.critic_cfg, expected["critic"], "runner.critic")
    _require_equal(runner.alg_cfg, expected["algorithm"], "runner.algorithm")
    for name, value in ALGORITHM.items():
        _require_equal(runner.alg_cfg[name], value, f"algorithm.{name}")
    _require_equal(runner.cfg["resume"], False, "runner.resume")
    _require_equal(runner.it, 0, "starting_iteration")
    _require_equal(runner.tot_timesteps, 0, "starting_timesteps")
    _require_equal(runner.num_learning_iterations, options.max_iterations, "budget")
    _require_equal(runner.save_interval, 100, "save_interval")
    _require_equal(runner.env.num_envs, options.num_envs, "num_envs")
    _require_equal(runner.env.dt, runner.env.cfg.control.ctrl_dt, "control_dt")
    _require_equal(runner.get_obs_size(runner.actor_cfg["obs"]), 47, "actor_obs")
    _require_equal(runner.get_obs_size(runner.critic_cfg["obs"]), 51, "critic_obs")
    _require_equal(runner.get_action_size(runner.actor_cfg["actions"]), 12, "actions")
    for label, optimizer in (
        ("actor", runner.alg.optimizer),
        ("critic", runner.alg.critic_optimizer),
    ):
        if optimizer.state_dict()["state"]:
            raise RuntimeError(f"Fresh {label} optimizer must have empty state")
    sigma = runner.alg.actor.std
    if sigma.shape != (12,) or not sigma.requires_grad:
        raise RuntimeError("Expected twelve learnable fresh actor.std parameters")
    # Go2TrotRunnerCfg.actor omits init_noise_std: Actor's current default is 1.
    _require_equal(sigma, torch.ones_like(sigma), "fresh_initial_sigma")
    geometry = rollout_geometry(runner, options.max_iterations)
    return geometry, sigma.detach().cpu().tolist()


def audit_current_snapshot(log_dir):
    """setup saves current source; prove original_cfg will reload the same rewards."""
    saved_env, saved_train = load_original_cfgs_from_run("go2jump", log_dir)
    _require_equal(
        class_to_dict(saved_env), class_to_dict(Go2JumpCfg()), "snapshot.env"
    )
    _require_equal(
        class_to_dict(saved_train), class_to_dict(Go2JumpRunnerCfg()), "snapshot.train"
    )


def main(argv=None):
    options = parse_options(argv)
    env_cfg, train_cfg = build_fresh_configs(options)
    expected_env, expected_train = runtime_expectations(env_cfg, train_cfg)
    args = make_setup_args(options)
    # Registry loads only if supplied runner.resume is true; assert both inputs.
    _require_equal(args.resume, False, "args.resume")
    _require_equal(train_cfg.runner.resume, False, "config.resume")
    train_cfg, runner = train.setup(args, env_cfg, train_cfg)
    try:
        geometry, sigma = audit_fresh_runner(
            runner, train_cfg, expected_env, expected_train, options
        )
        log_dir = Path(train_cfg.log_dir)
        audit_current_snapshot(log_dir)
        metadata = {
            "study_kind": "fresh",
            "branch": "concave_launch",
            **SELECTORS,
            "starting_iteration": 0,
            "additional_updates": options.max_iterations,
            "final_iteration": options.max_iterations,
            "prepare_only": options.prepare_only,
            "fresh_initial_sigma": sigma,
            "checkpoint_loaded": False,
            "optimizer_restored": False,
            "fresh_optimizer_states_empty": True,
            "env_cfg": class_to_dict(runner.env.cfg),
            "train_cfg": class_to_dict(train_cfg),
            "active_reward_config": runner.critic_cfg["reward"],
            "rollout_geometry": geometry,
            "active_source_hashes": {
                folder: _source_hashes(ROOT / folder)
                for folder in ("gym", "learning", "scripts")
            },
            "snapshot_source_hashes": _source_hashes(original_cfg_source_dir(log_dir)),
            "launcher_sha256": _sha256(Path(__file__)),
            "command": shlex.join(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    *(sys.argv[1:] if argv is None else argv),
                ]
            ),
            "arguments": vars(options),
        }
        (log_dir / "branch_metadata.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n"
        )
        print(f"RUN_DIR={log_dir}", flush=True)
        if not options.prepare_only:
            train.train(train_cfg, runner)
    finally:
        runner.env._backend.close()


if __name__ == "__main__":
    main()
