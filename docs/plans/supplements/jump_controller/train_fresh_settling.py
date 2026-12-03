"""V31: fresh aligned go2jump touchdown-stability study, exactly 1000 updates.

Seed 17, CUDA/2048 worlds, save every 100 updates. CPU/two-world preparation
audits initialization without learning. No parent, resume, or budget CLI exists.
The 80/2 simulation gains are an explicit exception to deployment's 30/2 gains.
"""

import argparse
import copy
import json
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
from docs.plans.supplements.jump_controller.train_fresh_concave import (  # noqa: E402
    runtime_expectations,
)
from gym import GYM_ROOT_DIR  # noqa: E402
from gym.envs.go2.go2jump_config import (  # noqa: E402
    Go2JumpAlignedCfg,
    Go2JumpAlignedRunnerCfg,
)
from gym.utils.helpers import class_to_dict  # noqa: E402
from gym.utils.original_cfg import (  # noqa: E402
    load_original_cfgs_from_run,
    original_cfg_source_dir,
)
from scripts import train  # noqa: E402


ROOT = Path(GYM_ROOT_DIR)
UPDATES = 1000
STUDY_KIND = "fresh_touchdown_stability"
SELECTORS = {
    "launch_score_form": "concave",
    "launch_exit_mode": "contact_and_velocity",
    "landing_qualification": "valid_launch",
    "launch_reward_accounting": "best_progress",
}
WEIGHTS = {
    "jump_ready_progress": 1.0,
    "jump_ready_completion": 5.0,
    "jump_launch_velocity": 10.0,
    "jump_launch_delay": 1.1,
    "jump_touchdown_stability": 5.0,
}
ALGORITHM = {
    "rollout_size": 65536,
    "batch_size": 32768,
    "max_gradient_steps": 24,
    "discount_horizon": 2.0,
    "GAE_bootstrap_horizon": 0.4,
}
FRESH_FLAGS = {
    "resume": False,
    "load_run": -1,
    "checkpoint": -1,
    "resume_path": None,
}


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run_name", "--run-name", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_envs", "--num-envs", type=int, default=2048)
    parser.add_argument("--prepare-only", action="store_true")
    options = parser.parse_args(argv)
    options.max_iterations = UPDATES
    device = torch.device(options.device)
    if device.type not in ("cpu", "cuda") or options.num_envs <= 0:
        parser.error("requires cpu/cuda and positive num_envs")
    if options.prepare_only:
        if device.type != "cpu" or options.num_envs != 2:
            parser.error("preparation requires --device cpu --num_envs 2")
    elif device.type != "cuda" or options.num_envs != 2048:
        parser.error("training requires CUDA/2048 worlds")
    name = options.run_name
    if not name.strip() or name in (".", "..") or Path(name).name != name:
        parser.error("run name must be a nonempty directory label")
    if any(
        path.name.endswith(f"_{name}") for path in (ROOT / "logs/go2jump").glob("*")
    ):
        raise FileExistsError(f"Run label already exists: {name}")
    return options


def audit_profile(env, cfg):
    """Pin the approved aligned defaults without overriding reward/PPO settings."""
    _require_equal(env.jump.controller_contract, "deploy_v1", "controller_contract")
    _require_equal(env.jump.goal_height_range, [0.45, 0.65], "goal_height_range")
    _require_equal(env.control.ctrl_frequency, 100, "control_frequency")
    _require_equal(env.control.desired_sim_frequency, 200, "physics_frequency")
    _require_equal(env.control.action_ema_tau, 0.095, "action_ema_tau")
    _require_equal(env.control.gait_freq, [2.0, 2.0], "gait_frequency")
    for name, expected in (("stiffness", 80.0), ("damping", 2.0)):
        _require_equal(
            class_to_dict(env.control)[name],
            dict.fromkeys(("hip", "thigh", "calf"), expected),
            f"simulation.{name}",
        )
    _require_equal(cfg.actor.frequency, 100, "actor_frequency")
    _require_equal(cfg.runner.experiment_name, "go2jump", "experiment")
    for name, value in WEIGHTS.items():
        _require_equal(class_to_dict(cfg.critic.reward.weights)[name], value, name)
    for name, value in ALGORITHM.items():
        _require_equal(class_to_dict(cfg.algorithm)[name], value, name)


def build_configs(options):
    env, cfg = Go2JumpAlignedCfg(), Go2JumpAlignedRunnerCfg()
    audit_profile(env, cfg)
    _require_equal(options.max_iterations, UPDATES, "fixed_budget")
    env.seed = cfg.seed = 17
    env.env.num_envs = options.num_envs
    for name, value in FRESH_FLAGS.items():
        setattr(cfg.runner, name, value)
    cfg.runner.device = options.device
    cfg.runner.max_iterations = UPDATES
    cfg.runner.save_interval = 100
    cfg.runner.run_name = options.run_name
    return env, cfg


def make_setup_args(options):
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
            str(UPDATES),
            "--save_interval",
            "100",
            "--run_name",
            options.run_name,
            "--headless",
            "--disable_wandb",
        ]
    )


def audit_runner(runner, cfg, expected_env, expected_train, options):
    audit_profile(runner.env.cfg, cfg)
    _require_equal(class_to_dict(runner.env.cfg), expected_env, "active.env")
    active = class_to_dict(cfg)
    expected = copy.deepcopy(expected_train)
    # setup adds provenance/logging fields, not model/algorithm/reward overrides.
    active.pop("log_dir")
    active["runner"].pop("replay")
    expected.pop("log_dir", None)
    expected["runner"].pop("replay", None)
    _require_equal(active, expected, "active.train")
    for name, actual in (
        ("actor", runner.actor_cfg),
        ("critic", runner.critic_cfg),
        ("algorithm", runner.alg_cfg),
    ):
        _require_equal(actual, expected[name], f"runner.{name}")
    runner_cfg = copy.deepcopy(runner.cfg)
    runner_cfg.pop("replay")
    _require_equal(runner_cfg, expected["runner"], "runner.config")
    for name, value in FRESH_FLAGS.items():
        _require_equal(runner.cfg[name], value, f"runner.{name}")
    _require_equal(
        {
            "launch_score_form": runner.env.launch_score_form,
            "launch_exit_mode": runner.env.launch_exit_mode,
            "landing_qualification": runner.env.landing_qualification,
            "launch_reward_accounting": runner.env.launch_reward_accounting,
        },
        SELECTORS,
        "runtime.selectors",
    )
    for name, actual, expected_value in (
        ("starting_iteration", runner.it, 0),
        ("starting_timesteps", runner.tot_timesteps, 0),
        ("budget", runner.num_learning_iterations, UPDATES),
        ("save_interval", runner.save_interval, 100),
        ("num_envs", runner.env.num_envs, options.num_envs),
        ("control_dt", runner.env.dt, 0.01),
        ("derived.ctrl_dt", runner.env.cfg.control.ctrl_dt, 0.01),
        ("derived.sim_dt", runner.env.cfg.sim_dt, 0.005),
        ("derived.decimation", runner.env.cfg.control.decimation, 2),
        ("derived.gamma", runner.alg_cfg["gamma"], 0.995),
        ("derived.lam", runner.alg_cfg["lam"], 0.975),
        ("actor_obs", runner.get_obs_size(runner.actor_cfg["obs"]), 47),
        ("critic_obs", runner.get_obs_size(runner.critic_cfg["obs"]), 51),
        ("actions", runner.get_action_size(runner.actor_cfg["actions"]), 12),
    ):
        _require_equal(actual, expected_value, name)
    for label, optimizer in (
        ("actor", runner.alg.optimizer),
        ("critic", runner.alg.critic_optimizer),
    ):
        if optimizer.state_dict()["state"]:
            raise RuntimeError(f"Fresh {label} optimizer must have empty state")
    sigma = runner.alg.actor.std
    if sigma.shape != (12,) or not sigma.requires_grad:
        raise RuntimeError("Expected twelve learnable fresh actor.std parameters")
    _require_equal(sigma, torch.ones_like(sigma), "fresh_initial_sigma")
    return rollout_geometry(runner, UPDATES), sigma.detach().cpu().tolist()


def audit_current_snapshot(log_dir):
    """Read setup's untouched source snapshot using its registered ALIGNED task."""
    saved_env, saved_cfg = load_original_cfgs_from_run("go2jump", log_dir)
    _require_equal(
        class_to_dict(saved_env), class_to_dict(Go2JumpAlignedCfg()), "snapshot.env"
    )
    _require_equal(
        class_to_dict(saved_cfg),
        class_to_dict(Go2JumpAlignedRunnerCfg()),
        "snapshot.train",
    )


def main(argv=None):
    options = parse_options(argv)
    env, cfg = build_configs(options)
    expected_env, expected_train = runtime_expectations(env, cfg)
    args = make_setup_args(options)
    for name, value in {
        "resume": False,
        "original_cfg": False,
        "load_run": None,
        "checkpoint": None,
    }.items():
        _require_equal(vars(args)[name], value, f"args.{name}")
    cfg, runner = train.setup(args, env, cfg)
    try:
        geometry, sigma = audit_runner(
            runner, cfg, expected_env, expected_train, options
        )
        log_dir = Path(cfg.log_dir)
        audit_current_snapshot(log_dir)
        metadata = {
            "study_kind": STUDY_KIND,
            "branch": "concave_launch",
            **SELECTORS,
            "starting_iteration": runner.it,
            "starting_timesteps": runner.tot_timesteps,
            "additional_updates": UPDATES,
            "final_iteration": UPDATES,
            "prepare_only": options.prepare_only,
            "checkpoint_loaded": False,
            "optimizer_restored": False,
            "fresh_optimizer_states_empty": True,
            "fresh_initial_sigma": sigma,
            "sigma_intervention": None,
            "study_settings": {
                "controller_contract": "deploy_v1",
                "goal_height_range": runner.env.cfg.jump.goal_height_range,
                "weights": WEIGHTS,
                "simulation_pd": [80.0, 2.0],
                "deployment_pd_reference": [30.0, 2.0],
                "simulation_gain_exception": True,
                "action_ema_tau_s": runner.env.cfg.control.action_ema_tau,
            },
            "env_cfg": class_to_dict(runner.env.cfg),
            "train_cfg": class_to_dict(cfg),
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
            train.train(cfg, runner)
    finally:
        runner.env._backend.close()


if __name__ == "__main__":
    main()
