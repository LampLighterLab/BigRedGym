"""V25: one fresh seed-17 best-progress run, exactly 1000 PPO updates.

Training requires CUDA/4096 worlds. CPU/small-world --prepare-only audits
fresh initialization and saved configs without learning; it is not run evidence.
No checkpoint, parent, resume, budget, or sigma-intervention CLI is provided.
"""

import argparse
import json
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import torch  # noqa: E402

from docs.plans.supplements.jump_controller import train_fresh_concave as fresh  # noqa: E402
from docs.plans.supplements.jump_controller import train_launch_followup as followup  # noqa: E402
from gym.utils.helpers import class_to_dict  # noqa: E402


ROOT = fresh.ROOT
UPDATES = 1000
STUDY_KIND = "fresh_launch_progress"
SELECTORS = {**fresh.SELECTORS, "launch_reward_accounting": "best_progress"}


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_name", "--run-name", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_envs", "--num-envs", type=int, default=4096)
    parser.add_argument("--prepare-only", action="store_true")
    options = parser.parse_args(argv)
    options.max_iterations = UPDATES
    device = torch.device(options.device)
    if device.type not in ("cpu", "cuda") or options.num_envs <= 0:
        parser.error("requires cpu/cuda and positive num_envs")
    if not options.prepare_only and (device.type != "cuda" or options.num_envs != 4096):
        parser.error("training requires CUDA/4096 worlds; use --prepare-only otherwise")
    name = options.run_name
    if not name or name in (".", "..") or Path(name).name != name:
        parser.error("run name must be a nonempty directory label")
    if any(
        path.name.endswith(f"_{name}") for path in (ROOT / "logs/go2jump").glob("*")
    ):
        raise FileExistsError(f"Run label already exists: {name}")
    return options


def build_configs(options):
    """Fresh current defaults, changing only launch weight and run parameters."""
    fresh._require_equal(options.max_iterations, UPDATES, "budget")
    env, cfg = fresh.build_fresh_configs(options)
    cfg.critic.reward.weights.jump_launch_velocity = 10.0
    return env, cfg


def make_setup_args(options):
    return fresh.make_setup_args(options)


def audit_runner(runner, cfg, expected_env, expected_train, options):
    """Reject restored state and apply all runtime selectors before learning."""
    runner.env.set_launch_reward_accounting(SELECTORS["launch_reward_accounting"])
    fresh._require_equal(
        runner.env.launch_reward_accounting,
        SELECTORS["launch_reward_accounting"],
        "runtime.accounting",
    )
    geometry, sigma = fresh.audit_fresh_runner(
        runner, cfg, expected_env, expected_train, options
    )
    for key, expected in {
        "resume": False,
        "load_run": -1,
        "checkpoint": -1,
        "resume_path": None,
    }.items():
        fresh._require_equal(runner.cfg[key], expected, f"runner.{key}")
    fresh._require_equal(runner.num_learning_iterations, UPDATES, "fixed_budget")
    fresh._require_equal(
        runner.critic_cfg["reward"]["weights"]["jump_launch_velocity"],
        10.0,
        "launch_weight",
    )
    return geometry, sigma


def save_study_snapshot(log_dir):
    """Rewrite only this run's copied source and prove the exact raw round-trip."""
    log_dir = Path(log_dir).resolve()
    expected_env, expected_cfg = followup.study_configs("fresh_x10", None)
    source = followup.original_cfg_source_dir(log_dir)
    followup.save_original_cfg_to_logs(str(log_dir), str(source))
    followup._rewrite_weights(
        followup.original_cfg_source_dir(log_dir) / "go2/go2jump_config.py",
        {"jump_launch_velocity": 10.0},
    )
    saved_env, saved_cfg = followup.load_original_cfgs_from_run("go2jump", log_dir)
    fresh._require_equal(
        class_to_dict(saved_env), class_to_dict(expected_env), "snapshot.env"
    )
    fresh._require_equal(
        class_to_dict(saved_cfg), class_to_dict(expected_cfg), "snapshot.train"
    )


def main(argv=None):
    options = parse_options(argv)
    env_cfg, cfg = build_configs(options)
    expected_env, expected_train = fresh.runtime_expectations(env_cfg, cfg)
    args = make_setup_args(options)
    for key, expected in {
        "resume": False,
        "original_cfg": False,
        "load_run": None,
        "checkpoint": None,
    }.items():
        fresh._require_equal(vars(args)[key], expected, f"args.{key}")
    fresh._require_equal(cfg.runner.resume, False, "config.resume")
    cfg, runner = fresh.train.setup(args, env_cfg, cfg)
    try:
        geometry, sigma = audit_runner(
            runner, cfg, expected_env, expected_train, options
        )
        log_dir = Path(cfg.log_dir)
        save_study_snapshot(log_dir)
        metadata = {
            "study_kind": STUDY_KIND,
            "branch": "concave_launch",
            "launch_score_form": runner.env.launch_score_form,
            "launch_exit_mode": runner.env.launch_exit_mode,
            "landing_qualification": runner.env.landing_qualification,
            "launch_reward_accounting": runner.env.launch_reward_accounting,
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
            "env_cfg": class_to_dict(runner.env.cfg),
            "train_cfg": class_to_dict(cfg),
            "active_reward_config": runner.critic_cfg["reward"],
            "rollout_geometry": geometry,
            "active_source_hashes": {
                folder: fresh._source_hashes(ROOT / folder)
                for folder in ("gym", "learning", "scripts")
            },
            "snapshot_source_hashes": fresh._source_hashes(
                followup.original_cfg_source_dir(log_dir)
            ),
            "launcher_sha256": fresh._sha256(Path(__file__)),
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
            fresh.train.train(cfg, runner)
    finally:
        runner.env._backend.close()


if __name__ == "__main__":
    main()
