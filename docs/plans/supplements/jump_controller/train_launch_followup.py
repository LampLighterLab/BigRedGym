"""V20/V21: fresh launch-weight x10 or exact continuation, 1000 updates each.

Training is seed 17, CUDA/4096 worlds; CPU/small-world --prepare-only audits
configuration and initialization without learning. No sigma intervention.
"""

import argparse
import copy
import json
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import torch  # noqa: E402

from docs.plans.supplements.jump_controller import train_fresh_concave as fresh  # noqa: E402
from docs.plans.supplements.jump_controller.finetune_readiness import (  # noqa: E402
    _require_equal,
    _rewrite_weights,
    _sha256,
    _source_hashes,
    rollout_geometry,
)
from gym.utils.helpers import class_to_dict  # noqa: E402
from gym.utils.logging_and_saving.local_code_save_helper import (  # noqa: E402
    save_original_cfg_to_logs,
)
from gym.utils.original_cfg import (  # noqa: E402
    load_original_cfgs_from_run,
    original_cfg_source_dir,
)
from scripts import train  # noqa: E402


ROOT = fresh.ROOT
PARENT_RUN = "Dec01_10-28-31_jump-fresh1000-concave-v19-20261201-a"
PARENT_SHA256 = "b10003b31e3ccb9c2cbc2a3f13a7283cc9c4ef9f7c3d7983ade358c659f8f15e"
X10_PARENT_RUN = "Dec01_11-05-16_jump-v20-fresh_x10-20261201-a"
X10_PARENT_SHA256 = "7b78dc3f948d1934770174d499354fc756a81ed6d1b1cc7a680a954617027ae2"
SELECTORS = fresh.SELECTORS.copy()
UPDATES = 1000


def is_continuation(branch):
    return branch in ("continue", "continue_x10")


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--branch", required=True, choices=("fresh_x10", "continue", "continue_x10")
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_envs", "--num-envs", type=int, default=4096)
    parser.add_argument("--run_name", "--run-name", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    options = parser.parse_args(argv)
    options.max_iterations = UPDATES
    device = torch.device(options.device)
    if device.type not in ("cpu", "cuda") or options.num_envs <= 0:
        parser.error("requires a cpu/cuda device and positive num_envs")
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


def study_configs(branch, parent_run):
    """Raw saved-config expectations, before runtime/logging/seed overrides."""
    if branch == "fresh_x10":
        env_cfg, cfg = fresh.Go2JumpCfg(), fresh.Go2JumpRunnerCfg()
    elif is_continuation(branch):
        env_cfg, cfg = load_original_cfgs_from_run("go2jump", parent_run)
    else:
        raise ValueError(f"Unknown followup branch: {branch!r}")
    for name, value in fresh.WEIGHTS.items():
        if branch == "continue_x10" and name == "jump_launch_velocity":
            value = 10.0
        _require_equal(class_to_dict(cfg.critic.reward.weights)[name], value, name)
    for name, value in fresh.ALGORITHM.items():
        _require_equal(class_to_dict(cfg.algorithm)[name], value, name)
    _require_equal(cfg.runner.experiment_name, "go2jump", "experiment")
    if branch == "fresh_x10":
        cfg.critic.reward.weights.jump_launch_velocity = 10.0
    return env_cfg, cfg


def build_configs(options, parent_run):
    env_cfg, cfg = study_configs(options.branch, parent_run)
    env_cfg.seed = cfg.seed = 17
    env_cfg.env.num_envs = options.num_envs
    runner = cfg.runner
    runner.resume = is_continuation(options.branch)
    runner.load_run = parent_run.name if runner.resume else -1
    runner.checkpoint = 1000 if runner.resume else -1
    runner.resume_path = None
    runner.device = options.device
    runner.max_iterations = UPDATES
    runner.save_interval = 100
    runner.run_name = options.run_name
    return env_cfg, cfg


def make_setup_args(options, parent_run):
    args = fresh.make_setup_args(options)
    if is_continuation(options.branch):
        args.resume = True
        args.load_run = parent_run.name
        args.checkpoint = 1000
    return args


def audit_continuation(
    runner, cfg, expected_env, expected_train, saved, starting_iteration=1000
):
    """Exact restore includes std/normalizers and both complete Adam trees."""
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
    active = class_to_dict(cfg)
    active.pop("log_dir")
    active["runner"].pop("replay")
    expected = copy.deepcopy(expected_train)
    expected.pop("log_dir", None)
    expected["runner"].pop("replay", None)
    _require_equal(active, expected, "active.train")
    for name, actual in (
        ("actor", runner.actor_cfg),
        ("critic", runner.critic_cfg),
        ("algorithm", runner.alg_cfg),
    ):
        _require_equal(actual, expected[name], f"runner.{name}")
    _require_equal(runner.cfg["resume"], True, "resume")
    _require_equal(runner.it, starting_iteration, "starting_iteration")
    _require_equal(saved["iter"], starting_iteration, "checkpoint.iter")
    _require_equal(runner.num_learning_iterations, UPDATES, "additional_budget")
    _require_equal(runner.save_interval, 100, "save_interval")
    _require_equal(runner.env.dt, runner.env.cfg.control.ctrl_dt, "control_dt")
    _require_equal(runner.get_obs_size(runner.actor_cfg["obs"]), 47, "actor_obs")
    _require_equal(runner.get_obs_size(runner.critic_cfg["obs"]), 51, "critic_obs")
    _require_equal(runner.get_action_size(runner.actor_cfg["actions"]), 12, "actions")
    states = {
        "actor_state_dict": runner.alg.actor.state_dict(),
        "critic_state_dict": runner.alg.critic.state_dict(),
        "optimizer_state_dict": runner.alg.optimizer.state_dict(),
        "critic_optimizer_state_dict": runner.alg.critic_optimizer.state_dict(),
    }
    for key, state in states.items():
        _require_equal(state, saved[key], key)
    if len(runner.alg.optimizer.param_groups) != 1:
        raise RuntimeError("Expected exactly one actor optimizer parameter group")
    restored_lr = runner.alg.optimizer.param_groups[0]["lr"]
    previous_lr = runner.alg.learning_rate
    # Generic load restores optimizer LR but not PPO2's adaptive scheduler scalar.
    runner.alg.learning_rate = restored_lr
    return {
        "validated_restoration": {key: True for key in states},
        "learning_rate_alignment": {
            "previous_scalar": previous_lr,
            "restored_actor_optimizer_lr": restored_lr,
            "aligned_scalar": runner.alg.learning_rate,
            "critic_optimizer_lrs": [
                group["lr"] for group in runner.alg.critic_optimizer.param_groups
            ],
        },
    }


def save_study_snapshot(log_dir, branch, parent_run):
    """Copy first, mutate only the new snapshot, then prove original_cfg roundtrip."""
    log_dir = Path(log_dir).resolve()
    parent_run = Path(parent_run).resolve()
    if log_dir == parent_run or parent_run in log_dir.parents:
        raise ValueError("Snapshot must not be written inside the parent run")
    expected_env, expected_train = study_configs(branch, parent_run)
    source = original_cfg_source_dir(parent_run if is_continuation(branch) else log_dir)
    save_original_cfg_to_logs(str(log_dir), str(source))
    if branch == "fresh_x10":
        target = original_cfg_source_dir(log_dir) / "go2/go2jump_config.py"
        _rewrite_weights(target, {"jump_launch_velocity": 10.0})
    saved_env, saved_train = load_original_cfgs_from_run("go2jump", log_dir)
    _require_equal(
        class_to_dict(saved_env), class_to_dict(expected_env), "snapshot.env"
    )
    _require_equal(
        class_to_dict(saved_train), class_to_dict(expected_train), "snapshot.train"
    )


def main(argv=None):
    options = parse_options(argv)
    continuing = is_continuation(options.branch)
    parent_name, expected_sha = (
        (X10_PARENT_RUN, X10_PARENT_SHA256)
        if options.branch == "continue_x10"
        else (PARENT_RUN, PARENT_SHA256)
    )
    parent_run = ROOT / "logs/go2jump" / parent_name
    checkpoint = parent_run / "model_1000.pt"
    parent_metadata = {}
    if continuing:
        parent_sha = _sha256(checkpoint)
        _require_equal(parent_sha, expected_sha, "parent.sha256")
        parent_metadata = {
            "parent_run": str(parent_run),
            "parent_checkpoint": str(checkpoint),
            "parent_sha256": parent_sha,
            "parent_source_hashes": _source_hashes(original_cfg_source_dir(parent_run)),
        }
    env_cfg, cfg = build_configs(options, parent_run)
    expected_env, expected_train = fresh.runtime_expectations(env_cfg, cfg)
    args = make_setup_args(options, parent_run)
    _require_equal(args.resume, continuing, "args.resume")
    _require_equal(args.original_cfg, False, "args.original_cfg")
    cfg, runner = train.setup(args, env_cfg, cfg)
    try:
        if continuing:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            audit = audit_continuation(runner, cfg, expected_env, expected_train, saved)
            _require_equal(
                _sha256(checkpoint), expected_sha, "parent.sha256.after_load"
            )
        else:
            _, sigma = fresh.audit_fresh_runner(
                runner, cfg, expected_env, expected_train, options
            )
            audit = {"fresh_initial_sigma": sigma, "fresh_optimizer_states_empty": True}
        geometry = rollout_geometry(runner, UPDATES)
        _require_equal(runner.env.num_envs, options.num_envs, "num_envs")
        log_dir = Path(cfg.log_dir)
        save_study_snapshot(log_dir, options.branch, parent_run)
        if continuing:
            _require_equal(
                _source_hashes(original_cfg_source_dir(parent_run)),
                parent_metadata["parent_source_hashes"],
                "parent.source_unchanged",
            )
        metadata = {
            "study_kind": options.branch,
            "branch": "concave_launch",  # Existing evaluator's selector identity.
            **SELECTORS,
            **parent_metadata,
            **audit,
            "starting_iteration": runner.it,
            "additional_updates": UPDATES,
            "final_iteration": runner.it + UPDATES,
            "prepare_only": options.prepare_only,
            "checkpoint_loaded": continuing,
            "optimizer_restored": continuing,
            "sigma_intervention": None,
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
