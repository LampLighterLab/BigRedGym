"""Fork the approved iteration-600 readiness checkpoint, without changing defaults.

Each invocation creates one independent branch. ``--updates`` is an ADDITIONAL
budget; ``--prepare-only`` restores and audits state but never calls learn().
"""

import argparse
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import shlex
import sys

# Direct script invocation must work outside the product working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import torch  # noqa: E402

from gym import GYM_ROOT_DIR  # noqa: E402
from gym.utils.helpers import class_to_dict  # noqa: E402
from gym.utils.logging_and_saving.local_code_save_helper import (  # noqa: E402
    save_original_cfg_to_logs,
)
from gym.utils.original_cfg import (  # noqa: E402
    load_original_cfgs_from_run,
    original_cfg_source_dir,
    saved_task_config_paths,
)
from gym.utils.task_registry import task_registry  # noqa: E402
from scripts import train  # noqa: E402


ROOT = Path(GYM_ROOT_DIR)
DEFAULT_PARENT = "Nov29_12-57-20_jump-gpu600-readiness-20261129-a"
PARENT_SHA256 = "ce98c3b59d23255441f10abc6088b083b1f7f0dd9dc47bf8537df68d06d40739"
WEIGHTS = {
    "control": {"jump_ready_progress": 1.0, "jump_ready_completion": 5.0},
    "half": {"jump_ready_progress": 0.5, "jump_ready_completion": 2.5},
    "linear": {"jump_ready_progress": 1.0, "jump_ready_completion": 5.0},
    "sigma_control": {"jump_ready_progress": 1.0, "jump_ready_completion": 5.0},
    "sigma_reset": {"jump_ready_progress": 1.0, "jump_ready_completion": 5.0},
    "launch_control": {
        "jump_ready_progress": 1.0,
        "jump_ready_completion": 5.0,
        "jump_launch_velocity": 1.0,
    },
    "launch_x10": {
        "jump_ready_progress": 1.0,
        "jump_ready_completion": 5.0,
        "jump_launch_velocity": 10.0,
    },
    "launch_x100": {
        "jump_ready_progress": 1.0,
        "jump_ready_completion": 5.0,
        "jump_launch_velocity": 100.0,
    },
    "delay_control": {
        "jump_ready_progress": 1.0,
        "jump_ready_completion": 5.0,
        "jump_launch_velocity": 1.0,
        "jump_launch_delay": 1.1,
    },
    "delay_low": {
        "jump_ready_progress": 1.0,
        "jump_ready_completion": 5.0,
        "jump_launch_velocity": 1.0,
        "jump_launch_delay": 0.1,
    },
    "exit_contact_velocity": {
        "jump_ready_progress": 1.0,
        "jump_ready_completion": 5.0,
        "jump_launch_velocity": 1.0,
        "jump_launch_delay": 1.1,
    },
    "exit_velocity": {
        "jump_ready_progress": 1.0,
        "jump_ready_completion": 5.0,
        "jump_launch_velocity": 1.0,
        "jump_launch_delay": 1.1,
    },
    "landing_control": {
        "jump_ready_progress": 1.0,
        "jump_ready_completion": 5.0,
        "jump_launch_velocity": 1.0,
        "jump_launch_delay": 1.1,
    },
    "landing_valid_launch": {
        "jump_ready_progress": 1.0,
        "jump_ready_completion": 5.0,
        "jump_launch_velocity": 1.0,
        "jump_launch_delay": 1.1,
    },
    "qualified_launch_control": {
        "jump_ready_progress": 1.0,
        "jump_ready_completion": 5.0,
        "jump_launch_velocity": 1.0,
        "jump_launch_delay": 1.1,
    },
    "qualified_launch_x10": {
        "jump_ready_progress": 1.0,
        "jump_ready_completion": 5.0,
        "jump_launch_velocity": 10.0,
        "jump_launch_delay": 1.1,
    },
    "rollout_control": {
        "jump_ready_progress": 1.0,
        "jump_ready_completion": 5.0,
        "jump_launch_velocity": 1.0,
        "jump_launch_delay": 1.1,
    },
    "rollout_long": {
        "jump_ready_progress": 1.0,
        "jump_ready_completion": 5.0,
        "jump_launch_velocity": 1.0,
        "jump_launch_delay": 1.1,
    },
    "concave_control": {
        "jump_ready_progress": 1.0,
        "jump_ready_completion": 5.0,
        "jump_launch_velocity": 1.0,
        "jump_launch_delay": 1.1,
    },
    "concave_launch": {
        "jump_ready_progress": 1.0,
        "jump_ready_completion": 5.0,
        "jump_launch_velocity": 1.0,
        "jump_launch_delay": 1.1,
    },
}
ROLLOUT_ENVS = {
    "rollout_control": 4096,
    "rollout_long": 256,
    "concave_control": 4096,
    "concave_launch": 4096,
}


def branch_launch_exit_mode(branch: str) -> str:
    _weights(branch)
    return {
        "exit_contact_velocity": "contact_and_velocity",
        "exit_velocity": "velocity",
        "landing_control": "contact_and_velocity",
        "landing_valid_launch": "contact_and_velocity",
        "qualified_launch_control": "contact_and_velocity",
        "qualified_launch_x10": "contact_and_velocity",
        "rollout_control": "contact_and_velocity",
        "rollout_long": "contact_and_velocity",
        "concave_control": "contact_and_velocity",
        "concave_launch": "contact_and_velocity",
    }.get(branch, "contact")


def branch_landing_qualification(branch: str) -> str:
    _weights(branch)
    return (
        "valid_launch"
        if branch
        in (
            "landing_valid_launch",
            "qualified_launch_control",
            "qualified_launch_x10",
            "rollout_control",
            "rollout_long",
            "concave_control",
            "concave_launch",
        )
        else "legacy"
    )


def branch_launch_score_form(branch: str) -> str:
    _weights(branch)  # Reject unknown branches before selecting runtime behavior.
    return {"linear": "linear", "concave_launch": "concave"}.get(branch, "quadratic")


def _weights(branch: str) -> dict:
    if branch not in WEIGHTS:
        raise ValueError(f"Unknown readiness branch: {branch!r}")
    return WEIGHTS[branch].copy()


def _require_equal(actual, expected, path: str):
    """Compare checkpoint trees exactly, independent of tensor placement."""
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor):
            raise RuntimeError(f"Expected tensor at {path}")
        if actual.dtype != expected.dtype or not torch.equal(
            actual.detach().cpu(), expected.detach().cpu()
        ):
            raise RuntimeError(f"Tensor mismatch at {path}")
    elif isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            actual_keys = set(actual) if isinstance(actual, dict) else set()
            raise RuntimeError(
                f"Dictionary keys differ at {path}: "
                f"missing={sorted(expected.keys() - actual_keys, key=str)}, "
                f"extra={sorted(actual_keys - expected.keys(), key=str)}"
            )
        for key in expected:
            _require_equal(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, (list, tuple)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            raise RuntimeError(f"Sequence differs at {path}")
        for index, value in enumerate(expected):
            _require_equal(actual[index], value, f"{path}[{index}]")
    elif actual != expected:
        raise RuntimeError(f"Value differs at {path}: {actual!r} != {expected!r}")


def build_branch_configs(parent_run: Path, branch: str):
    """Load independent saved configs; apply only experiment weight overrides."""
    weights = _weights(branch)
    env_cfg, train_cfg = load_original_cfgs_from_run("go2jump", parent_run)
    original_env = class_to_dict(env_cfg)
    expected_train = copy.deepcopy(class_to_dict(train_cfg))
    parent_weights = expected_train["critic"]["reward"]["weights"]
    if branch in ROLLOUT_ENVS and train_cfg.algorithm.rollout_size != 65536:
        raise ValueError("Rollout branches require parent rollout_size=65536")
    for name, value in WEIGHTS["control"].items():
        if name not in parent_weights or parent_weights[name] != value:
            raise ValueError(f"Parent readiness weight must be {name}={value}")
    if "jump_launch_velocity" in weights:
        if (
            "jump_launch_velocity" not in parent_weights
            or parent_weights["jump_launch_velocity"] != 1.0
        ):
            raise ValueError("Parent launch weight must be jump_launch_velocity=1.0")
    if "jump_launch_delay" in weights:
        if (
            "jump_launch_delay" not in parent_weights
            or parent_weights["jump_launch_delay"] != 1.1
        ):
            raise ValueError("Parent delay weight must be jump_launch_delay=1.1")
    expected_train["critic"]["reward"]["weights"].update(weights)
    for name, value in weights.items():
        setattr(train_cfg.critic.reward.weights, name, value)
    _require_equal(class_to_dict(env_cfg), original_env, "branch.env")
    _require_equal(class_to_dict(train_cfg), expected_train, "branch.train")
    return env_cfg, train_cfg


def apply_sigma_intervention(actor, optimizer, branch: str) -> dict:
    """One startup intervention; no hooks, sigma floor, or parameter replacement."""
    _weights(branch)
    sigma = actor.std
    if sigma.shape != (12,) or not sigma.requires_grad:
        raise ValueError("Expected twelve learnable actor.std parameters")
    before_actor = copy.deepcopy(actor.state_dict())
    before_optimizer = copy.deepcopy(optimizer.state_dict())
    sigma_ids = [
        parameter_id
        for group, saved_group in zip(
            optimizer.param_groups, before_optimizer["param_groups"], strict=True
        )
        for parameter, parameter_id in zip(
            group["params"], saved_group["params"], strict=True
        )
        if parameter is sigma
    ]
    if len(sigma_ids) != 1:
        raise ValueError("actor.std must occur exactly once in the optimizer")
    sigma_id = sigma_ids[0]
    had_state = sigma in optimizer.state
    previous_state = before_optimizer["state"].get(sigma_id, {})
    reset = branch == "sigma_reset"
    expected_actor = copy.deepcopy(before_actor)
    expected_optimizer = copy.deepcopy(before_optimizer)
    if reset:
        with torch.no_grad():
            sigma.fill_(0.05)
        # PPO2 has one actor optimizer; preserve every other parameter's history.
        optimizer.state.pop(sigma, None)
        expected_actor["std"].fill_(0.05)
        expected_optimizer["state"].pop(sigma_id, None)
    _require_equal(actor.state_dict(), expected_actor, "sigma_intervention.actor")
    _require_equal(
        optimizer.state_dict(), expected_optimizer, "sigma_intervention.optimizer"
    )
    if actor.std is not sigma or not sigma.requires_grad:
        raise RuntimeError("Sigma intervention changed parameter identity/learnability")
    return {
        "applied": reset,
        "sigma_before": before_actor["std"].cpu().tolist(),
        "sigma_after": sigma.detach().cpu().tolist(),
        "optimizer_parameter_id": sigma_id,
        "optimizer_state_present_before": had_state,
        "optimizer_state_present_after": sigma in optimizer.state,
        "cleared_state_keys": sorted(previous_state) if reset else [],
        "cleared_state_step": (
            float(previous_state["step"])
            if reset and "step" in previous_state
            else None
        ),
        "cleared_state_entries": int(reset and had_state),
        "parameter_identity_preserved": True,
        "sigma_learnable": sigma.requires_grad,
        "mean_actor_unchanged": True,
        "other_optimizer_states_unchanged": True,
    }


def _rewrite_weights(config_path: Path, weights: dict):
    source = config_path.read_text()
    tree = ast.parse(source, filename=str(config_path))
    scope = ("Go2JumpRunnerCfg", "critic", "reward", "weights")
    nodes = tree.body
    for name in scope:
        matches = [
            node
            for node in nodes
            if isinstance(node, ast.ClassDef) and node.name == name
        ]
        if len(matches) != 1:
            raise ValueError(f"Missing/ambiguous class {name} in {config_path}")
        nodes = matches[0].body
    replacements = []
    for name, value in weights.items():
        matches = [
            node
            for node in nodes
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == name
        ]
        if len(matches) != 1:
            raise ValueError(f"Missing/ambiguous assignment {'.'.join(scope)}.{name}")
        node = matches[0]
        if node.lineno != node.end_lineno:
            raise ValueError(f"Expected single-line weight assignment: {name}")
        if not isinstance(node.value, ast.Constant) or not isinstance(
            node.value.value, (int, float)
        ):
            raise ValueError(f"Expected literal reward weight: {name}")
        replacements.append((node.value, repr(value)))
    # AST columns are UTF-8 byte offsets; replace values, retaining comments/style.
    lines = source.encode().splitlines(keepends=True)
    for node, value in sorted(
        replacements, key=lambda item: item[0].lineno, reverse=True
    ):
        line = lines[node.lineno - 1]
        lines[node.lineno - 1] = (
            line[: node.col_offset] + value.encode() + line[node.end_col_offset :]
        )
    config_path.write_bytes(b"".join(lines))


def save_branch_snapshot(log_dir: Path, parent_run: Path, branch: str):
    """Carry the parent's source forward and prove the new snapshot reloads."""
    log_dir, parent_run = Path(log_dir).resolve(), Path(parent_run).resolve()
    if log_dir == parent_run or parent_run in log_dir.parents:
        raise ValueError("Branch snapshot must not be written inside the parent run")
    source = original_cfg_source_dir(parent_run)
    paths = saved_task_config_paths("go2jump", source)
    relative_config = Path("go2/go2jump_config.py")
    if source / relative_config not in paths:
        raise ValueError("Saved go2jump manifest does not select go2jump_config.py")
    expected_env, expected_train = build_branch_configs(parent_run, branch)
    save_original_cfg_to_logs(str(log_dir), str(source))
    target = log_dir / "files/original_cfg/gym/envs" / relative_config
    _rewrite_weights(target, _weights(branch))
    saved_env, saved_train = load_original_cfgs_from_run("go2jump", log_dir)
    _require_equal(
        class_to_dict(saved_env), class_to_dict(expected_env), "snapshot.env"
    )
    _require_equal(
        class_to_dict(saved_train), class_to_dict(expected_train), "snapshot.train"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_hashes(directory: Path) -> dict:
    return {
        str(path.relative_to(directory)): _sha256(path)
        for path in sorted(directory.rglob("*.py"))
    }


def _runtime_expectations(env_cfg, train_cfg, args):
    """Mirror only the approved runtime overrides and derived frequency fields."""
    env_cfg, train_cfg = copy.deepcopy(env_cfg), copy.deepcopy(train_cfg)
    env_cfg.env.num_envs = args.num_envs
    env_cfg.seed = train_cfg.seed = 17
    runner = train_cfg.runner
    runner.max_iterations = args.updates
    runner.save_interval = 100
    runner.run_name = args.run_name
    runner.resume = True
    runner.load_run = args.load_run
    runner.checkpoint = 600
    runner.device = args.device
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    # LeggedRobot derives this field even when pushes are disabled.
    env_cfg.push_interval = math.ceil(
        env_cfg.push_robots.interval_s / env_cfg.control.ctrl_dt
    )
    return class_to_dict(env_cfg), class_to_dict(train_cfg)


def rollout_geometry(runner, additional_updates: int) -> dict:
    """Record actual collection geometry, including small prepare-only worlds."""
    count = runner.env.num_envs
    steps = runner.num_steps_per_env
    expected_steps = max(1, runner.alg_cfg["rollout_size"] // count)
    _require_equal(steps, expected_steps, "rollout.policy_steps_per_env")
    transitions = count * steps
    return {
        "num_envs": count,
        "policy_steps_per_env": steps,
        "control_dt_s": runner.env.dt,
        "horizon_s": steps * runner.env.dt,
        "rollout_size": runner.alg_cfg["rollout_size"],
        "transitions_per_update": transitions,
        "additional_updates": additional_updates,
        "total_transitions": transitions * additional_updates,
        "batch_size": runner.alg_cfg["batch_size"],
        "max_gradient_steps": runner.alg_cfg["max_gradient_steps"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", required=True, choices=tuple(WEIGHTS))
    parser.add_argument("--parent-run", type=Path, default=Path(DEFAULT_PARENT))
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_envs", "--num-envs", type=int, default=None)
    parser.add_argument("--run_name", "--run-name", default=None)
    parser.add_argument("--prepare-only", action="store_true")
    options = parser.parse_args(argv)
    branch = options.branch
    if options.updates is None:
        options.updates = 300 if branch in ROLLOUT_ENVS else 100
    if options.num_envs is None:
        options.num_envs = ROLLOUT_ENVS.get(branch, 4096)
    if options.updates <= 0 or options.num_envs <= 0:
        parser.error("--updates and --num_envs must be positive")
    if branch in ROLLOUT_ENVS:
        if options.updates != 300:
            parser.error("Rollout branches require exactly 300 additional updates")
        if not options.prepare_only and options.num_envs != ROLLOUT_ENVS[branch]:
            parser.error(f"{branch} requires --num_envs={ROLLOUT_ENVS[branch]}")
    parent_run = options.parent_run
    if not parent_run.is_absolute():
        parent_run = (
            ROOT / "logs/go2jump" / parent_run
            if len(parent_run.parts) == 1
            else ROOT / parent_run
        )
    parent_run = parent_run.resolve()
    if parent_run.parent != (ROOT / "logs/go2jump").resolve():
        raise ValueError(
            "Parent must be a run directly under GYM_ROOT_DIR/logs/go2jump"
        )
    checkpoint = parent_run / "model_600.pt"
    parent_sha = _sha256(checkpoint)
    if parent_sha != PARENT_SHA256:
        raise ValueError(f"Parent checkpoint SHA256 mismatch: {parent_sha}")
    env_cfg, train_cfg = build_branch_configs(parent_run, branch)
    if train_cfg.runner.experiment_name != "go2jump":
        raise ValueError("Parent experiment must be go2jump")
    label_updates = options.updates if branch in ROLLOUT_ENVS else 100
    run_name = options.run_name or f"jump-finetune{label_updates}-{branch}-20261129-a"
    if not run_name or Path(run_name).name != run_name:
        raise ValueError("Run name must be a nonempty directory label")
    # A label is a study identity, not permission to resume an earlier branch.
    if any(parent_run.parent.glob(f"*_{run_name}")):
        raise FileExistsError(f"Run label already exists: {run_name}")
    args = train.get_train_args(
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
            str(options.updates),
            "--save_interval",
            "100",
            "--resume",
            "--load_run",
            parent_run.name,
            "--checkpoint",
            "600",
            "--headless",
            "--disable_wandb",
            "--run_name",
            run_name,
        ]
    )
    args.updates = options.updates
    # Injected configs cannot use original_cfg=True. Carry the snapshot explicitly.
    args.original_cfg = False
    expected_env, expected_train = _runtime_expectations(env_cfg, train_cfg, args)
    parent_source_hashes = _source_hashes(original_cfg_source_dir(parent_run))
    train_cfg, runner = train.setup(args, env_cfg, train_cfg)
    try:
        # Experiment-local runtime selection, deliberately absent from saved cfgs.
        runner.env.set_launch_score_form(branch_launch_score_form(branch))
        runner.env.set_launch_exit_mode(branch_launch_exit_mode(branch))
        runner.env.set_landing_qualification(branch_landing_qualification(branch))
        landing_qualification = runner.env.landing_qualification
        _require_equal(
            landing_qualification,
            branch_landing_qualification(branch),
            "landing_qualification",
        )
        launch_exit_mode = runner.env.launch_exit_mode
        _require_equal(
            launch_exit_mode, branch_launch_exit_mode(branch), "launch_exit_mode"
        )
        launch_score_form = runner.env.launch_score_form
        _require_equal(
            launch_score_form, branch_launch_score_form(branch), "launch_score_form"
        )
        _require_equal(class_to_dict(runner.env.cfg), expected_env, "active.env")
        active_train = class_to_dict(train_cfg)
        # setup creates only these logging/replay runtime fields in addition.
        active_train.pop("log_dir")
        active_train["runner"].pop("replay")
        expected_train.pop("log_dir", None)
        expected_train["runner"].pop("replay", None)
        _require_equal(active_train, expected_train, "active.train")
        _require_equal(runner.actor_cfg, expected_train["actor"], "runner.actor")
        _require_equal(runner.alg_cfg, expected_train["algorithm"], "runner.algorithm")
        _require_equal(runner.critic_cfg, expected_train["critic"], "runner.critic")
        _require_equal(runner.env.num_envs, options.num_envs, "runtime.num_envs")
        _require_equal(
            runner.env.dt, runner.env.cfg.control.ctrl_dt, "runtime.control_dt"
        )
        geometry = rollout_geometry(runner, options.updates)
        if branch in ROLLOUT_ENVS:
            _require_equal(
                geometry["transitions_per_update"], 65536, "rollout.transitions"
            )
        if runner.it != 600 or runner.num_learning_iterations != options.updates:
            raise RuntimeError(
                "Runner must start at 600 with an ADDITIONAL update budget"
            )
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["iter"] != 600:
            raise RuntimeError("Parent checkpoint iteration is not 600")
        states = {
            "actor_state_dict": runner.alg.actor.state_dict(),
            "critic_state_dict": runner.alg.critic.state_dict(),
            "optimizer_state_dict": runner.alg.optimizer.state_dict(),
            "critic_optimizer_state_dict": runner.alg.critic_optimizer.state_dict(),
        }
        for key, state in states.items():
            _require_equal(state, saved[key], key)
        sigma_intervention = None
        if branch in ("sigma_control", "sigma_reset"):
            sigma_intervention = apply_sigma_intervention(
                runner.alg.actor, runner.alg.optimizer, branch
            )
            _require_equal(
                runner.alg.critic.state_dict(), saved["critic_state_dict"], "critic"
            )
            _require_equal(
                runner.alg.critic_optimizer.state_dict(),
                saved["critic_optimizer_state_dict"],
                "critic_optimizer",
            )
            sigma_intervention["critic_unchanged"] = True
            sigma_intervention["critic_optimizer_unchanged"] = True
        if len(runner.alg.optimizer.param_groups) != 1:
            raise RuntimeError("Expected exactly one actor optimizer parameter group")
        restored_lr = runner.alg.optimizer.param_groups[0]["lr"]
        previous_lr = runner.alg.learning_rate
        # Generic load restores optimizer LR, not PPO2's adaptive scheduler scalar.
        # Align both branches here so the first resumed update uses the saved LR.
        runner.alg.learning_rate = restored_lr
        log_dir = Path(train_cfg.log_dir)
        save_branch_snapshot(log_dir, parent_run, branch)
        metadata = {
            "branch": branch,
            "launch_score_form": launch_score_form,
            "launch_exit_mode": launch_exit_mode,
            "landing_qualification": landing_qualification,
            "parent_run": str(parent_run),
            "parent_checkpoint": str(checkpoint),
            "parent_sha256": parent_sha,
            "parent_source_hashes": parent_source_hashes,
            "active_source_hashes": {
                folder: _source_hashes(ROOT / folder)
                for folder in ("gym", "learning", "scripts")
            },
            "launcher_sha256": _sha256(Path(__file__)),
            "snapshot_source_hashes": _source_hashes(original_cfg_source_dir(log_dir)),
            "command": shlex.join([sys.executable, *sys.argv]),
            "arguments": vars(options) | {"parent_run": str(parent_run)},
            "env_cfg": class_to_dict(runner.env.cfg),
            "train_cfg": class_to_dict(train_cfg),
            "active_reward_config": runner.critic_cfg["reward"],
            "starting_iteration": runner.it,
            "additional_updates": options.updates,
            "rollout_geometry": geometry,
            "final_iteration": 600 + options.updates,
            "prepare_only": options.prepare_only,
            "validated_restoration": {key: True for key in states},
            "sigma_intervention": sigma_intervention,
            "learning_rate_alignment": {
                "previous_scalar": previous_lr,
                "restored_actor_optimizer_lr": restored_lr,
                "aligned_scalar": runner.alg.learning_rate,
                "critic_optimizer_lrs": [
                    group["lr"] for group in runner.alg.critic_optimizer.param_groups
                ],
            },
        }
        (log_dir / "branch_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
        print(f"RUN_DIR={log_dir}", flush=True)
        print(f"LAUNCH_SCORE_FORM={launch_score_form}", flush=True)
        print(f"LAUNCH_EXIT_MODE={launch_exit_mode}", flush=True)
        print(f"LANDING_QUALIFICATION={landing_qualification}", flush=True)
        print(
            f"VERIFIED_WEIGHTS={json.dumps(_weights(branch), sort_keys=True)}",
            flush=True,
        )
        if not options.prepare_only:
            train.train(train_cfg, runner)
    finally:
        runner.env._backend.close()


if __name__ == "__main__":
    main()
