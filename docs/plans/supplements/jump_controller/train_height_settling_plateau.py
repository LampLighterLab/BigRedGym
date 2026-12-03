"""V35: bounded height-gated settling continuation, one 1000-update block.

The pinned V34 fresh height-stability checkpoint at iteration 1000 newly
authorizes one 1000-update block per invocation, starting at 1000..9000. Every
block must recompute an ALL-reward non-plateau from actual vitals; the hard
final limit is 10000 and a non-flat 10000 block is still ineligible to extend.
CPU/two-world preparation restores and audits only, never learns.
"""

import argparse
import copy
import json
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import torch  # noqa: E402

from docs.plans.supplements.jump_controller import (  # noqa: E402
    train_fresh_settling as fresh,
)
from docs.plans.supplements.jump_controller.finetune_readiness import (  # noqa: E402
    _require_equal,
    _sha256,
    _source_hashes,
    rollout_geometry,
)
from docs.plans.supplements.jump_controller.train_all_reward_plateau import (  # noqa: E402
    CONTRACT as ALL_REWARD_CONTRACT,
    all_reward_plateau_decision,
    expected_reward_keys,
)
from docs.plans.supplements.jump_controller.train_launch_followup import (  # noqa: E402
    audit_continuation,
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
UPDATES = 1000
PARENT_RUN = "Dec03_00-26-47_jump-v34-fresh-height-stability-20261203-a"
PARENT_SHA256 = "1772e2981639bfba026cf186c6fe340d49b1bebd5d5122e3eb75497c3f225850"
STUDY_KIND = "settling_all_reward_plateau"
STUDY_IDENTIFIER = "v35_height_settling_all_reward_plateau"
SELECTORS = fresh.SELECTORS.copy()
CHECKPOINTS = tuple(range(UPDATES, 10000, UPDATES))
MAX_FINAL_ITERATION = 10000
MAX_EXTRA_UPDATES = MAX_FINAL_ITERATION - UPDATES
HEIGHT_GATE = {
    "standing_height": 0.319,
    "stable_height_tolerance": 0.04,
}
TRIGGER_GATE = {
    "auto_trigger_delay": 0.3,
    "auto_wait_range": [0.0, 1.0],
}
RESTORED_STATES = (
    "actor_state_dict",
    "critic_state_dict",
    "optimizer_state_dict",
    "critic_optimizer_state_dict",
)
CONTRACT = {
    **ALL_REWARD_CONTRACT,
    "study_identifier": STUDY_IDENTIFIER,
    "initial_checkpoint": UPDATES,
    "initial_parent_run": PARENT_RUN,
    "initial_parent_sha256": PARENT_SHA256,
    "maximum_final_iteration": MAX_FINAL_ITERATION,
    "maximum_extra_updates": MAX_EXTRA_UPDATES,
    "required_height_fields": HEIGHT_GATE,
    "required_trigger_gate": TRIGGER_GATE,
}


def audit_gate_fields(config, *, label="jump"):
    """Require the new height/trigger fields; absence is never a fallback."""
    fields = class_to_dict(config)
    for name, value in {**HEIGHT_GATE, **TRIGGER_GATE}.items():
        if name not in fields:
            raise RuntimeError(f"Missing required field {label}.{name}")
        _require_equal(fields[name], value, f"{label}.{name}")
    return {
        "standing_height": fields["standing_height"],
        "stable_height_tolerance": fields["stable_height_tolerance"],
    }


def audit_height_gate(env):
    _require_equal(env.jump.goal_height_range, [0.45, 0.65], "goal_height_range")
    return audit_gate_fields(env.jump)


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--parent-run", required=True)
    parser.add_argument("--checkpoint", type=int, choices=CHECKPOINTS, required=True)
    parser.add_argument("--parent-sha256", required=True)
    parser.add_argument("--run_name", "--run-name", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_envs", "--num-envs", type=int, default=2048)
    parser.add_argument("--prepare-only", action="store_true")
    options = parser.parse_args(argv)
    options.max_iterations = UPDATES
    for name in (options.parent_run, options.run_name):
        if not name.strip() or name in (".", "..") or Path(name).name != name:
            parser.error("parent/run names must be nonempty directory labels")
    if len(options.parent_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in options.parent_sha256
    ):
        parser.error("--parent-sha256 requires a lowercase SHA256 digest")
    _require_equal(
        options.checkpoint + UPDATES <= MAX_FINAL_ITERATION, True, "hard_cap"
    )
    device = torch.device(options.device)
    if options.prepare_only:
        if device.type != "cpu" or options.num_envs != 2:
            parser.error("preparation requires --device cpu --num_envs 2")
    elif device.type != "cuda" or options.num_envs != 2048:
        parser.error("training requires CUDA/2048 worlds")
    if any(
        path.name.endswith(f"_{options.run_name}")
        for path in (ROOT / "logs/go2jump").glob("*")
    ):
        raise FileExistsError(f"Run label already exists: {options.run_name}")
    return options


def raw_configs(parent):
    env, cfg = load_original_cfgs_from_run("go2jump", parent)
    fresh.audit_profile(env, cfg)
    audit_height_gate(env)
    return env, cfg


def build_configs(options, parent):
    """Reload immutable raw configs, overriding only authorized runtime fields."""
    env, cfg = raw_configs(parent)
    _require_equal(options.max_iterations, UPDATES, "fixed_budget")
    env.seed = cfg.seed = 17
    env.env.num_envs = options.num_envs
    for name, value in {
        "resume": True,
        "load_run": parent.name,
        "checkpoint": options.checkpoint,
        "resume_path": None,
        "device": options.device,
        "max_iterations": UPDATES,
        "save_interval": 100,
        "run_name": options.run_name,
    }.items():
        setattr(cfg.runner, name, value)
    return env, cfg


def make_setup_args(options, parent):
    args = fresh.make_setup_args(options)
    args.resume = True
    args.load_run = parent.name
    args.checkpoint = options.checkpoint
    # Injected configs cannot be combined with original_cfg=True.
    args.original_cfg = False
    return args


def normalized_train(config):
    """Only setup's known log/replay additions may differ; unknown keys fail."""
    config = copy.deepcopy(config)
    config.pop("log_dir", None)
    config["runner"].pop("replay", None)
    return config


def audit_runtime(runner, cfg, expected_env, expected_train):
    fresh.audit_profile(runner.env.cfg, cfg)
    audit_height_gate(runner.env.cfg)
    _require_equal(class_to_dict(runner.env.cfg), expected_env, "active.env")
    expected = normalized_train(expected_train)
    _require_equal(normalized_train(class_to_dict(cfg)), expected, "active.train")
    for name, actual in (
        ("actor", runner.actor_cfg),
        ("critic", runner.critic_cfg),
        ("algorithm", runner.alg_cfg),
    ):
        _require_equal(actual, expected[name], f"runner.{name}")
    runner_config = copy.deepcopy(runner.cfg)
    runner_config.pop("replay", None)
    _require_equal(runner_config, expected["runner"], "runner.config")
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
    for name, actual, value in (
        ("num_envs", runner.env.num_envs, expected_env["env"]["num_envs"]),
        ("control_dt", runner.env.dt, 0.01),
        ("ctrl_dt", runner.env.cfg.control.ctrl_dt, 0.01),
        ("sim_dt", runner.env.cfg.sim_dt, 0.005),
        ("decimation", runner.env.cfg.control.decimation, 2),
        ("gamma", runner.alg_cfg["gamma"], 0.995),
        ("lam", runner.alg_cfg["lam"], 0.975),
        ("timesteps", runner.tot_timesteps, 0),
    ):
        _require_equal(actual, value, f"runtime.{name}")


def audit_runner(runner, cfg, expected_env, expected_train, saved, checkpoint):
    # Existing audit checks all four complete trees, dimensions and saved iter,
    # then aligns only PPO2's separate actor adaptive-LR scalar.
    audit = audit_continuation(
        runner, cfg, expected_env, expected_train, saved, starting_iteration=checkpoint
    )
    audit_runtime(runner, cfg, expected_env, expected_train)
    sigma = runner.alg.actor.std
    if sigma.shape != (12,) or not sigma.requires_grad:
        raise RuntimeError("Expected twelve learnable restored actor.std parameters")
    rollout_geometry(runner, UPDATES)
    return audit


def save_snapshot(log_dir, parent):
    if (
        log_dir.resolve() == parent.resolve()
        or parent.resolve() in log_dir.resolve().parents
    ):
        raise ValueError("Snapshot must not be written inside the parent run")
    expected = tuple(class_to_dict(cfg) for cfg in raw_configs(parent))
    save_original_cfg_to_logs(str(log_dir), str(original_cfg_source_dir(parent)))
    actual = tuple(class_to_dict(cfg) for cfg in raw_configs(log_dir))
    _require_equal(actual, expected, "snapshot.raw_configs")
    _require_equal(
        _source_hashes(original_cfg_source_dir(log_dir)),
        _source_hashes(original_cfg_source_dir(parent)),
        "snapshot.source",
    )


def completed_decision(parent, final_iteration):
    """Recompute the rule from actual vitals; cached permits are never read."""
    if final_iteration not in CHECKPOINTS[1:] + (MAX_FINAL_ITERATION,):
        raise ValueError("Only completed V35 stages may receive decisions")
    metadata = json.loads((parent / "branch_metadata.json").read_text())
    _require_equal(
        metadata["final_iteration"], final_iteration, "decision.final_iteration"
    )
    _require_equal(
        metadata["final_iteration"] - metadata["starting_iteration"],
        UPDATES,
        "decision.block_updates",
    )
    _require_equal(
        metadata["additional_updates"], UPDATES, "decision.additional_updates"
    )
    _require_equal(
        metadata["study_identifier"], STUDY_IDENTIFIER, "decision.study_identifier"
    )
    _require_equal(metadata["plateau_contract"], CONTRACT, "decision.plateau_contract")
    _require_equal(metadata["prepare_only"], False, "decision.prepare_only")
    rows = [
        json.loads(line) for line in (parent / "vitals.jsonl").read_text().splitlines()
    ]
    decision = all_reward_plateau_decision(rows)
    _require_equal(
        set(decision["terms"]), expected_reward_keys(metadata), "vitals.reward_keys"
    )
    decision["budget_exhausted"] = final_iteration == MAX_FINAL_ITERATION
    if decision["budget_exhausted"]:
        decision["eligible_extra_updates"] = 0
    return decision


def _validate_actual_settings(path, metadata, iteration):
    device = metadata["train_cfg"]["runner"]["device"]
    _require_equal(torch.device(device).type, "cuda", "parent.device")
    options = SimpleNamespace(
        device=device,
        num_envs=2048,
        max_iterations=UPDATES,
        checkpoint=iteration - UPDATES,
        run_name=metadata["arguments"]["run_name"],
    )
    if iteration == UPDATES:
        env, cfg = fresh.build_configs(options)
        for name, value in {
            "checkpoint_loaded": False,
            "optimizer_restored": False,
            "fresh_optimizer_states_empty": True,
            "starting_timesteps": 0,
            "fresh_initial_sigma": [1.0] * 12,
        }.items():
            _require_equal(metadata[name], value, f"parent.fresh.{name}")
        for name in (
            "validated_restoration",
            "learning_rate_alignment",
            "parent_run",
            "parent_plateau_decision",
        ):
            if name in metadata:
                raise RuntimeError(f"Fresh parent must not claim {name}")
    else:
        env, cfg = build_configs(options, path)
        cfg.runner.load_run = Path(metadata["parent_run"]).name
        for name, value in {
            "checkpoint_loaded": True,
            "optimizer_restored": True,
            "starting_timesteps": 0,
            "validated_restoration": dict.fromkeys(RESTORED_STATES, True),
        }.items():
            _require_equal(metadata[name], value, f"parent.{name}")
        alignment = metadata["learning_rate_alignment"]
        _require_equal(
            alignment["aligned_scalar"],
            alignment["restored_actor_optimizer_lr"],
            "parent.learning_rate_alignment",
        )
        for name in ("fresh_optimizer_states_empty", "fresh_initial_sigma"):
            if name in metadata:
                raise RuntimeError(f"Continuation must not claim {name}")
    expected_env, expected_train = fresh.runtime_expectations(env, cfg)
    audit_gate_fields(expected_env["jump"], label="parent.env.jump")
    _require_equal(metadata["env_cfg"], expected_env, "parent.active.env")
    _require_equal(
        normalized_train(metadata["train_cfg"]),
        normalized_train(expected_train),
        "parent.active.train",
    )
    _require_equal(
        metadata["active_reward_config"],
        expected_train["critic"]["reward"],
        "parent.active.reward",
    )
    _require_equal(
        metadata["snapshot_source_hashes"],
        _source_hashes(original_cfg_source_dir(path)),
        "parent.snapshot_source_hashes",
    )
    _require_equal(
        metadata["active_source_hashes"],
        {
            folder: _source_hashes(ROOT / folder)
            for folder in ("gym", "learning", "scripts")
        },
        "parent.active_source_hashes",
    )
    launcher = Path(fresh.__file__) if iteration == UPDATES else Path(__file__)
    _require_equal(
        metadata["launcher_sha256"], _sha256(launcher), "parent.launcher_sha256"
    )
    geometry_runner = SimpleNamespace(
        env=SimpleNamespace(num_envs=2048, dt=0.01),
        num_steps_per_env=32,
        alg_cfg=expected_train["algorithm"],
    )
    _require_equal(
        metadata["rollout_geometry"],
        rollout_geometry(geometry_runner, UPDATES),
        "parent.rollout_geometry",
    )


def validate_parent(options, parent):
    """Audit actual recursive lineage and raw logs, never a cached permit file."""
    if options.checkpoint not in CHECKPOINTS:
        raise ValueError("Only starting checkpoints 1000..9000 are approved")
    pinned = ROOT / "logs/go2jump" / PARENT_RUN
    fresh.audit_current_snapshot(pinned)
    pinned_raw = tuple(class_to_dict(cfg) for cfg in raw_configs(pinned))

    def validate(path, iteration, digest):
        _require_equal(path.parent, ROOT / "logs/go2jump", "parent.lineage.directory")
        if path.is_symlink():
            raise RuntimeError("Parent run must not be a symlink")
        if iteration == UPDATES:
            _require_equal(path, pinned, "parent.pinned_run")
            _require_equal(digest, PARENT_SHA256, "parent.pinned_sha256")
        _require_equal(_sha256(path / f"model_{iteration}.pt"), digest, "parent.sha256")
        metadata = json.loads((path / "branch_metadata.json").read_text())
        common = {
            **SELECTORS,
            "branch": "concave_launch",
            "prepare_only": False,
            "sigma_intervention": None,
            "additional_updates": UPDATES,
            "starting_iteration": iteration - UPDATES,
            "final_iteration": iteration,
        }
        if iteration == UPDATES:
            common["study_kind"] = fresh.STUDY_KIND
        else:
            common.update(
                {
                    "study_kind": STUDY_KIND,
                    "study_identifier": STUDY_IDENTIFIER,
                    "plateau_contract": CONTRACT,
                    "checkpoint_loaded": True,
                    "optimizer_restored": True,
                }
            )
        for name, value in common.items():
            _require_equal(metadata[name], value, f"parent.{name}")
        _require_equal(
            tuple(class_to_dict(cfg) for cfg in raw_configs(path)),
            pinned_raw,
            "parent.chain.raw_configs",
        )
        _validate_actual_settings(path, metadata, iteration)
        if iteration == UPDATES:
            return metadata, None
        previous = Path(metadata["parent_run"])
        _require_equal(
            Path(metadata["parent_checkpoint"]),
            previous / f"model_{iteration - UPDATES}.pt",
            "parent.chain.checkpoint",
        )
        _require_equal(
            metadata["parent_metadata_sha256"],
            _sha256(previous / "branch_metadata.json"),
            "parent.chain.metadata_sha256",
        )
        _require_equal(
            metadata["parent_source_hashes"],
            _source_hashes(original_cfg_source_dir(previous)),
            "parent.chain.source_hashes",
        )
        prior, prior_decision = validate(
            previous, iteration - UPDATES, metadata["parent_sha256"]
        )
        _require_equal(
            metadata["parent_study_kind"], prior["study_kind"], "parent.chain.kind"
        )
        _require_equal(
            metadata["parent_plateau_decision"],
            prior_decision,
            "parent.chain.plateau_decision",
        )
        # Recompute from actual logs; a cached permit never authorizes learning.
        decision = completed_decision(path, iteration)
        if not decision["continue"] or decision["eligible_extra_updates"] != UPDATES:
            raise RuntimeError("All-reward plateau forbids another 1000 updates")
        return metadata, decision

    return validate(parent, options.checkpoint, options.parent_sha256)


def main(argv=None):
    options = parse_options(argv)
    parent = ROOT / "logs/go2jump" / options.parent_run
    checkpoint = parent / f"model_{options.checkpoint}.pt"
    parent_metadata, parent_decision = validate_parent(options, parent)
    source_hashes = _source_hashes(original_cfg_source_dir(parent))
    metadata_hash = _sha256(parent / "branch_metadata.json")
    env, cfg = build_configs(options, parent)
    expected_env, expected_train = fresh.runtime_expectations(env, cfg)
    args = make_setup_args(options, parent)
    _require_equal(args.resume, True, "args.resume")
    _require_equal(args.original_cfg, False, "args.original_cfg")
    cfg, runner = train.setup(args, env, cfg)
    try:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        audit = audit_runner(
            runner, cfg, expected_env, expected_train, saved, options.checkpoint
        )
        log_dir = Path(cfg.log_dir)
        save_snapshot(log_dir, parent)
        for actual, expected, label in (
            (_sha256(checkpoint), options.parent_sha256, "sha256"),
            (_sha256(parent / "branch_metadata.json"), metadata_hash, "metadata"),
            (_source_hashes(original_cfg_source_dir(parent)), source_hashes, "source"),
        ):
            _require_equal(actual, expected, f"parent.unchanged.{label}")
        metadata = {
            "study_kind": STUDY_KIND,
            "study_identifier": STUDY_IDENTIFIER,
            "branch": "concave_launch",
            **SELECTORS,
            **audit,
            "parent_run": str(parent),
            "parent_checkpoint": str(checkpoint),
            "parent_sha256": options.parent_sha256,
            "parent_metadata_sha256": metadata_hash,
            "parent_source_hashes": source_hashes,
            "parent_study_kind": parent_metadata["study_kind"],
            "parent_plateau_decision": parent_decision,
            "plateau_contract": CONTRACT,
            "height_gate": audit_gate_fields(runner.env.cfg.jump),
            "starting_iteration": runner.it,
            "starting_timesteps": runner.tot_timesteps,
            "additional_updates": UPDATES,
            "final_iteration": runner.it + UPDATES,
            "prepare_only": options.prepare_only,
            "checkpoint_loaded": True,
            "optimizer_restored": True,
            "sigma_intervention": None,
            "simulator_rng": (
                "fresh worlds/counters and RNG seed 17; not trajectory resume"
            ),
            "env_cfg": class_to_dict(runner.env.cfg),
            "train_cfg": class_to_dict(cfg),
            "active_reward_config": runner.critic_cfg["reward"],
            "rollout_geometry": rollout_geometry(runner, UPDATES),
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
            decision = completed_decision(log_dir, options.checkpoint + UPDATES)
            (log_dir / "all_reward_plateau_decision.json").write_text(
                json.dumps(decision, indent=2, allow_nan=False) + "\n"
            )
    finally:
        runner.env._backend.close()


if __name__ == "__main__":
    main()
