"""V26: bounded best-progress continuation, 1000→2000→3000→4000.

Each invocation adds exactly 1000 updates. Only the pinned V25 fresh artifact
is newly authorized without a plateau gate. Later stages require >5% growth
over the final two 200-row windows; orchestration belongs to the caller.
CPU/small-world --prepare-only restores and audits, but never learns.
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

from docs.plans.supplements.jump_controller import train_fresh_progress as v25  # noqa: E402
from docs.plans.supplements.jump_controller import train_plateau_continuation as plateau  # noqa: E402
from gym.utils.helpers import class_to_dict  # noqa: E402


followup = v25.followup
ROOT = followup.ROOT
PARENT_RUN = "Dec01_21-19-32_jump-v25-fresh-progress-20261201-a"
PARENT_SHA256 = "11321b481d0b009d55de67c23fb07b3b7ffef07ed504938170ed8d3fe27c9e78"
UPDATES = 1000
STUDY_KIND = "launch_progress_best"
STUDY_IDENTIFIER = "v26_bounded_fresh_progress_continuation"
SELECTORS = v25.SELECTORS.copy()
METRIC = plateau.METRIC
plateau_decision = plateau.plateau_decision
CONTRACT = {
    **plateau.CONTRACT,
    "initial_checkpoint": 1000,
    "maximum_final_iteration": 4000,
    "maximum_extra_updates": 3000,
    "study_identifier": STUDY_IDENTIFIER,
    "initial_parent_run": PARENT_RUN,
    "initial_parent_sha256": PARENT_SHA256,
    "launch_reward_accounting": "best_progress",
}
RESTORED_STATES = (
    "actor_state_dict",
    "critic_state_dict",
    "optimizer_state_dict",
    "critic_optimizer_state_dict",
)


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-run", required=True)
    parser.add_argument(
        "--checkpoint", type=int, choices=(1000, 2000, 3000), required=True
    )
    parser.add_argument("--parent-sha256", required=True)
    parser.add_argument("--run_name", "--run-name", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_envs", "--num-envs", type=int, default=4096)
    parser.add_argument("--prepare-only", action="store_true")
    options = parser.parse_args(argv)
    options.branch = "continue_x10"
    options.max_iterations = UPDATES
    for name in (options.parent_run, options.run_name):
        if not name or name in (".", "..") or Path(name).name != name:
            parser.error("parent/run names must be nonempty directory labels")
    if len(options.parent_sha256) != 64 or any(
        c not in "0123456789abcdef" for c in options.parent_sha256
    ):
        parser.error("--parent-sha256 requires a lowercase SHA256 digest")
    device = torch.device(options.device)
    if device.type not in ("cpu", "cuda") or options.num_envs <= 0:
        parser.error("requires cpu/cuda and positive num_envs")
    if not options.prepare_only and (device.type != "cuda" or options.num_envs != 4096):
        parser.error("training requires CUDA/4096 worlds; use --prepare-only otherwise")
    if any(
        path.name.endswith(f"_{options.run_name}")
        for path in (ROOT / "logs/go2jump").glob("*")
    ):
        raise FileExistsError(f"Run label already exists: {options.run_name}")
    return options


def build_configs(options, parent):
    env, cfg = followup.build_configs(options, parent)
    cfg.runner.checkpoint = options.checkpoint
    return env, cfg


def make_setup_args(options, parent):
    args = followup.make_setup_args(options, parent)
    args.checkpoint = options.checkpoint
    return args


def read_decision(parent):
    return plateau.read_decision(parent)


def completed_decision(parent, final_iteration):
    if final_iteration not in (2000, 3000, 4000):
        raise ValueError("Only completed V26 stages may receive decisions")
    decision = read_decision(parent)
    decision["budget_exhausted"] = final_iteration == 4000
    if decision["budget_exhausted"]:
        decision["eligible_extra_updates"] = 0
    return decision


def _validate_actual_settings(path, metadata, iteration):
    """Reconstruct active settings from this artifact's immutable raw snapshot."""
    equal = followup._require_equal
    device = metadata["train_cfg"]["runner"]["device"]
    equal(torch.device(device).type, "cuda", "parent.device")
    options = SimpleNamespace(
        branch="continue_x10",
        checkpoint=iteration - UPDATES,
        device=device,
        num_envs=4096,
        run_name=metadata["arguments"]["run_name"],
    )
    env, cfg = build_configs(options, path)
    if iteration == 1000:
        cfg.runner.resume = False
        cfg.runner.load_run = cfg.runner.checkpoint = -1
        for name, value in {
            "checkpoint_loaded": False,
            "optimizer_restored": False,
            "fresh_optimizer_states_empty": True,
            "starting_timesteps": 0,
            "fresh_initial_sigma": [1.0] * 12,
        }.items():
            equal(metadata[name], value, f"parent.fresh.{name}")
        for name in ("validated_restoration", "learning_rate_alignment", "parent_run"):
            if name in metadata:
                raise RuntimeError(f"Fresh parent must not claim {name}")
    else:
        cfg.runner.load_run = Path(metadata["parent_run"]).name
        equal(metadata["checkpoint_loaded"], True, "parent.checkpoint_loaded")
        equal(metadata["optimizer_restored"], True, "parent.optimizer_restored")
        equal(
            metadata["validated_restoration"],
            dict.fromkeys(RESTORED_STATES, True),
            "parent.validated_restoration",
        )
        alignment = metadata["learning_rate_alignment"]
        equal(
            alignment["aligned_scalar"],
            alignment["restored_actor_optimizer_lr"],
            "parent.learning_rate_alignment",
        )
        for name in ("fresh_optimizer_states_empty", "fresh_initial_sigma"):
            if name in metadata:
                raise RuntimeError(f"Continuation must not claim {name}")
    expected_env, expected_train = followup.fresh.runtime_expectations(env, cfg)
    active = copy.deepcopy(metadata["train_cfg"])
    active.pop("log_dir")
    active["runner"].pop("replay")
    expected_train.pop("log_dir", None)
    expected_train["runner"].pop("replay", None)
    equal(metadata["env_cfg"], expected_env, "parent.active.env")
    equal(active, expected_train, "parent.active.train")
    equal(
        metadata["active_reward_config"],
        expected_train["critic"]["reward"],
        "parent.active.reward",
    )
    equal(
        metadata["snapshot_source_hashes"],
        followup._source_hashes(followup.original_cfg_source_dir(path)),
        "parent.snapshot_source_hashes",
    )
    geometry_runner = SimpleNamespace(
        env=SimpleNamespace(num_envs=4096, dt=expected_env["control"]["ctrl_dt"]),
        num_steps_per_env=16,
        alg_cfg=expected_train["algorithm"],
    )
    equal(
        metadata["rollout_geometry"],
        followup.rollout_geometry(geometry_runner, UPDATES),
        "parent.rollout_geometry",
    )


def validate_parent(options, parent):
    """Recheck all ancestors, hashes, configs and gates before simulator setup."""
    if options.checkpoint not in (1000, 2000, 3000):
        raise ValueError("Only checkpoints 1000, 2000 and 3000 are approved")
    equal = followup._require_equal
    pinned = ROOT / "logs/go2jump" / PARENT_RUN
    pinned_env, pinned_cfg = followup.study_configs("continue_x10", pinned)

    def validate(path, iteration, digest):
        equal(path.parent, ROOT / "logs/go2jump", "parent.lineage.directory")
        if path.is_symlink():
            raise RuntimeError("Parent run must not be a symlink")
        if iteration == 1000:
            equal(path, pinned, "parent.pinned_run")
            equal(digest, PARENT_SHA256, "parent.pinned_sha256")
        equal(followup._sha256(path / f"model_{iteration}.pt"), digest, "parent.sha256")
        metadata = json.loads((path / "branch_metadata.json").read_text())
        for name, value in {
            **SELECTORS,
            "study_kind": v25.STUDY_KIND if iteration == 1000 else STUDY_KIND,
            "branch": "concave_launch",
            "prepare_only": False,
            "sigma_intervention": None,
            "additional_updates": UPDATES,
            "starting_iteration": iteration - UPDATES,
            "final_iteration": iteration,
        }.items():
            equal(metadata[name], value, f"parent.{name}")
        env, cfg = followup.study_configs("continue_x10", path)
        equal(class_to_dict(env), class_to_dict(pinned_env), "parent.chain.env")
        equal(class_to_dict(cfg), class_to_dict(pinned_cfg), "parent.chain.train")
        _validate_actual_settings(path, metadata, iteration)
        decision = None
        if iteration > 1000:
            equal(
                metadata["study_identifier"],
                STUDY_IDENTIFIER,
                "parent.study_identifier",
            )
            equal(metadata["plateau_contract"], CONTRACT, "parent.plateau_contract")
            previous = Path(metadata["parent_run"])
            equal(
                Path(metadata["parent_checkpoint"]),
                previous / f"model_{iteration - UPDATES}.pt",
                "parent.chain.checkpoint",
            )
            equal(
                metadata["parent_metadata_sha256"],
                followup._sha256(previous / "branch_metadata.json"),
                "parent.chain.metadata_sha256",
            )
            equal(
                metadata["parent_source_hashes"],
                followup._source_hashes(followup.original_cfg_source_dir(previous)),
                "parent.chain.source_hashes",
            )
            prior, prior_decision = validate(
                previous, iteration - UPDATES, metadata["parent_sha256"]
            )
            equal(
                metadata["parent_study_kind"], prior["study_kind"], "parent.chain.kind"
            )
            equal(
                metadata["parent_plateau_decision"],
                prior_decision,
                "parent.chain.plateau_decision",
            )
            # Cached decision files never authorize another block.
            decision = read_decision(path)
            if not decision["continue"]:
                raise RuntimeError("Parent plateau forbids another 1000 updates")
        return metadata, decision

    return validate(parent, options.checkpoint, options.parent_sha256)


def audit_runner(runner, cfg, expected_env, expected_train, saved, checkpoint):
    audit = followup.audit_continuation(
        runner, cfg, expected_env, expected_train, saved, starting_iteration=checkpoint
    )
    runner.env.set_launch_reward_accounting("best_progress")
    followup._require_equal(
        runner.env.launch_reward_accounting, "best_progress", "runtime.accounting"
    )
    return audit


def main(argv=None):
    options = parse_options(argv)
    parent = ROOT / "logs/go2jump" / options.parent_run
    checkpoint = parent / f"model_{options.checkpoint}.pt"
    parent_metadata, parent_decision = validate_parent(options, parent)
    source_hashes = followup._source_hashes(followup.original_cfg_source_dir(parent))
    metadata_hash = followup._sha256(parent / "branch_metadata.json")
    env_cfg, cfg = build_configs(options, parent)
    expected_env, expected_train = followup.fresh.runtime_expectations(env_cfg, cfg)
    args = make_setup_args(options, parent)
    followup._require_equal(args.resume, True, "args.resume")
    followup._require_equal(args.original_cfg, False, "args.original_cfg")
    cfg, runner = followup.train.setup(args, env_cfg, cfg)
    try:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        audit = audit_runner(
            runner, cfg, expected_env, expected_train, saved, options.checkpoint
        )
        followup._require_equal(
            followup._sha256(checkpoint),
            options.parent_sha256,
            "parent.sha256.after_load",
        )
        followup._require_equal(runner.env.num_envs, options.num_envs, "num_envs")
        log_dir = Path(cfg.log_dir)
        followup.save_study_snapshot(log_dir, "continue_x10", parent)
        followup._require_equal(
            followup._source_hashes(followup.original_cfg_source_dir(parent)),
            source_hashes,
            "parent.source_unchanged",
        )
        followup._require_equal(
            followup._sha256(checkpoint),
            options.parent_sha256,
            "parent.sha256.after_snapshot",
        )
        followup._require_equal(
            followup._sha256(parent / "branch_metadata.json"),
            metadata_hash,
            "parent.metadata_unchanged",
        )
        metadata = {
            "study_kind": STUDY_KIND,
            "study_identifier": STUDY_IDENTIFIER,
            "branch": "concave_launch",
            **SELECTORS,
            **audit,
            "parent_run": str(parent),
            "parent_checkpoint": str(checkpoint),
            "parent_sha256": options.parent_sha256,
            "parent_source_hashes": source_hashes,
            "parent_metadata_sha256": metadata_hash,
            "parent_study_kind": parent_metadata["study_kind"],
            "parent_plateau_decision": parent_decision,
            "plateau_contract": CONTRACT,
            "starting_iteration": runner.it,
            "additional_updates": UPDATES,
            "final_iteration": runner.it + UPDATES,
            "prepare_only": options.prepare_only,
            "checkpoint_loaded": True,
            "optimizer_restored": True,
            "sigma_intervention": None,
            "simulator_rng": "fresh simulation and RNG seed 17; not trajectory resume",
            "env_cfg": class_to_dict(runner.env.cfg),
            "train_cfg": class_to_dict(cfg),
            "active_reward_config": runner.critic_cfg["reward"],
            "rollout_geometry": followup.rollout_geometry(runner, UPDATES),
            "active_source_hashes": {
                folder: followup._source_hashes(ROOT / folder)
                for folder in ("gym", "learning", "scripts")
            },
            "snapshot_source_hashes": followup._source_hashes(
                followup.original_cfg_source_dir(log_dir)
            ),
            "launcher_sha256": followup._sha256(Path(__file__)),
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
            followup.train.train(cfg, runner)
            decision = completed_decision(log_dir, options.checkpoint + UPDATES)
            (log_dir / "plateau_decision.json").write_text(
                json.dumps(decision, indent=2, allow_nan=False) + "\n"
            )
    finally:
        runner.env._backend.close()


if __name__ == "__main__":
    main()
