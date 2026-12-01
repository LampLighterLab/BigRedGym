"""V23: separately authorized 4000→5000→6000→7000 weight-10 extension.

One invocation adds 1000 updates, never orchestrates another invocation, and
requires >5% last-200 versus preceding-200 growth for each later V23 block.
The pinned 4000 artifact is newly authorized regardless of V22's exhausted cap.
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

from docs.plans.supplements.jump_controller import train_plateau_continuation as v22  # noqa: E402
from gym.utils.helpers import class_to_dict  # noqa: E402


followup = v22.followup
ROOT = followup.ROOT
PARENT_RUN = "Dec01_14-21-46_jump-v22-plateau4000-20261201-a"
PARENT_SHA256 = "f00563ceed6e2728d4b8d80948de109c18c0dae8f56c1d55d634db4246a4659c"
UPDATES = 1000
STUDY_KIND = "plateau_extension_x10"
METRIC = v22.METRIC
plateau_decision = v22.plateau_decision
CONTRACT = {
    **v22.CONTRACT,
    "initial_checkpoint": 4000,
    "maximum_final_iteration": 7000,
    "maximum_extra_updates": 3000,
}


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-run", required=True)
    parser.add_argument(
        "--checkpoint", type=int, choices=(4000, 5000, 6000), required=True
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


def read_decision(parent):
    return v22.read_decision(parent)


def build_configs(options, parent):
    return v22.build_configs(options, parent)


def make_setup_args(options, parent):
    return v22.make_setup_args(options, parent)


def _validate_actual_settings(parent, metadata, iteration):
    """Compare recorded active settings to the saved, unmodified config contract."""
    equal = followup._require_equal
    previous = Path(metadata["parent_run"])
    options = SimpleNamespace(
        branch="continue_x10",
        checkpoint=iteration - UPDATES,
        device=metadata["train_cfg"]["runner"]["device"],
        num_envs=4096,
        run_name=metadata["arguments"]["run_name"],
    )
    equal(torch.device(options.device).type, "cuda", "parent.device")
    env, cfg = build_configs(options, parent)
    # Build from this artifact's snapshot, but route its recorded load to its parent.
    cfg.runner.load_run = previous.name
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
    equal(metadata["checkpoint_loaded"], True, "parent.checkpoint_loaded")
    equal(metadata["optimizer_restored"], True, "parent.optimizer_restored")
    equal(
        metadata["validated_restoration"],
        dict.fromkeys(
            (
                "actor_state_dict",
                "critic_state_dict",
                "optimizer_state_dict",
                "critic_optimizer_state_dict",
            ),
            True,
        ),
        "parent.validated_restoration",
    )
    alignment = metadata["learning_rate_alignment"]
    equal(
        alignment["aligned_scalar"],
        alignment["restored_actor_optimizer_lr"],
        "parent.learning_rate_alignment",
    )
    equal(
        metadata["snapshot_source_hashes"],
        followup._source_hashes(followup.original_cfg_source_dir(parent)),
        "parent.snapshot_source_hashes",
    )


def validate_parent(options, parent):
    """Revalidate every ancestor, config, hash, and applicable gate before setup."""
    if options.checkpoint not in (4000, 5000, 6000):
        raise ValueError("Only checkpoints 4000, 5000 and 6000 are approved")
    equal = followup._require_equal
    pinned = ROOT / "logs/go2jump" / PARENT_RUN
    equal(
        followup._sha256(pinned / "model_4000.pt"),
        PARENT_SHA256,
        "parent.pinned_sha256",
    )
    pinned_env, pinned_cfg = followup.study_configs("continue_x10", pinned)

    def validate(path, iteration, digest):
        equal(path.parent, ROOT / "logs/go2jump", "parent.lineage.directory")
        if iteration == 4000:
            equal(path, pinned, "parent.pinned_run")
            equal(digest, PARENT_SHA256, "parent.pinned_sha256")
        if iteration == 2000:
            equal(path.name, v22.PARENT_RUN, "parent.v22.pinned_run")
            equal(digest, v22.PARENT_SHA256, "parent.v22.pinned_sha256")
        equal(followup._sha256(path / f"model_{iteration}.pt"), digest, "parent.sha256")
        metadata = json.loads((path / "branch_metadata.json").read_text())
        kind = (
            "continue_x10"
            if iteration == 2000
            else v22.STUDY_KIND
            if iteration <= 4000
            else STUDY_KIND
        )
        for name, value in {
            **followup.SELECTORS,
            "study_kind": kind,
            "branch": "concave_launch",
            "prepare_only": False,
            "sigma_intervention": None,
            "additional_updates": UPDATES,
            "starting_iteration": iteration - UPDATES,
            "final_iteration": iteration,
        }.items():
            equal(metadata[name], value, f"parent.{name}")
        if iteration >= 3000:
            equal(
                metadata["plateau_contract"],
                v22.CONTRACT if iteration <= 4000 else CONTRACT,
                "parent.plateau_contract",
            )
        env, cfg = followup.study_configs("continue_x10", path)
        equal(class_to_dict(env), class_to_dict(pinned_env), "parent.chain.env")
        equal(class_to_dict(cfg), class_to_dict(pinned_cfg), "parent.chain.train")
        _validate_actual_settings(path, metadata, iteration)
        decision = None
        if iteration >= 3000:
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
            prior, _ = validate(
                previous, iteration - UPDATES, metadata["parent_sha256"]
            )
            equal(
                metadata["parent_study_kind"],
                prior["study_kind"],
                "parent.chain.study_kind",
            )
            # Recompute even historical stages. Only 4000's gate is superseded
            # by the new authorization; V22's 3000 gate remains mandatory.
            decision = read_decision(path)
            if iteration != 4000 and not decision["continue"]:
                raise RuntimeError("Parent plateau forbids another 1000 updates")
        return metadata, decision

    return validate(parent, options.checkpoint, options.parent_sha256)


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
        audit = followup.audit_continuation(
            runner,
            cfg,
            expected_env,
            expected_train,
            saved,
            starting_iteration=options.checkpoint,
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
            "branch": "concave_launch",
            **followup.SELECTORS,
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
            decision = read_decision(log_dir)
            decision["budget_exhausted"] = options.checkpoint == 6000
            if decision["budget_exhausted"]:
                decision["eligible_extra_updates"] = 0
            (log_dir / "plateau_decision.json").write_text(
                json.dumps(decision, indent=2, allow_nan=False) + "\n"
            )
    finally:
        runner.env._backend.close()


if __name__ == "__main__":
    main()
