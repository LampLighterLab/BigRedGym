"""V24: paired integrated/best-progress forks, each exactly 5000→6000.

One invocation runs one authorized 1000-update branch, never the other branch.
CPU/small-world --prepare-only restores and audits without learning. Saved
parent configs, learned sigma, and both optimizer trees remain unchanged.
"""

import argparse
import copy
import json
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import torch  # noqa: E402

from docs.plans.supplements.jump_controller import train_launch_followup as followup  # noqa: E402
from docs.plans.supplements.jump_controller import train_plateau_extension as v23  # noqa: E402
from gym.utils.helpers import class_to_dict  # noqa: E402


ROOT = followup.ROOT
PARENT_RUN = "Dec01_15-43-46_jump-v23-extension5000-20261201-a"
PARENT_SHA256 = "6629f59b1f07ecdc374c909d3e832447db1048d97ae076115e9b866830ac80cc"
STARTING_ITERATION = 5000
UPDATES = 1000
ACCOUNTING = {"integrated": "integrated", "progress": "best_progress"}
STUDY_KINDS = {
    "integrated": "launch_progress_integrated",
    "progress": "launch_progress_best",
}


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", required=True, choices=tuple(ACCOUNTING))
    parser.add_argument("--parent-run", default=PARENT_RUN, choices=(PARENT_RUN,))
    parser.add_argument("--checkpoint", type=int, default=5000, choices=(5000,))
    parser.add_argument(
        "--parent-sha256", default=PARENT_SHA256, choices=(PARENT_SHA256,)
    )
    parser.add_argument("--run_name", "--run-name", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_envs", "--num-envs", type=int, default=4096)
    parser.add_argument("--prepare-only", action="store_true")
    options = parser.parse_args(argv)
    options.max_iterations = UPDATES
    name = options.run_name
    if not name or name in (".", "..") or Path(name).name != name:
        parser.error("run name must be a nonempty directory label")
    device = torch.device(options.device)
    if device.type not in ("cpu", "cuda") or options.num_envs <= 0:
        parser.error("requires cpu/cuda and positive num_envs")
    if not options.prepare_only and (device.type != "cuda" or options.num_envs != 4096):
        parser.error("training requires CUDA/4096 worlds; use --prepare-only otherwise")
    if any(
        path.name.endswith(f"_{name}") for path in (ROOT / "logs/go2jump").glob("*")
    ):
        raise FileExistsError(f"Run label already exists: {name}")
    return options


def _continuation_options(options):
    # The generic study helper only knows its historical continuation identity.
    # Do not pass 'progress' through it: that would not route a checkpoint load.
    result = copy.copy(options)
    result.branch = "continue_x10"
    return result


def build_configs(options, parent):
    env, cfg = followup.build_configs(_continuation_options(options), parent)
    cfg.runner.checkpoint = STARTING_ITERATION
    return env, cfg


def make_setup_args(options, parent):
    args = followup.make_setup_args(_continuation_options(options), parent)
    args.checkpoint = STARTING_ITERATION
    return args


def validate_parent(options, parent):
    """Pin the artifact and verify saved and recorded active configs, no gate."""
    equal = followup._require_equal
    equal(parent, ROOT / "logs/go2jump" / PARENT_RUN, "parent.pinned_run")
    equal(options.checkpoint, STARTING_ITERATION, "parent.checkpoint")
    equal(options.parent_sha256, PARENT_SHA256, "parent.pinned_sha256")
    equal(followup._sha256(parent / "model_5000.pt"), PARENT_SHA256, "parent.sha256")
    metadata = json.loads((parent / "branch_metadata.json").read_text())
    for name, expected in {
        **followup.SELECTORS,
        "study_kind": v23.STUDY_KIND,
        "branch": "concave_launch",
        "prepare_only": False,
        "sigma_intervention": None,
        "starting_iteration": 4000,
        "additional_updates": UPDATES,
        "final_iteration": STARTING_ITERATION,
    }.items():
        equal(metadata[name], expected, f"parent.{name}")
    # Legacy metadata absent the accounting field explicitly means integrated.
    if "launch_reward_accounting" in metadata:
        equal(metadata["launch_reward_accounting"], "integrated", "parent.accounting")
    followup.study_configs("continue_x10", parent)
    v23._validate_actual_settings(parent, metadata, STARTING_ITERATION)
    return metadata


def audit_runner(runner, cfg, expected_env, expected_train, saved, branch):
    audit = followup.audit_continuation(
        runner,
        cfg,
        expected_env,
        expected_train,
        saved,
        starting_iteration=STARTING_ITERATION,
    )
    mode = ACCOUNTING[branch]
    runner.env.set_launch_reward_accounting(mode)
    followup._require_equal(
        runner.env.launch_reward_accounting, mode, "runtime.accounting"
    )
    return audit


def main(argv=None):
    options = parse_options(argv)
    parent = ROOT / "logs/go2jump" / options.parent_run
    checkpoint = parent / "model_5000.pt"
    parent_metadata = validate_parent(options, parent)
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
            runner, cfg, expected_env, expected_train, saved, options.branch
        )
        followup._require_equal(
            followup._sha256(checkpoint), PARENT_SHA256, "parent.sha256.after_load"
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
            followup._sha256(checkpoint), PARENT_SHA256, "parent.sha256.after_snapshot"
        )
        followup._require_equal(
            followup._sha256(parent / "branch_metadata.json"),
            metadata_hash,
            "parent.metadata_unchanged",
        )
        metadata = {
            "study_kind": STUDY_KINDS[options.branch],
            "branch": "concave_launch",
            **followup.SELECTORS,
            "launch_reward_accounting": runner.env.launch_reward_accounting,
            "accounting_caveat": (
                "Selected best-progress credit is discrete and bounded, not an "
                "integrated score/rate comparable to integrated rewards. Common "
                "physics integrals retain their independent measurement meaning."
            ),
            **audit,
            "parent_run": str(parent),
            "parent_checkpoint": str(checkpoint),
            "parent_sha256": PARENT_SHA256,
            "parent_source_hashes": source_hashes,
            "parent_metadata_sha256": metadata_hash,
            "parent_study_kind": parent_metadata["study_kind"],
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
    finally:
        runner.env._backend.close()


if __name__ == "__main__":
    main()
