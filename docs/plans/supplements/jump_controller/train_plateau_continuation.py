"""V22: bounded weight-10 continuation, 2000→3000 then conditionally 3000→4000.

Each invocation adds exactly 1000 updates. A second invocation is permitted only
when the first stage's last-200 launch reward mean exceeds its previous-200
mean by >5%. There is no stage beginning at 4000 or automatic orchestration.
"""

import argparse
import json
import math
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import torch  # noqa: E402

from docs.plans.supplements.jump_controller import train_launch_followup as followup  # noqa: E402
from gym.utils.helpers import class_to_dict  # noqa: E402


ROOT = followup.ROOT
PARENT_RUN = "Dec01_13-21-34_jump-v21-continue-x10-20261201-a"
PARENT_SHA256 = "76a127b585321814cfa25ee9760397bf1559e3e2128937f7516a055bcfef3001"
UPDATES = 1000
STUDY_KIND = "plateau_continue_x10"
METRIC = "rewards/jump_launch_velocity"
CONTRACT = {
    "metric": METRIC,
    "required_rows": 1000,
    "window_rows": 200,
    "growth_threshold": 0.05,
    "plateau_rule": "last_mean <= previous_mean * 1.05; both zero plateau",
    "zero_baseline_rule": "positive last mean permits continuation; growth null",
    "initial_checkpoint": 2000,
    "stage_updates": UPDATES,
    "maximum_final_iteration": 4000,
    "maximum_extra_updates": 2000,
    "automatic_continuation": False,
}


def plateau_decision(rows):
    """Pure, strict decision on exactly one completed 1000-update stage."""
    if len(rows) != UPDATES:
        raise ValueError("Plateau decision requires exactly 1000 vitals rows")
    values = []
    for row in rows[-400:]:
        value = row[METRIC]
        if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
            raise ValueError("All 400 launch reward values must be finite/nonnegative")
        values.append(value)
    previous = math.fsum(values[:200]) / 200
    last = math.fsum(values[200:]) / 200
    if previous == 0:
        growth = None
        plateau = last == 0
        reason = "both_means_zero" if plateau else "zero_baseline_positive_last_mean"
    else:
        growth = (last - previous) / previous
        # Compare the means directly: 1→1.05 is equality, not a float-roundoff
        # >5% continuation. No tolerance that could admit genuinely >5% growth.
        plateau = last <= previous * 1.05
        reason = "growth_at_most_5_percent" if plateau else "growth_above_5_percent"
    return {
        "metric": METRIC,
        "required_rows": UPDATES,
        "window_rows": 200,
        "previous_mean": previous,
        "last_mean": last,
        "growth": growth,
        "threshold": 0.05,
        "plateau": plateau,
        "continue": not plateau,
        "reason": reason,
        "eligible_extra_updates": 0 if plateau else UPDATES,
    }


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-run", required=True)
    parser.add_argument("--checkpoint", type=int, choices=(2000, 3000), required=True)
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
    rows = [
        json.loads(line) for line in (parent / "vitals.jsonl").read_text().splitlines()
    ]
    return plateau_decision(rows)


def validate_parent(options, parent):
    """Validate artifact identity/lineage before constructing any simulator."""
    checkpoint = parent / f"model_{options.checkpoint}.pt"
    equal = followup._require_equal
    equal(followup._sha256(checkpoint), options.parent_sha256, "parent.sha256")
    metadata = json.loads((parent / "branch_metadata.json").read_text())
    for name, value in followup.SELECTORS.items():
        equal(metadata[name], value, f"parent.{name}")
    equal(metadata["branch"], "concave_launch", "parent.branch")
    equal(metadata["prepare_only"], False, "parent.prepare_only")
    equal(metadata["sigma_intervention"], None, "parent.sigma_intervention")
    equal(metadata["additional_updates"], UPDATES, "parent.additional_updates")
    equal(metadata["final_iteration"], options.checkpoint, "parent.final_iteration")
    decision = None
    if options.checkpoint == 2000:
        equal(parent.name, PARENT_RUN, "parent.pinned_run")
        equal(options.parent_sha256, PARENT_SHA256, "parent.pinned_sha256")
        equal(metadata["study_kind"], "continue_x10", "parent.study_kind")
        equal(metadata["starting_iteration"], 1000, "parent.starting_iteration")
    elif options.checkpoint == 3000:
        equal(metadata["study_kind"], STUDY_KIND, "parent.study_kind")
        equal(metadata["starting_iteration"], 2000, "parent.starting_iteration")
        equal(Path(metadata["parent_run"]).name, PARENT_RUN, "parent.chain.run")
        equal(metadata["parent_sha256"], PARENT_SHA256, "parent.chain.sha256")
        equal(
            Path(metadata["parent_checkpoint"]),
            ROOT / "logs/go2jump" / PARENT_RUN / "model_2000.pt",
            "parent.chain.checkpoint",
        )
        equal(metadata["plateau_contract"], CONTRACT, "parent.plateau_contract")
        # Never trust a CLI assertion or cached decision to authorize stage two.
        decision = read_decision(parent)
        if not decision["continue"]:
            raise RuntimeError("Parent plateau forbids another 1000 updates")
    else:
        raise ValueError("Only checkpoints 2000 and 3000 are approved")
    # Validate the actual saved configs, never rewrite them to make them pass.
    parent_env, parent_cfg = followup.study_configs("continue_x10", parent)
    if options.checkpoint == 3000:
        pinned = ROOT / "logs/go2jump" / PARENT_RUN
        equal(
            followup._sha256(pinned / "model_2000.pt"),
            PARENT_SHA256,
            "parent.chain.pinned_sha256",
        )
        pinned_env, pinned_cfg = followup.study_configs("continue_x10", pinned)
        equal(class_to_dict(parent_env), class_to_dict(pinned_env), "parent.chain.env")
        equal(
            class_to_dict(parent_cfg), class_to_dict(pinned_cfg), "parent.chain.train"
        )
    weights = metadata["active_reward_config"]["weights"]
    for name, value in {**followup.fresh.WEIGHTS, "jump_launch_velocity": 10.0}.items():
        equal(weights[name], value, f"parent.weights.{name}")
    return metadata, decision


def build_configs(options, parent):
    env_cfg, cfg = followup.build_configs(options, parent)
    cfg.runner.checkpoint = options.checkpoint
    return env_cfg, cfg


def make_setup_args(options, parent):
    args = followup.make_setup_args(options, parent)
    args.checkpoint = options.checkpoint
    return args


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
            # A >5% result after stage two still cannot authorize a third stage.
            if options.checkpoint == 3000:
                decision["eligible_extra_updates"] = 0
                decision["budget_exhausted"] = True
            (log_dir / "plateau_decision.json").write_text(
                json.dumps(decision, indent=2, allow_nan=False) + "\n"
            )
    finally:
        runner.env._backend.close()


if __name__ == "__main__":
    main()
