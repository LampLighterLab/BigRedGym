"""V27: separately authorized all-reward continuation, 2000→3000→4000→5000.

One invocation adds exactly 1000 updates, never orchestrates another invocation.
Every reward (including terminal terms and total) must be flat to stop early.
Flat zero landing is UNLEARNED, not evidence of successful landing.
CPU/small-world --prepare-only restores/audits without learning.
"""

import argparse
from decimal import Decimal
import json
import math
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import torch  # noqa: E402

from docs.plans.supplements.jump_controller import train_progress_plateau as v26  # noqa: E402
from gym.utils.helpers import class_to_dict  # noqa: E402


followup = v26.followup
ROOT = followup.ROOT
PARENT_RUN = "Dec02_10-17-12_jump-v26-progress2000-20261202-a"
PARENT_SHA256 = "28fc178f1cf35d45981dabd65c1d59558f03b5233265683ea5e2ced6d7865731"
UPDATES = 1000
STUDY_KIND = "launch_progress_best"
STUDY_IDENTIFIER = "v27_bounded_all_reward_plateau_continuation"
SELECTORS = v26.SELECTORS.copy()
RESTORED_STATES = v26.RESTORED_STATES
build_configs = v26.build_configs
make_setup_args = v26.make_setup_args
audit_runner = v26.audit_runner
CONTRACT = {
    "study_identifier": STUDY_IDENTIFIER,
    "initial_checkpoint": 2000,
    "initial_parent_run": PARENT_RUN,
    "initial_parent_sha256": PARENT_SHA256,
    "stage_updates": UPDATES,
    "maximum_final_iteration": 5000,
    "maximum_extra_updates": 3000,
    "required_rows": UPDATES,
    "window_rows": 200,
    "reward_keys": "all rewards/*; configured weights + termination_weight + total",
    "consistent_keyset_rows": 400,
    "relative_change": "abs(last-prev)/max(abs(prev),abs(last),1e-5)",
    "flat_threshold": 0.05,
    "plateau_rule": "ALL reward terms flat (relative_change <= 0.05)",
    "zero_landing": "UNLEARNED, not success",
    "launch_reward_accounting": "best_progress",
    "automatic_continuation": False,
}


def all_reward_plateau_decision(rows):
    """Strict pure rule; signed means, symmetric changes, no success inference."""
    if len(rows) != UPDATES:
        raise ValueError("All-reward decision requires exactly 1000 vitals rows")
    window = rows[-400:]
    keys = {key for key in window[0] if key.startswith("rewards/")}
    if "rewards/total_rewards" not in keys or len(keys) < 2:
        raise ValueError("Requires reward components and rewards/total_rewards")
    for row in window:
        if {key for key in row if key.startswith("rewards/")} != keys:
            raise ValueError("Reward keyset must be consistent over all last 400 rows")
        for key in keys:
            value = row[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"Reward {key} must be finite numeric, not boolean")
    terms = {}
    for key in sorted(keys):
        # Decimal accumulation avoids overflow in signed sums and preserves the
        # inclusive decimal 5% boundary (e.g. .95→1), without a fuzzy tolerance.
        values = [Decimal(str(row[key])) for row in window]
        previous = sum(values[:200]) / 200
        last = sum(values[200:]) / 200
        delta = last - previous
        relative = abs(delta) / max(abs(previous), abs(last), Decimal("0.00001"))
        term = {
            "previous_mean": float(previous),
            "last_mean": float(last),
            "delta": float(delta),
            "relative_change": float(relative),
            "flat": relative <= Decimal("0.05"),
        }
        if not all(
            math.isfinite(term[name])
            for name in ("previous_mean", "last_mean", "delta", "relative_change")
        ):
            raise ValueError(f"Reward {key} summary is not finite")
        terms[key] = term
    all_flat = all(term["flat"] for term in terms.values())
    return {
        "required_rows": UPDATES,
        "window_rows": 200,
        "threshold": 0.05,
        "terms": terms,
        "all_flat": all_flat,
        "plateau": all_flat,
        "continue": not all_flat,
        "eligible_extra_updates": 0 if all_flat else UPDATES,
        "budget_exhausted": False,
        "zero_landing_interpretation": "UNLEARNED, not success",
    }


def expected_reward_keys(metadata):
    reward = metadata["active_reward_config"]
    return {
        f"rewards/{name}"
        for name in (*reward["weights"], *reward["termination_weight"], "total_rewards")
    }


def completed_decision(parent, final_iteration):
    if final_iteration not in (3000, 4000, 5000):
        raise ValueError("Only completed V27 stages may receive decisions")
    metadata = json.loads((parent / "branch_metadata.json").read_text())
    rows = [
        json.loads(line) for line in (parent / "vitals.jsonl").read_text().splitlines()
    ]
    decision = all_reward_plateau_decision(rows)
    followup._require_equal(
        set(decision["terms"]), expected_reward_keys(metadata), "vitals.reward_keys"
    )
    decision["budget_exhausted"] = final_iteration == 5000
    if decision["budget_exhausted"]:
        decision["eligible_extra_updates"] = 0
    return decision


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-run", required=True)
    parser.add_argument(
        "--checkpoint", type=int, choices=(2000, 3000, 4000), required=True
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


def validate_parent(options, parent):
    """Validate actual recursive V27 lineage; pinned V26 is a new authorization."""
    if options.checkpoint not in (2000, 3000, 4000):
        raise ValueError("Only checkpoints 2000, 3000 and 4000 are approved")
    equal = followup._require_equal
    pinned = ROOT / "logs/go2jump" / PARENT_RUN
    pinned_env, pinned_cfg = followup.study_configs("continue_x10", pinned)

    def validate(path, iteration, digest):
        equal(path.parent, ROOT / "logs/go2jump", "parent.lineage.directory")
        if path.is_symlink():
            raise RuntimeError("Parent run must not be a symlink")
        if iteration == 2000:
            equal(path, pinned, "parent.pinned_run")
            equal(digest, PARENT_SHA256, "parent.pinned_sha256")
        equal(followup._sha256(path / f"model_{iteration}.pt"), digest, "parent.sha256")
        metadata = json.loads((path / "branch_metadata.json").read_text())
        for name, value in {
            **SELECTORS,
            "study_kind": STUDY_KIND,
            "branch": "concave_launch",
            "prepare_only": False,
            "sigma_intervention": None,
            "additional_updates": UPDATES,
            "starting_iteration": iteration - UPDATES,
            "final_iteration": iteration,
            "study_identifier": v26.STUDY_IDENTIFIER
            if iteration == 2000
            else STUDY_IDENTIFIER,
            "plateau_contract": v26.CONTRACT if iteration == 2000 else CONTRACT,
        }.items():
            equal(metadata[name], value, f"parent.{name}")
        env, cfg = followup.study_configs("continue_x10", path)
        equal(class_to_dict(env), class_to_dict(pinned_env), "parent.chain.env")
        equal(class_to_dict(cfg), class_to_dict(pinned_cfg), "parent.chain.train")
        v26._validate_actual_settings(path, metadata, iteration)
        if iteration == 2000:
            # Historical V26 was a 1000→2000 continuation, not a fresh run.
            # Its predecessor need not remain on disk; do not reapply V26's
            # launch-only gate, nor rewrite V26's contract or cached decision.
            equal(
                Path(metadata["parent_run"]),
                ROOT / "logs/go2jump" / v26.PARENT_RUN,
                "parent.historical.run",
            )
            equal(
                metadata["parent_sha256"], v26.PARENT_SHA256, "parent.historical.sha256"
            )
            equal(
                Path(metadata["parent_checkpoint"]),
                Path(metadata["parent_run"]) / "model_1000.pt",
                "parent.historical.checkpoint",
            )
            return metadata, None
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
        equal(metadata["parent_study_kind"], prior["study_kind"], "parent.chain.kind")
        equal(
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
            (log_dir / "all_reward_plateau_decision.json").write_text(
                json.dumps(decision, indent=2, allow_nan=False) + "\n"
            )
    finally:
        runner.env._backend.close()


if __name__ == "__main__":
    main()
