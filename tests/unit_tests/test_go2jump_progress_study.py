"""V24 artifact/mocked-runner oracles; no simulation, training, or GPU use."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from docs.plans.supplements.jump_controller import evaluate_checkpoint as evaluator
from docs.plans.supplements.jump_controller import train_launch_progress as launcher
from gym.utils.helpers import class_to_dict

from . import test_go2jump_followup as fixtures


def command(branch="integrated"):
    return ["--branch", branch, "--run_name", f"unit-v24-{branch}"]


@pytest.fixture
def parent(tmp_path, monkeypatch):
    followup = launcher.followup
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    path = tmp_path / "logs/go2jump" / launcher.PARENT_RUN
    followup.save_original_cfg_to_logs(str(path), str(followup.ROOT / "gym/envs"))
    followup._rewrite_weights(
        followup.original_cfg_source_dir(path) / "go2/go2jump_config.py",
        {"jump_launch_velocity": 10.0},
    )
    (path / "model_5000.pt").write_bytes(b"fixture-checkpoint")
    real_hash = followup._sha256
    monkeypatch.setattr(
        followup,
        "_sha256",
        lambda p: (
            launcher.PARENT_SHA256
            if Path(p) == path / "model_5000.pt"
            else real_hash(p)
        ),
    )
    # Record the parent's actual V23 setup, including setup-only additions.
    options = SimpleNamespace(
        branch="continue_x10",
        checkpoint=4000,
        device="cuda:0",
        num_envs=4096,
        run_name="fixture-parent",
    )
    env, cfg = launcher.v23.build_configs(options, path)
    previous = path.parent / launcher.v23.PARENT_RUN
    cfg.runner.load_run = previous.name
    expected_env, expected_cfg = followup.fresh.runtime_expectations(env, cfg)
    expected_cfg["log_dir"] = str(path)
    expected_cfg["runner"]["replay"] = {"enabled": False}
    metadata = {
        **followup.SELECTORS,
        "study_kind": launcher.v23.STUDY_KIND,
        "branch": "concave_launch",
        "prepare_only": False,
        "sigma_intervention": None,
        "starting_iteration": 4000,
        "final_iteration": 5000,
        "additional_updates": 1000,
        "parent_run": str(previous),
        "arguments": {"run_name": options.run_name},
        "env_cfg": expected_env,
        "train_cfg": expected_cfg,
        "active_reward_config": expected_cfg["critic"]["reward"],
        "checkpoint_loaded": True,
        "optimizer_restored": True,
        "validated_restoration": dict.fromkeys(
            (
                "actor_state_dict",
                "critic_state_dict",
                "optimizer_state_dict",
                "critic_optimizer_state_dict",
            ),
            True,
        ),
        "learning_rate_alignment": {
            "aligned_scalar": 0.00017,
            "restored_actor_optimizer_lr": 0.00017,
        },
        "snapshot_source_hashes": followup._source_hashes(
            followup.original_cfg_source_dir(path)
        ),
    }
    (path / "branch_metadata.json").write_text(json.dumps(metadata))
    return path


@pytest.mark.parametrize("branch", ["integrated", "progress"])
def test_only_runtime_accounting_differs_and_snapshots_immutable(parent, branch):
    followup = launcher.followup
    before_parent = followup._source_hashes(parent)
    before_defaults = followup._source_hashes(followup.ROOT / "gym/envs")
    opts = launcher.parse_options(command(branch))
    launcher.validate_parent(opts, parent)
    env, cfg = launcher.build_configs(opts, parent)
    other_env, other_cfg = launcher.build_configs(
        launcher.parse_options(
            command("progress" if branch == "integrated" else "integrated")
        ),
        parent,
    )
    # Run labels are the only config difference across the paired branches.
    other_cfg.runner.run_name = cfg.runner.run_name
    assert class_to_dict(env) == class_to_dict(other_env)
    assert class_to_dict(cfg) == class_to_dict(other_cfg)
    args = launcher.make_setup_args(opts, parent)
    assert cfg.runner.checkpoint == args.checkpoint == 5000
    assert cfg.runner.load_run == args.load_run == parent.name
    assert cfg.runner.max_iterations == args.max_iterations == 1000
    assert cfg.runner.save_interval == args.save_interval == 100
    assert cfg.runner.resume and args.resume and not args.original_cfg
    assert args.headless and args.disable_wandb
    assert env.seed == cfg.seed == args.seed == 17
    assert env.env.num_envs == 4096
    snapshot = parent.parent / f"snapshot-{branch}"
    followup.save_study_snapshot(snapshot, "continue_x10", parent)
    original = followup.study_configs("continue_x10", parent)
    saved = followup.load_original_cfgs_from_run("go2jump", snapshot)
    assert [class_to_dict(c) for c in original] == [class_to_dict(c) for c in saved]
    assert followup._source_hashes(parent) == before_parent
    assert followup._source_hashes(followup.ROOT / "gym/envs") == before_defaults


@pytest.mark.parametrize("branch", ["integrated", "progress"])
@pytest.mark.parametrize("prepare_only", [False, True])
def test_mocked_setup_restoration_budget_and_truthful_metadata(
    parent, monkeypatch, branch, prepare_only
):
    followup = launcher.followup
    out = parent.parent / "output"
    out.mkdir()
    prepared = {}

    def setup(args, env, cfg):
        assert cfg.runner.checkpoint == args.checkpoint == 5000
        followup.fresh.task_registry.convert_frequencies_to_params(env, cfg)
        cfg.log_dir = str(out)
        cfg.runner.replay = {"enabled": False}
        runner = fixtures.fake_runner(env, cfg, continuing=True)
        runner.it = 5000
        runner.env.launch_reward_accounting = "integrated"
        runner.env.set_launch_reward_accounting = lambda v: setattr(
            runner.env, "launch_reward_accounting", v
        )
        prepared["runner"] = runner
        prepared["sigma"] = runner.alg.actor.std.detach().clone()
        prepared["saved"] = fixtures.checkpoint_state(runner)
        prepared["saved"]["iter"] = 5000
        return cfg, runner

    monkeypatch.setattr(followup.train, "setup", setup)
    load = Mock(side_effect=lambda *a, **k: prepared["saved"])
    monkeypatch.setattr(torch, "load", load)

    def train(cfg, runner):
        assert runner.env.launch_reward_accounting == launcher.ACCOUNTING[branch]
        assert runner.it == 5000 and runner.num_learning_iterations == 1000

    learn = Mock(side_effect=train)
    monkeypatch.setattr(followup.train, "train", learn)
    cmd = command(branch)
    if prepare_only:
        cmd += ["--prepare-only", "--device", "cpu", "--num_envs", "2"]
    before = followup._source_hashes(parent)
    launcher.main(cmd)
    assert followup._source_hashes(parent) == before
    assert learn.call_count == (0 if prepare_only else 1)
    load.assert_called_once_with(
        parent / "model_5000.pt", map_location="cpu", weights_only=True
    )
    runner = prepared["runner"]
    assert torch.equal(runner.alg.actor.std, prepared["sigma"])
    assert runner.alg.learning_rate == 0.00017
    assert runner.alg.critic_optimizer.param_groups[0]["lr"] == 0.00023
    runner.env._backend.close.assert_called_once()
    meta = json.loads((out / "branch_metadata.json").read_text())
    assert meta["study_kind"] == launcher.STUDY_KINDS[branch]
    assert meta["branch"] == "concave_launch"
    assert meta["launch_reward_accounting"] == launcher.ACCOUNTING[branch]
    assert meta["starting_iteration"] == 5000
    assert meta["additional_updates"] == 1000 and meta["final_iteration"] == 6000
    assert meta["prepare_only"] is prepare_only
    assert meta["checkpoint_loaded"] and meta["optimizer_restored"]
    assert meta["parent_sha256"] == launcher.PARENT_SHA256
    assert meta["sigma_intervention"] is None
    assert meta["validated_restoration"] == dict.fromkeys(
        prepared["saved"].keys() - {"iter"}, True
    )
    assert (
        "fresh_optimizer_states_empty" not in meta and "fresh_initial_sigma" not in meta
    )
    geometry = meta["rollout_geometry"]
    assert geometry["num_envs"] == (2 if prepare_only else 4096)
    assert runner.num_steps_per_env == (32768 if prepare_only else 16)
    assert geometry["total_transitions"] == 65_536_000
    assert (
        evaluator.select_launch_reward_accounting(out)["launch_reward_accounting"]
        == launcher.ACCOUNTING[branch]
    )
    assert not (out / "plateau_decision.json").exists()


@pytest.mark.parametrize(
    "key",
    [
        "actor_state_dict",
        "critic_state_dict",
        "optimizer_state_dict",
        "critic_optimizer_state_dict",
        "iter",
    ],
)
def test_audit_rejects_corrupted_checkpoint_tree(parent, key):
    opts = launcher.parse_options(command())
    env, cfg = launcher.build_configs(opts, parent)
    expected_env, expected_train = launcher.followup.fresh.runtime_expectations(
        env, cfg
    )
    launcher.followup.fresh.task_registry.convert_frequencies_to_params(env, cfg)
    cfg.log_dir = "unused"
    cfg.runner.replay = {"enabled": False}
    runner = fixtures.fake_runner(env, cfg, continuing=True)
    runner.it = 5000
    saved = fixtures.checkpoint_state(runner)
    saved["iter"] = 5000
    if key == "iter":
        saved[key] -= 1
    elif "optimizer" in key:
        saved[key]["state"][0]["exp_avg"].add_(1)
    else:
        saved[key]["weight"].add_(1)
    with pytest.raises(RuntimeError):
        launcher.audit_runner(
            runner, cfg, expected_env, expected_train, saved, "progress"
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("study_kind", "other"),
        ("launch_score_form", "quadratic"),
        ("launch_exit_mode", "contact"),
        ("landing_qualification", "legacy"),
        ("launch_reward_accounting", "best_progress"),
        ("prepare_only", True),
        ("starting_iteration", 1000),
        ("final_iteration", 6000),
        ("checkpoint_loaded", False),
        ("snapshot_source_hashes", {}),
        ("validated_restoration", {}),
    ],
)
def test_bad_parent_metadata_fails_before_setup(parent, monkeypatch, field, value):
    path = parent / "branch_metadata.json"
    metadata = json.loads(path.read_text())
    metadata[field] = value
    path.write_text(json.dumps(metadata))
    setup = Mock()
    monkeypatch.setattr(launcher.followup.train, "setup", setup)
    with pytest.raises(RuntimeError):
        launcher.main(command())
    setup.assert_not_called()


def test_wrong_parent_hash_fails_before_setup(parent, monkeypatch):
    monkeypatch.setattr(launcher.followup, "_sha256", lambda p: "0" * 64)
    setup = Mock()
    monkeypatch.setattr(launcher.followup.train, "setup", setup)
    with pytest.raises(RuntimeError, match="parent.sha256"):
        launcher.main(command())
    setup.assert_not_called()


def test_recorded_geometry_and_snapshot_corruption_rejected(parent):
    metadata_path = parent / "branch_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["train_cfg"]["algorithm"]["rollout_size"] = 4096
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(RuntimeError, match="parent.active.train"):
        launcher.validate_parent(launcher.parse_options(command()), parent)
    metadata["train_cfg"]["algorithm"]["rollout_size"] = 65536
    metadata_path.write_text(json.dumps(metadata))
    target = launcher.followup.original_cfg_source_dir(parent) / "go2/go2jump_config.py"
    launcher.followup._rewrite_weights(target, {"jump_launch_velocity": 1.0})
    before = target.read_bytes()
    with pytest.raises(RuntimeError):
        launcher.validate_parent(launcher.parse_options(command()), parent)
    assert target.read_bytes() == before


@pytest.mark.parametrize(
    "arguments",
    [
        ["--checkpoint", "6000"],
        ["--parent-run", "other"],
        ["--parent-sha256", "0" * 64],
        ["--max_iterations", "2000"],
        ["--device", "cpu"],
        ["--num_envs", "2"],
        ["--run_name", "../escape"],
        ["--branch", "best_progress"],
    ],
)
def test_cli_rejects_unapproved_inputs(arguments):
    with pytest.raises(SystemExit):
        launcher.parse_options(command() + arguments)


def test_unique_label_required(parent):
    (parent.parent / "Dec01_unit-v24-integrated").mkdir()
    with pytest.raises(FileExistsError):
        launcher.parse_options(command())
