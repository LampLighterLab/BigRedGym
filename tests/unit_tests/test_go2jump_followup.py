"""V20/V21 boundary tests: fake setup, no physics construction or training."""

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from docs.plans.supplements.jump_controller import evaluate_checkpoint as evaluator
from docs.plans.supplements.jump_controller import train_launch_followup as launcher
from gym.utils.helpers import class_to_dict
from gym.utils.logging_and_saving.local_code_save_helper import (
    save_original_cfg_to_logs,
)

from .go2jump_snapshot_fixtures import freeze_legacy_jump_manifest


def options(branch="fresh_x10", **overrides):
    return SimpleNamespace(
        **{
            "branch": branch,
            "device": "cuda:0",
            "num_envs": 4096,
            "max_iterations": 1000,
            "run_name": "unit-v20-followup",
            "prepare_only": False,
            **overrides,
        }
    )


@pytest.fixture
def saved_parent(tmp_path):
    parent = tmp_path / "parent"
    save_original_cfg_to_logs(str(parent), str(launcher.ROOT / "gym/envs"))
    freeze_legacy_jump_manifest(launcher.original_cfg_source_dir(parent), tmp_path)
    return parent


@pytest.fixture
def saved_x10_parent(tmp_path):
    parent = tmp_path / "parent_x10"
    save_original_cfg_to_logs(str(parent), str(launcher.ROOT / "gym/envs"))
    freeze_legacy_jump_manifest(launcher.original_cfg_source_dir(parent), tmp_path)
    target = launcher.original_cfg_source_dir(parent) / "go2/go2jump_config.py"
    launcher._rewrite_weights(target, {"jump_launch_velocity": 10.0})
    return parent


@pytest.fixture
def branch_parent(branch, saved_parent, saved_x10_parent):
    return saved_x10_parent if branch == "continue_x10" else saved_parent


def fake_runner(env_cfg, cfg, continuing=False):
    """Tiny real Adam state trees behind a fake runner/env boundary."""
    env_cfg.push_interval = math.ceil(
        env_cfg.push_robots.interval_s / env_cfg.control.ctrl_dt
    )
    env = SimpleNamespace(
        cfg=env_cfg,
        num_envs=env_cfg.env.num_envs,
        dt=env_cfg.control.ctrl_dt,
        _backend=SimpleNamespace(close=Mock()),
    )
    env.set_launch_score_form = lambda v: setattr(env, "launch_score_form", v)
    env.set_launch_exit_mode = lambda v: setattr(env, "launch_exit_mode", v)
    env.set_landing_qualification = lambda v: setattr(env, "landing_qualification", v)
    actor = torch.nn.Linear(3, 12)
    actor.std = torch.nn.Parameter(torch.ones(12))
    critic = torch.nn.Linear(3, 1)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=0.00017)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=0.00023)
    if continuing:
        for module, optimizer in (
            (actor, actor_optimizer),
            (critic, critic_optimizer),
        ):
            sum(p.square().sum() for p in module.parameters()).backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            actor.std.copy_(torch.linspace(0.1, 0.4, 12))
    config = class_to_dict(cfg)
    return SimpleNamespace(
        env=env,
        cfg=config["runner"],
        actor_cfg=config["actor"],
        critic_cfg=config["critic"],
        alg_cfg=config["algorithm"],
        num_steps_per_env=65536 // env.num_envs,
        it=1000 if continuing else 0,
        tot_timesteps=0,
        num_learning_iterations=1000,
        save_interval=100,
        get_obs_size=lambda names: 47 if names == config["actor"]["obs"] else 51,
        get_action_size=lambda names: 12,
        alg=SimpleNamespace(
            actor=actor,
            critic=critic,
            optimizer=actor_optimizer,
            critic_optimizer=critic_optimizer,
            learning_rate=0.001,
        ),
    )


def checkpoint_state(runner):
    return copy.deepcopy(
        {
            "iter": 1000,
            "actor_state_dict": runner.alg.actor.state_dict(),
            "critic_state_dict": runner.alg.critic.state_dict(),
            "optimizer_state_dict": runner.alg.optimizer.state_dict(),
            "critic_optimizer_state_dict": runner.alg.critic_optimizer.state_dict(),
        }
    )


def audit_fixture(tmp_path, saved_parent, branch="continue"):
    env_cfg, cfg = launcher.build_configs(options(branch), saved_parent)
    expected_env, expected_train = launcher.fresh.runtime_expectations(env_cfg, cfg)
    launcher.fresh.task_registry.convert_frequencies_to_params(env_cfg, cfg)
    cfg.log_dir = str(tmp_path)
    cfg.runner.replay = {"enabled": False}
    runner = fake_runner(env_cfg, cfg, launcher.is_continuation(branch))
    return runner, cfg, expected_env, expected_train


def test_only_fresh_launch_weight_changes_and_parent_defaults_immutable(saved_parent):
    source_before = launcher._source_hashes(launcher.ROOT / "gym/envs")
    parent_before = launcher._source_hashes(saved_parent)
    default_env, default_cfg = (
        launcher.fresh.Go2JumpCfg(),
        launcher.fresh.Go2JumpRunnerCfg(),
    )
    fresh_env, fresh_cfg = launcher.study_configs("fresh_x10", saved_parent)
    expected = class_to_dict(default_cfg)
    expected["critic"]["reward"]["weights"]["jump_launch_velocity"] = 10.0
    assert class_to_dict(fresh_env) == class_to_dict(default_env)
    assert class_to_dict(fresh_cfg) == expected
    cont_env, cont_cfg = launcher.study_configs("continue", saved_parent)
    parent_env, parent_cfg = launcher.load_original_cfgs_from_run(
        "go2jump", saved_parent
    )
    assert class_to_dict(cont_env) == class_to_dict(parent_env)
    assert class_to_dict(cont_cfg) == class_to_dict(parent_cfg)
    assert launcher._source_hashes(saved_parent) == parent_before
    assert launcher._source_hashes(launcher.ROOT / "gym/envs") == source_before


@pytest.mark.parametrize("branch", ["fresh_x10", "continue", "continue_x10"])
def test_budget_and_exact_load_routing(branch_parent, branch):
    saved_parent = branch_parent
    opts = options(branch)
    env, cfg = launcher.build_configs(opts, saved_parent)
    args = launcher.make_setup_args(opts, saved_parent)
    assert env.seed == cfg.seed == 17
    assert env.env.num_envs == 4096
    assert cfg.runner.max_iterations == args.max_iterations == 1000
    assert cfg.runner.save_interval == args.save_interval == 100
    assert args.headless and args.disable_wandb and not args.original_cfg
    assert cfg.runner.resume == args.resume == launcher.is_continuation(branch)
    assert cfg.runner.resume_path is None
    if launcher.is_continuation(branch):
        assert cfg.runner.load_run == args.load_run == saved_parent.name
        assert cfg.runner.checkpoint == args.checkpoint == 1000
    else:
        assert cfg.runner.load_run == cfg.runner.checkpoint == -1
        assert args.load_run is None and args.checkpoint is None


@pytest.mark.parametrize("branch", ["continue", "continue_x10"])
def test_exact_restore_and_lr_alignment_without_sigma_reset(
    tmp_path, branch_parent, branch
):
    runner, cfg, env, train = audit_fixture(tmp_path, branch_parent, branch)
    saved = checkpoint_state(runner)
    sigma = runner.alg.actor.std
    audit = launcher.audit_continuation(runner, cfg, env, train, saved)
    assert all(audit["validated_restoration"].values())
    assert audit["learning_rate_alignment"]["previous_scalar"] == 0.001
    assert runner.alg.learning_rate == 0.00017
    assert runner.alg.critic_optimizer.param_groups[0]["lr"] == 0.00023
    assert runner.alg.actor.std is sigma and sigma.requires_grad
    launcher._require_equal(checkpoint_state(runner), saved, "unchanged")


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
@pytest.mark.parametrize("branch", ["continue", "continue_x10"])
def test_restore_audit_rejects_any_nonexact_tree(tmp_path, branch_parent, branch, key):
    runner, cfg, env, train = audit_fixture(tmp_path, branch_parent, branch)
    saved = checkpoint_state(runner)
    if key == "iter":
        saved[key] = 999
    elif "optimizer" in key:
        saved[key]["state"][0]["exp_avg"].add_(1)
    else:
        saved[key]["weight"].add_(1)
    with pytest.raises(RuntimeError):
        launcher.audit_continuation(runner, cfg, env, train, saved)


@pytest.mark.parametrize("branch", ["fresh_x10", "continue", "continue_x10"])
def test_snapshot_roundtrip_preserves_sources(tmp_path, branch_parent, branch):
    saved_parent = branch_parent
    before_parent = launcher._source_hashes(saved_parent)
    before_defaults = launcher._source_hashes(launcher.ROOT / "gym/envs")
    target = tmp_path / branch
    # Emulate the historical setup's legacy source copy, not today's registry.
    save_original_cfg_to_logs(str(target), str(launcher.ROOT / "gym/envs"))
    # setup writes files/gym/envs, not files/original_cfg; move this fixture there.
    (target / "files/original_cfg/gym").rename(target / "files/gym")
    freeze_legacy_jump_manifest(target / "files/gym/envs", tmp_path)
    launcher.save_study_snapshot(target, branch, saved_parent)
    saved_env, saved_cfg = launcher.load_original_cfgs_from_run("go2jump", target)
    expected_env, expected_cfg = launcher.study_configs(branch, saved_parent)
    assert class_to_dict(saved_env) == class_to_dict(expected_env)
    assert class_to_dict(saved_cfg) == class_to_dict(expected_cfg)
    assert saved_cfg.critic.reward.weights.jump_launch_velocity == (
        1.0 if branch == "continue" else 10.0
    )
    assert launcher._source_hashes(saved_parent) == before_parent
    assert launcher._source_hashes(launcher.ROOT / "gym/envs") == before_defaults


@pytest.mark.parametrize("branch", ["fresh_x10", "continue", "continue_x10"])
@pytest.mark.parametrize("prepare_only", [True, False])
def test_fake_setup_budget_metadata_and_learning_gate(
    tmp_path, monkeypatch, branch_parent, branch, prepare_only
):
    prepared = {}
    parent_configs = launcher.load_original_cfgs_from_run("go2jump", branch_parent)
    continuing = launcher.is_continuation(branch)
    parent_name, parent_hash = (
        (launcher.X10_PARENT_RUN, launcher.X10_PARENT_SHA256)
        if branch == "continue_x10"
        else (launcher.PARENT_RUN, launcher.PARENT_SHA256)
    )
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(
        launcher,
        "load_original_cfgs_from_run",
        lambda *args: copy.deepcopy(parent_configs),
    )

    def setup(args, env_cfg, cfg):
        assert args.resume == cfg.runner.resume == continuing
        if continuing:
            assert args.load_run == cfg.runner.load_run == parent_name
            assert args.checkpoint == cfg.runner.checkpoint == 1000
        launcher.fresh.task_registry.convert_frequencies_to_params(env_cfg, cfg)
        cfg.log_dir = str(tmp_path)
        cfg.runner.replay = {"enabled": False}
        runner = fake_runner(env_cfg, cfg, continuing)
        prepared["runner"] = runner
        prepared["saved"] = checkpoint_state(runner)
        return cfg, runner

    monkeypatch.setattr(launcher.train, "setup", Mock(side_effect=setup))
    learn = Mock()
    monkeypatch.setattr(launcher.train, "train", learn)
    monkeypatch.setattr(launcher, "save_study_snapshot", Mock())
    monkeypatch.setattr(launcher, "original_cfg_source_dir", lambda path: Path(path))
    monkeypatch.setattr(launcher, "_source_hashes", lambda path: {"fixture.py": "sha"})
    hash_mock = Mock(return_value=parent_hash)
    monkeypatch.setattr(launcher, "_sha256", hash_mock)
    load = Mock(side_effect=lambda *args, **kwargs: prepared["saved"])
    monkeypatch.setattr(torch, "load", load)
    command = ["--branch", branch, "--run_name", "unit-v20"]
    if prepare_only:
        command += ["--device", "cpu", "--num_envs", "2", "--prepare-only"]
    launcher.main(command)
    if prepare_only:
        learn.assert_not_called()
    else:
        learn.assert_called_once()
        assert learn.call_args.args[1] is prepared["runner"]
    if continuing:
        load.assert_called_once_with(
            tmp_path / "logs/go2jump" / parent_name / "model_1000.pt",
            map_location="cpu",
            weights_only=True,
        )
    else:
        load.assert_not_called()
    prepared["runner"].env._backend.close.assert_called_once()
    meta = json.loads((tmp_path / "branch_metadata.json").read_text())
    assert meta["study_kind"] == branch and meta["branch"] == "concave_launch"
    assert meta["starting_iteration"] == (1000 if continuing else 0)
    assert meta["additional_updates"] == 1000
    assert meta["final_iteration"] == (2000 if continuing else 1000)
    assert meta["checkpoint_loaded"] == meta["optimizer_restored"] == continuing
    assert meta["sigma_intervention"] is None
    assert meta["prepare_only"] == prepare_only
    assert meta["train_cfg"]["runner"]["resume"] == continuing
    assert meta["active_reward_config"]["weights"]["jump_launch_velocity"] == (
        1.0 if branch == "continue" else 10.0
    )
    if continuing:
        assert meta["parent_sha256"] == parent_hash
        assert meta["parent_run"] == str(tmp_path / "logs/go2jump" / parent_name)
        assert (
            hash_mock.call_args_list[:2]
            == [
                call(tmp_path / "logs/go2jump" / parent_name / "model_1000.pt"),
            ]
            * 2
        )
        assert all(meta["validated_restoration"].values())
    else:
        assert "parent_run" not in meta and "validated_restoration" not in meta
        assert meta["fresh_optimizer_states_empty"]
        assert meta["fresh_initial_sigma"] == [1.0] * 12
    geometry = meta["rollout_geometry"]
    assert geometry["num_envs"] == (2 if prepare_only else 4096)
    assert geometry["policy_steps_per_env"] == (32768 if prepare_only else 16)
    assert geometry["total_transitions"] == 65_536_000
    assert geometry["batch_size"] == 32768 and geometry["max_gradient_steps"] == 24
    assert (
        evaluator.select_launch_score_form(tmp_path)["launch_score_form"] == "concave"
    )
    assert (
        evaluator.select_launch_exit_mode(tmp_path)["launch_exit_mode"]
        == "contact_and_velocity"
    )
    assert (
        evaluator.select_landing_qualification(tmp_path)["landing_qualification"]
        == "valid_launch"
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ["--resume"],
        ["--updates", "999"],
        ["--device", "cpu"],
        ["--num_envs", "2"],
        ["--run_name", ".."],
        ["--parent-run", "other"],
    ],
)
def test_cli_rejects_unapproved_training(arguments):
    with pytest.raises(SystemExit):
        launcher.parse_options(
            ["--branch", "fresh_x10", "--run_name", "unit-v20-invalid", *arguments]
        )


def test_existing_run_label_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    (tmp_path / "logs/go2jump/stamp_unit-v20").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        launcher.parse_options(["--branch", "continue", "--run_name", "unit-v20"])


@pytest.mark.parametrize("branch", ["continue", "continue_x10"])
@pytest.mark.parametrize("wrong_hash", ["wrong", "other_parent"])
def test_wrong_parent_hash_fails_before_setup(
    tmp_path, monkeypatch, branch, wrong_hash
):
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    if wrong_hash == "other_parent":
        wrong_hash = (
            launcher.PARENT_SHA256
            if branch == "continue_x10"
            else launcher.X10_PARENT_SHA256
        )
    monkeypatch.setattr(launcher, "_sha256", lambda path: wrong_hash)
    setup = Mock()
    monkeypatch.setattr(launcher.train, "setup", setup)
    with pytest.raises(RuntimeError, match="parent.sha256"):
        launcher.main(["--branch", branch, "--run_name", "unit-v20"])
    setup.assert_not_called()


@pytest.mark.parametrize("branch", ["continue", "continue_x10"])
def test_parent_weight_is_validated_not_overridden(branch_parent, branch):
    before = launcher._source_hashes(branch_parent)
    env, cfg = launcher.study_configs(branch, branch_parent)
    saved_env, saved_cfg = launcher.load_original_cfgs_from_run(
        "go2jump", branch_parent
    )
    assert class_to_dict(env) == class_to_dict(saved_env)
    assert class_to_dict(cfg) == class_to_dict(saved_cfg)
    weights = cfg.critic.reward.weights
    assert weights.jump_launch_velocity == (10.0 if branch == "continue_x10" else 1.0)
    assert weights.jump_launch_delay == 1.1
    assert weights.jump_ready_progress == 1.0
    assert weights.jump_ready_completion == 5.0
    assert launcher._source_hashes(branch_parent) == before


@pytest.mark.parametrize(
    ("branch", "weight"),
    [
        ("continue", 0.0),
        ("continue", 2.0),
        ("continue", 10.0),
        ("continue_x10", 0.0),
        ("continue_x10", 2.0),
        ("continue_x10", 1.0),
    ],
)
def test_invalid_parent_weight_rejected(branch_parent, branch, weight):
    target = launcher.original_cfg_source_dir(branch_parent) / "go2/go2jump_config.py"
    launcher._rewrite_weights(target, {"jump_launch_velocity": weight})
    before = launcher._source_hashes(branch_parent)
    with pytest.raises(RuntimeError, match="jump_launch_velocity"):
        launcher.study_configs(branch, branch_parent)
    assert launcher._source_hashes(branch_parent) == before


@pytest.mark.parametrize("branch", ["continue", "continue_x10"])
def test_parent_hash_checked_again_after_setup(
    tmp_path, monkeypatch, branch_parent, branch
):
    configs = launcher.load_original_cfgs_from_run("go2jump", branch_parent)
    expected_hash = (
        launcher.X10_PARENT_SHA256
        if branch == "continue_x10"
        else launcher.PARENT_SHA256
    )
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(
        launcher, "_sha256", Mock(side_effect=[expected_hash, "changed"])
    )
    monkeypatch.setattr(launcher, "load_original_cfgs_from_run", lambda *args: configs)
    monkeypatch.setattr(launcher, "original_cfg_source_dir", lambda path: Path(path))
    monkeypatch.setattr(launcher, "_source_hashes", lambda path: {})
    backend = SimpleNamespace(close=Mock())
    runner = SimpleNamespace(env=SimpleNamespace(_backend=backend))
    monkeypatch.setattr(launcher.train, "setup", lambda args, env, cfg: (cfg, runner))
    monkeypatch.setattr(torch, "load", Mock(return_value={}))
    monkeypatch.setattr(launcher, "audit_continuation", Mock(return_value={}))
    learn = Mock()
    monkeypatch.setattr(launcher.train, "train", learn)
    with pytest.raises(RuntimeError, match="parent.sha256.after_load"):
        launcher.main(["--branch", branch, "--run_name", "unit-v21-hash"])
    backend.close.assert_called_once()
    learn.assert_not_called()
    assert not (tmp_path / "branch_metadata.json").exists()
