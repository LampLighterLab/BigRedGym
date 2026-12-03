"""V19 launcher wiring only: no simulation, setup, PPO updates, or quality claim."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from docs.plans.supplements.jump_controller import evaluate_checkpoint as evaluator
from docs.plans.supplements.jump_controller import train_fresh_concave as launcher
from gym.utils.helpers import class_to_dict
from gym.utils.logging_and_saving.local_code_save_helper import (
    save_original_cfg_to_logs,
)

from .go2jump_snapshot_fixtures import freeze_legacy_jump_manifest


def options(**overrides):
    return SimpleNamespace(
        **{
            "device": "cuda:0",
            "num_envs": 4096,
            "max_iterations": 1000,
            "run_name": "unit-fresh-v19",
            "prepare_only": False,
            **overrides,
        }
    )


def fake_runner(env_cfg, train_cfg):
    """Already constructed runner boundary, not a simulator or runner constructor."""
    env_cfg.push_interval = torch.ceil(
        torch.tensor(env_cfg.push_robots.interval_s / env_cfg.control.ctrl_dt)
    ).item()
    env = SimpleNamespace(
        cfg=env_cfg,
        num_envs=env_cfg.env.num_envs,
        dt=env_cfg.control.ctrl_dt,
        _backend=SimpleNamespace(close=Mock()),
    )
    env.set_launch_score_form = lambda value: setattr(env, "launch_score_form", value)
    env.set_launch_exit_mode = lambda value: setattr(env, "launch_exit_mode", value)
    env.set_landing_qualification = lambda value: setattr(
        env, "landing_qualification", value
    )
    config = class_to_dict(train_cfg)

    def optimizer():
        return SimpleNamespace(state_dict=lambda: {"state": {}})

    return SimpleNamespace(
        env=env,
        cfg=config["runner"],
        actor_cfg=config["actor"],
        critic_cfg=config["critic"],
        alg_cfg=config["algorithm"],
        num_steps_per_env=65536 // env.num_envs,
        it=0,
        tot_timesteps=0,
        num_learning_iterations=train_cfg.runner.max_iterations,
        save_interval=100,
        get_obs_size=lambda names: 47 if names == config["actor"]["obs"] else 51,
        get_action_size=lambda names: 12,
        alg=SimpleNamespace(
            actor=SimpleNamespace(std=torch.nn.Parameter(torch.ones(12))),
            optimizer=optimizer(),
            critic_optimizer=optimizer(),
        ),
    )


def audit_fixture(tmp_path, opts):
    env_cfg, cfg = launcher.build_fresh_configs(opts)
    expected_env, expected_train = launcher.runtime_expectations(env_cfg, cfg)
    launcher.task_registry.convert_frequencies_to_params(env_cfg, cfg)
    cfg.log_dir = str(tmp_path)
    cfg.runner.replay = {"enabled": False}
    runner = fake_runner(env_cfg, cfg)
    return runner, cfg, expected_env, expected_train


def test_historical_legacy_config_defaults_and_no_resume():
    env_cfg, cfg = launcher.build_fresh_configs(options())
    assert env_cfg.seed == cfg.seed == 17
    assert env_cfg.env.num_envs == 4096
    assert cfg.runner.resume is False
    assert cfg.runner.load_run == cfg.runner.checkpoint == -1
    assert cfg.runner.resume_path is None
    assert cfg.runner.max_iterations == 1000
    assert cfg.runner.save_interval == 100
    for key, value in launcher.ALGORITHM.items():
        assert class_to_dict(cfg.algorithm)[key] == value
    for key, value in launcher.WEIGHTS.items():
        assert class_to_dict(cfg.critic.reward.weights)[key] == value
    args = launcher.make_setup_args(options())
    assert not args.resume and not args.original_cfg
    assert args.load_run is None and args.checkpoint is None
    assert args.headless and args.disable_wandb


def test_runtime_selectors_and_fresh_geometry(tmp_path):
    opts = options()
    runner, cfg, expected_env, expected_train = audit_fixture(tmp_path, opts)
    geometry, sigma = launcher.audit_fresh_runner(
        runner, cfg, expected_env, expected_train, opts
    )
    assert runner.env.launch_score_form == "concave"
    assert runner.env.launch_exit_mode == "contact_and_velocity"
    assert runner.env.landing_qualification == "valid_launch"
    assert sigma == [1.0] * 12
    assert geometry["policy_steps_per_env"] == 16
    assert geometry["horizon_s"] == 0.32
    assert geometry["total_transitions"] == 65_536_000


@pytest.mark.parametrize(
    "violation", ["iteration", "optimizer", "sigma", "shape", "weight"]
)
def test_audit_rejects_nonfresh_or_wrong_runtime(tmp_path, violation):
    opts = options()
    runner, cfg, expected_env, expected_train = audit_fixture(tmp_path, opts)
    if violation == "iteration":
        runner.it = 600
    elif violation == "optimizer":
        runner.alg.optimizer.state_dict = lambda: {"state": {0: {"step": 600}}}
    elif violation == "sigma":
        with torch.no_grad():
            runner.alg.actor.std.fill_(0.05)
    elif violation == "shape":
        runner.get_action_size = lambda names: 13
    else:
        runner.critic_cfg["reward"]["weights"]["jump_launch_delay"] = 0.1
    with pytest.raises(RuntimeError):
        launcher.audit_fresh_runner(runner, cfg, expected_env, expected_train, opts)


def test_prepare_only_keeps_budget_and_records_actual_geometry(tmp_path, monkeypatch):
    prepared = {}

    def setup(args, env_cfg, cfg):
        assert args.resume is False and cfg.runner.resume is False
        assert args.original_cfg is False
        launcher.task_registry.convert_frequencies_to_params(env_cfg, cfg)
        cfg.log_dir = str(tmp_path)
        cfg.runner.replay = {"enabled": False}
        runner = fake_runner(env_cfg, cfg)
        prepared["runner"] = runner
        return cfg, runner

    monkeypatch.setattr(launcher.train, "setup", Mock(side_effect=setup))
    learn = Mock()
    monkeypatch.setattr(launcher.train, "train", learn)
    monkeypatch.setattr(launcher, "audit_current_snapshot", Mock())
    monkeypatch.setattr(launcher, "_source_hashes", lambda path: {"fixture.py": "hash"})
    monkeypatch.setattr(launcher, "original_cfg_source_dir", lambda path: tmp_path)
    load = Mock(side_effect=AssertionError("Fresh study must never load a checkpoint"))
    monkeypatch.setattr(torch, "load", load)
    command = [
        "--device",
        "cpu",
        "--num_envs",
        "2",
        "--prepare-only",
        "--run_name",
        "unit-fresh-v19-prepare",
    ]
    launcher.main(command)
    learn.assert_not_called()
    load.assert_not_called()
    prepared["runner"].env._backend.close.assert_called_once()
    metadata = json.loads((tmp_path / "branch_metadata.json").read_text())
    assert metadata["study_kind"] == "fresh"
    assert metadata["starting_iteration"] == 0
    assert metadata["additional_updates"] == metadata["final_iteration"] == 1000
    assert metadata["fresh_initial_sigma"] == [1.0] * 12
    assert metadata["checkpoint_loaded"] is False
    assert metadata["optimizer_restored"] is False
    assert "validated_restoration" not in metadata and "parent_run" not in metadata
    geometry = metadata["rollout_geometry"]
    assert geometry["num_envs"] == 2
    assert geometry["policy_steps_per_env"] == 32768
    assert geometry["horizon_s"] == 655.36
    assert geometry["total_transitions"] == 65_536_000
    assert metadata["train_cfg"]["runner"]["resume"] is False
    assert "--prepare-only" in metadata["command"]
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
        ["--checkpoint", "600"],
        ["--device", "cpu"],
        ["--num_envs", "2"],
        ["--max_iterations", "0"],
        ["--run_name", ".."],
    ],
)
def test_unapproved_arguments_fail_before_setup(arguments):
    with pytest.raises(SystemExit):
        launcher.parse_options(["--run_name", "unit-fresh-v19-invalid", *arguments])


def test_existing_label_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    (tmp_path / "logs/go2jump/stamp_unit-fresh-v19").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        launcher.parse_options(["--run_name", "unit-fresh-v19"])


def test_historical_legacy_snapshot_roundtrip_unchanged_defaults(tmp_path):
    # Source-copy fixture only: no train.setup, environment build, or learning.
    save_original_cfg_to_logs(str(tmp_path), str(launcher.ROOT / "gym/envs"))
    freeze_legacy_jump_manifest(launcher.original_cfg_source_dir(tmp_path), tmp_path)
    launcher.audit_current_snapshot(tmp_path)
    saved_env, saved_train = launcher.load_original_cfgs_from_run("go2jump", tmp_path)
    assert class_to_dict(saved_env) == class_to_dict(launcher.Go2JumpCfg())
    assert class_to_dict(saved_train) == class_to_dict(launcher.Go2JumpRunnerCfg())


def test_training_selects_before_learn_and_closes_on_failure(tmp_path, monkeypatch):
    opts = options()
    runner, cfg, _, _ = audit_fixture(tmp_path, opts)
    monkeypatch.setattr(launcher, "parse_options", lambda argv: opts)
    monkeypatch.setattr(launcher.train, "setup", lambda *args: (cfg, runner))
    monkeypatch.setattr(launcher, "audit_current_snapshot", Mock())
    monkeypatch.setattr(launcher, "_source_hashes", lambda path: {})
    monkeypatch.setattr(
        launcher, "original_cfg_source_dir", lambda path: Path(tmp_path)
    )

    def learn(config, active_runner):
        assert active_runner.env.launch_score_form == "concave"
        assert active_runner.env.launch_exit_mode == "contact_and_velocity"
        assert active_runner.env.landing_qualification == "valid_launch"
        assert active_runner.it == 0
        assert (
            json.loads((tmp_path / "branch_metadata.json").read_text())[
                "final_iteration"
            ]
            == 1000
        )
        raise RuntimeError("mock learning failure")

    monkeypatch.setattr(launcher.train, "train", learn)
    with pytest.raises(RuntimeError, match="mock learning failure"):
        launcher.main([])
    runner.env._backend.close.assert_called_once()
