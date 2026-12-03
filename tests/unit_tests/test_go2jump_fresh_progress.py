"""V25 mocked-runner and source-snapshot oracles; no simulation or learning."""

import json
import shutil
from unittest.mock import Mock

import pytest
import torch

from docs.plans.supplements.jump_controller import evaluate_checkpoint as evaluator
from docs.plans.supplements.jump_controller import train_fresh_progress as launcher
from gym.utils.helpers import class_to_dict

from . import test_go2jump_followup as fixtures
from .go2jump_snapshot_fixtures import freeze_legacy_jump_manifest


def command():
    return ["--run_name", "unit-v25-fresh-progress"]


def setup_source_snapshot(out):
    shutil.copytree(
        launcher.fresh.ROOT / "gym/envs",
        out / "files/gym/envs",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    freeze_legacy_jump_manifest(out / "files/gym/envs", out)


def prepared_runner(options, out):
    env, cfg = launcher.build_configs(options)
    expected_env, expected_train = launcher.fresh.runtime_expectations(env, cfg)
    launcher.fresh.task_registry.convert_frequencies_to_params(env, cfg)
    cfg.log_dir = str(out)
    cfg.runner.replay = {"enabled": False}
    runner = fixtures.fake_runner(env, cfg)
    runner.env.set_launch_reward_accounting = lambda v: setattr(
        runner.env, "launch_reward_accounting", v
    )
    return runner, cfg, expected_env, expected_train


def test_configs_and_snapshot_only_override_weight(tmp_path):
    fresh, followup = launcher.fresh, launcher.followup
    default_env, default_cfg = fresh.Go2JumpCfg(), fresh.Go2JumpRunnerCfg()
    source_before = fresh._source_hashes(fresh.ROOT / "gym/envs")
    parent = tmp_path / "unrelated-parent"
    followup.save_original_cfg_to_logs(str(parent), str(fresh.ROOT / "gym/envs"))
    parent_before = fresh._source_hashes(parent)
    options = launcher.parse_options(command())
    env, cfg = launcher.build_configs(options)
    baseline_env, baseline_cfg = fresh.build_fresh_configs(options)
    expected = class_to_dict(baseline_cfg)
    expected["critic"]["reward"]["weights"]["jump_launch_velocity"] = 10.0
    assert class_to_dict(env) == class_to_dict(baseline_env)
    assert class_to_dict(cfg) == expected
    assert cfg.seed == env.seed == 17
    args = launcher.make_setup_args(options)
    assert cfg.runner.max_iterations == args.max_iterations == 1000
    assert cfg.runner.save_interval == args.save_interval == 100
    assert cfg.runner.resume is args.resume is False
    assert cfg.runner.load_run == cfg.runner.checkpoint == -1
    assert cfg.runner.resume_path is None
    assert args.load_run is args.checkpoint is None
    assert not args.original_cfg and args.headless and args.disable_wandb
    assert env.env.num_envs == 4096
    out = tmp_path / "new-run"
    setup_source_snapshot(out)
    current_before = fresh._source_hashes(out / "files/gym/envs")
    launcher.save_study_snapshot(out)
    saved_env, saved_cfg = followup.load_original_cfgs_from_run("go2jump", out)
    raw = class_to_dict(default_cfg)
    raw["critic"]["reward"]["weights"]["jump_launch_velocity"] = 10.0
    assert class_to_dict(saved_cfg) == raw
    assert class_to_dict(saved_env) == class_to_dict(default_env)
    assert fresh._source_hashes(fresh.ROOT / "gym/envs") == source_before
    assert fresh._source_hashes(parent) == parent_before
    assert fresh._source_hashes(out / "files/gym/envs") == current_before
    assert fresh.Go2JumpRunnerCfg().critic.reward.weights.jump_launch_velocity == 1.0
    assert fresh.SELECTORS == followup.SELECTORS
    assert "launch_reward_accounting" not in fresh.SELECTORS
    assert fresh.WEIGHTS["jump_launch_velocity"] == 1.0


@pytest.mark.parametrize("prepare_only", [False, True])
def test_mocked_main_fresh_audit_selectors_budget_and_metadata(
    tmp_path, monkeypatch, prepare_only
):
    out = tmp_path / "run"
    out.mkdir()
    captured = {}

    def setup(args, env, cfg):
        assert not args.resume and not cfg.runner.resume
        assert args.checkpoint is args.load_run is None
        assert cfg.runner.checkpoint == cfg.runner.load_run == -1
        launcher.fresh.task_registry.convert_frequencies_to_params(env, cfg)
        cfg.log_dir = str(out)
        cfg.runner.replay = {"enabled": False}
        setup_source_snapshot(out)
        runner = fixtures.fake_runner(env, cfg)
        runner.env.set_launch_reward_accounting = lambda v: setattr(
            runner.env, "launch_reward_accounting", v
        )
        captured["runner"] = runner
        return cfg, runner

    def learn(cfg, runner):
        assert runner.it == runner.tot_timesteps == 0
        assert runner.num_learning_iterations == 1000
        assert runner.env.launch_reward_accounting == "best_progress"
        assert runner.env.launch_score_form == "concave"
        assert runner.env.launch_exit_mode == "contact_and_velocity"
        assert runner.env.landing_qualification == "valid_launch"
        assert (out / "branch_metadata.json").exists()

    monkeypatch.setattr(launcher.fresh.train, "setup", setup)
    train = Mock(side_effect=learn)
    monkeypatch.setattr(launcher.fresh.train, "train", train)
    load = Mock(side_effect=AssertionError("Fresh run must not load a checkpoint"))
    monkeypatch.setattr(torch, "load", load)
    cmd = command()
    if prepare_only:
        cmd += ["--prepare-only", "--device", "cpu", "--num_envs", "2"]
    launcher.main(cmd)
    load.assert_not_called()
    assert train.call_count == (0 if prepare_only else 1)
    captured["runner"].env._backend.close.assert_called_once()
    meta = json.loads((out / "branch_metadata.json").read_text())
    assert meta["study_kind"] == "fresh_launch_progress"
    assert meta["branch"] == "concave_launch"
    assert meta["starting_iteration"] == meta["starting_timesteps"] == 0
    assert meta["additional_updates"] == meta["final_iteration"] == 1000
    assert meta["prepare_only"] is prepare_only
    assert not meta["checkpoint_loaded"] and not meta["optimizer_restored"]
    assert meta["fresh_optimizer_states_empty"]
    assert meta["fresh_initial_sigma"] == [1.0] * 12
    assert meta["sigma_intervention"] is None
    assert not any(key.startswith("parent") for key in meta)
    assert "validated_restoration" not in meta
    assert meta["active_reward_config"]["weights"]["jump_launch_velocity"] == 10.0
    for key, value in launcher.SELECTORS.items():
        assert meta[key] == value
    geometry = meta["rollout_geometry"]
    assert geometry["num_envs"] == (2 if prepare_only else 4096)
    assert captured["runner"].num_steps_per_env == (32768 if prepare_only else 16)
    assert geometry["total_transitions"] == 65_536_000
    assert meta["snapshot_source_hashes"] and meta["launcher_sha256"]
    assert set(meta["active_source_hashes"]) == {"gym", "learning", "scripts"}
    assert evaluator.select_launch_reward_accounting(out)[
        "launch_reward_accounting"
    ] == ("best_progress")


@pytest.mark.parametrize(
    "corruption",
    [
        "iteration",
        "timesteps",
        "resume",
        "checkpoint",
        "actor_optimizer",
        "critic_optimizer",
        "sigma",
        "weight",
        "budget",
        "accounting",
        "score",
    ],
)
def test_audit_rejects_nonfresh_or_wrong_runtime_state(tmp_path, corruption):
    options = launcher.parse_options(command())
    runner, cfg, expected_env, expected_train = prepared_runner(options, tmp_path)
    if corruption == "iteration":
        runner.it = 1000
    elif corruption == "timesteps":
        runner.tot_timesteps = 1
    elif corruption == "resume":
        runner.cfg["resume"] = True
    elif corruption == "checkpoint":
        runner.cfg["checkpoint"] = 1000
    elif corruption in ("actor_optimizer", "critic_optimizer"):
        module, optimizer = (
            (runner.alg.actor, runner.alg.optimizer)
            if corruption == "actor_optimizer"
            else (runner.alg.critic, runner.alg.critic_optimizer)
        )
        sum(p.square().sum() for p in module.parameters()).backward()
        optimizer.step()
    elif corruption == "sigma":
        runner.alg.actor.std.requires_grad_(False)
    elif corruption == "weight":
        runner.critic_cfg["reward"]["weights"]["jump_launch_velocity"] = 1.0
    elif corruption == "budget":
        runner.num_learning_iterations = 2000
    elif corruption == "accounting":
        runner.env.launch_reward_accounting = "integrated"
        runner.env.set_launch_reward_accounting = lambda v: None
    elif corruption == "score":
        runner.env.launch_score_form = "quadratic"
        runner.env.set_launch_score_form = lambda v: None
    with pytest.raises(RuntimeError):
        launcher.audit_runner(runner, cfg, expected_env, expected_train, options)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--checkpoint", "1000"],
        ["--resume"],
        ["--parent-run", "other"],
        ["--original_cfg"],
        ["--max_iterations", "2000"],
        ["--branch", "continue"],
        ["--device", "cpu"],
        ["--num_envs", "2"],
        ["--run_name", "../escape"],
    ],
)
def test_cli_rejects_unapproved_inputs(arguments):
    with pytest.raises(SystemExit):
        launcher.parse_options(command() + arguments)


def test_unique_required_run_label(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    (tmp_path / "logs/go2jump/Dec01_unit-v25-fresh-progress").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        launcher.parse_options(command())
    with pytest.raises(SystemExit):
        launcher.parse_options([])


@pytest.mark.parametrize("mode", [None, "integrated", "typo", 1, [], {}])
def test_evaluator_requires_explicit_fresh_progress_accounting(tmp_path, mode):
    meta = {
        "study_kind": launcher.STUDY_KIND,
        "branch": "concave_launch",
        **launcher.fresh.SELECTORS,
    }
    if mode is not None:
        meta["launch_reward_accounting"] = mode
    (tmp_path / "branch_metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        evaluator.select_launch_reward_accounting(tmp_path)


def test_evaluator_restores_fresh_selectors_before_reset(tmp_path):
    meta = {
        "study_kind": launcher.STUDY_KIND,
        "branch": "concave_launch",
        **launcher.SELECTORS,
    }
    (tmp_path / "branch_metadata.json").write_text(json.dumps(meta))
    options = launcher.parse_options(command())
    runner, _, _, _ = prepared_runner(options, tmp_path)
    evaluator.restore_launch_runtime(
        runner.env,
        evaluator.select_launch_score_form(tmp_path),
        evaluator.select_launch_exit_mode(tmp_path),
        evaluator.select_landing_qualification(tmp_path),
        evaluator.select_launch_reward_accounting(tmp_path),
    )
    # The evaluator invokes this restoration before constructing its runner and
    # before evaluate_case can reset an event; inspect the reset boundary here.
    assert runner.env.launch_score_form == "concave"
    assert runner.env.launch_exit_mode == "contact_and_velocity"
    assert runner.env.landing_qualification == "valid_launch"
    assert runner.env.launch_reward_accounting == "best_progress"


def test_failed_startup_audit_closes_without_learning(tmp_path, monkeypatch):
    options = launcher.parse_options(command())
    runner, cfg, _, _ = prepared_runner(options, tmp_path)
    runner.it = 1000
    monkeypatch.setattr(launcher.fresh.train, "setup", lambda *a: (cfg, runner))
    train = Mock()
    monkeypatch.setattr(launcher.fresh.train, "train", train)
    with pytest.raises(RuntimeError, match="starting_iteration"):
        launcher.main(command())
    train.assert_not_called()
    runner.env._backend.close.assert_called_once()
    assert not (tmp_path / "branch_metadata.json").exists()
