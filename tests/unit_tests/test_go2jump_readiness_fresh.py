"""V36 mocked startup/config/trigger/snapshot oracles: no simulator or PPO."""

import copy
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from docs.plans.supplements.jump_controller import (
    train_scheduled_trigger_readiness as launcher,
)
from gym.envs.go2.go2jump_config import (
    Go2JumpAlignedCfg,
    Go2JumpAlignedRunnerCfg,
)
from gym.utils.helpers import class_to_dict
from gym.utils.logging_and_saving.local_code_save_helper import (
    save_original_cfg_to_logs,
)


RUN_NAME = "unit-v36-scheduled-trigger"


def command():
    return ["--run_name", RUN_NAME]


def install_trigger_api(task, mode="permissive", *, sticky=True):
    """Mock the separate core-owned trigger selector/property contract."""
    task.scheduled_training_trigger = mode

    def select(value):
        if value != launcher.TRIGGER_MODE:
            raise ValueError("unsupported scheduled training trigger")
        if sticky:
            task.scheduled_training_trigger = value
        task.armed_with = value

    task.set_scheduled_training_trigger = select
    return task


def fake_setup(out, env, cfg):
    """Model the post-setup boundary, never construct an environment or PPO."""
    launcher.train.task_registry.convert_frequencies_to_params(env, cfg)
    env.push_interval = math.ceil(env.push_robots.interval_s / env.control.ctrl_dt)
    cfg.log_dir = str(out)
    cfg.runner.replay = {"enabled": False}
    configs = class_to_dict(cfg)
    task = SimpleNamespace(
        cfg=env,
        num_envs=env.env.num_envs,
        dt=env.control.ctrl_dt,
        _backend=SimpleNamespace(close=Mock()),
        **launcher.SELECTORS,
    )
    install_trigger_api(task)
    sigma = torch.nn.Parameter(torch.ones(12))
    critic_parameter = torch.nn.Parameter(torch.ones(1))
    return SimpleNamespace(
        env=task,
        cfg=configs["runner"],
        actor_cfg=configs["actor"],
        critic_cfg=configs["critic"],
        alg_cfg=configs["algorithm"],
        num_steps_per_env=cfg.algorithm.rollout_size // task.num_envs,
        it=0,
        tot_timesteps=0,
        num_learning_iterations=cfg.runner.max_iterations,
        save_interval=cfg.runner.save_interval,
        get_obs_size=lambda names: 47 if names == configs["actor"]["obs"] else 51,
        get_action_size=lambda names: 12,
        alg=SimpleNamespace(
            actor=SimpleNamespace(std=sigma),
            optimizer=torch.optim.Adam([sigma]),
            critic_optimizer=torch.optim.Adam([critic_parameter]),
        ),
    )


def prepared_runner(out):
    options = launcher.parse_options(command())
    env, cfg = launcher.build_configs(options)
    expected_env, expected_train = launcher.fresh.runtime_expectations(env, cfg)
    return (fake_setup(out, env, cfg), cfg, expected_env, expected_train, options)


def test_aligned_configs_preserve_all_nonruntime_settings():
    options = launcher.parse_options(command())
    env, cfg = launcher.build_configs(options)
    baseline_env = Go2JumpAlignedCfg()
    baseline_cfg = Go2JumpAlignedRunnerCfg()
    baseline_env.seed = baseline_cfg.seed = 17
    for name, value in launcher.FRESH_FLAGS.items():
        setattr(baseline_cfg.runner, name, value)
    baseline_cfg.runner.device = options.device
    baseline_cfg.runner.max_iterations = 1000
    baseline_cfg.runner.save_interval = 100
    baseline_cfg.runner.run_name = options.run_name
    assert class_to_dict(env) == class_to_dict(baseline_env)
    assert class_to_dict(cfg) == class_to_dict(baseline_cfg)
    assert env.env.num_envs == 2048
    assert env.jump.controller_contract == "deploy_v1"
    assert env.jump.goal_height_range == [0.45, 0.65]
    assert env.jump.standing_height == 0.319
    assert env.jump.stable_height_tolerance == 0.04
    assert env.jump.auto_trigger_delay == 0.3
    assert env.jump.auto_wait_range == [0.0, 1.0]
    assert cfg.critic.reward.weights.jump_touchdown_stability == 5.0
    assert cfg.critic.reward.weights.jump_launch_velocity == 10.0
    assert cfg.algorithm.rollout_size == 65536
    assert cfg.algorithm.batch_size == 32768
    assert cfg.algorithm.max_gradient_steps == 24
    args = launcher.make_setup_args(options)
    assert args.seed == 17
    assert args.device == "cuda:0"
    assert args.num_envs == 2048
    assert args.max_iterations == 1000 and args.save_interval == 100
    assert args.resume is args.original_cfg is False
    assert args.load_run is args.checkpoint is None
    assert args.headless and args.disable_wandb


def test_pinned_selectors_weights_and_gates():
    assert launcher.SELECTORS == {
        "launch_score_form": "concave",
        "launch_exit_mode": "contact_and_velocity",
        "landing_qualification": "valid_launch",
        "launch_reward_accounting": "best_progress",
    }
    assert launcher.WEIGHTS == {
        "jump_ready_progress": 1.0,
        "jump_ready_completion": 5.0,
        "jump_launch_velocity": 10.0,
        "jump_launch_delay": 1.1,
        "jump_touchdown_stability": 5.0,
    }
    assert launcher.HEIGHT_GATE == {
        "standing_height": 0.319,
        "stable_height_tolerance": 0.04,
    }
    assert launcher.TRIGGER_GATE == {
        "auto_trigger_delay": 0.3,
        "auto_wait_range": [0.0, 1.0],
    }


def test_trigger_contract_is_exact_and_ungated_for_deployment():
    assert launcher.TRIGGER_CONTRACT == {
        "mode": "ready_or_terminate",
        "scheduled_delay_s": 0.3,
        "wait_range_s": [0.0, 1.0],
        "failure_outcome": 4,
        "failure_is_terminal": True,
        "failure_is_timeout": False,
        "failure_added_penalty": 0.0,
        "readiness_predicate": "current_ready_predicate",
        "deployment_manual_triggers_gated": False,
    }
    assert launcher.STUDY_KIND == "scheduled_trigger_readiness_fresh"
    assert launcher.STUDY_IDENTIFIER == "v36_scheduled_trigger_readiness_fresh"


def test_aligned_snapshot_roundtrip_is_read_only(tmp_path):
    before = launcher._source_hashes(launcher.ROOT / "gym/envs")
    save_original_cfg_to_logs(str(tmp_path), str(launcher.ROOT / "gym/envs"))
    snapshot_before = launcher._source_hashes(tmp_path)
    launcher.fresh.audit_current_snapshot(tmp_path)
    saved_env, saved_cfg = launcher.fresh.load_original_cfgs_from_run(
        "go2jump", tmp_path
    )
    assert type(saved_env).__name__ == "Go2JumpAlignedCfg"
    assert type(saved_cfg).__name__ == "Go2JumpAlignedRunnerCfg"
    assert saved_cfg.critic.reward.weights.jump_touchdown_stability == 5.0
    assert saved_env.jump.standing_height == 0.319
    assert launcher._source_hashes(tmp_path) == snapshot_before
    assert launcher._source_hashes(launcher.ROOT / "gym/envs") == before


def test_snapshot_rejects_legacy_registration(tmp_path):
    save_original_cfg_to_logs(str(tmp_path), str(launcher.ROOT / "gym/envs"))
    manifest = launcher.original_cfg_source_dir(tmp_path) / "__init__.py"
    source = manifest.read_text().replace(
        '["Go2Jump", "Go2JumpAlignedCfg", "Go2JumpAlignedRunnerCfg"]',
        '["Go2Jump", "Go2JumpCfg", "Go2JumpRunnerCfg"]',
    )
    manifest.write_text(source)
    with pytest.raises(RuntimeError, match="snapshot.env"):
        launcher.fresh.audit_current_snapshot(tmp_path)


@pytest.mark.parametrize(
    "old,new",
    [
        ("standing_height = 0.319", "standing_height = 0.32"),
        ("stable_height_tolerance = 0.04", "stable_height_tolerance = 0.05"),
        ("auto_trigger_delay = 0.3", "auto_trigger_delay = 0.4"),
        ("auto_wait_range = [0.0, 1.0]", "auto_wait_range = [0.0, 0.5]"),
    ],
)
def test_snapshot_rejects_changed_gate_fields(tmp_path, old, new):
    save_original_cfg_to_logs(str(tmp_path), str(launcher.ROOT / "gym/envs"))
    config = launcher.original_cfg_source_dir(tmp_path) / "go2/go2jump_config.py"
    source = config.read_text()
    assert old in source
    config.write_text(source.replace(old, new))
    with pytest.raises(RuntimeError, match="snapshot.env"):
        launcher.fresh.audit_current_snapshot(tmp_path)


@pytest.mark.parametrize("prepare_only", [False, True])
def test_mocked_main_metadata_and_fresh_state(tmp_path, monkeypatch, prepare_only):
    captured = {}

    def setup(args, env, cfg):
        assert args.resume is cfg.runner.resume is False
        assert cfg.runner.load_run == cfg.runner.checkpoint == -1
        assert cfg.runner.resume_path is None
        assert args.load_run is args.checkpoint is None
        assert env.jump.controller_contract == "deploy_v1"
        runner = fake_setup(tmp_path, env, cfg)
        save_original_cfg_to_logs(str(tmp_path), str(launcher.ROOT / "gym/envs"))
        captured["runner"] = runner
        return cfg, runner

    def learn(cfg, runner):
        assert runner.it == runner.tot_timesteps == 0
        assert runner.env.scheduled_training_trigger == "ready_or_terminate"
        assert runner.env.armed_with == "ready_or_terminate"
        assert runner.env.launch_reward_accounting == "best_progress"
        assert runner.num_learning_iterations == 1000
        assert (tmp_path / "branch_metadata.json").is_file()

    monkeypatch.setattr(launcher.train, "setup", setup)
    train = Mock(side_effect=learn)
    monkeypatch.setattr(launcher.train, "train", train)
    load = Mock(side_effect=AssertionError("Fresh study cannot load a checkpoint"))
    monkeypatch.setattr(torch, "load", load)
    cmd = command()
    if prepare_only:
        cmd += ["--prepare-only", "--device", "cpu", "--num_envs", "2"]
    launcher.main(cmd)
    load.assert_not_called()
    assert train.call_count == (0 if prepare_only else 1)
    captured["runner"].env._backend.close.assert_called_once()
    meta = json.loads((tmp_path / "branch_metadata.json").read_text())
    assert meta["study_kind"] == "scheduled_trigger_readiness_fresh"
    assert meta["study_identifier"] == "v36_scheduled_trigger_readiness_fresh"
    assert meta["branch"] == "concave_launch"
    assert meta["scheduled_training_trigger"] == "ready_or_terminate"
    assert meta["scheduled_trigger_contract"] == launcher.TRIGGER_CONTRACT
    assert meta["height_gate"] == launcher.HEIGHT_GATE
    assert meta["trigger_gate"] == launcher.TRIGGER_GATE
    assert meta["starting_iteration"] == meta["starting_timesteps"] == 0
    assert meta["additional_updates"] == meta["final_iteration"] == 1000
    assert meta["prepare_only"] is prepare_only
    assert meta["checkpoint_loaded"] is meta["optimizer_restored"] is False
    assert meta["fresh_optimizer_states_empty"]
    assert meta["fresh_initial_sigma"] == [1.0] * 12
    assert meta["sigma_intervention"] is None
    assert "validated_restoration" not in meta
    assert not any(key.startswith("parent") for key in meta)
    assert meta["study_settings"]["goal_height_range"] == [0.45, 0.65]
    assert meta["active_reward_config"]["weights"]["jump_touchdown_stability"] == 5.0
    assert meta["study_settings"]["simulation_gain_exception"]
    assert meta["study_settings"]["safety_gain_caveat"] == launcher.SAFETY_GAIN_CAVEAT
    for key, expected in launcher.SELECTORS.items():
        assert meta[key] == expected
    geometry = meta["rollout_geometry"]
    assert geometry["num_envs"] == (2 if prepare_only else 2048)
    assert geometry["policy_steps_per_env"] == (32768 if prepare_only else 32)
    assert geometry["control_dt_s"] == 0.01
    assert geometry["horizon_s"] == (327.68 if prepare_only else 0.32)
    assert geometry["transitions_per_update"] == 65536
    assert geometry["total_transitions"] == 65_536_000
    assert geometry["batch_size"] == 32768 and geometry["max_gradient_steps"] == 24
    assert meta["train_cfg"]["algorithm"]["gamma"] == 0.995
    assert meta["train_cfg"]["algorithm"]["lam"] == 0.975
    assert meta["snapshot_source_hashes"] and meta["launcher_sha256"]
    assert set(meta["active_source_hashes"]) == {"gym", "learning", "scripts"}
    assert RUN_NAME in meta["command"]


@pytest.mark.parametrize(
    "corruption",
    [
        "iteration",
        "timesteps",
        "resume",
        "load_run",
        "checkpoint",
        "resume_path",
        "actor_optimizer",
        "critic_optimizer",
        "sigma_value",
        "sigma_frozen",
        "sigma_shape",
        "sigma_nan",
        "weight",
        "budget",
        "actor_obs",
        "critic_obs",
        "actions",
        "geometry",
        "gamma",
        "lam",
        "height",
        "height_tolerance",
        "trigger_delay",
        "trigger_wait",
        "goal_range",
        *launcher.SELECTORS,
    ],
)
def test_audit_rejects_nonfresh_and_wrong_runtime_state(tmp_path, corruption):
    runner, cfg, expected_env, expected_train, options = prepared_runner(tmp_path)
    if corruption == "iteration":
        runner.it = 1000
    elif corruption == "timesteps":
        runner.tot_timesteps = 1
    elif corruption in launcher.FRESH_FLAGS:
        runner.cfg[corruption] = True if corruption == "resume" else "parent"
    elif corruption in ("actor_optimizer", "critic_optimizer"):
        optimizer = (
            runner.alg.optimizer
            if corruption == "actor_optimizer"
            else runner.alg.critic_optimizer
        )
        sum(p.square().sum() for p in optimizer.param_groups[0]["params"]).backward()
        optimizer.step()
    elif corruption == "sigma_value":
        runner.alg.actor.std.data.fill_(0.05)
    elif corruption == "sigma_nan":
        runner.alg.actor.std.data.fill_(float("nan"))
    elif corruption == "sigma_frozen":
        runner.alg.actor.std.requires_grad_(False)
    elif corruption == "sigma_shape":
        runner.alg.actor.std = torch.nn.Parameter(torch.ones(11))
    elif corruption == "weight":
        runner.critic_cfg["reward"]["weights"]["jump_touchdown_stability"] = 0.0
    elif corruption == "budget":
        runner.num_learning_iterations = 2000
    elif corruption in ("actor_obs", "critic_obs"):
        runner.get_obs_size = lambda names: 48
    elif corruption == "actions":
        runner.get_action_size = lambda names: 13
    elif corruption == "geometry":
        runner.num_steps_per_env = 16
    elif corruption in ("gamma", "lam"):
        runner.alg_cfg[corruption] = float("nan")
    elif corruption == "height":
        runner.env.cfg.jump.standing_height = 0.32
    elif corruption == "height_tolerance":
        runner.env.cfg.jump.stable_height_tolerance = 0.05
    elif corruption == "trigger_delay":
        runner.env.cfg.jump.auto_trigger_delay = 0.4
    elif corruption == "trigger_wait":
        runner.env.cfg.jump.auto_wait_range = [0.0, 0.5]
    elif corruption == "goal_range":
        runner.env.cfg.jump.goal_height_range = [0.45, 0.60]
    else:
        setattr(runner.env, corruption, "wrong-selector")
    with pytest.raises(RuntimeError):
        launcher.audit_runner(runner, cfg, expected_env, expected_train, options)


def test_arm_scheduled_trigger_requires_core_api():
    with pytest.raises(AttributeError, match="set_scheduled_training_trigger"):
        launcher.arm_scheduled_trigger(SimpleNamespace())


def test_arm_scheduled_trigger_rejects_unhonored_mode():
    env = SimpleNamespace(
        scheduled_training_trigger="permissive",
        set_scheduled_training_trigger=lambda mode: None,
    )
    with pytest.raises(RuntimeError, match="scheduled_training_trigger"):
        launcher.arm_scheduled_trigger(env)


def test_arm_scheduled_trigger_accepts_core_contract():
    env = install_trigger_api(SimpleNamespace())
    launcher.arm_scheduled_trigger(env)
    assert env.scheduled_training_trigger == "ready_or_terminate"
    assert env.armed_with == "ready_or_terminate"


def test_audit_rejects_unarmed_trigger_before_learning(tmp_path):
    runner, cfg, expected_env, expected_train, options = prepared_runner(tmp_path)
    runner.env.set_scheduled_training_trigger = lambda mode: None
    with pytest.raises(RuntimeError, match="scheduled_training_trigger"):
        launcher.audit_runner(runner, cfg, expected_env, expected_train, options)


@pytest.mark.parametrize(
    "setting",
    [
        "action_ema_tau",
        "ctrl_frequency",
        "desired_sim_frequency",
        *launcher.WEIGHTS,
        *launcher.ALGORITHM,
    ],
)
def test_profile_rejects_nonfinite_settings(setting):
    env, cfg = Go2JumpAlignedCfg(), Go2JumpAlignedRunnerCfg()
    target = (
        cfg.critic.reward.weights
        if setting in launcher.WEIGHTS
        else cfg.algorithm
        if setting in launcher.ALGORITHM
        else env.control
    )
    setattr(target, setting, float("nan"))
    with pytest.raises(RuntimeError):
        launcher.fresh.audit_profile(env, cfg)


@pytest.mark.parametrize("setting", [*launcher.HEIGHT_GATE, *launcher.TRIGGER_GATE])
def test_gate_audit_rejects_nonfinite_fields(setting):
    env = Go2JumpAlignedCfg()
    setattr(env.jump, setting, float("nan"))
    with pytest.raises(RuntimeError):
        launcher.audit_config_gate(env)


def test_gate_audit_rejects_missing_field():
    env = SimpleNamespace(jump=SimpleNamespace(controller_contract="deploy_v1"))
    with pytest.raises(RuntimeError, match="Missing required field"):
        launcher.audit_gate_fields(env.jump)


def test_gate_audit_rejects_wrong_goal_range():
    env = Go2JumpAlignedCfg()
    env.jump.goal_height_range = [0.45, 0.60]
    with pytest.raises(RuntimeError, match="goal_height_range"):
        launcher.audit_config_gate(env)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--resume"],
        ["--checkpoint", "1000"],
        ["--parent-run", "other"],
        ["--original_cfg"],
        ["--load_run", "other"],
        ["--max_iterations", "2000"],
        ["--updates", "100"],
        ["--seed", "18"],
        ["--save_interval", "10"],
        ["--device", "cpu"],
        ["--num_envs", "4096"],
        ["--num_envs", "2"],
        ["--num_envs", "0"],
        ["--run_name", "../escape"],
        ["--run_name", " "],
        ["--prepare-only"],
    ],
)
def test_cli_rejects_unapproved_inputs(arguments):
    with pytest.raises(SystemExit):
        launcher.parse_options(command() + arguments)


def test_unique_required_run_label(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    (tmp_path / f"logs/go2jump/stamp_{RUN_NAME}").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        launcher.parse_options(command())
    with pytest.raises(SystemExit):
        launcher.parse_options([])


def test_build_configs_rejects_nonfixed_budget():
    options = launcher.parse_options(command())
    options.max_iterations = 2000
    with pytest.raises(RuntimeError, match="fixed_budget"):
        launcher.build_configs(options)


def test_failed_startup_closes_without_learning_or_metadata(tmp_path, monkeypatch):
    runner, cfg, _, _, _ = prepared_runner(tmp_path)
    runner.it = 1
    monkeypatch.setattr(launcher.train, "setup", lambda *args: (cfg, runner))
    learn = Mock()
    monkeypatch.setattr(launcher.train, "train", learn)
    with pytest.raises(RuntimeError, match="starting_iteration"):
        launcher.main(command())
    learn.assert_not_called()
    runner.env._backend.close.assert_called_once()
    assert not (tmp_path / "branch_metadata.json").exists()


def test_runtime_expectations_do_not_mutate_raw_configs():
    options = launcher.parse_options(command())
    env, cfg = launcher.build_configs(options)
    before = copy.deepcopy((class_to_dict(env), class_to_dict(cfg)))
    expected_env, expected_train = launcher.fresh.runtime_expectations(env, cfg)
    assert (class_to_dict(env), class_to_dict(cfg)) == before
    assert expected_env["control"]["decimation"] == 2
    assert expected_env["sim_dt"] == 0.005
    assert expected_env["jump"]["standing_height"] == 0.319
    assert expected_train["algorithm"]["gamma"] == 0.995
    assert expected_train["algorithm"]["lam"] == 0.975


def test_learning_failure_still_closes_backend(tmp_path, monkeypatch):
    captured = {}

    def setup(args, env, cfg):
        captured["runner"] = fake_setup(tmp_path, env, cfg)
        save_original_cfg_to_logs(str(tmp_path), str(launcher.ROOT / "gym/envs"))
        return cfg, captured["runner"]

    monkeypatch.setattr(launcher.train, "setup", setup)
    learn = Mock(side_effect=RuntimeError("mock learning failure"))
    monkeypatch.setattr(launcher.train, "train", learn)
    with pytest.raises(RuntimeError, match="mock learning failure"):
        launcher.main(command())
    learn.assert_called_once()
    captured["runner"].env._backend.close.assert_called_once()
