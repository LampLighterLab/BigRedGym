"""V35 fake-artifact/config/state tests; no setup, simulation or PPO execution."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from docs.plans.supplements.jump_controller import train_settling_plateau as prior
from docs.plans.supplements.jump_controller import (
    train_height_settling_plateau as launcher,
)
from gym.utils.helpers import class_to_dict


def command(parent=None, checkpoint=1000, digest=None, run_name="unit-v35"):
    return [
        "--parent-run",
        parent or launcher.PARENT_RUN,
        "--checkpoint",
        str(checkpoint),
        "--parent-sha256",
        digest or launcher.PARENT_SHA256,
        "--run-name",
        run_name,
    ]


def rows(previous=0.95, last=1.0, keys=None):
    keys = keys or {"rewards/ordinary", "rewards/termination", "rewards/total_rewards"}
    return [dict.fromkeys(keys, previous if i < 800 else last) for i in range(1000)]


@pytest.mark.parametrize(
    "previous,last,flat",
    [
        (0.95, 1.0, True),
        (-0.95, -1.0, True),
        (1.0, 0.95, True),
        (0.949999, 1.0, False),
        (-1.0, 1.0, False),
        (0.0, 0.0, True),
        (0.0, 0.0000005, True),
        (0.0, 0.00000050001, False),
    ],
)
def test_exact_symmetric_signed_floor_boundary(previous, last, flat):
    assert (
        launcher.all_reward_plateau_decision(rows(previous, last))["all_flat"] is flat
    )


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, None, "1"])
def test_bad_reward_values_rejected(bad):
    data = rows()
    data[-1]["rewards/termination"] = bad
    with pytest.raises(ValueError, match="finite numeric"):
        launcher.all_reward_plateau_decision(data)


def test_complete_consistent_keyset_and_row_count():
    data = rows()
    del data[-1]["rewards/ordinary"]
    with pytest.raises(ValueError, match="consistent"):
        launcher.all_reward_plateau_decision(data)
    with pytest.raises(ValueError, match="1000"):
        launcher.all_reward_plateau_decision(rows()[:-1])
    with pytest.raises(ValueError, match="total_rewards"):
        launcher.all_reward_plateau_decision(rows(keys={"rewards/ordinary"}))


@pytest.mark.parametrize(
    "key", ["rewards/ordinary", "rewards/termination", "rewards/total_rewards"]
)
def test_every_term_including_total_must_be_flat(key):
    data = rows(1.0, 1.0)
    for row in data[-200:]:
        row[key] = 2.0
    decision = launcher.all_reward_plateau_decision(data)
    assert not decision["all_flat"] and decision["continue"]
    assert decision["eligible_extra_updates"] == 1000
    assert not decision["terms"][key]["flat"]


def write_metadata(path, metadata):
    (path / "branch_metadata.json").write_text(json.dumps(metadata, allow_nan=False))


def write_rows(path, metadata, flat=False):
    data = rows(1.0 if flat else 0.5, 1.0, launcher.expected_reward_keys(metadata))
    (path / "vitals.jsonl").write_text("\n".join(json.dumps(row) for row in data))


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    """Create truthful V34-like fresh metadata and raw saved configs."""
    source = launcher.ROOT / "gym/envs"
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    parent = tmp_path / "logs/go2jump" / launcher.PARENT_RUN
    parent.mkdir(parents=True)
    launcher.save_original_cfg_to_logs(str(parent), str(source))
    checkpoint = parent / "model_1000.pt"
    checkpoint.write_bytes(b"fake pinned artifact; mocked loader only")
    monkeypatch.setattr(launcher, "PARENT_SHA256", launcher._sha256(checkpoint))
    options = launcher.fresh.parse_options(["--run-name", "unit-fresh-parent"])
    env, cfg = launcher.fresh.build_configs(options)
    expected_env, expected_train = launcher.fresh.runtime_expectations(env, cfg)
    expected_train["log_dir"] = str(parent)
    expected_train["runner"]["replay"] = {"enabled": False}
    metadata = {
        "study_kind": launcher.fresh.STUDY_KIND,
        "branch": "concave_launch",
        **launcher.SELECTORS,
        "prepare_only": False,
        "sigma_intervention": None,
        "additional_updates": 1000,
        "starting_iteration": 0,
        "final_iteration": 1000,
        "starting_timesteps": 0,
        "checkpoint_loaded": False,
        "optimizer_restored": False,
        "fresh_optimizer_states_empty": True,
        "fresh_initial_sigma": [1.0] * 12,
        "env_cfg": expected_env,
        "train_cfg": expected_train,
        "active_reward_config": expected_train["critic"]["reward"],
        "arguments": vars(options),
        "active_source_hashes": {
            folder: {} for folder in ("gym", "learning", "scripts")
        },
        "snapshot_source_hashes": launcher._source_hashes(
            launcher.original_cfg_source_dir(parent)
        ),
        "launcher_sha256": launcher._sha256(Path(launcher.fresh.__file__)),
        "rollout_geometry": launcher.rollout_geometry(
            SimpleNamespace(
                env=SimpleNamespace(num_envs=2048, dt=0.01),
                num_steps_per_env=32,
                alg_cfg=expected_train["algorithm"],
            ),
            1000,
        ),
    }
    write_metadata(parent, metadata)
    return parent, metadata


def child_artifact(parent, metadata, iteration=2000, flat=False):
    child = parent.parent / f"unit-child-{iteration}"
    child.mkdir()
    launcher.save_snapshot(child, parent)
    options = launcher.parse_options(
        command(
            parent.name,
            iteration - 1000,
            launcher._sha256(parent / f"model_{iteration - 1000}.pt"),
        )
    )
    env, cfg = launcher.build_configs(options, parent)
    expected_env, expected_train = launcher.fresh.runtime_expectations(env, cfg)
    expected_train["log_dir"] = str(child)
    expected_train["runner"]["replay"] = {"enabled": False}
    child_meta = {
        **metadata,
        "study_kind": launcher.STUDY_KIND,
        "study_identifier": launcher.STUDY_IDENTIFIER,
        "plateau_contract": launcher.CONTRACT,
        "height_gate": launcher.HEIGHT_GATE,
        "env_cfg": expected_env,
        "train_cfg": expected_train,
        "starting_iteration": iteration - 1000,
        "final_iteration": iteration,
        "checkpoint_loaded": True,
        "optimizer_restored": True,
        "validated_restoration": dict.fromkeys(launcher.RESTORED_STATES, True),
        "learning_rate_alignment": {
            "previous_scalar": 0.001,
            "aligned_scalar": 0.002,
            "restored_actor_optimizer_lr": 0.002,
            "critic_optimizer_lrs": [0.003],
        },
        "parent_run": str(parent),
        "parent_checkpoint": str(parent / f"model_{iteration - 1000}.pt"),
        "parent_sha256": options.parent_sha256,
        "parent_metadata_sha256": launcher._sha256(parent / "branch_metadata.json"),
        "parent_source_hashes": launcher._source_hashes(
            launcher.original_cfg_source_dir(parent)
        ),
        "parent_study_kind": metadata["study_kind"],
        "parent_plateau_decision": None
        if iteration == 2000
        else launcher.completed_decision(parent, iteration - 1000),
        "launcher_sha256": launcher._sha256(Path(launcher.__file__)),
        "arguments": vars(options),
    }
    for key in ("fresh_optimizer_states_empty", "fresh_initial_sigma"):
        child_meta.pop(key, None)
    (child / f"model_{iteration}.pt").write_bytes(f"fake-{iteration}".encode())
    write_metadata(child, child_meta)
    write_rows(child, child_meta, flat)
    return child, child_meta


def validate(path, iteration):
    return launcher.validate_parent(
        launcher.parse_options(
            command(
                path.name, iteration, launcher._sha256(path / f"model_{iteration}.pt")
            )
        ),
        path,
    )


def test_pinned_fresh_is_new_authorization_no_parent_plateau(artifacts):
    parent, metadata = artifacts
    assert not (parent / "vitals.jsonl").exists()
    actual, decision = validate(parent, 1000)
    assert actual == metadata and decision is None
    assert metadata["study_kind"] == launcher.fresh.STUDY_KIND


def test_recursive_actual_logs_cached_permits_and_hard_cap(artifacts):
    parent, metadata = artifacts
    child, meta = child_artifact(parent, metadata)
    assert validate(child, 2000)[1]["continue"]
    grandchild, grandmeta = child_artifact(child, meta, 3000)
    assert validate(grandchild, 3000)[1]["continue"]
    final, _ = child_artifact(grandchild, grandmeta, 4000)
    decision = launcher.completed_decision(final, 4000)
    assert decision["continue"] and not decision["budget_exhausted"]
    assert decision["eligible_extra_updates"] == 1000
    write_rows(child, meta, flat=True)
    (child / "all_reward_plateau_decision.json").write_text('{"continue": true}')
    with pytest.raises(RuntimeError, match="plateau forbids"):
        validate(child, 2000)
    with pytest.raises(RuntimeError, match="plateau forbids"):
        validate(grandchild, 3000)


def test_snapshot_roundtrip_and_parent_immutability(artifacts):
    parent, metadata = artifacts
    child, _ = child_artifact(parent, metadata)
    assert launcher._source_hashes(
        launcher.original_cfg_source_dir(child)
    ) == launcher._source_hashes(launcher.original_cfg_source_dir(parent))
    assert launcher._sha256(parent / "model_1000.pt") != launcher._sha256(
        child / "model_2000.pt"
    )


@pytest.mark.parametrize(
    "key",
    ["rewards/jump_touchdown_stability", "rewards/collision", "rewards/total_rewards"],
)
def test_configured_reward_key_check_includes_new_ordinary_terminal_and_total(
    artifacts, key
):
    parent, metadata = artifacts
    child, meta = child_artifact(parent, metadata)
    keys = launcher.expected_reward_keys(meta)
    # Pick a real configured terminal term rather than assuming its historical name.
    if key == "rewards/collision":
        key = "rewards/" + next(
            iter(meta["active_reward_config"]["termination_weight"])
        )
    assert key in keys
    (child / "vitals.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows(keys=keys - {key}))
    )
    with pytest.raises((ValueError, RuntimeError)):
        launcher.completed_decision(child, 2000)


def test_new_height_and_trigger_fields_are_required_not_defaulted():
    fields = {**launcher.HEIGHT_GATE, **launcher.TRIGGER_GATE}
    env = SimpleNamespace(
        jump=SimpleNamespace(goal_height_range=[0.45, 0.65], **fields)
    )
    assert launcher.audit_height_gate(env) == launcher.HEIGHT_GATE
    for missing in {**launcher.HEIGHT_GATE, **launcher.TRIGGER_GATE}:
        partial = {name: value for name, value in fields.items() if name != missing}
        with pytest.raises(RuntimeError, match=missing):
            launcher.audit_gate_fields(SimpleNamespace(**partial))
    for name in launcher.HEIGHT_GATE:
        wrong = {**fields, name: -1.0}
        with pytest.raises(RuntimeError, match=name):
            launcher.audit_gate_fields(SimpleNamespace(**wrong))


@pytest.mark.parametrize(
    "corruption",
    [
        "hash",
        "weight",
        "unknown_config",
        "push_interval",
        "fresh_restore",
        "source",
        "snapshot",
        "launcher",
        "geometry",
        "fresh_optimizer",
        "fresh_resume",
        "height",
        "study_kind",
    ],
)
def test_parent_audit_rejects_artifact_corruption(artifacts, corruption):
    parent, metadata = artifacts
    if corruption == "hash":
        (parent / "model_1000.pt").write_bytes(b"tampered")
    elif corruption == "weight":
        metadata["active_reward_config"]["weights"]["jump_touchdown_stability"] = 0.0
    elif corruption == "unknown_config":
        metadata["train_cfg"]["unknown"] = 1
    elif corruption == "push_interval":
        metadata["env_cfg"].pop("push_interval")
    elif corruption == "fresh_restore":
        metadata["validated_restoration"] = dict.fromkeys(
            launcher.RESTORED_STATES, True
        )
    elif corruption == "source":
        metadata["active_source_hashes"]["gym"]["unknown.py"] = "bad"
    elif corruption == "snapshot":
        metadata["snapshot_source_hashes"] = {}
    elif corruption == "launcher":
        metadata["launcher_sha256"] = "bad"
    elif corruption == "geometry":
        metadata["rollout_geometry"]["num_envs"] = 4096
    elif corruption == "fresh_optimizer":
        metadata["optimizer_restored"] = True
    elif corruption == "fresh_resume":
        metadata["train_cfg"]["runner"]["resume"] = True
    elif corruption == "height":
        metadata["env_cfg"]["jump"].pop("stable_height_tolerance")
    elif corruption == "study_kind":
        metadata["study_kind"] = "settling_all_reward_plateau"
    write_metadata(parent, metadata)
    with pytest.raises(RuntimeError):
        validate(parent, 1000)


@pytest.mark.parametrize("final_iteration", [2000, 10000])
def test_hard_cap_and_final_nonflat_ineligibility(
    tmp_path, monkeypatch, final_iteration
):
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    final = tmp_path / "logs/go2jump/unit-final"
    final.mkdir(parents=True)
    metadata = {
        "final_iteration": final_iteration,
        "starting_iteration": final_iteration - 1000,
        "additional_updates": 1000,
        "study_identifier": launcher.STUDY_IDENTIFIER,
        "plateau_contract": launcher.CONTRACT,
        "prepare_only": False,
        "active_reward_config": {
            "weights": {"ordinary": 1.0},
            "termination_weight": {"terminal": 1.0},
        },
    }
    write_metadata(final, metadata)
    write_rows(final, metadata, flat=False)
    decision = launcher.completed_decision(final, final_iteration)
    assert decision["continue"] and not decision["all_flat"]
    assert decision["budget_exhausted"] is (final_iteration == 10000)
    assert decision["eligible_extra_updates"] == (
        0 if final_iteration == 10000 else 1000
    )


class Actor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.std = torch.nn.Parameter(torch.full((12,), 0.37))
        self.register_buffer("normalizer", torch.tensor([2.0]))


class PropertySelectors(SimpleNamespace):
    """Match real Go2Jump's property-backed selector storage."""

    def __init__(self, **values):
        accounting = values.pop("launch_reward_accounting")
        super().__init__(**values)
        self.launch_reward_accounting = accounting

    @property
    def launch_reward_accounting(self):
        return self._launch_reward_accounting

    @launch_reward_accounting.setter
    def launch_reward_accounting(self, value):
        self._launch_reward_accounting = value


def fake_runner(out, env, cfg, checkpoint=1000):
    train = launcher.train
    train.task_registry.convert_frequencies_to_params(env, cfg)
    expected_env, _ = launcher.fresh.runtime_expectations(env, cfg)
    env.push_interval = expected_env["push_interval"]
    cfg.log_dir = str(out)
    cfg.runner.replay = {"enabled": False}
    configs = class_to_dict(cfg)
    actor, critic = Actor(), Actor()
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.002)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=0.003)
    for model, optim in ((actor, optimizer), (critic, critic_optimizer)):
        model.std.sum().backward()
        optim.step()
    task = PropertySelectors(
        cfg=env,
        dt=0.01,
        num_envs=env.env.num_envs,
        _backend=SimpleNamespace(close=Mock()),
        **launcher.SELECTORS,
    )
    for name in ("launch_score_form", "launch_exit_mode", "landing_qualification"):
        setattr(
            task, f"set_{name}", lambda value, name=name: setattr(task, name, value)
        )
    return SimpleNamespace(
        env=task,
        cfg=configs["runner"],
        actor_cfg=configs["actor"],
        critic_cfg=configs["critic"],
        alg_cfg=configs["algorithm"],
        alg=SimpleNamespace(
            actor=actor,
            critic=critic,
            optimizer=optimizer,
            critic_optimizer=critic_optimizer,
            learning_rate=0.001,
        ),
        it=checkpoint,
        tot_timesteps=0,
        num_learning_iterations=1000,
        save_interval=100,
        num_steps_per_env=65536 // task.num_envs,
        get_obs_size=lambda names: 47 if names == configs["actor"]["obs"] else 51,
        get_action_size=lambda names: 12,
    )


def saved_states(runner):
    return copy.deepcopy(
        {
            "iter": runner.it,
            "actor_state_dict": runner.alg.actor.state_dict(),
            "critic_state_dict": runner.alg.critic.state_dict(),
            "optimizer_state_dict": runner.alg.optimizer.state_dict(),
            "critic_optimizer_state_dict": runner.alg.critic_optimizer.state_dict(),
        }
    )


@pytest.mark.parametrize(
    "corruption",
    [
        None,
        *launcher.RESTORED_STATES,
        "normalizer",
        "std",
        "runtime",
        "unknown",
        "runner",
        "timesteps",
        "wrong_iteration",
    ],
)
def test_exact_restored_trees_and_runtime(artifacts, tmp_path, corruption):
    parent, _ = artifacts
    options = launcher.parse_options(command(checkpoint=2000))
    env, cfg = launcher.build_configs(options, parent)
    expected_env, expected_train = launcher.fresh.runtime_expectations(env, cfg)
    runner = fake_runner(tmp_path, env, cfg, checkpoint=2000)
    saved = saved_states(runner)
    before = saved_states(runner)
    if corruption in launcher.RESTORED_STATES:
        if "optimizer" in corruption:
            state = next(iter(saved[corruption]["state"].values()))
            state["exp_avg"].add_(1)
        else:
            saved[corruption]["std"].add_(1)
    elif corruption in ("normalizer", "std"):
        saved["actor_state_dict"][corruption].add_(1)
    elif corruption == "runtime":
        runner.env.launch_reward_accounting = "integrated"
    elif corruption == "unknown":
        cfg.unapproved = True
    elif corruption == "runner":
        runner.cfg["unknown"] = True
    elif corruption == "timesteps":
        runner.tot_timesteps = 100
    elif corruption == "wrong_iteration":
        saved["iter"] = 1000
    if corruption:
        with pytest.raises(RuntimeError):
            launcher.audit_runner(
                runner, cfg, expected_env, expected_train, saved, 2000
            )
    else:
        audit = launcher.audit_runner(
            runner, cfg, expected_env, expected_train, saved, 2000
        )
        assert audit["validated_restoration"] == dict.fromkeys(
            launcher.RESTORED_STATES, True
        )
        assert runner.alg.learning_rate == 0.002
        assert audit["learning_rate_alignment"]["critic_optimizer_lrs"] == [0.003]
        launcher._require_equal(saved_states(runner), before, "unchanged")


def test_prepare_only_metadata_is_truthful_and_never_learns(
    artifacts, tmp_path, monkeypatch
):
    parent, _ = artifacts
    out = tmp_path / "prepared"
    out.mkdir()
    captured = {}

    def setup(args, env, cfg):
        assert args.resume and not args.original_cfg
        assert args.checkpoint == 1000 and args.load_run == parent.name
        assert cfg.runner.resume and cfg.runner.max_iterations == 1000
        assert cfg.runner.save_interval == 100 and env.env.num_envs == 2
        runner = fake_runner(out, env, cfg)
        captured["runner"] = runner
        return cfg, runner

    monkeypatch.setattr(launcher.train, "setup", setup)
    monkeypatch.setattr(
        launcher.torch, "load", lambda *args, **kw: saved_states(captured["runner"])
    )
    learn = Mock(side_effect=AssertionError("Preparation must not learn"))
    monkeypatch.setattr(launcher.train, "train", learn)
    launcher.main(command() + ["--prepare-only", "--device", "cpu", "--num-envs", "2"])
    learn.assert_not_called()
    captured["runner"].env._backend.close.assert_called_once()
    metadata = json.loads((out / "branch_metadata.json").read_text())
    assert metadata["study_kind"] == launcher.STUDY_KIND
    assert metadata["study_identifier"] == launcher.STUDY_IDENTIFIER
    assert metadata["plateau_contract"] == launcher.CONTRACT
    assert metadata["height_gate"] == launcher.HEIGHT_GATE
    assert metadata["prepare_only"] and metadata["checkpoint_loaded"]
    assert (
        metadata["starting_iteration"] == 1000 and metadata["final_iteration"] == 2000
    )
    assert (
        metadata["starting_timesteps"] == 0 and metadata["sigma_intervention"] is None
    )
    assert metadata["rollout_geometry"]["num_envs"] == 2
    assert metadata["rollout_geometry"]["policy_steps_per_env"] == 32768
    assert metadata["parent_plateau_decision"] is None
    assert not (out / "all_reward_plateau_decision.json").exists()
    with pytest.raises(RuntimeError, match="prepare_only"):
        launcher.completed_decision(out, 2000)


def test_training_invocation_is_exactly_one_mocked_block(
    artifacts, tmp_path, monkeypatch
):
    parent, _ = artifacts
    out = tmp_path / "mock-block"
    out.mkdir()
    before = {
        "checkpoint": launcher._sha256(parent / "model_1000.pt"),
        "metadata": launcher._sha256(parent / "branch_metadata.json"),
        "snapshot": launcher._source_hashes(launcher.original_cfg_source_dir(parent)),
    }
    captured = {}

    def setup(args, env, cfg):
        assert env.env.num_envs == 2048
        runner = fake_runner(out, env, cfg)
        captured["runner"] = runner
        return cfg, runner

    def learn(cfg, runner):
        assert cfg.runner.max_iterations == 1000
        assert runner.it == 1000 and runner.num_learning_iterations == 1000
        metadata = json.loads((out / "branch_metadata.json").read_text())
        assert metadata["checkpoint_loaded"] and not metadata["prepare_only"]
        write_rows(out, metadata, flat=False)
        runner.it = 2000

    monkeypatch.setattr(launcher.train, "setup", setup)
    monkeypatch.setattr(
        launcher.torch, "load", lambda *args, **kw: saved_states(captured["runner"])
    )
    training = Mock(side_effect=learn)
    monkeypatch.setattr(launcher.train, "train", training)
    launcher.main(command())
    training.assert_called_once()
    captured["runner"].env._backend.close.assert_called_once()
    decision = json.loads((out / "all_reward_plateau_decision.json").read_text())
    assert decision["continue"] and not decision["budget_exhausted"]
    assert decision["eligible_extra_updates"] == 1000
    assert launcher._sha256(parent / "model_1000.pt") == before["checkpoint"]
    assert launcher._sha256(parent / "branch_metadata.json") == before["metadata"]
    assert (
        launcher._source_hashes(launcher.original_cfg_source_dir(parent))
        == before["snapshot"]
    )


def test_failed_restore_closes_without_learning_or_permit(
    artifacts, tmp_path, monkeypatch
):
    out = tmp_path / "failed"
    out.mkdir()
    captured = {}

    def setup(args, env, cfg):
        runner = fake_runner(out, env, cfg)
        captured["runner"] = runner
        return cfg, runner

    def wrong_saved(*args, **kw):
        saved = saved_states(captured["runner"])
        saved["critic_state_dict"]["normalizer"].add_(1)
        return saved

    monkeypatch.setattr(launcher.train, "setup", setup)
    monkeypatch.setattr(launcher.torch, "load", wrong_saved)
    training = Mock()
    monkeypatch.setattr(launcher.train, "train", training)
    with pytest.raises(RuntimeError, match="critic_state_dict.normalizer"):
        launcher.main(command())
    training.assert_not_called()
    captured["runner"].env._backend.close.assert_called_once()
    assert not (out / "branch_metadata.json").exists()
    assert not (out / "all_reward_plateau_decision.json").exists()


@pytest.mark.parametrize(
    "extra",
    [
        ["--checkpoint", "10000"],
        ["--checkpoint", "0"],
        ["--checkpoint", "9500"],
        ["--num-envs", "4096"],
        ["--device", "cpu"],
        ["--prepare-only"],
        ["--max_iterations", "2000"],
        ["--parent-sha256", "bad"],
        ["--run-name", "../escape"],
        ["--run-name", " "],
    ],
)
def test_bounded_cli(extra):
    with pytest.raises(SystemExit):
        launcher.parse_options(command() + extra)


def test_default_geometry_and_setup_args():
    options = launcher.parse_options(command())
    assert options.device == "cuda:0" and options.num_envs == 2048
    args = launcher.make_setup_args(options, Path(launcher.PARENT_RUN))
    assert args.resume and not args.original_cfg and args.seed == 17
    assert args.max_iterations == 1000 and args.save_interval == 100
    assert args.headless and args.disable_wandb


def test_contract_and_known_pin():
    assert launcher.CONTRACT["maximum_final_iteration"] == 10000
    assert launcher.CONTRACT["maximum_extra_updates"] == 9000
    assert launcher.CONTRACT["stage_updates"] == 1000
    assert launcher.CONTRACT["initial_parent_sha256"] == launcher.PARENT_SHA256
    assert launcher.CHECKPOINTS == tuple(range(1000, 10000, 1000))


def test_historical_launchers_are_unchanged():
    assert launcher._sha256(Path(prior.__file__)) == (
        "015e802a63d8481ff6bbe84582ff27877d6648f8eda8265ea627009380e3144f"
    )
    assert launcher._sha256(Path(launcher.fresh.__file__)) == (
        "e566c40bcf65238472a96f508ab61e0fef05dda627eaaee82fd74f7e0b4c7b72"
    )


def test_known_pin_real_metadata_is_read_only():
    run = launcher.ROOT / "logs/go2jump" / launcher.PARENT_RUN
    checkpoint = run / "model_1000.pt"
    if not checkpoint.exists():
        pytest.skip("Pinned V34 local logs are not present")
    assert launcher._sha256(checkpoint) == launcher.PARENT_SHA256
    metadata = json.loads((run / "branch_metadata.json").read_text())
    assert metadata["study_kind"] == launcher.fresh.STUDY_KIND
    assert metadata["final_iteration"] == 1000
    assert metadata["env_cfg"]["jump"]["standing_height"] == 0.319
    assert metadata["env_cfg"]["jump"]["stable_height_tolerance"] == 0.04
