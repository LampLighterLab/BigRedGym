"""V28 pure/mocked bounded authorization and restoration; never simulate/learn."""

import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from docs.plans.supplements.jump_controller import (
    train_all_reward_extension as launcher,
)
from gym.utils.helpers import class_to_dict

from . import test_go2jump_all_reward_plateau as v27_tests
from . import test_go2jump_followup as fixtures


rows = v27_tests.rows
historical_chain = v27_tests.chain
read_metadata = v27_tests.read_metadata
write_metadata = v27_tests.write_metadata
write_rows = v27_tests.write_rows


def command(iteration=5000, parent=None, digest=None):
    return [
        "--parent-run",
        parent or launcher.PARENT_RUN,
        "--checkpoint",
        str(iteration),
        "--parent-sha256",
        digest or launcher.PARENT_SHA256,
        "--run-name",
        "unit-v28",
    ]


@pytest.fixture
def chain(historical_chain, monkeypatch):
    paths = historical_chain
    followup = launcher.followup
    monkeypatch.setattr(launcher, "ROOT", launcher.v27.ROOT)
    for iteration in (5000, 6000):
        previous = paths[iteration - 1000]
        path = previous.parent / (
            launcher.PARENT_RUN if iteration == 5000 else "stage-6000"
        )
        paths[iteration] = path
        followup.save_study_snapshot(path, "continue_x10", previous)
        (path / f"model_{iteration}.pt").write_bytes(str(iteration).encode())
        if iteration == 5000:
            digest = followup._sha256(path / "model_5000.pt")
            monkeypatch.setattr(launcher, "PARENT_SHA256", digest)
            monkeypatch.setitem(launcher.CONTRACT, "initial_parent_sha256", digest)
        options = SimpleNamespace(
            branch="continue_x10",
            checkpoint=iteration - 1000,
            device="cuda:0",
            num_envs=4096,
            run_name=f"fixture-{iteration}",
        )
        env, cfg = launcher.build_configs(options, path)
        cfg.runner.load_run = previous.name
        expected_env, expected_train = followup.fresh.runtime_expectations(env, cfg)
        expected_train["log_dir"] = str(path)
        expected_train["runner"]["replay"] = {"enabled": False}
        metadata = copy.deepcopy(read_metadata(previous))
        metadata.update(
            study_identifier=launcher.v27.STUDY_IDENTIFIER
            if iteration == 5000
            else launcher.STUDY_IDENTIFIER,
            plateau_contract=launcher.v27.CONTRACT
            if iteration == 5000
            else launcher.CONTRACT,
            starting_iteration=iteration - 1000,
            final_iteration=iteration,
            env_cfg=expected_env,
            train_cfg=expected_train,
            active_reward_config=expected_train["critic"]["reward"],
            arguments={"run_name": options.run_name},
            snapshot_source_hashes=followup._source_hashes(
                followup.original_cfg_source_dir(path)
            ),
            parent_run=str(previous),
            parent_checkpoint=str(previous / f"model_{iteration - 1000}.pt"),
            parent_sha256=followup._sha256(previous / f"model_{iteration - 1000}.pt"),
            parent_metadata_sha256=followup._sha256(previous / "branch_metadata.json"),
            parent_source_hashes=followup._source_hashes(
                followup.original_cfg_source_dir(previous)
            ),
            parent_plateau_decision=launcher.v27.completed_decision(previous, 4000)
            if iteration == 5000
            else None,
        )
        write_metadata(path, metadata)
        # Independent authorization accepts even a flat, old-budget-exhausted5000.
        write_rows(
            path,
            rows(
                1,
                1 if iteration == 5000 else 1.2,
                launcher.expected_reward_keys(metadata),
            ),
        )
    return paths


def options_for(chain, iteration):
    path = chain[iteration]
    return launcher.parse_options(
        command(
            iteration,
            path.name,
            launcher.followup._sha256(path / f"model_{iteration}.pt"),
        )
    )


def test_exact_rule_helpers_contract_and_old_authorization_unchanged():
    old = launcher.v27
    assert launcher.all_reward_plateau_decision is old.all_reward_plateau_decision
    assert launcher.expected_reward_keys is old.expected_reward_keys
    assert launcher.audit_runner is old.audit_runner
    assert launcher.build_configs is old.build_configs
    assert launcher.make_setup_args is old.make_setup_args
    assert old.CONTRACT["initial_checkpoint"] == 2000
    assert old.CONTRACT["maximum_final_iteration"] == 5000
    assert old.CONTRACT["maximum_extra_updates"] == 3000
    changed = {
        "study_identifier",
        "initial_checkpoint",
        "initial_parent_run",
        "initial_parent_sha256",
        "maximum_final_iteration",
        "maximum_extra_updates",
    }
    assert {k: v for k, v in launcher.CONTRACT.items() if k not in changed} == {
        k: v for k, v in old.CONTRACT.items() if k not in changed
    }
    assert launcher.CONTRACT["initial_checkpoint"] == 5000
    assert launcher.CONTRACT["maximum_final_iteration"] == 7000
    assert launcher.CONTRACT["maximum_extra_updates"] == 2000


@pytest.mark.parametrize(
    "previous,last,flat",
    [
        (-1, -0.95, True),
        (-1, -0.9, False),
        (0, 0.0000005, True),
        (0, 0.000000500001, False),
        (0.95, 1, True),
        (1, 0.949999, False),
    ],
)
def test_reused_signed_rule_floor_boundary(previous, last, flat):
    assert (
        launcher.all_reward_plateau_decision(rows(previous, last))["all_flat"] is flat
    )


@pytest.mark.parametrize("iteration", [5000, 6000])
def test_independent_authorization_and_actual_configs(chain, iteration):
    parent = chain[iteration]
    before = launcher.followup._source_hashes(parent)
    opts = options_for(chain, iteration)
    metadata, decision = launcher.validate_parent(opts, parent)
    assert metadata["starting_iteration"] == iteration - 1000
    assert decision is None if iteration == 5000 else decision["continue"]
    env, cfg = launcher.build_configs(opts, parent)
    args = launcher.make_setup_args(opts, parent)
    assert cfg.runner.checkpoint == args.checkpoint == iteration
    assert cfg.runner.max_iterations == args.max_iterations == 1000
    assert cfg.runner.resume and args.resume and not args.original_cfg
    assert args.headless and args.disable_wandb
    assert env.seed == cfg.seed == args.seed == 17
    assert env.env.num_envs == 4096
    assert cfg.algorithm.rollout_size == 65536
    assert cfg.algorithm.batch_size == 32768
    assert cfg.algorithm.max_gradient_steps == 24
    assert cfg.algorithm.gamma == 0.99 and cfg.algorithm.lam == 0.95
    weights = class_to_dict(cfg.critic.reward.weights)
    for key, value in {
        "jump_launch_velocity": 10,
        "jump_launch_delay": 1.1,
        "jump_ready_progress": 1,
        "jump_ready_completion": 5,
    }.items():
        assert weights[key] == value
    assert launcher.followup._source_hashes(parent) == before


@pytest.mark.parametrize("mutation", ["flat", "dropped", "nan"])
def test_actual_child_logs_override_cached_decision(chain, mutation):
    parent = chain[6000]
    values = rows(
        1,
        1 if mutation == "flat" else 1.2,
        launcher.expected_reward_keys(read_metadata(parent)),
    )
    if mutation == "dropped":
        for row in values:
            del row["rewards/jump_launch_delay"]
    elif mutation == "nan":
        values[-1]["rewards/total_rewards"] = float("nan")
    write_rows(parent, values)
    (parent / "all_reward_plateau_decision.json").write_text('{"continue": true}')
    with pytest.raises((RuntimeError, ValueError)):
        launcher.validate_parent(options_for(chain, 6000), parent)


@pytest.mark.parametrize("iteration", [2000, 3000, 4000, 5000])
def test_recursive_checkpoint_hashes(chain, iteration):
    (chain[iteration] / f"model_{iteration}.pt").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="sha256"):
        launcher.validate_parent(options_for(chain, 6000), chain[6000])


@pytest.mark.parametrize("iteration", [5000, 6000])
@pytest.mark.parametrize(
    "field,value",
    [
        ("study_identifier", "wrong"),
        ("plateau_contract", {}),
        ("parent_checkpoint", "wrong"),
        ("parent_sha256", "0" * 64),
        ("parent_metadata_sha256", "0" * 64),
        ("parent_source_hashes", {}),
        ("parent_plateau_decision", {"continue": True}),
        ("prepare_only", True),
        ("sigma_intervention", "reset"),
        ("fresh_initial_sigma", [1] * 12),
        ("validated_restoration", {}),
        ("launch_reward_accounting", "integrated"),
        ("rollout_geometry", {}),
    ],
)
def test_strict_metadata_before_setup(chain, monkeypatch, iteration, field, value):
    path = chain[iteration]
    metadata = read_metadata(path)
    metadata[field] = value
    write_metadata(path, metadata)
    setup = Mock()
    monkeypatch.setattr(launcher.followup.train, "setup", setup)
    with pytest.raises((RuntimeError, FileNotFoundError)):
        launcher.main(
            command(iteration, path.name, options_for(chain, iteration).parent_sha256)
        )
    setup.assert_not_called()


@pytest.mark.parametrize("iteration", [6000, 7000])
@pytest.mark.parametrize("flat", [True, False])
def test_budget_and_stop_are_independent(chain, iteration, flat):
    path = chain[6000]
    write_rows(
        path,
        rows(1, 1 if flat else 1.2, launcher.expected_reward_keys(read_metadata(path))),
    )
    decision = launcher.completed_decision(path, iteration)
    assert decision["budget_exhausted"] is (iteration == 7000)
    assert decision["continue"] is not flat
    assert decision["eligible_extra_updates"] == (
        1000 if iteration == 6000 and not flat else 0
    )


@pytest.mark.parametrize("iteration", [5000, 6000])
@pytest.mark.parametrize("prepare_only", [True, False])
def test_mocked_main_restore_snapshot_cleanup(
    chain, monkeypatch, iteration, prepare_only
):
    parent = chain[iteration]
    out = parent.parent / "output"
    out.mkdir()
    prepared = {}

    def setup(args, env, cfg):
        assert args.checkpoint == cfg.runner.checkpoint == iteration
        launcher.followup.fresh.task_registry.convert_frequencies_to_params(env, cfg)
        cfg.log_dir = str(out)
        cfg.runner.replay = {"enabled": False}
        runner = fixtures.fake_runner(env, cfg, continuing=True)
        runner.it = iteration
        runner.env.set_launch_reward_accounting = lambda value: setattr(
            runner.env, "launch_reward_accounting", value
        )
        prepared["runner"] = runner
        prepared["sigma"] = runner.alg.actor.std.detach().clone()
        prepared["saved"] = fixtures.checkpoint_state(runner)
        prepared["saved"]["iter"] = iteration
        return cfg, runner

    monkeypatch.setattr(launcher.followup.train, "setup", setup)
    load = Mock(side_effect=lambda *a, **k: prepared["saved"])
    monkeypatch.setattr(torch, "load", load)

    def fake_train(cfg, runner):
        write_rows(out, rows(1, 1.2, launcher.expected_reward_keys(read_metadata(out))))

    learn = Mock(side_effect=fake_train)
    monkeypatch.setattr(launcher.followup.train, "train", learn)
    cmd = command(iteration, parent.name, options_for(chain, iteration).parent_sha256)
    if prepare_only:
        cmd += ["--prepare-only", "--device", "cpu", "--num-envs", "2"]
    before = launcher.followup._source_hashes(parent)
    launcher.main(cmd)
    assert launcher.followup._source_hashes(parent) == before
    load.assert_called_once_with(
        parent / f"model_{iteration}.pt", map_location="cpu", weights_only=True
    )
    assert learn.call_count == (0 if prepare_only else 1)
    runner = prepared["runner"]
    assert torch.equal(runner.alg.actor.std, prepared["sigma"])
    assert runner.alg.learning_rate == 0.00017
    assert runner.alg.critic_optimizer.param_groups[0]["lr"] == 0.00023
    runner.env._backend.close.assert_called_once()
    metadata = read_metadata(out)
    assert metadata["starting_iteration"] == iteration
    assert metadata["final_iteration"] == iteration + 1000
    assert metadata["study_identifier"] == launcher.STUDY_IDENTIFIER
    assert metadata["plateau_contract"] == launcher.CONTRACT
    assert metadata["validated_restoration"] == dict.fromkeys(
        launcher.RESTORED_STATES, True
    )
    assert metadata["sigma_intervention"] is None
    assert "fresh_initial_sigma" not in metadata
    assert metadata["rollout_geometry"]["num_envs"] == (2 if prepare_only else 4096)
    assert metadata["rollout_geometry"]["policy_steps_per_env"] == (
        32768 if prepare_only else 16
    )
    assert metadata["rollout_geometry"]["total_transitions"] == 65_536_000
    saved = launcher.followup.load_original_cfgs_from_run("go2jump", out)
    original = launcher.followup.study_configs("continue_x10", parent)
    assert [class_to_dict(c) for c in saved] == [class_to_dict(c) for c in original]
    assert metadata["snapshot_source_hashes"] == launcher.followup._source_hashes(
        launcher.followup.original_cfg_source_dir(out)
    )
    assert (out / "all_reward_plateau_decision.json").exists() is not prepare_only
    if not prepare_only:
        decision = json.loads((out / "all_reward_plateau_decision.json").read_text())
        assert decision["budget_exhausted"] is (iteration == 6000)
        assert decision["eligible_extra_updates"] == (0 if iteration == 6000 else 1000)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--checkpoint", "7000"],
        ["--checkpoint", "4000"],
        ["--max_iterations", "2000"],
        ["--device", "cpu"],
        ["--num-envs", "2"],
        ["--num-envs", "0"],
        ["--parent-run", "../escape"],
        ["--parent-sha256", "bad"],
    ],
)
def test_cli_limits(arguments):
    with pytest.raises(SystemExit):
        launcher.parse_options(command() + arguments)


def test_api_cannot_start_at_cap(chain):
    opts = options_for(chain, 6000)
    opts.checkpoint = 7000
    with pytest.raises(ValueError):
        launcher.validate_parent(opts, chain[6000])


@pytest.mark.parametrize("key", [*launcher.RESTORED_STATES, "iter", "sigma"])
def test_exact_four_state_iteration_sigma_audit(chain, key):
    parent = chain[5000]
    env, cfg = launcher.build_configs(options_for(chain, 5000), parent)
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
    elif key == "sigma":
        saved["actor_state_dict"]["std"].add_(1)
    elif "optimizer" in key:
        saved[key]["state"][0]["exp_avg"].add_(1)
    else:
        saved[key]["weight"].add_(1)
    with pytest.raises(RuntimeError):
        launcher.audit_runner(runner, cfg, expected_env, expected_train, saved, 5000)


@pytest.mark.parametrize(
    "target", ["checkpoint", "metadata", "source", "audit", "snapshot"]
)
def test_failure_cleanup_never_learns(chain, monkeypatch, target):
    parent = chain[5000]
    opts = options_for(chain, 5000)
    backend = Mock()
    runner = SimpleNamespace(env=SimpleNamespace(_backend=backend, num_envs=4096))

    def setup(args, env, cfg):
        cfg.log_dir = str(parent.parent / "output")
        if target == "checkpoint":
            (parent / "model_5000.pt").write_bytes(b"changed")
        elif target == "metadata":
            (parent / "branch_metadata.json").write_text(
                json.dumps(read_metadata(parent)) + "\n"
            )
        elif target == "source":
            (
                launcher.followup.original_cfg_source_dir(parent) / "tampered.py"
            ).write_text("# tampered\n")
        return cfg, runner

    monkeypatch.setattr(launcher.followup.train, "setup", setup)
    monkeypatch.setattr(torch, "load", Mock(return_value={}))
    monkeypatch.setattr(
        launcher,
        "audit_runner",
        Mock(side_effect=RuntimeError("audit failure"))
        if target == "audit"
        else Mock(return_value={}),
    )
    if target == "snapshot":
        monkeypatch.setattr(
            launcher.followup,
            "save_study_snapshot",
            Mock(side_effect=RuntimeError("snapshot failure")),
        )
    learn = Mock()
    monkeypatch.setattr(launcher.followup.train, "train", learn)
    with pytest.raises(RuntimeError):
        launcher.main(command(5000, parent.name, opts.parent_sha256))
    learn.assert_not_called()
    backend.close.assert_called_once()


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("env_cfg", "seed", 18),
        ("train_cfg", "seed", 18),
        ("runner", "checkpoint", 4000),
        ("runner", "device", "cpu"),
        ("algorithm", "rollout_size", 4096),
        ("algorithm", "gamma", 0.98),
    ],
)
def test_actual_saved_config_corruption(chain, section, key, value):
    path = chain[6000]
    metadata = read_metadata(path)
    target = (
        metadata["train_cfg"][section]
        if section in ("runner", "algorithm")
        else metadata[section]
    )
    target[key] = value
    write_metadata(path, metadata)
    with pytest.raises(RuntimeError):
        launcher.validate_parent(options_for(chain, 6000), path)


def test_raw_config_drift_is_not_repaired(chain):
    path = (
        launcher.followup.original_cfg_source_dir(chain[6000]) / "go2/go2jump_config.py"
    )
    launcher.followup._rewrite_weights(path, {"jump_launch_velocity": 1.0})
    before = path.read_bytes()
    with pytest.raises(RuntimeError):
        launcher.validate_parent(options_for(chain, 6000), chain[6000])
    assert path.read_bytes() == before


def test_first_authorization_still_requires_pin(chain):
    opts = options_for(chain, 5000)
    opts.parent_sha256 = "0" * 64
    with pytest.raises(RuntimeError, match="pinned_sha256"):
        launcher.validate_parent(opts, chain[5000])
    with pytest.raises(RuntimeError, match="pinned_run"):
        launcher.validate_parent(options_for(chain, 5000), chain[4000])


def test_prior_v27_gate_is_not_reauthorized(chain):
    path = chain[4000]
    write_rows(path, rows(1, 1, launcher.expected_reward_keys(read_metadata(path))))
    with pytest.raises(RuntimeError, match="plateau"):
        launcher.validate_parent(options_for(chain, 5000), chain[5000])


def test_actual_pinned_v27_readonly_if_present():
    path = launcher.ROOT / "logs/go2jump" / launcher.PARENT_RUN
    if not path.exists():
        pytest.skip("Local pinned V27 artifact not available")
    before = launcher.followup._source_hashes(path)
    metadata, decision = launcher.validate_parent(
        launcher.parse_options(command()), path
    )
    assert metadata["final_iteration"] == 5000 and decision is None
    assert launcher.followup._source_hashes(path) == before
