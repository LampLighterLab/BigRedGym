"""V27 synthetic lineage and real Adam-state oracles; no simulator/learning."""

import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from docs.plans.supplements.jump_controller import evaluate_checkpoint as evaluator
from docs.plans.supplements.jump_controller import train_all_reward_plateau as launcher
from gym.utils.helpers import class_to_dict

from . import test_go2jump_followup as fixtures


def rows(previous=1, last=1, keys=("rewards/landing", "rewards/total_rewards")):
    return [{key: previous if i < 800 else last for key in keys} for i in range(1000)]


def write_rows(path, values):
    (path / "vitals.jsonl").write_text("\n".join(map(json.dumps, values)))


def read_metadata(path):
    return json.loads((path / "branch_metadata.json").read_text())


def write_metadata(path, metadata):
    (path / "branch_metadata.json").write_text(json.dumps(metadata))


def command(checkpoint=2000, parent=None, digest=None):
    return [
        "--parent-run",
        parent or launcher.PARENT_RUN,
        "--checkpoint",
        str(checkpoint),
        "--parent-sha256",
        digest or launcher.PARENT_SHA256,
        "--run_name",
        "unit-v27",
    ]


@pytest.mark.parametrize(
    "previous,last,flat",
    [
        (0.95, 1, True),
        (1, 0.95, True),
        (1, 1.05, True),
        (0.949999, 1, False),
        (1, 0.949999, False),
        (-1, -0.95, True),
        (-1, -0.9, False),
        (-1, 1, False),
        (0, 0, True),
        (0, 0.0000005, True),
        (0, 0.000000500001, False),
        (0, 0.000001, False),
        (-0.0000002, 0.0000002, True),
    ],
)
def test_symmetric_signed_rule_and_inclusive_threshold(previous, last, flat):
    decision = launcher.all_reward_plateau_decision(rows(previous, last))
    assert decision["all_flat"] is decision["plateau"] is flat
    assert decision["continue"] is not flat
    assert decision["eligible_extra_updates"] == (0 if flat else 1000)
    assert decision["budget_exhausted"] is False
    term = decision["terms"]["rewards/landing"]
    assert term["previous_mean"] == previous
    assert term["last_mean"] == last
    assert term["delta"] == pytest.approx(last - previous)
    assert term["relative_change"] == pytest.approx(
        abs(last - previous) / max(abs(previous), abs(last), 1e-5)
    )


def test_every_term_and_total_participate_and_oscillation_is_mean_only():
    values = rows()
    for row in values[800:]:
        row["rewards/total_rewards"] = 0.5  # deterioration is nonflat too
    assert launcher.all_reward_plateau_decision(values)["continue"]
    for i, row in enumerate(values):
        row["rewards/total_rewards"] = 2 if i % 2 else 0
    decision = launcher.all_reward_plateau_decision(values)
    assert decision["plateau"]
    assert "UNLEARNED" in decision["zero_landing_interpretation"]


@pytest.mark.parametrize(
    "value", [True, False, "1", None, [], float("nan"), float("inf"), -float("inf")]
)
def test_invalid_reward_values_fail(value):
    values = rows()
    values[-400]["rewards/landing"] = value
    with pytest.raises(ValueError):
        launcher.all_reward_plateau_decision(values)


@pytest.mark.parametrize(
    "mutation", ["missing", "extra", "total", "empty", "short", "long"]
)
def test_missing_inconsistent_or_empty_rewards_fail(mutation):
    values = rows()
    if mutation == "missing":
        del values[-1]["rewards/landing"]
    elif mutation == "extra":
        values[-400]["rewards/extra"] = 0
    elif mutation in ("total", "empty"):
        for row in values:
            del row["rewards/total_rewards"]
            if mutation == "empty":
                row.clear()
    elif mutation == "short":
        values.pop()
    else:
        values.append(values[-1].copy())
    with pytest.raises(ValueError):
        launcher.all_reward_plateau_decision(values)


def test_large_signed_means_do_not_overflow_sum():
    decision = launcher.all_reward_plateau_decision(rows(-1e308, -9e307))
    assert decision["terms"]["rewards/landing"]["delta"] == 1e307
    with pytest.raises(ValueError, match="summary"):
        launcher.all_reward_plateau_decision(rows(-1e308, 1e308))


@pytest.fixture
def chain(tmp_path, monkeypatch):
    followup = launcher.followup
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    paths = {}
    for iteration in (2000, 3000, 4000):
        path = (
            tmp_path
            / "logs/go2jump"
            / (launcher.PARENT_RUN if iteration == 2000 else f"stage-{iteration}")
        )
        paths[iteration] = path
        if iteration == 2000:
            followup.save_original_cfg_to_logs(
                str(path), str(followup.ROOT / "gym/envs")
            )
            followup._rewrite_weights(
                followup.original_cfg_source_dir(path) / "go2/go2jump_config.py",
                {"jump_launch_velocity": 10.0},
            )
        else:
            followup.save_study_snapshot(path, "continue_x10", paths[iteration - 1000])
        (path / f"model_{iteration}.pt").write_bytes(str(iteration).encode())
        if iteration == 2000:
            digest = followup._sha256(path / "model_2000.pt")
            monkeypatch.setattr(launcher, "PARENT_SHA256", digest)
            monkeypatch.setitem(launcher.CONTRACT, "initial_parent_sha256", digest)
        previous = (
            paths[iteration - 1000]
            if iteration > 2000
            else tmp_path / "logs/go2jump" / launcher.v26.PARENT_RUN
        )
        opts = SimpleNamespace(
            branch="continue_x10",
            checkpoint=iteration - 1000,
            device="cuda:0",
            num_envs=4096,
            run_name=f"fixture-{iteration}",
        )
        env, cfg = launcher.build_configs(opts, path)
        cfg.runner.load_run = previous.name
        expected_env, expected_train = followup.fresh.runtime_expectations(env, cfg)
        expected_train["log_dir"] = str(path)
        expected_train["runner"]["replay"] = {"enabled": False}
        metadata = {
            "study_kind": launcher.STUDY_KIND,
            "study_identifier": launcher.v26.STUDY_IDENTIFIER
            if iteration == 2000
            else launcher.STUDY_IDENTIFIER,
            "plateau_contract": launcher.v26.CONTRACT
            if iteration == 2000
            else launcher.CONTRACT,
            "branch": "concave_launch",
            **launcher.SELECTORS,
            "prepare_only": False,
            "sigma_intervention": None,
            "starting_iteration": iteration - 1000,
            "final_iteration": iteration,
            "additional_updates": 1000,
            "env_cfg": expected_env,
            "train_cfg": expected_train,
            "active_reward_config": expected_train["critic"]["reward"],
            "arguments": {"run_name": opts.run_name},
            "checkpoint_loaded": True,
            "optimizer_restored": True,
            "validated_restoration": dict.fromkeys(launcher.RESTORED_STATES, True),
            "learning_rate_alignment": {
                "aligned_scalar": 0.00017,
                "restored_actor_optimizer_lr": 0.00017,
            },
            "snapshot_source_hashes": followup._source_hashes(
                followup.original_cfg_source_dir(path)
            ),
            "rollout_geometry": followup.rollout_geometry(
                SimpleNamespace(
                    env=SimpleNamespace(
                        num_envs=4096, dt=expected_env["control"]["ctrl_dt"]
                    ),
                    num_steps_per_env=16,
                    alg_cfg=expected_train["algorithm"],
                ),
                1000,
            ),
            "parent_run": str(previous),
            "parent_checkpoint": str(previous / f"model_{iteration - 1000}.pt"),
            "parent_sha256": launcher.v26.PARENT_SHA256
            if iteration == 2000
            else followup._sha256(previous / f"model_{iteration - 1000}.pt"),
        }
        if iteration > 2000:
            metadata.update(
                parent_metadata_sha256=followup._sha256(
                    previous / "branch_metadata.json"
                ),
                parent_source_hashes=followup._source_hashes(
                    followup.original_cfg_source_dir(previous)
                ),
                parent_study_kind=launcher.STUDY_KIND,
                parent_plateau_decision=None
                if iteration == 3000
                else launcher.completed_decision(previous, iteration - 1000),
            )
        write_metadata(path, metadata)
        # The newly authorized base is flat, so V26's old gate would reject it.
        write_rows(
            path,
            rows(
                1,
                1 if iteration == 2000 else 1.2,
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


@pytest.mark.parametrize("iteration", [2000, 3000, 4000])
def test_new_authorization_valid_chain_and_configs(chain, iteration):
    parent = chain[iteration]
    opts = options_for(chain, iteration)
    metadata, decision = launcher.validate_parent(opts, parent)
    assert metadata["starting_iteration"] == iteration - 1000
    assert decision is None if iteration == 2000 else decision["continue"]
    env, cfg = launcher.build_configs(opts, parent)
    args = launcher.make_setup_args(opts, parent)
    assert cfg.runner.checkpoint == args.checkpoint == iteration
    assert cfg.runner.max_iterations == args.max_iterations == 1000
    assert cfg.runner.save_interval == args.save_interval == 100
    assert cfg.runner.resume and args.resume and not args.original_cfg
    assert args.headless and args.disable_wandb
    assert env.seed == cfg.seed == args.seed == 17
    assert env.env.num_envs == 4096
    for name, weight in {
        "jump_launch_velocity": 10,
        "jump_launch_delay": 1.1,
        "jump_ready_progress": 1,
        "jump_ready_completion": 5,
    }.items():
        assert class_to_dict(cfg.critic.reward.weights)[name] == weight
    assert (
        evaluator.select_launch_reward_accounting(parent)["launch_reward_accounting"]
        == "best_progress"
    )
    assert not (parent.parent / launcher.v26.PARENT_RUN).exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("study_identifier", "v26"),
        ("plateau_contract", {}),
        ("parent_run", "/wrong"),
        ("parent_checkpoint", "wrong"),
        ("parent_sha256", "0" * 64),
        ("parent_metadata_sha256", "0" * 64),
        ("parent_source_hashes", {}),
        ("parent_study_kind", "wrong"),
        ("parent_plateau_decision", {"continue": True}),
        ("launch_reward_accounting", "integrated"),
        ("launch_score_form", "linear"),
        ("launch_exit_mode", "contact"),
        ("landing_qualification", "any"),
        ("prepare_only", True),
        ("sigma_intervention", "reset"),
        ("validated_restoration", {}),
        ("checkpoint_loaded", False),
        ("optimizer_restored", False),
        ("starting_iteration", 0),
        ("additional_updates", 3000),
        ("final_iteration", 5000),
        ("snapshot_source_hashes", {}),
        ("fresh_initial_sigma", [1] * 12),
    ],
)
def test_bad_child_metadata_prevents_setup(chain, monkeypatch, field, value):
    parent = chain[3000]
    metadata = read_metadata(parent)
    metadata[field] = value
    write_metadata(parent, metadata)
    setup = Mock()
    monkeypatch.setattr(launcher.followup.train, "setup", setup)
    with pytest.raises((RuntimeError, FileNotFoundError)):
        launcher.main(
            command(3000, parent.name, options_for(chain, 3000).parent_sha256)
        )
    setup.assert_not_called()


@pytest.mark.parametrize("iteration", [2000, 3000])
def test_recursive_checkpoint_hashes(chain, iteration):
    (chain[iteration] / f"model_{iteration}.pt").write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="sha256"):
        launcher.validate_parent(options_for(chain, 4000), chain[4000])


@pytest.mark.parametrize("mutation", ["flat", "dropped", "nan"])
def test_actual_logs_override_cached_permit(chain, mutation):
    parent = chain[3000]
    metadata = read_metadata(parent)
    values = rows(
        1, 1 if mutation == "flat" else 1.2, launcher.expected_reward_keys(metadata)
    )
    if mutation == "dropped":
        for row in values:
            del row["rewards/jump_launch_delay"]
    elif mutation == "nan":
        values[-1]["rewards/total_rewards"] = float("nan")
    write_rows(parent, values)
    (parent / "all_reward_plateau_decision.json").write_text('{"continue": true}')
    with pytest.raises((ValueError, RuntimeError)):
        launcher.validate_parent(options_for(chain, 3000), parent)


@pytest.mark.parametrize("iteration", [3000, 4000, 5000])
def test_completed_decision_always_marks_budget_and_cap(chain, iteration):
    decision = launcher.completed_decision(chain[3000], iteration)
    assert decision["budget_exhausted"] is (iteration == 5000)
    assert decision["continue"]
    assert decision["eligible_extra_updates"] == (0 if iteration == 5000 else 1000)


@pytest.mark.parametrize("iteration", [2000, 3000, 4000])
@pytest.mark.parametrize("prepare_only", [True, False])
def test_mocked_main_exact_restore_snapshot_geometry_no_sigma_reset(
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
        cmd += ["--prepare-only", "--device", "cpu", "--num_envs", "2"]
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
    meta = read_metadata(out)
    assert meta["study_identifier"] == launcher.STUDY_IDENTIFIER
    assert meta["plateau_contract"] == launcher.CONTRACT
    assert meta["validated_restoration"] == dict.fromkeys(
        launcher.RESTORED_STATES, True
    )
    assert meta["sigma_intervention"] is None
    assert meta["rollout_geometry"]["num_envs"] == (2 if prepare_only else 4096)
    assert meta["rollout_geometry"]["policy_steps_per_env"] == (
        32768 if prepare_only else 16
    )
    assert meta["rollout_geometry"]["total_transitions"] == 65_536_000
    saved = launcher.followup.load_original_cfgs_from_run("go2jump", out)
    original = launcher.followup.study_configs("continue_x10", parent)
    assert [class_to_dict(c) for c in saved] == [class_to_dict(c) for c in original]
    assert meta["snapshot_source_hashes"] == launcher.followup._source_hashes(
        launcher.followup.original_cfg_source_dir(out)
    )
    decision_file = out / "all_reward_plateau_decision.json"
    assert decision_file.exists() is not prepare_only
    if not prepare_only:
        decision = json.loads(decision_file.read_text())
        assert decision["budget_exhausted"] is (iteration == 4000)
        assert decision["eligible_extra_updates"] == (0 if iteration == 4000 else 1000)


@pytest.mark.parametrize("key", [*launcher.RESTORED_STATES, "iter", "sigma"])
def test_audit_rejects_all_four_tree_iteration_and_sigma_corruption(chain, key):
    parent = chain[2000]
    env, cfg = launcher.build_configs(options_for(chain, 2000), parent)
    expected_env, expected_train = launcher.followup.fresh.runtime_expectations(
        env, cfg
    )
    launcher.followup.fresh.task_registry.convert_frequencies_to_params(env, cfg)
    cfg.log_dir = "unused"
    cfg.runner.replay = {"enabled": False}
    runner = fixtures.fake_runner(env, cfg, continuing=True)
    runner.it = 2000
    saved = fixtures.checkpoint_state(runner)
    saved["iter"] = 2000
    if key == "iter":
        saved[key] -= 1
    elif key == "sigma":
        saved["actor_state_dict"]["std"].add_(1)
    elif "optimizer" in key:
        saved[key]["state"][0]["exp_avg"].add_(1)
    else:
        saved[key]["weight"].add_(1)
    with pytest.raises(RuntimeError):
        launcher.audit_runner(runner, cfg, expected_env, expected_train, saved, 2000)


@pytest.mark.parametrize("target", ["checkpoint", "metadata", "source", "audit"])
def test_failures_after_setup_never_learn(chain, monkeypatch, target):
    parent = chain[2000]
    opts = options_for(chain, 2000)
    backend = Mock()
    runner = SimpleNamespace(env=SimpleNamespace(_backend=backend, num_envs=4096))

    def setup(args, env, cfg):
        cfg.log_dir = str(parent.parent / "output")
        if target == "checkpoint":
            (parent / "model_2000.pt").write_bytes(b"changed")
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
    learn = Mock()
    monkeypatch.setattr(launcher.followup.train, "train", learn)
    with pytest.raises(RuntimeError):
        launcher.main(command(2000, parent.name, opts.parent_sha256))
    learn.assert_not_called()
    backend.close.assert_called_once()


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("env_cfg", "seed", 18),
        ("train_cfg", "seed", 18),
        ("runner", "checkpoint", 1000),
        ("runner", "device", "cpu"),
        ("algorithm", "rollout_size", 4096),
        ("algorithm", "gamma", 0.98),
    ],
)
def test_active_config_corruption(chain, section, key, value):
    metadata = read_metadata(chain[3000])
    target = (
        metadata["train_cfg"][section]
        if section in ("runner", "algorithm")
        else metadata[section]
    )
    target[key] = value
    write_metadata(chain[3000], metadata)
    with pytest.raises(RuntimeError):
        launcher.validate_parent(options_for(chain, 3000), chain[3000])


def test_raw_config_drift_is_not_repaired(chain):
    path = (
        launcher.followup.original_cfg_source_dir(chain[3000]) / "go2/go2jump_config.py"
    )
    launcher.followup._rewrite_weights(path, {"jump_launch_velocity": 1.0})
    before = path.read_bytes()
    with pytest.raises(RuntimeError):
        launcher.validate_parent(options_for(chain, 3000), chain[3000])
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "arguments",
    [
        ["--checkpoint", "1000"],
        ["--checkpoint", "5000"],
        ["--max_iterations", "3000"],
        ["--device", "cpu"],
        ["--num_envs", "2"],
        ["--parent-run", "../escape"],
        ["--parent-sha256", "bad"],
    ],
)
def test_cli_rejects_unapproved_inputs(arguments):
    with pytest.raises(SystemExit):
        launcher.parse_options(command() + arguments)


def test_api_rejects_cap_even_without_cli(chain):
    options = copy.copy(options_for(chain, 4000))
    options.checkpoint = 5000
    with pytest.raises(ValueError):
        launcher.validate_parent(options, chain[4000])


@pytest.mark.parametrize("iteration", [3000, 4000])
def test_recursive_gate_rechecks_actual_ancestor_vitals(chain, iteration):
    ancestor = chain[3000]
    write_rows(
        ancestor, rows(0, 0, launcher.expected_reward_keys(read_metadata(ancestor)))
    )
    (ancestor / "all_reward_plateau_decision.json").write_text('{"continue": true}')
    with pytest.raises(RuntimeError, match="plateau"):
        launcher.validate_parent(options_for(chain, iteration), chain[iteration])


@pytest.mark.parametrize(
    "field,value",
    [
        ("starting_iteration", 0),
        ("study_identifier", launcher.STUDY_IDENTIFIER),
        ("checkpoint_loaded", False),
        ("optimizer_restored", False),
        ("parent_sha256", "0" * 64),
        (
            "learning_rate_alignment",
            {"aligned_scalar": 0.1, "restored_actor_optimizer_lr": 0.2},
        ),
    ],
)
def test_historical_base_must_be_audited_v26_continuation(chain, field, value):
    parent = chain[2000]
    metadata = read_metadata(parent)
    metadata[field] = value
    write_metadata(parent, metadata)
    with pytest.raises(RuntimeError):
        launcher.validate_parent(options_for(chain, 2000), parent)


@pytest.mark.parametrize("which", ["weights", "termination_weight"])
def test_consistently_dropped_configured_term_is_not_silent(chain, which):
    parent = chain[3000]
    metadata = read_metadata(parent)
    values = rows(1, 1.2, launcher.expected_reward_keys(metadata))
    name = next(iter(metadata["active_reward_config"][which]))
    for row in values:
        del row[f"rewards/{name}"]
    write_rows(parent, values)
    with pytest.raises(RuntimeError, match="reward_keys"):
        launcher.completed_decision(parent, 3000)


def test_constant_zero_landing_does_not_hide_changing_other_reward(chain):
    parent = chain[3000]
    keys = launcher.expected_reward_keys(read_metadata(parent))
    values = rows(0, 0, keys)
    for row in values[800:]:
        row["rewards/jump_launch_velocity"] = 1
    write_rows(parent, values)
    decision = launcher.completed_decision(parent, 3000)
    assert decision["continue"]
    assert decision["terms"]["rewards/jump_landing"]["flat"]
