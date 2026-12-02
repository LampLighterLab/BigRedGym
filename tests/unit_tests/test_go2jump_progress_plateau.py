"""V26 synthetic artifact/real Adam oracles; no simulation or PPO learning."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from docs.plans.supplements.jump_controller import evaluate_checkpoint as evaluator
from docs.plans.supplements.jump_controller import train_progress_plateau as launcher
from gym.utils.helpers import class_to_dict

from . import test_go2jump_followup as fixtures
from .test_go2jump_plateau import rows


def command(checkpoint=1000, parent=None, digest=None):
    return [
        "--parent-run",
        parent or launcher.PARENT_RUN,
        "--checkpoint",
        str(checkpoint),
        "--parent-sha256",
        digest or launcher.PARENT_SHA256,
        "--run_name",
        "unit-v26",
    ]


def write_metadata(path, metadata):
    (path / "branch_metadata.json").write_text(json.dumps(metadata))


def read_metadata(path):
    return json.loads((path / "branch_metadata.json").read_text())


@pytest.fixture
def chain(tmp_path, monkeypatch):
    followup = launcher.followup
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    paths = {}
    for iteration in (1000, 2000, 3000):
        name = launcher.PARENT_RUN if iteration == 1000 else f"stage-{iteration}"
        path = tmp_path / "logs/go2jump" / name
        paths[iteration] = path
        if iteration == 1000:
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
        if iteration == 1000:
            # Pin real synthetic bytes, not a hash stub that conceals corruption.
            digest = followup._sha256(path / "model_1000.pt")
            monkeypatch.setattr(launcher, "PARENT_SHA256", digest)
            monkeypatch.setitem(launcher.CONTRACT, "initial_parent_sha256", digest)
        opts = SimpleNamespace(
            branch="continue_x10",
            checkpoint=iteration - 1000,
            device="cuda:0",
            num_envs=4096,
            run_name=f"fixture-{iteration}",
        )
        env, cfg = launcher.build_configs(opts, path)
        if iteration == 1000:
            cfg.runner.resume = False
            cfg.runner.load_run = cfg.runner.checkpoint = -1
        else:
            cfg.runner.load_run = paths[iteration - 1000].name
        expected_env, expected_train = followup.fresh.runtime_expectations(env, cfg)
        expected_train["log_dir"] = str(path)
        expected_train["runner"]["replay"] = {"enabled": False}
        geometry = followup.rollout_geometry(
            SimpleNamespace(
                env=SimpleNamespace(
                    num_envs=4096, dt=expected_env["control"]["ctrl_dt"]
                ),
                num_steps_per_env=16,
                alg_cfg=expected_train["algorithm"],
            ),
            1000,
        )
        metadata = {
            "study_kind": launcher.v25.STUDY_KIND
            if iteration == 1000
            else launcher.STUDY_KIND,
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
            "checkpoint_loaded": iteration != 1000,
            "optimizer_restored": iteration != 1000,
            "snapshot_source_hashes": followup._source_hashes(
                followup.original_cfg_source_dir(path)
            ),
            "rollout_geometry": geometry,
        }
        if iteration == 1000:
            metadata.update(
                starting_timesteps=0,
                fresh_optimizer_states_empty=True,
                fresh_initial_sigma=[1.0] * 12,
            )
        else:
            previous = paths[iteration - 1000]
            metadata.update(
                study_identifier=launcher.STUDY_IDENTIFIER,
                plateau_contract=launcher.CONTRACT,
                parent_run=str(previous),
                parent_checkpoint=str(previous / f"model_{iteration - 1000}.pt"),
                parent_sha256=followup._sha256(
                    previous / f"model_{iteration - 1000}.pt"
                ),
                parent_metadata_sha256=followup._sha256(
                    previous / "branch_metadata.json"
                ),
                parent_source_hashes=followup._source_hashes(
                    followup.original_cfg_source_dir(previous)
                ),
                parent_study_kind=read_metadata(previous)["study_kind"],
                parent_plateau_decision=None
                if iteration == 2000
                else launcher.read_decision(previous),
                validated_restoration=dict.fromkeys(launcher.RESTORED_STATES, True),
                learning_rate_alignment={
                    "aligned_scalar": 0.00017,
                    "restored_actor_optimizer_lr": 0.00017,
                },
            )
        write_metadata(path, metadata)
        (path / "vitals.jsonl").write_text(
            "\n".join(map(json.dumps, rows(1, 1.05 if iteration == 1000 else 1.1)))
        )
    return paths


def options_for(chain, checkpoint):
    parent = chain[checkpoint]
    return launcher.parse_options(
        command(
            checkpoint,
            parent.name,
            launcher.followup._sha256(parent / f"model_{checkpoint}.pt"),
        )
    )


@pytest.mark.parametrize("checkpoint", [1000, 2000, 3000])
def test_valid_chain_and_checkpoint_override(chain, checkpoint):
    parent = chain[checkpoint]
    before = launcher.followup._source_hashes(parent)
    opts = options_for(chain, checkpoint)
    metadata, decision = launcher.validate_parent(opts, parent)
    assert metadata["final_iteration"] == checkpoint
    assert decision is None if checkpoint == 1000 else decision["continue"]
    env, cfg = launcher.build_configs(opts, parent)
    args = launcher.make_setup_args(opts, parent)
    assert cfg.runner.checkpoint == args.checkpoint == checkpoint
    assert cfg.runner.load_run == args.load_run == parent.name
    assert cfg.runner.max_iterations == args.max_iterations == 1000
    assert cfg.runner.save_interval == args.save_interval == 100
    assert cfg.runner.resume and args.resume and not args.original_cfg
    assert args.headless and args.disable_wandb
    assert env.seed == cfg.seed == args.seed == 17
    assert env.env.num_envs == 4096
    assert cfg.critic.reward.weights.jump_launch_velocity == 10
    assert cfg.critic.reward.weights.jump_launch_delay == 1.1
    assert (
        evaluator.select_launch_reward_accounting(parent)["launch_reward_accounting"]
        == "best_progress"
    )
    assert launcher.followup._source_hashes(parent) == before


@pytest.mark.parametrize(
    "field,value",
    [
        ("study_kind", "continue_x10"),
        ("launch_reward_accounting", "integrated"),
        ("launch_score_form", "linear"),
        ("launch_exit_mode", "contact"),
        ("landing_qualification", "any"),
        ("prepare_only", True),
        ("sigma_intervention", "reset"),
        ("checkpoint_loaded", False),
        ("optimizer_restored", False),
        ("study_identifier", "v24"),
        ("plateau_contract", {}),
        ("snapshot_source_hashes", {}),
        ("parent_source_hashes", {}),
        ("parent_metadata_sha256", "0" * 64),
        ("parent_sha256", "0" * 64),
        ("parent_checkpoint", "other"),
        ("parent_run", "/wrong"),
        ("parent_study_kind", "other"),
        ("parent_plateau_decision", {}),
        ("validated_restoration", {}),
        ("additional_updates", 3000),
        ("starting_iteration", 0),
        ("final_iteration", 4000),
        ("fresh_optimizer_states_empty", True),
        ("fresh_initial_sigma", [1.0] * 12),
    ],
)
def test_invalid_metadata_blocks_setup(chain, monkeypatch, field, value):
    parent = chain[2000]
    metadata = read_metadata(parent)
    metadata[field] = value
    write_metadata(parent, metadata)
    setup = Mock()
    monkeypatch.setattr(launcher.followup.train, "setup", setup)
    with pytest.raises((RuntimeError, FileNotFoundError)):
        launcher.main(
            command(2000, parent.name, options_for(chain, 2000).parent_sha256)
        )
    setup.assert_not_called()


@pytest.mark.parametrize("field", ["launch_reward_accounting", "env_cfg", "train_cfg"])
def test_missing_metadata_is_not_legacy(chain, field):
    metadata = read_metadata(chain[1000])
    del metadata[field]
    write_metadata(chain[1000], metadata)
    with pytest.raises(KeyError):
        launcher.validate_parent(options_for(chain, 1000), chain[1000])


@pytest.mark.parametrize(
    "field,value",
    [
        ("checkpoint_loaded", True),
        ("optimizer_restored", True),
        ("fresh_optimizer_states_empty", False),
        ("validated_restoration", {}),
        ("learning_rate_alignment", {}),
        ("parent_run", "pretend-parent"),
    ],
)
def test_fresh_parent_not_misrepresented_as_restored(chain, field, value):
    metadata = read_metadata(chain[1000])
    metadata[field] = value
    write_metadata(chain[1000], metadata)
    with pytest.raises(RuntimeError):
        launcher.validate_parent(options_for(chain, 1000), chain[1000])


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("env_cfg", "seed", 18),
        ("train_cfg", "seed", 18),
        ("runner", "checkpoint", 1000),
        ("runner", "save_interval", 200),
        ("runner", "device", "cpu"),
        ("algorithm", "rollout_size", 4096),
        ("algorithm", "batch_size", 1024),
        ("algorithm", "gamma", 0.98),
        ("algorithm", "lam", 0.9),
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


def test_weights_and_snapshot_corruption_are_not_repaired(chain):
    target = (
        launcher.followup.original_cfg_source_dir(chain[2000]) / "go2/go2jump_config.py"
    )
    launcher.followup._rewrite_weights(target, {"jump_launch_velocity": 1.0})
    before = target.read_bytes()
    with pytest.raises(RuntimeError):
        launcher.validate_parent(options_for(chain, 2000), chain[2000])
    assert target.read_bytes() == before


@pytest.mark.parametrize("iteration", [1000, 2000])
def test_ancestor_checkpoint_corruption(chain, iteration):
    (chain[iteration] / f"model_{iteration}.pt").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="sha256"):
        launcher.validate_parent(options_for(chain, 3000), chain[3000])


@pytest.mark.parametrize("iteration", [2000, 3000])
def test_recomputed_gates_ignore_cached_permission(chain, iteration):
    (chain[iteration] / "vitals.jsonl").write_text(
        "\n".join(map(json.dumps, rows(1, 1.05)))
    )
    (chain[iteration] / "plateau_decision.json").write_text('{"continue": true}')
    with pytest.raises(RuntimeError, match="plateau"):
        launcher.validate_parent(options_for(chain, 3000), chain[3000])


@pytest.mark.parametrize("last,allowed", [(1.05, False), (1.050001, True), (0, False)])
def test_strict_threshold_and_cap(tmp_path, last, allowed):
    assert launcher.plateau_decision is launcher.plateau.plateau_decision
    (tmp_path / "vitals.jsonl").write_text("\n".join(map(json.dumps, rows(1, last))))
    for iteration in (2000, 3000, 4000):
        decision = launcher.completed_decision(tmp_path, iteration)
        assert decision["continue"] is allowed
        assert decision["budget_exhausted"] is (iteration == 4000)
        assert decision["eligible_extra_updates"] == (
            1000 if allowed and iteration < 4000 else 0
        )


@pytest.mark.parametrize("checkpoint", [1000, 2000, 3000])
@pytest.mark.parametrize("prepare_only", [True, False])
def test_mocked_prepare_restore_geometry_snapshot_and_no_sigma_reset(
    chain, monkeypatch, checkpoint, prepare_only
):
    parent = chain[checkpoint]
    out = parent.parent / "output"
    out.mkdir()
    prepared = {}

    def setup(args, env, cfg):
        assert cfg.runner.checkpoint == args.checkpoint == checkpoint
        launcher.followup.fresh.task_registry.convert_frequencies_to_params(env, cfg)
        cfg.log_dir = str(out)
        cfg.runner.replay = {"enabled": False}
        runner = fixtures.fake_runner(env, cfg, continuing=True)
        runner.it = checkpoint
        runner.env.set_launch_reward_accounting = lambda v: setattr(
            runner.env, "launch_reward_accounting", v
        )
        prepared["runner"] = runner
        prepared["sigma"] = runner.alg.actor.std.detach().clone()
        prepared["saved"] = fixtures.checkpoint_state(runner)
        prepared["saved"]["iter"] = checkpoint
        return cfg, runner

    monkeypatch.setattr(launcher.followup.train, "setup", setup)
    load = Mock(side_effect=lambda *a, **k: prepared["saved"])
    monkeypatch.setattr(torch, "load", load)

    def fake_train(cfg, runner):
        (out / "vitals.jsonl").write_text("\n".join(map(json.dumps, rows())))

    learn = Mock(side_effect=fake_train)
    monkeypatch.setattr(launcher.followup.train, "train", learn)
    opts = options_for(chain, checkpoint)
    cmd = command(checkpoint, parent.name, opts.parent_sha256)
    if prepare_only:
        cmd += ["--prepare-only", "--device", "cpu", "--num_envs", "2"]
    before = launcher.followup._source_hashes(parent)
    launcher.main(cmd)
    assert launcher.followup._source_hashes(parent) == before
    load.assert_called_once_with(
        parent / f"model_{checkpoint}.pt", map_location="cpu", weights_only=True
    )
    assert learn.call_count == (0 if prepare_only else 1)
    runner = prepared["runner"]
    assert torch.equal(runner.alg.actor.std, prepared["sigma"])
    assert runner.alg.learning_rate == 0.00017
    assert runner.alg.critic_optimizer.param_groups[0]["lr"] == 0.00023
    runner.env._backend.close.assert_called_once()
    meta = read_metadata(out)
    assert meta["study_kind"] == launcher.STUDY_KIND
    assert meta["study_identifier"] == launcher.STUDY_IDENTIFIER
    assert meta["launch_reward_accounting"] == "best_progress"
    assert meta["validated_restoration"] == dict.fromkeys(
        launcher.RESTORED_STATES, True
    )
    assert meta["checkpoint_loaded"] and meta["optimizer_restored"]
    assert meta["sigma_intervention"] is None
    assert (
        "fresh_initial_sigma" not in meta and "fresh_optimizer_states_empty" not in meta
    )
    assert meta["final_iteration"] == checkpoint + 1000
    geometry = meta["rollout_geometry"]
    assert geometry["num_envs"] == (2 if prepare_only else 4096)
    assert geometry["policy_steps_per_env"] == (32768 if prepare_only else 16)
    assert geometry["total_transitions"] == 65_536_000
    saved = launcher.followup.load_original_cfgs_from_run("go2jump", out)
    original = launcher.followup.study_configs("continue_x10", parent)
    assert [class_to_dict(c) for c in saved] == [class_to_dict(c) for c in original]
    assert meta["snapshot_source_hashes"] == launcher.followup._source_hashes(
        launcher.followup.original_cfg_source_dir(out)
    )
    decision_file = out / "plateau_decision.json"
    assert decision_file.exists() is not prepare_only
    if not prepare_only:
        decision = json.loads(decision_file.read_text())
        assert decision["budget_exhausted"] is (checkpoint == 3000)
        assert decision["eligible_extra_updates"] == (0 if checkpoint == 3000 else 1000)


@pytest.mark.parametrize("key", [*launcher.RESTORED_STATES, "iter"])
def test_restore_corruption_rejected(chain, key):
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
    elif "optimizer" in key:
        saved[key]["state"][0]["exp_avg"].add_(1)
    else:
        saved[key]["weight"].add_(1)
    with pytest.raises(RuntimeError):
        launcher.audit_runner(runner, cfg, expected_env, expected_train, saved, 2000)


@pytest.mark.parametrize("target", ["checkpoint", "metadata", "source"])
def test_artifacts_changed_during_setup_cannot_train(chain, monkeypatch, target):
    parent = chain[1000]
    opts = options_for(chain, 1000)
    backend = Mock()
    runner = SimpleNamespace(env=SimpleNamespace(_backend=backend, num_envs=4096))
    out = parent.parent / "output"

    def setup(args, env, cfg):
        cfg.log_dir = str(out)
        if target == "checkpoint":
            (parent / "model_1000.pt").write_bytes(b"changed after validation")
        elif target == "metadata":
            with (parent / "branch_metadata.json").open("a") as stream:
                stream.write("\n")
        else:
            source = launcher.followup.original_cfg_source_dir(parent)
            (source / "tampered.py").write_text("# changed after validation\n")
        return cfg, runner

    monkeypatch.setattr(launcher.followup.train, "setup", setup)
    monkeypatch.setattr(torch, "load", Mock(return_value={}))
    monkeypatch.setattr(launcher, "audit_runner", Mock(return_value={}))
    learn = Mock()
    monkeypatch.setattr(launcher.followup.train, "train", learn)
    with pytest.raises(RuntimeError, match="parent\\."):
        launcher.main(command(1000, parent.name, opts.parent_sha256))
    learn.assert_not_called()
    backend.close.assert_called_once()


def test_missing_metadata_cannot_setup(chain, monkeypatch):
    (chain[1000] / "branch_metadata.json").unlink()
    setup = Mock()
    monkeypatch.setattr(launcher.followup.train, "setup", setup)
    with pytest.raises(FileNotFoundError):
        launcher.main(command())
    setup.assert_not_called()


@pytest.mark.parametrize("field", ["active_reward_config", "rollout_geometry"])
def test_recorded_reward_and_geometry_corruption(chain, field):
    metadata = read_metadata(chain[1000])
    if field == "active_reward_config":
        metadata[field]["weights"]["jump_launch_velocity"] = 1.0
    else:
        metadata[field]["num_envs"] = 2
    write_metadata(chain[1000], metadata)
    with pytest.raises(RuntimeError):
        launcher.validate_parent(options_for(chain, 1000), chain[1000])


def test_zero_baseline_and_invalid_rows():
    assert launcher.plateau_decision(rows(0, 0))["plateau"]
    assert launcher.plateau_decision(rows(0, 1))["continue"]
    for invalid in (float("nan"), float("inf"), -1, "1"):
        with pytest.raises(ValueError):
            launcher.plateau_decision(rows(1, invalid))
    with pytest.raises(ValueError):
        launcher.plateau_decision(rows()[:-1])


@pytest.mark.parametrize(
    "arguments",
    [
        ["--checkpoint", "4000"],
        ["--checkpoint", "0"],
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
