"""V23 artifact and mocked-runner oracles; no simulator or training."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from docs.plans.supplements.jump_controller import train_plateau_extension as launcher
from gym.utils.helpers import class_to_dict

from . import test_go2jump_followup as fixtures
from .test_go2jump_plateau import rows


def command(checkpoint=4000, parent=None, digest=None):
    return [
        "--parent-run",
        parent or launcher.PARENT_RUN,
        "--checkpoint",
        str(checkpoint),
        "--parent-sha256",
        digest or launcher.PARENT_SHA256,
        "--run_name",
        "unit-v23",
    ]


def write_metadata(path, metadata):
    (path / "branch_metadata.json").write_text(json.dumps(metadata))


@pytest.fixture
def chain(tmp_path, monkeypatch):
    followup = launcher.followup
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    real_hash = followup._sha256

    def checkpoint_hash(path):
        path = Path(path)
        if path.name == "model_4000.pt" and path.parent.name == launcher.PARENT_RUN:
            return launcher.PARENT_SHA256
        if path.name == "model_2000.pt" and path.parent.name == launcher.v22.PARENT_RUN:
            return launcher.v22.PARENT_SHA256
        return real_hash(path)

    monkeypatch.setattr(followup, "_sha256", checkpoint_hash)
    paths = {}
    for iteration in (2000, 3000, 4000, 5000, 6000):
        name = {
            2000: launcher.v22.PARENT_RUN,
            4000: launcher.PARENT_RUN,
        }.get(iteration, f"stage-{iteration}")
        path = tmp_path / "logs/go2jump" / name
        paths[iteration] = path
        if iteration == 2000:
            followup.save_original_cfg_to_logs(
                str(path), str(followup.ROOT / "gym/envs")
            )
            followup._rewrite_weights(
                followup.original_cfg_source_dir(path) / "go2/go2jump_config.py",
                {"jump_launch_velocity": 10.0},
            )
            previous = path.parent / "x10-1000"
        else:
            previous = paths[iteration - 1000]
            followup.save_study_snapshot(path, "continue_x10", previous)
        options = SimpleNamespace(
            branch="continue_x10",
            checkpoint=iteration - 1000,
            num_envs=4096,
            device="cuda:0",
            run_name=f"fixture-{iteration}",
        )
        env, cfg = launcher.build_configs(options, path)
        cfg.runner.load_run = previous.name
        expected_env, expected_train = followup.fresh.runtime_expectations(env, cfg)
        expected_train["log_dir"] = str(path)
        expected_train["runner"]["replay"] = {"enabled": False}
        metadata = {
            "study_kind": "continue_x10"
            if iteration == 2000
            else (
                launcher.v22.STUDY_KIND if iteration <= 4000 else launcher.STUDY_KIND
            ),
            "branch": "concave_launch",
            **followup.SELECTORS,
            "prepare_only": False,
            "sigma_intervention": None,
            "starting_iteration": iteration - 1000,
            "final_iteration": iteration,
            "additional_updates": 1000,
            "parent_run": str(previous),
            "env_cfg": expected_env,
            "train_cfg": expected_train,
            "active_reward_config": expected_train["critic"]["reward"],
            "arguments": {"run_name": options.run_name},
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
        if iteration >= 3000:
            prior = json.loads((previous / "branch_metadata.json").read_text())
            metadata.update(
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
                parent_study_kind=prior["study_kind"],
                plateau_contract=launcher.v22.CONTRACT
                if iteration <= 4000
                else launcher.CONTRACT,
            )
        write_metadata(path, metadata)
        (path / f"model_{iteration}.pt").write_bytes(str(iteration).encode())
        # Initial 4000 has plateaued and V22 explicitly exhausted its budget.
        data = rows(1, 1.05 if iteration == 4000 else 1.1)
        (path / "vitals.jsonl").write_text("\n".join(map(json.dumps, data)))
        (path / "plateau_decision.json").write_text(
            json.dumps(
                {
                    "continue": False if iteration == 4000 else True,
                    "eligible_extra_updates": 0 if iteration == 4000 else 1000,
                    "budget_exhausted": iteration == 4000,
                }
            )
        )
    return paths


def options_for(chain, checkpoint):
    path = chain[checkpoint]
    return launcher.parse_options(
        command(
            checkpoint,
            path.name,
            launcher.followup._sha256(path / f"model_{checkpoint}.pt"),
        )
    )


@pytest.mark.parametrize("checkpoint", [4000, 5000, 6000])
def test_routing_budget_config_and_snapshot_immutability(chain, checkpoint):
    parent = chain[checkpoint]
    before = launcher.followup._source_hashes(parent)
    defaults = launcher.followup._source_hashes(launcher.followup.ROOT / "gym/envs")
    opts = options_for(chain, checkpoint)
    metadata, decision = launcher.validate_parent(opts, parent)
    assert metadata["final_iteration"] == checkpoint
    assert decision["continue"] is (checkpoint != 4000)
    env, cfg = launcher.build_configs(opts, parent)
    args = launcher.make_setup_args(opts, parent)
    assert args.checkpoint == cfg.runner.checkpoint == checkpoint
    assert args.load_run == cfg.runner.load_run == parent.name
    assert args.max_iterations == cfg.runner.max_iterations == 1000
    assert args.save_interval == cfg.runner.save_interval == 100
    assert args.resume and cfg.runner.resume and not args.original_cfg
    assert args.headless and args.disable_wandb
    assert env.seed == cfg.seed == args.seed == 17
    assert env.env.num_envs == 4096
    snapshot = parent.parent / "snapshot"
    launcher.followup.save_study_snapshot(snapshot, "continue_x10", parent)
    original = launcher.followup.study_configs("continue_x10", parent)
    saved = launcher.followup.load_original_cfgs_from_run("go2jump", snapshot)
    assert [class_to_dict(c) for c in original] == [class_to_dict(c) for c in saved]
    assert launcher.followup._source_hashes(parent) == before
    assert (
        launcher.followup._source_hashes(launcher.followup.ROOT / "gym/envs")
        == defaults
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("study_kind", "other"),
        ("plateau_contract", {}),
        ("launch_score_form", "linear"),
        ("launch_exit_mode", "contact_only"),
        ("landing_qualification", "any"),
        ("starting_iteration", 2000),
        ("final_iteration", 5000),
        ("additional_updates", 2000),
        ("prepare_only", True),
        ("sigma_intervention", "reset"),
        ("checkpoint_loaded", False),
        ("optimizer_restored", False),
        ("parent_sha256", "0" * 64),
        ("parent_checkpoint", "other"),
        ("parent_metadata_sha256", "0" * 64),
        ("parent_source_hashes", {}),
        ("snapshot_source_hashes", {}),
        ("parent_study_kind", "other"),
    ],
)
def test_invalid_parent_rejected_before_setup(chain, monkeypatch, field, value):
    parent = chain[4000]
    meta = json.loads((parent / "branch_metadata.json").read_text())
    meta[field] = value
    write_metadata(parent, meta)
    setup = Mock()
    monkeypatch.setattr(launcher.followup.train, "setup", setup)
    with pytest.raises(RuntimeError):
        launcher.main(command())
    setup.assert_not_called()


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("env_cfg", "seed", 18),
        ("train_cfg", "seed", 18),
        ("runner", "save_interval", 200),
        ("runner", "max_iterations", 2000),
        ("runner", "checkpoint", 2000),
        ("runner", "device", "cpu"),
        ("algorithm", "rollout_size", 4096),
    ],
)
def test_recorded_actual_settings_must_match(chain, section, key, value):
    parent = chain[4000]
    meta = json.loads((parent / "branch_metadata.json").read_text())
    if section in ("runner", "algorithm"):
        meta["train_cfg"][section][key] = value
    else:
        meta[section][key] = value
    write_metadata(parent, meta)
    with pytest.raises(RuntimeError):
        launcher.validate_parent(options_for(chain, 4000), parent)


def test_wrong_hash_and_pinned_identity(chain):
    opts = options_for(chain, 4000)
    opts.parent_sha256 = "0" * 64
    with pytest.raises(RuntimeError, match="sha256"):
        launcher.validate_parent(opts, chain[4000])
    opts.parent_sha256 = launcher.PARENT_SHA256
    with pytest.raises(RuntimeError):
        launcher.validate_parent(opts, chain[3000])


@pytest.mark.parametrize("checkpoint", [5000, 6000])
@pytest.mark.parametrize(
    "field", ["parent_run", "parent_checkpoint", "parent_sha256", "plateau_contract"]
)
def test_extension_lineage_contract_rejected(chain, checkpoint, field):
    parent = chain[checkpoint]
    metadata = json.loads((parent / "branch_metadata.json").read_text())
    if field == "parent_run":
        metadata[field] = str(chain[2000])
    elif field == "plateau_contract":
        metadata[field] = launcher.v22.CONTRACT
    else:
        metadata[field] = "other"
    write_metadata(parent, metadata)
    with pytest.raises(RuntimeError):
        launcher.validate_parent(options_for(chain, checkpoint), parent)


def test_ancestor_hash_is_rechecked(chain):
    (chain[5000] / "model_5000.pt").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="sha256"):
        launcher.validate_parent(options_for(chain, 6000), chain[6000])


def test_checkpoint_changed_during_setup_cannot_train(chain, monkeypatch):
    original_hash = launcher.followup._sha256
    prepared = {"loaded": False}
    backend = Mock()
    runner = SimpleNamespace(env=SimpleNamespace(_backend=backend))

    def setup(args, env, cfg):
        prepared["loaded"] = True
        return cfg, runner

    def checkpoint_hash(path):
        if prepared["loaded"] and Path(path).suffix == ".pt":
            return "changed"
        return original_hash(path)

    monkeypatch.setattr(launcher.followup, "_sha256", checkpoint_hash)
    monkeypatch.setattr(launcher.followup.train, "setup", setup)
    monkeypatch.setattr(torch, "load", Mock(return_value={}))
    monkeypatch.setattr(launcher.followup, "audit_continuation", Mock(return_value={}))
    learn = Mock()
    monkeypatch.setattr(launcher.followup.train, "train", learn)
    with pytest.raises(RuntimeError, match="parent.sha256.after_load"):
        launcher.main(command())
    learn.assert_not_called()
    backend.close.assert_called_once()


@pytest.mark.parametrize("checkpoint", [5000, 6000])
def test_snapshot_config_not_silently_overridden(chain, checkpoint):
    parent = chain[checkpoint]
    target = launcher.followup.original_cfg_source_dir(parent) / "go2/go2jump_config.py"
    launcher.followup._rewrite_weights(target, {"jump_torque": -0.123})
    before = target.read_bytes()
    with pytest.raises(RuntimeError, match="parent.chain.train"):
        launcher.validate_parent(options_for(chain, checkpoint), parent)
    assert target.read_bytes() == before


@pytest.mark.parametrize("ancestor", [3000, 5000, 6000])
def test_recompute_every_stage_ignores_fake_json(chain, ancestor):
    parent = chain[ancestor]
    (parent / "vitals.jsonl").write_text("\n".join(map(json.dumps, rows(1, 1.05))))
    (parent / "plateau_decision.json").write_text('{"continue": true}')
    # Descendant's cached metadata decision is deliberately also a lie.
    meta = json.loads((chain[6000] / "branch_metadata.json").read_text())
    meta["parent_plateau_decision"] = {"continue": True}
    write_metadata(chain[6000], meta)
    with pytest.raises(RuntimeError, match="plateau"):
        launcher.validate_parent(options_for(chain, 6000), chain[6000])


@pytest.mark.parametrize("checkpoint", [4000, 5000, 6000])
@pytest.mark.parametrize("prepare_only", [True, False])
def test_mocked_setup_exact_audit_geometry_and_cap(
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
    assert learn.call_count == (0 if prepare_only else 1)
    load.assert_called_once_with(
        parent / f"model_{checkpoint}.pt", map_location="cpu", weights_only=True
    )
    runner = prepared["runner"]
    assert torch.equal(runner.alg.actor.std, prepared["sigma"])
    assert runner.alg.learning_rate == 0.00017
    assert runner.alg.critic_optimizer.param_groups[0]["lr"] == 0.00023
    runner.env._backend.close.assert_called_once()
    meta = json.loads((out / "branch_metadata.json").read_text())
    assert meta["study_kind"] == launcher.STUDY_KIND
    assert meta["branch"] == "concave_launch"
    assert meta["starting_iteration"] == checkpoint
    assert meta["final_iteration"] == checkpoint + 1000
    assert meta["additional_updates"] == 1000
    assert meta["plateau_contract"] == launcher.CONTRACT
    assert meta["validated_restoration"] == dict.fromkeys(
        prepared["saved"].keys() - {"iter"}, True
    )
    assert meta["sigma_intervention"] is None
    assert "fresh_optimizer_states_empty" not in meta
    assert "fresh_initial_sigma" not in meta
    geometry = meta["rollout_geometry"]
    assert geometry["total_transitions"] == 65_536_000
    assert geometry["num_envs"] == (2 if prepare_only else 4096)
    assert runner.num_steps_per_env == (32768 if prepare_only else 16)
    decision_file = out / "plateau_decision.json"
    assert decision_file.exists() is not prepare_only
    if not prepare_only:
        decision = json.loads(decision_file.read_text())
        assert decision["eligible_extra_updates"] == (0 if checkpoint == 6000 else 1000)
        assert decision["budget_exhausted"] is (checkpoint == 6000)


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
def test_exact_restore_audit_rejects_any_tree(chain, key):
    parent = chain[4000]
    opts = options_for(chain, 4000)
    env, cfg = launcher.build_configs(opts, parent)
    expected_env, expected_train = launcher.followup.fresh.runtime_expectations(
        env, cfg
    )
    launcher.followup.fresh.task_registry.convert_frequencies_to_params(env, cfg)
    cfg.log_dir = "unused"
    cfg.runner.replay = {"enabled": False}
    runner = fixtures.fake_runner(env, cfg, continuing=True)
    runner.it = 4000
    saved = fixtures.checkpoint_state(runner)
    saved["iter"] = 4000
    if key == "iter":
        saved[key] -= 1
    elif "optimizer" in key:
        saved[key]["state"][0]["exp_avg"].add_(1)
    else:
        saved[key]["weight"].add_(1)
    with pytest.raises(RuntimeError):
        launcher.followup.audit_continuation(
            runner, cfg, expected_env, expected_train, saved, starting_iteration=4000
        )


@pytest.mark.parametrize(
    "arguments",
    [
        ["--checkpoint", "7000"],
        ["--checkpoint", "3000"],
        ["--max_iterations", "2000"],
        ["--device", "cpu"],
        ["--num_envs", "2"],
        ["--parent-run", "../escape"],
        ["--parent-sha256", "bad"],
    ],
)
def test_cli_rejects_unapproved_inputs(arguments):
    with pytest.raises(SystemExit):
        launcher.parse_options(command() + arguments)


def test_shared_decision_is_v22_function():
    assert launcher.plateau_decision is launcher.v22.plateau_decision
    assert launcher.CONTRACT["maximum_final_iteration"] == 7000
    assert launcher.CONTRACT["maximum_extra_updates"] == 3000
    assert launcher.v22.CONTRACT["maximum_final_iteration"] == 4000
