"""V22 analytic/artifact/mocked-setup oracles; no simulator or training."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from docs.plans.supplements.jump_controller import (
    train_plateau_continuation as launcher,
)
from gym.utils.helpers import class_to_dict
from gym.utils.logging_and_saving.local_code_save_helper import (
    save_original_cfg_to_logs,
)

from . import test_go2jump_followup as fixtures
from .go2jump_snapshot_fixtures import freeze_legacy_jump_manifest


def rows(previous=1.0, last=1.1):
    return [{} for _ in range(600)] + [
        {launcher.METRIC: value} for value in [previous] * 200 + [last] * 200
    ]


@pytest.mark.parametrize(
    ("previous", "last", "plateau"),
    [
        (1, 1.05, True),
        (1, 1.050001, False),
        (1, 0.8, True),
        (0, 0, True),
        (0, 1, False),
    ],
)
def test_analytic_plateau(previous, last, plateau):
    decision = launcher.plateau_decision(rows(previous, last))
    assert decision["plateau"] is plateau
    assert decision["continue"] is not plateau
    assert decision["previous_mean"] == previous
    assert decision["last_mean"] == last
    assert decision["eligible_extra_updates"] == (0 if plateau else 1000)
    assert decision["threshold"] == 0.05
    if previous == 0:
        assert decision["growth"] is None
        assert decision["reason"] == (
            "both_means_zero" if plateau else "zero_baseline_positive_last_mean"
        )
    else:
        assert decision["growth"] == pytest.approx((last - previous) / previous)


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), -float("inf"), -0.1, None]
)
@pytest.mark.parametrize("index", [600, 799, 800, 999])
def test_all_400_values_must_be_finite_nonnegative(value, index):
    data = rows()
    data[index][launcher.METRIC] = value
    with pytest.raises(ValueError):
        launcher.plateau_decision(data)


def test_missing_metric_and_exact_row_budget():
    data = rows()
    del data[600][launcher.METRIC]
    with pytest.raises(KeyError):
        launcher.plateau_decision(data)
    for size in (999, 1001):
        with pytest.raises(ValueError, match="exactly 1000"):
            launcher.plateau_decision([{}] * size)


def command(checkpoint=2000, parent=None, **kwargs):
    result = [
        "--parent-run",
        parent or launcher.PARENT_RUN,
        "--checkpoint",
        str(checkpoint),
        "--parent-sha256",
        launcher.PARENT_SHA256,
        "--run_name",
        "unit-v22",
    ]
    for name, value in kwargs.items():
        result.extend([f"--{name.replace('_', '-')}", str(value)])
    return result


@pytest.fixture
def parent(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    path = tmp_path / "logs/go2jump" / launcher.PARENT_RUN
    save_original_cfg_to_logs(str(path), str(launcher.followup.ROOT / "gym/envs"))
    freeze_legacy_jump_manifest(
        launcher.followup.original_cfg_source_dir(path), tmp_path
    )
    target = launcher.followup.original_cfg_source_dir(path) / "go2/go2jump_config.py"
    launcher.followup._rewrite_weights(target, {"jump_launch_velocity": 10.0})
    (path / "model_2000.pt").write_bytes(b"checkpoint fixture")
    metadata = {
        "study_kind": "continue_x10",
        "branch": "concave_launch",
        **launcher.followup.SELECTORS,
        "prepare_only": False,
        "sigma_intervention": None,
        "starting_iteration": 1000,
        "final_iteration": 2000,
        "additional_updates": 1000,
        "active_reward_config": {
            "weights": {
                **launcher.followup.fresh.WEIGHTS,
                "jump_launch_velocity": 10.0,
            }
        },
    }
    (path / "branch_metadata.json").write_text(json.dumps(metadata))
    # Mock only checkpoint identity. Source and metadata hashes remain real.
    real_hash = launcher.followup._sha256
    monkeypatch.setattr(
        launcher.followup,
        "_sha256",
        lambda path: (
            launcher.PARENT_SHA256 if Path(path).suffix == ".pt" else real_hash(path)
        ),
    )
    return path


def second_stage_parent(parent):
    path = parent.parent / "first-stage"
    launcher.followup.save_study_snapshot(path, "continue_x10", parent)
    metadata = json.loads((parent / "branch_metadata.json").read_text())
    metadata.update(
        {
            "study_kind": launcher.STUDY_KIND,
            "starting_iteration": 2000,
            "final_iteration": 3000,
            "parent_run": str(parent),
            "parent_checkpoint": str(parent / "model_2000.pt"),
            "parent_sha256": launcher.PARENT_SHA256,
            "plateau_contract": launcher.CONTRACT,
        }
    )
    (path / "branch_metadata.json").write_text(json.dumps(metadata))
    (path / "model_3000.pt").write_bytes(b"checkpoint fixture")
    (path / "vitals.jsonl").write_text("\n".join(map(json.dumps, rows())))
    return path


@pytest.mark.parametrize("checkpoint", [2000, 3000])
def test_config_budget_checkpoint_and_snapshot_immutability(parent, checkpoint):
    if checkpoint == 3000:
        parent = second_stage_parent(parent)
    before = launcher.followup._source_hashes(parent)
    defaults = launcher.followup._source_hashes(launcher.followup.ROOT / "gym/envs")
    opts = launcher.parse_options(command(checkpoint, parent.name))
    launcher.validate_parent(opts, parent)
    env, cfg = launcher.build_configs(opts, parent)
    args = launcher.make_setup_args(opts, parent)
    assert args.checkpoint == cfg.runner.checkpoint == checkpoint
    assert args.max_iterations == cfg.runner.max_iterations == 1000
    assert args.resume and cfg.runner.resume and not args.original_cfg
    assert env.seed == cfg.seed == args.seed == 17
    assert cfg.runner.save_interval == args.save_interval == 100
    assert env.env.num_envs == 4096
    raw_env, raw_cfg = launcher.followup.study_configs("continue_x10", parent)
    target = parent.parent / "snapshot"
    launcher.followup.save_study_snapshot(target, "continue_x10", parent)
    snap_env, snap_cfg = launcher.followup.load_original_cfgs_from_run(
        "go2jump", target
    )
    assert class_to_dict(snap_env) == class_to_dict(raw_env)
    assert class_to_dict(snap_cfg) == class_to_dict(raw_cfg)
    assert launcher.followup._source_hashes(parent) == before
    assert (
        launcher.followup._source_hashes(launcher.followup.ROOT / "gym/envs")
        == defaults
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("study_kind", "other"),
        ("launch_score_form", "linear"),
        ("launch_exit_mode", "contact_only"),
        ("landing_qualification", "any"),
        ("starting_iteration", 999),
        ("final_iteration", 3000),
        ("prepare_only", True),
        ("sigma_intervention", "reset"),
    ],
)
def test_metadata_rejected_before_setup(parent, monkeypatch, key, value):
    meta_path = parent / "branch_metadata.json"
    meta = json.loads(meta_path.read_text())
    meta[key] = value
    meta_path.write_text(json.dumps(meta))
    setup = Mock()
    monkeypatch.setattr(launcher.followup.train, "setup", setup)
    with pytest.raises(RuntimeError):
        launcher.main(command())
    setup.assert_not_called()


def test_pinned_sha_run_and_actual_weight_not_overridden(parent):
    opts = launcher.parse_options(command())
    opts.parent_sha256 = "0" * 64
    with pytest.raises(RuntimeError, match="sha256"):
        launcher.validate_parent(opts, parent)
    opts.parent_sha256 = launcher.PARENT_SHA256
    other = parent.with_name("other")
    parent.rename(other)
    with pytest.raises(RuntimeError, match="pinned_run"):
        launcher.validate_parent(opts, other)
    other.rename(parent)
    target = launcher.followup.original_cfg_source_dir(parent) / "go2/go2jump_config.py"
    launcher.followup._rewrite_weights(target, {"jump_launch_velocity": 1.0})
    before = target.read_bytes()
    with pytest.raises(RuntimeError, match="jump_launch_velocity"):
        launcher.validate_parent(opts, parent)
    assert target.read_bytes() == before


@pytest.mark.parametrize(
    "field", ["parent_run", "parent_sha256", "parent_checkpoint", "plateau_contract"]
)
def test_second_stage_lineage_rejects_tampering(parent, field):
    path = second_stage_parent(parent)
    meta_path = path / "branch_metadata.json"
    meta = json.loads(meta_path.read_text())
    meta[field] = "other"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(RuntimeError):
        launcher.validate_parent(launcher.parse_options(command(3000, path.name)), path)


def test_second_stage_recomputes_gate_ignores_claimed_decision(parent):
    path = second_stage_parent(parent)
    (path / "plateau_decision.json").write_text('{"continue": true}')
    (path / "vitals.jsonl").write_text("\n".join(map(json.dumps, rows(1, 1.05))))
    with pytest.raises(RuntimeError, match="plateau"):
        launcher.validate_parent(launcher.parse_options(command(3000, path.name)), path)


@pytest.mark.parametrize("weight", list(launcher.followup.fresh.WEIGHTS))
def test_parent_metadata_weights_must_match_study(parent, weight):
    meta_path = parent / "branch_metadata.json"
    metadata = json.loads(meta_path.read_text())
    metadata["active_reward_config"]["weights"][weight] = 0
    meta_path.write_text(json.dumps(metadata))
    with pytest.raises(RuntimeError, match=weight):
        launcher.validate_parent(launcher.parse_options(command()), parent)


def test_second_stage_saved_config_must_match_pinned_parent(parent):
    path = second_stage_parent(parent)
    target = launcher.followup.original_cfg_source_dir(path) / "go2/go2jump_config.py"
    # A change outside the four selected weights must not evade the lineage audit.
    launcher.followup._rewrite_weights(target, {"jump_torque": -0.123})
    before = target.read_bytes()
    with pytest.raises(RuntimeError, match="parent.chain.train"):
        launcher.validate_parent(launcher.parse_options(command(3000, path.name)), path)
    assert target.read_bytes() == before


def test_pin_checked_after_setup_before_training(parent, monkeypatch):
    original_hash = launcher.followup._sha256
    checkpoint_hashes = iter([launcher.PARENT_SHA256, "changed"])
    monkeypatch.setattr(
        launcher.followup,
        "_sha256",
        lambda path: (
            next(checkpoint_hashes)
            if Path(path).suffix == ".pt"
            else original_hash(path)
        ),
    )
    backend = Mock()
    runner = type("Runner", (), {"env": type("Env", (), {"_backend": backend})()})()
    monkeypatch.setattr(
        launcher.followup.train, "setup", lambda args, env, cfg: (cfg, runner)
    )
    monkeypatch.setattr(torch, "load", Mock(return_value={}))
    monkeypatch.setattr(launcher.followup, "audit_continuation", Mock(return_value={}))
    learn = Mock()
    monkeypatch.setattr(launcher.followup.train, "train", learn)
    with pytest.raises(RuntimeError, match="parent.sha256.after_load"):
        launcher.main(command())
    learn.assert_not_called()
    backend.close.assert_called_once()


@pytest.mark.parametrize("checkpoint", [2000, 3000])
@pytest.mark.parametrize("prepare_only", [True, False])
def test_mocked_setup_audit_metadata_and_no_prepare_training(
    parent,
    monkeypatch,
    checkpoint,
    prepare_only,
):
    if checkpoint == 3000:
        parent = second_stage_parent(parent)
    prepared = {}
    out = parent.parent / "output"
    out.mkdir()

    def setup(args, env_cfg, cfg):
        assert cfg.runner.checkpoint == args.checkpoint == checkpoint
        launcher.followup.fresh.task_registry.convert_frequencies_to_params(
            env_cfg, cfg
        )
        cfg.log_dir = str(out)
        cfg.runner.replay = {"enabled": False}
        runner = fixtures.fake_runner(env_cfg, cfg, continuing=True)
        runner.it = checkpoint
        prepared["runner"] = runner
        prepared["sigma"] = runner.alg.actor.std.detach().clone()
        saved = fixtures.checkpoint_state(runner)
        saved["iter"] = checkpoint
        prepared["saved"] = saved
        return cfg, runner

    monkeypatch.setattr(launcher.followup.train, "setup", setup)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: prepared["saved"])

    def fake_train(cfg, runner):
        (out / "vitals.jsonl").write_text("\n".join(map(json.dumps, rows())))

    learn = Mock(side_effect=fake_train)
    monkeypatch.setattr(launcher.followup.train, "train", learn)
    cmd = command(checkpoint, parent.name)
    if prepare_only:
        cmd += ["--prepare-only", "--device", "cpu", "--num_envs", "2"]
    launcher.main(cmd)
    assert learn.call_count == (0 if prepare_only else 1)
    runner = prepared["runner"]
    assert torch.equal(runner.alg.actor.std, prepared["sigma"])
    assert runner.alg.learning_rate == 0.00017
    runner.env._backend.close.assert_called_once()
    meta = json.loads((out / "branch_metadata.json").read_text())
    assert meta["study_kind"] == launcher.STUDY_KIND
    assert meta["branch"] == "concave_launch"
    assert meta["starting_iteration"] == checkpoint
    assert meta["final_iteration"] == checkpoint + 1000
    assert meta["additional_updates"] == 1000
    assert meta["plateau_contract"] == launcher.CONTRACT
    assert all(meta["validated_restoration"].values())
    assert meta["sigma_intervention"] is None
    assert meta["parent_sha256"] == launcher.PARENT_SHA256
    assert meta["train_cfg"]["runner"]["checkpoint"] == checkpoint
    assert meta["active_reward_config"]["weights"]["jump_launch_velocity"] == 10
    geometry = meta["rollout_geometry"]
    assert geometry["total_transitions"] == 65_536_000
    assert geometry["num_envs"] == (2 if prepare_only else 4096)
    assert (out / "plateau_decision.json").exists() is not prepare_only
    if not prepare_only:
        decision = json.loads((out / "plateau_decision.json").read_text())
        assert decision["eligible_extra_updates"] == (1000 if checkpoint == 2000 else 0)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--checkpoint", "4000"],
        ["--max_iterations", "2000"],
        ["--device", "cpu"],
        ["--num_envs", "2"],
        ["--parent-run", "../escape"],
    ],
)
def test_cli_rejects_unapproved_budget_or_inputs(arguments):
    with pytest.raises(SystemExit):
        launcher.parse_options(command() + arguments)


@pytest.mark.parametrize("checkpoint", [1000, 2000, 3000])
def test_shared_audit_iteration_parameter_backward_compatible(
    parent, tmp_path, checkpoint
):
    runner, cfg, env, train = fixtures.audit_fixture(tmp_path, parent, "continue_x10")
    runner.it = checkpoint
    saved = fixtures.checkpoint_state(runner)
    saved["iter"] = checkpoint
    kwargs = {} if checkpoint == 1000 else {"starting_iteration": checkpoint}
    audit = launcher.followup.audit_continuation(
        runner, cfg, env, train, saved, **kwargs
    )
    assert all(audit["validated_restoration"].values())
    saved["iter"] -= 1
    with pytest.raises(RuntimeError, match="checkpoint.iter"):
        launcher.followup.audit_continuation(runner, cfg, env, train, saved, **kwargs)
