"""Checkpoint continuation through the root training launcher."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import start_from_scratch_train as launcher


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "model_500.pt"
    torch.save(
        {
            "iter": 500,
            "actor_state_dict": {"weight": torch.ones(1)},
            "critic_state_dict": {},
            "optimizer_state_dict": {},
            "critic_optimizer_state_dict": {},
        },
        path,
    )
    metadata = {
        "experiment": "V05",
        "task": "go2jump_standing_reference",
        "requested_backend": "mujoco",
        "smoke": False,
        "scheduled_training_trigger": "ready_or_terminate",
        "env_cfg": {"seed": 17, "env": {"num_envs": 2048}},
    }
    (tmp_path / "branch_metadata.json").write_text(json.dumps(metadata))
    return path


def validate(path, plan=None, **overrides):
    options = dict(
        experiment="V05",
        backend="mujoco",
        task="go2jump_standing_reference",
        smoke=False,
    )
    options.update(overrides)
    return launcher.resume_checkpoint(
        path, plan or launcher.training_plan(experiment="V05"), **options
    )


def test_resume_validates_checkpoint_and_total_budget(checkpoint):
    assert validate(checkpoint)[:2] == (checkpoint, 500)
    with pytest.raises(ValueError, match="below the target"):
        validate(checkpoint, launcher.TrainingPlan("cuda:0", 2048, 500, 100, 17))


@pytest.mark.parametrize(
    "options", [{"backend": "vsim"}, {"experiment": "R3"}, {"smoke": True}]
)
def test_resume_rejects_incompatible_recipe(checkpoint, options):
    with pytest.raises(ValueError, match="mismatch|does not match"):
        validate(checkpoint, **options)


@pytest.mark.parametrize("worlds, seed", [(32, 17), (2048, 42)])
def test_resume_rejects_world_or_seed_changes(checkpoint, worlds, seed):
    with pytest.raises(ValueError, match="seed or environment"):
        validate(checkpoint, launcher.TrainingPlan("cuda:0", worlds, 1000, 100, seed))


@pytest.mark.parametrize("broken", ["nonfinite", "missing_optimizer"])
def test_resume_rejects_invalid_state(checkpoint, broken):
    saved = torch.load(checkpoint, weights_only=True)
    if broken == "nonfinite":
        saved["actor_state_dict"]["weight"].fill_(float("nan"))
    else:
        del saved["optimizer_state_dict"]
    torch.save(saved, checkpoint)
    with pytest.raises(ValueError, match="finite model and both optimizer"):
        validate(checkpoint)


def test_resume_restores_optimizer_iteration_and_reference_schedule(
    checkpoint, tmp_path, monkeypatch
):
    run = tmp_path / "continued"
    run.mkdir()
    backend = Mock()
    env = SimpleNamespace(
        _backend=backend,
        launch_score_form="concave",
        launch_exit_mode="contact_and_velocity",
        landing_qualification="valid_launch",
        launch_reward_accounting="best_progress",
        enable_reference_initialization=Mock(),
        categories=(),
        probabilities=(),
        capture_ticks=(),
        heights=(),
        height_weights=(),
    )
    runner = SimpleNamespace(
        it=0,
        env=env,
        alg=SimpleNamespace(
            learning_rate=0.001,
            optimizer=SimpleNamespace(param_groups=[{"lr": 0.0003}]),
        ),
    )
    runner.load = Mock(side_effect=lambda *a, **kw: setattr(runner, "it", 500))
    cfg = SimpleNamespace(log_dir=str(run))

    def setup(args, env_cfg, runner_cfg):
        assert args.max_iterations == 1000
        env.cfg = env_cfg
        env.scheduled_training_trigger = env_cfg.jump.scheduled_training_trigger
        return cfg, runner

    def complete(active_cfg, active_runner):
        assert active_runner.it == 500
        assert active_runner.num_learning_iterations == 500
        assert active_runner.alg.learning_rate == 0.0003
        iteration, boundaries = env.enable_reference_initialization.call_args.args
        assert iteration() == 500 and boundaries == (400, 1000)
        active_runner.it = 1000
        assert iteration() == 1000
        torch.save({"iter": 1000}, run / "model_1000.pt")

    monkeypatch.setattr(launcher.train, "setup", setup)
    monkeypatch.setattr(launcher.train, "train", complete)
    launcher.train_from_scratch(
        launcher.training_plan(experiment="V05"),
        smoke=False,
        experiment="V05",
        resume=checkpoint,
    )
    runner.load.assert_called_once_with(str(checkpoint), load_optimizer=True)
    backend.close.assert_called_once()
    metadata = json.loads((run / "branch_metadata.json").read_text())
    assert metadata["starting_iteration"] == 500
    assert metadata["final_iteration"] == 1000
    assert metadata["resume"]["vitals_iteration_offset"] == 500
    assert checkpoint.is_file()


def test_resume_cli_passes_checkpoint_and_target(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "start_from_scratch_train.py",
            "--resume",
            "model_500.pt",
            "--iterations",
            "1000",
        ],
    )
    monkeypatch.setattr(launcher.torch.cuda, "is_available", lambda: True)
    execute = Mock()
    monkeypatch.setattr(launcher, "train_from_scratch", execute)
    launcher.main()
    assert execute.call_args.kwargs["resume"].name == "model_500.pt"
    assert execute.call_args.args[0].total_updates == 1000
