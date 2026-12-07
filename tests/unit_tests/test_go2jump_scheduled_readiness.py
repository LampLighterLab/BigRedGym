"""Scheduled-trigger readiness gate and its runner-level masking contract.

The gate is a saved config selector on the noninteractive deploy_v1 schedule only.
These tests drive the substep/control-boundary hooks directly so the software
trace does not depend on the physical simulator settling.
"""

import pytest
import torch
from tensordict import TensorDict

from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.envs.go2.go2jump import Go2Jump
from gym.envs.go2.go2jump_config import (
    Go2JumpAlignedCfg,
    Go2JumpAlignedRunnerCfg,
)
from gym.utils.task_registry import select_backend, task_registry
from learning.runners.BaseRunner import BaseRunner
from learning.utils import compute_generalized_advantages


@pytest.fixture
def aligned():
    cfg, runner = Go2JumpAlignedCfg(), Go2JumpAlignedRunnerCfg()
    cfg.env.num_envs = 2
    cfg.seed = 123
    apply_domain_randomization_override(cfg, "off")
    task_registry.convert_frequencies_to_params(cfg, runner)
    env = Go2Jump(cfg, "cpu", True, select_backend(cfg, "cpu"))
    env.set_interactive_mode(True)
    try:
        yield env
    finally:
        env._backend.close()


def _measurements(stable):
    return lambda: (
        torch.zeros_like(stable),
        torch.zeros_like(stable),
        torch.zeros(stable.shape[0]),
        torch.zeros(stable.shape[0], 3),
        torch.zeros(stable.shape[0], 3),
        stable,
    )


def _control_step(env):
    env._pre_decimation_step()
    env._update_jump_state()
    env._update_jump_state()
    env._post_decimation_step()


def _prepare_schedule(env, wait):
    env.set_interactive_mode(False)
    env._auto_wait.fill_(wait)


def test_selector_defaults_to_gated_and_validates_changes(aligned):
    env = aligned
    assert env.scheduled_training_trigger == "ready_or_terminate"
    assert env.cfg.jump.scheduled_training_trigger == "ready_or_terminate"
    with pytest.raises(ValueError, match="scheduled training trigger"):
        env.set_scheduled_training_trigger("unknown")
    env.set_scheduled_training_trigger("ready_or_terminate")
    assert env.scheduled_training_trigger == "ready_or_terminate"
    env._reset_idx(torch.ones(2, dtype=torch.bool))
    assert env.scheduled_training_trigger == "ready_or_terminate"

    env.rearm(torch.ones(2, dtype=torch.bool))
    env.trigger(torch.ones(2, dtype=torch.bool), env.pending_goal_height)
    assert env.active.all()
    env.set_scheduled_training_trigger("ready_or_terminate")  # same-mode no-op
    with pytest.raises(ValueError, match="active event"):
        env.set_scheduled_training_trigger("permissive")
    assert env.scheduled_training_trigger == "ready_or_terminate"


def test_selector_rejects_gated_mode_on_legacy_contract():
    env = object.__new__(Go2Jump)
    env._deploy_aligned = False
    env._scheduled_training_trigger = "permissive"
    with pytest.raises(ValueError, match="requires deploy_v1"):
        env.set_scheduled_training_trigger("ready_or_terminate")
    assert env.scheduled_training_trigger == "permissive"


@pytest.mark.parametrize("mode", ["permissive", "missing"])
def test_constructor_preserves_explicit_and_old_config_modes(mode):
    cfg, runner = Go2JumpAlignedCfg(), Go2JumpAlignedRunnerCfg()
    cfg.env.num_envs = 1
    cfg.seed = 123
    if mode == "missing":
        from types import SimpleNamespace

        from gym.utils.helpers import class_to_dict

        values = class_to_dict(cfg.jump)
        values.pop("scheduled_training_trigger")
        cfg.jump = SimpleNamespace(**values)
    else:
        cfg.jump.scheduled_training_trigger = mode
    apply_domain_randomization_override(cfg, "off")
    task_registry.convert_frequencies_to_params(cfg, runner)
    env = Go2Jump(cfg, "cpu", True, select_backend(cfg, "cpu"))
    try:
        assert env.scheduled_training_trigger == "permissive"
    finally:
        env._backend.close()


@pytest.mark.parametrize("mode", ["unknown", None, True])
def test_constructor_rejects_invalid_config_gate(mode):
    cfg = Go2JumpAlignedCfg()
    cfg.jump.scheduled_training_trigger = mode
    with pytest.raises(ValueError, match="scheduled training trigger"):
        Go2Jump(cfg, "cpu", True, None)


def test_generic_train_setup_activates_configured_gate(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from gym.utils.helpers import class_to_dict
    from scripts import train

    cfg, runner_cfg = Go2JumpAlignedCfg(), Go2JumpAlignedRunnerCfg()
    apply_domain_randomization_override(cfg, "off")
    cfg.jump.settle_time = 10.0  # Force unready at the scheduled boundary.
    monkeypatch.setattr(
        task_registry,
        "set_log_dir_name",
        lambda c: setattr(c, "log_dir", str(tmp_path)),
    )
    monkeypatch.setattr(
        task_registry, "make_alg_runner", lambda env, c: SimpleNamespace(env=env)
    )
    monkeypatch.setattr(train.wandb_singleton.WandbSingleton, "setup_wandb", Mock())
    monkeypatch.setattr(
        train.local_code_save_helper, "save_local_files_to_logs", Mock()
    )
    args = train.get_train_args(
        [
            "--task",
            "go2jump",
            "--device",
            "cpu",
            "--num_envs",
            "2",
            "--seed",
            "123",
            "--headless",
            "--disable_wandb",
        ]
    )
    _, runner = train.setup(args, cfg, runner_cfg)
    env = runner.env
    try:
        assert env.scheduled_training_trigger == "ready_or_terminate"
        assert class_to_dict(env.cfg)["jump"]["scheduled_training_trigger"] == (
            "ready_or_terminate"
        )
        env._auto_wait.zero_()
        for _ in range(30):
            env.step()
        env._check_terminations_and_timeouts()
        assert (env.outcome == 4).all()
        assert env.terminated.all()
        assert env.metric_accepted_triggers == 0
    finally:
        env._backend.close()


def test_boundary_uses_current_readiness_not_sticky_achieved(aligned):
    env = aligned
    env.set_scheduled_training_trigger("ready_or_terminate")
    _prepare_schedule(env, wait=0.2)
    stable = torch.ones(2, dtype=torch.bool)
    env._jump_measurements = _measurements(stable)
    for _ in range(30):
        _control_step(env)
    assert env.ready.all()
    assert env._readiness_achieved.all()

    # The worlds lose support after having settled: the historical latch stays
    # true, but the boundary must sample the current predicate.
    stable = torch.tensor([True, False])
    env._jump_measurements = _measurements(stable)
    for _ in range(19):
        _control_step(env)
    assert env.ready.tolist() == [True, False]
    assert env._readiness_achieved.all()
    assert not env.active.any()
    _control_step(env)  # software_age = 0.5 s = delay + wait

    assert env.active.tolist() == [True, False]
    assert env.outcome.tolist() == [0, 4]
    assert env.jump_armed.tolist() == [False, False]
    assert env._auto_consumed.all()
    assert env.time_since_trigger[:, 0].tolist() == [0.0, -1.0]
    assert env.goal_height[0, 0] == pytest.approx(env.pending_goal_height[0, 0].item())
    assert env.goal_height[1, 0] == pytest.approx(0.55)
    assert env.metric_accepted_triggers == 1
    assert env.metric_scheduled_trigger_failures == 0

    env._check_terminations_and_timeouts()
    assert env.terminated.tolist() == [False, True]
    assert env.timed_out.tolist() == [False, False]
    assert env.metric_scheduled_trigger_failures == 1
    assert env.metric_finished_episodes == 1
    assert env.metric_readiness_deadlines == 0


def test_unready_boundary_is_consume_only_without_launch_credit(aligned):
    env = aligned
    env.set_scheduled_training_trigger("ready_or_terminate")
    _prepare_schedule(env, wait=0.0)
    stable = torch.zeros(2, dtype=torch.bool)
    env._jump_measurements = _measurements(stable)
    for _ in range(30):
        _control_step(env)

    assert env.outcome.tolist() == [4, 4]
    assert not env.active.any()
    assert not env.ready.any()
    assert not env.jump_armed.any()
    assert not env._actor_triggered.any()
    assert env._auto_consumed.all()
    assert env.time_since_trigger[:, 0].tolist() == [-1.0, -1.0]
    assert env.goal_height[:, 0].tolist() == pytest.approx([0.55, 0.55])
    assert env.metric_accepted_triggers == 0
    assert env._launch_best.tolist() == [0.0, 0.0]
    assert env._integrals["launch_velocity"].tolist() == [0.0, 0.0]
    assert not any(
        buffer.any()
        for buffer in (
            env.flight_confirmed,
            env.launch_complete,
            env.ascent_confirmed,
            env.apex_recorded,
            env.touchdown,
        )
    )
    assert env._apex_pulse.tolist() == [0.0, 0.0]
    assert env._landing_pulse.tolist() == [0.0, 0.0]
    # The failure is accounted only when the episode finishes, and only once.
    assert env.metric_scheduled_trigger_failures == 0
    env._check_terminations_and_timeouts()
    assert env.metric_scheduled_trigger_failures == 2
    assert env.metric_finished_episodes == 2
    assert env.metric_readiness_deadlines == 0
    env._check_terminations_and_timeouts()
    assert env.metric_scheduled_trigger_failures == 2
    assert env.metric_finished_episodes == 2

    # No queued retry: remaining unready forever produces no later event.
    for _ in range(100):
        _control_step(env)
    assert (env.outcome == 4).all()
    assert not env.active.any()
    assert env.metric_accepted_triggers == 0
    assert not env.launch_complete.any()


def test_exact_boundary_accepts_once_when_readiness_arrives_in_time(aligned):
    env = aligned
    env.set_scheduled_training_trigger("ready_or_terminate")
    _prepare_schedule(env, wait=0.0)
    stable = torch.ones(2, dtype=torch.bool)
    env._jump_measurements = _measurements(stable)
    for _ in range(29):
        _control_step(env)
    assert not env.ready.any()  # settle_time is 0.3 s and the boundary is later
    assert not env.active.any()
    _control_step(env)
    # Readiness lands on the same boundary step; acceptance clears the ready
    # predicate immediately.
    assert env.active.all()
    assert not env.outcome.any()
    assert env.metric_accepted_triggers == 2
    assert env.metric_scheduled_trigger_failures == 0

    env._jump_measurements = _measurements(torch.zeros(2, dtype=torch.bool))
    for _ in range(400):
        _control_step(env)
    assert (env.outcome == 3).all()
    assert env.metric_accepted_triggers == 2
    assert env.metric_scheduled_trigger_failures == 0


def test_horizon_does_not_overwrite_scheduled_failure(aligned):
    env = aligned
    env.set_scheduled_training_trigger("ready_or_terminate")
    _prepare_schedule(env, wait=0.0)
    env._jump_measurements = _measurements(torch.zeros(2, dtype=torch.bool))
    for _ in range(30):
        _control_step(env)
    assert (env.outcome == 4).all()

    env.episode_length_buf.fill_(env.max_episode_length)
    env._check_terminations_and_timeouts()
    assert (env.outcome == 4).all()
    assert env.terminated.all()
    assert not env.timed_out.any()
    assert env.to_be_reset.all()
    assert env.metric_scheduled_trigger_failures == 2
    assert env.metric_readiness_deadlines == 0
    env._check_terminations_and_timeouts()
    assert env.metric_scheduled_trigger_failures == 2


def test_physical_failure_at_boundary_keeps_its_classification(aligned):
    env = aligned
    env.set_scheduled_training_trigger("ready_or_terminate")
    _prepare_schedule(env, wait=0.0)
    env._software_age.fill_(0.3)
    env.outcome[0] = 2
    env.ready.zero_()
    env._post_decimation_step()
    env._check_terminations_and_timeouts()
    assert env.outcome.tolist() == [2, 4]
    assert env.terminated.all()
    assert not env.timed_out.any()
    assert env.metric_scheduled_trigger_failures == 1
    assert env.metric_finished_episodes == 2
    assert env.metric_accepted_triggers == 0


def test_explicit_permissive_still_accepts_unready_worlds(aligned):
    env = aligned
    env.set_scheduled_training_trigger("permissive")
    assert env.scheduled_training_trigger == "permissive"
    assert env.cfg.jump.scheduled_training_trigger == "permissive"
    _prepare_schedule(env, wait=0.0)
    env._jump_measurements = _measurements(torch.zeros(2, dtype=torch.bool))
    for _ in range(30):
        _control_step(env)
    assert env.active.all()
    assert not env.outcome.any()
    assert not env.ready.any()
    assert env.metric_accepted_triggers == 2
    assert env.metric_scheduled_trigger_failures == 0
    torch.testing.assert_close(env.goal_height, env.pending_goal_height)
    assert env.time_since_trigger[:, 0].tolist() == [0.0, 0.0]


def test_interactive_and_explicit_trigger_ignore_the_gate(aligned):
    env = aligned
    env.set_scheduled_training_trigger("ready_or_terminate")
    _prepare_schedule(env, wait=0.0)
    env.set_interactive_mode(True)
    env._jump_measurements = _measurements(torch.zeros(2, dtype=torch.bool))
    for _ in range(60):
        _control_step(env)
    assert not env.active.any()
    assert not env.outcome.any()
    assert env.metric_scheduled_trigger_failures == 0

    assert not env.ready.any()
    env.rearm(torch.ones(2, dtype=torch.bool))
    accepted = env.trigger(torch.ones(2, dtype=torch.bool), torch.full((2, 1), 0.55))
    assert accepted.all()
    assert env.active.all()
    assert env.metric_accepted_triggers == 2


def test_runner_masks_ordinary_rewards_and_skips_failure_bootstrap():
    class RewardSource:
        device = "cpu"
        reward_functions = {
            "ordinary": lambda: torch.ones(2),
            "terminal": lambda: torch.ones(2),
        }

        def _get_reward(self, name, weight):
            return BaseRunner._get_reward(self, name, weight)

    terminated = torch.tensor([False, True])
    ordinary = BaseRunner.get_rewards(
        RewardSource(), {"ordinary": 2.0}, modifier=0.01, mask=~terminated
    )["ordinary"]
    terminal = BaseRunner.get_rewards(
        RewardSource(), {"terminal": 5.0}, modifier=0.01, mask=terminated
    )["terminal"]
    torch.testing.assert_close(ordinary, torch.tensor([0.02, 0.0]))
    torch.testing.assert_close(terminal, torch.tensor([0.0, 0.05]))

    class Critic:
        def evaluate(self, obs):
            return torch.full((obs.shape[0],), 5.0)

    steps, worlds = 3, 2
    dones = torch.zeros(steps, worlds, dtype=torch.bool)
    dones[-1] = True
    timed_out = torch.zeros(steps, worlds, dtype=torch.bool)
    timed_out[-1, 0] = True
    data = TensorDict(
        {
            "rewards": torch.ones(steps, worlds),
            "values": torch.ones(steps, worlds),
            "dones": dones,
            "timed_out": timed_out,
            "next_critic_obs": torch.zeros(steps, worlds, 4),
        },
        batch_size=[steps],
    )
    advantages = compute_generalized_advantages(data, 0.9, 0.8, Critic())
    # World 0 times out and bootstraps; world 1 is terminated by the gate and
    # receives reward minus value with no continuation term.
    torch.testing.assert_close(advantages[-1], torch.tensor([0.9, 0.0]))
    torch.testing.assert_close(
        advantages[1], torch.tensor([0.9 + 0.9 * 0.8 * 0.9, 0.9])
    )


@pytest.mark.warp
def test_native_warp_unready_command_terminates_without_bootstrap():
    if not torch.cuda.is_available():
        pytest.skip("native Warp verification requires CUDA")
    cfg, runner = Go2JumpAlignedCfg(), Go2JumpAlignedRunnerCfg()
    cfg.env.num_envs = 2
    cfg.seed = 17
    # Test-only long hold isolates the failure branch regardless of stance.
    # Production V36 retains the original 0.3-second readiness hold.
    cfg.jump.settle_time = 10.0
    apply_domain_randomization_override(cfg, "off")
    task_registry.convert_frequencies_to_params(cfg, runner)
    env = task_registry.make_env(
        "go2jump", cfg, device="cuda:0", headless=True, backend="mujoco"
    )
    try:
        env.set_scheduled_training_trigger("ready_or_terminate")
        env._auto_wait.zero_()
        for _ in range(29):
            env.step()
            assert not env.to_be_reset.any()
        env.step()
        assert (env.outcome == 4).all()
        assert env.terminated.all()
        assert not env.timed_out.any()
        assert not env.active.any()
        assert env.metric_scheduled_trigger_failures == 2
        assert env.metric_accepted_triggers == 0
        assert (env.time_since_trigger == -1).all()
        assert torch.isfinite(env.root_states).all()
        env._reset_idx(torch.ones(2, dtype=torch.bool, device=env.device))
        assert env.scheduled_training_trigger == "ready_or_terminate"
        assert not env.outcome.any()
    finally:
        env._backend.close()


def test_submission_plan_keeps_default_and_smoke_budgets_separate():
    from start_from_scratch_train import TrainingPlan, training_plan

    expected = TrainingPlan("cuda:0", 2048, 1000, 100, 17)
    assert training_plan() == expected
    assert training_plan("cpu") == TrainingPlan("cpu", 4, 10, 5, 17)
    assert training_plan("cuda:0") == TrainingPlan("cuda:0", 4, 10, 5, 17)
    assert training_plan() == expected


@pytest.mark.parametrize("smoke", [None, "cpu"])
@pytest.mark.parametrize("mode", ["ready_or_terminate", "permissive"])
def test_launcher_passes_full_budget_to_one_fresh_runner(
    monkeypatch, tmp_path, smoke, mode
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import start_from_scratch_train as launcher

    get_cfgs = launcher.task_registry.get_cfgs

    def configured(*args, **kwargs):
        from copy import deepcopy

        env_cfg, runner_cfg = deepcopy(get_cfgs(*args, **kwargs))
        env_cfg.jump.scheduled_training_trigger = mode
        return env_cfg, runner_cfg

    monkeypatch.setattr(launcher.task_registry, "get_cfgs", configured)
    plan = launcher.training_plan(smoke)
    env = SimpleNamespace(
        cfg={},
        launch_score_form="concave",
        launch_exit_mode="contact_and_velocity",
        landing_qualification="valid_launch",
        launch_reward_accounting="best_progress",
        _backend=Mock(),
    )
    runner = SimpleNamespace(it=0, env=env)
    cfg = SimpleNamespace(log_dir=str(tmp_path))

    def setup_env(args, env_cfg, runner_cfg):
        env.cfg = env_cfg
        env.scheduled_training_trigger = env_cfg.jump.scheduled_training_trigger
        return cfg, runner

    setup = Mock(side_effect=setup_env)
    monkeypatch.setattr(launcher.train, "setup", setup)

    def complete(active_cfg, active_runner):
        assert active_runner.env.scheduled_training_trigger == mode
        active_runner.it = plan.total_updates
        torch.save(
            {"iter": active_runner.it}, tmp_path / f"model_{active_runner.it}.pt"
        )

    train = Mock(side_effect=complete)
    monkeypatch.setattr(launcher.train, "train", train)
    launcher.train_from_scratch(plan, smoke=bool(smoke))

    setup.assert_called_once()
    args, _, runner_cfg = setup.call_args.args
    assert args.max_iterations == plan.total_updates
    assert args.save_interval == plan.save_interval
    assert args.num_envs == plan.worlds and args.seed == 17
    assert not args.resume and not runner_cfg.runner.resume and args.load_run is None
    train.assert_called_once_with(cfg, runner)
    import json

    metadata = json.loads((tmp_path / "branch_metadata.json").read_text())
    assert metadata["scheduled_training_trigger"] == mode
    assert metadata["env_cfg"]["jump"]["scheduled_training_trigger"] == mode
    env._backend.close.assert_called_once()
