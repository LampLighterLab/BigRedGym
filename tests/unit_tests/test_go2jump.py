"""CPU integration contracts for the event-conditioned Go2 jump task.

These tests exercise task construction and real nominal support, not learned
jump quality. Synthetic flight/landing reward oracles belong alongside these
once the task's event-update implementation is available.
"""

from copy import deepcopy
import math

import pytest
import torch

import gym.envs  # noqa: F401 -- register the public task declarations
from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.envs.base.fixed_robot_config import FixedRobotCfg
from gym.envs.base.legged_robot_config import LeggedRobotCfg
from gym.envs.go2.go2jump import Go2Jump
from gym.envs.go2.go2jump_config import Go2JumpCfg, Go2JumpRunnerCfg
from gym.envs.go2.go2trot import Go2Trot
from gym.utils.helpers import class_to_dict
from gym.utils.task_registry import task_registry


def test_actor_has_no_base_or_com_linear_velocity_observations():
    assert Go2JumpRunnerCfg.actor.obs == [
        "base_ang_vel",
        "projected_gravity",
        "time_since_trigger",
        "goal_height",
        "dof_pos_obs",
        "dof_vel",
        "dof_pos_target",
        "phase_obs",
        "phase_frequency",
    ]
    assert "base_lin_vel" in Go2JumpRunnerCfg.critic.obs


@pytest.fixture
def jump_env():
    # These regressions protect the explicitly versioned historical controller.
    cfg, runner_cfg = deepcopy((Go2JumpCfg(), Go2JumpRunnerCfg()))
    cfg.env.num_envs = 2
    cfg.seed = 17
    runner_cfg.seed = 17
    cfg.push_robots.toggle = False
    apply_domain_randomization_override(cfg, "off")
    task_registry.convert_frequencies_to_params(cfg, runner_cfg)
    env = task_registry.make_env(
        "go2jump", cfg, device="cpu", headless=True, backend="mujoco"
    )
    try:
        yield env, runner_cfg
    finally:
        env._backend.close()


def _settle_until_ready(env):
    """Do not fabricate readiness: zero residual actions must support the robot."""
    env.set_interactive_mode(True)
    for _ in range(math.ceil(2.0 / env.dt)):
        env.dof_pos_target.zero_()
        env.step()
        assert torch.isfinite(env.root_states).all()
        assert not env.terminated.any(), (
            "nominal zero-action robot failed before becoming ready; "
            f"height={env.base_height.flatten().tolist()}, "
            f"foot_load={env.contact_forces[:, env.feet_indices, 2].tolist()}"
        )
        if env.ready.all():
            return
    pytest.fail(
        "nominal zero-action support did not become ready within 2 s: "
        f"ready={env.ready.tolist()}, "
        f"height={env.base_height.flatten().tolist()}, "
        f"foot_load={env.contact_forces[:, env.feet_indices, 2].tolist()}"
    )


def _event_snapshot(env):
    return {
        name: getattr(env, name).clone()
        for name in (
            "active",
            "ready",
            "outcome",
            "time_since_trigger",
            "goal_height",
            "peak_height",
        )
    }


def test_registry_configs_and_retained_observation_contract():
    cfg, runner_cfg = task_registry.get_cfgs("go2jump")
    assert isinstance(cfg, Go2JumpCfg)
    assert isinstance(runner_cfg, Go2JumpRunnerCfg)
    assert task_registry.get_task_class("go2jump") is Go2Jump
    assert issubclass(Go2Jump, Go2Trot)
    assert cfg.control.ctrl_frequency == 100
    assert cfg.jump.controller_contract == "deploy_v1"
    assert cfg.control.desired_sim_frequency == 200
    assert cfg.env.randomize_initial_episode_counters is False
    assert runner_cfg.actor.actions == ["dof_pos_target"]
    for observations in (runner_cfg.actor.obs, runner_cfg.critic.obs):
        assert "commands" not in observations
        for name in (
            "time_since_trigger",
            "goal_height",
            "phase_obs",
            "phase_frequency",
        ):
            assert name in observations


@pytest.mark.parametrize("cfg_class", [LeggedRobotCfg, FixedRobotCfg])
def test_base_families_preserve_initial_counter_randomization_default(cfg_class):
    assert cfg_class().env.randomize_initial_episode_counters is True


def test_constructor_does_not_consume_trigger_time_or_randomize_counters(jump_env):
    env, _ = jump_env
    assert env.num_envs == 2
    assert env.dt == pytest.approx(0.02)
    assert env.cfg.sim_dt == pytest.approx(0.005)
    assert env.cfg.control.decimation == 4
    assert env.active.shape == env.ready.shape == env.outcome.shape == (2,)
    assert env.active.dtype == env.ready.dtype == torch.bool
    assert env.outcome.dtype in (torch.int32, torch.int64)
    assert not env.active.any()
    assert not env.outcome.any()
    assert not env.episode_length_buf.any()
    assert env.time_since_trigger.shape == env.goal_height.shape == (2, 1)
    assert env.peak_height.shape == (2,)
    torch.testing.assert_close(env.time_since_trigger, torch.full((2, 1), -1.0))
    assert ((env.goal_height >= 0.45) & (env.goal_height <= 0.65)).all()
    assert not env.commands.any()


def test_observation_and_action_scaling_round_trip_is_finite(jump_env):
    env, runner_cfg = jump_env
    for names, dimension in (
        (runner_cfg.actor.obs, 47),
        (runner_cfg.critic.obs, 51),
    ):
        observations = env.get_states(names)
        assert observations.shape == (2, dimension)
        assert torch.isfinite(observations).all()
    assert env.get_states(runner_cfg.actor.actions).shape == (2, 12)
    assert env.scales["dof_pos_target"].shape == (12,)
    assert torch.isfinite(env.scales["dof_pos_target"]).all()
    assert (env.scales["dof_pos_target"] > 0).all()
    for name in ("time_since_trigger", "goal_height"):
        assert torch.isfinite(torch.as_tensor(env.scales[name])).all()
        assert (torch.as_tensor(env.scales[name]) > 0).all()
    actions = torch.linspace(-0.5, 0.5, 24).reshape(2, 12)
    env.set_states(runner_cfg.actor.actions, actions)
    torch.testing.assert_close(
        env.dof_pos_target, actions * env.scales["dof_pos_target"]
    )
    torch.testing.assert_close(env.get_states(runner_cfg.actor.actions), actions)


def test_nominal_support_becomes_ready_without_interactive_auto_trigger(jump_env):
    env, _ = jump_env
    _settle_until_ready(env)
    assert env.ready.all()
    assert not env.active.any()
    assert (env.time_since_trigger == -1).all()
    assert (env.contact_forces[:, env.feet_indices, 2] > 5.0).all()
    # Remain ready beyond the training wait window without an explicit trigger.
    for _ in range(math.ceil(1.1 / env.dt)):
        env.dof_pos_target.zero_()
        env.step()
    assert not env.active.any()
    assert not env.outcome.any()
    assert (env.time_since_trigger == -1).all()


def test_trigger_is_masked_latches_goal_and_uses_its_own_clock(jump_env):
    env, _ = jump_env
    _settle_until_ready(env)
    mask = torch.tensor([True, False])
    goals = torch.tensor([[0.50], [0.60]])
    before = _event_snapshot(env)
    accepted = env.trigger(mask, goals)
    torch.testing.assert_close(accepted, mask)
    torch.testing.assert_close(env.active, mask)
    assert env.time_since_trigger[0, 0] == 0
    assert env.time_since_trigger[1, 0] == -1
    torch.testing.assert_close(env.goal_height[0], goals[0])
    torch.testing.assert_close(env.goal_height[1], before["goal_height"][1])
    goals[0] = 0.65  # The caller's command tensor must not alias the latch.
    assert env.goal_height[0, 0].item() == pytest.approx(0.50)
    latched = _event_snapshot(env)
    rejected = env.trigger(mask, torch.tensor([[0.60], [0.55]]))
    assert not rejected.any()
    for name, value in latched.items():
        torch.testing.assert_close(getattr(env, name), value)
    env.step()
    assert env.time_since_trigger[0, 0].item() == pytest.approx(env.dt)
    assert env.time_since_trigger[1, 0] == -1
    assert env.outcome[0] == 0


@pytest.mark.parametrize("bad_goal", [float("nan"), float("inf"), 0.44, 0.66])
def test_invalid_external_goal_is_rejected_without_partial_mutation(jump_env, bad_goal):
    env, _ = jump_env
    _settle_until_ready(env)
    before = _event_snapshot(env)
    with pytest.raises(ValueError):
        env.trigger(torch.ones(2, dtype=torch.bool), torch.tensor([[0.55], [bad_goal]]))
    for name, value in before.items():
        torch.testing.assert_close(getattr(env, name), value)


def test_partial_reset_clears_only_selected_event_state(jump_env):
    env, _ = jump_env
    _settle_until_ready(env)
    assert env.trigger(
        torch.ones(2, dtype=torch.bool), torch.tensor([[0.50], [0.60]])
    ).all()
    env.step()
    before = _event_snapshot(env)
    env._reset_idx(torch.tensor([True, False]))
    assert not env.active[0]
    assert env.time_since_trigger[0, 0] == -1
    assert env.outcome[0] == 0
    assert 0.45 <= env.goal_height[0, 0] <= 0.65
    for name, value in before.items():
        torch.testing.assert_close(getattr(env, name)[1], value[1])


def test_command_resampling_never_changes_jump_goal_or_introduces_velocity(jump_env):
    env, _ = jump_env
    before = _event_snapshot(env)
    for mask in (torch.tensor([True, False]), torch.ones(2, dtype=torch.bool)):
        env._resample_commands(mask)
        assert not env.commands.any()
        for name, value in before.items():
            torch.testing.assert_close(getattr(env, name), value)


def test_phase_oscillator_is_retained_at_the_control_frequency(jump_env):
    env, _ = jump_env
    env.set_interactive_mode(True)
    phase = env.phase.clone()
    frequency = env.phase_frequency.clone()
    env.dof_pos_target.zero_()
    env.step()
    expected = torch.remainder(phase + 2 * torch.pi * env.dt * frequency, 2 * torch.pi)
    torch.testing.assert_close(env.phase, expected)
    torch.testing.assert_close(env.phase_obs[:, :1], torch.sin(env.phase))
    torch.testing.assert_close(env.phase_obs[:, 1:], torch.cos(env.phase))


def test_configured_rewards_are_finite_pure_readers_without_gait_terms(jump_env):
    env, runner_cfg = jump_env
    weights = class_to_dict(runner_cfg.critic.reward.weights)
    for name in (
        "tracking_lin_vel",
        "tracking_ang_vel",
        "trot_support",
        "swing_contact",
        "reference_traj",
    ):
        assert weights.get(name, 0.0) == 0.0
    assert any(weight != 0 for weight in weights.values())
    _settle_until_ready(env)
    assert env.trigger(
        torch.ones(2, dtype=torch.bool), torch.tensor([[0.50], [0.60]])
    ).all()
    env.step()
    # Snapshot all task tensors, including one-shot pulses not exposed as commands.
    before = {
        name: value.clone()
        for name, value in vars(env).items()
        if isinstance(value, torch.Tensor)
    }
    for name, weight in weights.items():
        if weight == 0:
            continue
        reward = getattr(env, f"_reward_{name}")
        first = reward().clone()
        second = reward()
        assert first.shape == (2,), name
        assert torch.isfinite(first).all(), name
        torch.testing.assert_close(first, second)
    for name, value in before.items():
        torch.testing.assert_close(getattr(env, name), value)
