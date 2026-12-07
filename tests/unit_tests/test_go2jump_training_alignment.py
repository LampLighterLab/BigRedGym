"""Analytic deployment parity and small CPU lifecycle tests; no PPO/hardware."""

import math
from types import SimpleNamespace

import pytest
import torch

from go2_deploy.custom_implementation.go2jump import Go2Jump as DeployJump
from go2_deploy.deploy_config import DeployConfig
from go2_deploy.utility import deploy_utility
from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.envs.go2.go2jump import Go2Jump
from gym.envs.go2.go2jump_config import (
    Go2JumpAlignedCfg,
    Go2JumpAlignedRunnerCfg,
    Go2JumpCfg,
    Go2JumpRunnerCfg,
)
from gym.utils.task_registry import select_backend, task_registry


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


def all_worlds(env):
    return torch.ones(env.num_envs, dtype=torch.bool)


def test_profile_geometry_discount_and_selected_rewards():
    cfg, runner = Go2JumpAlignedCfg(), Go2JumpAlignedRunnerCfg()
    task_registry.convert_frequencies_to_params(cfg, runner)
    assert cfg.jump.controller_contract == "deploy_v1"
    assert cfg.control.ctrl_dt == 0.01
    assert cfg.control.decimation == 2
    assert cfg.sim_dt == 0.005
    assert runner.actor.frequency == cfg.control.ctrl_frequency == 100
    assert cfg.env.num_envs == 2048
    assert runner.algorithm.rollout_size == 65536
    assert runner.algorithm.rollout_size // cfg.env.num_envs == 32
    assert 32 * cfg.control.ctrl_dt == 0.32
    assert runner.algorithm.batch_size == 32768
    assert runner.algorithm.max_gradient_steps == 24
    assert runner.algorithm.gamma == pytest.approx(0.995)
    assert runner.algorithm.lam == pytest.approx(0.975)
    legacy = Go2JumpRunnerCfg().critic.reward.weights
    modern = runner.critic.reward.weights
    for name in vars(type(legacy)):
        if not name.startswith("_"):
            expected = 10.0 if name == "jump_launch_velocity" else getattr(legacy, name)
            assert getattr(modern, name) == expected
    assert Go2JumpCfg().jump.controller_contract == "legacy_v1"
    assert Go2JumpCfg().control.ctrl_frequency == 50
    assert Go2JumpCfg().control.stiffness["hip"] == 80


def test_required_old_artifact_rejection():
    cfg = SimpleNamespace(jump=SimpleNamespace())
    with pytest.raises(ValueError, match="incompatible old jump artifact"):
        Go2Jump(cfg, "cpu", True, None)
    cfg.jump.controller_contract = "unknown"
    with pytest.raises(ValueError, match="controller_contract"):
        Go2Jump(cfg, "cpu", True, None)


@pytest.mark.parametrize("sequence", ["step", "impulse", "alternating"])
def test_ema_against_actual_deploy_config_and_history(aligned, sequence):
    env = aligned
    deploy = DeployConfig(DeployJump())
    assert env.action_ema_alpha == pytest.approx(deploy.ema_smoothing_factor)
    applied = torch.linspace(-0.1, 0.1, 24).reshape(2, 12)
    env.dof_pos_target.copy_(applied)
    env._previous_action.copy_(applied)
    history = env.dof_pos_history
    target = env.dof_pos_target
    previous = env._previous_action
    scale = torch.tensor(deploy.DeployScaling.dof_pos_target)
    for k in range(5):
        command = torch.linspace(-0.7, 0.8, 24).reshape(2, 12)
        if sequence == "impulse" and k:
            command.zero_()
        if sequence == "alternating":
            command *= (-1) ** k
        old = applied.clone()
        env.set_state("dof_pos_target", command)
        torch.testing.assert_close(env.dof_pos_target, old)
        torch.testing.assert_close(env.get_state("dof_pos_target"), old / scale)
        raw = command * scale
        alpha = deploy.ema_smoothing_factor
        applied = alpha * raw + (1 - alpha) * old
        env._pre_decimation_step()
        torch.testing.assert_close(env.raw_dof_pos_target, raw)
        torch.testing.assert_close(env.dof_pos_target, applied)
        torch.testing.assert_close(env._previous_action, applied)
        torch.testing.assert_close(
            env._action_change, -((applied - old) / scale).square().mean(1)
        )
        env._post_decimation_step()
        torch.testing.assert_close(env.dof_pos_history[:, :12], applied)
        assert env.dof_pos_target is target
        assert env._previous_action is previous
        assert env.dof_pos_history is history
    assert (
        len({b.data_ptr() for b in (target, previous, history, env.raw_dof_pos_target)})
        == 4
    )
    env.dof_pos.copy_(env.default_dof_pos)
    env.dof_vel.zero_()
    expected = (env.p_gains * applied).clamp(
        -env.actuated_torque_limits, env.actuated_torque_limits
    )
    torch.testing.assert_close(env._compute_torques(), expected)


def test_step_filters_once_not_each_physics_sample(aligned):
    env = aligned
    env.set_state("dof_pos_target", torch.ones(2, 12))
    env.step()
    torch.testing.assert_close(
        env.dof_pos_target,
        env.scales["dof_pos_target"].expand(2, -1) * env.action_ema_alpha,
    )


def test_modern_runtime_defaults_and_legacy_config_remain_explicit(aligned):
    env = aligned
    assert env.launch_score_form == "concave"
    assert env.launch_reward_accounting == "best_progress"
    assert env.launch_exit_mode == "contact_and_velocity"
    assert env.landing_qualification == "valid_launch"
    torch.testing.assert_close(env.p_gains, torch.full_like(env.p_gains, 80.0))
    torch.testing.assert_close(env.d_gains, torch.full_like(env.d_gains, 2.0))
    # Only simulation stiffness is excepted; do not silently retune deployment.
    deployment = DeployConfig(DeployJump())
    assert deployment.kp == 30.0
    assert deployment.kd == 2.0
    assert env.dt == pytest.approx(1 / deployment.ctrl_freq)
    assert env.cfg.control.action_ema_tau == deployment.ema_time_const
    assert env.cfg.jump.auto_trigger_delay == 0.3
    assert env.cfg.jump.auto_wait_range == [0.0, 1.0]
    assert env.cfg.env.episode_length_s == 7


def test_exact_47_observation_values_against_custom_deployment(aligned):
    env = aligned
    impl = DeployJump()
    cfg = DeployConfig(impl)
    cfg.exp_moving_avg = False
    c = SimpleNamespace(
        cfg=cfg,
        kp_mult=1.0,
        kd_mult=1.0,
        obs_vec_size=47,
        last_action=torch.zeros(2, 12),
        **impl.get_custom_buffers_dict(),
    )
    env.base_ang_vel[:] = torch.tensor([0.3, -0.6, 0.9])
    env.projected_gravity[:] = torch.tensor([0.0, -1.0, 0.0])
    ordered = torch.tensor([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])
    env.dof_pos_obs[:] = ordered * 0.1 - cfg.default_dof_pos
    env.dof_vel[:] = ordered * -0.2
    env.dof_pos_target[:] = torch.arange(12) * 0.03 - 0.1
    env.phase[:] = math.pi
    env._update_phase_observation()
    env.time_since_trigger[:] = 0.125
    env.goal_height[:] = 0.6
    c.last_action[0].copy_(env.dof_pos_target[0])
    c.phase = math.pi
    c.goal_height = 0.6
    c.time_since_trigger = 0.125
    c.jump_trigger_time = 10.0
    c.jump_last_time = 10.125
    c.jump_phase_origin = 9.875
    msg = SimpleNamespace(
        imu_state=SimpleNamespace(
            gyroscope=[0.3, -0.6, 0.9],
            quaternion=[math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0],
        ),
        motor_state=[SimpleNamespace(q=i * 0.1, dq=i * -0.2) for i in range(12)],
    )
    actual = env.get_states(Go2JumpAlignedRunnerCfg.actor.obs)
    assert actual.shape == (2, 47)
    expected = deploy_utility.lowstate_to_obs(c, msg)
    torch.testing.assert_close(actual, expected.expand(2, -1), atol=4e-7, rtol=1e-6)


def test_constructor_public_and_masked_reset_first_phase(aligned):
    env = aligned
    torch.testing.assert_close(env.phase_obs, torch.tensor([[0.0, 1.0], [0.0, 1.0]]))
    assert not env.jump_armed.any()
    assert not env.metric_accepted_triggers
    assert not env.metric_stable_samples
    assert not env.episode_length_buf.any()
    torch.testing.assert_close(env.goal_height, torch.full((2, 1), 0.55))
    env.set_state("dof_pos_target", torch.ones(2, 12))
    env.step()
    torch.testing.assert_close(
        env.phase, torch.full_like(env.phase, 4 * math.pi * 0.01)
    )
    before = env.phase[1].clone()
    other_target = env.dof_pos_target[1].clone()
    env.terminated[:] = True
    mask = torch.tensor([True, False])
    env._reset_idx(mask)
    assert env.terminated.all()
    assert env.phase[0] == 0
    torch.testing.assert_close(env.phase[1], before)
    assert not env.raw_dof_pos_target[0].any()
    assert not env.dof_pos_target[0].any()
    assert not env._previous_action[0].any()
    assert not env.dof_pos_history[0].any()
    torch.testing.assert_close(env.dof_pos_target[1], other_target)
    env.step()
    assert env.phase[0] == pytest.approx(4 * math.pi * 0.01)
    env.reset()
    assert not env.phase.any()
    assert not env._software_age.any()
    assert not env.jump_armed.any()
    env.step()
    torch.testing.assert_close(
        env.phase, torch.full_like(env.phase, 4 * math.pi * 0.01)
    )


def test_pending_goal_software_trigger_and_rearm_keep_earned_payments(aligned):
    env = aligned
    mask = all_worlds(env)
    goals = torch.full((2, 1), 0.61)
    env.set_pending_goal(mask, goals)
    torch.testing.assert_close(env.goal_height, torch.full((2, 1), 0.55))
    assert not env.trigger(mask, goals).any()  # explicit rearm is required
    env.ready.zero_()
    env.contact_forces.zero_()
    env.set_state("dof_pos_target", torch.ones(2, 12))
    env._pre_decimation_step()
    env.phase.fill_(0.42)
    snapshots = [
        b.clone()
        for b in (
            env.phase,
            env.raw_dof_pos_target,
            env.dof_pos_target,
            env._previous_action,
            env.dof_pos_history,
            env.episode_length_buf,
        )
    ]
    env._apex_pulse.fill_(0.8)
    env._landing_pulse.fill_(1)
    env._ready_progress_pulse.fill_(0.3)
    env._ready_completion_pulse.fill_(1)
    env._integrals["launch_velocity"].fill_(0.7)
    env.timed_out.fill_(True)
    env._metric_episode_finished.fill_(True)
    for _ in range(2):
        env.rearm(mask)
        assert env.timed_out.all()
        assert not env._metric_episode_finished.any()
        assert env.trigger(mask, env.pending_goal_height).all()
        assert not env.trigger(mask, goals).any()
        assert not env.time_since_trigger.any()
        torch.testing.assert_close(env.goal_height, goals)
    for buffer, snapshot in zip(
        (
            env.phase,
            env.raw_dof_pos_target,
            env.dof_pos_target,
            env._previous_action,
            env.dof_pos_history,
            env.episode_length_buf,
        ),
        snapshots,
    ):
        torch.testing.assert_close(buffer, snapshot)
    for reader, expected in (
        (env._reward_jump_apex, 0.8),
        (env._reward_jump_landing, 1.0),
        (env._reward_jump_ready_progress, 0.3),
        (env._reward_jump_ready_completion, 1.0),
        (env._reward_jump_launch_velocity, 0.7),
    ):
        torch.testing.assert_close(reader() * env.dt, torch.full((2,), expected))
    env.set_pending_goal(mask, torch.full((2, 1), 0.46))
    torch.testing.assert_close(env.goal_height, goals)
    env.set_interactive_mode(False)
    assert env._actor_triggered.all() and not env.jump_armed.any()


@pytest.mark.parametrize(
    "state", ["touchdown", "landed", "recovery", "failure", "deadline"]
)
def test_actor_clock_continues_after_reward_lifecycle(aligned, state):
    env = aligned
    mask = all_worlds(env)
    env.rearm(mask)
    env.trigger(mask, env.pending_goal_height)
    env.touchdown[:] = True
    if state in ("landed", "recovery"):
        env.outcome[:] = 1
    if state == "recovery":
        env._recovery_complete[:] = True
    if state in ("failure", "deadline"):
        env.outcome[:] = 2 if state == "failure" else 3
        env.active.zero_()
    env.step()
    torch.testing.assert_close(env.time_since_trigger, torch.full((2, 1), 0.01))
    torch.testing.assert_close(
        env.phase, torch.full_like(env.phase, 4 * math.pi * 0.01)
    )


def test_schedule_policy_boundary_zero_clock_one_event_no_queue(aligned):
    env = aligned
    env.set_scheduled_training_trigger("permissive")
    env.set_interactive_mode(False)
    env._auto_wait.zero_()
    # Keep actual physics fixed; exercise the exact substep and boundary hooks.
    # Readiness is intentionally unavailable throughout this software trace.
    env._jump_measurements = lambda: (
        torch.zeros(2, dtype=torch.bool),
        torch.zeros(2, dtype=torch.bool),
        torch.zeros(2),
        torch.zeros(2, 3),
        torch.zeros(2, 3),
        torch.zeros(2, dtype=torch.bool),
    )
    for _ in range(29):
        env._pre_decimation_step()
        env._update_jump_state()
        env._update_jump_state()
        env._post_decimation_step()
        assert not env.active.any()
    env._pre_decimation_step()
    env._update_jump_state()
    env._update_jump_state()
    assert not env.active.any()  # never accept inside decimation
    env._post_decimation_step()
    assert env.active.all() and not env.ready.any()
    assert not env.time_since_trigger.any()
    assert env.metric_accepted_triggers == 2
    torch.testing.assert_close(env.goal_height, env.pending_goal_height)
    for _ in range(400):
        env._pre_decimation_step()
        env._update_jump_state()
        env._update_jump_state()
        env._post_decimation_step()
    assert (env.outcome == 3).all()
    assert (env.time_since_trigger > 3.9).all()
    assert env.metric_accepted_triggers == 2


@pytest.mark.parametrize("method", ["trigger", "set_pending_goal"])
@pytest.mark.parametrize("bad", ["shape", "nan", "bounds", "dtype"])
def test_public_goal_validation_before_mutation(aligned, method, bad):
    env = aligned
    goals = torch.full((2, 1), 0.55)
    if bad == "shape":
        goals = goals[:, 0]
    elif bad == "nan":
        goals[0] = float("nan")
    elif bad == "bounds":
        goals[0] = 0.7
    else:
        goals = goals.long()
    before = env.goal_height.clone()
    with pytest.raises(ValueError):
        getattr(env, method)(all_worlds(env), goals)
    torch.testing.assert_close(env.goal_height, before)


def test_legacy_action_remains_unsmoothed():
    env = object.__new__(Go2Jump)
    env._deploy_aligned = False
    env.scales = {"dof_pos_target": torch.tensor([0.2, 0.3, 0.3] * 4)}
    command = torch.linspace(-1, 1, 24).reshape(2, 12)
    env.set_state("dof_pos_target", command)
    torch.testing.assert_close(
        env.dof_pos_target, command * env.scales["dof_pos_target"]
    )


@pytest.mark.parametrize("method", ["rearm", "trigger", "set_pending_goal"])
@pytest.mark.parametrize(
    "mask", [None, torch.ones(2), torch.ones(2, 1, dtype=torch.bool)]
)
def test_public_masks_fail_before_mutation(aligned, method, mask):
    env = aligned
    call = getattr(env, method)
    with pytest.raises(ValueError, match="mask"):
        if method == "rearm":
            call(mask)
        else:
            call(mask, torch.full((2, 1), 0.55))
    assert not env.jump_armed.any()
    assert not env.active.any()


@pytest.mark.parametrize(
    "command",
    [
        None,
        torch.ones(2, 11),
        torch.full((2, 12), float("inf")),
        torch.ones(2, 12).long(),
    ],
)
def test_invalid_raw_action_fails_before_mutation(aligned, command):
    with pytest.raises(ValueError, match="action must be finite"):
        aligned.set_state("dof_pos_target", command)
    assert not aligned.raw_dof_pos_target.any()
    assert not aligned.dof_pos_target.any()


def test_registered_controller_profiles_and_training_goals():
    impl = DeployJump()
    candidate, candidate_runner = task_registry.get_cfgs("go2jump")
    reference, reference_runner = task_registry.get_cfgs("go2jump_sim_reference")
    for cfg, kp, ema in ((candidate, impl.KP, impl.EMA_ENABLED), (reference, 80, True)):
        assert cfg.control.stiffness == dict.fromkeys(("hip", "thigh", "calf"), kp)
        assert cfg.control.damping == dict.fromkeys(("hip", "thigh", "calf"), impl.KD)
        assert cfg.control.action_ema_enabled is ema
        assert cfg.control.ctrl_frequency == impl.CONTROL_HZ
        assert cfg.control.desired_sim_frequency == 200
        assert cfg.jump.scheduled_goal_heights == (0.45, 0.50)
        assert cfg.domain_randomization.episode.scale_ranges == {
            "p_gains": [0.9, 1.1],
            "d_gains": [0.8, 1.2],
        }
    assert reference.control.action_ema_tau == 0.095
    assert candidate_runner.actor.frequency == reference_runner.actor.frequency == 100
