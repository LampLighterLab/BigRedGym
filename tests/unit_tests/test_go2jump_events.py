"""Synthetic live-state trajectories: event math, not learned robot quality."""

import math

import pytest
import torch

from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.envs.go2.go2jump_config import Go2JumpCfg, Go2JumpRunnerCfg
from gym.utils.task_registry import task_registry


@pytest.fixture
def event_env():
    cfg, runner_cfg = Go2JumpCfg(), Go2JumpRunnerCfg()
    cfg.env.num_envs = 1
    cfg.seed = 17
    apply_domain_randomization_override(cfg, "off")
    task_registry.convert_frequencies_to_params(cfg, runner_cfg)
    env = task_registry.make_env("go2jump", cfg, device="cpu", headless=True)
    env.set_interactive_mode()
    env.ready.fill_(True)
    env.trigger(torch.tensor([True]), torch.tensor([[0.55]]))
    env._pre_decimation_step()
    try:
        yield env
    finally:
        env._backend.close()


def sample(env, *, height=0.55, vz=0.0, support=False, forbidden=False):
    env.root_states[:, 2] = height
    env.root_states[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    env.root_states[:, 7:13] = 0
    env.root_states[:, 9] = vz
    env.contact_forces.zero_()
    if support:
        env.contact_forces[:, env.feet_indices, 2] = 40.0
    if forbidden:
        env.contact_forces[:, env._nonfoot_indices[0], 2] = 6.0
    env._update_jump_state()


def apex(env):
    sample(env, height=0.50, vz=0.4)
    sample(env, height=0.53, vz=0.2)
    sample(env, height=0.55, vz=0)


def test_apex_is_one_shot_persists_until_control_read_and_has_dt_compensation(
    event_env,
):
    env = event_env
    apex(env)
    assert env.flight_confirmed.item()
    assert env.apex_recorded.item()
    assert (env._reward_jump_apex() * env.dt).item() == pytest.approx(1.0)
    sample(env, height=0.54, vz=-0.2)
    assert (env._reward_jump_apex() * env.dt).item() == pytest.approx(1.0)
    env._pre_decimation_step()
    sample(env, height=0.53, vz=-0.3)
    assert env._reward_jump_apex().item() == 0


def test_height_score_penalizes_equal_undershoot_and_overshoot(event_env):
    env = event_env
    sample(env, height=0.5, vz=0.4)
    sample(env, height=0.53, vz=0.2)
    sample(env, height=0.55, vz=0)
    # Reuse the exact first-flight trajectory with a different fixed target.
    expected = math.exp(-1)
    for goal in (0.45, 0.65):
        env.goal_height.fill_(goal)
        env.apex_recorded.zero_()
        env._apex_pulse.zero_()
        sample(env, height=0.55, vz=0)
        assert (env._reward_jump_apex() * env.dt).item() == pytest.approx(expected)


def test_peak_excludes_trigger_stance_and_freezes_at_scored_apex(event_env):
    env = event_env
    env.peak_height.fill_(0.65)  # Earlier stance is not airborne peak height.
    sample(env, height=0.28, vz=0.4)
    sample(env, height=0.29, vz=0.2)
    sample(env, height=0.30, vz=0)
    assert env.peak_height.item() == pytest.approx(0.30)
    scored = (env._reward_jump_apex() * env.dt).item()
    assert scored == pytest.approx(math.exp(-(((0.30 - 0.55) / 0.1) ** 2)))
    sample(env, height=0.70, vz=0.1)
    assert env.peak_height.item() == pytest.approx(0.30)
    assert (env._reward_jump_apex() * env.dt).item() == pytest.approx(scored)


@pytest.mark.parametrize(
    "ratio,expected", [(-1, 0), (0, 0), (0.5, 0.25), (1, 1), (2, 1)]
)
def test_launch_velocity_uses_remaining_rise_and_saturates(event_env, ratio, expected):
    env = event_env
    env.root_states[:, 2] = 0.35
    env.contact_forces.zero_()
    # Launch shaping remains active until the last supporting foot leaves.
    env.contact_forces[:, env.feet_indices[0], 2] = 40
    velocity = torch.tensor([[0.0, 0.0, ratio * math.sqrt(2 * 9.81 * 0.20)]])
    env._accumulate_launch_rewards(env.dt, velocity)
    assert env._reward_jump_launch_velocity().item() == pytest.approx(expected)
    assert env._reward_jump_launch_delay().item() == pytest.approx(-1)


@pytest.mark.parametrize("rise", [0.0, -0.1, 1e-9, 1e-5])
def test_launch_near_target_is_finite_and_supported_height_is_not_success(
    event_env, rise
):
    env = event_env
    env.root_states[:, 2] = 0.5
    env.goal_height.fill_(0.5 + rise)
    env.contact_forces[:, env.feet_indices, 2] = 40
    env._accumulate_launch_rewards(env.dt, torch.tensor([[0.0, 0.0, 1.0]]))
    score = env._reward_jump_launch_velocity()
    assert torch.isfinite(score).all()
    # Float32 rounds a 1e-9 rise at 0.5 m to zero: use actual stored command.
    positive_rise = bool(env.goal_height[0, 0] > env.root_states[0, 2])
    assert score.item() == float(positive_rise)
    assert env._reward_jump_launch_delay().item() == -1
    assert env._reward_jump_apex().item() == 0


def test_launch_guard_sets_minimum_positive_velocity_denominator(event_env):
    env = event_env
    env.root_states[:, 2] = 0.5
    env.goal_height.fill_(0.50001)
    env.contact_forces[:, env.feet_indices, 2] = 40
    velocity = torch.tensor([[0.0, 0.0, 0.5 * math.sqrt(2 * 9.81 * 0.001)]])
    env._accumulate_launch_rewards(env.dt, velocity)
    assert env._reward_jump_launch_velocity().item() == pytest.approx(0.25)


@pytest.mark.parametrize(
    "boundary",
    ["waiting", "airgap", "flight", "touchdown", "recovery", "failure", "deadline"],
)
def test_launch_rewards_stop_at_event_boundaries(event_env, boundary):
    env = event_env
    env.root_states[:, 2] = 0.35
    env.contact_forces[:, env.feet_indices, 2] = 40
    if boundary == "waiting":
        env.active.zero_()
    elif boundary == "airgap":
        env.contact_forces.zero_()
    elif boundary == "flight":
        env.flight_confirmed.fill_(True)
    elif boundary == "touchdown":
        env.touchdown.fill_(True)
    elif boundary == "recovery":
        env.outcome.fill_(1)
    elif boundary == "failure":
        env.outcome.fill_(2)
        env._forbidden_step.fill_(True)
    elif boundary == "deadline":
        env.outcome.fill_(3)
    env._accumulate_launch_rewards(env.dt, torch.tensor([[0.0, 0.0, 4.0]]))
    assert env._reward_jump_launch_velocity().item() == 0
    assert env._reward_jump_launch_delay().item() == 0


def test_unconfirmed_flight_pauses_then_confirmed_flight_permanently_stops_launch(
    event_env,
):
    env = event_env
    sample(env, height=0.35, support=True, vz=0.5)
    assert env._reward_jump_launch_delay().item() < 0
    env._pre_decimation_step()
    sample(env, height=0.36, vz=0.5)
    assert not env.flight_confirmed.item()
    assert env._reward_jump_launch_delay().item() == 0
    sample(env, height=0.35, support=True, vz=0.5)
    assert env._reward_jump_launch_delay().item() < 0
    sample(env, height=0.36, vz=0.5)
    sample(env, height=0.37, vz=0.5)
    assert env.flight_confirmed.item()
    env._pre_decimation_step()
    sample(env, height=0.35, support=True, vz=0.5)
    assert env._reward_jump_launch_velocity().item() == 0
    assert env._reward_jump_launch_delay().item() == 0
    env._reset_idx(torch.tensor([True]))
    assert env._reward_jump_launch_velocity().item() == 0
    assert env._reward_jump_launch_delay().item() == 0


@pytest.mark.parametrize("substeps", [1, 4, 8])
def test_launch_time_integral_has_correct_sign_and_dt_scaling(event_env, substeps):
    env = event_env
    env.root_states[:, 2] = 0.35
    env.contact_forces[:, env.feet_indices, 2] = 40
    velocity = torch.tensor([[0.0, 0.0, math.sqrt(2 * 9.81 * 0.20)]])
    for _ in range(substeps):
        env._accumulate_launch_rewards(env.dt / substeps, velocity)
    velocity_return = env._reward_jump_launch_velocity() * env.dt
    delay_return = 1.1 * env._reward_jump_launch_delay() * env.dt
    assert velocity_return.item() == pytest.approx(env.dt)
    assert delay_return.item() == pytest.approx(-1.1 * env.dt)
    assert (velocity_return + delay_return).item() == pytest.approx(
        -0.1 * env.dt, abs=1e-8
    )


def test_reset_drop_has_no_apex_and_rebound_cannot_supply_one(event_env):
    env = event_env
    sample(env, height=0.5, vz=-0.2)
    sample(env, height=0.45, vz=-0.4)
    sample(env, height=0.32, support=True)
    assert env.flight_confirmed.item()
    assert env.touchdown.item()
    assert not env.apex_recorded.item()
    for _ in range(3):
        sample(env, height=0.55, vz=0.3)
    sample(env, height=0.6, vz=0)
    assert not env.apex_recorded.item()
    assert env._reward_jump_apex().item() == 0


def test_landing_requires_flight_and_sustained_support_and_pays_once(event_env):
    env = event_env
    for _ in range(45):
        sample(env, support=True)
    assert env._reward_jump_landing().item() == 0
    apex(env)
    for _ in range(20):
        sample(env, height=0.32, support=True)
    sample(env, height=0.33)  # A support interruption resets the settling hold.
    for _ in range(39):
        sample(env, height=0.32, support=True)
    assert env._reward_jump_landing().item() == 0
    sample(env, height=0.32, support=True)
    assert (env._reward_jump_landing() * env.dt).item() == pytest.approx(1)
    env._pre_decimation_step()
    for _ in range(100):
        sample(env, height=0.32, support=True)
    env._check_terminations_and_timeouts()
    assert env.outcome.item() == 1
    assert env.timed_out.item()
    assert not env.terminated.item()
    assert env._reward_jump_landing().item() == 0


def test_tilt_drift_postmotion_and_effort_have_expected_scales(event_env):
    env = event_env
    env._trigger_xy[:] = env.root_states[:, :2]
    env.root_states[:, 0] += 0.2
    env.root_states[:, 3:7] = torch.tensor(
        [math.sin(math.radians(20) / 2), 0, 0, math.cos(math.radians(20) / 2)]
    )
    env.root_states[:, 7:13] = torch.tensor([0.5, 0, 0, 0, 0, 2.0])
    env.torques[:] = env.actuated_torque_limits
    env.touchdown.fill_(True)
    env._action_change.fill_(-1)
    _, _, tilt, vel, omega, _ = env._jump_measurements()
    env._accumulate_rewards(env.dt, tilt, vel, omega)
    assert env._reward_jump_tilt().item() == pytest.approx(-1, abs=1e-5)
    assert env._reward_jump_drift().item() == pytest.approx(-1, abs=1e-5)
    assert env._reward_jump_postmotion().item() == pytest.approx(-2)
    assert env._reward_jump_torque().item() == pytest.approx(-1)
    assert env._reward_jump_action_change().item() == pytest.approx(-1)


def test_tangential_foot_force_does_not_count_as_ground_support(event_env):
    env = event_env
    env.contact_forces.zero_()
    env.contact_forces[:, env.feet_indices, 0] = 100
    airborne, _, _, _, _, stable = env._jump_measurements()
    assert airborne.item()
    assert not stable.item()


def test_terminal_contact_overrides_landing_and_uses_separate_penalty(event_env):
    env = event_env
    apex(env)
    for _ in range(39):
        sample(env, height=0.32, support=True)
    sample(env, height=0.32, support=True, forbidden=True)
    env._check_terminations_and_timeouts()
    assert env.outcome.item() == 2
    assert env.terminated.item()
    assert env._reward_jump_landing().item() == 0
    assert (env._reward_jump_terminal_unsafe() * env.dt).item() <= -5


def test_deadline_covers_recovery_and_no_takeoff(event_env):
    env = event_env
    env.time_since_trigger.fill_(2.995)
    sample(env, support=True)
    env._check_terminations_and_timeouts()
    assert env.outcome.item() == 3
    assert env.timed_out.item()
    assert env._reward_jump_apex().item() == 0
    assert env._reward_jump_landing().item() == 0
    # A latched landing is not exemption from the complete-event deadline.
    env.outcome.fill_(1)
    env.active.fill_(True)
    env.time_since_trigger.fill_(2.995)
    sample(env, support=True)
    env._check_terminations_and_timeouts()
    assert env.outcome.item() == 3


def test_reset_preserves_done_flags_until_runner_has_read_them(event_env):
    env = event_env
    env.outcome.fill_(3)
    env._check_terminations_and_timeouts()
    assert env.timed_out.item()
    env._reset_idx(env.to_be_reset)
    assert env.outcome.item() == 0
    assert env.timed_out.item(), "runner stores done flags after resetting worlds"
    env.step()
    assert not env.timed_out.item()
    assert not env.terminated.item()


def test_automatic_trigger_does_not_charge_preceding_physics_time(event_env):
    env = event_env
    env._reset_idx(torch.tensor([True]))
    env.set_interactive_mode(False)
    env._settle_elapsed.fill_(env.cfg.jump.settle_time - env.cfg.sim_dt)
    env._auto_wait.zero_()
    sample(env, height=0.32, support=True)
    assert env.active.item()
    assert env._wait_elapsed.item() == 0
    assert env.time_since_trigger.item() == 0
    sample(env, height=0.32, support=True)
    assert env.time_since_trigger.item() == pytest.approx(env.cfg.sim_dt)


def test_recovery_completion_before_deadline_latches_at_physics_resolution(event_env):
    env = event_env
    env.outcome.fill_(1)
    env._recovery_elapsed.fill_(0.495)
    env.time_since_trigger.fill_(2.985)
    for _ in range(4):
        sample(env, height=0.32, support=True)
    assert env.outcome.item() == 1
    assert env.time_since_trigger.item() == pytest.approx(2.990, abs=1e-6)
    assert env._recovery_complete.item()
    # Physical failure on a later substep still overrides completed recovery.
    sample(env, height=0.32, support=True, forbidden=True)
    env._check_terminations_and_timeouts()
    assert env.outcome.item() == 2
    assert env.terminated.item()


def test_joint_penalty_uses_safe_interval_width(event_env):
    env = event_env
    safe_range = env._safe_upper - env._safe_lower
    env.dof_pos[:] = env._safe_upper + safe_range
    _, _, tilt, vel, omega, _ = env._jump_measurements()
    env._accumulate_rewards(env.dt, tilt, vel, omega)
    assert env._reward_jump_unsafe().item() == pytest.approx(-1)


@pytest.mark.parametrize("substeps", [1, 4, 8])
def test_equivalent_constant_cost_integrates_independently_of_decimation(
    event_env, substeps
):
    env = event_env
    env.cfg.control.decimation = substeps
    env.root_states[:, 0] = env._trigger_xy[:, 0] + 0.2
    for _ in range(substeps):
        sample(env, support=True)
    assert (env._reward_jump_drift() * env.dt).item() == pytest.approx(-env.dt)
