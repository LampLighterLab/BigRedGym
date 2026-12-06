"""Synthetic state/reward oracles; CPU construction is not jump capability."""

import math

import pytest
import torch

from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.envs.go2.go2jump import Go2Jump
from gym.envs.go2.go2jump_config import (
    Go2JumpAlignedCfg,
    Go2JumpAlignedRunnerCfg,
    Go2JumpCfg,
    Go2JumpRunnerCfg,
)
from gym.utils.helpers import class_to_dict
from gym.utils.task_registry import select_backend, task_registry


@pytest.fixture
def env():
    cfg, runner = Go2JumpAlignedCfg(), Go2JumpAlignedRunnerCfg()
    cfg.env.num_envs = 2
    cfg.seed = 719
    apply_domain_randomization_override(cfg, "off")
    task_registry.convert_frequencies_to_params(cfg, runner)
    task = Go2Jump(cfg, "cpu", True, select_backend(cfg, "cpu"))
    task.set_interactive_mode(True)
    try:
        yield task
    finally:
        task._backend.close()


def mask(env):
    return torch.ones(env.num_envs, dtype=torch.bool)


def sample(env, *, supported=True, speed=0.0):
    """Overwrite sensor state, then execute the real physics-sample bookkeeping."""
    env.contact_forces.zero_()
    if supported:
        env.contact_forces[:, env.feet_indices, 2] = 10.0
    env.root_states[:, 3:13] = 0.0
    env.root_states[:, 6] = 1.0
    env.root_states[:, 7] = speed
    env._update_jump_state()


def trigger(env):
    env.rearm(mask(env))
    assert env.trigger(mask(env), torch.full((2, 1), 0.55)).all()


def flight(env):
    for _ in range(2):
        sample(env, supported=False)
    assert env.flight_confirmed.all()
    assert not env.touchdown.any()


def touchdown(env):
    trigger(env)
    flight(env)
    sample(env)
    assert env.touchdown.all()


def payment(env):
    return env._reward_jump_touchdown_stability() * env.dt * 5.0


def test_weight_only_aligned_profile_and_all_other_settings_unchanged():
    legacy = class_to_dict(Go2JumpRunnerCfg().critic.reward.weights)
    aligned = class_to_dict(Go2JumpAlignedRunnerCfg().critic.reward.weights)
    assert "jump_touchdown_stability" not in legacy
    assert aligned.pop("jump_touchdown_stability") == 5.0
    aligned["jump_launch_velocity"] = legacy["jump_launch_velocity"]
    assert aligned == legacy
    for cls in (Go2JumpCfg, Go2JumpAlignedCfg):
        cfg = cls()
        assert cfg.jump.goal_height_range == [0.45, 0.65]
        assert cfg.jump.landing_time == 0.2
        assert cfg.jump.recovery_time == 0.5
    assert Go2JumpAlignedRunnerCfg.actor.obs == Go2JumpRunnerCfg.actor.obs


def test_constructor_public_reset_and_warmup_cannot_pay(env):
    assert not payment(env).any()
    assert not env._touchdown_stability_best.any()
    for flag in ("_constructing", "_interface_warmup"):
        touchdown(env)
        env._pre_decimation_step()
        before = env._touchdown_stability_best.clone()
        setattr(env, flag, True)
        sample(env)
        setattr(env, flag, False)
        assert not payment(env).any()
        torch.testing.assert_close(env._touchdown_stability_best, before)
    env.reset()
    assert not payment(env).any()
    assert not env._touchdown_stability_best.any()


def test_accepted_trigger_confirmed_flight_then_first_touchdown_required(env):
    sample(env)
    assert not env.trigger(mask(env), torch.full((2, 1), 0.55)).any()
    sample(env)
    assert not payment(env).any()
    trigger(env)
    sample(env)
    assert not payment(env).any()
    sample(env, supported=False)  # Contact flicker is not confirmed flight.
    sample(env)
    assert not env.flight_confirmed.any()
    assert not env.touchdown.any()
    assert not payment(env).any()
    flight(env)
    assert not payment(env).any()
    sample(env)
    torch.testing.assert_close(payment(env), torch.full((2,), 0.125))
    assert not env.launch_complete.any()  # No velocity/height qualification.
    assert not env._landing_elapsed.any()
    assert not env._landing_pulse.any()
    assert not env.outcome.any()


def test_interrupted_holds_rebounds_and_rejected_retriggers_cannot_farm(env):
    touchdown(env)
    for _ in range(9):
        sample(env)
    torch.testing.assert_close(payment(env), torch.full((2,), 1.25))
    assert not env.trigger(mask(env), torch.full((2, 1), 0.60)).any()
    sample(env, speed=0.2)
    assert not env._touchdown_stability_elapsed.any()
    for _ in range(10):
        sample(env)
    torch.testing.assert_close(payment(env), torch.full((2,), 1.25))
    sample(env, supported=False)
    assert env.touchdown.all()  # First-touchdown latch survives rebound.
    for _ in range(20):
        sample(env)
    torch.testing.assert_close(payment(env), torch.full((2,), 2.5))
    for _ in range(100):
        sample(env)
    torch.testing.assert_close(payment(env), torch.full((2,), 5.0))
    torch.testing.assert_close(env._touchdown_stability_best, torch.ones(2))
    assert not env.outcome.any()  # Extra shaping never grants qualified landing.


@pytest.mark.parametrize(
    "blocker",
    ["foot_threshold", "tangential", "tilt", "linear_xy", "linear_z", "angular"],
)
def test_exact_shared_strict_stability_predicate(env, blocker):
    touchdown(env)
    env._pre_decimation_step()
    # Start from a stable sample, then change exactly one readiness measurement.
    sample(env)
    env._pre_decimation_step()
    if blocker == "foot_threshold":
        env.contact_forces[:, env.feet_indices[0], 2] = 5.0
    elif blocker == "tangential":
        env.contact_forces[:, env.feet_indices, 2] = 0.0
        env.contact_forces[:, env.feet_indices, 0] = 100.0
    elif blocker == "tilt":
        angle = math.radians(10.01)
        env.root_states[:, 3] = math.sin(angle / 2)
        env.root_states[:, 6] = math.cos(angle / 2)
    elif blocker == "linear_xy":
        env.root_states[:, 7:9] = 0.11  # Each component < .15; norm > .15.
    elif blocker == "linear_z":
        env.root_states[:, 9] = 0.15
    else:
        env.root_states[:, 10] = 0.5
    assert not env._jump_measurements()[-1].any()
    env._update_jump_state()
    assert not payment(env).any()
    assert not env._touchdown_stability_elapsed.any()
    assert (env._touchdown_stability_best > 0).all()


def test_yaw_does_not_block_stability(env):
    touchdown(env)
    env._pre_decimation_step()
    env.root_states[:, 5:7] = torch.tensor([1.0, 0.0])
    assert env._jump_measurements()[-1].all()
    env._update_jump_state()
    assert (payment(env) > 0).all()


@pytest.mark.parametrize("operation", ["rearm", "world_reset"])
def test_masked_history_reset_preserves_earned_pulse_and_other_world(env, operation):
    touchdown(env)
    for _ in range(9):
        sample(env)
    hold = env._touchdown_stability_elapsed.clone()
    best = env._touchdown_stability_best.clone()
    earned = payment(env).clone()
    phase = env.phase.clone()
    selected = torch.tensor([True, False])
    if operation == "rearm":
        env.rearm(selected)
        torch.testing.assert_close(env.phase, phase)
    else:
        env._reset_idx(selected)
    assert env._touchdown_stability_elapsed[0] == 0
    assert env._touchdown_stability_best[0] == 0
    assert env._touchdown_stability_elapsed[1] == hold[1]
    assert env._touchdown_stability_best[1] == best[1]
    torch.testing.assert_close(payment(env), earned)
    env._pre_decimation_step()
    sample(env)
    assert payment(env)[0] == 0
    assert payment(env)[1] > 0
    if operation == "rearm":
        assert env.trigger(selected, torch.full((2, 1), 0.55))[0]
        for _ in range(2):
            sample(env, supported=False)
        assert env.flight_confirmed[0]
        assert not env.touchdown[0]
        env._pre_decimation_step()
        sample(env)
        assert payment(env)[0] == pytest.approx(0.125)


def test_reward_reader_is_pure_and_pulses_clear_only_at_control_boundary(env):
    touchdown(env)
    buffers = {
        name: getattr(env, name).clone()
        for name in (
            "_touchdown_stability_elapsed",
            "_touchdown_stability_best",
            "_touchdown_stability_pulse",
        )
    }
    first = env._reward_jump_touchdown_stability()
    second = env._reward_jump_touchdown_stability()
    torch.testing.assert_close(first, second)
    assert first.shape == (2,)
    for name, expected in buffers.items():
        torch.testing.assert_close(getattr(env, name), expected)
    env._pre_decimation_step()
    assert not payment(env).any()
    torch.testing.assert_close(
        env._touchdown_stability_best, buffers["_touchdown_stability_best"]
    )


@pytest.mark.parametrize("control_dt,decimation", [(0.01, 2), (0.02, 4), (0.01, 4)])
def test_physics_and_control_dt_compensated_once(env, control_dt, decimation):
    env.dt = control_dt
    env.cfg.control.decimation = decimation
    trigger(env)
    for _ in range(math.ceil(0.01 / (control_dt / decimation))):
        sample(env, supported=False)
    total = torch.zeros(2)
    for _ in range(round(0.24 / control_dt)):
        env._pre_decimation_step()
        for _ in range(decimation):
            sample(env)
        total += payment(env)
    torch.testing.assert_close(total, torch.full((2,), 5.0))


@pytest.mark.parametrize("finished", ["deadline", "failure", "recovered", "inactive"])
def test_no_further_payment_after_event_done(env, finished):
    touchdown(env)
    env._pre_decimation_step()
    if finished == "deadline":
        env.outcome[:] = 3
    elif finished == "failure":
        env.outcome[:] = 2
    elif finished == "recovered":
        env.outcome[:] = 1
        env._recovery_complete[:] = True
    else:
        env.active[:] = False
    sample(env)
    assert not payment(env).any()
    assert not env._touchdown_stability_elapsed.any()


def test_forbidden_contact_norm_stops_progress_retains_earlier_pulse(env):
    touchdown(env)
    earned = payment(env).clone()
    env.contact_forces[:, env._nonfoot_indices[0], :2] = 4.0
    assert env._jump_measurements()[1].all()  # Magnitude, not world-up force.
    env._update_jump_state()
    assert (env.outcome == 2).all()
    torch.testing.assert_close(payment(env), earned)
    assert not env._touchdown_stability_elapsed.any()
    env._check_terminations_and_timeouts()
    assert not (payment(env) * ~env.terminated).any()  # Existing runner mask.


def test_qualified_landing_and_recovery_completion_keep_same_control_pulse(env):
    touchdown(env)
    env.launch_complete[:] = True
    env._landing_elapsed[:] = env.cfg.jump.landing_time - 0.005
    env._pre_decimation_step()
    sample(env)
    assert (env.outcome == 1).all()
    assert (env._landing_pulse == 1).all()
    assert not env._recovery_complete.any()
    # Outcome 1 still pays during recovery; no change to recovery qualification.
    env._recovery_elapsed[:] = env.cfg.jump.recovery_time - 0.005
    sample(env)
    assert env._recovery_complete.all()
    earned = payment(env).clone()
    assert (earned > 0).all()
    sample(env)
    torch.testing.assert_close(payment(env), earned)
    env._check_terminations_and_timeouts()
    assert env.timed_out.all()
    assert not env.terminated.any()
    torch.testing.assert_close(payment(env) * ~env.terminated, earned)
    env._reset_idx(mask(env))
    torch.testing.assert_close(payment(env), earned)


def test_deadline_substep_retains_earned_progress_but_cannot_pay_again(env):
    touchdown(env)
    env.time_since_trigger[:] = env.cfg.jump.event_deadline - 0.005
    env._pre_decimation_step()
    sample(env)
    assert (env.outcome == 3).all()
    earned = payment(env).clone()
    assert (earned > 0).all()
    sample(env)
    torch.testing.assert_close(payment(env), earned)
    env._pre_decimation_step()
    sample(env)
    assert not payment(env).any()
