"""Standing-height stability contract; no PPO, hardware, or jump-quality claim."""

import math
from types import SimpleNamespace

import pytest
import torch

import gym.envs  # noqa: F401 -- register public task profiles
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


def sensors(env, height=0.319):
    env.root_states[:, 2] = height
    env.root_states[:, 3:13] = 0
    env.root_states[:, 6] = 1
    env.contact_forces.zero_()
    env.contact_forces[:, env.feet_indices, 2] = 40


def hold(env, height, count):
    for _ in range(count):
        sensors(env, height)
        env._update_jump_state()


def start_touchdown(env):
    mask = torch.ones(2, dtype=torch.bool)
    env.rearm(mask)
    assert env.trigger(mask, torch.full((2, 1), 0.55)).all()
    for _ in range(2):
        sensors(env)
        env.contact_forces.zero_()
        env._update_jump_state()
    assert env.flight_confirmed.all()
    sensors(env)
    env._update_jump_state()
    assert env.touchdown.all()


def test_registered_profile_and_legacy_config_contract():
    cfg, runner = task_registry.get_cfgs("go2jump")
    assert isinstance(cfg, Go2JumpAlignedCfg)
    assert isinstance(runner, Go2JumpAlignedRunnerCfg)
    assert cfg.jump.standing_height == 0.319
    assert cfg.jump.stable_height_tolerance == 0.04
    assert not hasattr(Go2JumpCfg().jump, "standing_height")
    weights = class_to_dict(runner.critic.reward.weights)
    assert "jump_height" not in weights
    assert weights["jump_touchdown_stability"] == 5.0
    assert weights["jump_ready_progress"] == 1.0
    assert weights["jump_ready_completion"] == 5.0
    assert runner.actor.obs == Go2JumpRunnerCfg.actor.obs


@pytest.mark.parametrize("missing", ["standing_height", "stable_height_tolerance"])
def test_historical_aligned_config_fails_before_backend_setup(missing):
    jump = class_to_dict(Go2JumpAlignedCfg().jump)
    del jump[missing]
    cfg = SimpleNamespace(jump=SimpleNamespace(**jump))
    with pytest.raises(AttributeError, match=missing):
        Go2Jump(cfg, "cpu", True, None)


@pytest.mark.parametrize(
    "height,expected",
    [
        (0.319, True),
        (0.280, True),
        (0.358, True),
        (0.278, False),
        (0.360, False),
        (0.20, False),
        (0.55, False),
    ],
)
def test_aligned_height_band_and_legacy_height_independence(env, height, expected):
    sensors(env, height)
    assert env._jump_measurements()[-1].tolist() == [expected, expected]
    # The same measurements with the explicit legacy config retain old semantics.
    env._deploy_aligned = False
    env.cfg = Go2JumpCfg()
    assert env._jump_measurements()[-1].all()


@pytest.mark.parametrize("sign", [-1, 1])
def test_strict_boundary_without_decimal_rounding_ambiguity(env, sign):
    # Binary-exact translated band isolates strict '<' from decimal representation.
    # The production decimal constants and neighboring values are tested above.
    env.cfg.jump.standing_height = 0.3125
    env.cfg.jump.stable_height_tolerance = 0.03125
    boundary = torch.tensor(0.3125 + sign * 0.03125)
    inside = torch.nextafter(boundary, torch.tensor(0.3125))
    outside = torch.nextafter(boundary, torch.tensor(float(sign * math.inf)))
    for height, expected in ((inside, True), (boundary, False), (outside, False)):
        sensors(env, height)
        assert env._jump_measurements()[-1].tolist() == [expected, expected]


@pytest.mark.parametrize(
    "blocker",
    [
        "foot_threshold",
        "tangential",
        "forbidden",
        "tilt",
        "linear_xyz",
        "linear_z",
        "angular",
    ],
)
def test_other_stability_requirements_unchanged(env, blocker):
    sensors(env)
    assert env._jump_measurements()[-1].all()
    if blocker == "foot_threshold":
        env.contact_forces[:, env.feet_indices[0], 2] = 5
    elif blocker == "tangential":
        env.contact_forces[:, env.feet_indices, 2] = 0
        env.contact_forces[:, env.feet_indices, 0] = 100
    elif blocker == "forbidden":
        env.contact_forces[:, env._nonfoot_indices[0], :2] = 4
    elif blocker == "tilt":
        angle = math.radians(10.01)
        env.root_states[:, 3] = math.sin(angle / 2)
        env.root_states[:, 6] = math.cos(angle / 2)
    elif blocker == "linear_xyz":
        env.root_states[:, 7:10] = 0.09  # Each axis passes; full 3D norm fails.
    elif blocker == "linear_z":
        env.root_states[:, 9] = 0.15
    else:
        env.root_states[:, 10] = 0.5
    assert not env._jump_measurements()[-1].any()


def test_readiness_cannot_build_low_and_height_break_preserves_best(env):
    env._pre_decimation_step()
    hold(env, 0.20, 80)
    assert not env._settle_elapsed.any()
    assert not env.ready.any()
    assert not env._ready_best.any()
    assert not env._ready_progress_pulse.any()
    assert not env._ready_completion_pulse.any()
    hold(env, 0.319, 20)
    best = env._ready_best.clone()
    torch.testing.assert_close(best, torch.full((2,), 1 / 3))
    env._pre_decimation_step()
    hold(env, 0.20, 1)
    assert not env._settle_elapsed.any()
    torch.testing.assert_close(env._ready_best, best)
    hold(env, 0.319, 20)
    assert not env._ready_progress_pulse.any()
    hold(env, 0.319, 40)
    assert env.ready.all()
    assert env._ready_completion_pulse.eq(1).all()


def test_extra4_height_break_retains_best_and_cannot_farm(env):
    start_touchdown(env)
    hold(env, 0.319, 9)
    best = env._touchdown_stability_best.clone()
    torch.testing.assert_close(best, torch.full((2,), 0.25))
    env._pre_decimation_step()
    hold(env, 0.20, 1)
    assert not env._touchdown_stability_elapsed.any()
    torch.testing.assert_close(env._touchdown_stability_best, best)
    assert not env.trigger(
        torch.ones(2, dtype=torch.bool), torch.full((2, 1), 0.55)
    ).any()
    hold(env, 0.319, 10)
    assert not env._touchdown_stability_pulse.any()
    hold(env, 0.319, 10)
    torch.testing.assert_close(env._touchdown_stability_pulse, torch.full((2,), 0.25))
    assert not env.outcome.any()  # Progress never supplies launch qualification.


def test_qualified_landing_denied_low_then_nominal_hold_passes(env):
    start_touchdown(env)
    env.launch_complete.fill_(True)
    env._pre_decimation_step()
    hold(env, 0.20, 80)
    assert not env._landing_elapsed.any()
    assert not env._landing_pulse.any()
    assert not env._touchdown_stability_elapsed.any()
    assert not env.outcome.any()
    hold(env, 0.319, 40)
    assert env.outcome.eq(1).all()
    assert env._landing_pulse.eq(1).all()


def test_matched_nominal_real_zero_action_cpu_standing_passes(env):
    # Same aligned controller, 80/2 gains, flat ground and disabled DR; no injected
    # root state, velocity, force, residual, or EMA preload in this real fixture.
    for _ in range(round(2.0 / env.dt)):
        env.set_state("dof_pos_target", torch.zeros(2, 12))
        env.step()
        assert not env.terminated.any()
    assert env._jump_measurements()[-1].all()
    assert env.ready.all()
    torch.testing.assert_close(
        env.root_states[:, 2], torch.full((2,), 0.319), atol=0.005, rtol=0
    )
    assert env._ready_completion_paid.all()
