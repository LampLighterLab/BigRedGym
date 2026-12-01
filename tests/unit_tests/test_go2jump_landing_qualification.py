"""Synthetic landing qualification trajectories, not learned jump evidence."""

import pytest
import torch

from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.envs.go2.go2jump_config import Go2JumpCfg, Go2JumpRunnerCfg
from gym.utils.task_registry import task_registry


@pytest.fixture
def landing_env():
    cfg, runner_cfg = Go2JumpCfg(), Go2JumpRunnerCfg()
    cfg.env.num_envs = 2
    cfg.seed = 17
    apply_domain_randomization_override(cfg, "off")
    task_registry.convert_frequencies_to_params(cfg, runner_cfg)
    env = task_registry.make_env("go2jump", cfg, device="cpu", headless=True)
    env.set_interactive_mode()
    try:
        yield env
    finally:
        env._backend.close()


def prepare(env, mode="valid_launch", exit_mode="contact_and_velocity"):
    env.set_landing_qualification(mode)
    env.set_launch_exit_mode(exit_mode)
    env.ready.fill_(True)
    env.trigger(torch.ones(2, dtype=torch.bool), torch.full((2, 1), 0.55))
    env._pre_decimation_step()


def sample(env, *, support=True, height=0.35, vz=0.0, forbidden=False):
    env.root_states[:, 2] = height
    env.root_states[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    env.root_states[:, 7:13] = 0
    env.root_states[:, 9] = vz
    env.contact_forces.zero_()
    if support:
        env.contact_forces[:, env.feet_indices, 2] = 40
    if forbidden:
        env.contact_forces[:, env._nonfoot_indices[0], 2] = 6
    env._update_jump_state()


def hold(env, duration):
    count = round(duration / (env.dt / env.cfg.control.decimation))
    for _ in range(count):
        sample(env)


def qualify(env):
    # sqrt(2*g*0.20) < 2: A and B hold together on confirmed flight.
    sample(env, support=False, vz=2.0)
    sample(env, support=False, vz=2.0)
    assert env.launch_complete.all()


def test_selector_validation_active_immutability_and_partial_reset(landing_env):
    env = landing_env
    assert env.landing_qualification == "legacy"
    for invalid in (None, True, 1, [], torch.tensor([1, 2]), "", "valid", "Legacy"):
        with pytest.raises(ValueError, match="landing qualification"):
            env.set_landing_qualification(invalid)
        assert env.landing_qualification == "legacy"
    with pytest.raises(AttributeError):
        env.landing_qualification = "valid_launch"
    prepare(env)
    qualify(env)
    hold(env, env.cfg.jump.landing_time)
    env._reset_idx(torch.tensor([True, False]))
    assert env.landing_qualification == "valid_launch"
    assert env.launch_complete.tolist() == [False, True]
    assert env.active.tolist() == [False, True]
    assert env.outcome.tolist() == [0, 1]
    assert env._landing_elapsed[0] == 0
    assert env._landing_elapsed[1] > 0
    env.set_landing_qualification("valid_launch")
    with pytest.raises(ValueError, match="active"):
        env.set_landing_qualification("legacy")
    env._reset_idx(torch.tensor([False, True]))
    assert env.landing_qualification == "valid_launch"
    assert not env.launch_complete.any()
    assert not env._landing_elapsed.any()
    assert not env._recovery_elapsed.any()
    assert not env._recovery_complete.any()
    env.set_landing_qualification("legacy")
    env._reset_idx(torch.ones(2, dtype=torch.bool))
    assert env.landing_qualification == "legacy"


@pytest.mark.parametrize("mode", ["legacy", "valid_launch"])
@pytest.mark.parametrize("trajectory", ["no_flight", "drop", "weak_ascent"])
def test_unqualified_shortcuts_do_not_land_in_treatment(landing_env, mode, trajectory):
    env = landing_env
    prepare(env, mode)
    if trajectory != "no_flight":
        vz = -0.2 if trajectory == "drop" else 0.2
        sample(env, support=False, vz=vz)
        sample(env, support=False, vz=vz)
        assert env.flight_confirmed.all()
        assert env.ascent_confirmed.tolist() == [trajectory == "weak_ascent"] * 2
    hold(env, env.cfg.jump.landing_time + env.cfg.jump.recovery_time)
    expected = mode == "legacy" and trajectory != "no_flight"
    assert not env.launch_complete.any()
    assert env.outcome.tolist() == [int(expected)] * 2
    assert env._landing_pulse.tolist() == [float(expected)] * 2
    assert env._recovery_complete.tolist() == [expected] * 2
    if not expected:
        assert not env._landing_elapsed.any()
        assert not env._recovery_elapsed.any()


@pytest.mark.parametrize("substeps", [1, 4, 8])
def test_qualified_landing_hold_once_dt_compensated_then_recovery(
    landing_env, substeps
):
    env = landing_env
    prepare(env)
    qualify(env)
    env.cfg.control.decimation = substeps
    dt = env.dt / substeps
    count = round(env.cfg.jump.landing_time / dt)
    for _ in range(count - 1):
        sample(env)
    assert not env._landing_pulse.any()
    sample(env, support=False)  # Contact interruption restarts the stable hold.
    assert not env._landing_elapsed.any()
    for _ in range(count - 1):
        sample(env)
    assert not env.outcome.any()
    sample(env)
    assert env.outcome.tolist() == [1, 1]
    assert not env._recovery_elapsed.any()  # No recovery on the success sample.
    assert (env._reward_jump_landing() * env.dt).tolist() == pytest.approx([1, 1])
    assert (env._reward_jump_landing() * env.dt).tolist() == pytest.approx([1, 1])
    env._pre_decimation_step()
    hold(env, env.cfg.jump.recovery_time)
    env._check_terminations_and_timeouts()
    assert env._recovery_complete.all()
    assert env.timed_out.all()
    assert not env.terminated.any()
    assert not env._landing_pulse.any()
    assert env.launch_complete.all()


@pytest.mark.parametrize("mode", ["legacy", "valid_launch"])
def test_same_sample_launch_exit_precedes_only_treatment_landing(landing_env, mode):
    env = landing_env
    prepare(env, mode, exit_mode="velocity")
    env.flight_confirmed.fill_(True)
    env.cfg.jump.landing_time = env.cfg.sim_dt
    # At the target any positive vz meets B; this vz also satisfies stability.
    # Touchdown, launch exit and landing can therefore coincide for velocity mode.
    sample(env, height=0.55, vz=0.05)
    assert env.touchdown.all()
    assert env.outcome.tolist() == [1, 1]
    assert env.launch_complete.tolist() == [mode == "valid_launch"] * 2
    assert (env._reward_jump_landing() * env.dt).tolist() == pytest.approx([1, 1])


@pytest.mark.parametrize("boundary", ["inactive", "failed", "deadline", "forbidden"])
def test_qualification_does_not_bypass_event_masks(landing_env, boundary):
    env = landing_env
    prepare(env)
    env.launch_complete.fill_(True)
    env.touchdown.fill_(True)
    env._landing_elapsed.fill_(env.cfg.jump.landing_time - env.cfg.sim_dt)
    if boundary == "inactive":
        env.active.zero_()
    elif boundary == "failed":
        env.outcome.fill_(2)
    elif boundary == "deadline":
        env.outcome.fill_(3)
    sample(env, forbidden=boundary == "forbidden")
    assert not env._landing_elapsed.any()
    assert not env._landing_pulse.any()
    assert not env._recovery_elapsed.any()
    assert not env._recovery_complete.any()
    assert not (env.outcome == 1).any()


def test_per_world_qualification_masks_landing_and_recovery(landing_env):
    env = landing_env
    prepare(env)
    env.flight_confirmed.fill_(True)
    env.launch_complete[0] = True
    hold(env, env.cfg.jump.landing_time)
    assert env.outcome.tolist() == [1, 0]
    assert env._landing_pulse.tolist() == [1, 0]
    assert env._landing_elapsed[1] == 0
    hold(env, env.cfg.jump.recovery_time)
    env._check_terminations_and_timeouts()
    assert env._recovery_complete.tolist() == [True, False]
    assert env.timed_out.tolist() == [True, False]
    assert env.active.tolist() == [False, True]


def test_unqualified_recovery_cannot_advance_even_with_injected_success(landing_env):
    env = landing_env
    prepare(env)
    env.outcome.fill_(1)
    env._recovery_elapsed.fill_(env.cfg.jump.recovery_time - env.cfg.sim_dt)
    before = env._recovery_elapsed.clone()
    sample(env)
    assert torch.equal(env._recovery_elapsed, before)
    assert not env._recovery_complete.any()


@pytest.mark.parametrize("qualified", [False, True])
def test_event_deadline_and_physical_failure_remain_independent(landing_env, qualified):
    env = landing_env
    prepare(env)
    if qualified:
        qualify(env)
        hold(env, env.cfg.jump.landing_time)
    env.time_since_trigger.fill_(env.cfg.jump.event_deadline - env.cfg.sim_dt)
    sample(env)
    env._check_terminations_and_timeouts()
    assert env.outcome.tolist() == [3, 3]
    assert env.timed_out.all()
    assert not env.terminated.any()
    # Safety remains authoritative even after a deadline or successful landing.
    sample(env, forbidden=True)
    env._check_terminations_and_timeouts()
    assert env.outcome.tolist() == [2, 2]
    assert env.terminated.all()
    assert not env.timed_out.any()


def test_unqualified_readiness_deadline_is_unchanged(landing_env):
    env = landing_env
    env.set_landing_qualification("valid_launch")
    env._readiness_achieved.zero_()
    env._readiness_elapsed.fill_(env.cfg.jump.readiness_deadline - env.cfg.sim_dt)
    sample(env, support=False)
    env._check_terminations_and_timeouts()
    assert env.outcome.tolist() == [3, 3]
    assert env.timed_out.all()
    assert not env._landing_pulse.any()


def test_completed_qualified_recovery_remains_physically_vulnerable(landing_env):
    env = landing_env
    prepare(env)
    qualify(env)
    hold(env, env.cfg.jump.landing_time + env.cfg.jump.recovery_time)
    assert env._recovery_complete.all()
    clock = env.time_since_trigger.clone()
    sample(env, forbidden=True)
    env._check_terminations_and_timeouts()
    assert torch.equal(env.time_since_trigger, clock)
    assert env.outcome.tolist() == [2, 2]
    assert env.terminated.all()
    assert not env.timed_out.any()
