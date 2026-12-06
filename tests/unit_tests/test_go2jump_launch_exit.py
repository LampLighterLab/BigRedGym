"""Synthetic physics-sample launch exits; no learned jump-quality claims."""

import pytest
import torch

from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.envs.go2.go2jump_config import Go2JumpCfg, Go2JumpRunnerCfg
from gym.utils.task_registry import task_registry


MODES = ("contact", "contact_and_velocity", "velocity")
LAUNCH_INTEGRALS = (
    "launch_velocity",
    "launch_delay",
    "launch_linear_score",
    "launch_quadratic_score",
)


@pytest.fixture
def exit_env():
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


def prepare(env, mode="contact", form="quadratic"):
    env.set_launch_exit_mode(mode)
    env.set_launch_score_form(form)
    env.ready.fill_(True)
    env.trigger(torch.ones(2, dtype=torch.bool), torch.full((2, 1), 0.55))
    env.root_states[:, 2] = 0.35
    env.root_states[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    env.root_states[:, 7:13] = 0
    env.contact_forces.zero_()
    env._pre_decimation_step()


def required_vz(env):
    rise = (env.goal_height[:, 0] - env.root_states[:, 2]).clamp(min=0.0)
    return torch.sqrt(2.0 * env.LAUNCH_GRAVITY * rise)


def sample(env, ratio=0.5, support=False):
    env.root_states[:, 9] = required_vz(env) * ratio
    env.contact_forces.zero_()
    if support:
        env.contact_forces[:, env.feet_indices[0], 2] = 40
    env._update_jump_state()


def assert_no_launch(env):
    for name in LAUNCH_INTEGRALS:
        assert not env._integrals[name].any(), name


def test_selector_validation_immutability_and_reset_persistence(exit_env):
    env = exit_env
    assert env.launch_exit_mode == "contact"
    assert env.launch_complete.shape == (2,)
    assert env.launch_complete.dtype == torch.bool
    assert not env.launch_complete.any()
    for invalid in (None, 1, [], torch.tensor([1, 2]), "", "Contact", "both"):
        with pytest.raises(ValueError):
            env.set_launch_exit_mode(invalid)
        assert env.launch_exit_mode == "contact"
    with pytest.raises(AttributeError):
        env.launch_exit_mode = "velocity"
    for mode in MODES:
        env.set_launch_exit_mode(mode)
    prepare(env, "velocity")
    sample(env, ratio=1, support=True)
    assert env.launch_complete.all()
    env._reset_idx(torch.tensor([True, False]))
    assert env.launch_exit_mode == "velocity"
    assert env.launch_complete.tolist() == [False, True]
    assert env.active.tolist() == [False, True]
    env.set_launch_exit_mode("velocity")  # Same selection is safe even mid-event.
    for mode in ("contact", "contact_and_velocity"):
        with pytest.raises(ValueError, match="active"):
            env.set_launch_exit_mode(mode)
    env._reset_idx(torch.tensor([False, True]))
    assert env.launch_exit_mode == "velocity"
    assert not env.launch_complete.any()
    env.set_launch_exit_mode("contact")


@pytest.mark.parametrize("mode", ["velocity", "contact_and_velocity"])
@pytest.mark.parametrize("rise", [0.2, 1e-5, 0.0, -0.1])
def test_exact_ballistic_threshold_is_positive_world_vz_without_score_guard(
    exit_env, mode, rise
):
    env = exit_env
    prepare(env, mode)
    env.root_states[:, 2] = env.goal_height[:, 0] - rise
    env.flight_confirmed.fill_(True)
    threshold = required_vz(env)
    env.root_states[:, 9] = torch.nextafter(threshold, torch.zeros_like(threshold))
    env._update_jump_state()
    assert not env.launch_complete.any()
    # At/above target, zero is insufficient: an upward velocity is required.
    env.root_states[:, 9] = torch.where(threshold > 0, threshold, 1e-6)
    env.root_states[:, 7:9] = 100  # Horizontal speed must not affect B.
    env._pre_decimation_step()
    env._update_jump_state()
    assert env.launch_complete.all()
    assert_no_launch(env)  # Threshold-crossing sample itself is not rewarded.


@pytest.mark.parametrize("mode", MODES)
def test_current_contact_predicate_and_flight_confirmation(exit_env, mode):
    env = exit_env
    prepare(env, mode)
    # Exactly threshold force counts as detached, including tangential loads.
    env.contact_forces[:, env.feet_indices, 2] = env.cfg.jump.support_force
    env.contact_forces[:, env.feet_indices, 0] = 100
    env.root_states[:, 9] = required_vz(env)
    env._update_jump_state()
    assert not env.flight_confirmed.any()
    assert env.launch_complete.tolist() == [mode == "velocity"] * 2
    env._update_jump_state()
    assert env.flight_confirmed.all()
    assert env.launch_complete.all()


def test_contact_and_velocity_requires_simultaneous_current_predicates(exit_env):
    env = exit_env
    prepare(env, "contact_and_velocity")
    sample(env, ratio=1.1, support=True)  # B alone must not latch.
    assert not env.launch_complete.any()
    sample(env, ratio=0.5)
    sample(env, ratio=0.5)  # A alone must not combine with historical B.
    assert env.flight_confirmed.all()
    assert not env.launch_complete.any()
    sample(env, ratio=1.1, support=True)  # Historical A is not current A.
    assert env.touchdown.all()
    assert not env.launch_complete.any()
    sample(env, ratio=1.0)  # Both now true, even with touchdown latched.
    assert env.launch_complete.all()


def test_default_completion_reflects_contact_not_velocity(exit_env):
    env = exit_env
    prepare(env)
    sample(env, ratio=0.1)
    assert not env.launch_complete.any()
    sample(env, ratio=0.1)
    assert env.flight_confirmed.all()
    assert env.launch_complete.all()


@pytest.mark.parametrize("mode", ["velocity", "contact_and_velocity"])
@pytest.mark.parametrize("form", ["linear", "quadratic"])
@pytest.mark.parametrize("rise", [-0.1, 0.0, 1e-5])
def test_new_modes_retain_finite_score_guard_and_positive_rise_credit(
    exit_env, mode, form, rise
):
    env = exit_env
    prepare(env, mode, form)
    env.root_states[:, 2] = env.goal_height[:, 0] - rise
    velocity = torch.zeros(2, 3)
    velocity[:, 2] = 0.5 * (2 * env.LAUNCH_GRAVITY * env.LAUNCH_HEIGHT_GUARD) ** 0.5
    # Test score math independently of exit detection, as the legacy score tests do.
    env._accumulate_launch_rewards(env.dt, velocity)
    linear = 0.5 if rise > 0 else 0.0
    quadratic = linear**2
    for name, value in (
        ("launch_velocity", linear if form == "linear" else quadratic),
        ("launch_linear_score", linear),
        ("launch_quadratic_score", quadratic),
        ("launch_delay", -1.0),
    ):
        assert torch.isfinite(env._integrals[name]).all()
        assert env._integrals[name].tolist() == pytest.approx([value * env.dt] * 2)


@pytest.mark.parametrize("mode", MODES)
def test_exit_is_per_world_latched_no_rearm_and_does_not_end_event(exit_env, mode):
    env = exit_env
    prepare(env, mode)
    env.flight_confirmed.fill_(True)
    env.root_states[:, 9] = required_vz(env)
    env.contact_forces[1, env.feet_indices[0], 2] = 40
    if mode == "velocity":
        env.root_states[1, 9] = -1
    env._update_jump_state()
    assert env.launch_complete.tolist() == [True, False]
    assert env.active.all()
    assert not env.outcome.any()
    env._pre_decimation_step()
    sample(env, ratio=-1, support=True)
    assert env.launch_complete.tolist() == [True, False]
    for name in LAUNCH_INTEGRALS:
        assert env._integrals[name][0] == 0
    env.ready.fill_(True)
    assert not env.trigger(torch.ones(2, dtype=torch.bool), env.goal_height).any()
    assert env.launch_complete.tolist() == [True, False]


@pytest.mark.parametrize("mode", ["velocity", "contact_and_velocity"])
@pytest.mark.parametrize("form", ["linear", "quadratic"])
@pytest.mark.parametrize("substeps", [1, 4, 8])
def test_new_modes_shape_gaps_flight_touchdown_and_integrate_dt(
    exit_env, mode, form, substeps
):
    env = exit_env
    prepare(env, mode, form)
    env.cfg.control.decimation = substeps
    env.flight_confirmed[1] = True
    env.touchdown[1] = True
    for i in range(substeps):
        sample(env, ratio=0.5, support=bool(i % 2))
    assert not env.launch_complete.any()
    expected = {
        "launch_velocity": 0.5 if form == "linear" else 0.25,
        "launch_linear_score": 0.5,
        "launch_quadratic_score": 0.25,
        "launch_delay": -1.0,
    }
    for name, value in expected.items():
        assert env._integrals[name].tolist() == pytest.approx([value * env.dt] * 2)
    snapshot = {name: value.clone() for name, value in env._integrals.items()}
    for _ in range(2):
        assert env._reward_jump_launch_velocity().tolist() == pytest.approx(
            [expected["launch_velocity"]] * 2
        )
        assert env._reward_jump_launch_delay().tolist() == pytest.approx([-1.0] * 2)
    for name, value in snapshot.items():
        assert torch.equal(env._integrals[name], value)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "boundary", ["waiting", "landed", "failure", "deadline", "forbidden"]
)
def test_exit_and_launch_rewards_require_active_pending_safe_event(
    exit_env, mode, boundary
):
    env = exit_env
    prepare(env, mode)
    env.flight_confirmed.fill_(True)
    env.root_states[:, 9] = required_vz(env)
    if boundary == "waiting":
        env.active.zero_()
    elif boundary == "forbidden":
        env.contact_forces[:, env._nonfoot_indices[0], 2] = 6
    else:
        env.outcome.fill_({"landed": 1, "failure": 2, "deadline": 3}[boundary])
    env._update_jump_state()
    assert not env.launch_complete.any()
    assert_no_launch(env)


@pytest.mark.parametrize("form", ["quadratic", "linear"])
def test_default_reward_and_diagnostics_are_bitwise_legacy(exit_env, form):
    env = exit_env
    prepare(env, form=form)
    expected = {name: torch.zeros(2) for name in LAUNCH_INTEGRALS}
    # Cover supported shaping, air gap, confirmed flight and rebound independently.
    for phase in range(5):
        env.contact_forces.zero_()
        if phase != 1:
            env.contact_forces[:, env.feet_indices[0], 2] = 40
        env.flight_confirmed[:] = torch.tensor([phase >= 2, False])
        env.touchdown[:] = torch.tensor([phase >= 3, False])
        env._forbidden_step[:] = torch.tensor([False, phase == 4])
        env.launch_complete.fill_(True)  # Must not replace legacy reward gating.
        velocity = torch.zeros(2, 3)
        velocity[:, 2] = required_vz(env) * (0.2 + phase * 0.3)
        dt = env.dt / (phase + 1)
        supported = (
            env.contact_forces[:, env.feet_indices, 2] > env.cfg.jump.support_force
        ).any(dim=1)
        launch = (
            env.active
            & (env.outcome == 0)
            & supported
            & ~env.flight_confirmed
            & ~env.touchdown
            & ~env._forbidden_step
        )
        rise = env.goal_height[:, 0] - env.root_states[:, 2]
        required = torch.sqrt(2.0 * 9.81 * rise.clamp(min=0.001))
        linear = (velocity[:, 2] / required).clamp(0.0, 1.0)
        quadratic = linear.square()
        for name, score in (
            ("launch_velocity", linear if form == "linear" else quadratic),
            ("launch_linear_score", linear),
            ("launch_quadratic_score", quadratic),
        ):
            expected[name].add_(launch * (rise > 0.0) * score * dt)
        expected["launch_delay"].add_(-launch.float() * dt)
        env._accumulate_launch_rewards(dt, velocity)
    for name, value in expected.items():
        assert torch.equal(env._integrals[name], value), name


@pytest.mark.parametrize("mode", MODES)
def test_launch_exit_does_not_skip_common_integrals(exit_env, mode):
    env = exit_env
    prepare(env, mode)
    env.flight_confirmed.fill_(True)
    env.root_states[:, 9] = required_vz(env)
    env.root_states[:, 0] = env._trigger_xy[:, 0] + 0.2
    env.torques[:] = env.actuated_torque_limits
    env._action_change.fill_(-1)
    env.dof_pos[:] = env._safe_upper + (env._safe_upper - env._safe_lower)
    env._update_jump_state()
    assert env.launch_complete.all()
    assert_no_launch(env)
    for name in ("drift", "torque", "action_change", "unsafe"):
        assert env._integrals[name].tolist() == pytest.approx([-env.cfg.sim_dt] * 2)
