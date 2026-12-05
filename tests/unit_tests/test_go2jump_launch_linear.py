"""Analytic launch ablation contracts; no learned-controller quality claims."""

import math

import pytest
import torch

from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.envs.go2.go2jump_config import Go2JumpCfg, Go2JumpRunnerCfg
from gym.utils.task_registry import task_registry


@pytest.fixture
def launch_env():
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


def prepare_launch(env, form="quadratic", rise=0.2):
    env.set_launch_score_form(form)
    env.ready.fill_(True)
    env.trigger(torch.ones(2, dtype=torch.bool), torch.full((2, 1), 0.55))
    env.root_states[:, 2] = env.goal_height[:, 0] - rise
    env.root_states[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    env.root_states[:, 7:13] = 0
    env.contact_forces.zero_()
    # Any one supporting foot keeps the launch gate open.
    env.contact_forces[:, env.feet_indices[0], 2] = 40.0
    env._pre_decimation_step()


def velocity_for_ratio(env, ratio):
    rise = env.goal_height[:, 0] - env.root_states[:, 2]
    denominator = torch.sqrt(
        2 * env.LAUNCH_GRAVITY * rise.clamp(min=env.LAUNCH_HEIGHT_GUARD)
    )
    velocity = torch.zeros(2, 3)
    velocity[:, 2] = denominator * ratio
    return velocity


@pytest.mark.parametrize("form", ["linear", "quadratic"])
@pytest.mark.parametrize("ratio", [-2.0, 0.0, 0.25, 0.5, 1.0, 2.0])
def test_analytic_scores_and_selection(launch_env, form, ratio):
    env = launch_env
    prepare_launch(env, form)
    env._accumulate_launch_rewards(env.dt, velocity_for_ratio(env, ratio))
    linear = min(max(ratio, 0.0), 1.0)
    quadratic = linear**2
    assert env._integrals["launch_linear_score"].tolist() == pytest.approx(
        [linear * env.dt] * 2
    )
    assert env._integrals["launch_quadratic_score"].tolist() == pytest.approx(
        [quadratic * env.dt] * 2
    )
    expected = linear if form == "linear" else quadratic
    assert env._reward_jump_launch_velocity().tolist() == pytest.approx([expected] * 2)
    assert env._reward_jump_launch_delay().tolist() == pytest.approx([-1.0] * 2)


def test_default_is_exactly_legacy_quadratic(launch_env):
    env = launch_env
    assert env.launch_score_form == "quadratic"
    prepare_launch(env)
    expected = torch.zeros(2)
    for ratio, fraction in [(0.2, 0.25), (0.7, 0.5), (1.3, 0.25)]:
        velocity = velocity_for_ratio(env, ratio)
        dt = env.dt * fraction
        rise = env.goal_height[:, 0] - env.root_states[:, 2]
        required = torch.sqrt(2.0 * 9.81 * rise.clamp(min=0.001))
        score = (velocity[:, 2] / required).clamp(0.0, 1.0).square()
        expected.add_(env.active * (rise > 0.0) * score * dt)
        env._accumulate_launch_rewards(dt, velocity)
    assert torch.equal(env._integrals["launch_velocity"], expected)
    assert torch.equal(env._integrals["launch_quadratic_score"], expected)


@pytest.mark.parametrize("form", ["linear", "quadratic"])
@pytest.mark.parametrize("rise", [0.0, -0.1, 1e-5])
def test_height_reached_and_finite_guard(launch_env, form, rise):
    env = launch_env
    prepare_launch(env, form, rise)
    velocity = torch.zeros(2, 3)
    velocity[:, 2] = 0.5 * math.sqrt(2 * 9.81 * 0.001)
    env._accumulate_launch_rewards(env.dt, velocity)
    linear = 0.5 if rise > 0 else 0.0
    quadratic = linear**2
    for name, value in [
        ("launch_linear_score", linear),
        ("launch_quadratic_score", quadratic),
        ("launch_velocity", linear if form == "linear" else quadratic),
    ]:
        assert torch.isfinite(env._integrals[name]).all()
        assert env._integrals[name].tolist() == pytest.approx([value * env.dt] * 2)
    # Height gating affects credit, not the original supported delay rate.
    assert env._reward_jump_launch_delay().tolist() == pytest.approx([-1.0] * 2)


@pytest.mark.parametrize("form", ["linear", "quadratic"])
@pytest.mark.parametrize(
    "boundary",
    [
        "waiting",
        "airgap",
        "flight",
        "touchdown",
        "landed",
        "failure",
        "deadline",
        "forbidden",
    ],
)
def test_all_gates_apply_to_both_diagnostics_per_world(launch_env, form, boundary):
    env = launch_env
    prepare_launch(env, form)
    if boundary == "waiting":
        env.active[0] = False
    elif boundary == "airgap":
        env.contact_forces[0] = 0
        env.contact_forces[0, env.feet_indices, 0] = 100  # Not vertical support.
    elif boundary == "flight":
        env.flight_confirmed[0] = True
    elif boundary == "touchdown":
        env.touchdown[0] = True
    elif boundary == "landed":
        env.outcome[0] = 1
    elif boundary == "failure":
        env.outcome[0] = 2
    elif boundary == "deadline":
        env.outcome[0] = 3
    elif boundary == "forbidden":
        env._forbidden_step[0] = True
    env._accumulate_launch_rewards(env.dt, velocity_for_ratio(env, 0.5))
    for name, value in [
        ("launch_linear_score", 0.5),
        ("launch_quadratic_score", 0.25),
        ("launch_velocity", 0.5 if form == "linear" else 0.25),
        ("launch_delay", -1.0),
    ]:
        assert env._integrals[name].tolist() == pytest.approx([0.0, value * env.dt])


@pytest.mark.parametrize("form", ["linear", "quadratic"])
@pytest.mark.parametrize("substeps", [1, 4, 8])
def test_physics_integrals_dt_and_pure_readers(launch_env, form, substeps):
    env = launch_env
    prepare_launch(env, form)
    env.cfg.control.decimation = substeps
    # Exercise the actual physics-substep state update with varying velocity;
    # squaring a control-average ratio would give a different diagnostic.
    ratios = [(i + 1) / (substeps + 1) for i in range(substeps)]
    for ratio in ratios:
        env.root_states[:, 7:10] = velocity_for_ratio(env, ratio)
        env._update_jump_state()
    linear = sum(ratios) / substeps
    quadratic = sum(ratio**2 for ratio in ratios) / substeps
    snapshot = {name: value.clone() for name, value in env._integrals.items()}
    for _ in range(3):
        assert env._reward_jump_launch_velocity().tolist() == pytest.approx(
            [linear if form == "linear" else quadratic] * 2
        )
        assert env._reward_jump_launch_delay().tolist() == pytest.approx([-1.0] * 2)
        for name, value in snapshot.items():
            assert torch.equal(env._integrals[name], value)
    assert env._integrals["launch_linear_score"].tolist() == pytest.approx(
        [linear * env.dt] * 2
    )
    assert env._integrals["launch_quadratic_score"].tolist() == pytest.approx(
        [quadratic * env.dt] * 2
    )
    env._pre_decimation_step()
    assert all(not value.any() for value in env._integrals.values())


@pytest.mark.parametrize("form", ["linear", "quadratic"])
def test_confirmed_flight_prevents_rebound_credit(launch_env, form):
    env = launch_env
    prepare_launch(env, form)
    env.root_states[:, 7:10] = velocity_for_ratio(env, 0.5)
    env._update_jump_state()
    assert env._integrals["launch_linear_score"].gt(0).all()
    env.contact_forces.zero_()
    env._pre_decimation_step()
    env._update_jump_state()
    assert not env.flight_confirmed.any()
    assert all(
        not value.any()
        for name, value in env._integrals.items()
        if name.startswith("launch_")
    )
    env._update_jump_state()
    assert env.flight_confirmed.all()
    env.contact_forces[:, env.feet_indices, 2] = 40
    env._update_jump_state()
    assert env.touchdown.all()
    env._pre_decimation_step()
    # Supported rebound samples cannot reopen the persistent launch gate.
    env._update_jump_state()
    for name in (
        "launch_velocity",
        "launch_delay",
        "launch_linear_score",
        "launch_quadratic_score",
    ):
        assert not env._integrals[name].any()


def test_selector_validation_read_only_and_active_immutability(launch_env):
    env = launch_env
    assert env.launch_score_form == "quadratic"
    for invalid in ("", "Linear", "cubic", None, 1, [], torch.tensor([1, 2])):
        with pytest.raises(ValueError):
            env.set_launch_score_form(invalid)
        assert env.launch_score_form == "quadratic"
    with pytest.raises(AttributeError):
        env.launch_score_form = "linear"
    env.set_launch_score_form("linear")
    env.set_launch_score_form("quadratic")
    prepare_launch(env, "linear")
    env.active[0] = False  # One active world is enough to forbid a global change.
    env.set_launch_score_form("linear")
    with pytest.raises(ValueError, match="active"):
        env.set_launch_score_form("quadratic")
    with pytest.raises(ValueError):
        env.set_launch_score_form("invalid")
    assert env.launch_score_form == "linear"
    env.active.zero_()
    env.set_launch_score_form("quadratic")
    assert env.launch_score_form == "quadratic"


def test_masked_reset_clears_diagnostics_and_preserves_selection(launch_env):
    env = launch_env
    prepare_launch(env, "linear")
    env._accumulate_launch_rewards(env.dt, velocity_for_ratio(env, 0.5))
    snapshot = {name: value.clone() for name, value in env._integrals.items()}
    env._reset_idx(torch.tensor([True, False]))
    assert env.launch_score_form == "linear"
    for name, value in env._integrals.items():
        assert value[0] == 0
        assert value[1] == snapshot[name][1]
    with pytest.raises(ValueError, match="active"):
        env.set_launch_score_form("quadratic")
    env._reset_idx(torch.tensor([False, True]))
    assert env.launch_score_form == "linear"
    assert all(not value.any() for value in env._integrals.values())
    env.set_launch_score_form("quadratic")
