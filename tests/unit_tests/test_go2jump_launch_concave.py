"""Analytic concave launch contracts, not learned-policy quality evidence."""

import math

import pytest
import torch

from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.envs.go2.go2jump_config import Go2JumpCfg, Go2JumpRunnerCfg
from gym.utils.task_registry import task_registry


FORMS = ("quadratic", "linear", "concave")
MODES = ("contact", "contact_and_velocity", "velocity")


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


def prepare(env, form="concave", mode="contact", rise=0.2):
    env.set_launch_score_form(form)
    env.set_launch_exit_mode(mode)
    env.set_landing_qualification("valid_launch")
    env.ready.fill_(True)
    env.trigger(torch.ones(2, dtype=torch.bool), torch.full((2, 1), 0.55))
    env.root_states[:, 2] = env.goal_height[:, 0] - rise
    env.root_states[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    env.root_states[:, 7:13] = 0
    env.contact_forces.zero_()
    env.contact_forces[:, env.feet_indices[0], 2] = 40
    env._pre_decimation_step()


def velocity_for_ratio(env, ratio):
    rise = env.goal_height[:, 0] - env.root_states[:, 2]
    required = torch.sqrt(
        2.0 * env.LAUNCH_GRAVITY * rise.clamp(min=env.LAUNCH_HEIGHT_GUARD)
    )
    velocity = torch.zeros(2, 3)
    velocity[:, 2] = required * ratio
    return velocity


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("ratio", [-2.0, 0.0, 0.25, 0.5, 1.0, 2.0])
def test_analytic_scores_and_optin_selection(launch_env, form, ratio):
    env = launch_env
    prepare(env, form)
    env._accumulate_launch_rewards(env.dt, velocity_for_ratio(env, ratio))
    x = min(max(ratio, 0.0), 1.0)
    scores = {"linear": x, "quadratic": x * x, "concave": 2 * x - x * x}
    for name, score in scores.items():
        assert env._integrals[f"launch_{name}_score"].tolist() == pytest.approx(
            [score * env.dt] * 2
        )
    assert env._reward_jump_launch_velocity().tolist() == pytest.approx(
        [scores[form]] * 2
    )
    assert env._reward_jump_launch_delay().tolist() == pytest.approx([-1.0] * 2)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("rise", [0.0, -0.1, 1e-5])
def test_height_guard_and_no_supported_height_credit(launch_env, mode, rise):
    env = launch_env
    prepare(env, mode=mode, rise=rise)
    velocity = torch.zeros(2, 3)
    velocity[:, 2] = 0.5 * math.sqrt(2.0 * 9.81 * 0.001)
    env._accumulate_launch_rewards(env.dt, velocity)
    expected = 0.75 if rise > 0 else 0.0
    for name in ("launch_velocity", "launch_concave_score"):
        assert torch.isfinite(env._integrals[name]).all()
        assert env._integrals[name].tolist() == pytest.approx([expected * env.dt] * 2)
    assert env._reward_jump_launch_delay().tolist() == pytest.approx([-1.0] * 2)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "boundary",
    [
        "waiting",
        "airgap",
        "flight",
        "touchdown",
        "complete",
        "landed",
        "failure",
        "deadline",
        "forbidden",
    ],
)
def test_same_per_world_gate_as_existing_diagnostics(launch_env, mode, boundary):
    env = launch_env
    prepare(env, mode=mode)
    if boundary == "waiting":
        env.active[0] = False
    elif boundary == "airgap":
        env.contact_forces[0] = 0
        env.contact_forces[0, env.feet_indices, 0] = 100
    elif boundary == "flight":
        env.flight_confirmed[0] = True
    elif boundary == "touchdown":
        env.touchdown[0] = True
    elif boundary == "complete":
        env.launch_complete[0] = True
    elif boundary in ("landed", "failure", "deadline"):
        env.outcome[0] = {"landed": 1, "failure": 2, "deadline": 3}[boundary]
    else:
        env._forbidden_step[0] = True
    env._accumulate_launch_rewards(env.dt, velocity_for_ratio(env, 0.5))
    still_open = (
        boundary == "complete"
        if mode == "contact"
        else boundary in ("airgap", "flight", "touchdown")
    )
    for name, score in (
        ("launch_velocity", 0.75),
        ("launch_concave_score", 0.75),
        ("launch_linear_score", 0.5),
        ("launch_quadratic_score", 0.25),
        ("launch_delay", -1.0),
    ):
        assert env._integrals[name].tolist() == pytest.approx(
            [score * env.dt * still_open, score * env.dt]
        )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("substeps", [1, 4, 8])
def test_physics_dt_pure_readers_and_control_reset(launch_env, mode, substeps):
    env = launch_env
    prepare(env, mode=mode)
    env.cfg.control.decimation = substeps
    ratios = [(i + 1) / (substeps + 1) for i in range(substeps)]
    for ratio in ratios:
        env.root_states[:, 7:10] = velocity_for_ratio(env, ratio)
        env._update_jump_state()
    expected = sum(2 * x - x * x for x in ratios) / substeps
    assert env._integrals["launch_concave_score"].tolist() == pytest.approx(
        [expected * env.dt] * 2
    )
    snapshot = {name: value.clone() for name, value in env._integrals.items()}
    for _ in range(3):
        assert env._reward_jump_launch_velocity().tolist() == pytest.approx(
            [expected] * 2
        )
        assert env._reward_jump_launch_delay().tolist() == pytest.approx([-1.0] * 2)
        assert all(
            torch.equal(env._integrals[name], value) for name, value in snapshot.items()
        )
    env._pre_decimation_step()
    assert all(not value.any() for value in env._integrals.values())


@pytest.mark.parametrize("mode", MODES)
def test_exit_sample_is_not_credited_or_rearmed(launch_env, mode):
    env = launch_env
    prepare(env, mode=mode)
    env.flight_confirmed.fill_(True)
    env.contact_forces.zero_()
    env.root_states[:, 7:10] = velocity_for_ratio(env, 1.0)
    env._update_jump_state()
    assert env.launch_complete.all()
    assert not env._integrals["launch_concave_score"].any()
    env.contact_forces[:, env.feet_indices, 2] = 40
    env.root_states[:, 7:10] = velocity_for_ratio(env, 0.5)
    env._update_jump_state()
    assert not env._integrals["launch_concave_score"].any()
    assert not env._reward_jump_launch_velocity().any()


def test_selector_validation_active_immutability_and_masked_reset(launch_env):
    env = launch_env
    assert env.launch_score_form == "quadratic"
    for invalid in ("", "Concave", "cubic", None, 1, [], torch.tensor([1, 2])):
        with pytest.raises(ValueError):
            env.set_launch_score_form(invalid)
        assert env.launch_score_form == "quadratic"
    with pytest.raises(AttributeError):
        env.launch_score_form = "concave"
    prepare(env, mode="contact_and_velocity")
    env._accumulate_launch_rewards(env.dt, velocity_for_ratio(env, 0.5))
    snapshot = {name: value.clone() for name, value in env._integrals.items()}
    env._reset_idx(torch.tensor([True, False]))
    assert env.launch_score_form == "concave"
    assert env.launch_exit_mode == "contact_and_velocity"
    assert env.landing_qualification == "valid_launch"
    for name, value in env._integrals.items():
        assert value[0] == 0
        assert value[1] == snapshot[name][1]
    env.set_launch_score_form("concave")
    for form in ("quadratic", "linear"):
        with pytest.raises(ValueError, match="active"):
            env.set_launch_score_form(form)
    env._reset_idx(torch.tensor([False, True]))
    assert env.launch_score_form == "concave"
    assert all(not value.any() for value in env._integrals.values())
    env.set_launch_score_form("quadratic")
    env.set_launch_score_form("linear")


@pytest.mark.parametrize("form", ["quadratic", "linear"])
def test_existing_forms_remain_bitwise_unchanged(launch_env, form):
    env = launch_env
    assert env.launch_score_form == "quadratic"
    prepare(env, form)
    expected = torch.zeros(2)
    for ratio, fraction in [(0.2, 0.25), (0.7, 0.5), (1.3, 0.25)]:
        velocity = velocity_for_ratio(env, ratio)
        dt = env.dt * fraction
        rise = env.goal_height[:, 0] - env.root_states[:, 2]
        required = torch.sqrt(2.0 * 9.81 * rise.clamp(min=0.001))
        score = (velocity[:, 2] / required).clamp(0.0, 1.0)
        if form == "quadratic":
            score = score.square()
        expected.add_(env.active * (rise > 0.0) * score * dt)
        env._accumulate_launch_rewards(dt, velocity)
    assert torch.equal(env._integrals["launch_velocity"], expected)
    assert torch.equal(env._integrals[f"launch_{form}_score"], expected)
