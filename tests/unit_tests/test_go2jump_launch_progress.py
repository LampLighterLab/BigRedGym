"""Best-launch progress math and lifecycle, not learned-policy evidence."""

import pytest
import torch

from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.envs.go2.go2jump_config import Go2JumpCfg, Go2JumpRunnerCfg
from gym.utils.task_registry import task_registry


FORMS = ("linear", "quadratic", "concave")
MODES = ("contact", "velocity", "contact_and_velocity")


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


def prepare(env, form="concave", mode="contact", accounting="best_progress"):
    env.set_launch_score_form(form)
    env.set_launch_exit_mode(mode)
    env.set_launch_reward_accounting(accounting)
    env.ready.fill_(True)
    env.trigger(torch.ones(2, dtype=torch.bool), torch.full((2, 1), 0.55))
    env.root_states[:, 2] = env.goal_height[:, 0] - 0.2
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
    velocity[:, 2] = required * torch.as_tensor(ratio)
    return velocity


def score(q, form):
    q = min(max(q, 0.0), 1.0)
    return {"linear": q, "quadratic": q * q, "concave": 2 * q - q * q}[form]


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("ratio", [-2.0, 0.0, 0.25, 0.5, 1.0, 2.0])
def test_analytic_clipped_score_is_discrete_unit_credit(launch_env, form, ratio):
    env = launch_env
    prepare(env, form)
    env._accumulate_launch_rewards(env.cfg.sim_dt, velocity_for_ratio(env, ratio))
    expected = score(ratio, form)
    assert env._integrals["launch_velocity"].tolist() == pytest.approx([expected] * 2)
    assert (env._reward_jump_launch_velocity() * env.dt).tolist() == pytest.approx(
        [expected] * 2
    )
    assert env._reward_jump_launch_delay().tolist() == pytest.approx([-0.25] * 2)


@pytest.mark.parametrize("rise", [0.0, -0.1, 1e-5])
def test_finite_height_guard_retains_positive_rise_requirement(launch_env, rise):
    env = launch_env
    prepare(env)
    env.root_states[:, 2] = env.goal_height[:, 0] - rise
    velocity = torch.zeros(2, 3)
    velocity[:, 2] = 0.5 * (2.0 * env.LAUNCH_GRAVITY * 0.001) ** 0.5
    env._accumulate_launch_rewards(env.cfg.sim_dt, velocity)
    assert torch.isfinite(env._reward_jump_launch_velocity()).all()
    assert env._integrals["launch_velocity"].tolist() == pytest.approx(
        [0.75 if rise > 0 else 0.0] * 2
    )
    assert env._launch_best.tolist() == pytest.approx([0.5 if rise > 0 else 0.0] * 2)
    assert env._integrals["launch_delay"].tolist() == pytest.approx(
        [-env.cfg.sim_dt] * 2
    )


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("mode", MODES)
def test_repeated_equal_lower_pulses_and_rebounds_cannot_farm(launch_env, form, mode):
    env = launch_env
    prepare(env, form, mode)
    total = torch.zeros(2)
    previous_best = 0.0
    for ratio in (0.25, 0.25, -0.3, 0.1, 0.5, 0.0, 0.5, 0.4, 1.5, 0.5, 2.0):
        env._pre_decimation_step()
        env._accumulate_launch_rewards(env.cfg.sim_dt, velocity_for_ratio(env, ratio))
        best = max(previous_best, min(max(ratio, 0), 1))
        increment = score(best, form) - score(previous_best, form)
        payment = env._reward_jump_launch_velocity() * env.dt
        assert payment.tolist() == pytest.approx([increment] * 2, abs=1e-7)
        total += payment
        previous_best = best
    assert total.tolist() == pytest.approx([1.0] * 2)
    assert env._launch_best.tolist() == [1.0, 1.0]


@pytest.mark.parametrize("control_dt", [0.01, 0.02, 0.04])
@pytest.mark.parametrize("substeps", [1, 4, 8])
def test_physics_and_control_dt_do_not_scale_progress(launch_env, control_dt, substeps):
    env = launch_env
    prepare(env)
    env.dt = control_dt
    env.cfg.control.decimation = substeps
    for _ in range(substeps):
        env.root_states[:, 7:10] = velocity_for_ratio(env, 0.5)
        env._update_jump_state()
    assert env._integrals["launch_velocity"].tolist() == pytest.approx([0.75] * 2)
    assert env._integrals["launch_concave_score"].tolist() == pytest.approx(
        [0.75 * control_dt] * 2
    )
    snapshot = {name: value.clone() for name, value in env._integrals.items()}
    for _ in range(3):
        assert (env._reward_jump_launch_velocity() * env.dt).tolist() == pytest.approx(
            [0.75] * 2
        )
        assert env._reward_jump_launch_delay().tolist() == pytest.approx([-1.0] * 2)
        assert all(torch.equal(env._integrals[k], v) for k, v in snapshot.items())
    env._pre_decimation_step()
    env._update_jump_state()
    assert not env._reward_jump_launch_velocity().any()
    assert env._launch_best.tolist() == pytest.approx([0.5] * 2)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "boundary",
    [
        "inactive",
        "forbidden",
        "landed",
        "failure",
        "deadline",
        "gap",
        "flight",
        "touchdown",
        "complete",
        "zero_rise",
        "negative_rise",
    ],
)
def test_gates_preserve_history_without_consuming_ineligible_progress(
    launch_env, mode, boundary
):
    env = launch_env
    prepare(env, mode=mode)
    env._accumulate_launch_rewards(env.cfg.sim_dt, velocity_for_ratio(env, 0.25))
    env._pre_decimation_step()
    if boundary == "inactive":
        env.active[0] = False
    elif boundary == "forbidden":
        env._forbidden_step[0] = True
    elif boundary in ("landed", "failure", "deadline"):
        env.outcome[0] = {"landed": 1, "failure": 2, "deadline": 3}[boundary]
    elif boundary == "gap":
        env.contact_forces[0] = 0
    elif boundary == "flight":
        env.flight_confirmed[0] = True
    elif boundary == "touchdown":
        env.touchdown[0] = True
    elif boundary == "complete":
        env.launch_complete[0] = True
    else:
        env.root_states[0, 2] = env.goal_height[0, 0] + (
            0.1 if boundary == "negative_rise" else 0.0
        )
    env._accumulate_launch_rewards(env.cfg.sim_dt, velocity_for_ratio(env, 0.5))
    open_gate = (
        boundary == "complete"
        if mode == "contact"
        else boundary in ("gap", "flight", "touchdown")
    )
    increment = score(0.5, "concave") - score(0.25, "concave")
    assert env._integrals["launch_velocity"].tolist() == pytest.approx(
        [increment * open_gate, increment]
    )
    assert env._launch_best.tolist() == pytest.approx([0.5 if open_gate else 0.25, 0.5])
    assert torch.isfinite(env._reward_jump_launch_velocity()).all()


@pytest.mark.parametrize("mode", MODES)
def test_exit_sample_and_rebound_preserve_existing_no_final_credit(launch_env, mode):
    env = launch_env
    prepare(env, mode=mode)
    env.root_states[:, 7:10] = velocity_for_ratio(env, 0.5)
    env._update_jump_state()
    history = env._launch_best.clone()
    env._pre_decimation_step()
    env.flight_confirmed.fill_(True)
    env.contact_forces.zero_()
    env.root_states[:, 7:10] = velocity_for_ratio(env, 1.1)
    env._update_jump_state()
    assert env.launch_complete.all()
    assert not env._reward_jump_launch_velocity().any()
    assert torch.equal(env._launch_best, history)
    env.contact_forces[:, env.feet_indices, 2] = 40
    env.root_states[:, 7:10] = velocity_for_ratio(env, 0.8)
    env._update_jump_state()
    assert not env._reward_jump_launch_velocity().any()
    assert torch.equal(env._launch_best, history)


def test_constructor_selector_validation_partial_reset_and_no_rearm(launch_env):
    env = launch_env
    assert env.launch_reward_accounting == "integrated"
    assert env.launch_score_form == "quadratic"
    assert env._launch_best.shape == (2,)
    assert not env._launch_best.any()
    assert not env.active.any()
    for invalid in (None, 1, [], torch.tensor([1, 2]), "", "Integrated", "best"):
        with pytest.raises(ValueError):
            env.set_launch_reward_accounting(invalid)
    with pytest.raises(AttributeError):
        env.launch_reward_accounting = "best_progress"
    prepare(env)
    env._accumulate_launch_rewards(env.cfg.sim_dt, velocity_for_ratio(env, [0.25, 0.5]))
    history = env._launch_best.clone()
    integrals = {name: value.clone() for name, value in env._integrals.items()}
    env.set_launch_reward_accounting("best_progress")
    with pytest.raises(ValueError, match="active"):
        env.set_launch_reward_accounting("integrated")
    assert torch.equal(env._launch_best, history)
    assert all(torch.equal(env._integrals[k], v) for k, v in integrals.items())
    env._reset_idx(torch.tensor([True, False]))
    assert env.launch_reward_accounting == "best_progress"
    assert env._launch_best.tolist() == pytest.approx([0.0, 0.5])
    assert env._integrals["launch_velocity"].tolist() == pytest.approx([0.0, 0.75])
    with pytest.raises(ValueError, match="active"):
        env.set_launch_reward_accounting("integrated")
    env.ready[0] = True
    assert env.trigger(
        torch.tensor([True, True]), torch.full((2, 1), 0.55)
    ).tolist() == [True, False]
    env.root_states[:, 2] = env.goal_height[:, 0] - 0.2
    env.contact_forces[:, env.feet_indices[0], 2] = 40
    env._pre_decimation_step()
    env._accumulate_launch_rewards(env.cfg.sim_dt, velocity_for_ratio(env, 0.5))
    assert env._integrals["launch_velocity"].tolist() == pytest.approx([0.75, 0.0])
    # Finishing an event and changing selectors must not erase its history.
    env.active.zero_()
    env.set_launch_reward_accounting("integrated")
    env.set_launch_reward_accounting("best_progress")
    assert env._launch_best.tolist() == pytest.approx([0.5, 0.5])
    env._reset_idx(torch.ones(2, dtype=torch.bool))
    assert env.launch_reward_accounting == "best_progress"
    assert not env._launch_best.any()


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("mode", MODES)
def test_raw_diagnostics_delay_and_default_integration_remain_bitwise_unchanged(
    launch_env, form, mode
):
    env = launch_env
    prepare(env, form, mode, accounting="integrated")
    snapshots = []
    for accounting in ("integrated", "best_progress"):
        env.active.zero_()
        env.set_launch_reward_accounting(accounting)
        env.active.fill_(True)
        env._pre_decimation_step()
        expected = torch.zeros(2)
        for ratio, dt in ((0.2, 0.003), (0.7, 0.005), (0.1, 0.002), (1.3, 0.004)):
            velocity = velocity_for_ratio(env, ratio)
            rise = env.goal_height[:, 0] - env.root_states[:, 2]
            required = torch.sqrt(2.0 * env.LAUNCH_GRAVITY * rise.clamp(min=0.001))
            q = (velocity[:, 2] / required).clamp(0, 1)
            selected = {
                "linear": q,
                "quadratic": q.square(),
                "concave": 2.0 * q - q.square(),
            }[form]
            expected.add_(env.active * (rise > 0) * selected * dt)
            env._accumulate_launch_rewards(dt, velocity)
        if accounting == "integrated":
            assert torch.equal(env._integrals["launch_velocity"], expected)
        snapshots.append(
            {name: value.clone() for name, value in env._integrals.items()}
        )
    for name in (
        "launch_linear_score",
        "launch_quadratic_score",
        "launch_concave_score",
        "launch_delay",
    ):
        assert torch.equal(snapshots[0][name], snapshots[1][name])
    assert env._integrals["launch_delay"].tolist() == pytest.approx([-0.014] * 2)
