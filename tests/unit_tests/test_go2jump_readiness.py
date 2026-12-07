"""Synthetic readiness-payment oracles, not evidence of learned jump quality."""

import math

import pytest
import torch

from gym.envs.go2.go2jump_config import Go2JumpRunnerCfg
from tests.unit_tests.test_go2jump_events import sample


pytest_plugins = (
    "tests.unit_tests.test_go2jump",
    "tests.unit_tests.test_go2jump_events",
)


HISTORY = ("_ready_best", "_ready_completion_paid")
PULSES = ("_ready_progress_pulse", "_ready_completion_pulse")


def pending(env):
    env._reset_idx(torch.ones(env.num_envs, dtype=torch.bool, device=env.device))
    env.set_interactive_mode(True)
    env._pre_decimation_step()


def payments(env):
    """Undo the runner's control-dt compensation, without consuming pulses."""
    return torch.stack(
        (
            env._reward_jump_ready_progress() * env.dt,
            env._reward_jump_ready_completion() * env.dt,
        )
    )


def hold(env, duration, **kwargs):
    """Read once per control boundary, including a final partial control step."""
    substeps = env.cfg.control.decimation
    physics_dt = env.dt / substeps
    count = math.ceil(duration / physics_dt - 1e-9)
    total = torch.zeros(2, env.num_envs, device=env.device)
    for index in range(count):
        if index % substeps == 0:
            env._pre_decimation_step()
        sample(env, height=0.32, support=True, **kwargs)
        if (index + 1) % substeps == 0 or index + 1 == count:
            total += payments(env)
    return total


def test_default_readiness_weights():
    weights = Go2JumpRunnerCfg().critic.reward.weights
    assert weights.jump_ready_progress == 1.0
    assert weights.jump_ready_completion == 5.0


def test_direct_counters_survive_reset_and_count_events_once(event_env):
    env = event_env
    pending(env)
    before = {name: getattr(env, name).clone() for name in env.training_metric_names}
    hold(env, 0.3)
    assert (
        env.metric_ready_progress_units - before["metric_ready_progress_units"]
    ).item() == pytest.approx(1)
    assert (
        env.metric_ready_completions - before["metric_ready_completions"]
    ).item() == 1
    assert env.trigger(torch.tensor([True]), torch.tensor([[0.55]])).item()
    assert not env.trigger(torch.tensor([True]), torch.tensor([[0.55]])).item()
    assert (
        env.metric_accepted_triggers - before["metric_accepted_triggers"]
    ).item() == 1
    env.outcome.fill_(3)
    env._check_terminations_and_timeouts()
    env._check_terminations_and_timeouts()
    assert (
        env.metric_finished_episodes - before["metric_finished_episodes"]
    ).item() == 1
    assert env.metric_readiness_deadlines == before["metric_readiness_deadlines"]
    pending(env)
    assert (
        env.metric_ready_completions - before["metric_ready_completions"]
    ).item() == 1
    env.outcome.fill_(3)
    env._check_terminations_and_timeouts()
    assert (
        env.metric_finished_episodes - before["metric_finished_episodes"]
    ).item() == 2
    assert (
        env.metric_readiness_deadlines - before["metric_readiness_deadlines"]
    ).item() == 1


def test_constructor_warmup_leaves_readiness_payments_unconsumed(jump_env):
    env, _ = jump_env
    for name in (*HISTORY, *PULSES):
        assert not getattr(env, name).any(), name
    assert not payments(env).any()


def test_constructing_readiness_update_has_no_tensor_side_effects(event_env):
    env = event_env
    pending(env)
    env._settle_elapsed.fill_(env.cfg.jump.settle_time)
    env.ready.fill_(True)
    before = {
        name: value.clone()
        for name, value in vars(env).items()
        if isinstance(value, torch.Tensor)
    }
    env._constructing = True
    try:
        env._update_readiness_reward(
            torch.ones_like(env.ready), torch.ones_like(env.ready)
        )
    finally:
        env._constructing = False
    for name, value in before.items():
        torch.testing.assert_close(getattr(env, name), value)


@pytest.mark.parametrize("interruption", [{"vz": 0.2}, {"support": False}])
def test_interrupted_holds_pay_only_improvements_over_best(event_env, interruption):
    env = event_env
    pending(env)
    total = hold(env, 0.1)
    assert total[0].item() == pytest.approx(1 / 3)
    assert total[1].item() == 0
    for duration in (0.1, 0.15):
        env._pre_decimation_step()
        sample(env, height=0.32, **({"support": True} | interruption))
        assert not payments(env).any()
        assert env._settle_elapsed.item() == 0
        increment = hold(env, duration)
        if duration == 0.1:
            assert increment[0].item() == pytest.approx(0, abs=1e-6)
        else:
            assert increment[0].item() == pytest.approx(1 / 6, abs=1e-6)
        total += increment
    assert total[0].item() == pytest.approx(0.5, abs=1e-6)
    assert total[1].item() == 0
    assert env._ready_best.item() == pytest.approx(0.5, abs=1e-6)


def test_one_stable_sample_pays_progress_but_instantaneous_instability_does_not(
    event_env,
):
    env = event_env
    pending(env)
    sample(env, height=0.32, support=True, vz=0.2)
    assert not payments(env).any()
    sample(env, height=0.32, support=True)
    assert payments(env)[0].item() == pytest.approx(
        (env.dt / env.cfg.control.decimation) / 0.3
    )
    assert payments(env)[1].item() == 0
    assert not env.ready.item()


def test_completion_is_once_per_reset_even_after_losing_and_regaining_readiness(
    event_env,
):
    env = event_env
    pending(env)
    total = hold(env, 0.3)
    torch.testing.assert_close(total[:, 0], torch.tensor([1.0, 1.0]))
    assert env.ready.item()
    assert env._ready_completion_paid.item()
    assert env._ready_best.item() == pytest.approx(1.0)
    for _ in range(3):
        env._pre_decimation_step()
        sample(env, height=0.32, support=False)
        assert not env.ready.item()
        assert not payments(env).any()
        assert not hold(env, 0.4).any()
        assert env.ready.item()
        assert env._ready_best.item() == pytest.approx(1.0)
    pending(env)
    torch.testing.assert_close(hold(env, 0.3)[:, 0], torch.tensor([1.0, 1.0]))


def test_readers_are_pure_and_pulses_clear_only_at_control_boundary(event_env):
    env = event_env
    pending(env)
    sample(env, height=0.32, support=True)
    first = payments(env).clone()
    before = {
        name: value.clone()
        for name, value in vars(env).items()
        if isinstance(value, torch.Tensor)
    }
    for _ in range(3):
        torch.testing.assert_close(payments(env), first)
    for name, value in before.items():
        torch.testing.assert_close(getattr(env, name), value)
    sample(env, height=0.32, support=True)
    torch.testing.assert_close(payments(env), 2 * first)
    best = env._ready_best.clone()
    env._pre_decimation_step()
    assert not payments(env).any()
    torch.testing.assert_close(env._ready_best, best)


@pytest.mark.parametrize("completed", [False, True])
def test_interactive_toggle_does_not_rearm_reward_history(event_env, completed):
    env = event_env
    pending(env)
    hold(env, 0.3 if completed else 0.1)
    before = {name: getattr(env, name).clone() for name in (*HISTORY, *PULSES)}
    env.set_interactive_mode(False)
    env.set_interactive_mode(True)
    for name, value in before.items():
        torch.testing.assert_close(getattr(env, name), value)
    assert not hold(env, 0.3 if completed else 0.1).any()


@pytest.mark.parametrize("automatic", [False, True])
def test_first_ready_payment_survives_trigger_acceptance_in_same_substep(
    event_env, automatic
):
    env = event_env
    pending(env)
    before = hold(env, 0.3 - env.dt / env.cfg.control.decimation)
    env._pre_decimation_step()
    if automatic:
        env.set_interactive_mode(False)
        env._auto_wait.zero_()
    sample(env, height=0.32, support=True)
    if not automatic:
        assert env.trigger(torch.tensor([True]), torch.tensor([[0.55]])).item()
    assert env.active.item()
    assert not env.ready.item()
    final = payments(env).clone()
    assert final[0].item() > 0
    assert final[1].item() == 1
    torch.testing.assert_close((before + final)[:, 0], torch.tensor([1.0, 1.0]))
    sample(env, height=0.32, support=True)
    torch.testing.assert_close(payments(env), final)
    env._pre_decimation_step()
    sample(env, height=0.32, support=True)
    assert not payments(env).any()


@pytest.mark.parametrize(
    "boundary", ["active", "flight", "landing", "failure", "deadline", "forbidden"]
)
def test_readiness_rewards_do_not_leak_into_other_event_phases(event_env, boundary):
    env = event_env
    pending(env)
    if boundary in ("active", "flight", "landing"):
        env.ready.fill_(True)
        assert env.trigger(torch.tensor([True]), torch.tensor([[0.55]])).item()
        if boundary == "flight":
            env.flight_confirmed.fill_(True)
        elif boundary == "landing":
            env.touchdown.fill_(True)
            env.outcome.fill_(1)
    elif boundary == "failure":
        env.outcome.fill_(2)
    elif boundary == "deadline":
        env.outcome.fill_(3)
    else:
        env._forbidden_step.fill_(True)
    for _ in range(65):
        sample(env, height=0.32, support=True)
    assert not payments(env).any()
    assert not env._ready_best.any()
    assert not env._ready_completion_paid.any()


def test_partial_reset_with_shared_done_mask_preserves_other_world_history(jump_env):
    env, _ = jump_env
    pending(env)
    for _ in range(60):
        sample(env, height=0.32, support=True, vz=torch.tensor([0.0, 0.2]))
    for _ in range(20):
        sample(env, height=0.32, support=True)
    assert env._ready_completion_paid.tolist() == [True, False]
    torch.testing.assert_close(env._ready_best, torch.tensor([1.0, 1 / 3]))
    before = {name: getattr(env, name).clone() for name in (*HISTORY, *PULSES)}
    env.to_be_reset[:] = torch.tensor([True, False])
    env._reset_idx(env.to_be_reset)
    for name, value in before.items():
        assert not getattr(env, name)[0].item(), name
        torch.testing.assert_close(getattr(env, name)[1], value[1])
    assert env.active.tolist() == [False, False]


@pytest.mark.parametrize("substeps", [1, 4, 8])
def test_physical_hold_return_is_decimation_independent_and_bounded(
    event_env, substeps
):
    env = event_env
    pending(env)
    env.cfg.control.decimation = substeps
    # _update_jump_state derives its physics dt from env.dt / decimation.
    env.cfg.sim_dt = env.dt / substeps
    total = hold(env, 0.3)
    torch.testing.assert_close(total[:, 0], torch.tensor([1.0, 1.0]))
    total += hold(env, 0.4)
    assert (total[0] + 5 * total[1]).item() == pytest.approx(6.0)
    assert env._ready_best.item() == pytest.approx(1.0)
