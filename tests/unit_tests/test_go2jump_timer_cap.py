"""The policy timer saturates without modifying event clocks or reference state."""

from types import SimpleNamespace

import pytest
import torch

from gym.envs.go2.go2jump import Go2Jump
from gym.envs.go2.go2jump_config import Go2JumpCfg
from go2_deploy.utility.import_custom_impl import load_custom_impl
from tests.unit_tests.test_go2jump_deployment import controller, enable, tick


@pytest.mark.parametrize("cap", [5.0, 2.0])
@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_simulation_timer_observation_preserves_raw_reference_state(cap, scale):
    env = object.__new__(Go2Jump)
    env.cfg = SimpleNamespace(jump=SimpleNamespace(timer_observation_cap=cap))
    env.scales = {"time_since_trigger": scale}
    # Includes waiting, trigger, ordinary elapsed time, and restored old events.
    raw = torch.tensor([[-1.0], [0.0], [0.5], [cap], [cap + 10.0]])
    env.time_since_trigger = raw.clone()
    expected = raw.clamp(max=cap) / scale
    torch.testing.assert_close(env.get_states(["time_since_trigger"]), expected)
    torch.testing.assert_close(env.time_since_trigger, raw)
    assert Go2JumpCfg.jump.timer_observation_cap == 5.0


def test_legacy_config_defaults_to_five_seconds():
    env = object.__new__(Go2Jump)
    env.cfg = SimpleNamespace(jump=SimpleNamespace())
    env.scales = {}
    env.time_since_trigger = torch.tensor([[12.0]])
    assert env.get_state("time_since_trigger").item() == 5.0
    assert env.time_since_trigger.item() == 12.0


@pytest.mark.parametrize("task", ["go2jump", "go2jump_standing_reference"])
@pytest.mark.parametrize("cap", [5.0, 2.0])
def test_deployment_timer_cap_matches_simulation_without_stopping_clock(task, cap):
    impl = load_custom_impl(task)
    assert impl.TIMER_OBSERVATION_CAP == 5.0
    impl.TIMER_OBSERVATION_CAP = cap
    c = controller(impl)
    observe = impl.get_custom_obs_pieces()["time_since_trigger"]
    assert observe(c, None).item() == -1.0
    enable(c)
    tick(c, 11.0, "trigger")
    origin = c.jump_phase_origin
    for elapsed in (0.0, 0.5, cap, cap + 10.0):
        tick(c, 11.0 + elapsed)
        torch.testing.assert_close(
            observe(c, None), torch.tensor([min(elapsed, cap)])
        )
        assert c.time_since_trigger == elapsed
        assert c.jump_trigger_time == 11.0
        assert c.jump_phase_origin == origin
        impl.validate_runtime(c)
    tick(c, 30.0, "reset")
    assert observe(c, None).item() == -1.0
