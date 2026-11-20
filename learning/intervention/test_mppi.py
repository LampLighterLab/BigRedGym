"""MPPI wrapper contract against the released library, with an analytic rollout."""

from types import SimpleNamespace
from dataclasses import replace

import pytest
import torch

from learning.intervention.dynamics.interface import PredictionBatch, RolloutModel
from learning.intervention.interface import ControllerConfig, ControllerInput, Resources
from learning.intervention.mppi import MPPIConfig, MPPIController
from learning.intervention.test_contracts import fixture_specs


class Rollout(RolloutModel):
    def __init__(self, count):
        self.count = count
        _, _, spec = fixture_specs()
        self.spec = replace(
            spec,
            capabilities=replace(spec.capabilities, framework="torch", device="cpu"),
        )

    def begin(self, state, count):
        assert count == self.count
        self.state = state.expand(count, -1).clone()

    def step(self, actions):
        self.state[:, :1] += actions
        return PredictionBatch(
            self.state.clone(),
            self.state.clone(),
            torch.zeros(self.count, dtype=torch.bool),
            torch.zeros(self.count, dtype=torch.bool),
        )

    def close(self):
        pass


def test_mppi_repeatability_warmup_and_batch_rejection():
    pytest.importorskip("pytorch_mppi")
    obs, _, spec = fixture_specs()
    policy = SimpleNamespace(
        observation_spec=obs,
        action_spec=spec.action_spec,
        action=lambda x: -0.1 * x[:, :1],
        sampling_scale=torch.tensor([0.1]),
    )
    q = SimpleNamespace(
        observation_spec=obs,
        action_spec=spec.action_spec,
        predict=lambda obs, action: -(obs[:, 0] + action[:, 0]).square(),
        manifest={"gamma": 0.9, "failure_value": -10.0},
    )
    config = MPPIConfig(samples=8, horizon=2, policy_sequences=2)
    resources = Resources(policy, q, Rollout(8))
    a, b = MPPIController(Rollout(2), config), MPPIController(Rollout(2), config)
    with pytest.raises(ValueError, match="B=1"):
        a.build(ControllerConfig((0, 1), "cpu"), resources)
    a.build(ControllerConfig((0,), "cpu"), resources)
    b.build(ControllerConfig((0,), "cpu"), Resources(policy, q, Rollout(8)))
    inputs = ControllerInput(torch.ones(1, 3), torch.ones(1, 3), torch.ones(1, 3))
    a.warmup(inputs)
    rng = torch.get_rng_state()
    for _ in range(2):
        left, right = a.action(inputs), b.action(inputs)
        torch.testing.assert_close(left.action, right.action)
        assert left.diagnostics["finite"].all()
        assert left.diagnostics["weights"].shape == (1, 8)
        assert left.diagnostics["ess"].shape == (1,)
    assert torch.equal(rng, torch.get_rng_state())
    a.reset([0])
    b.reset([0])
    torch.testing.assert_close(a.action(inputs).action, b.action(inputs).action)
    a.close()
    b.close()
