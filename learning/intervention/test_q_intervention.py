"""Analytic selection oracles and stable per-world sampling streams."""

from dataclasses import replace

import pytest
import torch

from learning.intervention.helpers.candidates import GaussianCandidates
from learning.intervention.interface import ControllerConfig, ControllerInput, Resources
from learning.intervention.plain import PlainController
from learning.intervention.q_intervention import (
    QInterventionController,
    QSelectionConfig,
    select_candidates,
)
from learning.intervention.test_contracts import fixture_specs


class Policy:
    def __init__(self):
        obs, _, model = fixture_specs()
        self.observation_spec = obs
        self.action_spec = model.action_spec

    def action(self, obs):
        return obs[:, :1] * 2


class Critic:
    def __init__(self):
        obs, _, model = fixture_specs()
        self.observation_spec = replace(
            obs, fields=(replace(obs.fields[0], shape=(1,), ordering=("x",)),)
        )
        self.action_spec = model.action_spec

    def predict(self, obs, actions):
        assert obs.shape[1] == 1
        return -(actions[:, 0] - obs[:, 0]).square()


def controller(ids, method):
    ctl = QInterventionController(QSelectionConfig(method, -0.4, 8, 31, (0.7,)))
    ctl.build(ControllerConfig(ids, "cpu"), Resources(Policy(), Critic()))
    return ctl


@pytest.mark.parametrize(
    "method,expected",
    [("max_Q", 1), ("nearest_feasible", 2), ("sequential_rejection", 0)],
)
def test_selection_distinguishes_three_rules_and_handles_invalid(method, expected):
    actions = torch.tensor([[[2.0], [3.0], [0.0]]]).expand(3, -1, -1)
    scores = torch.tensor([[1.0, 3.0, 2.0], [-3.0, -2.0, -1.0], [float("nan")] * 3])
    distances = actions.square().sum(-1)
    indices, valid, feasible, fallback = select_candidates(
        actions, scores, distances, 1.0, method
    )
    assert indices[:2].tolist() == [expected, 2]
    assert not valid[2].any()
    assert not feasible[1:].any()
    assert fallback[2]
    if method != "max_Q":
        assert fallback[1]


@pytest.mark.parametrize(
    "method", ["max_Q", "nearest_feasible", "sequential_rejection"]
)
def test_batch_permutation_and_single_world_equivalence(method):
    ids = (5, 2, 9)
    inputs = ControllerInput(
        torch.tensor([[0.1, 0, 0], [0.2, 0, 0], [0.3, 0, 0]]),
        torch.tensor([[1.0], [-1.0], [0.0]]),
    )
    batch = controller(ids, method)
    singles = [controller((i,), method) for i in ids]
    permutation = torch.tensor([2, 0, 1])
    permuted = controller((9, 5, 2), method)
    for _ in range(3):
        result = batch.action(inputs)
        expected = torch.cat(
            [
                c.action(
                    ControllerInput(
                        inputs.policy_obs[j : j + 1], inputs.q_obs[j : j + 1]
                    )
                ).action
                for j, c in enumerate(singles)
            ]
        )
        torch.testing.assert_close(result.action, expected, rtol=0, atol=0)
        reordered = permuted.action(
            ControllerInput(inputs.policy_obs[permutation], inputs.q_obs[permutation])
        )
        torch.testing.assert_close(
            reordered.action, result.action[permutation], rtol=0, atol=0
        )
        assert all(v.shape[0] == 3 for v in result.diagnostics.values())


def test_partial_reset_changes_only_selected_sampling_stream():
    def source():
        return GaussianCandidates(
            env_ids=(3, 7, 8), seed=10, scale=torch.ones(2), draws=8, include_mean=False
        )

    a, b = source(), source()
    nominal = torch.zeros(3, 2)
    torch.testing.assert_close(a.sample(nominal), b.sample(nominal))
    a.reset([7])
    x, y = a.sample(nominal), b.sample(nominal)
    torch.testing.assert_close(x[[0, 2]], y[[0, 2]], rtol=0, atol=0)
    assert not torch.equal(x[1], y[1])
    with pytest.raises(ValueError, match="unknown"):
        a.reset([99])


def test_plain_shape_lifecycle_and_all_invalid_failure():
    plain = PlainController()
    inputs = ControllerInput(torch.ones(3, 3))
    with pytest.raises(RuntimeError, match="build"):
        plain.action(inputs)
    plain.build(ControllerConfig((0, 1, 2), "cpu"), Resources(Policy()))
    assert plain.action(inputs).action.shape == (3, 1)
    with pytest.raises(ValueError, match="shape"):
        plain.action(ControllerInput(torch.ones(3, 1, 3)))
    plain.reset([1])
    plain.close()
    with pytest.raises(RuntimeError, match="build"):
        plain.action(inputs)
    q = controller((0, 1, 2), "max_Q")
    result = q.action(ControllerInput(inputs.policy_obs, torch.full((3, 1), torch.nan)))
    assert not result.diagnostics["finite"].any()
    assert torch.isnan(result.action).all()


def test_nominal_inclusion_and_selection_ties():
    mean = torch.ones(1, 1)
    plain_samples = GaussianCandidates(
        env_ids=(1,), seed=5, scale=torch.ones(1), draws=8, include_mean=False
    ).sample(mean)
    with_mean = GaussianCandidates(
        env_ids=(1,), seed=5, scale=torch.ones(1), draws=8, include_mean=True
    ).sample(mean)
    torch.testing.assert_close(with_mean[:, :1], mean[:, None])
    torch.testing.assert_close(with_mean[:, 1:], plain_samples, rtol=0, atol=0)
    for method in ("max_Q", "nearest_feasible", "sequential_rejection"):
        index, *_ = select_candidates(
            with_mean, torch.ones(1, 9), torch.ones(1, 9), 1.0, method
        )
        assert index.item() == 0
