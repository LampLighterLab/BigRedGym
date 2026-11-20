"""Closed-set algebra, penalty signs, and complete forward-gradient checks."""

import pytest
import torch

from learning.intervention.helpers.objectives import (
    PenaltyConfig,
    SoftPenaltyObjective,
    return_conditions,
)


def test_closed_set_and_two_distinct_conditions():
    config = PenaltyConfig(-5.0, 0.2, 0.1, 10.0, 10.0)
    c = return_conditions(
        torch.tensor([-5.0, -4.0, -9.0]), torch.tensor([-5.0, -4.2, -7.0]), config
    )
    torch.testing.assert_close(c.current_margin, torch.tensor([0.0, 1.0, -4.0]))
    torch.testing.assert_close(
        c.forward_residual, torch.tensor([0.0, 0.0, 1.2]), atol=1e-6, rtol=0
    )
    assert c.current_margin[-1] < 0 and c.forward_residual[-1] > 0
    with pytest.raises(ValueError, match="beta"):
        PenaltyConfig(0, 0, 0.1, 1, 1)


def test_forward_derivative_matches_finite_difference_and_penalty_sign():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    config = PenaltyConfig(0.0, 0.9, 0.1, 10.0, 10.0)
    objective = SoftPenaltyObjective(
        config,
        lambda context, action: context + action[0],
        lambda context, action: context + 2 * action[0],
    )
    nominal = jnp.zeros(2)
    action = jnp.array([0.02, -0.03])
    value, gradient = objective.value_and_grad(jnp.array(-0.5), nominal, action)
    eps = 0.001
    fd = jnp.stack(
        [
            (
                objective.evaluate(-0.5, nominal, action + eps * e).loss
                - objective.evaluate(-0.5, nominal, action - eps * e).loss
            )
            / (2 * eps)
            for e in jnp.eye(2)
        ]
    )
    assert bool(jnp.allclose(gradient, fd, rtol=2e-3, atol=2e-3))
    assert float(gradient[0]) < 0
    assert float(
        objective.evaluate(-0.5, nominal, action - 0.001 * gradient).loss
    ) < float(value)
    # Stable softplus must not overflow on large negative margins.
    extreme = jax.jit(objective.evaluate)(jnp.array(-1e5), nominal, action)
    assert bool(jnp.isfinite(extreme.loss))
