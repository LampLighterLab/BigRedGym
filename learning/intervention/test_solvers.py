"""Adam numerical failure isolation and independent-world update semantics."""

import pytest

from learning.intervention.helpers.objectives import ObjectiveValues
from learning.intervention.helpers.solvers import AdamConfig, AdamSolver


def test_adam_matches_explicit_updates_and_isolates_failures():
    jnp = pytest.importorskip("jax.numpy")
    optax = pytest.importorskip("optax")

    class Quadratic:
        def evaluate(self, target, nominal, action):
            return ObjectiveValues(jnp.sum((action - target) ** 2), 0, None)

        def value_and_grad(self, target, nominal, action):
            return self.evaluate(target, nominal, action).loss, 2 * (action - target)

    solve = AdamSolver(AdamConfig(4, 0.03)).compile(Quadratic())
    nominal = jnp.zeros((3, 2))
    targets = jnp.array([[1.0, -2.0], [-3.0, 4.0], [jnp.nan, 1.0]])
    result = solve(targets, nominal)
    assert result.finite.tolist() == [True, True, False]
    assert result.action[2].tolist() == [0, 0]
    optimizer = optax.adam(0.03)
    for i in range(2):
        action = nominal[i]
        state = optimizer.init(action)
        for _ in range(4):
            updates, state = optimizer.update(2 * (action - targets[i]), state, action)
            action = optax.apply_updates(action, updates)
        assert bool(jnp.allclose(result.action[i], action, atol=1e-6))
        single = solve(targets[i : i + 1], nominal[i : i + 1])
        assert bool(jnp.allclose(single.action[0], result.action[i], atol=1e-6))
    repeated = solve(targets, nominal)
    assert bool(jnp.array_equal(repeated.action, result.action))


@pytest.mark.warp
def test_adam_and_objective_execute_on_gpu():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    pytest.importorskip("optax")
    from learning.intervention.helpers.objectives import (
        PenaltyConfig,
        SoftPenaltyObjective,
    )

    gpu = jax.devices("gpu")[0]
    objective = SoftPenaltyObjective(
        PenaltyConfig(0, 0.9, 0.1, 10, 10),
        lambda s, a: s + a[0],
        lambda s, a: s + 2 * a[0],
    )
    solve = AdamSolver(AdamConfig()).compile(objective)
    result = solve(
        jax.device_put(jnp.array([-0.5, 0.2]), gpu),
        jax.device_put(jnp.zeros((2, 2)), gpu),
    )
    result.action.block_until_ready()
    assert result.action.devices() == {gpu}
    assert result.finite.tolist() == [True, True]
