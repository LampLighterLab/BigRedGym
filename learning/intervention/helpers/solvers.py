"""Fixed-budget GPU Adam consuming explicitly supplied forward gradients."""

from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple


@dataclass(frozen=True)
class AdamConfig:
    updates: int = 2
    learning_rate: float = 0.03

    def __post_init__(self):
        if self.updates < 1 or not isinstance(self.updates, int):
            raise ValueError("Adam requires a positive integer update budget")
        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Adam learning rate must be finite and positive")


class SolveResult(NamedTuple):
    action: object  # [B,A]
    finite: object  # [B], not a constraint-satisfaction flag
    loss: object  # [B]
    values: object  # Final objective diagnostics; valid only where finite is true.


class AdamSolver:
    problem_type = "unconstrained_supplied_gradient"

    def __init__(self, config: AdamConfig):
        import jax
        import jax.numpy as jnp
        import optax

        self.jax, self.jnp, self.optax = jax, jnp, optax
        self.config = config
        self.optimizer = optax.adam(config.learning_rate)

    def compile(self, objective):
        """Return a batched solve; each world owns moments and a failure flag."""
        jax, jnp, optax = self.jax, self.jnp, self.optax

        def solve_one(context, nominal):
            state = self.optimizer.init(nominal)

            def update(_, carry):
                action, state, finite = carry
                loss, gradient = objective.value_and_grad(context, nominal, action)
                valid = jnp.isfinite(loss) & jnp.all(jnp.isfinite(gradient))
                updates, next_state = self.optimizer.update(
                    jnp.where(valid, gradient, 0), state, action
                )
                proposal = optax.apply_updates(action, updates)
                valid = valid & jnp.all(jnp.isfinite(proposal))
                finite = finite & valid
                action = jnp.where(finite, proposal, nominal)
                return action, next_state, finite

            action, _, finite = jax.lax.fori_loop(
                0,
                self.config.updates,
                update,
                (nominal, state, jnp.all(jnp.isfinite(nominal))),
            )
            values = objective.evaluate(context, nominal, action)
            loss = values.loss
            finite = finite & jnp.isfinite(loss)
            # Nominal is a declared numerical fallback, never a safety guarantee.
            return SolveResult(jnp.where(finite, action, nominal), finite, loss, values)

        return jax.jit(jax.vmap(solve_one))
