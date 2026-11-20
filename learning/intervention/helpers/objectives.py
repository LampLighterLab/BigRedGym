"""Return conditions independent of the model and optimization algorithm."""

from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple


@dataclass(frozen=True)
class PenaltyConfig:
    threshold: float
    beta: float
    tau: float
    weight_current: float
    weight_forward: float

    def __post_init__(self):
        if not all(
            isfinite(x)
            for x in (
                self.threshold,
                self.beta,
                self.tau,
                self.weight_current,
                self.weight_forward,
            )
        ):
            raise ValueError("penalty parameters must be finite")
        if not 0 < self.beta <= 1:
            raise ValueError("barrier beta must be in (0,1], separate from Q discount")
        if min(self.tau, self.weight_current, self.weight_forward) <= 0:
            raise ValueError("penalty weights and temperature must be positive")


class ConditionValues(NamedTuple):
    current_margin: object
    successor_margin: object
    forward_residual: object


class ObjectiveValues(NamedTuple):
    loss: object
    distance: object
    conditions: ConditionValues


def return_conditions(current_q, successor_q, config: PenaltyConfig) -> ConditionValues:
    current = current_q - config.threshold
    successor = successor_q - config.threshold
    return ConditionValues(current, successor, successor - (1 - config.beta) * current)


class SoftPenaltyObjective:
    """Single-world JAX objective; callers vmap independent worlds, never average."""

    def __init__(self, config: PenaltyConfig, current_q, successor_q):
        # Optional JAX dependencies must not be imported by plain/Q controllers.
        import jax
        import jax.numpy as jnp

        self.config = config
        self.jax = jax
        self.jnp = jnp
        self.current_q = current_q
        self.successor_q = successor_q

    def evaluate(self, context, nominal, action) -> ObjectiveValues:
        c = return_conditions(
            self.current_q(context, action),
            self.successor_q(context, action),
            self.config,
        )
        p = self.config
        distance = 0.5 * self.jnp.sum((action - nominal) ** 2)
        loss = distance + p.weight_current * p.tau * self.jax.nn.softplus(
            -c.current_margin / p.tau
        )
        loss += (
            p.weight_forward * p.tau * self.jax.nn.softplus(-c.forward_residual / p.tau)
        )
        return ObjectiveValues(loss, distance, c)

    def value_and_grad(self, context, nominal, action):
        # MJX supports this forward path even when its reverse-mode path fails.
        loss, tangent = self.jax.linearize(
            lambda a: self.evaluate(context, nominal, a).loss, action
        )
        gradient = self.jax.vmap(tangent)(
            self.jnp.eye(action.shape[0], dtype=action.dtype)
        )
        return loss, gradient
