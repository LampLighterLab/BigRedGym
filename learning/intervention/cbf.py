"""Experimental return-set soft-penalty controller, not a safety guarantee."""

import torch

from learning.intervention.dynamics.interface import DifferentiableModel
from learning.intervention.helpers.jax_artifacts import (
    JaxPolicy,
    JaxQ,
    to_jax,
    to_torch,
)
from learning.intervention.helpers.objectives import SoftPenaltyObjective
from learning.intervention.helpers.solvers import AdamConfig, AdamSolver
from learning.intervention.interface import Controller, ControllerOutput


class CBFController(Controller):
    def __init__(self, penalty, adam=AdamConfig()):
        super().__init__()
        self.penalty, self.adam = penalty, adam

    def build(self, config, resources):
        import jax
        import jax.numpy as jnp

        if not isinstance(resources.prediction_model, DifferentiableModel):
            raise ValueError("CBF requires a differentiable prediction model")
        if resources.q is None:
            raise ValueError("CBF requires a compatible differentiable Q artifact")
        capabilities = resources.prediction_model.spec.capabilities
        if (
            capabilities.framework != "jax"
            or "forward" not in capabilities.derivative_modes
        ):
            raise ValueError("CBF requires a JAX model with forward derivatives")
        if not jax.config.x64_enabled:
            raise ValueError("CBF requires JAX_ENABLE_X64=true before build")
        self.model = resources.prediction_model
        self.policy_jax = JaxPolicy(resources.policy, dtype=jnp.float64)
        self.q_jax = JaxQ(resources.q, dtype=jnp.float64)
        self.failure_value = resources.q.manifest["failure_value"]

        def current(context, action):
            # This observation retains actual previous action, not the candidate.
            return self.q_jax.predict(context["current_q_obs"], action)

        def successor(context, action):
            next_state = self.model.predict(context["state"], action)
            next_action = self.policy_jax.action(next_state["policy_obs"])
            value = self.q_jax.predict(next_state["q_obs"], next_action)
            # Artifact failure continuation applies only to failure, not time limits.
            return jnp.where(next_state["terminated"], self.failure_value, value)

        self.objective = SoftPenaltyObjective(self.penalty, current, successor)
        self.solve = AdamSolver(self.adam).compile(self.objective)
        super().build(config, resources)

    @torch.no_grad()
    def action(self, inputs):
        import jax.numpy as jnp

        self._validate_input(inputs, needs_q=True)
        if inputs.prediction_state is None:
            raise ValueError("CBF requires physical/task prediction state")
        nominal = self._nominal(inputs)
        nominal_jax = to_jax(nominal, jnp.float64)
        context = {
            "current_q_obs": to_jax(inputs.q_obs, jnp.float64),
            "state": self.model.prepare(inputs.prediction_state),
        }
        solved = self.solve(context, nominal_jax)
        # Reuse the solver's final model evaluation instead of predicting twice.
        terms = solved.values
        action = to_torch(solved.action).to(dtype=self.config.dtype)
        finite = to_torch(solved.finite) & torch.isfinite(nominal).all(dim=-1)
        return ControllerOutput(
            action,
            {
                "finite": finite,
                "fallback": ~finite,
                "action_change": torch.linalg.vector_norm(action - nominal, dim=-1),
                "loss": to_torch(solved.loss),
                "current_margin": torch.where(
                    finite, to_torch(terms.conditions.current_margin), torch.nan
                ),
                "forward_margin": torch.where(
                    finite, to_torch(terms.conditions.forward_residual), torch.nan
                ),
            },
        )

    def close(self):
        self.solve = None
        self.objective = None
        self.policy_jax = None
        self.q_jax = None
        self.model = None
        super().close()
