"""Single-evaluator MPPI with separate candidate and nominal-proposal worlds."""

from dataclasses import dataclass
from math import isfinite

import torch

from learning.intervention.dynamics.interface import RolloutModel
from learning.intervention.interface import Controller, ControllerOutput


@dataclass(frozen=True)
class MPPIConfig:
    samples: int = 64
    horizon: int = 4
    policy_sequences: int = 4
    noise_std: float = 0.25
    temperature: float = 0.5
    tracking_weight: float = 0.01
    seed: int = 0

    def __post_init__(self):
        if self.horizon < 1 or not 1 <= self.policy_sequences <= self.samples:
            raise ValueError("MPPI requires positive horizon and 1 <= proposals <= K")
        if not all(
            isfinite(x)
            for x in (self.noise_std, self.temperature, self.tracking_weight)
        ):
            raise ValueError("MPPI scales must be finite")
        if min(self.noise_std, self.temperature) <= 0 or self.tracking_weight < 0:
            raise ValueError("invalid MPPI noise/temperature/tracking weight")


class MPPIController(Controller):
    """Cost: discounted nominal tracking plus negative discounted terminal Q.

    This is a declared planning objective, not a reconstruction of artifact reward.
    No action bounds or external clipping are imposed. Torch RNG streams are owned
    by this controller, not shared with the evaluator or policy proposal sampler.
    """

    def __init__(self, proposal_model, options=MPPIConfig()):
        super().__init__()
        self.proposal_model, self.options = proposal_model, options
        self.episode = 0

    def build(self, config, resources):
        from pytorch_mppi import MPPI
        from pytorch_mppi.mppi import SpecificActionSampler

        if len(config.env_ids) != 1:
            raise ValueError("MPPI currently supports B=1 only; use sequential trials")
        if resources.q is None or not isinstance(
            resources.prediction_model, RolloutModel
        ):
            raise ValueError("MPPI requires a Q and a rollout model")
        if not isinstance(self.proposal_model, RolloutModel):
            raise ValueError("MPPI requires separate policy-proposal rollout worlds")
        if self.proposal_model is resources.prediction_model:
            raise ValueError("MPPI proposals must not overwrite candidate worlds")
        candidate_spec = resources.prediction_model.spec
        proposal_spec = self.proposal_model.spec
        if (
            candidate_spec.action_spec,
            candidate_spec.control_interval_s,
            candidate_spec.capabilities,
        ) != (
            proposal_spec.action_spec,
            proposal_spec.control_interval_s,
            proposal_spec.capabilities,
        ):
            raise ValueError("MPPI proposal and candidate model contracts differ")
        super().build(config, resources)
        self.model = resources.prediction_model
        self.generator = torch.Generator(device=self.device).manual_seed(
            self.options.seed
        )
        self.proposal_generator = torch.Generator(device=self.device).manual_seed(
            self.options.seed + 1
        )
        self.gamma = resources.q.manifest["gamma"]
        self.failure_value = resources.q.manifest["failure_value"]
        owner = self

        class SeededMPPI(MPPI):
            # Version-pinned upstream hook: same Gaussian law, private generator.
            def _sample_noise(self, shape):
                z = torch.randn(
                    *shape,
                    self.nu,
                    device=self.d,
                    dtype=self.dtype,
                    generator=owner.generator,
                )
                if self._diagonal_sigma:
                    return z * self._noise_sigma_sqrt_diag + self.noise_mu
                return z @ self._noise_sigma_chol.T + self.noise_mu

        class PolicySampler(SpecificActionSampler):
            def sample_trajectories(self, state, info):
                model = owner.proposal_model
                model.begin(owner.snapshot, owner.options.policy_sequences)
                observation = owner.initial_obs.expand(
                    owner.options.policy_sequences, -1
                )
                actions = []
                for _ in range(owner.options.horizon):
                    nominal = owner.resources.policy.action(observation)
                    action = (
                        nominal
                        + torch.randn(
                            nominal.shape,
                            device=owner.device,
                            generator=owner.proposal_generator,
                        )
                        * owner.resources.policy.sampling_scale
                    )
                    actions.append(action)
                    observation = model.step(action).policy_obs
                return torch.stack(actions, dim=1)

        self.engine = SeededMPPI(
            self._dynamics,
            self._running_cost,
            nx=resources.policy.observation_spec.size,
            noise_sigma=torch.eye(self.action_size, device=self.device)
            * self.options.noise_std**2,
            num_samples=self.options.samples,
            horizon=self.options.horizon,
            device=self.device,
            lambda_=self.options.temperature,
            terminal_state_cost=self._terminal_cost,
            step_dependent_dynamics=True,
            specific_action_sampler=PolicySampler(),
            U_init=torch.zeros(
                self.options.horizon, self.action_size, device=self.device
            ),
            u_init=torch.zeros(self.action_size, device=self.device),
        )
        self.started = False

    def _dynamics(self, state, action, step):
        self.prior = self.resources.policy.action(state)
        self.prediction = self.model.step(action)
        self.new_failure = self.active & self.prediction.terminated
        self.was_active = self.active.clone()
        self.active &= ~self.prediction.terminated
        return self.prediction.policy_obs

    def _running_cost(self, state, action, step):
        tracking = self.options.tracking_weight * (action - self.prior).square().sum(
            dim=-1
        )
        return (
            self.gamma**step * torch.where(self.was_active, tracking, 0)
            - self.gamma ** (step + 1) * self.failure_value * self.new_failure
        )

    def _terminal_cost(self, states, actions):
        nominal = self.resources.policy.action(self.prediction.policy_obs)
        q = self.resources.q.predict(self.prediction.q_obs, nominal)
        return -(self.gamma**self.options.horizon) * torch.where(self.active, q, 0)

    @torch.no_grad()
    def action(self, inputs):
        self._validate_input(inputs, needs_q=True)
        if inputs.prediction_state is None:
            raise ValueError("MPPI requires a prediction snapshot")
        self.snapshot, self.initial_obs = inputs.prediction_state, inputs.policy_obs
        nominal = self._nominal(inputs)
        self.model.begin(self.snapshot, self.options.samples)
        self.active = torch.ones(
            self.options.samples, dtype=torch.bool, device=self.device
        )
        self.engine.u_init = nominal[0]
        if not self.started:
            self.engine.U = nominal[0].expand(self.options.horizon, -1).clone()
            self.started = True
        action = self.engine.command(inputs.policy_obs[0]).reshape(1, -1)
        weights, costs = self.engine.omega, self.engine.cost_total
        finite = (
            torch.isfinite(action).all()
            & torch.isfinite(weights).all()
            & torch.isfinite(costs).all()
        ).reshape(1)
        return ControllerOutput(
            action,
            {
                "finite": finite,
                "fallback": torch.zeros_like(finite),
                "action_change": torch.linalg.vector_norm(action - nominal, dim=-1),
                "ess": (1 / weights.square().sum()).reshape(1),
                "candidate_cost": costs.unsqueeze(0),
                "weights": weights.unsqueeze(0),
            },
        )

    def reset(self, env_ids):
        super().reset(env_ids)
        if env_ids:
            self.episode += 1
            self.generator.manual_seed(self.options.seed + 2 * self.episode)
            self.proposal_generator.manual_seed(
                self.options.seed + 2 * self.episode + 1
            )
            self.started = False
            self.engine.U.zero_()

    def warmup(self, inputs):
        rng = self.generator.get_state()
        proposal_rng = self.proposal_generator.get_state()
        plan, started = self.engine.U.clone(), self.started
        try:
            self.action(inputs)
        finally:
            self.generator.set_state(rng)
            self.proposal_generator.set_state(proposal_rng)
            self.engine.U = plan
            self.started = started

    def close(self):
        self.engine = None
        self.snapshot = None
        super().close()
