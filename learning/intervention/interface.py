"""Public batched controller API, independent of the evaluation environment."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence

import torch

from learning.intervention.helpers.specs import ActionSpec, ObservationSpec


class NominalPolicy(Protocol):
    observation_spec: ObservationSpec
    action_spec: ActionSpec

    def action(self, obs: torch.Tensor) -> torch.Tensor: ...


class ActionValue(Protocol):
    observation_spec: ObservationSpec
    action_spec: ActionSpec

    def predict(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class ControllerConfig:
    env_ids: tuple[int, ...]
    device: str
    dtype: torch.dtype = torch.float32

    def __post_init__(self):
        if not self.env_ids or len(set(self.env_ids)) != len(self.env_ids):
            raise ValueError("controller requires distinct stable environment IDs")
        if any(i < 0 for i in self.env_ids):
            raise ValueError("environment IDs must be nonnegative")


@dataclass(frozen=True)
class Resources:
    policy: NominalPolicy
    q: ActionValue | None = None
    prediction_model: object | None = None


@dataclass(frozen=True)
class ControllerInput:
    policy_obs: torch.Tensor  # [B, O_pi], already constructed, not normalized
    q_obs: torch.Tensor | None = None  # [B, O_q], may differ from policy input
    prediction_state: object | None = None


@dataclass(frozen=True)
class ControllerOutput:
    action: torch.Tensor  # [B, A], directly usable by env.step
    diagnostics: Mapping[str, torch.Tensor]  # Every field has leading B


class Controller(ABC):
    """One instance owns a fixed ordered batch; reset takes stable IDs."""

    def __init__(self):
        self._built = False

    def build(self, config: ControllerConfig, resources: Resources) -> None:
        if self._built:
            raise RuntimeError("close controller before rebuilding")
        self.config = config
        self.resources = resources
        self.device = torch.empty(0, device=config.device).device
        self.batch_size = len(config.env_ids)
        self.action_size = resources.policy.action_spec.size
        if resources.q is not None:
            if resources.policy.action_spec != resources.q.action_spec:
                raise ValueError("policy and Q action semantics differ")
        if resources.prediction_model is not None:
            spec = resources.prediction_model.spec
            if spec.action_spec != resources.policy.action_spec:
                raise ValueError("prediction model and policy action semantics differ")
            if torch.device(spec.capabilities.device) != self.device:
                raise ValueError("prediction model device differs from controller")
            if self.batch_size > 1 and not spec.capabilities.supports_batch:
                raise ValueError("prediction model does not support controller batch")
        self._built = True

    def _validate_input(self, inputs: ControllerInput, *, needs_q: bool) -> None:
        if not self._built:
            raise RuntimeError("build controller before requesting actions")
        self._validate_tensor(
            inputs.policy_obs,
            (self.batch_size, self.resources.policy.observation_spec.size),
            "policy observation",
        )
        if needs_q:
            if self.resources.q is None or inputs.q_obs is None:
                raise ValueError("Q controller requires a Q artifact and Q observation")
            self._validate_tensor(
                inputs.q_obs,
                (self.batch_size, self.resources.q.observation_spec.size),
                "Q observation",
            )

    def _validate_tensor(self, value, shape, name):
        if value.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, received {value.shape}")
        if value.device != self.device or value.dtype != self.config.dtype:
            raise ValueError(f"{name} device/dtype does not match controller")

    def _nominal(self, inputs: ControllerInput) -> torch.Tensor:
        action = self.resources.policy.action(inputs.policy_obs)
        self._validate_tensor(action, (self.batch_size, self.action_size), "action")
        return action

    @abstractmethod
    def action(self, inputs: ControllerInput) -> ControllerOutput: ...

    def warmup(self, inputs: ControllerInput) -> None:
        """Compile stateless controllers; stateful subclasses preserve their streams."""
        self.action(inputs)

    def reset(self, env_ids: Sequence[int]) -> None:
        if not self._built:
            raise RuntimeError("build controller before resetting")
        if len(set(env_ids)) != len(env_ids) or not set(env_ids) <= set(
            self.config.env_ids
        ):
            raise ValueError(
                "reset IDs must be distinct members of the controller batch"
            )

    def close(self) -> None:
        self._built = False
