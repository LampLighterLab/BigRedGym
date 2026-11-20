"""Prediction contracts: batched state is distinct from artifact observations."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping

import torch

from gym.envs.base.mujoco_prediction import MuJocoPredictionSnapshot


@dataclass(frozen=True)
class PredictionState:
    native: MuJocoPredictionSnapshot
    task: Mapping[str, torch.Tensor]  # Every field has leading evaluator B.


@dataclass(frozen=True)
class PredictionBatch:
    policy_obs: Any
    q_obs: Any
    terminated: Any
    timed_out: Any


class RolloutModel(ABC):
    @abstractmethod
    def begin(self, state: PredictionState, count: int) -> None: ...

    @abstractmethod
    def step(self, actions: torch.Tensor) -> PredictionBatch: ...

    @abstractmethod
    def close(self) -> None: ...


class DifferentiableModel(ABC):
    """prepare returns a batched pytree; predict consumes one world's leaves.

    Callers may vmap predict. Every array in the prepared context has leading B;
    model constants are captured by the implementation, not silently batched.
    """

    @abstractmethod
    def prepare(self, state: PredictionState) -> Mapping: ...

    @abstractmethod
    def predict(self, context: Mapping, action: Any) -> Mapping: ...
