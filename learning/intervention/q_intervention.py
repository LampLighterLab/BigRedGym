"""Max-Q and two threshold selectors sharing one batched candidate contract."""

from dataclasses import dataclass
from math import isnan
from typing import Literal, Sequence

import torch

from learning.intervention.helpers.candidates import GaussianCandidates
from learning.intervention.interface import (
    Controller,
    ControllerConfig,
    ControllerInput,
    ControllerOutput,
    Resources,
)


@dataclass(frozen=True)
class QSelectionConfig:
    method: Literal["max_Q", "nearest_feasible", "sequential_rejection"]
    threshold: float
    draws: int
    seed: int
    scale: tuple[float, ...]

    def __post_init__(self):
        if self.method not in ("max_Q", "nearest_feasible", "sequential_rejection"):
            raise ValueError("unknown Q selection method")
        if isnan(self.threshold):
            raise ValueError("Q threshold cannot be NaN")


def select_candidates(actions, scores, distances, threshold, method):
    """Invalid rows are flagged, never silently treated as feasible actions."""
    if actions.ndim != 3 or scores.shape != actions.shape[:2]:
        raise ValueError("candidates and scores must be [B,K,A] and [B,K]")
    if scores.shape != distances.shape or scores.shape[1] < 1:
        raise ValueError("candidate distances must match nonempty scores")
    valid = torch.isfinite(scores) & torch.isfinite(actions).all(-1)
    valid = valid & torch.isfinite(distances)
    ranked = torch.where(valid, scores, -torch.inf)
    best = ranked.argmax(-1)
    feasible = valid & (scores >= threshold)
    any_feasible = feasible.any(-1)
    if method == "max_Q":
        indices = best
        fallback = ~valid.any(-1)
    elif method == "nearest_feasible":
        closest = torch.where(feasible, distances, torch.inf).argmin(-1)
        indices = torch.where(any_feasible, closest, best)
        fallback = ~any_feasible
    elif method == "sequential_rejection":
        first = feasible.to(torch.int8).argmax(-1)
        indices = torch.where(any_feasible, first, best)
        fallback = ~any_feasible
    else:
        raise ValueError("unknown Q selection method")
    return indices, valid, feasible, fallback


class QInterventionController(Controller):
    def __init__(self, selection: QSelectionConfig):
        super().__init__()
        self.selection = selection

    def build(self, config: ControllerConfig, resources: Resources) -> None:
        if resources.q is None:
            raise ValueError("Q selection requires a Q artifact")
        if len(self.selection.scale) != resources.policy.action_spec.size:
            raise ValueError("candidate scales must match action width")
        sampler = GaussianCandidates(
            env_ids=config.env_ids,
            seed=self.selection.seed,
            scale=torch.tensor(
                self.selection.scale, device=config.device, dtype=config.dtype
            ),
            draws=self.selection.draws,
            include_mean=self.selection.method == "nearest_feasible",
        )
        super().build(config, resources)
        self.sampler = sampler

    @torch.inference_mode()
    def action(self, inputs: ControllerInput) -> ControllerOutput:
        self._validate_input(inputs, needs_q=True)
        nominal = self._nominal(inputs)
        candidates = self.sampler.sample(nominal)
        b, k, _ = candidates.shape
        scores = self.resources.q.predict(
            inputs.q_obs[:, None].expand(-1, k, -1).flatten(0, 1),
            candidates.flatten(0, 1),
        )
        self._validate_tensor(scores, (b * k,), "Q scores")
        scores = scores.reshape(b, k)
        distances = self.sampler.distance(candidates, nominal)
        indices, valid, feasible, fallback = select_candidates(
            candidates,
            scores,
            distances,
            self.selection.threshold,
            self.selection.method,
        )
        selected = candidates[torch.arange(b, device=self.device), indices]
        finite = valid.any(-1) & torch.isfinite(nominal).all(-1)
        # NaNs force the evaluator to reject a failed row, not execute candidate 0.
        selected = torch.where(finite[:, None], selected, torch.nan)
        return ControllerOutput(
            selected,
            {
                "finite": finite,
                "fallback": fallback,
                "action_change": (selected - nominal).norm(dim=-1),
                "selected_index": indices,
                "scores": scores,
                "valid": valid,
                "feasible": feasible,
            },
        )

    def reset(self, env_ids: Sequence[int]) -> None:
        super().reset(env_ids)
        self.sampler.reset(env_ids)

    def warmup(self, inputs):
        states = {i: g.get_state() for i, g in self.sampler.generators.items()}
        try:
            self.action(inputs)
        finally:
            for i, state in states.items():
                self.sampler.generators[i].set_state(state)
