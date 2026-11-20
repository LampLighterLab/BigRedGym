"""Nominal inference with no candidate selection or prediction worlds."""

import torch

from learning.intervention.interface import (
    Controller,
    ControllerInput,
    ControllerOutput,
)


class PlainController(Controller):
    @torch.inference_mode()
    def action(self, inputs: ControllerInput) -> ControllerOutput:
        self._validate_input(inputs, needs_q=False)
        nominal = self._nominal(inputs)
        return ControllerOutput(
            nominal,
            {
                "finite": torch.isfinite(nominal).all(-1),
                "fallback": torch.zeros(
                    self.batch_size, dtype=torch.bool, device=self.device
                ),
                "action_change": torch.zeros(
                    self.batch_size, dtype=nominal.dtype, device=self.device
                ),
            },
        )
