import torch
import torch.nn as nn
import math


class RunningMeanStd(nn.Module):
    def __init__(self, num_items, epsilon=1e-05):
        super().__init__()
        self.num_items = num_items
        self.epsilon = epsilon

        self.register_buffer(
            "running_mean", torch.zeros(num_items, dtype=torch.float64)
        )
        self.register_buffer("running_var", torch.ones(num_items, dtype=torch.float64))
        self.register_buffer("count", torch.ones((), dtype=torch.float64))

    def _update_mean_var_from_moments(
        self,
        running_mean,
        running_var,
        running_count,
        batch_mean,
        batch_var,
        batch_count,
    ):
        tot_count = running_count + batch_count
        delta = batch_mean - running_mean

        new_mean = running_mean + (delta * batch_count) / tot_count
        m_a = running_var * running_count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + (delta**2 * running_count * batch_count) / tot_count
        new_var = M2 / tot_count
        return new_mean, new_var, tot_count

    def forward(self, input):
        if self.training:
            axes = tuple(range(input.dim() - 1))
            # Accumulate moments in float64 so one large but finite simulator
            # state cannot overflow a float32 variance estimate.
            sample = input.double()
            mean = sample.mean(axes)
            var = sample.var(axes, unbiased=False)
            (
                self.running_mean,
                self.running_var,
                self.count,
            ) = self._update_mean_var_from_moments(
                self.running_mean,
                self.running_var,
                self.count,
                mean,
                var,
                math.prod(input.shape[:-1]),
            )

        current_mean = self.running_mean
        current_var = self.running_var

        y = (input.double() - current_mean) / torch.sqrt(
            current_var.clamp_min(0) + self.epsilon
        )
        return y.clamp(-10.0, 10.0).to(input.dtype)
