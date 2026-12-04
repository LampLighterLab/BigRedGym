import torch
import torch.nn as nn
from torch.distributions import Normal
from .utils import create_MLP
from .utils import export_network
from .utils import RunningMeanStd


class Actor(nn.Module):
    def __init__(
        self,
        num_obs,
        num_actions,
        hidden_dims,
        activation="elu",
        init_noise_std=1.0,
        normalize_obs=True,
        max_noise_std=None,
        **kwargs,
    ):
        """max_noise_std: optional ceiling on each action's exploration std.
        The entropy bonus raises the std of any action the reward barely
        depends on without limit (go2stand's airborne rear calves reached 6);
        the ceiling stops that runaway without touching the others."""
        super().__init__()
        self.max_noise_std = max_noise_std

        self._normalize_obs = normalize_obs
        if self._normalize_obs:
            self.obs_rms = RunningMeanStd(num_obs)

        self.num_obs = num_obs
        self.num_actions = num_actions
        self.hidden_dims = hidden_dims
        self.activation = activation
        self.NN = create_MLP(num_obs, num_actions, hidden_dims, activation, **kwargs)

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def get_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    @property
    def noise_std(self):
        """The std the distribution uses: ``std``, capped at max_noise_std.
        Past the cap the parameter gets no gradient, so it stays put."""
        if self.max_noise_std is None:
            return self.std
        return self.std.clamp(max=self.max_noise_std)

    def update_distribution(self, observations):
        mean = self.act_inference(observations)
        self.distribution = Normal(mean, mean * 0.0 + self.noise_std)

    def act(self, observations):
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        if self._normalize_obs:
            with torch.no_grad():
                observations = self.obs_rms(observations)
        return self.NN(observations)

    def forward(self, observations):
        return self.act_inference(observations)

    def export(self, path):
        export_network(self, "policy", path, self.num_obs)

    def log_actions(self, mean, sample, path):
        with open(path, "a") as f:
            f.write(str(mean.item()) + ", " + str(sample.item()) + "\n")
