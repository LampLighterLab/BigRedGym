"""Architecture-checked frozen Torch-to-JAX conversion at controller build time."""

import torch
from torch import nn


def to_jax(tensor, dtype=None):
    import jax

    value = jax.dlpack.from_dlpack(tensor.detach().contiguous())
    return value if dtype is None else value.astype(dtype)


def to_torch(array):
    return torch.from_dlpack(array)


def convert_sequential(network, *, dtype):
    """Reject unknown layers rather than silently changing inference semantics."""
    import jax
    import jax.numpy as jnp

    if type(network) is not nn.Sequential or network.training:
        raise ValueError("conversion requires a frozen eval Sequential network")
    layers = []
    for layer in network:
        if type(layer) is nn.Linear:
            weight = to_jax(layer.weight.clone(), dtype)
            bias = None if layer.bias is None else to_jax(layer.bias.clone(), dtype)
            layers.append(lambda x, w=weight, b=bias: x @ w.T + (0 if b is None else b))
        elif type(layer) is nn.ELU:
            layers.append(
                lambda x, a=layer.alpha: jnp.where(x > 0, x, a * jnp.expm1(x))
            )
        elif type(layer) is nn.ReLU:
            layers.append(jax.nn.relu)
        elif type(layer) is nn.Tanh:
            layers.append(jnp.tanh)
        elif type(layer) is nn.Sigmoid:
            layers.append(jax.nn.sigmoid)
        elif type(layer) is nn.LeakyReLU:
            layers.append(lambda x, a=layer.negative_slope: jax.nn.leaky_relu(x, a))
        elif type(layer) is nn.Identity or type(layer) is nn.Dropout:
            if layer.training:
                raise ValueError("stochastic training layers cannot be converted")
            layers.append(lambda x: x)
        else:
            raise ValueError(
                f"unsupported differentiable artifact layer: {type(layer).__name__}"
            )

    def apply(x):
        for layer in layers:
            x = layer(x)
        return x

    return apply


class JaxPolicy:
    def __init__(self, artifact, *, dtype):
        import jax.numpy as jnp

        actor = artifact.policy.actor
        self.network = convert_sequential(actor.NN, dtype=dtype)
        if actor._normalize_obs:
            # Match the explicit float32 statistics cast in RunningMeanStd.
            self.mean = to_jax(actor.obs_rms.running_mean.float().clone(), dtype)
            self.std = to_jax(
                torch.sqrt(actor.obs_rms.running_var.float() + actor.obs_rms.epsilon),
                dtype,
            )
        else:
            self.mean = jnp.asarray(0, dtype=dtype)
            self.std = jnp.asarray(1, dtype=dtype)

    def action(self, obs):
        return self.network((obs - self.mean) / self.std)


class JaxQ:
    def __init__(self, artifact, *, dtype):
        self.network = convert_sequential(artifact.network.net, dtype=dtype)
        self.mean = to_jax(artifact.mean.clone(), dtype)
        self.std = to_jax(artifact.std.clone(), dtype)

    def predict(self, obs, actions):
        import jax.numpy as jnp

        inputs = jnp.concatenate(((obs - self.mean) / self.std, actions), axis=-1)
        return self.network(inputs)[..., 0]
