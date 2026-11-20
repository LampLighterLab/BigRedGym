"""Conversion preserves values and the full input derivative, including scaling."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from learning.intervention.helpers.artifacts import TorchQArtifact
from learning.intervention.helpers.jax_artifacts import (
    JaxPolicy,
    JaxQ,
    convert_sequential,
    to_jax,
)
from learning.intervention.test_artifacts import artifact
from learning.modules.actor import Actor
from learning.offline.contracts import (
    ANGULAR_VEL_Q_FORMAT,
    CONTACT_Q_FORMAT,
    HEIGHT_Q_FORMAT,
)


@pytest.mark.parametrize(
    "fmt", [HEIGHT_Q_FORMAT, ANGULAR_VEL_Q_FORMAT, CONTACT_Q_FORMAT]
)
def test_q_values_and_action_gradients(tmp_path, fmt):
    jax = pytest.importorskip("jax")
    binding, _ = artifact(tmp_path, fmt)
    source = TorchQArtifact(
        tmp_path, binding, policy_sha256="policy-hash", device="cpu"
    )
    converted = JaxQ(source, dtype=jax.numpy.float32)
    obs = torch.tensor([[0.2, -0.7, 1.8], [1.3, 0.4, -0.3]])
    actions = torch.tensor([[0.6], [-0.8]], requires_grad=True)
    values = source.network((obs - source.mean) / source.std, actions)
    gradients = torch.autograd.grad(values.sum(), actions)[0]
    got = converted.predict(to_jax(obs), to_jax(actions))
    grad = jax.vmap(jax.jacfwd(converted.predict, argnums=1))(
        to_jax(obs), to_jax(actions)
    )
    np.testing.assert_allclose(np.asarray(got), values.detach().numpy(), atol=2e-6)
    np.testing.assert_allclose(np.asarray(grad), gradients.numpy(), atol=2e-6)


@pytest.mark.parametrize("normalize", [False, True])
def test_policy_normalization_and_input_derivative(normalize):
    jax = pytest.importorskip("jax")
    actor = Actor(3, 2, [5], normalize_obs=normalize).eval()
    if normalize:
        actor.obs_rms.running_mean[:] = torch.tensor([0.3, -0.5, 2.0])
        actor.obs_rms.running_var[:] = torch.tensor([2.0, 0.7, 4.0])
    source = SimpleNamespace(policy=SimpleNamespace(actor=actor))
    converted = JaxPolicy(source, dtype=jax.numpy.float32)
    obs = torch.tensor([0.1, 0.8, -0.3])
    got = converted.action(to_jax(obs))
    np.testing.assert_allclose(
        np.asarray(got), actor.act_inference(obs).detach(), atol=2e-6
    )

    # Actor intentionally detaches normalization during Torch inference; the JAX
    # predictor must differentiate that mathematical normalization, not detach it.
    def differentiable_reference(x):
        if normalize:
            x = (x - actor.obs_rms.running_mean.float()) / torch.sqrt(
                actor.obs_rms.running_var.float() + actor.obs_rms.epsilon
            )
        return actor.NN(x)

    reference = torch.autograd.functional.jacobian(differentiable_reference, obs)
    np.testing.assert_allclose(
        np.asarray(jax.jacfwd(converted.action)(to_jax(obs))),
        reference.numpy(),
        atol=2e-6,
    )


def test_unknown_layers_fail_at_build():
    jax = pytest.importorskip("jax")
    with pytest.raises(ValueError, match="unsupported.*LayerNorm"):
        convert_sequential(
            torch.nn.Sequential(torch.nn.LayerNorm(3)).eval(), dtype=jax.numpy.float32
        )
