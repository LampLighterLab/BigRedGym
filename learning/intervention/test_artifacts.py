"""All existing Q formats preserve normalization and reject semantic mismatch."""

from dataclasses import asdict, replace
import json

import pytest
import torch

from learning.algorithms.fqe import QNetwork
from learning.intervention.helpers.artifacts import LegacyBinding, TorchQArtifact
from learning.intervention.test_contracts import fixture_specs
from learning.offline.contracts import (
    ANGULAR_VEL_Q_FORMAT,
    CONTACT_Q_FORMAT,
    HEIGHT_Q_FORMAT,
    RETURN_CONVENTION,
    SCHEMA_VERSION,
    ZERO_AFTER_TERMINAL_RETURN_CONVENTION,
    ContactForceRewardSpec,
)
from learning.offline.q_artifact import AngularVelocityQ, ContactQ, HeightQ


def artifact(tmp_path, fmt):
    obs, _, model = fixture_specs()
    binding = LegacyBinding(
        obs,
        model.action_spec,
        ("velocity",),
        (3,),
        ("target",),
        "fixture",
        {"velocity": 2.0},
        0.02,
    )
    network = QNetwork(3, 1, (4,), "elu")
    torch.save(network.state_dict(), tmp_path / "q.pt")
    policy_spec = {
        "obs_names": ["velocity"],
        "obs_dims": [3],
        "action_names": ["target"],
        "action_dim": 1,
        "action_convention": "fixture",
        "scales": binding.scales,
        "control_dt": 0.02,
        "checkpoint_sha256": "policy-hash",
    }
    manifest = {
        "format": fmt,
        "schema_version": SCHEMA_VERSION,
        "obs_dim": 3,
        "action_dim": 1,
        "hidden_dims": [4],
        "activation": "elu",
        "obs_mean": [1.0, -2.0, 3.0],
        "obs_std": [2.0, 3.0, 4.0],
        "gamma": 0.9,
        "failure_value": 0.0,
        "return_convention": RETURN_CONVENTION
        if fmt == HEIGHT_Q_FORMAT
        else ZERO_AFTER_TERMINAL_RETURN_CONVENTION,
        "policy_spec": policy_spec,
        "reward_spec": asdict(ContactForceRewardSpec(("foot",), (2.0,), 90.0)),
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return binding, network


@pytest.mark.parametrize(
    "fmt,loader",
    [
        (HEIGHT_Q_FORMAT, HeightQ),
        (ANGULAR_VEL_Q_FORMAT, AngularVelocityQ),
        (CONTACT_Q_FORMAT, ContactQ),
    ],
)
def test_three_q_formats_match_existing_loaders(tmp_path, fmt, loader):
    binding, network = artifact(tmp_path, fmt)
    wrapped = TorchQArtifact(
        tmp_path, binding, policy_sha256="policy-hash", device="cpu"
    )
    obs, action = torch.randn(7, 3), torch.randn(7, 1)
    torch.testing.assert_close(
        wrapped.predict(obs, action), loader(tmp_path).predict(obs, action)
    )
    torch.testing.assert_close(
        wrapped.predict(obs, action),
        network(
            (obs - torch.tensor([1.0, -2.0, 3.0])) / torch.tensor([2.0, 3.0, 4.0]),
            action,
        ),
    )
    assert not wrapped.identity["policy_mismatch_override"]
    assert all(not p.requires_grad for p in wrapped.network.parameters())
    assert torch.isnan(wrapped.predict(torch.full_like(obs, torch.nan), action)).all()


def test_artifact_mismatch_requires_explicit_override(tmp_path):
    binding, _ = artifact(tmp_path, HEIGHT_Q_FORMAT)
    with pytest.raises(ValueError, match="continuation policy"):
        TorchQArtifact(tmp_path, binding, policy_sha256="different", device="cpu")
    wrapped = TorchQArtifact(
        tmp_path,
        binding,
        policy_sha256="different",
        device="cpu",
        allow_policy_mismatch=True,
    )
    assert wrapped.identity["policy_mismatch_override"]
    with pytest.raises(ValueError, match="scales"):
        TorchQArtifact(
            tmp_path,
            replace(binding, scales={"velocity": 1.0}),
            policy_sha256="policy-hash",
            device="cpu",
        )
    with pytest.raises(ValueError, match="control_dt"):
        TorchQArtifact(
            tmp_path,
            replace(binding, control_dt=0.01),
            policy_sha256="policy-hash",
            device="cpu",
        )
    with pytest.raises(ValueError, match="dtype"):
        wrapped.predict(torch.ones(1, 3, dtype=torch.float64), torch.ones(1, 1))
