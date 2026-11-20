"""Explicit legacy bindings and device-resident frozen artifact inference."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import torch

from learning.intervention.helpers.specs import ActionSpec, ObservationSpec
from learning.offline.contracts import (
    ANGULAR_VEL_Q_FORMAT,
    CONTACT_Q_FORMAT,
    HEIGHT_Q_FORMAT,
)
from learning.offline.q_artifact import AngularVelocityQ, ContactQ, HeightQ
from learning.offline.nominal_policy import FrozenTrotPolicy


def file_hash(path: str | Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class LegacyBinding:
    """A task adapter supplies semantics absent from legacy artifact schemas."""

    observation_spec: ObservationSpec
    action_spec: ActionSpec
    obs_names: tuple[str, ...]
    obs_dims: tuple[int, ...]
    action_names: tuple[str, ...]
    action_convention: str
    scales: dict
    control_dt: float

    def validate(self, metadata: dict) -> None:
        expected = {
            "obs_names": list(self.obs_names),
            "obs_dims": list(self.obs_dims),
            "action_names": list(self.action_names),
            "action_dim": self.action_spec.size,
            "action_convention": self.action_convention,
            "scales": self.scales,
            "control_dt": self.control_dt,
        }
        if sum(self.obs_dims) != self.observation_spec.size:
            raise ValueError("legacy binding observation width disagrees with its spec")
        for name, value in expected.items():
            if metadata[name] != value:
                raise ValueError(f"legacy artifact mismatch: {name}")


class TorchPolicyArtifact:
    def __init__(
        self,
        checkpoint: str | Path,
        actor_cfg: dict,
        binding: LegacyBinding,
        *,
        device: str,
    ):
        self.policy = FrozenTrotPolicy.from_checkpoint(
            checkpoint,
            actor_cfg,
            binding.obs_names,
            binding.obs_dims,
            binding.action_names,
            binding.action_spec.size,
            device,
        )
        self.observation_spec = binding.observation_spec
        self.action_spec = binding.action_spec
        self.checkpoint_sha256 = file_hash(checkpoint)
        self.sampling_scale = self.policy.actor.std.detach().clone()

    def action(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.ndim != 2 or obs.shape[1] != self.observation_spec.size:
            raise ValueError("policy observations must be [B,O_pi]")
        if obs.dtype != torch.float32:
            raise ValueError("policy observations must use float32")
        return self.policy.mean_actions(obs)


class TorchQArtifact:
    """Normalization is applied here once; controller handles nonfinite rows."""

    def __init__(
        self,
        directory: str | Path,
        binding: LegacyBinding,
        *,
        policy_sha256: str,
        device: str,
        allow_policy_mismatch: bool = False,
    ):
        path = Path(directory)
        manifest = json.loads((path / "manifest.json").read_text())
        loaders = {
            HEIGHT_Q_FORMAT: HeightQ,
            ANGULAR_VEL_Q_FORMAT: AngularVelocityQ,
            CONTACT_Q_FORMAT: ContactQ,
        }
        if manifest["format"] not in loaders:
            raise ValueError("unsupported Q artifact format; register a new loader")
        binding.validate(manifest["policy_spec"])
        mismatch = manifest["policy_spec"]["checkpoint_sha256"] != policy_sha256
        if mismatch and not allow_policy_mismatch:
            raise ValueError(
                "Q continuation policy differs from selected nominal policy"
            )
        loaded = loaders[manifest["format"]](path)
        if loaded.obs_dim != binding.observation_spec.size:
            raise ValueError("Q observation width does not match binding")
        if loaded.action_dim != binding.action_spec.size:
            raise ValueError("Q action width does not match binding")
        if (
            not torch.isfinite(loaded.obs_mean).all()
            or not torch.isfinite(loaded.obs_std).all()
        ):
            raise ValueError("Q normalization statistics must be finite")
        self.observation_spec = binding.observation_spec
        self.action_spec = binding.action_spec
        self.network = loaded.q.to(device).eval().requires_grad_(False)
        self.mean = loaded.obs_mean.to(device)
        self.std = loaded.obs_std.to(device)
        self.manifest = manifest
        self.identity = {
            "weights_sha256": file_hash(path / "q.pt"),
            "manifest_sha256": file_hash(path / "manifest.json"),
            "policy_mismatch_override": mismatch and allow_policy_mismatch,
            "nominal_policy_sha256": policy_sha256,
            "continuation": "artifact stochastic policy; nominal controller uses mean",
        }

    @torch.no_grad()
    def predict(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        if obs.ndim != 2 or obs.shape[1] != self.observation_spec.size:
            raise ValueError("Q observations must be [B,O_q]")
        if actions.shape != (obs.shape[0], self.action_spec.size):
            raise ValueError("Q actions must be [B,A]")
        for value in (obs, actions):
            if value.device != self.mean.device or value.dtype != self.mean.dtype:
                raise ValueError("Q inputs must already match artifact device/dtype")
        return self.network((obs - self.mean) / self.std, actions)
