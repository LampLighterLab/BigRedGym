"""Independent sampling streams keyed by stable environment IDs."""

from hashlib import sha256
from typing import Sequence

import torch


class GaussianCandidates:
    def __init__(
        self,
        *,
        env_ids: tuple[int, ...],
        seed: int,
        scale: torch.Tensor,
        draws: int,
        include_mean: bool,
    ):
        if not env_ids or len(set(env_ids)) != len(env_ids) or draws < 1:
            raise ValueError("sampling requires distinct IDs and positive draw count")
        if scale.ndim != 1 or not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError("candidate scales must be a finite positive action vector")
        self.env_ids = env_ids
        self.seed = seed
        self.scale = scale.detach().clone()
        self.draws = draws
        self.include_mean = include_mean
        self.episodes = dict.fromkeys(env_ids, 0)
        self.generators = {i: torch.Generator(device=scale.device) for i in env_ids}
        for i in env_ids:
            self._seed(i)

    def _seed(self, env_id: int) -> None:
        # Python's process-randomized hash cannot identify reproducible streams.
        key = f"{self.seed}:{env_id}:{self.episodes[env_id]}".encode()
        seed = int.from_bytes(sha256(key).digest()[:8], "little") % (2**63)
        self.generators[env_id].manual_seed(seed)

    def reset(self, env_ids: Sequence[int]) -> None:
        if len(set(env_ids)) != len(env_ids) or not set(env_ids) <= set(self.env_ids):
            raise ValueError("unknown or repeated sampling reset ID")
        for i in env_ids:
            self.episodes[i] += 1
            self._seed(i)

    def sample(self, nominal: torch.Tensor) -> torch.Tensor:
        if nominal.shape != (len(self.env_ids), self.scale.numel()):
            raise ValueError(
                "nominal action must match sampling batch and action width"
            )
        if nominal.device != self.scale.device or nominal.dtype != self.scale.dtype:
            raise ValueError("sampling and action device/dtype mismatch")
        noise = torch.stack(
            [
                torch.randn(
                    self.draws,
                    self.scale.numel(),
                    generator=self.generators[i],
                    device=self.scale.device,
                    dtype=self.scale.dtype,
                )
                for i in self.env_ids
            ]
        )
        samples = nominal[:, None] + noise * self.scale
        if self.include_mean:
            samples = torch.cat((nominal[:, None], samples), dim=1)
        return samples

    def distance(self, actions: torch.Tensor, nominal: torch.Tensor) -> torch.Tensor:
        return ((actions - nominal[:, None]) / self.scale).square().sum(-1)
