"""Owned native prediction inputs; separate from live canonical task tensors."""

from dataclasses import dataclass

import mujoco
import torch


# Explicit MuJoCo integration inputs, not solver scratch or derived observations.
INTEGRATION_FIELDS = (
    "time",
    "qpos",
    "qvel",
    "act",
    "history",
    "qacc_warmstart",
    "ctrl",
    "qfrc_applied",
    "xfrc_applied",
    "eq_active",
    "mocap_pos",
    "mocap_quat",
    "userdata",
)
MODEL_FIELDS = (
    "geom_friction",
    "pair_friction",
    "body_mass",
    "body_inertia",
    "body_subtreemass",
    "body_invweight0",
    "dof_invweight0",
)


@dataclass(frozen=True)
class MuJocoPredictionDescription:
    """Build-time copy; randomized world values come from each snapshot.

    Native free-joint quaternions are wxyz; angular qvel is body-local.
    Mapping entries index native robot DOFs (add qpos/qvel offsets).
    """

    model: mujoco.MjModel
    canonical_to_native_dof: tuple[int, ...]
    canonical_to_native_body: tuple[int, ...]
    qpos_offset: int
    qvel_offset: int
    native_snapshot_supported: bool
    schema_version: int = 1


@dataclass(frozen=True)
class MuJocoPredictionSnapshot:
    """Owned tensors with leading selected-world axis, including shared values.

    No task history, random-generator state, or replay guarantee is implied.
    Mutating these tensors cannot mutate the evaluator. ``env_ids`` preserves
    selection order and can contain duplicates for candidate replication.
    """

    env_ids: torch.Tensor
    integration: dict[str, torch.Tensor]
    model_parameters: dict[str, torch.Tensor]
    schema_version: int = 1
