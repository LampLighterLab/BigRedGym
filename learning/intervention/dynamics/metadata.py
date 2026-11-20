"""Describe realized native state; expensive provenance hashing is setup/logging."""

from hashlib import sha256
from dataclasses import replace
import json

import mujoco
import numpy as np

from gym import GYM_ROOT_DIR
from gym.utils.helpers import class_to_dict
from learning.intervention.helpers.artifacts import file_hash
from learning.intervention.helpers.specs import (
    DynamicsSpec,
    FieldSpec,
    ModelCapabilities,
    ModelIdentity,
    StateSpec,
)


def model_hash(model):
    buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, filename=None, buffer=buffer)
    return sha256(buffer.tobytes()).hexdigest()


def describe(adapter, *, framework, adapter_id, transformations=()):
    state = adapter.capture()

    def fields(values, category):
        return tuple(
            FieldSpec(
                name,
                tuple(value.shape[1:]),
                str(value.dtype).removeprefix("torch."),
                "MuJoCo SI mixed coordinates" if category == "native" else "task SI",
                "MuJoCo native" if category == "native" else "Q2 canonical",
                (f"{category}/{name}/v1",),
                "decision boundary",
            )
            for name, value in values.items()
        )

    spec = DynamicsSpec(
        1,
        adapter_id,
        StateSpec(
            fields(state.native.integration, "native"),
            fields(state.task, "task"),
            fields(state.native.model_parameters, "native"),
            (),
        ),
        adapter.action_spec,
        tuple(
            replace(field, dtype="float64") if framework == "jax" else field
            for field in adapter.fields.values()
        ),
        adapter.env.dt,
        adapter.env.cfg.sim_dt,
        adapter.env.cfg.control.decimation,
        ModelCapabilities(
            framework,
            str(adapter.env.device),
            True,
            ("forward",) if framework == "jax" else (),
        ),
    )
    parameters = sha256()
    for name, value in sorted(state.native.model_parameters.items()):
        parameters.update(name.encode())
        parameters.update(value.cpu().numpy().tobytes())
    cfg = class_to_dict(adapter.env.cfg)
    identity = ModelIdentity(
        (
            (
                adapter.env.cfg.asset.file,
                file_hash(adapter.env.cfg.asset.file.format(GYM_ROOT_DIR=GYM_ROOT_DIR)),
            ),
        ),
        sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
        model_hash(adapter.description.model),
        parameters.hexdigest(),
        transformations,
    )
    return spec, identity
