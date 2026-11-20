"""Approximate Go2Trot MJX-JAX predictor with explicit collision-mask provenance."""

from dataclasses import dataclass, replace
import copy
import hashlib
import json
import math

import mujoco
import numpy as np

from learning.intervention.dynamics.interface import DifferentiableModel
from learning.intervention.dynamics.metadata import describe, model_hash
from learning.intervention.helpers.jax_artifacts import to_jax
from learning.intervention.helpers.specs import (
    ModelTransformation,
    validate_prediction_builder,
)


def collision_variant(source):
    """Remove only cylinder/box mask eligibility; never alter the evaluator model."""
    model = copy.copy(source)
    if not np.all(model.geom_contype == 1) or not np.all(model.geom_conaffinity == 1):
        raise ValueError("initial MJX collision variant requires uniform (1,1) masks")
    if model.npair:
        raise ValueError(
            "initial MJX collision variant does not support explicit pairs"
        )
    cylinder = model.geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER
    box = model.geom_type == mujoco.mjtGeom.mjGEOM_BOX
    removed = tuple(
        (int(i), int(j)) for i in np.flatnonzero(cylinder) for j in np.flatnonzero(box)
    )
    model.geom_contype[:] = np.where(cylinder, 1, np.where(box, 2, 4))
    model.geom_conaffinity[:] = np.where(cylinder, 5, np.where(box, 6, 7))
    transformation = ModelTransformation(
        "exclude-cylinder-box-mask-eligibility", model_hash(source), removed
    )
    return model, transformation


@dataclass(frozen=True)
class MJXPredictionConfig:
    dtype: str = "float32"
    solver_tolerance: float | None = None

    def __post_init__(self):
        if self.dtype not in ("float32", "float64"):
            raise ValueError("MJX prediction dtype must be float32 or float64")
        if self.solver_tolerance is not None and (
            not math.isfinite(self.solver_tolerance) or self.solver_tolerance <= 0
        ):
            raise ValueError("MJX solver tolerance must be finite and positive")


class MJXModel(DifferentiableModel):
    def __init__(
        self, adapter, policy_binding, q_binding, config=MJXPredictionConfig()
    ):
        import jax
        import jax.numpy as jnp
        from mujoco import mjx

        if config.dtype == "float64" and not jax.config.x64_enabled:
            raise ValueError("MJX intervention prediction requires JAX_ENABLE_X64=true")
        if not adapter.description.native_snapshot_supported:
            raise ValueError("predictor requires supported native Euler state export")
        if adapter.env.cfg.asset.disable_motors:
            raise ValueError("initial MJX predictor requires motors enabled")
        self.adapter, self.mjx = adapter, mjx
        source = adapter.description.model
        if (source.nq, source.nv, source.nu) != (19, 18, 0):
            raise ValueError(
                "initial MJX adapter requires Go2 floating base and 12 joints"
            )
        self.native_model, transform = collision_variant(source)
        self.config = config
        self.dtype = jnp.float64 if config.dtype == "float64" else jnp.float32
        if config.solver_tolerance is not None:
            self.native_model.opt.tolerance = config.solver_tolerance
        self.settings = {
            "dtype": config.dtype,
            "solver_tolerance": float(self.native_model.opt.tolerance),
        }
        device = to_jax(adapter.env.root_states[:1]).device
        if device.platform != "gpu":
            raise ValueError("MJX intervention requires a GPU, not a CPU fallback")
        # Scratch contact indices must use the same integer precision as MJX's
        # traced collision output, otherwise scan carry types disagree.
        with jax.enable_x64(config.dtype == "float64"):
            self.model = mjx.put_model(self.native_model, device=device, impl="jax")
            self.data = mjx.make_data(self.model, device=device)

        # Global x64 stays enabled for the Q/optimizer. Cast every dynamic physics
        # leaf, including model constants and scratch, rather than only qpos/qvel.
        def cast(value):
            if isinstance(value, jax.Array) and jnp.issubdtype(
                value.dtype, jnp.floating
            ):
                return value.astype(self.dtype)
            return value

        self.model, self.data = jax.tree.map(cast, (self.model, self.data))
        self.spec, identity = describe(
            adapter,
            framework="jax",
            adapter_id="go2trot-mjx-d1-v1",
            transformations=(transform,),
        )
        self.identity = replace(
            identity,
            compiled_model_hash=model_hash(self.native_model),
            resolved_config_hash=hashlib.sha256(
                json.dumps(
                    {
                        "environment_config_hash": identity.resolved_config_hash,
                        "prediction": self.settings,
                    },
                    sort_keys=True,
                ).encode()
            ).hexdigest(),
        )
        self.spec = replace(
            self.spec,
            output_fields=tuple(
                replace(field, dtype=config.dtype) for field in self.spec.output_fields
            ),
        )
        self.policy_builder = adapter.builder(policy_binding, "jax", dtype=config.dtype)
        self.q_builder = adapter.builder(q_binding, "jax", dtype=config.dtype)
        for builder in (self.policy_builder, self.q_builder):
            validate_prediction_builder(
                self.spec,
                builder,
                batch_size=adapter.env.num_envs,
                require_forward_derivatives=True,
            )
        index_dtype = np.int64 if config.dtype == "float64" else np.int32
        self.canonical = jax.device_put(
            np.array(adapter.description.canonical_to_native_dof, dtype=index_dtype),
            device,
        )
        self.native = jnp.argsort(self.canonical).astype(index_dtype)
        self.termination_bodies = jax.device_put(
            np.array(adapter.description.canonical_to_native_body, dtype=index_dtype),
            device,
        )[to_jax(adapter.env.termination_contact_indices).astype(index_dtype)]
        self.scale = to_jax(adapter.env.scales["dof_pos_target"], self.dtype)
        self.max_steps = adapter.env.max_episode_length
        if config.dtype == "float32" and self.max_steps > np.iinfo(np.int32).max:
            raise ValueError("float32 prediction requires a 32-bit episode horizon")
        # Keep snapshot freshness while replacing many eager cast dispatches with
        # one compiled tree conversion. Model/state values remain dynamic inputs.
        self._convert_snapshot = jax.jit(
            lambda values: jax.tree.map(
                lambda value: (
                    value.astype(self.dtype)
                    if jnp.issubdtype(value.dtype, jnp.floating)
                    else value
                ),
                values,
            )
        )

    def prepare(self, state):
        def convert(values):
            return {name: to_jax(value) for name, value in values.items()}

        return self._convert_snapshot(
            {
                "integration": convert(state.native.integration),
                "parameters": convert(state.native.model_parameters),
                "task": convert(state.task),
            }
        )

    def predict(self, context, action):
        import jax

        # MJX collision routines create default-precision constants internally.
        # Scope their tracing precision without changing the outer Q/Adam dtype.
        with jax.enable_x64(self.config.dtype == "float64"):
            return self._predict(context, action)

    def _predict(self, context, action):
        import jax
        import jax.numpy as jnp

        model = self.model.replace(**context["parameters"])
        data = self.data.replace(**context["integration"])
        task = context["task"]
        action = jnp.asarray(action, dtype=self.dtype)

        def advance(_, data):
            pos = data.qpos[7:][self.canonical]
            vel = data.qvel[6:][self.canonical]
            torque = (
                task["p_gains"] * (action * self.scale + task["default_dof_pos"] - pos)
                + task["d_gains"] * (task["dof_vel_target"] - vel)
                + task["tau_ff"]
            )
            torque = jnp.clip(torque, -task["torque_limits"], task["torque_limits"])
            force = (
                jnp.zeros(model.nv, dtype=self.dtype).at[6:].set(torque[self.native])
            )
            return self.mjx.step(model, data.replace(qfrc_applied=force))

        data = jax.lax.fori_loop(0, self.spec.substeps, advance, data)
        data = self.mjx.rne_postconstraint(model, data)
        phase = jnp.mod(
            task["phase"]
            + 2 * jnp.pi * self.spec.control_interval_s * task["phase_frequency"],
            2 * jnp.pi,
        )
        q = data.qpos[3:7]
        vector = jnp.array([0.0, 0.0, -1.0], dtype=self.dtype)
        gravity = (
            vector * (2 * q[0] ** 2 - 1)
            - 2 * q[0] * jnp.cross(q[1:], vector)
            + 2 * q[1:] * (q[1:] @ vector)
        )
        fields = {
            "base_ang_vel": data.qvel[3:6],
            "projected_gravity": gravity,
            "commands": task["commands"],
            "dof_pos_obs": data.qpos[7:][self.canonical] - task["default_dof_pos"],
            "dof_vel": data.qvel[6:][self.canonical],
            "dof_pos_target": action * self.scale,
            "phase_obs": jnp.concatenate((jnp.sin(phase), jnp.cos(phase))),
            "phase_frequency": task["phase_frequency"],
        }
        force = data._impl.cfrc_ext[self.termination_bodies, 3:]
        return {
            "policy_obs": self.policy_builder.from_prediction(fields),
            "q_obs": self.q_builder.from_prediction(fields),
            "terminated": jnp.any(jnp.linalg.norm(force, axis=-1) > 1),
            "timed_out": task["episode_length_buf"].astype(
                jnp.int64 if self.config.dtype == "float64" else jnp.int32
            )
            + 1
            >= self.max_steps,
            "qpos": data.qpos,
            "qvel": data.qvel,
        }
