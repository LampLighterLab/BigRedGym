"""Explicit Go2Trot field bindings; unknown features require a new builder."""

import torch
import json
from hashlib import sha256
from dataclasses import replace

from gym.envs.go2.go2trot import Go2Trot
from learning.intervention.dynamics.interface import PredictionState
from learning.intervention.helpers.artifacts import LegacyBinding
from learning.intervention.helpers.specs import (
    ActionSpec,
    FieldSpec,
    ObservationBuilder,
    ObservationSpec,
)
from learning.offline.contracts import ACTION_CONVENTION


# Raw task units, before task scaling and before artifact normalization.
FIELD_SEMANTICS = {
    "base_ang_vel": (3, "rad/s", "body", ("x", "y", "z")),
    "projected_gravity": (3, "unit-vector", "body", ("x", "y", "z")),
    "commands": (3, "m/s,m/s,rad/s", "body", ("vx", "vy", "yaw_rate")),
    "phase_obs": (2, "dimensionless", "gait", ("sin", "cos")),
    "phase_frequency": (1, "Hz", "gait", ("frequency",)),
}
TASK_FIELDS = (
    "dof_pos_target",
    "commands",
    "phase",
    "phase_frequency",
    "episode_length_buf",
    "p_gains",
    "d_gains",
    "default_dof_pos",
    "dof_vel_target",
    "tau_ff",
    "dof_pos_history",
)


class Go2TrotAdapter:
    """Borrow the evaluator; capture never steps it or refreshes its backend."""

    def __init__(self, env):
        if type(env) is not Go2Trot:
            raise ValueError("this adapter supports the registered Go2Trot task only")
        self.env = env
        # Legacy manifests store realized float32 scales, not config decimals.
        self.scales = {name: value.cpu().tolist() for name, value in env.scales.items()}
        self.description = env._backend.describe_prediction_model()
        self.joint_names = tuple(env._backend.dof_names)
        if env.num_actuators != env.num_dof:
            raise ValueError("Go2Trot prediction requires all joints actuated")
        expected = torch.arange(env.num_dof, device=env.device)
        if not torch.equal(env.actuated_dof_indices, expected):
            raise ValueError("unsupported actuator permutation; add explicit routing")
        target = FieldSpec(
            "dof_pos_target",
            (env.num_actuators,),
            "float32",
            "rad",
            "joint",
            self.joint_names,
            "next-control-interval offset from default posture",
        )
        self.action_spec = ActionSpec(
            "go2trot-joint-offset-v1",
            (target,),
            tuple(env.scales["dof_pos_target"].flatten().cpu().tolist()),
        )
        self.fields = {
            name: FieldSpec(name, (size,), "float32", units, frame, order, "decision")
            for name, (size, units, frame, order) in FIELD_SEMANTICS.items()
        }
        for name, units, timing in (
            ("dof_pos_obs", "rad", "decision offset from default posture"),
            ("dof_vel", "rad/s", "decision"),
            ("dof_pos_target", "rad", "previous executed control target"),
        ):
            self.fields[name] = FieldSpec(
                name,
                (env.num_dof,),
                "float32",
                units,
                "joint",
                self.joint_names,
                timing,
            )

    def binding(self, names) -> LegacyBinding:
        names = tuple(names)
        if len(set(names)) != len(names) or not names:
            raise ValueError("observation fields must be nonempty and unique")
        unknown = set(names) - self.fields.keys()
        if unknown:
            raise ValueError(
                f"unregistered Go2Trot observation fields: {sorted(unknown)}"
            )
        fields = tuple(self.fields[name] for name in names)
        scale_id = sha256(json.dumps(self.scales, sort_keys=True).encode()).hexdigest()
        spec = ObservationSpec(
            "go2trot/" + "+".join(names),
            1,
            fields,
            "go2trot-fields-v1/" + "+".join(names),
            "task-scale-division-v1/" + scale_id,
        )
        return LegacyBinding(
            spec,
            self.action_spec,
            names,
            tuple(f.shape[0] for f in fields),
            ("dof_pos_target",),
            ACTION_CONVENTION,
            self.scales,
            self.env.dt,
        )

    def builder(
        self, binding: LegacyBinding, framework: str, *, dtype="float64"
    ) -> ObservationBuilder:
        if binding != self.binding(binding.obs_names):
            raise ValueError("observation binding does not match live task semantics")
        spec = binding.observation_spec
        if framework == "torch":
            scales = {
                name: self.env.scales[name]
                for name in binding.obs_names
                if name in self.env.scales
            }

            def predicted(values):
                return torch.cat(
                    [
                        values[name] / scales[name] if name in scales else values[name]
                        for name in binding.obs_names
                    ],
                    dim=-1,
                )

            derivatives = ()

            def live(_):
                return self.env.get_states(binding.obs_names)
        elif framework == "jax":
            import jax.numpy as jnp
            from learning.intervention.helpers.jax_artifacts import to_jax

            if dtype not in ("float32", "float64"):
                raise ValueError("unsupported JAX observation dtype")
            numeric_dtype = jnp.float64 if dtype == "float64" else jnp.float32
            scales = {
                name: to_jax(self.env.scales[name], numeric_dtype)
                for name in binding.obs_names
                if name in self.env.scales
            }

            def predicted(values):
                return jnp.concatenate(
                    [
                        values[name] / scales[name] if name in scales else values[name]
                        for name in binding.obs_names
                    ],
                    axis=-1,
                )

            derivatives = ("forward",)
            # Describe the prediction precision, independently of live Torch inputs.
            spec = replace(
                spec, fields=tuple(replace(f, dtype=dtype) for f in spec.fields)
            )

            def live(_):
                return to_jax(self.env.get_states(binding.obs_names), numeric_dtype)
        else:
            raise ValueError("unsupported observation framework")
        return ObservationBuilder(
            spec,
            spec.fields,
            framework,
            derivatives,
            live,
            predicted,
        )

    def capture(self) -> PredictionState:
        env = self.env
        ids = torch.arange(env.num_envs, device=env.device)
        native = env._backend.capture_prediction_state(ids)
        task = {}
        for name in TASK_FIELDS:
            value = getattr(env, name)
            if value.ndim == 1 and name != "episode_length_buf":
                value = value.unsqueeze(0)
            task[name] = value.expand((env.num_envs,) + value.shape[1:]).clone()
        task["torque_limits"] = env.actuated_torque_limits.expand(
            env.num_envs, -1
        ).clone()
        return PredictionState(native, task)
