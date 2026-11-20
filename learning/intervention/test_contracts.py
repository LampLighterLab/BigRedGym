"""Semantic mismatch must fail even when observation widths agree."""

from dataclasses import replace

import pytest

from learning.intervention.helpers.specs import (
    ActionSpec,
    DynamicsSpec,
    FieldSpec,
    ModelCapabilities,
    ObservationBuilder,
    ObservationRegistry,
    ObservationSpec,
    StateSpec,
    validate_prediction_builder,
)


def fixture_specs():
    field = FieldSpec(
        "velocity", (3,), "float32", "m/s", "body", ("x", "y", "z"), "decision"
    )
    action = FieldSpec(
        "target", (1,), "float32", "rad", "joint", ("knee",), "next_control_interval"
    )
    obs = ObservationSpec("velocity-v1", 1, (field,), "velocity", "scaled-v1")
    builder = ObservationBuilder(
        obs, (field,), "jax", ("forward",), lambda state: state, lambda state: state
    )
    model = DynamicsSpec(
        1,
        "test",
        StateSpec((field,), (), ()),
        ActionSpec("joint_target", (action,), (0.3,)),
        (field,),
        0.02,
        0.005,
        4,
        ModelCapabilities("jax", "cuda:0", True, ("forward",)),
    )
    return obs, builder, model


def test_observation_registry_rejects_unknown_and_semantic_mismatch():
    obs, builder, _ = fixture_specs()
    registry = ObservationRegistry()
    with pytest.raises(ValueError, match="unknown"):
        registry.resolve(obs, "jax")
    registry.register(builder)
    assert registry.resolve(obs, "jax") is builder
    with pytest.raises(ValueError, match="semantics"):
        registry.resolve(replace(obs, preprocessing_id="different"), "jax")
    with pytest.raises(ValueError, match="already registered"):
        registry.register(builder)
    with pytest.raises(ValueError, match="unknown"):
        registry.resolve(replace(obs, version=2), "jax")


def test_prediction_checks_fields_batch_and_derivative_path():
    _, builder, model = fixture_specs()
    validate_prediction_builder(
        model, builder, batch_size=3, require_forward_derivatives=True
    )
    bad_frame = replace(builder.required_fields[0], frame="world")
    with pytest.raises(ValueError, match="incompatible prediction field"):
        validate_prediction_builder(
            replace(model, output_fields=(bad_frame,)),
            builder,
            batch_size=3,
            require_forward_derivatives=True,
        )
    with pytest.raises(ValueError, match="lacks forward derivatives"):
        validate_prediction_builder(
            model,
            replace(builder, derivative_modes=()),
            batch_size=3,
            require_forward_derivatives=True,
        )
    with pytest.raises(ValueError, match="evaluation batch"):
        validate_prediction_builder(
            replace(
                model, capabilities=replace(model.capabilities, supports_batch=False)
            ),
            builder,
            batch_size=3,
            require_forward_derivatives=True,
        )


def test_prediction_requires_full_control_interval():
    _, _, model = fixture_specs()
    with pytest.raises(ValueError, match="full control interval"):
        replace(model, substeps=3)
    with pytest.raises(ValueError, match="schema version"):
        replace(model, schema_version=2)
