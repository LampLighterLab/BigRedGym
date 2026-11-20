"""Versioned runtime contracts; tensor width alone is not compatibility."""

from dataclasses import dataclass
from math import isclose, prod
from typing import Callable


@dataclass(frozen=True)
class FieldSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str
    units: str
    frame: str
    ordering: tuple[str, ...]
    timing: str

    def __post_init__(self):
        if not all((self.name, self.dtype, self.units, self.frame, self.timing)):
            raise ValueError("field semantics must be explicit")
        if any(n < 0 for n in self.shape):
            raise ValueError("field dimensions cannot be negative")


@dataclass(frozen=True)
class ActionSpec:
    schema_id: str
    fields: tuple[FieldSpec, ...]
    scale: tuple[float, ...]

    @property
    def size(self) -> int:
        return sum(prod(f.shape) for f in self.fields)

    def __post_init__(self):
        if len(self.scale) != self.size or any(s <= 0 for s in self.scale):
            raise ValueError("action scale must be positive and match action width")


@dataclass(frozen=True)
class StateSpec:
    physical_fields: tuple[FieldSpec, ...]
    task_fields: tuple[FieldSpec, ...]
    parameter_fields: tuple[FieldSpec, ...]
    shared_parameters: tuple[str, ...] = ()

    def __post_init__(self):
        fields = self.physical_fields + self.task_fields + self.parameter_fields
        names = [f.name for f in fields]
        if len(names) != len(set(names)):
            raise ValueError("state field names must be unique")
        if not set(self.shared_parameters) <= {f.name for f in self.parameter_fields}:
            raise ValueError("only parameter fields may be shared")


@dataclass(frozen=True)
class ObservationSpec:
    schema_id: str
    version: int
    fields: tuple[FieldSpec, ...]
    builder_id: str
    preprocessing_id: str

    @property
    def size(self) -> int:
        return sum(prod(f.shape) for f in self.fields)


@dataclass(frozen=True)
class ModelCapabilities:
    framework: str
    device: str
    supports_batch: bool
    derivative_modes: tuple[str, ...]


@dataclass(frozen=True)
class DynamicsSpec:
    schema_version: int
    adapter_id: str
    state_spec: StateSpec
    action_spec: ActionSpec
    output_fields: tuple[FieldSpec, ...]
    control_interval_s: float
    simulation_step_s: float
    substeps: int
    capabilities: ModelCapabilities

    def __post_init__(self):
        if self.schema_version != 1:
            raise ValueError("unsupported dynamics schema version")
        if self.substeps < 1 or self.simulation_step_s <= 0:
            raise ValueError("prediction timing must be positive")
        if not isclose(
            self.control_interval_s,
            self.simulation_step_s * self.substeps,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError("prediction must span one full control interval")


@dataclass(frozen=True)
class ModelTransformation:
    kind: str
    source_model_hash: str
    removed_collision_pairs: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class ModelIdentity:
    asset_hashes: tuple[tuple[str, str], ...]
    resolved_config_hash: str
    compiled_model_hash: str
    parameter_snapshot_hash: str
    transformations: tuple[ModelTransformation, ...]


@dataclass(frozen=True)
class ObservationBuilder:
    spec: ObservationSpec
    required_fields: tuple[FieldSpec, ...]
    framework: str
    derivative_modes: tuple[str, ...]
    from_live: Callable
    from_prediction: Callable


class ObservationRegistry:
    def __init__(self):
        self._builders: dict[tuple[str, int, str], ObservationBuilder] = {}

    def register(self, builder: ObservationBuilder) -> None:
        key = (builder.spec.builder_id, builder.spec.version, builder.framework)
        if key in self._builders:
            raise ValueError(f"observation builder already registered: {key}")
        self._builders[key] = builder

    def resolve(self, spec: ObservationSpec, framework: str) -> ObservationBuilder:
        key = (spec.builder_id, spec.version, framework)
        if key not in self._builders:
            raise ValueError(f"unknown observation builder: {key}")
        builder = self._builders[key]
        if builder.spec != spec:
            raise ValueError("observation semantics do not match registered builder")
        return builder


def validate_prediction_builder(
    model: DynamicsSpec,
    builder: ObservationBuilder,
    *,
    batch_size: int,
    require_forward_derivatives: bool,
) -> None:
    if batch_size < 1 or (batch_size > 1 and not model.capabilities.supports_batch):
        raise ValueError("prediction model does not support this evaluation batch")
    if model.capabilities.framework != builder.framework:
        raise ValueError("prediction and observation framework mismatch")
    available = {field.name: field for field in model.output_fields}
    for required in builder.required_fields:
        if available.get(required.name) != required:
            raise ValueError(
                f"missing or incompatible prediction field: {required.name}"
            )
    if require_forward_derivatives and (
        "forward" not in model.capabilities.derivative_modes
        or "forward" not in builder.derivative_modes
    ):
        raise ValueError("prediction observation path lacks forward derivatives")
