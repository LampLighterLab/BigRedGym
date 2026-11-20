Goal: Define interchangeable, batch-aware intervention controllers for Go2Trot evaluation.
Status: Phase 4 approved; Phase 5 documentation and handoff drafted — 2026-11-19.
Open questions: Approve Phase 5; backend export scope and dependency lock compatibility remain execution gates.

This is the architecture supplement to `BigRedGym/docs/plans/intervention_testing_plan.md`. The executor should merge it there; Scaffold's write boundary prevents editing that product document. The approved goal remains in that document. No implementation is authorized by this supplement alone.

## 2. High-Level Architecture

### 2.a. Interfaces

#### Package boundary

```text
learning/intervention/
    interface.py
    plain.py
    q_intervention.py
    mppi.py
    cbf.py
    dynamics/
        interface.py
        warp.py
        mjx.py
    helpers/
        artifacts.py
        observations.py
        candidates.py
        objectives.py
        solvers.py
scripts/test_intervention.py
```

Paths above are relative to `BigRedGym/`. The tester accesses controllers only through their public API.

#### Common controller

```python
# interface.py
# Every controller accepts a batch of independent environments.
class Controller:
    def build(config: ControllerConfig, resources: Resources) -> None:
    def action(input: ControllerInput) -> ControllerOutput:
    def reset(env_ids) -> None:
    def close() -> None:

# Observations alone cannot restore a prediction world.
class ControllerInput:
    policy_obs: DeviceArray            # [B, O_pi]
    q_obs: DeviceArray | None          # [B, O_q]
    prediction_state: PredictionState | None

# Results remain on the device until reporting requests them.
class ControllerOutput:
    action: DeviceArray                # [B, A]
    diagnostics: Diagnostics           # Per environment
```

`build` checks artifact compatibility, allocates resources, and warms compiled functions. Loading and compilation are outside decision timing. `reset` affects only selected environment IDs; `close` releases owned prediction resources without closing the evaluator.

Plain, Q-selection, and CBF controllers support independent batched environments. Initial MPPI rejects `B > 1` explicitly. Sequential MPPI trials use the tester with `B = 1`; no hidden serialization occurs.

#### Implementations

```python
# plain.py
# Return the nominal policy action.
class PlainController(Controller):
    ...

# q_intervention.py
# Select each environment's action using its Q scores.
class QInterventionController(Controller):
    # max_Q, nearest_feasible, or sequential_rejection
    ...

# mppi.py
# Use pytorch-mppi and separate Warp prediction worlds.
class MPPIController(Controller):
    ...

# cbf.py
# Optimize the agreed return penalties with fixed-budget Adam.
class CBFController(Controller):
    ...
```

MPPI uses the released `pytorch-mppi` package, policy proposals, and a Q-based objective. Candidate trajectories are parallel prediction worlds, not independent evaluation environments. The precise objective and proposal settings must be explicit configuration, not hidden library defaults.

CBF uses released Optax Adam and supplied forward-mode gradients through MJX. QP, SQP, and general NLP are extension possibilities, not implementations in this plan. Soft penalties do not guarantee constraint satisfaction.

#### Artifacts and sampling

```python
# helpers/artifacts.py
# Each wrapper preserves the artifact's input conventions.
class NominalPolicy:
    def action(policy_obs: DeviceArray) -> DeviceArray: # [B,O_pi] -> [B,A]

class ActionValue:
    def predict(q_obs, action) -> DeviceArray:          # [B,O_q], [B,A] -> [B]

def load_resources(spec: ArtifactSpec) -> Resources:

# helpers/observations.py
# Build distinct network inputs from predicted state.
class ObservationAdapter:
    def policy_obs(state: PredictionState) -> DeviceArray: # [B,O_pi]
    def q_obs(state: PredictionState) -> DeviceArray:      # [B,O_q]

# helpers/candidates.py
# Sampling does not require every policy to be Gaussian.
class CandidateSource:
    def sample(obs, nominal_action, rng) -> DeviceArray:  # [B,K,A]
    def distance(actions, nominal_action) -> DeviceArray: # [B,K]
```

Loaders validate observation layout, normalization, action units, return conventions, and nominal-policy identity where available. Torch-to-JAX conversion supports named architectures with parity checks, not arbitrary Torch programs. The same abstract artifact contract can have Torch and JAX implementations; differentiable paths cannot silently cross frameworks and lose derivatives.

#### Dynamics

```python
# dynamics/interface.py
# Own separate worlds for candidate rollouts.
class RolloutModel:
    def begin(state: PredictionState, count: int) -> None:
    def step(actions: DeviceArray) -> PredictionBatch:
    def close() -> None:

# Predict one full control interval without changing the input state.
class DifferentiableModel:
    def predict(state: PredictionState, action: DeviceArray) -> Prediction:

# dynamics/warp.py
class WarpRolloutModel(RolloutModel):
    ...

# dynamics/mjx.py
class MJXModel(DifferentiableModel):
    ...
```

The Warp adapter maps prediction worlds to `pytorch-mppi`'s dynamics callback without mutating evaluation worlds. The MJX adapter initially uses the investigated model with unsupported cylinder-box collision pairs removed; this difference is recorded in provenance. Both reproduce action processing, the full control interval, and successor history. Model parameters include each environment's randomization. Different model shapes require separate compatible batches.

#### Objectives and solvers

```python
# helpers/objectives.py
# Conditions are independent of the optimizer.
class ReturnConditions:
    def evaluate(state, action) -> ConditionValues:

# Supply gradients without reverse-mode differentiation through MJX.
class SoftPenaltyObjective:
    def value_and_grad(action) -> tuple[DeviceArray, DeviceArray]:
    def evaluate(action) -> ObjectiveValues:

# Match pytorch-mppi's running and trajectory-terminal callbacks.
class MPPIObjective:
    def running_cost(state, action) -> DeviceArray:
    def terminal_cost(states, actions) -> DeviceArray:

# helpers/solvers.py
# A solver rejects problem types it does not support.
class Solver:
    def build(config: SolverConfig) -> None:
    def solve(problem: OptimizationProblem, initial_action) -> SolveResult:
    def reset(env_ids) -> None:

class OptaxSolver(Solver):
    ...
```

For each environment, `a0 = pi(s)`, `b = Q(s,a) - theta`, and `c = Q(F(s,a), pi(F(s,a))) - theta - (1-beta)*b`. The objective is `0.5*||a-a0||^2 + m_b*P_tau(b) + m_c*P_tau(c)`, with `P_tau(z) = tau*softplus(-z/tau)`. The two weights are independently configurable; beta is distinct from artifact discount. There are no implicit action bounds or projections.

Current observations stay fixed with respect to candidate action; successor observations receive the new action-history field. Optimization starts at the nominal action and resets moments each decision. Batched objectives and gradients remain independent: loss `[B]`, gradient `[B,A]`, with no batch averaging. Report nonfinite failures and any nominal fallback without calling the fallback safe.

Problem types distinguish unconstrained objectives from future constrained nonlinear and quadratic forms. Only the unconstrained supplied-gradient form is implemented now. Future solvers must advertise their required values and derivatives rather than changing the tester API.

#### Tester and evidence boundaries

```python
# scripts/test_intervention.py
# Own evaluation, reproducibility, timing, and reporting.
def run_experiment(config: ExperimentConfig) -> EvaluationReport:
```

The tester owns seeds, environment creation, reset delivery, artifact provenance, and reporting. It records task outcomes separately from Q residuals and reports per-environment failures and intervention magnitude/frequency.

The 50 ms target concerns a warmed single-robot controller decision, `B = 1`, not batched simulation. Batched evaluation reports throughput, latency, and memory without that bound. Actual hardware deployment is outside scope. GPU computation is required; scalar transfers and synchronization are measured separately, with no unsupported zero-transfer or hard real-time claim. Batched MJX performance remains to be measured.

### 2.b. Data structures

#### Dimensions and arrays

```python
B = independent evaluation environments
O_pi = policy observation size
O_q = Q observation size
A = action size                       # 12 for Go2Trot
K = candidate count
T = prediction horizon
```

Public APIs retain the B dimension even for one environment. Floating arrays reside on the selected GPU with declared dtype and framework. Environments do not share optimizer state, random streams, or selection results. Physical-model state is distinct from network observations.

#### Inputs and prediction state

```python
# interface.py
class ControllerInput:
    policy_obs: Array[B, O_pi]
    q_obs: Array[B, O_q] | None
    prediction_state: PredictionState | None

# dynamics/interface.py
# Store enough information to reproduce the next control interval.
class PredictionState:
    physical_state: PhysicalState
    task_state: TaskState
    model_parameters: ModelParameters

class PhysicalState:
    qpos: Array[B, NQ]
    qvel: Array[B, NV]
    extra: ModelSpecificState

class TaskState:
    previous_action: Array[B, A]
    command: Array[B, C]
    phase: Array[B, P]
    frequency: Array[B, F]
```

`extra` is a typed model-specific structure, not an unchecked dictionary. All fields describe the same decision instant. Current observations contain actual history, not the proposed action. Model parameters preserve per-environment randomization; shared constants are marked explicitly. Prediction never modifies the input or evaluation environment.

Policy and Q observations may have different layouts. They may share storage only when their specifications match. Observation adapters construct each input from predicted state; artifact wrappers own normalization. The physical model never reconstructs its state from policy observations.

#### Predictions

```python
# dynamics/interface.py
class Prediction:
    state: PredictionState
    policy_obs: Array[B, O_pi]
    q_obs: Array[B, O_q] | None
    terminated: BoolArray[B]

# Candidate fields carry a separate candidate dimension.
class PredictionBatch:
    state: CandidatePredictionState   # Fields start [B,K,...]
    policy_obs: Array[B, K, O_pi]
    q_obs: Array[B, K, O_q] | None
    terminated: BoolArray[B, K]
```

One prediction advances a full control interval including task history. Observation fields are built by adapters, not by physics-specific inference code. Terminal continuation follows an explicit objective/artifact convention; ordinary continuation after failure is not silently assumed.

#### Artifacts and candidates

```python
# helpers/artifacts.py
class ArtifactMetadata:
    identity: ArtifactIdentity
    observation_spec: ObservationSpec
    action_spec: ActionSpec
    return_spec: ReturnSpec | None
    nominal_policy_identity: ArtifactIdentity | None

# helpers/candidates.py
class CandidateBatch:
    actions: Array[B, K, A]
    scores: Array[B, K]
    distances: Array[B, K]
    valid: BoolArray[B, K]
```

Runs can select different Q_r' artifacts without training or controller changes. Each run selects Q, policy, threshold, and objective parameters. Loaders validate compatibility, including Q's policy association where available. CBF additionally requires a supported differentiable JAX artifact implementation. Live mid-episode artifact replacement is outside scope.

Candidate order is meaningful for sequential rejection. Each environment selects independently. Inclusion of the nominal action is explicit configuration.

#### Objective and optimizer state

```python
# helpers/objectives.py
class ConditionValues:
    current_margin: Array[B]           # b
    successor_margin: Array[B]         # h(next)
    transition_margin: Array[B]        # c

class ObjectiveValues:
    loss: Array[B]
    conditions: ConditionValues
    action_distance: Array[B]

# helpers/solvers.py
class UnconstrainedProblem:
    initial_action: Array[B, A]
    # evaluate(a) returns ObjectiveValues.
    # value_and_grad(a) returns loss[B], gradient[B,A].

class AdamState:
    first_moment: Array[B, A]
    second_moment: Array[B, A]
    update_count: IntArray[B]

class SolveResult:
    action: Array[B, A]
    values: ObjectiveValues
    finite: BoolArray[B]
    updates: IntArray[B]
```

Moments reset each decision. A fixed update budget is shared by the batch, but updates remain mathematically independent. Finite output does not establish condition satisfaction. Future QP/NLP problem types are separate; this implementation requires no unused constraint matrices or Hessians.

#### MPPI state

```python
# mppi.py
class MPPIState:
    planned_actions: Array[1, T, A]
    candidate_actions: Array[1, K, T, A]
    candidate_costs: Array[1, K]
    weights: Array[1, K]
```

The adapter converts these layouts to the installed library's callback layouts. MPPI rejects B > 1. K is prediction parallelism, not evaluation batching. Reset clears the prior plan and prediction history.

#### Results and diagnostics

```python
# interface.py
class ControllerOutput:
    action: Array[B, A]
    diagnostics: Diagnostics

class Diagnostics:
    finite: BoolArray[B]
    fallback_used: BoolArray[B]
    action_change_norm: Array[B]
    method: MethodDiagnostics
```

Q diagnostics include selected candidate/score and threshold satisfaction. CBF diagnostics include both residuals, objective, and update count. MPPI diagnostics include candidate costs and effective sample size. Method diagnostics are typed and device-resident; host timing/logging are separate. Batched throughput and single-robot decision latency are reported separately.

#### Runtime specifications — approved model-spec amendment

These are semantic contracts, not executable code embedded in artifacts. Versioned registered adapters supply values; a spec alone cannot infer fields or reconstruct a simulator.

```python
class FieldSpec:
    name: str
    shape: tuple                 # Per-environment shape; omit B
    dtype: str
    units: str
    frame: str
    ordering: tuple[str, ...]
    timing: str                  # Decision instant, previous action, etc.

class StateSpec:
    physical_fields: list[FieldSpec]
    task_fields: list[FieldSpec]
    parameter_fields: list[FieldSpec]
    shared_parameters: list[str] # All others carry B explicitly

class ObservationSpec:
    schema_id: str
    version: int
    fields: list[FieldSpec]      # Ordered network input blocks
    builder_id: str
    preprocessing_id: str       # Task scaling; not artifact normalization

class DynamicsSpec:
    schema_version: int
    adapter_id: str
    state_spec: StateSpec
    action_spec: ActionSpec
    output_fields: list[FieldSpec]
    control_interval_s: float
    simulation_step_s: float
    substeps: int
    capabilities: ModelCapabilities

class ModelCapabilities:
    framework: str
    device: str
    supports_batch: bool
    derivative_modes: tuple[str, ...] # E.g. forward-mode action derivatives

class ModelIdentity:
    asset_hashes: dict[str, str]
    resolved_config_hash: str
    compiled_model_hash: str
    parameter_snapshot_hash: str
    transformations: list[ModelTransformation]
```

These structures extend section 2.b. Model transformations record exact removed collision pairs and the originating model identity, not only free-text approximations. Numerical parameters and configuration values come from resolved runtime state, never stale task-class defaults. Builder IDs resolve through an explicit registry; unknown versions, unsupported fields, or unsupported derivative paths fail at build. Identical tensor widths do not imply semantic compatibility.

```python
# Build-time flow, before controller warm-up.
adapter = model_adapters.resolve(config.model_adapter_id)
runtime_description = adapter.describe(live_env)
snapshot = adapter.capture(live_env)
spec = validate_runtime_description(runtime_description, snapshot)
q_builder = observation_builders.resolve(Q.observation_spec)
policy_builder = observation_builders.resolve(policy.observation_spec)
validate_actions_and_timing(spec, live_env, policy, Q)
validate_required_fields(spec, q_builder, policy_builder)
validate_derivative_path(controller, adapter, q_builder, policy, Q)
model = adapter.build_prediction_model(spec, snapshot)
```

Runtime capture refreshes changing state and realized parameters after resets. Field shape, units, frames, ordering, and timing are checked at the adapter boundary. Live task scaling and artifact statistical normalization are distinct operations, applied exactly once. Future Q observation schemas select builders; new unsupported features need registered implementation, not guessed inputs. Existing artifacts use versioned legacy mappings.

**Read-only source verification, 2026-11-19:**

| Required data | Runtime source | Limitation |
|---|---|---|
| Control interval and substeps | `gym/utils/task_registry.py:set_control_and_sim_dt`; `env.dt`, resolved `cfg.control.ctrl_dt/decimation`, `cfg.sim_dt` | Read resolved values rather than defaults. |
| Actions and PD | `gym/envs/base/task_skeleton.py:set_states`; `gym/envs/base/legged_robot.py:_compute_torques/_init_buffers` | Capture scales, default positions, realized p/d gains, velocity targets, feedforward terms and torque limits; action width is not native MuJoCo nu. |
| Realized domain parameters | `gym/envs/base/sim_backend.py` domain properties; `domain_randomization.py:DomainRandomizer` | Public masses/inertias/friction and task gain tensors exist, but complete native parameter export is not public. |
| Native model dimensions and state | `mujoco_backend_base.py:_configure_model`; `mujoco_warp_backend.py:_sync_assembled_states`; CPU backend native data | nq/nv/native qpos/qvel and model arrays currently require private backend access. Base `_mjm` alone misses realized Warp randomization. |
| History and phase | `fixed_robot.py:_post_decimation_step`; `go2/go2trot.py` buffers and `_advance_phase` | Capture actual target history, commands, phase and frequency; existing capture_state is incomplete. |
| Q observations | `learning/offline/contracts.py:PolicySpec`; `learning/offline/q_artifact.py` writers and predict wrappers | Artifacts contain ordered names/dimensions/scales and policy identity; units, frames and temporal formulas still need a registered legacy builder. |
| Model construction | `gym/envs/base/mujoco_backend_base.py:_load_model/_configure_model` | No existing transformation-provenance manifest; the adapter must record modifications when applying them. |

Conclusion: most required values are available at runtime, but current public APIs do not provide a complete portable export. Specs make these requirements checkable; they do not by themselves close the export gap. Source inspection is not an executed parity verification. E3 must resolve the export boundary explicitly before implementation; do not claim that the current public API can load every field automatically.

### 2.c. Pseudo code

#### Environment batch and evaluation

The evaluation environment already owns B parallel robot instances. Its environment ordering is the controller's ordering: observations [B,O_pi] and [B,O_q] produce actions [B,A], passed directly to env.step. No extra singleton axis or per-environment controller loop is added. capture_controller_input wraps/adapts existing batched tensors and separately captures prediction state. Initial MPPI requires env.num_envs == 1; its K prediction worlds are separate.

```python
def run_experiment(config):
    # Load artifacts and check their observation/action conventions.
    resources = load_resources(config.artifacts)
    env = build_evaluation_environment(config)
    controller = build_controller(config.method)

    try:
        # Reject unsupported batch sizes before allocating prediction worlds.
        controller.build(config.controller, resources)
        warm_up_without_advancing_evaluation(controller, env)

        for trial in config.trials:
            env.reset(trial.seed)
            controller.reset(all_env_ids)

            while trial.has_remaining_steps():
                # Inputs describe the same decision instant for all B robots.
                inputs = capture_controller_input(env, resources)
                output = controller.action(inputs)

                # Preserve pre-reset outcomes for terminal reporting.
                transition = env.step(output.action)
                record_device_results(output, transition)
                controller.reset(transition.reset_env_ids)

            write_trial_metrics_and_provenance()
    finally:
        controller.close()
        env.close()
```

Single-robot timing measures synchronized completion of the controller decision separately from environment stepping and logging. Batched evaluation measures aggregate throughput without imposing 50 ms per batch.

#### Plain and Q controllers

```python
def plain_action(inputs):
    return policy.action(inputs.policy_obs)

def q_action(inputs):
    nominal = policy.action(inputs.policy_obs)
    candidates = candidate_source.sample(inputs.policy_obs, nominal, rng)

    # Score each environment's candidates against its own Q observation.
    scores = score_candidates(Q, inputs.q_obs, candidates)  # [B,K]
    valid = finite(candidates, scores)

    if mode == "max_Q":
        selected = highest_score_per_environment(scores, valid)
    elif mode == "nearest_feasible":
        feasible = valid & (scores >= threshold)
        selected = nearest_feasible_else_highest_score(
            candidates, nominal, scores, feasible, valid
        )
    elif mode == "sequential_rejection":
        feasible = valid & (scores >= threshold)
        selected = first_feasible_else_highest_score(scores, feasible, valid)

    # No valid candidate is an explicit failure, not an arbitrary index.
    return finish_selection(selected, nominal, diagnostics)
```

Nominal inclusion and candidate order follow configuration. Any configured nominal fallback is recorded and is not described as safe.

#### CBF soft penalties

```python
def cbf_action(inputs):
    nominal = policy.action(inputs.policy_obs)
    action = nominal
    optimizer_state = initialize_adam_per_environment(action)
    # Current observations stay fixed as candidate actions change.
    problem = make_problem(inputs, nominal, objective_config)

    # Compile this fixed loop; environments remain independent.
    for update in range(config.updates):
        loss, gradient = problem.value_and_grad(action)
        action, optimizer_state = adam_update(action, gradient, optimizer_state)

    values = problem.evaluate(action)
    return finish_with_finiteness_check(action, nominal, values)

def evaluate_objective(inputs, nominal, action):
    current_q = Q.predict(inputs.q_obs, action)
    # Advance physics and history over one complete control interval.
    prediction = model.predict(inputs.prediction_state, action)
    next_policy_obs = observations.policy_obs(prediction.state)
    next_q_obs = observations.q_obs(prediction.state)
    next_q = evaluate_continuation(
        prediction.terminated, next_policy_obs, next_q_obs
    )

    b = current_q - threshold
    h_next = next_q - threshold
    c = h_next - (1 - beta) * b
    loss = (
        0.5 * squared_action_distance(action, nominal)
        + m_b * softplus_penalty(b, tau)
        + m_c * softplus_penalty(c, tau)
    )
    return loss, b, c, h_next
```

evaluate_continuation applies the declared terminal convention rather than silently continuing the ordinary policy after failure. Forward-mode differentiation supplies action gradients through the full objective. There is no batch averaging, implicit clipping, projection, or outer SQP loop.

#### MPPI

```python
def mppi_action(inputs):
    require(batch_size(inputs) == 1)
    # Reset candidate worlds from the current evaluation state.
    rollout_model.begin(inputs.prediction_state, config.candidates)
    # The library owns sampling, trajectory weighting, and plan updates.
    action = mppi.command(encode_prediction_input(inputs))
    return action_with_device_diagnostics(action)

def mppi_dynamics(state, action):
    # Preserve candidate state and history through the rollout.
    prediction = rollout_model.step(action)
    return encode_prediction_output(prediction)

def policy_proposal(predicted_state):
    policy_obs = observations.policy_obs(predicted_state)
    return policy.action(policy_obs)

def terminal_cost(predicted_trajectories, actions):
    return objective.terminal_cost(predicted_trajectories, actions)
```

Running-cost and policy-proposal callbacks are registered during build. The adapter maps the library's callback state to the corresponding prediction worlds; proposal rollouts must not corrupt candidate rollout state. Terminal costs use configured Q continuation and terminal handling. Prediction worlds never advance the evaluator, and reset clears the cached plan.

## 3. Refined steps — DRAFT

Paths below are relative to BigRedGym unless explicitly workspace-relative. These are executor instructions, not operations performed by Scaffold.

### 3.a. Setup

1. Recheck current source against the approved interfaces, including artifact loaders, task observation/history construction, Warp snapshots, and investigation scripts. Read repository guidance and the backend, RL, environment, and testing skills. Preserve unrelated changes. Reuse narrow existing contracts; do not copy task-coupled investigation code wholesale.
2. Establish one reproducible policy/Q/model fixture from the investigations, with hashes and terminal conventions. Confirm which existing Q formats the first release must load; architecture conversion is format-specific, not arbitrary-model support. Treat Adam K=2, lr=0.03, m_b=m_c=10, beta=0.9, tau=0.1 as a provisional example configuration, not universal tuning. Threshold is explicitly supplied or derived by a documented calibration run, never silently recomputed from evaluation outcomes.
3. Resolve the released-package stack in an isolated environment before altering the product lock. Investigate pytorch-mppi 0.9.1, Optax 0.2.9, JAX/JAXlib 0.9.2 and matching CUDA plugins, and MJX 3.11.0 against the product's Torch, MuJoCo, and Warp pins. Compare the full dependency delta, including CUDA wheels; prior coexistence smoke tests do not establish lock compatibility. Do not install MPPI's test extra or incompatible MJX Warp extras. No QP dependency is needed.

Dependency integration is a gate: if resolution requires changing existing core pins, present that conflict for approval rather than silently upgrading them. Proposed optional extra name `intervention` and initial supported Q-format list need confirmation before editing dependencies/loaders.

Approved scope clarification: use the optional `intervention` extra and support height, angular-velocity, and contact-force Q formats initially. Future Qs may use different observation schemas. Implement the runtime specification amendment above, with three-format loader/observation tests. The previous setup-choice question is resolved.

Additional E1/E3 verification requirement: compare adapter-exported runtime values against the live environment, including two environments with deliberately distinct masses/friction/gains and a reset of only one environment. Verify ordered live observations against the task's own construction and predicted observations against a matched one-step transition. Mutate a required field/schema version or remove a capability and assert an explicit build failure. Compare asset/config/model/parameter hashes and transformation records across save/load. Full native export and contact warm-start requirements remain an explicit integration boundary, not fields to silently omit.

### 3.b. Edit steps

#### E1. Public contracts and artifact adapters

Purpose: establish batch-first, framework-explicit contracts and loadable artifacts before controllers depend on them.

- New: `learning/intervention/__init__.py`, `learning/intervention/interface.py`.
- New: `learning/intervention/helpers/__init__.py`, `helpers/artifacts.py`, `helpers/observations.py`, `helpers/candidates.py` under `learning/intervention/`.
- Impact: separate policy observations, Q observations, and complete prediction state, preserving environment order.
- Impact: wrap existing policy/Q loaders with metadata checks and supported Torch/JAX conversions, keeping artifact-owned normalization.
- Impact: provide reproducible per-environment candidate streams and explicit candidate ordering/nominal inclusion.

#### E2. Plain and Q controllers

Purpose: make the shared API operational without a prediction model.

- New: `learning/intervention/plain.py`, `learning/intervention/q_intervention.py`.
- Impact: implement plain inference, max_Q, nearest-feasible threshold, and sequential-rejection threshold over [B,K,A] candidates.
- Impact: preserve independent per-environment selection, all-invalid handling, and reset behavior.

#### E3. Prediction adapters

Purpose: supply independent Warp rollout worlds and differentiable MJX one-interval prediction.

- New: `learning/intervention/dynamics/__init__.py`, `dynamics/interface.py`, `dynamics/warp.py`, `dynamics/mjx.py` under `learning/intervention/`.
- Impact: capture state and physical parameters without mutating evaluation worlds and reproduce PD/action scaling, torque clipping, interval length, and history updates.
- Impact: make the MJX collision-pair modification explicit and reproducible in model provenance; leave the evaluation model unchanged.
- Impact: support compatible batched MJX state/parameters and separate MPPI candidate/proposal worlds.

No product-backend edit is assumed. If a required snapshot or device-resident API cannot be implemented through existing public contracts, identify the exact backend files and obtain a scoped plan amendment before modifying them. Do not silently port temporary investigation backend patches.

#### E4. Return objective and Adam controller

Purpose: implement the approved unconstrained objective with replaceable model and optimizer interfaces.

- New: `learning/intervention/helpers/objectives.py`, `learning/intervention/helpers/solvers.py`, `learning/intervention/cbf.py`.
- Impact: implement independent b/c penalties, explicit terminal continuation, forward-mode gradients, and fixed-budget Optax Adam.
- Impact: keep current Q observations fixed while updating successor history, with no batch loss averaging or implicit bounds.
- Impact: report residuals, loss, numerical failures, and configured fallback per environment; implement no QP/SQP solver.

#### E5. MPPI integration

Purpose: provide functional single-environment MPPI through the released library.

- New: `learning/intervention/mppi.py`.
- Modified: `learning/intervention/helpers/objectives.py` to add running/terminal cost callbacks.
- Impact: integrate policy proposals, candidate physics rollouts, Q evaluation, library plan updates, and effective-sample-size diagnostics.
- Impact: reject evaluation B > 1, reset cached plans, and prevent proposal/candidate world interference.
- Impact: expose objective, temperature, sampling, and horizon settings without claiming optimal tuning or real-time performance.

#### E6. Tester and dependency declarations

Purpose: run reproducible headless experiments solely through the controller API.

- New: `scripts/test_intervention.py`.
- Modified: `pyproject.toml`, `uv.lock`, only after the dependency gate passes.
- Impact: expose method/artifact selection, batch size, seeds, explicit threshold, and method-specific settings with validated resolved configuration.
- Impact: retain pre-reset outcomes, deliver partial resets, and report task metrics separately from predicted Q residuals.
- Impact: record artifact/model hashes, collision differences, configuration, versions, nondeterminism, and timing boundaries.
- Impact: separate B=1 warmed decision latency from batched throughput and keep logging transfers outside the primary timing boundary.

#### E7. Regression coverage

Purpose: protect the architecture and bugs discovered during investigations.

- New colocated tests: `learning/intervention/test_contracts.py`, `test_q_intervention.py`, `test_objectives.py`, `test_solvers.py`.
- New integration tests: `tests/unit_tests/test_intervention_prediction.py`, `tests/unit_tests/test_intervention_evaluation.py`.
- Impact: portable tests use small analytic fixtures; GPU integration tests use explicit optional-dependency/CUDA markers and distinguish skips from execution.
- Impact: tests cover observation history, artifact parity, derivative composition, batch independence, partial reset, terminal handling, and MPPI B > 1 rejection.

No deleted files are planned. Documentation edits are deferred to Phase 5 rather than silently included here.

### 3.c. Build and dependency verification

Run from BigRedGym. Dependency lock generation is an intentional, reviewed change; subsequent syncs and commands use --frozen. Proposed installation is `uv sync --frozen --extra gpu --extra intervention` after the extra is approved and locked.

- Build scope: Q2 Python package and new intervention module; released binary wheels for supported dependencies, no planned native source builds.
- Run `uv build --no-sources` using the locked environment's established project build procedure; if this differs from current CI, follow the verified CI command and record it.
- Run Ruff formatting on touched Python files and `uv run --frozen ruff check .`.
- Run tests serially without pytest-xdist; allow only one GPU-heavy process at a time. Do not launch parallel JAX compilations or simultaneous performance trials. Disable JAX bulk GPU preallocation for coexistence as in the investigations. Stop on unexpected source compilation or memory pressure rather than increasing worker counts.

### 3.d. Verification — three gates

1. **Portable contract gate.** Run `uv run --frozen python -m pytest learning/intervention -q`, then the default unit suite and relevant colocated suites. Expected: analytic penalty/gradient signs, threshold selection, missing/incompatible artifact rejection, and per-environment independence pass. Compare B=3 against three B=1 decisions with matched streams and fixtures; permute batch order and reset one row to detect cross-environment leakage. Optional GPU tests skipped here do not count as GPU evidence.
2. **GPU prediction and composition gate.** Run the two new integration test files explicitly on the GPU-enabled environment with small B=1 and B=3 fixtures. Expected: supported Torch/JAX artifact parity, full-interval state/observation parity within declared dtype-specific tolerances, finite-difference agreement away from contact discontinuities, and correct current-versus-successor action history. Verify distinct per-environment physical parameters, terminal-versus-timeout behavior, partial resets, and immutable evaluation worlds. MPPI must reject B>1 and show valid B=1 policy/Q/physics integration. Establish tolerances from the documented fixture evidence, not by relaxing failing assertions.
3. **Functional and performance gate.** Run the tester headlessly for plain, all three Q modes, CBF, and MPPI on matched seeds/artifacts. Use B=1 for all methods and a modest B>1 for non-MPPI methods; measure a small batch-size sweep sequentially. Expected: reproducible provenance, complete metrics, no hidden state mixing, and explicit failures/fallbacks. Profile warmed full controller decisions and report transfers/synchronization separately. Measure the selected Adam configuration against the 50 ms B=1 target using p50/p95/max and exceedance count; this is measured evidence, not a hard guarantee or whole hardware-loop timing. Report batch throughput/memory with no 50 ms batch limit. MPPI is functional-only. Improving Q scores is not an acceptance requirement for physical safety or learning quality.

Final gate commands include `uv run --frozen python -m pytest -q`, `uv run --frozen python -m pytest gym -q`, and `uv run --frozen python -m pytest learning -q`, plus the targeted GPU executions above. Record executed/skipped scope and preserve raw timing/profiling evidence outside tracked large files.

## 4. Review — proposed resolutions

### 4.a. Integration boundaries

**Native export is a real prerequisite, not merely metadata.** E3 cannot promise a complete adapter using current public APIs. First enumerate required native state/parameters, including solver warm-start data where relevant, and identify a narrow read-only export boundary. If backend edits are needed, return exact paths and signatures for approval before proceeding. Never silently reconstruct a randomized world from the base model. State explicitly whether a snapshot supports matched prediction or exact continuation; do not equate them.

**Bind model context explicitly.** Controller.build(config, resources) must receive the validated runtime DynamicsSpec, model identity, model factory, and observation builders through Resources. The tester captures these after environment creation and validation. Artifact loading can occur before environment creation, but model binding and controller compilation cannot. No controller reaches into a hidden global task.

**GPU and CPU checks remain separate.** Portable tests validate analytic contracts with lightweight fixtures. GPU integration is required for MJX/Warp execution, artifact conversion, and performance claims. Released-package coexistence in temporary investigations does not replace a reviewed product-lock resolution.

### 4.b. Observation and artifact correctness

**Distinguish state fields from observable features.** A predictor may need position/velocity, while a Q may additionally require a contact-force output evaluated at a specific instant. DynamicsSpec must declare those output semantics. A same-named field with different frame, timing, aggregation, or units is incompatible until an explicit conversion exists. Declare observation-noise behavior for live inference and prediction rather than introducing stochastic noise into CBF gradients implicitly.

**Preserve complete dependencies of the derivative.** CBF gradients include both the action-conditioned current Q and successor physics/history/policy/Q chain. Current observation inputs remain constant; successor previous-action fields depend on the candidate. Registered JAX builders must preserve these dependencies, not detach them through Torch conversion. Unsupported derivative paths fail at build.

**Policy association is an experimental distinction.** Check the Q artifact's recorded behavior-policy identity. Default to rejecting a mismatch; allow an explicit, recorded experimental override rather than implying the Q now estimates the newly selected policy. Deterministic-mean continuation versus sampled-policy training must also be recorded. Existing height/angular/contact adapters preserve their own return and terminal conventions without adding reward-specific controller branches.

### 4.c. Batch, terminal, and failure boundaries

**Reset and RNG independence.** Stable environment IDs identify random streams and controller state; batch permutation must permute those IDs as well. Reset only affected rows. Warm-up must not consume evaluation random streams or leave a cached MPPI plan. Per-environment failures must not corrupt otherwise valid rows.

**Terminal prediction is not auto-reset prediction.** The tester preserves the pre-reset successor and distinguishes true termination from timeout. Prediction worlds do not silently jump to reset states. Q/MPPI terminal values use explicit artifact conventions; a terminal condition may be nondifferentiable, so no smoothness or safety guarantee is implied. Long MPPI rollouts stop or absorb terminated candidates according to the declared objective.

**Nonfinite and unsatisfied are different outcomes.** Finite negative b/c is a measured violation, not a numerical failure or reason to silently revert. Detect nonfinite values/gradients throughout Adam updates; retain a per-row failure flag, prevent contaminated state from propagating, and apply the explicit failure policy at output. Do not call nominal fallback safe. Q selection rejects invalid candidates and handles an all-invalid row explicitly. MPPI checks finite costs, usable weights, and final action; ESS near one is reported, not automatically treated as failure.

### 4.d. MPPI library and model lifecycle

**Do not assume callback order.** The stateful Warp adapter must satisfy pytorch-mppi's callback-state semantics. Test that the encoded state matches the owned world at each step; repeated evaluations and policy-proposal rollouts cannot reuse stale world state. Separate or restore proposal and candidate worlds as required. Declare whether command evaluation shifts the plan and ensure reset clears it. B > 1 remains an explicit error, not hidden serialization.

**Clean up partial construction.** Resource owners release models and GPU buffers if build or warm-up fails. Cleanup must tolerate partially initialized objects and must never close a borrowed evaluation environment. Repeated trials cannot retain stale model parameters, plans, or diagnostics from earlier trials.

### 4.e. Timing and scientific evidence

**Measure the useful output boundary.** For B=1 latency, include live input preparation needed by the controller, framework handoffs, nominal inference, optimization, and the conversion of the resulting action into the evaluator/actuator-facing device format. Exclude initialization, compilation, environment advance, and reporting explicitly. Report any narrower kernel-only timing separately. The 50 ms target is not a 50 Hz deadline: 50 Hz is 20 ms. No actual hardware-loop deadline is certified by these simulation measurements.

**Tune and evaluate separately.** Example Adam settings are configurable and not universal defaults justified for every Q. Calibrate thresholds independently of evaluation outcomes. Candidate score improvements and Q-set occupancy are not realized reward estimates or safety certificates. Report physical outcomes, task tracking, intervention magnitude, and predicted residuals separately; record model mismatch and out-of-distribution limitations.

**Use evidence at its actual scope.** K=2 investigation timings and three-seed behavioral results motivate implementation, not blanket latency or efficacy claims. Re-time the final selected configuration. No batch-size speedup, zero host traffic, exact simulator parity, or validated action trust region is assumed.

### 4.f. Review disposition

The architecture is implementable in stages, subject to the native-export and dependency gates. Proposed review resolutions above clarify existing interfaces rather than adding QP/SQP, training, multi-environment MPPI, or hardware deployment. Approve these resolutions before Phase 5. The exporter signature/path decision remains an explicit implementation-preparation gate; discovery of a broader backend change requires plan amendment.

Phase 4 resolutions approved by the user. The remaining gates above are execution prerequisites, not unresolved architecture approval.

## 5. Documentation and executor handoff — DRAFT

### 5.a. Executor working rules

- The executor prioritizes editing, auditing, and running implementation and test code itself. It owns review of test logic and interpretation of results; delegation does not replace these responsibilities.
- If delegation is needed, use the user's requested model: `opencode-go/dp v4.1 flash`. Resolve that label with the available-model catalog before spawning; do not guess a provider/model ID or silently substitute another model. Ask the user if the requested model cannot be resolved.
- Add no new todo lines without explicit user approval, including `.opencode/workspace/todos.md` and any other task checklist. Journal/documentation updates do not imply permission to create todos.

### 5.b. Plan consolidation and journal

- Merge this workspace architecture supplement into `BigRedGym/docs/plans/intervention_testing_plan.md`, preserving the approved Phase 1 and linking the investigation reports under `docs/plans/supplements/`. Resolve stale status text in the original plan; preserve investigation evidence and its limitations rather than treating research scripts as production code.
- After execution, write one plan-action-cycle result entry in `BigRedGym/docs/journal.md`, following the dev-journal skill. Record scope, dependency/export gate decisions, executed and skipped tests, GPU/performance evidence, limitations, and a link to the product plan. Do not add todos as a side effect.
- Record completion in the product plan's status; do not move the plan away from its supplement links. Keep each committed document below the repository's 100 KB limit and raw traces/recordings outside tracked documentation.

### 5.c. User and developer documentation

- Update `BigRedGym/genAI_skills/README_MUJOCO.md` with the approved optional-extra installation, dependency coexistence limits, MJX collision approximation, single-environment MPPI restriction, and measured validation scope.
- Add `BigRedGym/docs/intervention_testing.md` describing CLI examples, artifact selection, observation/dynamics specs and builder registration, all controller modes, batch shapes, reset/terminal conventions, model provenance, diagnostics, and the distinction between Q residuals and physical outcomes. Include B=1 latency versus batch-throughput examples using the final implemented CLI, not invented options.
- Update `BigRedGym/tests/TEST_CATALOG.md` for the new portable and GPU tests, including their oracles and what skipped tests cannot establish. Link the new usage guide from the relevant README section without duplicating its full contents.

### 5.d. Matching skill updates

- Update `BigRedGym/genAI_skills/.agents/skills/q2-offline-reward-development/SKILL.md` for the intervention-facing artifact/observation contract and supported Q loaders, keeping intervention evaluation separate from Q training.
- Update `BigRedGym/genAI_skills/.agents/skills/q2-backend-development/SKILL.md` for the final native export boundary, prediction-state requirements, model capability/provenance checks, and any approved backend API change.
- Update `BigRedGym/genAI_skills/.agents/skills/q2-testing-and-debugging/SKILL.md` and `q2-train-and-evaluate/SKILL.md` under the same skills root with the final test/evaluation entry points and evidence boundaries. Verify existing skill paths before editing; update the environment skill if the dependency installation workflow changes.

Phase 5 approval completes planning, not execution authorization. The executor still observes the workspace's edit/trial/discussion gates and the explicit dependency/export approval gates in this plan.
