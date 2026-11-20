# Headless intervention evaluation

### MJX prediction settings

The CBF predictor defaults to `MJXPredictionConfig(dtype="float32",
solver_tolerance=None)`. `None` inherits the generated model's tolerance; explicit
values must be positive and finite. The tester exposes `--mjx-dtype float64` to
override the precision default and
`--mjx-solver-tolerance <value>` (an absolute value, not a multiplier).
Resolved values are recorded in provenance and incorporated into model identity.

These settings change only the CBF prediction model, never the evaluator.
Float32 applies to physics model/data, captured state, prediction actions and
observation reconstruction; policy/Q evaluation and Adam stay float64, so JAX
x64 is still required for the controller. Dtype conversion retains the full
forward derivative chain. Looser tolerance or lower precision may change
predicted contacts, gradients and action choices. Float32 became the default on
2026-11-20 following the [two-config study](plans/supplements/intervention_testing/cbf_model_variants.md),
not a universal accuracy/safety guarantee. Solver tolerance still inherits the
model (1e-8 in that study); it was not loosened. Historical float64 timing and
outcome reproductions must explicitly select float64. Solver type, iteration
limits, line-search settings, timestep
and collision approximation are unchanged by these two options.

This runner compares controllers on Go2Trot without training a policy or Q.
It loads a policy checkpoint and, for intervention, a saved Q directory.
The initial model-based implementations require an NVIDIA GPU. This is a
simulation experiment, not a hardware deployment or a safety guarantee.

Numerical failures stop before stepping by default and leave `failure.json` with
the affected environment IDs. With explicit nominal fallback, invalid numerical
diagnostics are JSON `null`; inspect the per-environment `finite` flags rather
than treating those values as zero or a satisfied constraint.

Reproducibility means recorded artifacts, configuration and independent seeded
random streams, not guaranteed bitwise Warp trajectories. Two independent
10-step, B=3 max-Q runs selected identical candidate indices but differed by up
to `1.74e-5` in action components after physics evolution. CPU runner and isolated
sampling tests separately check exact repeatability.

## Environment and command

Use the independent [simulation environment](../environments/simulation/README.md).
Commands below run from the product root:

```bash
uv sync --project environments/simulation --frozen
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation --frozen \
  python scripts/test_intervention.py \
  --method nearest_feasible --policy /path/to/model.pt \
  --q-artifact /path/to/q-directory --threshold=-5 \
  --batch-size 16 --steps 100 --seed 17 --output /path/to/new-results
```

The threshold above is an example, not a recommended setting. Choose thresholds
and tuning parameters on separate calibration data, not the evaluation runs.
`--help` lists all options. Existing output directories are never overwritten.

| Method | Behavior | Evaluator batch |
|---|---|---|
| `plain` | Nominal policy mean | B ≥ 1 |
| `max_Q` | Highest Q among Gaussian samples | B ≥ 1 |
| `nearest_feasible` | Closest feasible sample, including the mean | B ≥ 1 |
| `sequential_rejection` | First feasible Gaussian sample | B ≥ 1 |
| `cbf` | Fixed-budget Adam on two smooth penalties | B ≥ 1 |
| `mppi` | Released pytorch-mppi with separate Warp rollout worlds | **B = 1** |

Both threshold methods fall back to the highest valid Q when no candidate meets
the threshold. Distances are standardized by policy sampling scale. Rejection
and max-Q do not prepend the mean. Nonfinite candidates are excluded; an entirely
invalid candidate set is a numerical failure, not a feasible action.

MPPI rejects B > 1 rather than silently serializing it. Its K candidate worlds
and policy-proposal worlds are separate from the evaluator. Run independent
trials sequentially. The initial objective combines discounted nominal-action
tracking and negative terminal Q; it does **not** reconstruct the reward that
trained Q. Temperature, noise, horizon and tracking weight are explicit options.
Low effective sample size is reported, not treated as numerical failure.

Plain evaluation needs `--policy-spec` (a PolicySpec JSON) unless a matching Q
supplies that metadata. Policy hash mismatch with Q is rejected unless explicitly
allowed with `--allow-policy-mismatch`; a different policy still needs its own
correct specification. Height, angular-velocity and contact-force Q formats are
supported. Selecting an artifact happens between runs, not during an episode.

## Controller API and dimensions

`learning/intervention/` contains `interface.py`, `plain.py`,
`q_intervention.py`, `mppi.py`, `cbf.py`, `dynamics/` and `helpers/`.

Construct a controller, call `build(config, resources)`, optionally
`warmup(inputs)`, then `action(inputs)`. Call `reset(stable_env_ids)` after
selected environment resets and `close()` at shutdown. The tester owns the
environment; prediction models own only their separate prediction resources.
Warmup preserves sampling streams and MPPI plans. Stable IDs identify independent
Q candidate streams; partial reset does not reseed other environments.

The environment already contains B worlds. There is no additional singleton
environment dimension:

- `policy_obs`: `[B, O_pi]`.
- `q_obs`: `[B, O_q]`, separate from policy input; absent when unused.
- `prediction_state`: native physical state, task history and realized parameters,
  not an actor observation vector.
- Returned actions: `[B, A]` (A = 12 for Go2Trot).
- Diagnostics: leading B; Q candidates `[B, K, A]`, scores `[B, K]`.
- CBF objectives, residuals and finite flags: `[B]`; gradients `[B, A]`.

Actions are normalized joint-position offsets, not motor torques. The task applies
scaling, default posture, PD control and torque limits. The optimizer does not
silently clip policy actions. Batched CBF uses independent losses and Adam states;
it does not average the objective across worlds.

## Observation and model specifications

`helpers/specs.py` defines versioned field, observation, action, state and dynamics
contracts. Fields carry names, shapes without B, dtype, units, frame, ordering and
timing. Observation specs identify the builder and preprocessing. Dynamics specs
declare produced fields, control interval, simulation step, substeps, framework,
device and supported derivatives. Model identity records model/config/asset and
realized-parameter hashes, plus explicit approximation transformations.

`Go2TrotAdapter` binds known fields to the running task. Legacy artifact metadata
is checked against realized task scales, action semantics and timing. Policy and Q
builders are resolved separately. Matching vector widths alone is insufficient.
Normalization belongs to the artifact wrapper and happens exactly once.

The live Torch path uses float32. The MJX/JAX differentiable proxy explicitly
advertises its configured float32 (default) or float64 predicted fields and
builders; conversion does not silently claim identical accuracy to live physics.

A future Q with new inputs must provide an explicit schema and a registered
builder. The producer must actually expose each required field, including for
predicted observations when used by MPPI/CBF. Unknown fields are rejected; no
zero-filling or guessed ordering. The CLI currently binds known Go2Trot fields
and existing artifact formats; arbitrary new artifact loaders are an extension,
not automatic inference from a checkpoint.

`WarpRolloutModel.begin(snapshot, K)` branches one evaluator into dedicated
prediction worlds; `step(actions)` returns separate policy/Q observations and
failure/timeout flags. `MJXModel.prepare(snapshot)` creates batched JAX context;
`predict(context, action)` predicts one world and can be vmapped. Different
models may implement either contract. Full-state capture is explicit and includes
native integration inputs, realized model parameters, previous targets, PD values,
commands and gait phase. This is not a complete replay/RNG checkpoint.

The initial MJX model removes unsupported cylinder–box collision eligibility and
records the geometry pairs. It is an approximate predictor, not a replacement
for evaluator physics. Prediction holds commands and disables future pushes;
the tester uses the same settings. Contact changes remain nonsmooth.

Torch-to-JAX conversion is architecture-specific, not general model translation.
Supported MLP layers and normalization are checked; unsupported layers fail at
build. DLPack exchanges arrays but does not transport an autograd graph.

## Soft-penalty CBF

With nominal action `a0 = pi(s)`, threshold `theta` and full-interval predictor F:

```text
b = Q(s, a) - theta
c = Q(F(s,a), pi(F(s,a))) - theta - (1-beta) * b
P(z) = tau * softplus(-z / tau)
loss = 0.5 * ||a-a0||² + weight_current * P(b) + weight_forward * P(c)
```

The target sets are closed (`>= 0`). Beta is not Q's discount gamma. Current Q
uses fixed current history; successor Q uses updated action history. Predicted
failure substitutes the artifact's terminal continuation value; timeout does not
silently become failure. The full policy/Q/model chain uses forward derivatives.

Optax Adam starts at nominal with fresh moments each decision. Defaults (two
updates, learning rate .03, beta .9, tau .1, weights 10) are experimental starting
points, not universal tuning. Finite penalties do not guarantee either residual
is nonnegative. There is no QP/SQP implementation in this version. Solver and
objective are separate modules for later extension.

## Results and evidence limits

The output contains `provenance.json`, `steps.jsonl` and `summary.json`. It records
artifact/model identities, parameters, actions, pre-reset outcomes, current and
successor Q where available, residuals, intervention size/frequency, numerical
failures and timing. Q estimates outside training support can be misleading;
improved residuals alone do not demonstrate improved locomotion or safety.

Measured decision time includes input capture, framework handoff and controller
work, with device synchronization. It excludes setup/compilation, environment
stepping and logging. `--require-latency-ms 50` is an optional **B=1 maximum**
measurement gate, not a batch-simulation requirement or real-time guarantee.
50 ms is not the 20 ms period required for 50 Hz control. Batch runs report
throughput and latency without applying the single-robot budget.

GPU numerical execution does not imply zero host traffic. MuJoCo Warp can read
solver predicates back to the host; profiling must distinguish these from bulk
state transfers. Evaluation logging intentionally copies results to CPU outside
the decision timer. See the execution plan for measured evidence; do not infer
GPU residency, latency or quality from API names.

The tester marks each warmed decision with NVTX range `intervention.decision`.
An Nsight capture of that range excludes setup and JSON logging. Inspect both
memory-copy events and host synchronization; GPU tensor placement alone is
insufficient evidence of zero transfers.

By default numerical failures stop before environment stepping. Explicit
`--on-numerical-failure nominal` uses a finite nominal action but does not make it
safe. Finite actions violating the soft constraints are reported, not mislabeled
as numerical failures. Seeds and provenance support repeatable comparisons;
cross-device bitwise determinism is not promised.
