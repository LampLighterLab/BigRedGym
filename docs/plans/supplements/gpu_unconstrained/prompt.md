# Investigation: GPU unconstrained soft-penalty action optimization

## Task

Test whether Optax Adam or plain gradient descent can optimize a Q-derived intervention objective on GPU within 50 ms per warmed decision.

This is a disposable investigation, not product implementation. Test the agreed formulation below without replacing it with a different CBF convention, constrained solver, or SQP.

## Locations and isolation

Workspace: `/home/brad/Documents/test_projects/test_legged_robot`.
Product: `/home/brad/Documents/test_projects/test_legged_robot/BigRedGym`.

Read workspace/product `AGENTS.md` and relevant Q2 environment, backend, RL, and testing skills.

Create a unique temporary directory under `/tmp/opencode/gpu-unconstrained-<date>-<suffix>/`. Keep environments, experimental code, source copies, controlled caches, recordings, and profiler traces there. Do not modify product implementation, configs, dependency files, artifacts, or the existing `.venv`. Preserve unrelated changes; do not commit or add todos.

Create the permanent documentation directory explicitly:

`/home/brad/Documents/test_projects/test_legged_robot/BigRedGym/docs/plans/supplements/gpu_unconstrained/`

Write:

- `prompt.md`: this investigation brief, copied with the source left intact.
- `REPORT.md`: findings and evidence limits.
- `scripts/`: small sanitized reproduction scripts.

These documentation files are the only permitted writes in the original workspace. Do not overwrite different existing files without approval. Keep each permanent file below 100 KB. Keep large artifacts in the temporary directory until review.

## Prior evidence

Read:

- `docs/plans/supplements/gpu_qp_single_step/REPORT.md`
- `docs/plans/supplements/gpu_qp/REPORT.md`
- Relevant MJX conversion and MPPI investigation reports.

Reuse their artifacts and code read-only or copy into the new experiment directory.

Important starting points:

- Real policy/Q inference was reproduced in JAX.
- MJX forward-mode action derivatives worked; reverse-mode through the tested physics solver did not.
- The diagnostic MJX model omits unsupported cylinder-box self-collisions.
- Small-step continuous-rate approximations had substantial timestep/history problems.
- Arbitrary ±2 action bounds materially altered the nominal policy.
- GPU computations can still contain scalar host transfers and synchronization.

Do not inherit previous reports' conclusions without checking their evidence.

## 1. Exact objective

At current augmented state s, let a0 = pi(s) and s_next = F(s, a).

- pi is the loaded nominal policy's deterministic mean.
- Q is the loaded fixed-policy critic.
- F predicts one complete original control interval, including action/history updates required by the successor observation.
- theta is a configurable return threshold.
- 0 < beta <= 1 is an intervention parameter, distinct from the artifact discount.

Define:

```text
b(s, a) = Q(s, a) - theta
c(s, a) = Q(s_next, pi(s_next)) - theta - (1 - beta) * [Q(s, a) - theta]

Desired conditions: b(s, a) >= 0 and c(s, a) >= 0.

P_tau(z) = tau * log(1 + exp(-z / tau))
L(a) = 0.5 * ||a - a0||_2^2 + m_b * P_tau(b(s, a)) + m_c * P_tau(c(s, a))
```

Weights m_b, m_c and smoothing tau are positive. Start with a common weight m_b = m_c = m; unequal weights may be a separately labeled comparison.

Initialize optimization at a0. No action bounds, clipping, projection, or hidden trust region. Retain the task's actual torque clipping inside physics.

Use numerically stable softplus. Finite penalties do not enforce either condition exactly.

### Interpretation

This experiment optimizes both current-action return acceptability and successor preservation. It does not establish that the learned Q defines a certified barrier.

The deterministic mean is an explicit approximation when the critic's continuation policy was stochastic. Record the artifact's actual continuation convention.

Do not require nominal-policy invariance before testing interventions.

## 2. Solvers

Use released Optax:

- Primary: `optax.adam`.
- Baseline: `optax.sgd` without momentum.

Select a release compatible with the tested Python/JAX stack. Record exact versions and dependency changes in an isolated environment.

Supply action gradients explicitly using forward-mode differentiation through the composite objective. Do not use default reverse-mode helpers through MJX without verifying support.

Compile the optimization loop for GPU execution. Test fixed update budgets of 1, 2, 4, and 8, stopping larger-budget tests if they clearly exceed the investigation's resource budget.

Reset optimizer moments at every control decision initially. Cross-decision warm starts are optional, separately labeled experiments—not the baseline.

No line search, L-BFGS, QP, or SQP in the initial comparison. Compare useful improvement per wall-clock time and model evaluation, not only per iteration.

## 3. Correctness gates

Before robot evaluation:

1. Test penalty signs and gradients on small analytic examples.
2. Verify that negative b or c increases its penalty.
3. Verify the expansion `c = next_Q - (1 - beta) * Q(s, a) - beta * theta`.
4. Check beta = 1, threshold boundaries, extreme residuals, and large penalty weights.
5. Compare objective gradients against finite differences at several perturbation sizes.

For the real artifacts:

- Validate policy/Q identities, observations, normalization, action units, and control interval.
- Verify Torch/JAX policy and Q agreement.
- Reconstruct successor observations, including previous action, phase, commands, and necessary history.
- Verify gradients through both the direct Q(s, a) term and the successor policy/Q term.
- Include contact and torque-saturation cases.
- Use the configured full control interval; do not substitute the earlier small-step rate model.

Document terminal-state handling explicitly. An artifact's terminal return convention does not automatically specify a barrier value at a terminal state; do not invent one silently.

If full fidelity cannot be achieved, separate simplified tests from real-artifact evidence.

## 4. Experimental design

### State probes

Use reproducible valid states covering:

- Inside and outside the chosen return set.
- Standing/free flight.
- Sustained contact and contact transitions.
- Partial/full torque saturation.

Compare nominal action, Adam after each tested update budget, and plain GD after each tested update budget.

Record:

- Initial/final objective and each component.
- b(s, a), c(s, a), and successor h(s_next) = Q(s_next, pi(s_next)) - theta.
- Action deviation and maximum action magnitude.
- Gradient norm and torque-saturation fraction.
- Actual full-step successor results under the evaluation backend.
- Whether objective reduction coincides with improving both residuals.

A lower total loss can worsen one residual. Report that explicitly.

### Limited parameter exploration

Use a small declared grid for learning rate, m, tau, and selected beta/theta. Scale choices relative to observed Q units rather than assuming one universal setting.

Separate tuning states from held-out evaluation states or episodes. Report all attempted settings; do not present the best tuning result as independent validation.

Large m may cause poor conditioning; small tau may sharpen gradients. Investigate these effects rather than assuming larger penalty is better.

### Unbounded-action risks

The formulation is unconstrained. Monitor:

- Large action excursions.
- Saturated torques and vanishing physics derivatives.
- Critic extrapolation outside familiar actions.
- Apparent improvements in predicted Q that fail in actual simulation.

If numerical values become non-finite or execution becomes unsafe for the experiment, stop that trial and mark failure. Do not quietly clip actions and still call it the agreed objective.

### Closed loop

Run a small number of short headless episodes, one evaluation environment at a time, using matched initial states and nominal-only controls.

Report set exits, residual violations, tracking/reward measures available from the environment, action changes, termination, and fallback counts.

Use an explicit numerical-failure fallback, such as the nominal action, without calling it safe. Do not discard failed episodes.

## 5. GPU and latency audit

Measure the complete warmed boundary:

```text
current input already on GPU
  -> state conversion and nominal action
  -> objective/gradient evaluations
  -> Adam or GD updates
  -> final objective and residual evaluation
  -> numerical checks and action selection
  -> action and diagnostics on GPU
```

Include any Torch/JAX exchange and final checks used by the proposed controller. Exclude loading, compilation, reporting, and advancing the evaluation environment.

Use synchronized completion timing. Report:

- p50, p95, maximum, repeat count, and fraction above 50 ms.
- Update count and number of model/gradient evaluations.
- Per-stage costs and compilation time.
- Memory usage.
- Host/device transfers, including scalar reads.
- Host synchronization and whether optimizer iterations require Python decisions.

Use Nsight Systems where available. GPU tensor placement alone is not proof of residency. Keep profiled timings separate from headline timings.

Prevent excessive JAX preallocation and avoid disrupting unrelated GPU work.

## 6. Replaceable interface

Return a minimal interface sketch separating:

- Objective and supplied action gradients.
- Optimizer configuration/state.
- Controller initialization, action selection, resets, and diagnostics.

It should fit the planned common controller API: `build(...)`, `action(input)`, `reset(...)`, `close()`.

Adam and GD should consume the same objective. Changing optimizers must not silently change action bounds, penalties, or state conventions.

## Final report

Write:

`/home/brad/Documents/test_projects/test_legged_robot/BigRedGym/docs/plans/supplements/gpu_unconstrained/REPORT.md`

Include:

1. Verdicts for exact formulation, artifact parity, derivatives, GPU execution, 50 ms budget, and functional outcomes.
2. Exact dependencies, source/model/artifact identities, and diagnostic collision limitations.
3. Parameter choices, tuning/evaluation separation, and all tested solver settings.
4. Residual/action/behavior tables—not just loss curves.
5. Profiling and latency evidence.
6. Recommendation: Adam, GD, neither, or unresolved; distinguish optimizer failure from model/critic/formulation limitations.
7. Reproduction commands, sanitized scripts, temporary evidence locations, cleanup instructions, and unchanged-workspace confirmation.

Keep temporary evidence until review. Return the report path, experiment directory, and a brief verdict.
