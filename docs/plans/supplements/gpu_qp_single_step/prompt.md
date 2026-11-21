# Investigation: single-QP continuous-time CBF from small-step MJX

## Task and output

You are an execution-capable investigation agent. Test a single-QP controller for Q2 Go2Trot, targeting at most **50 ms per warmed controller decision**, with lower latency preferred. Do not implement SQP or silently add repeated QP solves. If this approach performs poorly, report that result; changing methods is a later decision.

Workspace: `/home/brad/Documents/test_projects/test_legged_robot`.
Product: `/home/brad/Documents/test_projects/test_legged_robot/BigRedGym`.

Read workspace/product `AGENTS.md` and relevant Q2 environment, backend, RL, and testing skills. Preserve unrelated changes. Do not modify product implementation, configs, dependency files, artifacts, or the existing `.venv`. Do not commit or add todos without approval.

Create a unique temporary directory under `/tmp/opencode/gpu-qp-single-step-<date>-<suffix>/`. Keep experimental code, isolated environments, copies/clones, controlled caches, raw recordings, and profiler traces there. Do not delete previous investigations or this experiment before review.

Create this permanent documentation directory explicitly:

`/home/brad/Documents/test_projects/test_legged_robot/BigRedGym/docs/plans/supplements/gpu_qp_single_step/`

Copy this prompt there as `prompt.md`, leaving the source intact. Write the final report there as `REPORT.md`, with small sanitized reproductions in `scripts/`. These documentation files are the only permitted writes in the original workspace. Do not overwrite different existing files without approval; keep each permanent file below 100 KB. Do not place binaries, environments, checkpoints, or raw traces there.

## Prior evidence

Read:

- `BigRedGym/docs/plans/supplements/gpu_qp/REPORT.md` and relevant scripts.
- `BigRedGym/docs/plans/supplements/full_gpu_mppi/REPORT.md` for GPU profiling lessons.
- The MJX conversion report at `/tmp/opencode/mjx-go2trot-20261115-a/REPORT.md`, or locate its permanent copy under product docs if needed.

Prior findings are starting points, not guarantees:

- The named diagnostic MJX model omits unsupported cylinder-box self-collisions; it is not the baseline robot contact model.
- MJX 3.11.0, JAX 0.9.2, Python 3.11 and GPU float64 worked in the prior experiment. Forward-mode action derivatives worked; reverse-mode through the tested solver did not.
- QPax 0.1.4 worked with supplied QP matrices. Ordinary 12-variable QPs took about 1.16 ms; full multi-iteration SQP took 73–357 ms.
- QPax hard solves could return NaNs without reliable infeasibility classification. Elastic solves introduced slack and measured scalar readbacks/synchronization.
- JAX/Torch/Warp coexistence was smoke-tested after CUDA wheel upgrades; full product regression compatibility was not established.

Reuse previous experiments read-only or copy what is needed into your own temporary directory. Record exact source and artifact identities. Never assume snapshot/config compatibility from matching dimensions.

## Proposed method: one local linearization and one QP

Use the closed Q-defined set:

```text
h(x) = Q(obs(x), pi(obs(x))) - c
S = {x : h(x) >= 0}
```

Use the real artifact's nominal policy convention. A deterministic policy mean is acceptable as an explicitly named experimental choice; it is not expectation under a stochastic policy.

At the current state x and reference action a0, initially the nominal action:

```text
v_delta(x, a) = state_difference(F_delta(x, a), x) / delta
v0 = v_delta(x, a0)
B = d v_delta(x, a) / da evaluated at a0
v_local(x, a) = v0 + B @ (a - a0)
```

F_delta is a small-step MJX predictor including Q2's joint-target scaling, default positions, PD gains, and torque clipping. It advances a physics interval delta, not the full evaluation control interval. The evaluation task and its timestep stay unchanged.

Use the locally action-affine CBF condition:

```text
grad_h(x) @ [v0 + B @ (a - a0)] >= -kappa * h(x)

minimize 0.5 * (a - a_nom)^T W (a - a_nom)
subject to the above linear constraint
           action bounds
           optional explicit trust-region bounds around a0
```

W is positive definite; kappa has units of inverse seconds. Do not substitute a discrete beta for kappa without deriving and documenting the conversion. Actions are policy-unit joint targets, not torque commands. Derive QP coefficients explicitly and verify sign conventions.

Exactly one linearization and at most one QP solve per decision. A precheck may return an already admissible nominal action. No outer SQP loop, relinearization, repeated QP retries, or hidden nonlinear solver. All optional postchecks and fallback selection must be included in measured latency.

## 1. Resolve the state derivative carefully

Do not use `F_delta(x,a) / delta`: use the state change. The robot has a free-joint quaternion; qpos and qvel have different widths. Use an appropriate local rotation difference/retraction and keep its coordinates consistent with the barrier derivative. Never subtract quaternions as ordinary independent Euclidean coordinates without a justified local construction.

The barrier depends on observations with previous-action/history, phase, commands, and potentially other task fields. Before timing, explicitly describe:

- Which components are continuously evolving, held fixed over the interval, or updated discretely at a control boundary.
- Whether h is evaluated before or after the current action's discrete assignment.
- How observation construction, normalization, and policy/Q inference are differentiated.
- Which changes are included in v_delta and which are excluded.

Do not divide an artificial immediate previous-action/history jump by delta and call that continuous dynamics. If you freeze such fields for the continuous approximation, label that modeling choice and evaluate the resulting mismatch after the actual Q2 control step. Do not silently remove fields required by the artifact.

An equivalent implementation may compute the scalar barrier directional rate and its action derivative directly rather than materializing the full B. Show its equivalence to the stated local model and test against the explicit construction. Do not quietly replace the method by `[h(F_delta(x,a)) - h(x)]/delta`; that is a different finite-step approximation unless justified and separately labeled.

If computing required derivatives is unsupported, report the precise failure. Forward-mode, local-coordinate differentiation, or explicitly supplied derivatives are acceptable; a numerical approximation must be labeled and validated. No silent CPU derivative path.

## 2. Small-step model and numerical checks

Keep robot geometry, masses, friction, gains, solver settings, and the previously documented diagnostic collision mask unchanged unless testing a separately named variant. Record each model difference.

Sweep a small, bounded selection of delta values relative to the actual control interval, for example ctrl_dt, ctrl_dt/2, ctrl_dt/5, ctrl_dt/10, and ctrl_dt/20. Do not assume the smallest delta is best: cancellation, solver tolerance, contact response, and timestep-dependent contact regularization can change the estimate.

Use float64 initially. Verify action Jacobians by finite differences at multiple perturbation sizes, and report local-affine prediction error for small and larger action perturbations, including torque saturation and contact transitions. Do not claim convergence to true continuous dynamics solely because delta is small.

The small-step model does not replace the evaluation model. Check the chosen action over one complete original Q2 control interval, with the usual substeps and PD updates. Comparing only the small prediction step is insufficient.

## 3. Solver and failure behavior

Start with a released GPU QP solver compatible with the existing investigation environment, preferably QPax. Keep the solver replaceable and record precision, tolerances, iteration limits, and warm-start support.

Check separately:

- Finite output and action-bound satisfaction.
- Original linearized CBF residual recomputed from the QP solution, not only solver status.
- Any slack and which constraint rows were relaxed.
- Small-step unlinearized barrier rate at the selected action.
- Barrier change over the full evaluation control interval.

For a hard QP that fails or produces non-finite output, report numerical failure or no accepted action; do not infer proven infeasibility from nonconvergence. If testing an elastic QP, make it a distinct configured variant, keep action bounds hard, and report that positive barrier slack violates the hard CBF condition. Do not solve hard then elastic sequentially in one decision: that would break the single-QP scope.

Choose and document an explicit fallback for functional rollouts. Nominal action or holding a previous action is not automatically safe. Record fallback reason and rate; do not label either as certified. Do not adopt the previous report's fallback chain without checking the current state.

## 4. Correctness and functional evaluation

First use analytic synthetic systems with known derivatives and QP solutions to validate units, signs, local-coordinate handling where applicable, action bounds, and failure reporting.

Then use real compatible Go2Trot policy and Q artifacts. Verify Torch/JAX observation, policy, and Q parity before drawing control conclusions. Do not train models or choose thresholds based on the same outcomes later presented as independent evidence.

Use a modest fixed set of states spanning standing/free flight, sustained contact, contact changes, and partial/full torque saturation where obtainable. Distinguish states inside the set from outside-set recovery probes; failure to return from outside in one step is not a violation of an invariance claim for inside starts.

Report nominal and filtered actions, h before/after the actual control step, local constraint residual, unlinearized small-step residual, slack, action change, and fallback status. Report how often the local QP passes but the model's actual full-step condition or set membership fails.

Run a small number of short headless closed-loop episodes, one evaluation environment at a time, with reproducible initial conditions and matched nominal-only controls. Keep runtime practical; this is functional evidence, not a large-scale performance study. Record termination and set exits; do not silently discard failed episodes. If complete closed-loop integration is unavailable, clearly mark it untested and retain the state-probe results.

Threshold, kappa, trust radius, and delta are experiment settings, not universally correct constants. Use a small explicit comparison rather than unlimited tuning. Separate exploratory choices from validation results.

## 5. GPU residency and 50 ms budget

Numerical model evaluation, derivatives, QP solve, and action selection must run on GPU. Python kernel launches are allowed. Report scalar readbacks and host synchronization honestly; do not call them zero traffic. CPU reference solvers are permitted only for offline correctness checks.

Measure this full warmed boundary:

```text
current input already on GPU
  → nominal action and current barrier
  → small-step dynamics and derivatives
  → QP assembly and one solve
  → acceptance checks / fallback
  → action and diagnostics on GPU
```

Include state conversions and Torch/JAX exchange used in production-like inference. Exclude loading, compilation, logging, and advancing the real evaluation environment, but report those separately. Do not include expensive validation-only full-step comparisons in the controller latency unless the proposed controller needs them before executing its action; state exactly which checks are inside the boundary.

Report p50, p95, maximum, repeat count, and fraction of decisions exceeding **50 ms**, across representative active/inactive and difficult states. Target all measured warmed decisions within 50 ms; do not claim a hard real-time guarantee from finite samples. Report setup/compilation separately and synchronize measurement boundaries so asynchronous dispatch is not mistaken for completion.

Use Nsight Systems where available to attribute model, derivative, QP, conversion, and synchronization costs. Test without profiling overhead for headline timings and keep profiled measurements separate. Set a conservative JAX allocation policy so the experiment does not preallocate most of the GPU or disrupt unrelated jobs.

If latency exceeds budget, identify measured causes and test only bounded optimizations that preserve the one-QP method. Do not project unmeasured CUDA-graph speedups or silently switch to a different algorithm.

## 6. Architecture guidance to return

Provide a concise interface sketch separating:

- Small-step prediction model and local action linearization.
- Barrier evaluation and its state derivative.
- Continuous/local-affine constraint construction.
- GPU QP backend and controller acceptance/fallback.

Keep the common `Controller.build(...)`, `action(input)`, and reset lifecycle possible. The model must be replaceable by a better contact model or an analytic control-affine model without rewriting the tester. Preserve a future solver-strategy boundary for SQP/NLP, but do not implement them in this investigation.

## Final report

Write `BigRedGym/docs/plans/supplements/gpu_qp_single_step/REPORT.md` with:

1. Verdict: mathematical formulation implemented, real-artifact parity, derivative checks, GPU numerical execution, single-QP compliance, 50 ms latency target, and functional behavior. Use passed/failed/untested with conditions.
2. Exact equations and state/history conventions, delta, kappa, thresholds, action bounds, W, trust/slack settings, solver and fallback semantics.
3. Source/model/artifact provenance, package versions and dependency changes. State the diagnostic collision limitation explicitly.
4. Numerical, functional, profiling, and latency tables, including nominal comparisons and tail latencies.
5. What was learned about delta sensitivity and local-affine errors; distinguish local numerical success from set maintenance or safety.
6. Minimal interfaces and a recommendation: proceed with this single-QP implementation, revise a specific assumption, or reject it on measured grounds.
7. Exact reproduction commands, sanitized scripts, temporary evidence paths, cleanup instructions, and remaining evidence gaps.

Keep permanent files below 100 KB. List permanent documentation writes and confirm original implementation/configuration/environment were unchanged. Return the report path, temporary directory, latency verdict, and main blockers in your final response.
