# Contact-Q CBF predictor precision/tolerance comparison

2026-11-20. Only the two requested new configurations were simulated. The prior
float64 baseline was retained, not rerun. Each new group has128worlds; a single
256-world evaluator advances both groups together for1000steps (20seconds).
Original saved starting states/domains are restored exactly. Same policy616,
contact Q, threshold -0.13133063912391663, Adam2/lr.03, beta.9,tau.1,weights10/10,
held command(1,0,0), clean observations, no pushes and no resets. True failure
would end scoring; all256 worlds survived the entire horizon.

Only prediction physics settings change. The evaluator model hash/tolerance are
asserted unchanged and match the baseline source model. Q/policy networks and
Adam remain float64. Native physics state, constants, scratch, actions and
observation construction use the chosen precision; action gradients propagate
through the cast. Existing D1 collision approximation is unchanged.

## Results

Contact return is the recorded finite-horizon discounted sum, gamma.99, reward
-1 on any foot-load threshold exceedance and0 otherwise, zero terminal reward
and continuation; no Q bootstrap. Physical exceedance fractions use the same
bodyweight-normalized thresholds across groups.

| Setting | Prior baseline | Loose tolerance | Float32 physics |
|---|---:|---:|---:|
| Physics precision | float64 | float64 | float32 |
| Solver tolerance | 1e-8 | 1e-7 | 1e-8 |
| Mean discounted return | -1.16610 | -1.16556 | -1.14298 |
| Contact-exceedance states | 0.57266% | 0.56875% | 0.58594% |
| Horizontal tracking error (m/s) | 0.15053 | 0.15004 | 0.15092 |
| Mean height (m) | 0.33057 | 0.33053 | 0.33058 |
| Failures /128 | 0 | 0 | 0 |
| Mean isolated CBF call (ms) | not measured | 467.38 | **103.46** |
| Median isolated CBF call (ms) | not measured | 485.09 | **106.61** |
| p95 isolated CBF call (ms) | not measured | 542.08 | **118.47** |
| Maximum isolated CBF call (ms) | not measured | 568.80 | **136.39** |

Paired-world return difference against the retained baseline,10000 bootstrap
resamples,seed20261120:

- Loose tolerance: +0.00054,95% interval[-0.03571,+0.03256].
- Float32: +0.02312,95% interval[-0.04965,+0.09687].

No clear return difference was detected in this one-seed study; this is not an
equivalence or safety proof. Physics float32 was about **4.52x faster than the
new loose-tolerance float64 configuration** in mean controller-call time. Do not
label that as a precisely measured speedup versus the old baseline: its only
available timing was534.47ms per full step, including other controllers,
evaluator physics and logging. Thus the tolerance-only speedup is not isolated.

Both new configurations are timed with CUDA synchronization around
`controller.action` for128rows; preparation/nominal/optimizer/output work inside
that call is included. Shared input capture and evaluator/logging are excluded.
Call order alternates each step. Shared capture median0.421ms. Combined loop
including both controllers, evaluator and logging582.09seconds (9.70minutes),
excluding construction, gradient probes and JIT warmup. No50ms batch gate.

## Validation and limitations

- Full simulation regression: **444passed,65deselected**,18existing MULTICCD
  warnings,246.19s. Scoped Ruff passes; pre-existing full-repository lint issues
  remain intentionally untouched.
- Prediction tests cover dtype propagation, unchanged evaluator, inherited and
  explicit tolerance, forward finite differences, preserved outer x64 and f64
  action gradients. Additional full-Q-objective directional checks on three
  initial states passed. Float64 absolute errors were below2e-10; float32 errors
  were about0.00013–0.00132 with epsilon.005. These initial smooth-state probes
  do not certify gradients through all contact transitions.
- Independent verifier PASS: prior-source equality, group pairing,1000steps,
  live finite actions, contact rewards, discounted returns to1e-12, physical
  counts and failures. No production defaults were changed to select a winner.
- Baseline and variants are separate runs with different total batch layouts.
  Exact initial fields do not imply bitwise closed-loop trajectories. Single
  seed128-world bootstrap intervals are conditional, not multi-seed robustness.

Implementing float32 exposed MJX SDF scan dtype mismatches under global x64.
The fix scopes precision to model/data construction and prediction tracing,
including index/counter types; Q/Adam precision remains unchanged. No upstream
package edits or additional collision removals were made. The failed preflights
preceded all experimental trajectory collection.

## Reproduction and artifacts

From the product root, run frozen simulation Python on
`docs/plans/supplements/intervention_testing/cbf_model_variants.py` with:

- `--policy logs/go2trot/Nov13_21-02-10_contact-bw-1m-20261113/model_616.pt`
- `--q-artifact /tmp/opencode/contact_q_smoke/contact_q/data/100pct`
- `--baseline /tmp/opencode/contact-three-way-128-20261120-r1`
- `--initial-state /tmp/opencode/contact-paired-128-20261120/initial-state.pt`
- `--output /tmp/opencode/cbf-model-variants-20261120` (must be a new path).

Set `XLA_PYTHON_CLIENT_PREALLOCATE=false`. The output holds provenance with
resolved prediction settings/identities and gradient probes, initial-state.pt,
steps.jsonl and summary.json. Adjacent `.log` holds execution output. Reconstruct
with `verify_paired_contact.py <output-directory>`.
Regression log: `/tmp/opencode/mjx-config-regression-20261120.log`.
Earlier preflight logs: `/tmp/opencode/mjx-config-tests-20261120{,-r1,-r2,-r3}.log`.
Raw evidence stays outside git. Baseline details: [three-way results](three_way_results.md).
