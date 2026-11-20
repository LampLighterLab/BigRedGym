# Intervention testing

Status: **COMPLETED AND ARCHIVED — 2026-11-20**

Archived in place per workspace documentation rules, on explicit user approval.
The user authorized the final commit; no todos were added.

## Outcome

Implemented a reusable intervention library and headless evaluator for Go2Trot:
plain policy, MaxQ, nearest-feasible and sequential-rejection Q selection, MPPI,
and soft-penalty CBF. Added artifact validation, independent policy/Q observation
bindings, native prediction-state export, Warp/MJX predictors, regression tests,
and an independently locked simulation environment. Root dependencies are unchanged.

CBF defaults to float32 prediction physics with float64 policy/Q proxies and
Adam, two updates at lr 0.03, beta 0.9, tau 0.1 and weights 10/10. This is not a
hard-constrained QP or a safety guarantee. The offline-reward skill now covers
defining r', collecting/relabeling, training fixed-policy Q, versioned metadata,
integration and matched batched evaluation.

## Verification and evidence

- V1/V2 final float32 regression: **444 passed, 65 deselected**, with 18 existing
  MULTICCD warnings. Log: `/tmp/opencode/mjx-default-f32-tests-20261120.log`.
- Scoped lint, package builds, real-artifact smoke, Torch/JAX parity, prediction
  gradients, per-world independence and reset/history tests passed as recorded
  in the execution history. Whole-repo Ruff retains 64 pre-existing findings in
  unrelated investigation scripts, explicitly left untouched with approval.
- V3 matched batched studies and independent reconstruction verified recorded
  contact rewards, discounted returns, masks, failures and initial pairing.
  Seed-23 deterministic/plain contact return was -1.5480 versus CBF -1.3356;
  CBF improved contact outcomes but worsened tracking. This is conditional,
  single-seed evidence, not universal controller superiority.
- Shared-weight sweep 1/30/100 used one 384-world batch, 1,000 steps, finishing
  in 421 seconds including warmup. No tested weight demonstrated improved
  return over retained 10/10; defaults remain unchanged.
- Successor audit for seed-23 weight 10: zero actual successor-Q threshold
  misses among 52,310 transitions satisfying both predicted margins, out of
  127,872 evaluable transitions. Direct predicted successor membership alone
  had 5 misses / 65,263. Final 128 successors were not logged; other sweep
  weights lack successor-Q records. Zero observed misses is not a guarantee.

### Verification result — final skill/documentation trial

- Command: simulation Python validated skill/agent YAML, six relative links,
  balanced fences and size; `uv run --project environments/simulation --frozen
  python scripts/<script>.py --help` for `train_height_q`,
  `train_angular_velocity_q`, `train_contact_q`, and `test_intervention`;
  `git diff --check`.
- Expectation: valid metadata/links, current CLI examples and clean whitespace.
- Actual: all checks passed; no training or additional simulations launched.
- Logs: `/tmp/opencode/skill-final-<script>-help.log`.
- Result: **PASS**.

## Retained scope limits

MJX collision prediction is approximate; Warp trajectories are not bitwise
reproducible across layouts. GPU-host scalar traffic remains. Explicit warmup,
hardwired CBF Adam and MPPI objectives narrow extensibility relative to the
initial design. MPPI rejects independent evaluator batches B>1. There is no
generic reward plugin, universal safety/quality result or guaranteed 50 ms
latency. No VSim/hardware validation or new Q training was performed here.

## Documentation and preserved records

- [Runtime guide](../intervention_testing.md)
- [Offline-Q pipeline skill](../../genAI_skills/.agents/skills/q2-offline-reward-development/SKILL.md)
- [Approved architecture](supplements/intervention_testing/approved_architecture.md)
- [Full execution history and exact verification commands](supplements/intervention_testing/execution_history.md)
- [Validation](supplements/intervention_testing/validation.md)
- [Performance boundaries](supplements/intervention_testing/current_performance.md)
- [Batch comparison](supplements/intervention_testing/batch_comparison.md)
- [Paired contact comparison](supplements/intervention_testing/paired_contact_results.md)
- [Three-way comparisons](supplements/intervention_testing/three_way_results.md)
- [MJX precision/tolerance](supplements/intervention_testing/cbf_model_variants.md)
- [Deterministic comparison](supplements/intervention_testing/deterministic_results.md)
- [Seed-23 four-way contact](supplements/intervention_testing/contact_seed23_results.md)
- [One-tenth sampling std](supplements/intervention_testing/contact_tenth_std_results.md)
- [CBF weight sweep](supplements/intervention_testing/cbf_weight_sweep_results.md)

Raw recordings, artifacts and machine-local logs remain outside version control.
