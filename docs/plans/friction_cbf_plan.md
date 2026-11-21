# Low/high friction matched CBF comparison

Status: **COMPLETED AND ARCHIVED — 2026-11-21**

User accepted the experiments and authorized committing them. Archived in place.
Decision: prefer nominal dynamics as the future CBF default; retain privileged
physics as a diagnostic comparison. No generic runtime default change is
implemented here. Nominal prediction's higher feasibility-miss rate remains a
documented limitation, despite unresolved nominal/privileged return differences.

User approved original ranges, seed37, discussion→edit and existing dirty tree.
Baseline snapshots: `/tmp/opencode/friction-cbf-20261121/`. Preserve nominal
study work and unrelated changes; no commit, archive or todos authorized.

## Protocol

One384-world batch: deterministic plain, nominal CBF, privileged CBF, each128
worlds with64 low-friction U[0.2,0.4] and64 high-friction U[1.0,1.5]. Pair all
native/task initial states and other randomized parameters by world ID. Existing
mass/inertia and PD-gain distributions unchanged. High range shares the old1.0
boundary. No retained baseline substitution: all three methods run together.

Existing policy616/contact Q, threshold-0.13133063912391663, float32 prediction,
Adam2/lr.03,beta.9,tau.1,weights10. Nominal uses fixed DR-off physics and gains;
privileged uses actual parameters. Same live state/history for each predictor.
1000steps/20seconds, clean observations, held command(1,0,0), no pushes/resets.
Report each friction stratum and overall; this single seed is not robustness
across seeds. Policy/Q/reward thresholds remain frozen outside training friction.

## Exec — 2026-11-21 — phase edit (V1..V3)

- V1: scoped lint; exact pairing, realized friction ranges, artifact identity,
  prediction override and no evaluator mutation through warmup.
- V2: one simultaneous batch under600second process timeout; record raw rewards,
  physical features, metrics, margins and actual successor Q for all steps.
- V3: independent reward/return/metric reconstruction, stratified paired bootstrap
  intervals and successor audit; report/journal then ask next phase.

### Verification result — V1 initial lint

Command: scoped `ruff format` then `ruff check friction_cbf.py` in the frozen
simulation project. Expectation: clean style before simulation. Actual: three
E501 metadata string lines; shortened wording without semantic changes.
Result: FAIL, fixed before retry. No simulation was launched by this command.

### Verification result — V1/V2 batch

Command: frozen scoped Ruff and timeout600s runner command documented in the
[report](supplements/intervention_testing/friction_cbf_results.md).
Expectation: matched384-world1000-step simultaneous comparison with explicit
nominal/live overrides and low/high friction. Actual: all preflight/runtime
assertions passed; all384worlds survive,345seconds total,256.47seconds loop.
Log: `/tmp/opencode/friction-cbf-seed37-20261121.log`; output sibling directory.
Result: PASS; timeout not reached.

### Verification result — V3 reconstruction

Command: `uv run --project environments/simulation --frozen python
docs/plans/supplements/intervention_testing/verify_friction_cbf.py
/tmp/opencode/friction-cbf-seed37-20261121`.
Expectation: exact pairing/ranges and independent reconstruction of rewards,
returns/metrics/failures; stratified paired intervals and successor audit.
Actual: PASS all checks. Low-friction returns plain-5.2894,nominal-4.7337,
privileged-4.5204. High-friction events sparse (2/2/1frames). Nominal both-margin
feasibility misses1734/21767low,252/29535high; privileged0/20767low,0/30341high.
Log: output `verification.json`. Scoped Ruff and `git diff --check` pass.
Report records all metrics/intervals/limits. No further runs or commits launched.
