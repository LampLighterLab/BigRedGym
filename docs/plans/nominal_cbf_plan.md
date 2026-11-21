# Nominal versus privileged CBF

Status: **COMPLETED AND ARCHIVED — 2026-11-21**

User accepted the experiments and authorized committing them. Archived in place.
Preferred future CBF default: nominal dynamics, avoiding true randomized
parameter access. This is a design decision, not evidence of equivalent
feasibility reliability. Generic runtime default is unchanged by this study.

User approved edit phase and proceeding on the existing dirty trees. Baselines:
`/tmp/opencode/nominal-cbf-20261121/*-baseline.txt`. No commits or todos authorized.

## Approved protocol

Run only 128 new worlds of nominal-model CBF, seed23, 1000 steps/20 seconds;
restore the exact saved randomized domains and initial states from
`/tmp/opencode/contact-four-way-seed23-20261120`. Reuse its deterministic plain
and privileged CBF results; do not rerun baselines. This is a retained-baseline
comparison with possible batch-layout numerical variation, not simultaneous data.

Nominal prediction fixes mass/inertia and derived mass fields, friction and PD
gains to the same task with domain randomization disabled. Keep actual live
integration state/history and other task inputs. Evaluator remains randomized.
Use existing policy616/contact Q, threshold -0.13133063912391663, float32 physics,
Adam2/lr0.03, beta0.9/tau0.1/weights10. No Q training or production API changes.

## Exec — 2026-11-21 — phase edit (V1..V3)

- V1: scoped format/lint, explicit nominal override checks, unchanged evaluator
  snapshots, exact source pairing, policy/Q/config identity checks.
- V2: one batched run guarded by a 600-second process timeout including warmup;
  record raw contact features/rewards, failures, tracking, actions, margins and
  actual successor Q including the final transition. Incomplete means failure,
  not a shortened successful horizon.
- V3: independently reconstruct returns/physical rates and paired world-level
  bootstrap differences versus retained baselines; record a concise report and
  journal line, then request next phase. No automatic archive or commit.

### Verification result — V1 initial preflight

Scoped Ruff passed. V2 command (`nominal_cbf.py` with existing policy616,
contact Q and seed23 reference, under timeout600s) stopped before simulation:
config comparison ran before construction added derived `push_interval`.
Expected identical config except num_envs; diagnostic recursive comparison found
only this missing derived field. Move comparison after evaluator construction,
retaining full equality. No rollout collected. Log:
`/tmp/opencode/nominal-cbf-seed23-20261121.log`. Result: FAIL, corrected for retry.

### Verification result — V1/V2 corrected run

Command: scoped Ruff on `nominal_cbf.py` and `verify_nominal_cbf.py`, then the
exact timeout/runner command in [report](supplements/intervention_testing/nominal_cbf_results.md)
with output `/tmp/opencode/nominal-cbf-seed23-20261121-r2`.
Expectation: correct fixed nominal inputs, unchanged randomized evaluator and
complete128-world1000-step rollout. Actual: all assertions passed, zero failures,
198seconds including setup/warmup,110.69seconds rollout; timeout not reached.
Log: adjacent output `.log` and `elapsed.txt`. Result: PASS.

### Verification result — V3 independent reconstruction

Command: `uv run --project environments/simulation --frozen python
docs/plans/supplements/intervention_testing/verify_nominal_cbf.py
/tmp/opencode/nominal-cbf-seed23-20261121-r2`.
Expectation: exact source pairing, reconstructed reward/return/metrics and paired
intervals, full successor-Q audit. Actual: PASS all1000steps/128worlds;
3048actual successor misses /54623both-margin feasible transitions (5.58%).
Nominal return-1.3792; paired gain vs deterministic+0.1689,95%[+0.0044,+0.3371];
vs privileged-0.0435,95%[-0.1627,+0.0713]. Log: `verification.json` in output.
Detailed interpretation and limits in the report. No further runs launched.
