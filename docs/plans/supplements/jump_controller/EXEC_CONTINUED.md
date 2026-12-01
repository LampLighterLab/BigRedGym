# Jump controller — Exec continuation

This is the execution-log continuation of the
[jump controller plan](../../jump_controller_plan.md), not a replacement for its
curriculum. The plan retains the prior approved setups, weights, changes,
failed checks and consequences in Exec V1–V8. This continuation exists because
that file approaches the repository's 100 KB per-file limit. Append new stages
here without rewriting the earlier curriculum.

## Exec — 2026-11-29 — phase edit (V9 — linear launch score)

**Status: verified; physical launch benefit unobserved; awaiting direction.** User approved one
100-additional-update linear-score arm from checkpoint 600, compared with the
already-completed V8 quadratic control. No new control training, readiness
retuning, exploration change, commit or archive is authorized.

### Setup and intervention

- Parent: `logs/go2jump/Nov29_12-57-20_jump-gpu600-readiness-20261129-a/model_600.pt`.
  SHA256 `ce98c3b59d23255441f10abc6088b083b1f7f0dd9dc47bf8537df68d06d40739`.
- Restore actor, critic and both optimizers; align the separate adaptive LR
  scalar to the restored actor optimizer LR, as in V8. Fresh simulator/RNG,
  not an exact continuation of the parent's physical worlds.
- Seed 17, 4096 Warp worlds, same rollout 65,536, minibatch 32,768,
  maximum 24 gradient steps, same controller/physics/guards/observations/actions.
- Readiness weights remain progress **1**, completion **5**. Launch velocity
  weight **1**, launch-delay rate **1.1**; all other weights unchanged.
- Only selected launch score changes: let
  `q=clip(v_z/sqrt(2*9.81*max(h_des-h,0.001)),0,1)`.
  Control pays `q²`, treatment pays `q`, under the same supported,
  post-trigger/pre-confirmed-flight gate and positive-rise requirement. Both
  integrate physical time; delay gating and all event transitions are unchanged.
- Default product behavior remains quadratic. New run metadata records the
  experiment-local linear selection; evaluation must restore it explicitly from
  metadata rather than infer it from checkpoint weights or config source.
- Updates **601–700**, exactly 100 additional updates. Final checkpoint 700 is
  prespecified; no checkpoint selection or extra budget based on interim data.
- Existing comparator:
  `Nov29_14-14-45_jump-finetune100-control-20261129-a/model_700.pt`, SHA256
  `9b0d3f99910cdb81d34e01ecb0dd8d4e47ce0ad246d6aa7abf29f40043f70fcc`.
  V8 records its full setup, state restoration and outcomes. It accepted all
  96 nominal CPU/Warp trials, with zero scored apices and two lifecycle
  recovered landings; the latter are not requested-height successes.

### Prediction and evidence contract

Linear credit has a nonzero slope for small positive ascent, unlike the square.
For unchanged `q=0.05`, its score is already 20 times larger. Therefore a larger
selected reward alone is **not evidence of learning**. Record both linear and
quadratic physics-integrated diagnostic scores regardless of selected reward,
and compare the policies using the common quadratic score, sampled physical
upward velocity, accepted-trigger exposure and eligible apices.

Hypothesis: stronger small-ascent shaping yields greater physical launch and
eventually eligible apices without losing readiness. No change in common
physical diagnostics, or only more selected reward from identical motion,
does not support that mechanism. A single seed is not robust reliability
evidence, regardless of the number of matched-height replicas.

### Verification assigned

1. Analytic default-square equivalence and linear math/sign/scale/saturation;
   finite guard, positive-rise gate, no pretrigger/after-flight payment,
   immutable active-event form, masked resets, dt integration and pure readers.
2. Study snapshot/state/config checks, metadata roundtrip and evaluator
   restoration; malformed/unknown shape must fail. Preserve explicit legacy
   quadratic handling for older control/half artifacts.
3. Portable unit/colocated suites, touched Ruff, real Warp smoke and package
   build. CPU prepare-only must restore all four state trees before learning.
4. One approved GPU run, then checkpoint-700 CPU and Warp evaluations:
   seed 17, 16 replicas at each height 0.45/0.55/0.65 m. Remeasure the existing
   quadratic checkpoint with the common diagnostics, without retraining it.
5. Append actual setup/artifacts, commands, expectations, results/logs and
   consequences **in this Exec record**. A supplement may carry detail, but
   must not replace the execution narrative or erase the prior curriculum.

### Baseline and scope

Product `bh574/final/dev/offline_RL`, ahead 4; workspace config
`course/MAE5110/BigRedGym`, ahead 3 with 14 dirty entries. Product session dirt
and aligned CORL submodule are unchanged from the approved baseline. Preserve
all unrelated work. No task/PPO defaults, backend, thresholds, trigger lifecycle,
landing eligibility or exploration changes beyond this score ablation.

### Verification result — V9 archived default equivalence

- Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python
  /tmp/opencode/jump-exec-20261128/verify_quadratic_equivalence.py`.
- Expectation: selector/diagnostic instrumentation must not change the
  quadratic comparator's reward or delay math.
- Actual: bitwise equal launch-velocity and launch-delay integrals against the
  hash-pinned archived V7 task, across 8,192 mixed-mask synthetic worlds on
  **CPU and CUDA**, at dt 0.005 and 0.02. Default selected integral also equals
  the new quadratic diagnostic integral exactly. Touched core/test Ruff passed.
- Log: `/tmp/opencode/jump-exec-20261128/linear-quadratic-equivalence.log`.
- Result: **PASS**. This supports reuse of V8's existing quadratic training arm;
  it does not itself establish learning, physics parity or a linear-score gain.

### Implementation and consequences

`Go2Jump` now exposes a validated runtime form selector, defaults to quadratic,
and refuses form changes during an active event. Reset retains the selected
form. Both raw diagnostic integrals are accumulated under the same physics
gate independently of the selected reward. No new reward weights or required
config fields were introduced; existing saved configs remain usable.

The existing study launcher adds branch `linear` at weights 1/5 and records
`launch_score_form=linear` in `branch_metadata.json` before learning. The study
evaluator restores that form from metadata, validates branch/form agreement,
and records explicit legacy-quadratic provenance for old control artifacts.
Missing form metadata on a declared linear branch fails rather than silently
evaluating the wrong reward. Both common-score integrals and their exposure
ratios are reported alongside the selected score and physical velocities.

Consequence: use the metadata-aware study launcher/evaluator for this ablation.
Generic `train.py --resume --original_cfg` alone does **not** restore the
study-only runtime selector; source-config snapshots intentionally retain the
unchanged parent defaults. GUI physical inference does not consume reward
scores, but reward comparisons must identify the selected form.

### Verification result — V9 portable/backend/package and restore preflight

- Commands, from the product root: touched-file `uv run --frozen ruff check`;
  `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest -q`;
  the same pytest command with `gym learning -q` and
  `tests/unit_tests/test_go2jump_warp.py -q -m warp`; `uv build --wheel`.
  CPU restore command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen
  python docs/plans/supplements/jump_controller/finetune_readiness.py
  --branch linear --device cpu --num_envs 2 --prepare-only
  --run_name jump-finetune-linear-cpucheck-20261129-a`.
- Expectation: preserved old behavior, new analytic/metadata contracts, real
  backend operation and complete parent-state restoration before any learning.
- Actual: **533 default unit tests passed, 105 deselected; 52 colocated passed,
  9 skipped and 1 deselected; 1 real Warp test passed**. Touched Ruff and wheel
  build passed. CPU preparation verified shape `linear`, weights 1/5, restored
  actor/critic/both optimizer trees, derived config fields and iteration budget.
  No learning was performed in this preparation artifact.
- Artifact: `logs/go2jump/Nov29_15-38-46_jump-finetune-linear-cpucheck-20261129-a/`.
- Logs: `/tmp/opencode/jump-exec-20261128/linear-{ruff,unit,colocated,warp,
  prepare,build}.log`.
- Result: **PASS**. Optional skips and unrelated existing global Ruff failures
  are not represented as clean gates. These checks authorize proceeding within
  the already-approved one-arm budget, not a claim of learned improvement.

### Approved training run

Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python
docs/plans/supplements/jump_controller/finetune_readiness.py --branch linear
--updates 100 --device cuda:0 --num_envs 4096`.

Log: `/tmp/opencode/jump-exec-20261128/linear-training.log`. Final checkpoint 700
will be evaluated against the existing control using the same updated evaluator.

### Verification result — V9 actual training and state provenance

- Command: the approved launcher command above, followed by
  `uv run --frozen python
  /tmp/opencode/jump-exec-20261128/summarize_finetune.py
  logs/go2jump/Nov29_15-39-37_jump-finetune100-linear-20261129-a`.
- Expectation: exactly 100 new updates, no hidden readiness/optimizer changes,
  finite model/learning state, and evidence beyond the mechanically larger
  selected reward if the stronger small-ascent signal helps learning.
- Actual artifact:
  `logs/go2jump/Nov29_15-39-37_jump-finetune100-linear-20261129-a/model_700.pt`.
  SHA256 `332c7b4839da977a55670d02747b1f1632f8f72a4ea8835704af38878240f73d`.
  Exactly **100 updates (601–700), 6,553,600 control transitions**. Runtime
  selection is `linear`, readiness weights 1/5. Training/saved/live task SHA256
  `fbb043cd95bbdc55e333d1b529a2a737255ac7a632e349cb5f3263d24141f008`.
- The initial saved model 600 matches the parent bitwise in actor, critic,
  actor optimizer and critic optimizer trees. All nine actor and six critic
  tensors change by 700; final model/optimizer tensors are finite. Adaptive LR
  scalar is aligned from 0.001 to the restored actor LR
  `2.0000000000000005e-05`; critic LR remains 0.001. Parent SHA is unchanged.
- A first manual post-run audit used the wrong actor optimizer key and stopped
  with `KeyError: actor_optimizer_state_dict`. The runner actually saves
  `optimizer_state_dict` (`on_policy_runner.py:380`). Correcting this **analysis
  key only** passed all four tree comparisons. No model/training changes or
  additional updates were made; the launcher had already validated these trees.
- Episode-average reward/time fields in relative log records **1–4** are
  undefined because no episodes have finished yet. All 100 direct task and
  learner records are finite; remaining 96 episode-average records are finite.
  Counter/transition denominators use all 100 updates; reported mean reward
  rates use the 96 defined episode averages, not fabricated zeros.
- Logs/artifacts under `/tmp/opencode/jump-exec-20261128/`:
  `linear-training.log`, `linear-training-summary.json`,
  `linear-provenance-first.log`, `linear-provenance.log`.
- Result: **execution/restoration PASS; no training apex observed**. Selected
  launch reward grows, but that change alone cannot validate the hypothesis.

Actual new-budget comparison with the existing V8 control (same 100 updates):

| Measurement | Quadratic control | Linear treatment |
|---|---:|---:|
| Generated readiness progress units | 27,843.0323 | 27,499.9323 |
| Generated readiness completions | 24,586 | 24,174 |
| Stable pretrigger physics samples | 12,249,959 | 12,293,264 |
| Accepted training triggers | 20,288 | 19,763 |
| Finished episodes | 25,616 | 25,368 |
| Readiness deadlines | 4,314 | 4,463 |
| Mean logged readiness-progress rate | 0.244141 | 0.243092 |
| Mean logged readiness-completion rate | 1.014891 | 0.986297 |
| Mean logged selected launch-velocity rate | 0.0000191922 | 0.0011362161 |
| Mean logged launch-delay rate | -0.419052 | -0.412813 |
| Mean logged apex rate | 0 | 0 |
| Mean logged landing rate | 0.318128 | 0.293706 |
| Final action standard deviation | 0.0218112 | 0.0216666 |

These are lifetime counters on **new task instances**, not totals continued
from the parent. Rates are episode-averaged logger metrics, not raw returns or
physical velocities. The roughly **59-fold selected launch-rate increase** is
across different scoring functions and is not a 59-fold motion improvement.

### Verification result — V9 final CPU/Warp evaluations

- Command, for each branch and device: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  uv run --frozen python
  docs/plans/supplements/jump_controller/evaluate_checkpoint.py
  --load_run <run> --checkpoint 700 --original_cfg --device <cuda:0|cpu>
  --seed 17 --replicas 16 --output <output.json>`.
  Runs are the existing V8 control and new linear run identified above;
  no control retraining occurred. Outputs are
  `/tmp/opencode/jump-exec-20261128/linear-eval-{control,linear}-{warp,cpu}.json`
  with matching `.log` files. Analysis command:
  `uv run --frozen python
  /tmp/opencode/jump-exec-20261128/compare_linear_launch.py
  /tmp/opencode/jump-exec-20261128`.
- Expectation: restore the selected score correctly, retain readiness and
  compare **common quadratic exposure-normalized score and physical upward
  velocity**, not selected reward alone. Eligible apices are the relevant
  height-achievement evidence; recovered landing alone is not enough.
- Actual: all four evaluations use the same current task source SHA above.
  Metadata selects `linear` for treatment; the old control is explicitly
  recorded as legacy quadratic. Checkpoint hashes match their pinned artifacts.
  Every height/backend case has **16/16 accepted triggers and readiness
  completions**, no physical/readiness failure or unfinished horizon.
- Logs: the four evaluator logs and `linear-evaluation-summary.{json,log}`
  under the evidence directory above. Selected integrals match their indicated
  common-form integrals; linear integrals are no smaller than quadratic ones.
- Result: **evaluation/provenance PASS; proposed launch improvement NOT
  DEMONSTRATED**. All 192 matched probes have zero scored/eligible apices and
  null height errors. This is not reliable requested-height jumping.

Counts below retain the **16-replica denominator at each height**, including
deadline outcomes. Heights are ordered 0.45 / 0.55 / 0.65 m.

| Policy/backend | Accepted | Confirmed flight | Lifecycle recovered landing | Deadlines | Scored apex |
|---|---|---|---|---|---|
| Quadratic/Warp | 16 / 16 / 16 | 1 / 0 / 0 | 1 / 0 / 0 | 15 / 16 / 16 | 0 / 0 / 0 |
| Quadratic/CPU | 16 / 16 / 16 | 0 / 1 / 0 | 0 / 1 / 0 | 16 / 15 / 16 | 0 / 0 / 0 |
| Linear/Warp | 16 / 16 / 16 | 0 / 0 / 0 | 0 / 0 / 0 | 16 / 16 / 16 | 0 / 0 / 0 |
| Linear/CPU | 16 / 16 / 16 | 0 / 1 / 0 | 0 / 1 / 0 | 16 / 15 / 16 | 0 / 0 / 0 |

Physical/common-score comparison: upward maxima are sampled at **50 Hz**, not
true physics maxima; the table gives the mean of per-replica supported/preflight
maxima. Every replica has eligible samples. The common quadratic score is
`sum(raw quadratic integral) / sum(supported launch duration)`, integrated at
**200 Hz**, not a mean of unequally exposed replica ratios.

| Backend | Height m | Quadratic-policy upward max m/s | Linear-policy upward max m/s | Quadratic-policy common score | Linear-policy common score |
|---|---:|---:|---:|---:|---:|
| Warp | 0.45 | 0.07555 | 0.07061 | 0.0000402914 | 0.0000424024 |
| Warp | 0.55 | 0.06819 | 0.07386 | 0.0000252665 | 0.0000251794 |
| Warp | 0.65 | 0.06589 | 0.07225 | 0.0000167511 | 0.0000201228 |
| CPU | 0.45 | 0.08579 | 0.08140 | 0.0000628648 | 0.0000609046 |
| CPU | 0.55 | 0.08975 | 0.08891 | 0.0000378008 | 0.0000407269 |
| CPU | 0.65 | 0.08858 | 0.08568 | 0.0000279932 | 0.0000286045 |

Small case-level score changes are mixed, not a consistent physical treatment
advantage. Control Warp reevaluation itself differs slightly from V8's earlier
physical diagnostics while preserving event counts; avoid attributing small
single-seed differences to a reliable gain. CPU control diagnostics reproduce
the prior values. Matched heights/backends are not independent training seeds.

### Consequences and next decision

The linear form increases numerical launch credit but **does not unlock a
scored jump in this 100-update continuation**. Readiness remains strong under
nominal mean inference, with slightly fewer stochastic training triggers. The
observed low final action standard deviation persists; this trial does not
separate insufficient exploration, reward scale, action/controller limitations
or event-detection sensitivity as causes of missing apex events.

Keep product defaults quadratic and readiness 1/5. Retain the opt-in selector
and audited study artifacts for reproducibility. No additional training,
exploration tuning, takeoff-event changes, deadline penalties, commit or archive
is authorized. Further intervention requires the user's next phase/scope choice.
The prior curriculum remains in Exec V1–V8; this V9 entry adds the actual new
setup, results and consequences rather than replacing history with a report link.

### Verification result — V9 final workspace audit

- Commands: touched-file `uv run --frozen ruff format --check` and `ruff check`;
  `git diff --check`; explicit changed/untracked-file size and final evaluator
  JSON invariant checks.
- Expectation: formatted focused changes, no whitespace errors or oversized
  session files, correct all-case readiness/apex/error reporting.
- Actual: all six touched Python files pass format/lint; whitespace check
  passes; all 37 session paths satisfy the 100,000-byte guard. Main plan is
  99,893 bytes and retains the linked Exec continuation. All 192 probes have
  ready-history latch true/best fraction 1, accepted trigger, zero eligible
  apex and null height error, matching the tables above.
- Log: terminal verification output; no separate log file.
- Result: **PASS**. No code changes after the full 533-unit/52-colocated/1-Warp
  gate, no additional training, no staging or commits.

## Exec — 2026-11-29 — phase edit (V10 — one-time sigma reset)

### Approval, setup and predicted consequences

The user approved two matched 100-update continuations from the same pinned
checkpoint 600 used in V8/V9: `sigma_control` restores the learned sigma;
`sigma_reset` sets all 12 action standard deviations to **0.05 once**, after
exact restoration verification, and clears only sigma's actor-optimizer state.
Sigma remains a learnable Parameter: no freeze, floor, schedule or repeated reset.
Both branches use quadratic launch scoring, readiness weights 1/5, seed 17,
4096 Warp environments, unchanged PPO/controller/rewards and updates 601–700.
The total approved new training budget is 200 updates; the existing V8 control
is not substituted for the explicitly approved fresh paired control.

The mechanism under test is whether greater initial action exploration discovers
physical launch motion. A higher sampled noise or launch reward alone is not
success: monitor sigma shrinkage, readiness/trigger exposure, common integrated
quadratic score, sampled upward velocity, confirmed flight and eligible apex.
More noise may instead disrupt readiness or shrink rapidly without improvement.
Final checkpoint 700 is fixed in advance for CPU/Warp evaluation, 16 nominal
replicas at each of 0.45/0.55/0.65 m, retaining all failure denominators.
World/RNG state is freshly initialized; actor/critic/optimizer restoration and
adaptive LR alignment follow V8. Only the treatment's sigma tensor and its own
optimizer entry may change after restoration. Parent and product defaults stay
unchanged. Previous Exec entries remain the authoritative earlier curriculum.

The selected parent is checkpoint **600**, whose mean sigma is approximately
0.02655, not the roughly 0.022 of the later V8/V9 checkpoint-700 policies.
Thus 0.05 is about 1.88 times this parent's mean; individual parent sigmas differ
and the treatment intentionally makes all twelve equal initially.

Freshness: product branch remains four commits ahead, config repo three ahead;
existing session and unrelated dirt are preserved, CORL is aligned. Resuming
after completed V9, not restarting implementation. No commit/archive authorized.
Implementation, validation and approved training results follow below.

### Verification result — V10 evaluator metadata preflight

- Command: `uv run --frozen python -m pytest tests/unit_tests/test_go2jump_evaluation.py -q`
  with OMP/MKL threads 1, followed by touched evaluator/test Ruff.
- Expectation: both sigma branches explicitly restore quadratic scoring and
  reject missing or inconsistent runtime metadata; existing branches unchanged.
- Actual: **28 tests passed**. Initial lint found one overlong new error string;
  it was split without behavior changes and is included in the full rerun below.
- Log: terminal output, no separate file. Test PASS; initial lint corrected.

### Verification result — V10 full gate and real checkpoint preparation

- Commands: touched helper/evaluator/tests `ruff check`; default `pytest -q`;
  explicit `pytest gym learning -q`; `pytest tests/unit_tests/test_go2jump_warp.py
  -q -m warp`; `uv build --wheel`. All use frozen uv and OMP/MKL threads 1.
  CPU restoration: `python docs/plans/supplements/jump_controller/finetune_readiness.py
  --branch sigma_reset --device cpu --num_envs 2 --prepare-only
  --run_name jump-sigma-reset-cpucheck-20261129-a` under frozen uv.
- Expectation: all portable/backend/math contracts pass; real checkpoint audits
  prove exactly one optimizer entry removed, sigma still learnable and all
  non-sigma state unchanged before any approved learning update.
- Actual: **566 default tests passed**, 105 deselected; **52 colocated passed**,
  9 skipped/1 deselected; **1 real Warp passed**. Touched Ruff and wheel build
  pass. CPU artifact `Nov29_16-27-34_jump-sigma-reset-cpucheck-20261129-a`
  validates all four restored trees. Sigma optimizer entry 0 contained Adam
  `exp_avg`, `exp_avg_sq`, `step=14400`; only this entry was removed. All twelve
  new values are float32 0.05, mean-policy/critic/other optimizer states unchanged.
  Parent per-action range is 0.011986–0.050433, so this is not an increase in
  every dimension; the proposed equal reset is retained exactly as approved.
- Logs: `/tmp/opencode/jump-exec-20261128/sigma-{ruff,unit,colocated,warp,prepare,build}.log`;
  full intervention details in the CPU artifact's `branch_metadata.json`.
- Result: **PASS**. Whole-repo Ruff still has 64 unrelated pre-existing errors;
  no claim of global lint cleanliness. CPU preparation performed no training.

### Approved paired training command

From the product root, sequential independent branches from the same parent:

```bash
for branch in sigma_control sigma_reset; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
    docs/plans/supplements/jump_controller/finetune_readiness.py \
    --branch "$branch" --updates 100 --device cuda:0 --num_envs 4096
done
```

Each branch receives exactly 100 additional updates, fixed final checkpoint 700;
no repeated intervention during learning. Training and final results follow.

### Verification result — V10 paired training and intervention provenance

- Command: the approved paired launcher command above, teeing each branch to
  `/tmp/opencode/jump-exec-20261128/{sigma_control,sigma_reset}-training.log`.
  Analysis: frozen-uv Python `/tmp/opencode/jump-exec-20261128/summarize_sigma.py
  <run-dir>` produces the respective `*-summary.json` evidence files.
- Expectation: exactly 100 new updates each, isolated initial intervention,
  learnable sigma, and finite task/learner/checkpoint state; physical improvement
  remains a separate hypothesis, not guaranteed by successful execution.
- Actual: both completed updates **601–700**, 6,553,600 control transitions each.
  Saved initial model 600 independently matches parent mean actor/critic and both
  optimizer states, except the approved treatment std and removal of its Adam
  entry. All final checkpoint tensors are finite. The first four relative rows
  in both logs have undefined episode averages before any episode has finished;
  all task/learner metrics and the remaining 96 episode-average rows are finite.
  Counter denominators include all 100 updates; reward-rate means below use the
  96 defined rows. This is the known empty-history condition, not discarded
  failed physics or extra updates.
- Artifacts: control `Nov29_16-28-06_jump-finetune100-sigma_control-20261129-a`,
  reset `Nov29_16-29-45_jump-finetune100-sigma_reset-20261129-a`, under
  `logs/go2jump/`; both select quadratic launch and readiness 1/5.
  Checkpoint-700 SHA256 respectively:
  `9415959dfc2c9b04b4af3fac5d8cea529b994cdfba879a0e7dd7d61d95e28053`,
  `3554e657cec1689b887ad030ffc182fb5c4be39e7a203607933319c27ec0f4b9`.
  Task source SHA256 matches V9/current source:
  `fbb043cd95bbdc55e333d1b529a2a737255ac7a632e349cb5f3263d24141f008`.
- Result: execution/isolation **PASS**; no inference of jump success from this.

| New-budget training measurement | Control | One-time reset |
|---|---:|---:|
| Initial mean sigma | 0.0265457 | 0.0500000 |
| Mean sigma after 20 / 40 / 60 / 80 updates | .02512 / .02390 / .02257 / .02176 | .04440 / .03986 / .03723 / .03480 |
| Final mean sigma | .0211522 | .0326347 |
| Generated readiness progress units | 27,761.03 | 27,991.18 |
| Readiness completions | 24,390 | 22,174 |
| Stable pending physics samples | 12,394,392 | 13,222,828 |
| Accepted triggers | 19,911 | 17,346 |
| Finished episodes / readiness deadlines | 25,610 / 4,508 | 27,157 / 8,315 |
| Mean logged readiness completion reward rate | .99858 | .88812 |
| Mean logged launch velocity reward rate | 1.67449e-5 | 2.04377e-5 |
| Mean logged launch delay reward rate | -.40247 | -.40767 |
| Logged supported-score proxy | 4.57660e-5 | 5.51464e-5 |
| Mean logged apex / landing reward rate | 0 / .32297 | 0 / .20119 |

Consequences so far: sigma was not immediately reset back by training; it
remained elevated throughout the budget while decreasing naturally. Exploration
also reduced complete-readiness/trigger exposure, especially in updates 601–620
(2,014 versus 3,908 triggers; 3,952 versus 948 readiness deadlines). The modest
increase in logged launch credit/proxy is not a measured ballistic takeoff or
proof of benefit: neither branch records apex reward. Direct counters describe
generated events; logged reward rates are episode-normalized, not raw returns.
The intervention includes both the value reset and clearing its optimizer entry,
so their effects are not separately identified by this two-arm experiment.

### Prespecified final physical evaluation

For both new run names above, frozen-uv Python:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run <run-name> --checkpoint 700 --original_cfg \
  --device <cuda:0-or-cpu> --seed 17 --replicas 16 \
  --output /tmp/opencode/jump-exec-20261128/<branch>-eval-<warp-or-cpu>.json
```

Three default target heights are evaluated, with fixed checkpoint selection and
all failure denominators. Results and final consequences follow below.

### Verification result — V10 final evaluation and consequences

- Command: the four prespecified evaluator invocations above; analysis with
  `uv run --frozen python /tmp/opencode/jump-exec-20261128/compare_sigma.py`.
- Expectation: compare final mean-policy physical launch behavior, not sampled
  sigma itself. Require explicit quadratic metadata, matching task source and
  all 16 replicas retained per height/backend, including readiness failures.
- Actual: both branches complete readiness and accept triggers in **96/96**
  probes each. All four evaluation task hashes match training/current source.
  **Zero scored/eligible apices in all 192 probes**, so height errors remain
  null, not zero. No physical/readiness failures or unfinished horizons.
  Best readiness fraction is one and the completion latch is set throughout.
- Evidence: `/tmp/opencode/jump-exec-20261128/{sigma_control,sigma_reset}-eval-{warp,cpu}.{json,log}`
  and `sigma-evaluation-summary.json`; branch model hashes and source above.
- Result: evaluation execution **PASS**; the predicted physical launch benefit
  is **not observed**. This single-seed intervention does not demonstrate that
  exploration generally cannot help, or identify the remaining bottleneck.

| Policy/backend | Confirmed flight by height .45/.55/.65 (each /16) | Recovered landing | Deadlines |
|---|---|---|---|
| Control / Warp | 0 / 0 / 0 | 0 / 0 / 0 | 16 / 16 / 16 |
| Reset / Warp | 0 / 0 / 0 | 0 / 0 / 0 | 16 / 16 / 16 |
| Control / CPU | 0 / 1 / 0 | 0 / 1 / 0 | 16 / 15 / 16 |
| Reset / CPU | 1 / 0 / 1 | 1 / 0 / 1 | 15 / 16 / 15 |

The three CPU recovered trials across both arms are lifecycle recoveries without
a scored apex, **not requested-height successes**. Height cases share seed and
matched replicas; do not treat these as independent reliability trials.

| Backend / goal | Mean supported upward maximum, control → reset (m/s) | Common quadratic score, control → reset |
|---|---|---|
| Warp / .45 | .06607 → .06939 | 3.89777e-5 → 3.07328e-5 |
| Warp / .55 | .07378 → .07434 | 2.63409e-5 → 2.10349e-5 |
| Warp / .65 | .06716 → .07763 | 1.72772e-5 → 1.67391e-5 |
| CPU / .45 | .07899 → .07835 | 5.42198e-5 → 4.04293e-5 |
| CPU / .55 | .08825 → .07482 | 3.81478e-5 → 2.43274e-5 |
| CPU / .65 | .08502 → .08567 | 2.55404e-5 → 2.05729e-5 |

All replicas have eligible supported samples. Velocity is the mean of per-world
maxima sampled at 50 Hz, not the true 200 Hz maximum. The common quadratic score
is the sum of physics-integrated score divided by summed supported launch time;
it is not a mean of per-world ratios or an episode-normalized logger value.
Selected and common quadratic scores coincide in both arms.

**Consequence:** the intervention sustained more exploration for the complete
budget, but disrupted stochastic readiness, did not produce any scored apex,
and yields lower final common launch score in all six backend/height cases.
Sampled upward maxima have mixed changes and remain small. The slight increase
in training launch reward therefore does not establish improved learned jumping.
Retain unchanged product defaults; do not promote sigma reset as a remedy from
this result. No additional reset, freeze, floor, reward tuning or training budget
is authorized. Earlier Exec entries remain intact as the chronological curriculum.
Await the user's phase/direction; no completion/archive or commit performed.

### Verification result — V10 final workspace audit

- Commands: frozen-uv Python checks all 192 JSON replicas and checkpoint/source/
  reward-config provenance against training summaries; touched helper/evaluator/
  tests Ruff; `git diff --check`; modified/untracked product file-size guard.
- Expectation/actual: all replicas accepted/ready-once with best fraction 1;
  zero eligible apices and null errors; all metadata matches. Four touched Python
  files lint/format clean; diff check passes; all 37 session paths are at most
  100,000 bytes (main plan 99,884 bytes). No code edits after the full gate.
- Log: terminal output, no separate audit file. **PASS**. No staging or commits.

## Exec — 2026-11-29 — phase edit (V11 — launch-velocity weight 1 versus 10)

### Approval, setup, hypothesis and consequences to test

User explicitly approved **paired 100+100 additional updates**, two fresh
continuations from the same pinned checkpoint 600 as V8–V10. Branches
`launch_control` and `launch_x10` change only the launch-velocity coefficient:
**1 versus 10**. Both use quadratic scoring, readiness 1/5, delay 1.1, original
checkpoint sigma and all four restored state trees, aligned adaptive actor LR,
seed 17, 4096 Warp environments, unchanged rollout/minibatch/PPO/controller/
guards. Sigma remains normally learnable without any intervention or optimizer
entry deletion. The parent checkpoint, product defaults and previous Exec
curriculum remain intact. This is not a continuation of the sigma-reset branch.

The test is whether stronger launch gradients discover upward push/takeoff;
larger weighted reward alone is a mechanical consequence, not success. Compare
common unweighted physics-integrated quadratic scores, sampled vertical velocity,
readiness exposure, confirmed flight and eligible apex. Stronger credit may
instead encourage contact-retaining oscillations or disrupt readiness.
Prespecify final checkpoint **700** (updates 601–700), CPU and Warp evaluation,
seed 17 and 16 replicas per height .45/.55/.65; retain every failure denominator.
The two additional-update budgets total 200; no checkpoint cherry-picking,
extra training, sigma reset, score-form change or product default change allowed.

Freshness/resumption: existing session dirt is unchanged, product four commits
ahead/config repo three ahead, aligned CORL; preserve unrelated work. Baseline
snapshot `/tmp/opencode/jump-exec-20261128/launchweight-git-baseline.log`.
Resuming after V10, now explicitly Edit. No commit/archive authorized.
Detailed implementation, verification, actual setups/results/consequences follow.

### Edits and initial contract verification

Scope: study launcher/evaluator and their tests only; task reward formulas,
generic runner/PPO/backend and product configs unchanged. Launcher branches
validate parent launch weight 1, apply isolated coefficient overrides, persist
them in the copied config snapshot and exact-compare full reloaded configs.
Both skip sigma intervention. Metadata carries actual reward config and explicit
quadratic shape. Evaluator recognizes the two new branches and rejects missing
or inconsistent shape metadata instead of silently changing behavior.

Commands: frozen-uv targeted `pytest tests/unit_tests/test_go2jump_evaluation.py
-q` and helper/test focused pytest; touched Ruff/format. Actual: **33 evaluator
tests** and **83 helper-focused tests** passed; touched lint/format passed.
Expectation: only the selected coefficient differs and all existing experiment
branches retain their behavior. Log: terminal/agent output, no separate file.
Result: initial contracts **PASS**, full gate and real restoration follow.

### Verification result — V11 full gate and real checkpoint preparation

- Commands: frozen-uv touched `ruff check`, default `pytest -q`, explicit
  `pytest gym learning -q`, `pytest tests/unit_tests/test_go2jump_warp.py -q -m
  warp`, `uv build --wheel`; OMP/MKL threads 1. CPU setup: launcher
  `--branch launch_x10 --device cpu --num_envs 2 --prepare-only
  --run_name jump-launch-x10-cpucheck-20261129-a`.
- Expectation: isolated weight override, exact four-tree restoration, original
  sigma and persistent copied weight-10 config, without any learning in setup.
- Actual: **605 default tests passed**, 105 deselected; **52 colocated passed**,
  9 skipped/1 deselected; **1 real Warp passed**. Touched Ruff and wheel build
  pass. CPU artifact `Nov29_16-50-07_jump-launch-x10-cpucheck-20261129-a`
  passes all restoration/config audits, explicitly selects quadratic launch
  scoring, readiness 1/5 and launch weight 10. No sigma intervention performed.
- Logs: `/tmp/opencode/jump-exec-20261128/launchweight-{ruff,unit,colocated,warp,prepare,build}.log`.
- Result: **PASS**. Existing unrelated whole-repo Ruff baseline remains outside
  scope; skipped optional cases are not passing backend evidence.

### Approved training command

```bash
for branch in launch_control launch_x10; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
    docs/plans/supplements/jump_controller/finetune_readiness.py \
    --branch "$branch" --updates 100 --device cuda:0 --num_envs 4096
done
```

Both independently resume the pinned parent 600, not each other. Tee logs are
`/tmp/opencode/jump-exec-20261128/{launch_control,launch_x10}-training.log`.
Exactly 200 new updates total are authorized, with final checkpoint 700 per arm.

### Verification result — V11 actual training, restoration and observed consequence

Command: the paired launcher loop above. Expectation: exactly 100 additional
updates per arm with all initial mean-policy/critic/optimizer trees identical to
parent, sigma untouched; only treatment launch coefficient differs. Actual:
both complete updates **601–700**, 6,553,600 control transitions per arm. Runs:

- Control: `Nov29_16-50-28_jump-finetune100-launch_control-20261129-a`;
  model 700 SHA256 `29b2103ab396653f4ad6ebe51a1e7873e3b37940cb35bc0ca5257329ff4a01d7`.
- Weight 10: `Nov29_16-52-07_jump-finetune100-launch_x10-20261129-a`;
  model 700 SHA256 `6ba8d9ca15aa650c5f24048e0d475520df33873af7087af401a6ac810b7c0d83`.
- Both task sources SHA256
  `fbb043cd95bbdc55e333d1b529a2a737255ac7a632e349cb5f3263d24141f008`.

Local audit `summarize_launchweight.py` checks saved initial model 600 actor,
critic and both optimizer trees **bitwise equal to parent**, absent sigma
intervention, coefficient/config metadata and parent SHA unchanged. Final
checkpoint tensors are finite. Actor adaptive LR scalar is aligned from .001
to restored actor optimizer LR 2e-5; critic LR .001, same in both arms.
Actual initial per-action sigma mean .0265416, unchanged in both. This is a
direct checkpoint mean, not exactly the logger's cached distribution statistic.

| New-budget measure | Control (weight 1) | Treatment (weight 10) |
|---|---:|---:|
| Generated readiness progress | 27747.38229 | 27590.36564 |
| Readiness completions | 24514 | 24203 |
| Stable pending physics samples | 12234551 | 12354157 |
| Accepted triggers | 20188 | 19750 |
| Finished episodes | 25469 | 25512 |
| Readiness deadlines | 4286 | 4629 |
| Mean logged weighted launch rate | 1.8233341e-5 | 1.7389263e-4 |
| Same rate divided by coefficient | 1.8233341e-5 | 1.7389263e-5 |
| Logged supported-score proxy, unweighted | 4.7820112e-5 | 4.6945345e-5 |
| Mean launch delay rate | -.41941924 | -.40745656 |
| Mean readiness progress/completion rates | .24350849 / .99628110 | .24343297 / .98607694 |
| Mean apex rate | 0 | 0 |
| Mean landing rate | .29686126 | .30270000 |
| Final logged action std | .02171141 | .02196694 |

Reward-rate means use **96 defined episode-average rows**; the first four are
undefined because no episodes have yet finished in the newly initialized worlds.
All 100 task/learner records and later episode averages are finite. Counters and
transition denominators retain the entire 100-update budget. Lifetime counters
restart for these worlds, not parent-plus-new totals. No missing averages are
silently filled with zero. The supported-score proxy comes from episode-logged
rates, not direct physical integration; final evaluation uses the latter.

Weighted launch credit rises about **9.54x**, but after dividing out its 10x
coefficient the component is about **4.6% lower**, not improved. No apex rate
appears during training. This preliminary outcome is not evidence of improved
push-off; final physical probes are prespecified below. It does not prove that
every larger weight or longer budget would fail.

Logs: `/tmp/opencode/jump-exec-20261128/{launch_control,launch_x10}-training.log`,
the corresponding `*-summary.json` (per-action sigma and 20-update blocks), and
`launchweight-training-summary.log`. Analysis command:
`uv run --frozen python /tmp/opencode/jump-exec-20261128/summarize_launchweight.py
<run-path>`. Result: setup/restoration/budget **PASS**; training evidence does not
show improved unweighted launch. No additional training authorized.

### Prespecified final evaluation command

For each of the two run names above and each device `cuda:0` and `cpu`:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run <run-name> --checkpoint 700 --original_cfg \
  --device <device> --seed 17 --replicas 16 \
  --output /tmp/opencode/jump-exec-20261128/<branch>-eval-<backend>.json
```

Saved configs must restore launch coefficient 1/10 and readiness 1/5. Shape stays
quadratic; evaluation uses deterministic actor means, not exploration sampling.
Default height cases .45/.55/.65 are matched per backend/seed. Actual physical
outcomes and consequences follow after these fixed-checkpoint probes.

### Verification result — V11 final CPU/Warp physical evaluation

Command: the evaluator command above, four invocations (two policies, both
backends). Expectation: saved configs reproduce weight 1/10, with mean-policy
physical launch improvement assessed on common unweighted quantities, not on
the scaled reward. Actual: **all 192 trials** complete readiness and accept the
trigger (96 per policy). Every height/backend case retains its denominator 16.
No physical/readiness failures or unfinished horizons. **Zero scored/eligible
apices**, hence all requested-height errors remain null.

| Policy/backend | Confirmed flight .45/.55/.65 | Recovered landing | Deadline .45/.55/.65 |
|---|---|---|---|
| Control / Warp | 0 / 0 / 0 | 0 / 0 / 0 | 16 / 16 / 16 |
| Weight 10 / Warp | 0 / 0 / 0 | 0 / 0 / 0 | 16 / 16 / 16 |
| Control / CPU | 1 / 0 / 0 | 1 / 0 / 0 | 15 / 16 / 16 |
| Weight 10 / CPU | 0 / 0 / 0 | 0 / 0 / 0 | 16 / 16 / 16 |

The single control CPU recovered landing is a lifecycle flag, **not** a
requested-height success: no eligible apex was detected. Treatment has no
confirmed flight in these probes; this does not exclude short unconfirmed gaps.

| Backend / height | Mean supported upward maximum, control → weight 10 (m/s) | Common quadratic score, control → weight 10 |
|---|---|---|
| Warp .45 | .07893692 → .05739247 | 4.9740928e-5 → 2.9840567e-5 |
| Warp .55 | .07806026 → .06093541 | 2.9694532e-5 → 1.9336903e-5 |
| Warp .65 | .07351886 → .06705054 | 2.1437770e-5 → 1.6703263e-5 |
| CPU .45 | .08907495 → .08162931 | 6.8725434e-5 → 5.9168081e-5 |
| CPU .55 | .09021536 → .08248425 | 4.2920383e-5 → 3.5776264e-5 |
| CPU .65 | .08830402 → .08666459 | 3.0049017e-5 → 2.6709514e-5 |

All 16 replicas/case have supported launch samples. Maxima are sampled at
**50 Hz control boundaries**, not true 200 Hz physics maxima. Common score is
sum of raw unweighted quadratic launch integrals / sum of supported duration,
with integrals accumulated at 200 Hz under the original launch mask. It is not
a mean of per-world ratios or an episode-logged reward. Both physical measures
are **lower in all six treatment cases**. Both policies use the same task
source hash; evaluator checkpoint/reward-config hashes match the actual run
artifacts and verify readiness 1/5, selected coefficient and quadratic scoring.

Logs: `/tmp/opencode/jump-exec-20261128/{launch_control,launch_x10}-eval-{warp,cpu}.{json,log}`;
comparison `launchweight-evaluation-summary.json`, generated with local
`compare_launchweight.py`. Result: protocol/config/provenance **PASS**;
predicted physical launch benefit **not observed** in this fixed-budget,
single-training-seed experiment. The matched-height probes are not independent
training runs and do not establish statistical reliability.

### Consequences and scope after V11

Increasing the coefficient from 1 to 10 did not improve the unweighted training
component, supported upward velocities, common normalized score or apex events.
The larger weighted reward was predominantly arithmetic rescaling, not better
takeoff. Keep product launch weight **1**, quadratic scoring, readiness **1/5**
and normal checkpoint sigma behavior unchanged. The opt-in branch remains for
reproduction. This does not identify the root cause or prove all coefficient
choices ineffective; motion/action/controller and event-detection diagnostics
remain separate possible investigations, requiring direction before new scope.

No further training, automatic tuning, commit or archive is authorized. V11's
approved paired budget is exhausted and results are recorded here alongside the
previous training curriculum. Await user selection of the next phase.

### Verification result — V11 final formatting correction

Final format check found only the newly shortened evaluator error message
needed collapsing to one line; applied `ruff format` without semantic change.
The initial check failed before the size audit ran; retain this as a style-check
failure, not a simulator/training failure. Final touched format/lint, focused
evaluator regression tests, diff/size/provenance invariants rerun below.

Final audit actual: all four touched Python files format/lint **PASS**;
**33 evaluator regressions passed**; `git diff --check` **PASS**; all 37 session
files within 100000 bytes (main plan 99868 bytes). All **192** readiness/accepted
trigger/null-apex invariants pass. Terminal output is the audit log; no separate
file. No staging, commits or unrelated cleanup. Full preflight 605/52/1-Warp
evidence remains applicable after the format-only correction.

## Exec — 2026-11-29 — phase edit (V12 — launch coefficient 100)

User approved one **100-additional-update** treatment from the same pinned
checkpoint 600, retaining quadratic scoring, readiness 1/5, delay 1.1, original
sigma/all four restored state trees and V11's seed 17/4096-Warp/PPO geometry.
Only launch coefficient changes to **100**. Reuse V11's weight-1 control
`Nov29_16-50-28_jump-finetune100-launch_control-20261129-a/model_700.pt`, SHA256
`29b2103ab396653f4ad6ebe51a1e7873e3b37940cb35bc0ca5257329ff4a01d7`;
do not retrain control or resume the weight-10/sigma-reset treatment.
Previous Exec setups/results remain the curriculum; this section records only
the new intervention and consequences. Product defaults remain unchanged.

Hypothesis: the 100-fold coefficient might reveal a launch gradient too small
at weight 10. Falsifier: larger weighted reward without improved common raw
quadratic score, sampled supported upward velocity, confirmed flight or scored
apex. Risks include supported oscillations, readiness regression and value-loss
scale changes. Prespecify model 700 after updates 601–700; final CPU/Warp,
seed 17, 16 replicas at each .45/.55/.65 target, all failure denominators.
Existing V11 control evaluations are reused on unchanged task/reward math.

Implementation: add opt-in `launch_x100` launcher override, copied-snapshot
persistence and explicit quadratic evaluator metadata, extend existing config/
restoration/parent-immutability tests. No generic runner/task/backend/default
edits or sigma interventions. Dirty baseline unchanged, saved at
`/tmp/opencode/jump-exec-20261128/launch100-git-baseline.log`; product/config
unpushed commits and unrelated dirt preserved, CORL aligned, GPU idle.
Edit requested explicitly; no extra budget, commit or archive authorized.

### Verification result — V12 preflight

Commands: frozen-uv touched format/Ruff, `pytest -q`, explicit `pytest gym
learning -q`, `pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`,
`uv build --wheel`; CPU launcher `--branch launch_x100 --device cpu
--num_envs 2 --prepare-only --run_name jump-launch-x100-cpucheck-20261129-a`.
OMP/MKL threads 1. Expectation: isolated coefficient, unchanged sigma/state,
copied-config round-trip and correct additional-update budget before learning.
Actual: **625 default passed**, 105 deselected; **52 colocated passed**,
9 skipped/1 deselected; **1 real Warp passed**. Touched format/Ruff/build pass.
Real CPU artifact `Nov29_17-19-41_jump-launch-x100-cpucheck-20261129-a` verifies
all four restored checkpoint trees and config checks, readiness 1/5,
quadratic form and launch coefficient 100. No learning in this preparation.
Logs: `/tmp/opencode/jump-exec-20261128/launch100-{ruff,unit,colocated,warp,prepare,build}.log`.
Result: **PASS**; optional skips are not backend evidence, unrelated whole-repo
Ruff baseline remains unchanged.

### Approved training command and fixed-budget execution

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/finetune_readiness.py \
  --branch launch_x100 --updates 100 --device cuda:0 --num_envs 4096
```

Tee log `/tmp/opencode/jump-exec-20261128/launch_x100-training.log`.
Only this treatment is trained; V11 control is reused. Actual artifact/results
follow; no automatic continuation beyond model 700 is approved.

### Verification result — V12 completed training and restoration

Command: approved launcher above, one treatment only. Expectation: 100 updates
601–700 with coefficient 100, exact initial restoration/no sigma intervention,
finite learned tensors, physical benefit evaluated separately from scaling.
Actual artifact: `logs/go2jump/Nov29_17-20-02_jump-finetune100-launch_x100-20261129-a/model_700.pt`.
Checkpoint SHA256 `ac0bf38cc9058ed4c6ca6d9d4432d85f1dc2ffc5d098a68cd992a9af9a0ef0a8`;
task SHA256 `fbb043cd95bbdc55e333d1b529a2a737255ac7a632e349cb5f3263d24141f008`,
same task code as V11 control. Local `summarize_launchweight.py` confirms
all four initial checkpoint trees equal the unchanged parent, no sigma
intervention, intended coefficient/form and finite final checkpoint tensors.
Adaptive LR scalar aligns .001 to restored actor optimizer LR 2e-5; critic
LR remains .001, matching control. **PASS** for execution/restoration, not for
learning the requested height.

Exactly 100 new updates / 6,553,600 control transitions / 26,214,400 physics
samples. The first four relative log records have undefined episode averages
before any finished episode; all task/learner records are finite. Reward means
below use the 96 defined episode-average rows; counter denominators use all 100.

| New-budget measurement | Reused V11 control (1) | Treatment (100) |
|---|---:|---:|
| Generated readiness progress units | 27747.3823 | 27644.6990 |
| Readiness completions | 24514 | 24327 |
| Stable pending physics samples | 12234551 | 12328806 |
| Accepted triggers | 20188 | 19948 |
| Finished episodes | 25469 | 25543 |
| Readiness deadlines | 4286 | 4492 |
| Mean logged readiness progress | .243508495 | .243098123 |
| Mean logged readiness completion | .996281095 | .996451838 |
| Mean weighted launch-velocity rate | .0000182333410 | .00173646829 |
| Launch rate divided by coefficient | .0000182333410 | .0000173646829 |
| Unweighted logged supported-score proxy | .0000478201122 | .0000466041329 |
| Mean launch-delay rate | -.419419240 | -.409859599 |
| Mean apex rate | 0 | 0 |
| Mean landing rate | .296861257 | .312875893 |
| Final learned mean sigma | .0217114054 | .0213227924 |

Weighted launch credit grows about 95.2-fold, while coefficient-adjusted credit
is about 4.8% lower. This is not a 95-fold physical improvement. Readiness
exposure is similar and training apex credit remains exactly zero. Physics
evaluation determines whether the learned mean policy improved takeoff.
Logs: `/tmp/opencode/jump-exec-20261128/launch_x100-training.log`,
`launch_x100-summary.json` (including 20-update blocks and per-action sigma).

Final evaluation command: frozen-uv `evaluate_checkpoint.py --load_run
Nov29_17-20-02_jump-finetune100-launch_x100-20261129-a --checkpoint 700
--original_cfg --device cuda:0|cpu --seed 17 --replicas 16 --output <path>`.
Outputs `/tmp/opencode/jump-exec-20261128/launch_x100-eval-{warp,cpu}.{json,log}`;
reuse V11's `launch_control-eval-{warp,cpu}.json` on identical task code.

### Verification result — V12 physical comparison and consequences

Expectation: stronger coefficient produces measurable unweighted launch/ascent
benefit, not only numerically larger weighted credit. Actual final-700 probes
completed with saved coefficient 100, matching checkpoint/task hashes. All 96
treatment and 96 reused-control trials reach readiness/accept the trigger. No
physical failure, readiness failure or unfinished horizon; **zero eligible or
scored apices**, hence height errors remain null, not zero.

| Policy/backend | Confirmed flight at .45/.55/.65 (each /16) | Recovered landing | Deadlines |
|---|---|---|---|
| Control/Warp | 0 / 0 / 0 | 0 / 0 / 0 | 16 / 16 / 16 |
| Weight 100/Warp | 0 / 0 / 1 | 0 / 0 / 1 | 16 / 16 / 15 |
| Control/CPU | 1 / 0 / 0 | 1 / 0 / 0 | 15 / 16 / 16 |
| Weight 100/CPU | 0 / 2 / 4 | 0 / 2 / 4 | 16 / 14 / 12 |

Thus treatment has 7/96 confirmed-flight/lifecycle-recovery events versus
control 1/96. These are **not requested-height successes**: none had a scored
apex. Do not interpret the helper's `final_success_after_recovery` label as
height success or general reliability.

| Backend/target | Mean sampled supported upward max: control → 100 (m/s) | Raw quadratic score: control → 100 |
|---|---|---|
| Warp/.45 | .0789369 → .0545893 | 4.97409e-5 → 3.09682e-5 |
| Warp/.55 | .0780603 → .0586237 | 2.96945e-5 → 1.87387e-5 |
| Warp/.65 | .0735189 → .0608860 | 2.14378e-5 → 1.38073e-5 |
| CPU/.45 | .0890750 → .0761030 | 6.87254e-5 → 5.26639e-5 |
| CPU/.55 | .0902154 → .0845259 | 4.29204e-5 → 3.43014e-5 |
| CPU/.65 | .0883040 → .0812042 | 3.00490e-5 → 2.40208e-5 |

All 16 replicas per case had eligible supported samples. Maxima are 50 Hz
control-boundary samples, not true 200 Hz physical maxima. Raw score is summed
unweighted physics-integrated quadratic credit divided by summed supported
launch duration, not a mean of per-world ratios or a weighted logger rate.
Both physical diagnostics are lower in all six treatment cases despite more
flight/recovery detections. Single training seed and matched-height nominal
replicas do not establish statistical significance or independent reliability.

**Consequence:** the approved coefficient-100 test executed correctly but did
not demonstrate the desired upward launch/height benefit. It increased weighted
credit mechanically and changed event incidence, without any scored apex. This
does not prove the coefficient can never help or isolate controller, detection,
exploration and reward-shaping causes. Leave default launch coefficient 1,
quadratic form, readiness 1/5 and normal learned sigma unchanged. No further
training/tuning, commit or archive is authorized; await user direction.

Logs: `/tmp/opencode/jump-exec-20261128/launch_x100-eval-{warp,cpu}.{json,log}`,
reused `launch_control-eval-{warp,cpu}.json`, and
`launch100-evaluation-summary.json` generated by local `compare_launchweight.py`
(also retains V11's weight-10 context; no additional control training).
Result: **PASS execution/provenance; requested-height behavior unmet**.

### Verification result — V12 final workspace audit

Commands: touched four-file Ruff format/check; `git diff --check`; Python
file-size and final-evaluation checkpoint/task/readiness/null-apex assertions.
Expectation: documented artifacts agree, no oversized session docs or whitespace
regressions, and defaults/unrelated work preserved. Actual: all checks **PASS**,
37 session paths under 100000 bytes; root plan 99857 bytes; all 192 reused-control
and treatment evaluation invariants pass. Log: terminal output, no separate
audit file. No code edits after the 625/52/1-Warp full gate; no staging/commit.

## Exec — 2026-11-29 — phase edit (V13 — launch delay 1.1 versus 0.1)

### Approval, mechanism and fixed setup

Following V12, read-only 200 Hz replay reproduced all seven support-loss events:
two consecutive 5 ms below-5 N foot-force samples, descending at confirmation,
no qualified ascent/apex, yet each earned landing bonus 5. Full trigger-to-gap
profiles showed maximum upward speeds .059–.135 m/s versus ballistic estimates
2.09–2.60 m/s. Evidence: `/tmp/opencode/jump-exec-20261128/launch100-flight-inspection.log`
and `launch100-trigger-velocity-profile.log`. This is contact-force evidence, not
proof of geometric foot clearance. Source already intentionally stops both launch
credit and delay during unsupported samples and permanently at confirmed flight;
thus losing support can replace a negative combined launch rate with zero. No
source changes or training were made during that Discussion inspection.

User now explicitly approves **paired 100+100 additional updates** in Edit:
`delay_control` uses launch delay **1.1**, `delay_low` **0.1**. Both restore pinned
parent600 (`Nov29_12-57-20_jump-gpu600-readiness-20261129-a`, SHA
`ce98c3b59d23255441f10abc6088b083b1f7f0dd9dc47bf8537df68d06d40739`),
velocity coefficient **1**, quadratic scoring, readiness **1/5**, original sigma,
actor/critic/both optimizer trees and aligned adaptive LR. Fixed seed17,4096 Warp
worlds, rollout65536, minibatch32768, unchanged PPO/controller/guards/rewards
otherwise; fresh simulator/RNG, updates601–700, final checkpoint700 selected
before training. No sigma intervention or freeze. Parent/defaults remain intact.

Hypothesis: lower preparation cost reduces pressure to terminate launch through
support loss and permits useful upward acceleration. Falsifiers include unchanged
or lower raw launch score/physical velocity, no eligible apex, or reduced readiness.
Risk: waiting/oscillating becomes cheaper; the landing-bonus shortcut is **not**
fixed by this experiment. Compare common unweighted 200 Hz quadratic score,
50 Hz sampled upward maxima, readiness exposure, flight/apex and all failures;
reduced delay penalty or larger total return alone is not physical progress.

Prespecified CPU and Warp final evaluation: saved configs, seed17,16replicas each
at .45/.55/.65 m, all-case denominators, no checkpoint cherry-picking. Budget200
total additional updates, no automatic extension/default promotion/commit/archive.
Freshness unchanged from V12: product ahead4/config ahead3, existing session dirt
preserved, CORL aligned. Resuming the approved plan at V13, not a fresh task.

Implementation changes only study branch overrides/metadata/tests: copied saved
config must persist delay1.1/.1; parent must have delay1.1 and velocity1; complete
config/state audits remain required. Previous Exec curriculum is retained above.

### Verification result — V13 preflight

Commands from product root (frozen uv, OMP/MKL threads1 for pytest/setup): touched
four-file `ruff format`/`ruff check`; `python -m pytest -q`;
`python -m pytest gym learning -q`;
`python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`;
`python docs/plans/supplements/jump_controller/finetune_readiness.py --branch delay_low --device cpu --num_envs 2 --prepare-only --run_name jump-delay-low-cpucheck-20261129-a`;
`uv build --wheel`. Expectation: unchanged contracts, exact restoration, only
approved overrides persisted, no training during prepare-only. Actual: **672
default tests passed/105 deselected,52 colocated passed/9 skipped/1 deselected,
1 real Warp passed**; touched format/Ruff and build pass. Real CPU prepare
`logs/go2jump/Nov29_19-06-14_jump-delay-low-cpucheck-20261129-a` passes full
configuration/state audits with delay .1, velocity1, readiness1/5, quadratic
selection and additional100 budget. Logs `/tmp/opencode/jump-exec-20261128/delay-{ruff,unit,colocated,warp,prepare,build}.log`.
**PASS**; unrelated whole-repository Ruff baseline remains unresolved and skips
are not backend proof. Temporary analysis/doc patch envelopes were initially
rejected atomically for syntax errors and corrected; no partial edits occurred.

Approved training command, sequential independent parent600 forks:

```bash
for branch in delay_control delay_low; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
    docs/plans/supplements/jump_controller/finetune_readiness.py \
    --branch "$branch" --updates 100 --device cuda:0 --num_envs 4096
done
```

Logs `/tmp/opencode/jump-exec-20261128/{delay_control,delay_low}-training.log`.

### Verification result — V13 completed training and restoration

The approved sequential command completed exactly100 additional updates per arm,
601–700, each6,553,600 control transitions/26,214,400 physics samples. Local audit
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python /tmp/opencode/jump-exec-20261128/summarize_delay.py <run-dir>`
checks the four saved initial model600 state trees bitwise against parent600,
unchanged parent SHA, no sigma intervention, explicit quadratic form, actual
weights, and all final checkpoint tensors finite. Actual: all **PASS**. Initial
adaptive LR alignment is unchanged from V8: scalar .001 to restored actor
optimizer2e-5, critic .001. All task/learner records finite; episode-average rows
1–4 are undefined because no episode has finished. Reward means use96 defined
rows; counter/budget denominators retain all100. Do not treat this as a physics
NaN or claim100 fully finite episode-average records.

Artifacts, under `logs/go2jump/`:

- Control: `Nov29_19-06-50_jump-finetune100-delay_control-20261129-a/model_700.pt`,
  SHA `d04daa20a446e9456bc8bc625d840d53206b7d066c13a8b1d8757350f55db994`.
- Low delay: `Nov29_19-08-29_jump-finetune100-delay_low-20261129-a/model_700.pt`,
  SHA `5d2880c95b63f044b8a501530d5b76e8b8789def1ad1525a4c84424a11490841`.
- Shared task SHA `fbb043cd95bbdc55e333d1b529a2a737255ac7a632e349cb5f3263d24141f008`.

| Whole additional100-update budget | Delay1.1 | Delay.1 |
|---|---:|---:|
| Generated readiness progress units | 27811.2823 | 28462.2491 |
| Readiness completions | 24396 | 25635 |
| Stable pretrigger physics samples | 12315865 | 11618141 |
| Accepted triggers | 20083 | 22165 |
| Finished episodes | 25761 | 26060 |
| Readiness deadlines | 4684 | 3784 |
| Mean logged readiness progress | .2457353 | .2468750 |
| Mean logged readiness completion | 1.0144243 | 1.0535944 |
| Mean logged launch velocity | 1.8391346e-5 | 1.9278295e-5 |
| Mean logged launch delay | -.4140070 | -.0417676 |
| Exposure proxy corrected for actual delay coefficient | 4.8865072e-5 | 4.6156082e-5 |
| Mean logged apex | 0 | 0 |
| Mean logged landing | .3250354 | .3122482 |
| Final mean learned sigma | .0217607 | .0211045 |

Consequences so far: more triggers (+10.4%) and a modest4.8% higher logged
velocity term, but the exposure proxy falls5.5%; cheaper delay mechanically
improves returns. No training apex. Final physical probes, not those episodic
rate differences, decide the launch comparison. The proxy removes the actual
delay coefficient (.1 rather than incorrectly assuming1.1); it is not a direct
physical velocity or ratio of summed physical integrals.

Evidence `/tmp/opencode/jump-exec-20261128/{delay_control,delay_low}-summary.json`
(also20-update blocks/per-action sigma), `delay-training-summary.log` and training
logs. **PASS execution/provenance; no requested-height conclusion from training.**

Fixed final evaluation command for each run/backend:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run <above-run> --checkpoint 700 --original_cfg \
  --device <cuda:0|cpu> --seed 17 --replicas 16 \
  --output /tmp/opencode/jump-exec-20261128/<branch>-eval-<backend>.json
```

Expectation: correctly restored delay selection, matched physical evidence and
all-case failure denominators, not merely reduced cost. Logs use same output
prefix with `.log`; final results follow below.

### Verification result — V13 final CPU/Warp evaluation

Above four prescribed evaluations completed. `uv run --frozen python /tmp/opencode/jump-exec-20261128/compare_delay.py`
validates selected quadratic form, saved reward configs (velocity1, delay1.1/.1),
checkpoint identity, shared task SHA and16-world denominators. Actual all192
replicas accepted triggers; no physical/readiness failure or unfinished horizon.
**Zero scored/eligible apices and null height errors in all192**.

| Arm/backend | Confirmed flight .45/.55/.65 (each /16) | Recovered lifecycle | Deadline |
|---|---|---|---|
| Control/Warp | 0/0/0 | 0/0/0 | 16/16/16 |
| Control/CPU | 0/0/0 | 0/0/0 | 16/16/16 |
| Low delay/Warp | 0/0/1 | 0/0/1 | 16/16/15 |
| Low delay/CPU | 1/0/0 | 1/0/0 | 15/16/16 |

These two low-delay `final_success_after_recovery` flags are lifecycle recovery,
**not requested-height success**. The earlier contact-loss shortcut remains
possible; these particular new events have not received a200Hz trajectory audit.

| Backend/goal | Supported upward max m/s, control → low delay | Common quadratic score, control → low delay |
|---|---|---|
| Warp/.45 | .0817768 → .0522200 | 5.1553883e-5 → 3.1109035e-5 |
| Warp/.55 | .0810633 → .0560909 | 2.8453148e-5 → 1.8266754e-5 |
| Warp/.65 | .0712641 → .0647418 | 1.6176053e-5 → 1.4896356e-5 |
| CPU/.45 | .0908717 → .0736774 | 5.9786832e-5 → 4.2438974e-5 |
| CPU/.55 | .0876903 → .0798186 | 3.8816474e-5 → 2.6300309e-5 |
| CPU/.65 | .0868304 → .0781418 | 2.6532050e-5 → 2.4309165e-5 |

All16 worlds/case have supported samples. Maxima are means of per-world **50Hz
sampled** supported/preflight upward maxima, not true physics maxima. Score is
sum of unweighted **200Hz** launch integrals divided by sum supported duration,
not a mean of per-world ratios or episodic logger rates. Both physical diagnostics
are lower in all six treatment cases despite modestly higher training reward
and greater trigger exposure. One training seed and matched-height probes are
not independent reliability trials; no statistical/general superiority claim.

Consequences: lowering delay here **did not unlock meaningful upward launch**.
Retain default delay1.1/velocity1/quadratic/readiness1/5 and original sigma
behavior. This result neither fixes nor isolates landing qualification, short
contact gaps, exploration, controller authority or reward gradients. No additional
training, reward changes, commit or archive authorized; user direction is needed
before choosing another experiment or fix. Previous Exec curriculum is unchanged.

Evidence `/tmp/opencode/jump-exec-20261128/{delay_control,delay_low}-eval-{warp,cpu}.{json,log}`,
`delay-evaluation-summary.json` and training summaries above. **PASS execution/
provenance; requested-height behavior unmet, delay benefit unobserved.**

### Verification result — V13 final workspace audit

Commands: four-file Ruff format/check, `git diff --check`, Python size/provenance/
readiness/null-apex assertions over final JSONs. Expectation: reproducible artifacts,
no whitespace or size regression, preserved defaults. Actual: **PASS**, all192
evaluation invariants,37 session paths under100000 bytes; main plan99846 bytes.
Terminal output only, no separate audit log. No code edits after672/52/1-Warp
full gate, no staging/commit; known unrelated Ruff baseline remains outside scope.

## Exec — 2026-11-29 — phase edit (V14 — contact-and-velocity versus velocity exit)

### Approval, exact criteria and fixed protocol

User approved Edit and two100-update continuations from pinned parent600, reusing
the existing A-only control instead of another control training run. Baseline:
V13 `Nov29_19-06-50_jump-finetune100-delay_control-20261129-a/model_700.pt`, SHA
`d04daa20a446e9456bc8bc625d840d53206b7d066c13a8b1d8757350f55db994`.
Parent600 remains `Nov29_12-57-20_jump-gpu600-readiness-20261129-a`, SHA
`ce98c3b59d23255441f10abc6088b083b1f7f0dd9dc47bf8537df68d06d40739`.

- A: all four foot normal forces below/equal5N for confirmed10ms; the current
  sample must still be detached. This is threshold-defined contact, not geometric
  clearance. Legacy baseline behavior is preserved as default.
- B1: current world body-origin upward velocity `vz>0` and
  `vz >= sqrt(2*9.81*max(goal_height-root_z,0))`. This is body velocity, not COM;
  ballistic prediction remains approximate, particularly during support.
- `exit_contact_velocity`: **A and B1 simultaneously** at one physics sample.
  Never combine independent earlier A/B achievements.
- `exit_velocity`: B1 alone, regardless of contact. Either new completion latches
  once until masked reset; launch delay/shaping stop on completion, not mere
  support loss. Until completion they remain active through gaps/confirmed flight
  and recontact, subject to existing lifecycle termination/failure/deadline.

This treatment includes removal of the legacy supported-only/first-flight reward
mask; otherwise A would still silently terminate launch. It is not purely an
extra threshold within the old mask. Landing/apex/safety/timeout logic is unchanged:
in particular an existing stable-landing outcome can end an event without B1;
that competing lifecycle exit must be reported, not mislabeled B1 achievement.
Landing-bonus qualification is deliberately not fixed in this ablation.

Both treatments: quadratic velocity score1, delay1.1, readiness1/5, original
checkpoint sigma and exact actor/critic/two-optimizer restoration, adaptive LR
alignment, fresh simulator/RNG, seed17,4096 Warp worlds, unchanged PPO and geometry
(rollout65536,minibatch32768,24 gradient steps), updates601–700. No sigma reset,
COM substitution, observation changes or new policy input. Source audit confirms
actor has angular velocity, projected gravity, trigger time/goal, joint position/
velocity/targets and oscillator; **no base/COM linear or vertical velocity**.
Critic alone has `base_lin_vel` and `base_height`; do not confuse privileged
reward/event measurements with actor observations.

Hypothesis: velocity-conditioned exit removes cost escape through tiny unloading
and promotes meaningful upward push. Falsifiers: no B1 achievements/apices,
unchanged/lower physical velocity, or only lifecycle-recovery bonuses. Final700
CPU/Warp saved-config evaluations, seed17,16replicas at .45/.55/.65 retain all
failure denominators. Compare raw common scores but distinguish new all-launch
integration from legacy supported-only exposure; larger eligible exposure alone
is not improved motion. Re-evaluate existing control if needed for common schema,
without retraining it. Budget200 total new updates; no automatic extension,
default promotion, commit or archive. Previous Exec curriculum remains intact.

Freshness: same product/config branches, ahead4/ahead3, prior session dirt
preserved and CORL aligned. Snapshots `/tmp/opencode/jump-exec-20261128/exit-git-baseline-{product,config}.log`.
Resuming approved plan in Edit at V14. Implementation/tests and actual results
follow; runtime-only exit selection must persist in branch metadata, legacy
artifacts explicitly restore contact mode.

### Verification result — V14 implementation and preflight

- Commands: `uv run --frozen ruff format/check` on seven touched Python files;
  `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest -q`;
  same prefix `python -m pytest gym learning -q`;
  `python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`;
  `python docs/plans/supplements/jump_controller/finetune_readiness.py --branch exit_velocity --device cpu --num_envs 2 --prepare-only --run_name jump-exit-velocity-cpucheck-20261129-a`;
  `uv build --wheel`.
- Expectation: isolated selectable criteria, unchanged default, actor exclusion,
  valid copied artifacts/restoration, real backend smoke and build.
- Actual: **813 default tests passed,105deselected;52colocated passed,9skipped,
  1deselected;1 real Warp passed**. Touched format/Ruff and wheel build PASS.
  Real CPU prepare-only `Nov29_19-33-38_jump-exit-velocity-cpucheck-20261129-a`
  verifies all four restored state trees, full active config/snapshot, quadratic
  score, velocity exit, unchanged weights and100additional-update budget. No
  learning in prepare-only. Focused core/observation/exit tests77passed.
- Archived-default oracle: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python /tmp/opencode/jump-exec-20261128/verify_quadratic_equivalence.py` compares
 8192 synthetic worlds each onCPU/CUDA at dt.005/.02 against hash-pinned parent
 source. Default contact velocity/delay integrals remain **bitwise equal** in all
 four cases. This validates reward math reuse, not identical stochastic training.
- Logs: `/tmp/opencode/jump-exec-20261128/exit-{ruff,unit,colocated,warp,prepare,build,core,contact-equivalence}.log`.
- Result: PASS; optional skips not claimed backend evidence. Known unrelated
  whole-repo Ruff baseline remains outside scope. Runtime selections recorded in
  metadata; saved config alone is not sufficient to resume this intervention.

### Approved V14 training command

From product root, sequential independent forks (not sequential continuation):

```bash
for branch in exit_contact_velocity exit_velocity; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
    docs/plans/supplements/jump_controller/finetune_readiness.py \
    --branch "$branch" --updates 100 --device cuda:0 --num_envs 4096
done
```

Each loads parent600; final700 fixed in advance. Evidence tee logs
`/tmp/opencode/jump-exec-20261128/{exit_contact_velocity,exit_velocity}-training.log`.
No redundant A-control training or automatic extra budget.

### Verification result — V14 completed training and checkpoint audit

Command: approved loop above, then
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python /tmp/opencode/jump-exec-20261128/summarize_exit.py <run_dir>`.
Expectation: each treatment receives exactly100new updates with unchanged parent
state except runtime exit selection, finite checkpoint tensors and inspectable
per-term learning signals. Actual: both completed updates601–700, each6,553,600
control transitions/26,214,400physics samples. Four initial actor/critic/optimizer
trees match parent **exactly**; no sigma intervention, all final tensors finite,
parent SHA unchanged. LR scalar .001 aligned to restored actor optimizer2e-5,
critic LR .001. Result: artifact/restoration PASS; learning outcome below.

Artifacts in `logs/go2jump/`:
- `Nov29_19-34-22_jump-finetune100-exit_contact_velocity-20261129-a/model_700.pt`,
  SHA `b6c4f5cfbdc8c39ad384e19f9243fd693ed65224425d883c0e198dc4a6762ce1`.
- `Nov29_19-36-01_jump-finetune100-exit_velocity-20261129-a/model_700.pt`,
  SHA `20078c657ed9e610e275302b6e32b982c5ade166dab087b40a3a0577fb2ab178`.
- Both task source SHA
  `483d408e588f9cc80b8194af13733f210884bf0dbf6514c6d5635726b9f2bef5`.

| New100-update metric | A and B1 | B1 alone |
|---|---:|---:|
| Generated best-readiness progress units |27759.79895|27520.33235|
| Readiness completions |24350|24179|
| Stable pending physics samples |12281483|12346224|
| Accepted triggers |19945|19768|
| Finished episodes |25691|25443|
| Readiness deadlines |4641|4568|
| Mean logged progress rate |.2449526734|.2421257493|
| Mean logged completion rate |1.004270607|.986816353|
| Mean logged launch velocity rate |.00001802216504|.00001813073855|
| Mean logged launch delay rate |−.439128474|−.438051975|
| Mean logged apex rate |0|0|
| Mean logged landing rate |.312277069|.287944494|
| Final mean action sigma |.0217438992|.0218158420|

Relative log indices1–4 have undefined episode-average rewards/time before first
finished episode, as in prior resumed trials; all100task/learner records and96
available episode averages finite. Table reward means use96available records;
counter/transition denominators retain all100updates. Direct counters restart
with fresh worlds, not parent cumulative totals. No direct cumulative B1 counter
was added to training; zero apex rate alone does not prove zero training-time B1
achievement. Final evaluation explicitly records `launch_complete`.

Both velocity terms remain tiny and no training apex is scored; no physical
benefit can be inferred from these means. Logs and JSON20-update blocks,
per-action sigmas and audit fields:
`/tmp/opencode/jump-exec-20261128/{exit_contact_velocity,exit_velocity}-{training.log,summary.json}`.

### V14 prespecified final evaluation command

For each treatment run above and reused A-only V13control, on `cuda:0` then`cpu`:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run <run_name> --checkpoint 700 --original_cfg --device <device> \
  --seed 17 --replicas 16 \
  --output /tmp/opencode/jump-exec-20261128/<branch>-exit-eval-<backend>.json
```

The old control is replayed under the same current diagnostic schema/source,
explicit legacy contact mode, not retrained. Expectation: all-case readiness,
selected-exit achievements, flight/apex/recovery/timeout and physical velocities
distinguish effects without mistaking differently masked scores for equivalent
exposure. Final results follow after all six probes.

### Verification result — V14 final CPU/Warp evaluation and consequences

Command: six fixed probes above, then
`uv run --frozen python /tmp/opencode/jump-exec-20261128/compare_exit.py`.
Expectation: compare selected-exit achievement and actual upward motion, not just
contact-loss flags or differently masked reward averages. Actual: all288nominal
replicas ready and accepted. **Neither velocity-based policy reaches B1 in any
of its96probes. All three policies have zero scored/eligible apices and null
height errors.** No physical/readiness failures or unfinished horizon. Result:
measurement/provenance PASS; predicted physical-launch benefit **unobserved**.

Each row contains16replicas; heights .45/.55/.65 ordered. `launch_complete` means
the selected runtime exit, not landing; A-only control also has zero A exits in
this replay. The one recovered trial explicitly has `launch_complete=false`.

| Policy/backend | Selected exit counts | Flight/touchdown/recovery counts | Deadlines |
|---|---|---|---|
| Reused A-only / Warp |0/0/0|0/0/0|16/16/16|
| Reused A-only / CPU |0/0/0|0/0/0|16/16/16|
| A and B1 / Warp |0/0/0|0/1/0|16/15/16|
| A and B1 / CPU |0/0/0|0/0/0|16/16/16|
| B1 only / Warp |0/0/0|0/0/0|16/16/16|
| B1 only / CPU |0/0/0|0/0/0|16/16/16|

Physical comparison below uses the **same active-trajectory observation mask**:
mean of each world's maximum sampled upward body velocity, m/s. Each case has16
eligible sampled worlds. Maxima are50Hz control snapshots, not200Hz extrema.

| Backend / goal | A-only | A and B1 | B1 only |
|---|---:|---:|---:|
| Warp / .45 |.0787849120|.0658649299|.0510882543|
| Warp / .55 |.0824478518|.0634274194|.0632464988|
| Warp / .65 |.0692029675|.0686836060|.0585643307|
| CPU / .45 |.0908716747|.0840805529|.0884664227|
| CPU / .55 |.0876902937|.0805129077|.0833034354|
| CPU / .65 |.0868303826|.0895876131|.0876226901|

No consistent velocity gain: both treatments lower in five of six cases, slightly
higher only CPU/.65. Readiness works but full ballistic speed is still not
achieved. Zero B1 in both treatments means the experiments do not yet establish
which criterion is preferable once meaningful upward takeoffs occur.

Selected-mask normalized quadratic scores (sum raw200Hz integrals / sum eligible
launch duration) are retained for accounting, **not an equal-exposure comparison
against A-only**. Legacy A integrates supported/preflight; treatments also include
unsupported intervals until selected exit or lifecycle end. Historical
`supported_launch_duration_s` aliases `launch_duration_s`, so its name alone must
not be interpreted as support-only exposure in new modes.

| Backend / goal | A-only selected score | A and B1 selected score | B1-only selected score |
|---|---:|---:|---:|
| Warp/.45 |4.88822334e-5|3.49263529e-5|2.44603786e-5|
| Warp/.55 |3.05729583e-5|1.94496927e-5|1.91962268e-5|
| Warp/.65 |1.65105538e-5|1.64978145e-5|1.25248027e-5|
| CPU/.45 |5.97868322e-5|5.56751019e-5|5.40007585e-5|
| CPU/.55 |3.88164740e-5|3.31613496e-5|3.17737725e-5|
| CPU/.65 |2.65320502e-5|2.76683450e-5|2.54281530e-5|

All six probes use current task sourceSHA
`483d408e588f9cc80b8194af13733f210884bf0dbf6514c6d5635726b9f2bef5`,
correct policy checkpointSHA, runtime exit/form provenance and original weights.
CPU control physical values reproduce V13; Warp control values vary slightly
between replays, with event counts unchanged. Do not infer statistical confidence
from small differences: one training seed, matched nominal heights, not independent
training replications or a reliability guarantee.

Consequence: no default promotion or extra training. Runtime selectors remain
opt-in for reproduction; A-only/quadratic/default weights and original actor
observations unchanged. The A-and-B1 Warp/.55 lifecycle recovery without B1
demonstrates the deliberately unfixed competing exit: stable landing can still
stop launch shaping through `outcome=1` and earn landing payment before valid
launch achievement. That is **not** success under A-and-B1. This trial therefore
removes contact loss as a direct launch-cost escape, but does not eliminate every
reward/lifecycle shortcut. Fixing landing qualification requires separate approval.
No new failure cause is proven; controller capability, reward scale, partial
observability and exploration remain hypotheses, not diagnosed facts.

Evidence:
`/tmp/opencode/jump-exec-20261128/{control,exit_contact_velocity,exit_velocity}-exit-eval-{warp,cpu}.{json,log}`
and `exit-evaluation-summary.json` (all denominators, eligible counts, duration,
physical metrics and null height errors). Previous Exec curriculum remains intact.
Approved200new updates exhausted; no further experiment, commit or archive.

### Verification result — V14 final workspace audit

Commands: seven touched Python files `uv run --frozen ruff format --check` and
`ruff check`, `git diff --check`, Python audit of six evaluation checkpoint/source/
weight identities,288readiness/accepted/zero-exit/null-apex records, and session
file-size guard. Expectation: documentation matches evidence, no accidental
format issues/oversize source or scope creep. Actual: all PASS;38session files
under100000bytes, mainplan99843bytes, continuation81370bytes before this short
entry. Terminal evidence (no separate log). No code edits after813/52/1Warp
full gate; no staging/commit, earlier unrelated Ruff baseline not cleaned.

## Exec — 2026-11-29 — phase edit (V15 — qualified landing)

### Approved setup and hypothesis

User approved **300updates per arm,600total**, not300total. Two independent
continuations from parent600
`Nov29_12-57-20_jump-gpu600-readiness-20261129-a/model_600.pt`, SHA
`ce98c3b59d23255441f10abc6088b083b1f7f0dd9dc47bf8537df68d06d40739`.
Both use simultaneous A-and-B1 launch exit (`contact_and_velocity`), quadratic
launch score, velocity weight1, delay1.1, readiness progress1/completion5,
original checkpoint sigma and unchanged actor/critic observations/controller/
physics/PPO. No privileged body/COM linear velocity added to actor observations.
Four checkpoint state trees restored/audited before learning; adaptive scalar LR
aligned to restored actor optimizer exactly as prior forks. Fresh simulator/RNG,
seed17,4096Warp worlds, rollout65536, minibatch32768, maxgrad24.

| Arm | Landing qualification | Additional updates / final checkpoint |
|---|---|---|
| `landing_control` | Legacy: confirmed flight, touchdown, sustained quiet support |601–900 /900|
| `landing_valid_launch` | Same, but additionally require latched valid A-and-B1 launch |601–900 /900|

The treatment changes the settled-landing indicator used by both the one-shot
landing reward and successful recovery outcome. An unqualified tiny support loss
must neither earn +5 nor begin successful recovery that ends launch costs.
Physical failure handling, landing safety costs and existing deadlines remain
active regardless of qualification. The old landing behavior remains default;
runtime opt-in is persisted/audited through experiment metadata.

Hypothesis: removing the demonstrated competing reward/termination shortcut may
promote legitimate launch attempts. Falsifier: no B1 achievement or meaningful
physical ascent despite removing the shortcut. Removing a loophole can make
achievement sparser; it is not a guarantee that PPO discovers takeoff. The longer
budget applies equally to control and treatment, avoiding a100vs300 comparison.

Verification: analytic indicator/once-only/reset/deadline/safety tests, metadata
roundtrip and restoration audits, full portable/colocated/Warp/style/build gates,
real CPU prepare-only. Fixed final900 evaluation on CPU and Warp with saved
configs, seed17,16replicas at .45/.55/.65, all failure denominators, launch-exit
achievement and apex/height outcomes separate from lifecycle recovery; compare
physical active-trajectory velocities using common sampling masks. Training
statistics retain all300updates; episode means exclude only documented undefined
empty-history rows. Equal100-update blocks reveal within-run trends.

Baseline: `/tmp/opencode/jump-exec-20261128/landing-git-baseline.log`, known ongoing
session/unrelated dirt and unpushed commits preserved; CORL aligned. Resuming
execution, active Edit, no new git course change. Existing Exec V1–V14 is retained
as the training curriculum; this entry appends only the new fork and consequences.
No default promotion, additional budget, commit or archive authorized.

### V15 implemented contract and verification scope

`Go2Jump.set_landing_qualification(mode)` accepts `legacy`/`valid_launch`, with
read-only `landing_qualification`. Invalid modes fail; an active event rejects
changes (same-mode no-op); the selector survives full/partial reset. The
treatment updates this sample's valid launch latch before landing decisions,
then gates hold accumulation, one-shot payment, outcome1 and recovery with that
latch. Legacy keeps its historical update order. Launch/landing selectors are
independent metadata choices, strictly validated/restored by evaluation before
reset; only the new treatment selects valid-launch qualification.

The22new synthetic tests exercise the demonstrated descending contact-loss
shortcut, same-sample qualification, once-only settlement, active immutability,
partial reset, safety/deadline behavior and legacy compatibility. Study tests
cover identical configs/weights and300additional updates leading to900, plus
missing/inconsistent metadata rejection and state restoration. These analytic
contracts do not establish learned takeoff. No actor/critic inputs, generic
train/PPO/backend implementation or product-default coefficients changed.

### Verification result — V15 preflight

Commands (frozen uv, OMP/MKL1): `python -m pytest -q`,
`python -m pytest gym learning -q`,
`python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`, seven touched
files Ruff format/check, `uv build --wheel`, and
`python docs/plans/supplements/jump_controller/finetune_readiness.py --branch landing_valid_launch --updates 300 --device cpu --num_envs 2 --prepare-only --run_name jump-landing-valid-cpucheck-20261129-a`.
Expectation: regression gates and actual restored/configured treatment before
training. Actual: **931default passed105deselected;52colocated passed9skipped/
1deselected;1real Warp passed;format/Ruff/wheel PASS**. CPU prepare artifact
`logs/go2jump/Nov29_20-50-43_jump-landing-valid-cpucheck-20261129-a` validates
four exact restored state trees, runtime contact-and-velocity/valid-launch
selectors, quadratic score, unchanged weights, copied-config roundtrip and
300additional updates to900, with no learning. PASS. Logs:
`/tmp/opencode/jump-exec-20261128/landing-{ruff,unit,colocated,warp,prepare,build}.log`.
Skipped tests are not executed backend proof. Known unrelated full-repo Ruff
baseline remains; scoped files are clean.

### V15 approved training command

From product root, sequential independent parent600 forks (not chained):

```bash
for branch in landing_control landing_valid_launch; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
    docs/plans/supplements/jump_controller/finetune_readiness.py \
    --branch "$branch" --updates 300 --device cuda:0 --num_envs 4096 \
    --run_name "jump-landing300-${branch}-20261129-a"
done
```

Tee each branch to `/tmp/opencode/jump-exec-20261128/<branch>-training.log`.
Only600new updates authorized; no automatic continuation or default change.

### Verification result — V15 completed training and fixed-checkpoint probes

Training command above completed both300-update forks, exactly601–900, each
19660800control transitions/78643200physics samples. Artifacts under
`logs/go2jump/`:

- Control: `Nov29_20-51-06_jump-landing300-landing_control-20261129-a`,
  model900 SHA256 `023e338183abce18769be06290b7da0061987043426739f6665c74e6b1f817e1`.
- Qualified: `Nov29_20-55-55_jump-landing300-landing_valid_launch-20261129-a`,
  model900 SHA256 `410b58680eb25f12e78de478553d900c515a65933f3dacd81d830efc6b8a8874`.
- Both saved task sources SHA256
  `404161bb156f87bf0822a5b3f36927ab8029b526137d64086bdd13593f5af792`.

Expectation: removal of unqualified recovery may expose useful ascent, not just
remove a reward. Actual300-record training results (control / qualified):

| Quantity | Legacy landing | Valid-launch landing |
|---|---:|---:|
| Generated readiness progress | 84119.547727 | 77346.346650 |
| Readiness completions | 76555 | 65951 |
| Stable pending physics samples | 33525334 | 36034673 |
| Accepted triggers | 68943 | 53931 |
| Finished episodes | 84347 | 80303 |
| Readiness deadlines | 11239 | 17561 |
| Final mean sigma | .01698870 | .01923242 |

Mean logged launch-velocity rates by equal100-update blocks:

| Updates | Legacy landing | Valid-launch landing |
|---|---:|---:|
| 601–700 | 1.84256800e-5 | 1.98794238e-5 |
| 701–800 | 2.14846280e-5 | 3.47361888e-5 |
| 801–900 | 2.77462911e-5 | 3.88047766e-5 |

Both increase within training; the treatment's last block is about95.2%above its
first and39.9%above control's last block. These are episode-logged reward rates,
not direct velocity measurements or guaranteed takeoffs. All recorded apex
rates remain0; qualified landing rates remain0, while legacy landing block
means are .305588/.221749/.241356. Qualified readiness completion block means
.786592/.772021/.730279 decrease, versus control1.012080/.965269/1.067514.
Thus shortcut removal changes the learned tradeoff and reduces trigger exposure;
no successful jumping conclusion follows from the increased velocity rate.
All counter denominators retain300updates; episode-rate averages omit only
undefined startup episode histories, explicitly audited by the summary tool.

Logs `/tmp/opencode/jump-exec-20261128/{landing_control,landing_valid_launch}-training.log`;
300-update audited summaries at corresponding `*-summary.json`, using local
`summarize_landing.py` (not the historical100-update analyzer).

Prespecified physical evaluation, each branch's fixed model900 (no checkpoint
selection), frozen uv/OMP/MKL1, saved configs and metadata:

```bash
uv run --frozen python docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run <run> --checkpoint 900 --original_cfg --device <cuda:0|cpu> \
  --seed 17 --replicas 16 \
  --output /tmp/opencode/jump-exec-20261128/<branch>-eval-<warp|cpu>.json
```

All failure denominators and landing-implies-launch invariants are retained.
Physical results and final consequences follow after these probes, not inferred
from the selected reward's trend.

### Verification result — V15 restoration, final physical comparison and consequences

Command: local `summarize_landing.py <run>` for each arm, then the four fixed900
evaluation commands above and
`uv run --frozen python /tmp/opencode/jump-exec-20261128/compare_landing.py`.
Expectation: exact checkpoint/config isolation, finite final tensors, all-failure
denominators and no qualified landing/recovery/payment without valid launch.
Actual: PASS on both four-tree initial state audits and finite final checkpoint
tensors; parent hash unchanged, sigma untouched at resume, adaptive actor LR
aligned to restored2e-5 (critic.001). Runtime selectors and all coefficients
match the approved arms. All four evaluations use task hash above and their
audited model900 hashes. Summary logs/JSON live under
`/tmp/opencode/jump-exec-20261128/`.

Logging caveat: control's relative indices1–4 and treatment's1–6 have undefined
episode averages before the first finished episode. All300task/learner records
are finite; reward means use296/294available episode-rate rows respectively;
counter/transition denominators retain all300updates. Whole-budget launch rates
are2.26079635e-5(control) /3.13699401e-5(qualified); landing .25556396/0;
apex0/0; delay−.48490379/−.42502694. A longer undefined startup window in the
treatment is empty logger history, not evidence of nonfinite physics.

Final probes retain16replicas per height/backend,96per arm. All192ready and
accepted; zero A∧B1 achievements and zero scored/eligible apices; height errors
null rather than zero. Qualified policy:96deadlines, no confirmed flight,
landing or recovery. Legacy policy: one CPU/.65 confirmed flight/touchdown/
landing/recovery despite `launch_complete=false`; remaining95deadlines. No
physical/readiness failures or unfinished horizons in either arm. Legacy
recovery is not height success. Treatment invariants reject any landing,
recovery or positive landing payment without valid launch: all96PASS (the
positive/negative qualification paths are separately covered synthetically).

| Backend / height | Mean per-world active upward max, control→qualified (m/s) | Raw quadratic score, control→qualified |
|---|---:|---:|
| Warp/.45 | .0799902→.1003197 | 4.38755662e-5→1.34763565e-4 |
| Warp/.55 | .0922938→.0977113 | 3.08051275e-5→7.46612834e-5 |
| Warp/.65 | .0900391→.1005940 | 2.38496163e-5→5.43074674e-5 |
| CPU/.45 | .1140267→.1074149 | 8.99653916e-5→1.30310874e-4 |
| CPU/.55 | .1004380→.1032721 | 4.48319034e-5→6.76150318e-5 |
| CPU/.65 | .1118581→.1115592 | 3.49304357e-5→5.56752711e-5 |

All16per case have active velocity samples. Maxima sampled at50Hz are not true
physics extrema; score is sum of unweighted200Hz quadratic integrals / sum
eligible launch duration, not the mean of ratios or episodic logger rates.
Both arms use the same launch gate/score definition; actual episode exposure
can differ (legacy CPU/.65 includes one early recovery). Raw scores improve in
all6cases (~1.45–3.07times), while active upward maxima improve4/6cases, remaining
around.10m/s: insufficient for the prescribed ballistic exit. This is useful
partial ascent-score progress, not achievement of a jump. The squared score
also depends on remaining height and duration; it is not itself a physical
velocity measurement.

Consequences: the qualification removes the demonstrated reward/recovery
shortcut in the opt-in treatment; increased logged and raw ascent scores now
show partial progress but300updates did not discover B1/apex or successful
height-conditioned jumping. Training readiness/accepted exposure fell (53931
versus68943triggers), so shortcut removal also changes preparation tradeoffs.
One training seed with matched-height probes cannot establish statistical
confidence or robustness. No cause among exploration, action/controller range,
remaining sparse objectives or horizon has been isolated by this comparison.
Keep the opt-in qualified mode for reproducibility; legacy/default behavior and
coefficients are not silently promoted. Approved600new updates exhausted; no
more training, commit or archive without user direction.

Evidence: `{landing_control,landing_valid_launch}-summary.json`, corresponding
`*-eval-{warp,cpu}.{json,log}`, `landing-evaluation-summary.json`, training logs,
and preflight `landing-*` logs, all under the evidence directory above. Prior
Exec curriculum remains intact.

### V15 final workspace audit

Commands: seven touched Python files `uv run --frozen ruff format --check` and
`ruff check`, `git diff --check`, Python file-size/provenance/readiness/qualified
landing invariant audit. Expectation: no scope/format/oversize regressions and
documentation consistent with all192replicas. Actual: PASS;39session paths
under100000bytes, rootplan99833bytes, continuation95645bytes before this entry.
Terminal evidence (no separate log). No code changes after931unit/52colocated/
1Warp gate; no staging or commit. Known unrelated full-repo Ruff dirt untouched.
