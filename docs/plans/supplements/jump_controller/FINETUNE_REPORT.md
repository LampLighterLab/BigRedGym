# Paired readiness-weight fine-tuning from checkpoint 600

Date: 2026-11-29. Phase: edit. Parent execution:
[jump controller plan](../../jump_controller_plan.md), V8.

## Curriculum continuation, not a replacement history

The parent plan's existing Exec entries already record the initial weights,
their results and subsequent tuning: V2 initial experiment; V4/V5 launch
extension; V6 readiness extension; V7 fresh 600-iteration run. Those entries
remain the authoritative chronological curriculum. This report adds only the
new tuning **after checkpoint 600**, without rewriting those stages.

Parent: `logs/go2jump/Nov29_12-57-20_jump-gpu600-readiness-20261129-a/model_600.pt`,
SHA256 `ce98c3b59d23255441f10abc6088b083b1f7f0dd9dc47bf8537df68d06d40739`.
Its results are in the [600-iteration report](READINESS_600_REPORT.md).

## Approved comparison

| Branch | Initial checkpoint | Additional updates | Readiness progress | Readiness completion |
|---|---|---:|---:|---:|
| Control | Same parent 600 | 100 (601–700) | 1.0 | 5.0 |
| Half | Same parent 600 | 100 (601–700) | 0.5 | 2.5 |

Total approved budget: **200 updates**. Both restore the actor, critic and both
Adam optimizer states; use seed 17, 4096 Warp worlds, 50/200 Hz control/physics,
rollout 65,536, minibatch 32,768, up to 24 gradient steps and W&B disabled.
All other reward weights, guard thresholds, actions and physics remain fixed.
The task's product defaults stay at 1/5; the half branch is experiment-local.

The helper must verify actual restored state and active weights before learning.
Carry the parent saved-config tree into each new run, persist its two intended
readiness assignments, then round-trip the saved config. This prevents later
`--original_cfg` evaluation/playback from silently restoring the old weights.
Metadata records the actual post-override configs, hashes and parent checkpoint.

The stock checkpoint loader restores optimizer parameter-group learning rates
but not PPO2's separate adaptive `learning_rate` scalar. The study launcher
aligns that scalar with the restored actor optimizer LR in **both branches**;
this is restoration of the saved rate, not a new rate schedule or PPO change.
Simulator worlds, episode clocks, environment counters and RNG streams restart
from matched setup seeds rather than resuming an exact physical trajectory.

## Prediction and interpretation rules

Hypothesis: reducing the preparation objective's weight may improve launch
learning while retaining readiness. This is not guaranteed: after activation
the readiness bonus is already past reward, so lowering it does not directly
change the conditional post-trigger launch reward. The agent could also regress
to avoiding readiness/activation. Do not infer success from lower/higher total
return under different reward definitions.

Select **checkpoint 700** for both branches before seeing outcomes. Compare:

- Readiness completions and accepted-trigger counters over equal new budgets;
- Launch-velocity credit relative to supported launch exposure/delay, not
  unconditioned reward rates alone;
- Physical upward velocities, confirmed flight, scored apex and recovered
  landing; requested-height error stays null without an eligible apex;
- Nominal deterministic evaluation, seed 17, 16 replicas at each goal height
  0.45/0.55/0.65 m on CPU and Warp, all failures included.

Physical velocity maxima added to the study evaluator are explicitly
**control-boundary samples**, not true 200 Hz physics maxima. Integrated launch
scores/durations use the existing physics-substep integrals. The same evaluator
will also measure the unchanged parent 600 for context. No training-task reward
or state update is modified for these diagnostics.

Matched seed/initial states reduce confounds but do not establish bit-exact Warp
trajectories or multi-seed robustness. Changed reward weights also require the
critic to readapt; an initial value-loss transient alone is not a simulator bug.

## Execution and results

### Verification result — launcher and evaluator preflight

Expectation: only the two approved reward weights differ; all checkpoint state
trees restore exactly, and copied saved configs reproduce the active weights.

- Initial focused tests: 18 passed; touched Ruff passed.
- CPU prepare-only initially failed an overly strict expected-config comparison:
  `LeggedRobot._parse_cfg` adds the derived `push_interval` field. Added that
  specific derivation to the helper's expected config, not an arbitrary-key
  ignore rule. No learner update ran.
- The next unit run caught a test-only wrong expectation (300 instead of 250
  control steps); 12 passed/1 failed. Corrected the assertion; no setup ran.
- Corrected focused tests: 13 passed. Full gates: **457 default passed**
  (105 deselected); **52 colocated passed**, 9 skipped/1 deselected;
  **1 real Warp test passed**. Touched Ruff and wheel build passed. The previously
  recorded unrelated whole-repository Ruff baseline is not claimed fixed.
- Corrected CPU half-branch prepare-only passed. All four actor/critic/model
  optimizer trees matched the parent checkpoint exactly. Active weights and
  copied saved-config round-trip were 0.5/2.5; budget was 600 + 100 = 700.
  Restored actor optimizer LR was `2.0000000000000005e-05`; the helper aligned
  PPO2's separate scalar from its constructor default `0.001` to that restored
  value. Critic optimizer LR remained `0.001`. No learning occurred.

Prepare-only artifact:
`logs/go2jump/Nov29_14-12-44_jump-finetune-half-cpucheck-20261129-b/branch_metadata.json`.
Evidence directory: `/tmp/opencode/jump-exec-20261128/`, files
`finetune-focused-tests.log`, `finetune-focused-rerun.log`,
`finetune-focused-rerun-b.log`, `finetune-half-prepare.log`,
`finetune-half-prepare-b.log`, `finetune-{ruff,unit,colocated,warp,build}.log`.

Commands, from the product root:

```bash
uv run --frozen ruff check docs/plans/supplements/jump_controller/{finetune_readiness,evaluate_checkpoint}.py tests/unit_tests/test_go2jump_{finetune,evaluation}.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest -q
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest gym learning -q
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp
uv build --wheel
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python docs/plans/supplements/jump_controller/finetune_readiness.py --branch half --device cpu --num_envs 2 --prepare-only --run_name jump-finetune-half-cpucheck-20261129-b
```

The parent-600 diagnostic reevaluation completed on CPU and Warp with the new
velocity fields. Original event counts reproduced: all 96 accepted; no apex;
one CPU recovered landing at 0.65 m without an eligible apex. Evidence:
`finetune-parent600-{warp,cpu}.{json,log}`. This is a diagnostic remeasurement,
not a new training-curriculum stage.

### Paired training commands

Run sequentially to avoid GPU resource contention. Each helper invocation loads
the **same parent 600**, never the other branch's output.

```bash
for branch in control half; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
    docs/plans/supplements/jump_controller/finetune_readiness.py \
    --branch "$branch" --updates 100 --device cuda:0 --num_envs 4096
done
```

### Verification result — paired updates 601–700

**Execution/provenance passed; the launch-improvement hypothesis was not
supported by this comparison.** Both approved branches completed exactly 100
additional updates, exhausting the 200-update budget. No further tuning ran.

| Branch | Exact new run under `logs/go2jump/` | Final checkpoint SHA256 |
|---|---|---|
| Control | `Nov29_14-14-45_jump-finetune100-control-20261129-a/model_700.pt` | `9b0d3f99910cdb81d34e01ecb0dd8d4e47ce0ad246d6aa7abf29f40043f70fcc` |
| Half | `Nov29_14-16-24_jump-finetune100-half-20261129-a/model_700.pt` | `bbd3c7e34087fde80ee808ea5e1f1cb7a7f4410f829c7a0291398204091fa05d` |

Each branch has 100 vitals records and 6,553,600 new control transitions.
The new runs' saved `model_600.pt` files match the parent **exactly in all four
model/optimizer state trees**. All nine actor and six critic tensors changed
by 700; final model and optimizer tensors are finite. Active configs differ
only in the two approved reward weights and new run paths/names. Both aligned
the adaptive LR scalar to the same restored actor LR, `2.0000000000000005e-05`.
The parent checkpoint hash is unchanged. Training and evaluation task source
SHA256 is `216283bd056f46b9b9ec3506cee7b7caad52c31d760a63e386900b70df864481`.

#### Logging qualification

The initial summary dispatch mistakenly used an unavailable unmanaged `python`;
reran it through `uv run --frozen python`, with no effect on training. Its strict
all-finite check then correctly flagged NaNs requiring inspection: in **both
branches only the first four relative log records** have undefined episode
reward averages and `episode_time`, while zero episodes have finished.
All algorithm/task scalar metrics are finite across all 100 records, all later
96 episode-average records are finite, and final parameter/optimizer tensors
are finite. This is empty completed-episode history, not NaN training returns.
The analysis explicitly permits only those pre-completion episode-average
fields; it does not silently drop arbitrary invalid metrics or impute zeros.
The stock logger was not changed. Reward-rate means below use the 96 available
episode-average records; direct counters cover the entire new budget.

#### Stochastic training comparison

Direct counters restart with each new task instance and are **not** the parent
600-run's lifetime totals. They count generated events, not necessarily
terminal-masked credited payments or completed-cohort success fractions.

| New-budget measurement | Control 1/5 | Half 0.5/2.5 |
|---|---:|---:|
| Best-readiness progress units generated | 27,843.0323 | 26,984.1487 |
| First-readiness completions | 24,586 | 22,789 |
| Accepted triggers | 20,288 | 17,493 |
| Stable pretrigger physics samples | 12,249,959 | 12,880,836 |
| Finished episodes | 25,616 | 25,306 |
| Readiness deadlines | 4,314 | 5,672 |
| Mean logged readiness-completion reward rate | 1.014891 | 0.462170 |
| Mean logged launch-velocity reward rate | 0.0000191922 | 0.0000170709 |
| Mean logged launch-delay reward rate | -0.419052 | -0.371201 |
| Logged supported-score proxy | 0.0000503789 | 0.0000505871 |
| Mean logged apex reward rate | 0 | 0 |
| Mean logged landing reward rate | 0.318128 | 0.270275 |
| Final policy action standard deviation | 0.0218112 | 0.0220920 |

The proxy is `1.1 * mean(launch_velocity_rate) / -mean(launch_delay_rate)`:
it adjusts for exposure but remains a ratio of episode-logged rates, not a
physical velocity or an exact physics-sample average. The treatment generated
**13.8% fewer accepted triggers** and more readiness deadlines. Its proxy was
essentially unchanged. A halved readiness reward rate is partly the intended
weight change, not evidence of learning by itself. Landing credits do not
establish requested-height achievement; neither branch logged any apex reward.

### Verification result — prespecified checkpoint-700 evaluation

Expectation: retain readiness and show stronger physical launch/eligible apex,
not merely a different total reward. Used each branch's copied original config,
seed 17, 16 replicas per height, CPU and Warp, with no discarded failures.
Checkpoint/source hashes and the active 1/5 versus 0.5/2.5 weights all matched.

Vectors below are ordered **0.45 / 0.55 / 0.65 m**, each denominator 16.

| Branch/backend | Accepted | Confirmed flight | Recovered landing | Deadline |
|---|---|---|---|---|
| Control / Warp | 16 / 16 / 16 | 1 / 0 / 0 | 1 / 0 / 0 | 15 / 16 / 16 |
| Control / CPU | 16 / 16 / 16 | 0 / 1 / 0 | 0 / 1 / 0 | 16 / 15 / 16 |
| Half / Warp | 16 / 16 / 16 | 0 / 0 / 0 | 0 / 0 / 0 | 16 / 16 / 16 |
| Half / CPU | 16 / 16 / 16 | 0 / 1 / 1 | 0 / 1 / 1 | 16 / 15 / 15 |

All **192** trials reached readiness and accepted a trigger; none had a scored
or eligible apex. Height errors are therefore null, not zero. No physical
failure, readiness failure or unfinished horizon occurred. Each branch had two
lifecycle recovered landings out of 96, **not two requested-height successes**.
The other 94 trials per branch reached the deadline. First-readiness latches
and best fractions were true/1 in every replica; completion returns were 80
per case for control, 40 for half, confirming the actual weight change.

#### Physical launch diagnostics

Every case had supported samples from all 16 replicas. The velocity statistic
is the **mean of per-replica control-sampled supported/preflight upward maxima**
in m/s. The score is the ratio of summed raw velocity-score integrals to summed
supported durations: an actual exposure-weighted 200 Hz integrated score.
Its table values are multiplied by `100,000` for readability.

| Policy/backend | Mean sampled maximum velocity, by height (m/s) | Integrated score ×100,000, by height |
|---|---|---|
| Parent 600 / Warp | 0.0442 / 0.0412 / 0.0435 | 1.9818 / 0.9808 / 0.9266 |
| Control 700 / Warp | 0.0749 / 0.0683 / 0.0678 | 3.6926 / 2.4933 / 1.7882 |
| Half 700 / Warp | 0.0721 / 0.0755 / 0.0703 | 4.4627 / 2.9792 / 1.9164 |
| Parent 600 / CPU | 0.0784 / 0.0709 / 0.0745 | 4.0450 / 2.0568 / 1.5821 |
| Control 700 / CPU | 0.0858 / 0.0898 / 0.0886 | 6.2865 / 3.7801 / 2.7993 |
| Half 700 / CPU | 0.0818 / 0.0825 / 0.0940 | 5.6798 / 3.4355 / 2.8091 |

Scores remain tiny. The treatment is slightly higher on Warp but mostly lower
on CPU; sampled physical velocities show no consistent treatment advantage.
Additional unchanged training also changed these small diagnostics, which is
why the paired control matters. Do not equate these control samples with true
physics maxima or independent multi-seed trials.

### Interpretation and next decision

Reducing readiness weights **did not unlock height-controlled jumping** during
the approved continuation. Nominal mean-policy readiness remained intact,
but stochastic trigger exposure worsened and there was no consistent physical
launch benefit or any scored apex. This does not prove smaller readiness
weights can never help; it does not support promoting this treatment based on
the current single-seed, 100-update comparison. Product defaults remain 1/5.

Keep readiness masking unchanged. The next discussion should focus on the weak
launch objective/exploration rather than assuming an after-trigger readiness
leak. No launch shaping, exploration, landing eligibility or further training
was changed/authorized here. No commits or archival were performed.

### Reproduction and evidence

Evaluation, from the product root (substitute either exact new run above):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run <exact-new-run-directory> --checkpoint 700 --original_cfg \
  --device cuda:0 --seed 17 --replicas 16 --output /tmp/opencode/finetune-eval-warp.json
# Repeat separately with --device cpu and a different output path.
```

All following evidence is under `/tmp/opencode/jump-exec-20261128/`:

- `finetune-{control,half}-training.log`: full learner stdout.
- `finetune-{control,half}-summary.json`, `finetune-training-summary.log`:
  new-budget counters, five fixed 20-update windows, reward-rate qualifications.
- `finetune-provenance.log`: exact initial-state, paired-config and final-finite
  checks; parent checkpoint unchanged.
- `finetune-{control,half}-eval-{warp,cpu}.{json,log}`: full event/velocity and
  saved-config measurements; `finetune-evaluation-summary.{json,log}` aggregates
  all cases without discarding failures.
- `finetune-parent600-{warp,cpu}.{json,log}` and
  `finetune-parent600-launch-summary.log`: same diagnostic protocol at the parent.
- New ignored run directories contain `branch_metadata.json`, copied configs,
  `model_600.pt`, `model_700.pt`, and the original `vitals.jsonl` records.

The local analysis script `summarize_finetune.py` in that evidence directory
asserts 100 new records and final checkpoint 700; it does not mistake this for
a 700-record fresh run. It treats only the documented empty-history averages
as unavailable and preserves all new-budget task counters.
