# Jump controller — execution continuation 2

Authoritative plan: [jump_controller_plan.md](../../jump_controller_plan.md).
Earlier setups, tunings and consequences remain in the plan (V1–V8) and
[first Exec continuation](EXEC_CONTINUED.md) (V9–V15); do not duplicate or rewrite
that curriculum. This second continuation avoids the 100000-byte file limit.

## Exec — 2026-11-29 — phase edit (V16 — qualified launch coefficient)

User approved Edit and explicitly selected **300+300 additional updates**,
600 total. Two independent forks from the same iteration600 checkpoint:
`Nov29_12-57-20_jump-gpu600-readiness-20261129-a/model_600.pt`, SHA256
`ce98c3b59d23255441f10abc6088b083b1f7f0dd9dc47bf8537df68d06d40739`.

| Setting | qualified_launch_control | qualified_launch_x10 |
|---|---|---|
| Launch velocity coefficient | 1 | 10 |
| Launch delay coefficient | 1.1 | 1.1 |
| Launch exit | simultaneous A ∧ B1 | simultaneous A ∧ B1 |
| Landing qualification | valid_launch | valid_launch |
| Score | quadratic | quadratic |
| Readiness progress/completion | 1 / 5 | 1 / 5 |

Seed17,4096 MuJoCo Warp worlds, rollout65536/minibatch32768/maxgrad24,
unchanged controller, observations, physical thresholds and other rewards.
Both restore actor/critic and both optimizer trees exactly, preserve original
per-action sigma, and align the separate adaptive actor LR scalar to the restored
optimizer LR. Fresh simulator/RNG, not exact trajectory resumption. Updates601–900,
fixed final900 selection; no chaining arms, control reuse or checkpoint cherry-picking.
Runtime qualification/exit/form must persist in metadata and restore during probes.
Actor still excludes body/COM linear velocity. No product-default promotion.

Mechanism: after removing unearned landing/recovery, stronger ascent credit may
be useful where earlier legacy-landing weight10/100 studies were not. A tenfold
weighted reward increase alone is mechanical, not evidence. Compare coefficient-
adjusted training curves in equal100-update windows and unweighted physics scores,
common active upward velocities, valid launch, apex and recovery. More oscillation
without ballistic takeoff or unchanged/worse physical ascent falsifies an observed
launch benefit in this trial. One seed is diagnostic, not statistical robustness.

Verification: scoped configuration/metadata/snapshot/restoration tests; full unit,
colocated gym/learning, real Warp, scoped Ruff/format, build, real CPU prepare-only
with300 additional updates; final900 CPU/Warp16replicas at heights .45/.55/.65,
all failure denominators retained. Reward means exclude undefined startup episode
averages but update/counter denominators retain all300 rows. Qualification invariant:
landing/recovery/payment implies valid launch in both arms.

Baseline: product branch bh574/final/dev/offline_RL ahead4, sibling .opencode ahead3;
known session/unrelated dirt unchanged and preserved, CORL aligned at
02c9aa6ffbbf75229b9272d677b23684efd39da3. No commits/staging/reverts authorized.
No extra training beyond these600 updates, no task completion/archive authorized.

### V16 implementation

Added experiment-only branches to the existing audited launcher and evaluator,
with tests for coefficient-only config differences, carried snapshot roundtrip,
strict runtime selector metadata and all-four-tree restoration before learning.
Scoped delegate verification:446 tests and scoped Ruff PASS. Core task/PPO/backend
and defaults unchanged. Full gate and real checkpoint audit follow below.

### Prior discussion inspection — read-only actuation replay

Before V16, both V15 final900 policies were replayed at200Hz, CPU/Warp,
seed17/16replicas per height with temporary observer only. Mean torque fractions
were around10–12%, aggregate joint-time clipping below0.25% per time bin, mean
tracking errors .04–.05rad; nontrivial target excursions did not yield body lift.
Qualified policy sank approximately3cm. This argues against sustained global
torque saturation in these policies, not proof the controller can execute a jump.
Warp threshold-contact event counts varied slightly on replay; CPU reproduced the
earlier legacy event. Evidence under `/tmp/opencode/jump-exec-20261128/`:
`actuation-inspection-summary.json`, `inspect_actuation.py`, and per-policy/backend
`*-actuation-*.{json,log}` / compressed200Hz joint traces. No product changes or
training during that Discussion inspection.

### Verification result — V16 preflight

Commands (product root): `uv run --frozen ruff format --check` and `ruff check`
on the two study helpers/two corresponding tests; `OMP_NUM_THREADS=1
MKL_NUM_THREADS=1 uv run --frozen python -m pytest -q`, `python -m pytest gym
learning -q`, and `python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m
warp` with the same uv/thread prefix. CPU checkpoint audit:
`uv run --frozen python docs/plans/supplements/jump_controller/finetune_readiness.py
--branch qualified_launch_x10 --updates 300 --device cpu --num_envs 2
--prepare-only --run_name jump-qualified-x10-cpucheck-20261129-a` (OMP/MKL1).
Build: `uv build --wheel`.

Expectation: portable/colocated/real Warp regressions pass, actual checkpoint and
selectors/configs restore before any learning;300 updates are additional to600.
Actual: **PASS —1019 unit passed105deselected;52colocated passed9skipped1deselected;
1real Warp passed; scopedformat/Ruff and wheel pass.** Real CPU prepare-only run
`Nov29_22-11-06_jump-qualified-x10-cpucheck-20261129-a` verifies four initial state
trees, carried configuration, quadratic/contact_and_velocity/valid_launch selectors,
launch10/delay1.1/ready1/5 and final900 budget without learning. Logs under
`/tmp/opencode/jump-exec-20261128/qualified-weight-{ruff,unit,colocated,warp,prepare,build}.log`.
Known unrelated global Ruff dirt is not claimed clean; skipped optional tests are
not positive backend evidence.

### V16 approved training command

```bash
for branch in qualified_launch_control qualified_launch_x10; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
    docs/plans/supplements/jump_controller/finetune_readiness.py \
    --branch "$branch" --updates 300 --device cuda:0 --num_envs 4096 \
    --run_name "jump-qualified300-${branch}-20261129-a"
done
```

Each independently loads the pinned600 checkpoint; logs `<branch>-training.log`
in the evidence directory. No intervening source/weight changes, extra budget or
automatic continuation after the approved600 total new updates.

### Verification result — V16 completed training and checkpoint audit

Command: approved loop above, then local `summarize_landing.py <run>` audits the
actual300 records and saved initial/final checkpoint trees (frozen uv/OMP/MKL1).
Expectation: both independently resume600, train exactly300 updates to900 with only
the selected coefficient different, no sigma intervention or configuration drift.

Actual artifacts (under `logs/go2jump/`):

- Control: `Nov29_22-11-42_jump-qualified300-qualified_launch_control-20261129-a`;
  model900 SHA256 `43453f9829f93c0b171542f742bf9da27798c90742559dda70800e7cf4ff5938`.
- Weight10: `Nov29_22-16-29_jump-qualified300-qualified_launch_x10-20261129-a`;
  model900 SHA256 `f23f48fa5014daff2bf344e1131703905911126acf2eb320656d733fe617cd6d`.
- Both saved task source SHA256
  `404161bb156f87bf0822a5b3f36927ab8029b526137d64086bdd13593f5af792`.

Each300 new updates601–900,19660800control transitions/78643200physics samples.
All four restoration flags true. The audit checks actual initial saved actor,
critic and both optimizer trees against the unchanged pinned parent; final tensors
finite. Original sigma preserved initially; separate adaptive actor LR aligned to
restored optimizer LR as specified. Detailed analysis JSON records the checks,
per-action sigma, actual weights/LR and checkpoint hashes.

| Whole new budget | Control1 | Weight10 |
|---|---:|---:|
| Generated readiness progress | 79196.93068 | 78555.19683 |
| Readiness completions | 70316 | 67804 |
| Stable pending physics samples | 33576907 | 35454470 |
| Accepted triggers | 61269 | 56103 |
| Finished episodes | 80380 | 81062 |
| Readiness deadlines | 13465 | 16637 |
| Mean weighted velocity rate | 3.23317073e-5 | 2.46715631e-4 |
| Coefficient-adjusted velocity rate | 3.23317073e-5 | 2.46715631e-5 |
| Mean launch delay rate | -0.49382090 | -0.44862455 |
| Mean readiness completion rate | 0.83901332 | 0.79318191 |
| Mean readiness progress rate | 0.22092827 | 0.22044094 |
| Mean apex / landing rates | 0 / 0 | 0 / 0 |
| Final mean learned sigma | 0.01856985 | 0.01958368 |

Episode averages at relative log indices1–6 are undefined before the first finished
episode in both arms. All300 task/learner records are finite; reward means use294
defined episode-average rows, while counters/budget retain all300. Logged rates
are episode-normalized summaries, not raw returns or physical velocity.

| Actual update block | Control velocity rate | Weight10 weighted rate | Weight10 divided by10 |
|---|---:|---:|---:|
| 601–700 | 2.14027047e-5 | 1.85017518e-4 | 1.85017518e-5 |
| 701–800 | 3.12639772e-5 | 2.44960985e-4 | 2.44960985e-5 |
| 801–900 | 4.36726998e-5 | 3.06466504e-4 | 3.06466504e-5 |

Both curves increase, but the treatment's coefficient-adjusted rate is lower in
all three matched blocks; its weighted whole-budget credit is about7.63x, not a
7.63x physical improvement. Whole-budget adjusted rate is about23.7%lower and
trigger count about8.4%lower. No logged apex or qualified landing in either arm;
these training summaries alone do not establish final physical takeoff performance.

Logs/analysis under `/tmp/opencode/jump-exec-20261128/`:
`<branch>-training.log`, `<branch>-summary.json`; temporary analysis-only
`summarize_landing.py`. One first manual reporting command used a wrong metadata
key (`restoration_verified` instead of `validated_restoration`) and failed before
reporting; corrected inspection succeeded, without affecting training or audits.
Result: approved training completed; fixed900 physical verification follows.

### V16 prespecified final probe command

Each branch's actual run above is evaluated without further learning:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run <run> --checkpoint 900 --original_cfg --device <cuda:0|cpu> \
  --seed 17 --replicas 16 \
  --output /tmp/opencode/jump-exec-20261128/<branch>-eval-<warp|cpu>.json
```

Corresponding `.log` files retain stdout. Compare both arms using current common
task source and explicit quadratic/contact_and_velocity/valid_launch metadata,
all16 worlds per height (not only successful/accepted worlds), and enforce the
qualification/payment/recovery invariant. No extra training or checkpoint selection.

### Verification result — V16 fixed900 physical evaluation

Command: four probes above, then temporary `compare_qualified_weight.py` with
frozen uv. Expectation: correct checkpoint/config/runtime restoration and qualified
landing invariant; assess whether coefficient10 actually improves ascent/takeoff,
not merely weighted credit. Logs/JSON:
`/tmp/opencode/jump-exec-20261128/<branch>-eval-<warp|cpu>.{json,log}`;
comparison `qualified-weight-evaluation-summary.json`.

Actual: all192 worlds ready and accepted, **all192 deadline**, no confirmed flight,
valid A∧B1 launch, apex, landing/recovery, physical/readiness failure or unfinished
horizon. No eligible apex; height errors remain null, not zero. Qualification
invariant holds in both arms; no unearned landing/recovery/payment. Four probe
checkpoint/config identities match the audited artifacts and task source SHA above.
Both actual initial four saved state trees equal parent; final checkpoint tensors
finite. Result: verification PASS; hypothesized physical launch benefit unobserved.

| Backend / goal | Mean per-world max active upward velocity, control→10 (m/s) | Raw quadratic score, control→10 |
|---|---:|---:|
| Warp / .45 | .10121673 → .07180827 | 1.03616827e-4 → 7.22714264e-5 |
| Warp / .55 | .09263516 → .06797146 | 5.87915511e-5 → 4.17545604e-5 |
| Warp / .65 | .08685472 → .07582565 | 3.99457831e-5 → 3.23607004e-5 |
| CPU / .45 | .10678054 → .09489923 | 1.10407772e-4 → 9.34893347e-5 |
| CPU / .55 | .10537095 → .09345225 | 6.01024047e-5 → 5.38681630e-5 |
| CPU / .65 | .10226336 → .09540255 | 4.46209533e-5 → 3.75905607e-5 |

Each cell16 worlds including all failures; all have active sampled velocities.
Maxima sampled50Hz, not true200Hz extrema. Score is summed unweighted200Hz
quadratic integral divided by summed eligible launch duration, not a mean of ratios
or weighted logger rates. Both arms have identical gate definitions and actual
duration47.91996765s per16-world case; remaining-height trajectories can still
affect normalization. Heights share seed/probe setup, not independent reliability
experiments; one training seed does not establish statistical confidence.

### V16 consequences and next-decision boundary

Both training curves increased, but weight10 has lower coefficient-adjusted ascent
credit in every matched100-update block, fewer accepted training triggers, and
lower final active upward velocity/raw score in **all six** backend/height cases.
Qualified landing therefore does not reverse the earlier null weight-increase
result at this budget/checkpoint. Larger weighted credit was mechanical; neither
policy discovers a valid jump. This does not identify controller capability,
exploration/local-optimum, sparse coordination or rollout credit assignment as a
unique cause, and does not prove no alternative coefficient can help.

Keep defaults unchanged. Approved600 new updates exhausted; no extra experiment,
default promotion, commit, completion/archive or automatic phase switch. Actual
curriculum including this negative result remains in Exec, not just an external
report link. Await user direction after final workspace audit.

### Verification result — V16 final workspace audit

Commands: scoped four-file `ruff format --check` / `ruff check`, `git diff --check`,
session file-size check and actual192-probe checkpoint/task/reward-config/readiness/
null-apex/qualification JSON assertions. Expectation: no formatting drift, oversized
session file, provenance mismatch or unqualified payment after documentation updates.
Actual **PASS**: format/lint/diff clean,40 session paths≤100000bytes, rootplan99903
bytes; all192 invariants pass. Terminal output retained in session, no separate log.
No code changes after1019unit/52colocated/1real Warp gate; unrelated global Ruff
baseline preserved. No staging/commit/archive or additional training performed.

## Exec — 2026-11-29 — phase edit (V17 — temporal rollout coverage)

User explicitly approved Edit and **300+300 additional updates**,600total.
Independent parent600 forks use the same pinned checkpoint as V16, SHA256
`ce98c3b59d23255441f10abc6088b083b1f7f0dd9dc47bf8537df68d06d40739`.
Both qualified landing (`valid_launch`), simultaneous A∧B1 exit,
quadratic launch1/delay1.1/readiness1/5; original per-action sigma and four optimizer/
model state trees restored, adaptive actor LR scalar aligned. No reward/threshold/
controller/observation/backend/PPO/discount changes. Seed17, MuJoCo Warp GPU.

| Geometry | rollout_control | rollout_long |
|---|---:|---:|
| Worlds | 4096 | 256 |
| Policy/control Hz | 50 | 50 |
| Consecutive steps per world/update | 16 | 256 |
| Simulated seconds per world/update | .32 | 5.12 |
| New transitions/update | 65536 | 65536 |
| Optimizer minibatch / max gradient steps | 32768 / 24 | 32768 / 24 |
| Additional updates / final checkpoint | 300 / 900 | 300 / 900 |

Actual timing audit: runner computes steps as rollout_size//num_envs; environment
does not reset at rollout boundaries. Reset samples wait0–1s and goal .45–.65m;
automatic trigger requires .3s continuous stability followed by sampled ready wait,
not aligned with rollout boundaries. A trigger near buffer end has little direct
future reward coverage even though simulation continues. GAE bootstraps final
next-state critic value and propagates advantages only within the current buffer.
Current gamma .99 / lambda .95 remain unchanged: longer rollout does not remove
GAE attenuation or guarantee full3s posttrigger trajectory in the same buffer.

Mechanism/prediction: longer direct temporal coverage may improve preparation and
launch credit assignment without more transitions per update. Trade-off: fewer
simultaneous worlds and different reset/random sampling population; fixed seed is
not an identical RNG trajectory or isolated time-horizon intervention. It may
reduce GPU utilization. Physical ascent/valid takeoff, not elapsed wall time or
mechanically different aggregate return, decides benefit. Zero valid takeoffs and
unchanged/worse physical ascent would fail to show a useful benefit in this trial.

Budget/update601–900 and total transitions per arm19660800 fixed; fresh simulator,
not exact trajectory resumption. Final900 saved-config CPU/Warp16replicas at
.45/.55/.65, all-failure denominators, qualified landing invariant. Evaluate actual
rollout geometry/state restoration and all300finite direct/learner records, exclude
only undefined startup episode means from reward averages. No checkpoint selection,
extra training, default promotion, commit or completion/archive authorized.

Baseline: same known ongoing dirty worktrees, product ahead4/config ahead3,
CORL aligned at02c9aa6ffbbf75229b9272d677b23684efd39da3, all unrelated work preserved.
Resuming from V16verified; no unfinished V16 run. Detailed actual verification,
training setups, curves/results and consequences follow in this Exec section,
without rewriting earlier curriculum.

### Verification result — V17 study wiring

- Command: frozen-uv scoped pytest for `test_go2jump_finetune.py` and
  `test_go2jump_evaluation.py`; scoped Ruff on the four study Python files.
- Expectation: only branch-specific runtime world counts differ, all weights/
  selectors/config inheritance/restoration remain fixed, strict training counts
  but prepare-only overrides recorded truthfully, evaluation16worlds allowed.
- Actual:507 scoped tests passed; Ruff passed. Agent ran no training/build.
  Launcher defaults/enforces4096 versus256 worlds and exactly300updates for these
  branches; metadata includes actual num_envs,steps,control_dt,horizon,transitions,
  minibatch/gradient budget. No generic runner/PPO/task/observation edits.
- Log: scoped terminal/agent output; subsequent full gate logs under
  `/tmp/opencode/jump-exec-20261128/rollout-*`.
- Result:PASS for experiment wiring, not learned temporal-credit-assignment benefit.

### Verification result — V17 full gates and real CPU preparation

- Commands: `uv run --frozen ruff format --check` and `ruff check` on the four
  study Python files; frozen-uv `python -m pytest -q`, `python -m pytest gym learning -q`,
  `python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`;
  `finetune_readiness.py --branch rollout_long --updates 300 --device cpu
  --num_envs 2 --prepare-only --run_name jump-rollout-long-cpucheck-20261129-a`;
  `uv build --wheel`. Test/preparation commands use OMP_NUM_THREADS=1/MKL_NUM_THREADS=1.
- Expectation: regressions, real Warp construction, exact restored checkpoint/
  configs/selectors and truthful CPU prepare geometry, wheel build pass before learning.
- Actual:1080default unit passed105deselected;52colocated passed9skipped1deselected;
  1real Warp passed; scoped format/Ruff and wheel build passed. CPU artifact
  `logs/go2jump/Nov29_22-35-41_jump-rollout-long-cpucheck-20261129-a` validates all
  four restored trees, snapshots/configs, qualificationvalid_launch/A∧B1/quadratic,
  unchanged1/1.1/1/5 weights, actual2world preparation and300additional-update budget.
  This prepare-only artifact performs no learning and is not the5.12s training geometry.
- Logs:`/tmp/opencode/jump-exec-20261128/rollout-{ruff,unit,colocated,warp,prepare,build}.log`.
- Result:PASS. Known unrelated whole-repository Ruff baseline remains untouched;
  skipped/deselected tests are not claimed optional-backend evidence.

Approved sequential independent-fork training commands (no extra budget):

```bash
for branch in rollout_control rollout_long; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
    docs/plans/supplements/jump_controller/finetune_readiness.py \
    --branch "$branch" --updates 300 --device cuda:0 \
    --run_name "jump-rollout300-${branch}-20261129-a"
done
```

Branch-specific defaults enforce4096/256worlds respectively, not a shared num_envs
override. Each arm independently restores parent600 and ends at900; do not chain
the treatment from control. Tee logs:`/tmp/opencode/jump-exec-20261128/<branch>-training.log`.

### Verification result — V17 completed training and restoration

- Command: approved loop above; local `summarize_rollout.py <run_dir>` audits
  completed artifacts (not another training run).
- Expectation: actual4096×16 versus256×256 geometry,300newupdates601–900 each,
  19660800transitions per arm, original parent state except ordinary learned
  updates; evaluate training signals separately from physical discovery.
- Actual:both complete300vitals records and correct geometry metadata, same
  minibatch32768/max24gradient steps, gamma .99/lambda .95. All four restoration
  flags true; local summary requires exact saved initial actor/critic/both optimizer
  trees against parent, unchanged parent SHA and finite final checkpoint tensors.
  No sigma intervention. Actual task source SHA both
  `404161bb156f87bf0822a5b3f36927ab8029b526137d64086bdd13593f5af792`.
- Artifacts:control
  `logs/go2jump/Nov29_22-36-05_jump-rollout300-rollout_control-20261129-a/model_900.pt`,
  SHA`e80a879c907e3b4082f360c1fb3e3ac9710c1fbbb6bb5feee1ca3a5ca06ad38e`;
  long`logs/go2jump/Nov29_22-40-52_jump-rollout300-rollout_long-20261129-a/model_900.pt`,
  SHA`1e596ffa792c0ac8e8f951681220ca67eed9f844f6a6becf42e8c53977d69e67`.
- Logs:`/tmp/opencode/jump-exec-20261128/{rollout_control,rollout_long}-training.log`
  and corresponding `-summary.json` including actual geometry, 100-update blocks,
  per-action initial/final sigma, config/LR and state audit.
- Result:PASS for authorized budget/config/resume execution; no jump-success claim.

| Whole300new-update budget | .32s control | 5.12s long |
|---|---:|---:|
| Generated readiness progress units | 79110.83083 | 76345.49863 |
| Readiness completions | 70810 | 72570 |
| Stable pending physics samples | 33255736 | 31578695 |
| Accepted triggers | 61722 | 65792 |
| Finished episodes | 79732 | 77488 |
| Readiness deadlines | 12388 | 5144 |
| Mean logged readiness progress rate | .220345813 | .211635055 |
| Mean logged completion rate | .851135347 | .937532188 |
| Mean logged velocity rate | 4.00294187e-5 | 2.68841997e-5 |
| Mean logged delay rate | −.501277028 | −.556370724 |
| Logged apex / landing rates | 0 / 0 | 0 / 0 |
| Final mean action sigma | .0187736582 | .0197730064 |

Control relative logindices1–6 have undefined episode averages before any episode
finishes:294defined episode-rate rows, but all300updates retained for direct counters/
transition denominators. Long buffer finishes episodes during its first update,
so all300episode-average rows defined. All direct/learner records finite. Episode
rates are not raw returns or direct sampled physical velocities; differing logging
windows/exposure also matter.

| Actual update block | Control velocity rate | Long velocity rate |
|---|---:|---:|
| 601–700 | 2.16404535e-5 | 2.25192302e-5 |
| 701–800 | 3.82219481e-5 | 2.82501287e-5 |
| 801–900 | 5.91225167e-5 | 2.98832403e-5 |

Both curves rise, but long last-block velocity rate≈49.5%below control and whole
budget≈32.8%lower. Long accepts≈6.6%more triggers and has fewer readiness deadlines.
No apex/qualified landing in recorded training windows. These are mixed exposure/
reward outcomes, not proof of improved physical launch. Long throughput late≈8000
transitions/s versus usual≈77000for4096worlds; same data budget costs more wall time.

Prespecified final probes: each fixed900, savedconfig/runtime selectors,
CPU and Warp, seed17,16replicas×.45/.55/.65; no best-checkpoint selection.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run <run> --checkpoint 900 --original_cfg --device <cuda:0|cpu> \
  --seed 17 --replicas 16 \
  --output /tmp/opencode/jump-exec-20261128/<branch>-eval-<backend>.json
```

Corresponding `.log` evidence uses same prefix. Final physical comparison uses
common active upward velocity masks and unweighted200Hz integral/duration;
all failed/readiness trials remain in16-world outcome denominators.

### Verification result — V17 fixed900 physical evaluation

- Command: prespecified evaluation command above for both branches and CPU/Warp;
  local `compare_rollout.py` validates artifacts and aggregates common diagnostics.
- Expectation: recorded checkpoint/config/selector identity, all16-world outcome
  denominators, qualified payment/recovery implies valid launch, physical benefit
  judged separately from rewards and improved readiness exposure.
- Actual:all192replicas ready/accepted, readiness best1 and completion latched;
  all192deadline. Zero confirmed flight, touchdown, A∧B1 launch_complete, scored/
  eligible apex, landing or recovery. No physical/readiness failure or unfinished
  horizon. Height errors remain null, not zero. All16/case had active velocity
  samples. Both actual checkpoint identities match summaries and common task SHA
  `404161bb156f87bf0822a5b3f36927ab8029b526137d64086bdd13593f5af792`.
- Logs:`/tmp/opencode/jump-exec-20261128/{rollout_control,rollout_long}-eval-{warp,cpu}.{json,log}`;
  aggregate `rollout-evaluation-summary.json`. Metadata restores valid_launch,
  contact_and_velocity, quadratic; actual reward dictionaries equal training.
- Result:PASS for reproducible completed evaluation/qualification invariants;
  **FAIL to demonstrate useful physical launch benefit from longer rollouts**.

| Backend / goal m | Control mean maxactive upward m/s | Long mean maxactive upward m/s | Control raw quadratic score | Long raw quadratic score |
|---|---:|---:|---:|---:|
| Warp .45 | .093308890 | .044547534 | 1.35183291e-4 | 3.73736812e-5 |
| Warp .55 | .095120560 | .043801779 | 8.30196574e-5 | 2.27638159e-5 |
| Warp .65 | .098933524 | .040530558 | 6.16916705e-5 | 1.57216278e-5 |
| CPU .45 | .106856010 | .046747692 | 1.37048097e-4 | 3.46494376e-5 |
| CPU .55 | .104773901 | .058803319 | 8.19036921e-5 | 2.47639958e-5 |
| CPU .65 | .105805702 | .055905785 | 5.99003622e-5 | 1.68714744e-5 |

Velocities are mean per-world maxima sampled at50Hz, not true200Hz extrema.
Scores=sum raw unweighted200Hz quadratic integral/sum eligible launch duration;
equal case duration47.91996765s and same gate, but remaining-height differences
can still affect normalized scores. Both physical diagnostics lower in all six
long-rollout cases. One training seed, matched heights and nominal replicas do not
establish independent reliability/statistical confidence.

**Consequences:** more direct temporal coverage did not unlock launch in this
300-update continuation; increasing training trigger exposure did not imply more
productive ascent. Longer collection alone is not supported as a fix by this
trial. It does not prove short buffers/temporal credit assignment irrelevant:
fewer simultaneous worlds alters diversity/RNG, and gamma/lambda attenuation and
unaligned trigger timing remain. No unique exploration/reward/controller/GAE
cause isolated. Approved600new-update budget exhausted; no automatic continuation,
default change, checkpoint selection, staging/commit or completion/archive.
Prior curriculum/setup/results remain intact in actual Exec entries.

### Verification result — V17 final workspace audit

- Command: four touched study Python files `ruff format --check` / `ruff check`,
  `git diff --check`, JSON checkpoint/task/reward-config/readiness/null-apex/
  no-unearned-landing assertions and session file-size guard.
- Expectation/actual:PASS all style/diff checks,192replica invariants and40session
  files≤100000bytes. Rootplan99897bytes, secondcontinuation27994before this entry.
  No code edits since1080unit/52colocated/1realWarp/build gates; unrelated global
  Ruff baseline not claimed clean. Terminal evidence, no separate audit log.
- Result:PASS; prior dirty/unpushed baseline preserved, no staging/commit/archive.

## Exec — 2026-11-29 — phase edit (V18 — concave launch score)

User explicitly approved300+300additional updates,600total, plus post-training
physical/checkpoint-trend checks. Resume existing plan; prior Exec curriculum is
retained, not rewritten. Known ongoing session/unrelated dirt and unpushed commits
preserved; freshness snapshot `/tmp/opencode/jump-exec-20261128/concave-git-baseline.log`.

Both forks independently load pinned parent600
`Nov29_12-57-20_jump-gpu600-readiness-20261129-a/model_600.pt`, SHA
`ce98c3b59d23255441f10abc6088b083b1f7f0dd9dc47bf8537df68d06d40739`.
`concave_control` selects quadratic x²; `concave_launch` selects
`1-(x-1)²=2x-x²`, with x=clip(world body vz/ballistic required velocity,0,1).
Keep finite height guard and no positive credit when target already reached.
Both use valid_launch landing qualification, simultaneous contact_and_velocity
exit, launch1/delay1.1/readiness1/5, original checkpoint sigma, unchanged actor
observations/controller/physics/PPO/gamma.99/lambda.95. Four initial checkpoint
trees audited before learning, adaptive actor LR aligned to restored optimizer.
Seed17,4096Warp worlds×16steps (.32s),65536transitions/update, minibatch32768,
max_gradient_steps24;300additional updates601–900/19660800transitions per arm.
Fresh simulator/RNG, matched setup, no chained forks.

Mechanism: stronger small-ascent incentive may progressively increase physical
pushes; score x=.05 changes .0025→.0975 even without any motion improvement.
Reward increase alone is therefore not evidence. Concavity may instead favor
repeat moderate pulses/occupancy; examine common unweighted quadratic score,
physical upward-velocity peaks and valid takeoffs. No guarantee of growing
oscillation amplitude. Prior failed linear experiment preceded qualified landing.

Verification: analytic clipping/sign/scale/guard/gate/dt/selector/reset contracts;
study metadata/config/state restoration; full unit/colocated/realWarp/style/build
and CPU prepare-only. After both runs, evaluate fixed checkpoints600,700,800,900
on Warp for physical trends (16replicas×.45/.55/.65), and fixed900 on CPU too.
Final900 is prespecified, not selected from the trend. Compare physical maxima
sampled50Hz and common physics-integrated200Hz scores, all-failure denominators,
valid launch/apex/recovery separately, and qualified-payment invariant. One seed
and matched-height nominal replicas are not independent reliability evidence.
No extra training, default promotion, staging/commit or completion/archive.

### Verification result — V18 core math and unchanged default

- Command: core agent's focused six-suite pytest/Ruff; frozen-uv Python
  `/tmp/opencode/jump-exec-20261128/verify_quadratic_equivalence.py`.
- Expectation: concave analytic/selector/gate/dt/reset tests pass; existing default
  quadratic velocity/delay integrals bitwise match archived parent task.
- Actual:234focused tests and touched Ruff passed. Initial archived-oracle harness
  lacked the new diagnostic buffer and raised KeyError launch_concave_score;
  extended local harness only, no product fix. Rerun:8192mixed-mask worlds each
  CPU/CUDA atdt.005/.02 all bitwise equal for default velocity/delay integrals.
  No training run by core agent. Global Ruff still has64unrelated baseline errors.
- Logs:`/tmp/opencode/jump-exec-20261128/concave-quadratic-equivalence{,-rerun}.log`.
- Result:PASS corrected harness and core contract; not evidence of learned ascent.

### Verification result — V18 full preflight and real restoration

- Command: frozen-uv six-file format/Ruff; `python -m pytest -q`;
  `python -m pytest gym learning -q`; real `test_go2jump_warp.py -q -m warp`;
  launcher `--branch concave_launch --updates 300 --device cpu --num_envs 2
  --prepare-only --run_name jump-concave-cpucheck-20261129-a`; `uv build --wheel`.
- Expectation: analytic/wiring regressions and actual checkpoint/config/selector/
  snapshot audits pass before approved training. CPU prepare-only is not GPU
  training geometry and performs no learning.
- Actual:1208default unit passed105deselected;52colocated passed9skipped1deselected;
  1realWarp passed; six-file format/Ruff and wheel build PASS. Real CPU artifact
  `Nov29_23-47-02_jump-concave-cpucheck-20261129-a` verifies four restored state
  trees, derived configs, snapshots, concave/contact_and_velocity/valid_launch,
  launch1/delay1.1/readiness1/5 and additional300→900. No learning.
- Logs:`/tmp/opencode/jump-exec-20261128/concave-{ruff,unit,colocated,warp,prepare,build}.log`.
- Result:PASS. Known unrelated global Ruff baseline remains, skips not proof.

Approved training command (independent forks, not chained):
```bash
for branch in concave_control concave_launch; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
    docs/plans/supplements/jump_controller/finetune_readiness.py \
    --branch "$branch" --updates 300 --device cuda:0 \
    --run_name "jump-concave300-${branch}-20261129-a"
done
```
Branch defaults4096worlds,300new updates each; tee evidence `<branch>-training.log`
under `/tmp/opencode/jump-exec-20261128/`. No extra budget/automatic continuation.

### Verification result — V18 completed training and prespecified physical checks

- Command: approved independent fork loop above,300additional updates each.
- Expectation: matched short geometry/budget, selected form persisted, finite
  learner/direct metrics; later physical trend checks distinguish reward math
  from increasingly strong pushes.
- Actual:both runs completed exactly300records/updates601–900. Per arm19660800
  control transitions/78643200physics samples. Both empty episode-average indices
  1–6 precede first completed episodes; reward-rate means use294defined rows,
  all300updates retained in direct-counter/sample denominators. Rounded stdout
  0.00 is not an exact zero; parsed vitals below distinguish terms.
- Control:`Nov29_23-47-24_jump-concave300-concave_control-20261129-a/model_900.pt`,
  SHA `0ddd02d9263837bd003e36b745317f1289eeb0d7446061544a1403391f8a8b7b`.
- Concave:`Nov29_23-52-13_jump-concave300-concave_launch-20261129-a/model_900.pt`,
  SHA `a4948637ae0dbbb7b42c39af8ae7d500365ba64090ec05920c07590c0664ec7a`.
- Both saved task SHA
  `408929c6833562d8c60459f4edfed5a377a9e6b6591ebce0ac54f65008fdb5a2`.
- Logs:`/tmp/opencode/jump-exec-20261128/{concave_control,concave_launch}-training.log`;
  local `summarize_concave.py` audits four initial trees/unchanged parent/finite
  final checkpoint/config/geometry and writes corresponding summary JSONs during
  post-training job. Final result remains subject to that audit and physical probes.
- Result:training budget completed, no automatic extension; no physical success
  inferred from selected reward rates.

| Metric | Quadratic control | Concave treatment |
|---|---:|---:|
| Generated progress units | 78754.347139 | 77093.979934 |
| Readiness completions | 69111 | 65846 |
| Stable pending physics samples | 34227881 | 36539027 |
| Accepted training triggers | 59279 | 52941 |
| Finished episodes | 80403 | 79659 |
| Readiness deadlines | 14683 | 17072 |
| Final mean action std | .0173469763 | .0189154577 |

Equal100-update block logged launch-velocity rates (different score math):

| Updates | Quadratic | Concave | Quadratic delay | Concave delay |
|---|---:|---:|---:|---:|
| 601–700 | 1.98771543e-5 | .00255127756 | -.467104470 | -.456278358 |
| 701–800 | 3.06570202e-5 | .00333096905 | -.459478513 | -.420185790 |
| 801–900 | 4.78869653e-5 | .00383569209 | -.499859254 | -.386175261 |

Both selected-rate curves rise:control last/first≈2.41,concave≈1.50. This is not a
cross-form physical improvement estimate. Concave accepted≈10.7%fewer training
triggers; apex and qualified landing rates are exactly0in all recorded windows.

Prespecified post-training command, fixed checkpoint sequence (not cherry-picked):
```bash
uv run --frozen python docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run <branch-run> --checkpoint <600|700|800|900> --original_cfg \
  --device cuda:0 --seed 17 --replicas 16 \
  --output /tmp/opencode/jump-exec-20261128/<branch>-it<iteration>-eval-warp.json
```
Also fixed900CPU for each branch. All runs use OMP/MKL threads1 and frozen uv.
Case heights.45/.55/.65,all16-world failure denominators, all runtime selectors
restored from branch metadata. Common quadratic diagnostic/physical maxima and
launch/apex counts decide whether oscillations grow usefully, not selected credit.
Evidence corresponding JSON/logs; local `compare_concave.py` aggregates physical
checkpoint trends after the pending evaluation job completes. No extra training.

### Verification result — V18 physical trends and final evaluation — 2026-11-30

- Command:fixed600/700/800/900Warp and fixed900CPU commands above;
  `uv run --frozen python /tmp/opencode/jump-exec-20261128/compare_concave.py`.
- Expectation:common physical diagnostics reveal whether the stronger small-ascent
  reward increases upward-motion amplitude and valid takeoffs, not just credit.
- Actual:all480replica evaluations accepted triggers and reached deadlines, no
  selected valid launch, scored/eligible apex, landing/recovery, physical/readiness
  failures or unfinished horizons; height errors null. One control800Warp/.65
  confirmed-flight/touchdown event did not qualify launch/landing; all192fixed900
  final probes had no confirmed flight. All16/case had active velocity samples.
- Both local300-update audits PASS exact four initial checkpoint trees against
  pinned parent, unchanged parent hash, finite final checkpoint tensors, original
  sigma, correct geometry/reward config/selectors. Both300task/learner histories
  finite;294defined episode averages after initial six empty-history rows.
- Logs:`/tmp/opencode/jump-exec-20261128/{concave_control,concave_launch}-it{600,700,800,900}-eval-warp.{json,log}`,
  corresponding `-it900-eval-cpu.{json,log}`, both summary JSONs and aggregate
  `concave-evaluation-summary.json`. All evaluation task hashes match saved source
  `408929c6833562d8c60459f4edfed5a377a9e6b6591ebce0ac54f65008fdb5a2`.
- Result:PASS completed prespecified physical checks and qualification invariants;
  no valid-jump discovery, mixed treatment advantage rather than a clear win.

Mean per-world max active upward velocity at50Hz, heights.45/.55/.65:

| Checkpoint/backend | Quadratic m/s (.45/.55/.65) | Concave m/s (.45/.55/.65) |
|---|---|---|
| 600 Warp | .0399073/.0381418/.0429203 | .0442914/.0419856/.0441966 |
| 700 Warp | .0592840/.0665118/.0654558 | .0674338/.0690563/.0782090 |
| 800 Warp | .0983481/.0853173/.0966177 | .0901787/.0881325/.0908213 |
| 900 Warp | .1010564/.1010835/.0967681 | .0882515/.1005286/.1048349 |
| 900 CPU | .1228675/.1206055/.1118087 | .1157208/.1176702/.1132680 |

Common unweighted quadratic score=sum200Hzintegral/sum eligible launch duration:

| Checkpoint/backend | Quadratic (.45/.55/.65) | Concave (.45/.55/.65) |
|---|---|---|
| 600 Warp | 1.6799960e-5/8.6173727e-6/9.0394206e-6 | 1.9769315e-5/1.0190775e-5/8.5794619e-6 |
| 700 Warp | 3.6022440e-5/2.5106154e-5/1.6718412e-5 | 4.9226491e-5/3.0232012e-5/2.3875725e-5 |
| 800 Warp | 1.0447991e-4/5.3282038e-5/4.3699105e-5 | 1.1582975e-4/7.1016134e-5/5.1387048e-5 |
| 900 Warp | 1.4193921e-4/8.7704013e-5/5.8528872e-5 | 1.4387602e-4/9.5945315e-5/6.8230568e-5 |
| 900 CPU | 1.5867008e-4/9.2776513e-5/6.0930303e-5 | 1.5010904e-4/9.6429845e-5/6.6037070e-5 |

**Consequences:** your increasing-amplitude hypothesis has partial support in the
checkpoint trajectory:both policies' sampled upward maxima rise substantially
from600to900. This is not monotonically increasing in every case, and not unique
to concavity. Final concave maxima exceed control only2/6cases; common quadratic
score exceeds control5/6cases. Thus some physical ascent progress exists, but the
concave form does not clearly produce stronger peaks or valid takeoff at this
budget. Approximately.09–.12m/s remains far below required launch speed.

Maxima are control-sampled50Hz, not true200Hz extrema, nor a full oscillation-
amplitude measurement. The proxy tests stronger upward pulses, not their exact
frequency or displacement envelope. Common score also depends on remaining
height/occupancy despite identical gates; aggregate reward is not causal proof.
Initial600mean policies are bitwise the same parent; small Warp replay variation
already changes their sampled maxima, so differences are not exact deterministic
physics controls. Single training seed/matched-height nominal probes do not
establish statistical superiority or reliability. Final900 was selected before
inspection; intermediate results descriptive, not checkpoint cherry-picking.
Defaults remain quadratic; opt-in form retained for reproduction. Approved600
new-update budget exhausted, no extension/default promotion/commit/archive.

### Verification result — V18 final workspace audit — 2026-11-30

- Command:six touched Python files Ruff format/check, `git diff --check`,480
  evaluation checkpoint/task/reward-config/readiness/null-apex/qualified-landing
  assertions, session file-size guard.
- Expectation/actual:PASS all480provenance/invariant assertions, style/diff checks,
  41session files≤100000bytes; rootplan99897bytes, secondExec41564before this entry.
  No code changes after1208unit/52colocated/1realWarp/build gates; unrelated global
  Ruff baseline preserved, not claimed clean. Terminal evidence, no separate log.
- Result:PASS; no staging/commit/archive, pre-existing dirt/unpushed work retained.

## Exec — 2026-12-01 — phase edit (V19 — fresh concave training)

User approved one fresh 1000-update GPU run, not checkpoint continuation.
Earlier Exec entries remain the training curriculum/history; this entry adds
only the new initialization intervention and its consequences.

- Fresh randomly initialized actor/critic and optimizers, iteration 0; no parent
  checkpoint, restored optimizer, sigma reset or adaptive-LR alignment.
- Concave clipped launch score 2x-x², simultaneous contact_and_velocity launch
  exit, valid_launch landing/recovery, readiness weights 1/5, launch velocity
  weight 1, delay 1.1. Other task/PPO/physics/observations unchanged; no actor
  body/COM linear velocity. Default configs/selectors are not promoted.
- Seed17, 4096 Warp worlds, 50Hz control/200Hz physics, 65536 transitions/update
  (16 consecutive steps/world, 0.32s), minibatch32768, max gradient steps24,
  gamma .99/lambda .95; 1000 updates = 65,536,000 control transitions.
- Save every100; final checkpoint1000 is prespecified for CPU/Warp evaluation
  at .45/.55/.65m, seed17, 16 nominal replicas/height/backend. Retain readiness
  failures and deadlines in denominators; report physical ascent/valid launch/
  apex/qualified landing separately from mechanically shaped reward.
- Hypothesis: avoiding a standing-policy checkpoint may improve coordinated
  push-off discovery. This is not guaranteed: readiness discovery is again
  required, and sparse qualification/short GAE horizon remain. One seed and
  unequal training history versus prior continuations do not isolate causality.
- Scoped launcher/tests, full portable/colocated/Warp/style/build gates and
  CPU prepare-only audit precede the authorized GPU run. No extra training,
  default promotion, commit or archive authorized.
- Known baseline preserved: product branch bh574/final/dev/offline_RL ahead4;
  sibling config repo ahead3 with14 pre-existing dirty entries; CORL aligned.
  Status snapshots: /tmp/opencode/jump-exec-20261128/fresh1000-baseline-{product,config}.log.

### Verification result — V19 scoped fresh-run contracts

- Command: frozen-uv scoped pytest for the new fresh launcher and neighboring
  study tests, plus scoped Ruff format/check (agent execution).
- Expectation: explicit no-resume startup, no parent restoration, iteration0,
  fresh sigma/empty optimizers; approved selectors/weights/configs and saved
  source round-trip; truthful prepare-only geometry and1000-update budget.
- Actual:374 scoped tests passed; scoped formatting/lint passed. Only the new
  launcher/test were implemented; generic train/PPO/backend/defaults unchanged.
- Evidence: completed subagent report; real CPU startup/full gates follow.
- Result:PASS for mocked/pure contracts, not training quality.

### Verification result — V19 full gates and CPU preparation

- Commands: frozen-uv Ruff format/check for the two new Python files;
  `python -m pytest -q`; `python -m pytest gym learning -q`;
  `python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`;
  fresh launcher `--device cpu --num_envs 2 --prepare-only --run_name
  jump-fresh1000-cpucheck-20261201-a`; `uv build --wheel`.
- Expectation: portable/backend regressions pass; real startup is iteration0,
  fresh sigma/empty optimizers with approved selectors and snapshot round-trip;
  prepare-only does not learn.
- Actual:1225 default tests passed/105deselected;52 colocated passed/9skipped/
  1deselected;1 real Warp passed. Scoped format/lint and wheel build passed.
  CPU audit passed at
  logs/go2jump/Dec01_10-28-10_jump-fresh1000-cpucheck-20261201-a;
  actual2-world geometry recorded, not confused with4096-world training.
- Logs:/tmp/opencode/jump-exec-20261128/fresh1000-{ruff,unit,colocated,warp,prepare,build}.log.
- Result:PASS. Unrelated whole-repo Ruff baseline is not claimed clean;
  deselections/skips are not backend evidence. No learning in preparation.

Approved real run command (one1000-update run, no automatic extension):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/train_fresh_concave.py \
  --device cuda:0 --num_envs 4096 --max_iterations 1000 \
  --run_name jump-fresh1000-concave-v19-20261201-a
```

Training log:/tmp/opencode/jump-exec-20261128/fresh1000-training.log.

### Verification result — V19 fresh training and initialization audit

- Command: the authorized fresh launcher command above; afterward
  `uv run --frozen python /tmp/opencode/jump-exec-20261128/summarize_fresh1000.py <run>`.
- Expectation:1000 updates from iteration0, no checkpoint/optimizer restoration,
  finite learning/checkpoint tensors, actual task-event counters and per-term
  curves; no successful-jump inference from selected credit alone.
- Actual:run logs/go2jump/Dec01_10-28-31_jump-fresh1000-concave-v19-20261201-a,
  model_1000.pt SHA256
  b10003b31e3ccb9c2cbc2a3f13a7283cc9c4ef9f7c3d7983ade358c659f8f15e;
  saved task SHA256
  408929c6833562d8c60459f4edfed5a377a9e6b6591ebce0ac54f65008fdb5a2.
  Exactly1000 vitals rows/65,536,000 control transitions/262,144,000 physics
  samples. Initialmodel0 optimizers have empty state and all12sigmas exactly1;
  initial/final checkpoint tensors finite. All task/learner/episode metrics
  finite in all1000rows, with no empty-history averages in this fresh run.
- Final lifetime generated counters: progress246822.5645, readiness completions
  236006, stable pending physics samples57471299, accepted triggers234388,
  finished episodes374960, readiness deadlines139556. These are generated
  cumulative counters, not success fractions or terminal-masked credited returns.
- Initial100updates:0accepted triggers/0readiness completions;101–200:0triggers/
  2completions. By301–400,31859triggers/0readiness deadlines; last100updates
  29459triggers/9readiness deadlines. Completion and acceptance need not match
  within windows because the sampled ready wait separates them.
- Final mean learned sigma .01715544, after fresh1.0 initialization. No floor,
  reset, freeze or checkpoint prior was used. Actual weights/selectors and
  initialization metadata are in branch_metadata.json.

Equal100-update mean logged reward-rate curves (not physical velocities or raw
returns; readiness exposure/episode duration changes affect these averages):

| Updates | Launch velocity | Launch delay | Readiness completion | Apex / landing |
|---|---:|---:|---:|---:|
|1–100|0|0|0|0 / 0|
|101–200|0|0|0|0 / 0|
|201–300|.0078284|−.442010|.724170|0 / 0|
|301–400|.0154481|−.797250|1.216240|0 / 0|
|401–500|.0170354|−.801205|1.220049|0 / 0|
|501–600|.0187357|−.787449|1.195370|0 / 0|
|601–700|.0183376|−.765697|1.162083|0 / 0|
|701–800|.0189338|−.750284|1.138701|0 / 0|
|801–900|.0204530|−.754310|1.144809|0 / 0|
|901–1000|.0207152|−.747970|1.135466|0 / 0|

- Evidence:training log and fresh1000-summary.json under
  /tmp/opencode/jump-exec-20261128/; summary includes100-update counter deltas
  and per-action initial/final sigma. Rounded stdout is not the measurement.
- Result:PASS for authorized execution/freshness/finite-state audit. Readiness
  and selected ascent credit improved; no apex or qualified landing was logged.
  Physical evaluation remains necessary; this run alone cannot isolate whether
  initialization, corrected objective or longer total optimization explains
  any difference from historical continuations.

Prespecified final evaluation command (bothCPU/Warp, no additional training):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run Dec01_10-28-31_jump-fresh1000-concave-v19-20261201-a \
  --checkpoint 1000 --original_cfg --device <cpu|cuda:0> --seed 17 --replicas 16 \
  --output /tmp/opencode/jump-exec-20261128/fresh1000-eval-<backend>.json
```

### Verification result — V19 final CPU/Warp physical evaluation

- Command: the prespecified checkpoint1000 evaluator command above for cuda:0
  and cpu, original saved configs and runtime metadata, seed17,
  16replicas/height at .45/.55/.65m, no post-result checkpoint selection.
- Expectation: report actual upward speed, contact/launch/apex/landing outcomes,
  common unweighted integrals and all failure denominators. A large selected
  reward alone is not evidence of a successful jump.
- Actual:all96replicas became ready/accepted their trigger; all96 reached the
  event deadline. Zero confirmed flight, touchdown, selected A∧B1 launch,
  apex, landing or recovery; no physical/readiness failure or unfinished horizon.
  All readiness best fractions1/completion latchestrue. Eligible apex0 and
  height errorsnull; null must not be interpreted as zero error.
- All six cases used the training checkpoint/task hashes above, explicit
  concave/contact_and_velocity/valid_launch metadata and unchanged saved reward
  config. All16worlds/case have active velocity samples; eligible launch
  duration47.91996765s per16-world case.

| Backend | Goal m | Mean per-world max upward vz,50Hz m/s | Common quadratic score,200Hz | Common concave score,200Hz | Deadlines / denominator |
|---|---:|---:|---:|---:|---:|
|Warp|.45|.139026|.00133527|.0449671|16/16|
|Warp|.55|.139343|.000764649|.0337691|16/16|
|Warp|.65|.138184|.000524784|.0282232|16/16|
|CPU|.45|.123983|.00112115|.0417628|16/16|
|CPU|.55|.122894|.000648593|.0318106|16/16|
|CPU|.65|.122341|.000442475|.0259292|16/16|

Maxima are50Hz control-boundary samples, not true200Hz extrema. Scores are
summed unweighted physics integrals divided by summed eligible launch duration,
not means of per-world ratios or episode-logged reward rates. Remaining body
height and positive-velocity occupancy influence them; higher integrated score
does not imply the same proportional gain in peak velocity or oscillation
amplitude. One training seed and matched nominal height probes do not provide
independent reliability estimates/statistical superiority.

- Logs/JSON:/tmp/opencode/jump-exec-20261128/fresh1000-eval-{warp,cpu}.{json,log};
  audited physical summary:fresh1000-evaluation-summary.json in the same root.
- Result:PASS for execution/provenance/qualification invariant checks; the
  behavioral goal of a valid jump was NOT achieved in this experiment.

#### Consequences / next-decision boundary

Fresh training with all three requested features learned readiness and stronger
integrated ascent credit, without needing a standing-policy checkpoint. It
still did not discover takeoff after1000updates; the final sampled upward
speeds remain far below the roughly2m/s ballistically required for these goals.
Historical continuation studies had smaller integrated scores, but they differ
in initialization and optimization history: this is not a matched fresh-control
ablation proving which ingredient caused the improvement. The learned behavior
could exploit repeated modest upward motion; full trajectory evidence would be
needed to distinguish that from one coordinated push. The scripted capability
diagnostic already demonstrated sufficient simulated impulse under coordinated
commands, not PPO learnability or a global actuator-capability guarantee.

No default selectors/weights promoted, no further budget, training, commit or
archive authorized. User chooses the next phase/direction; retain the complete
prior Exec curriculum and this negative takeoff result.

### Verification result — V19 final workspace audit

- Commands: two new Python files Ruff format/check; `git diff --check`; size
  guard over changed/untracked product files; final evaluation JSON invariants.
- Expectation: scoped style/whitespace and per-file100000byte guard pass;
  all96probes match checkpoint/task/selectors/readiness/qualified-landing rules.
- Actual:PASS,43session paths under limit; rootplan99904bytes, secondExec53654
  bytes before this short audit entry. All96 provenance/readiness/null-apex/
  no-unearned-landing invariants passed. No code edits after1225unit/52colocated/
  1realWarp/build gate; unrelated whole-repo Ruff baseline remains untouched.
- Evidence:terminal audit output and fresh1000-evaluation-summary.json; no
  separate final-audit log. Result:PASS, no staging/commit/archive.

## Exec — 2026-12-01 — phase edit (V20 — weight and duration follow-up)

User approved two separate 1000-update runs (2000 total new updates):

| Run | Start | Launch velocity weight | Updates / selected final checkpoint |
| --- | --- | ---: | --- |
| Fresh higher weight | New seed-17 initialization | 10 | 1–1000 / 1000 |
| Longer continuation | V19 checkpoint1000 | 1 | 1001–2000 / 2000 |

The continuation parent is
`Dec01_10-28-31_jump-fresh1000-concave-v19-20261201-a/model_1000.pt`,
SHA256 `b10003b31e3ccb9c2cbc2a3f13a7283cc9c4ef9f7c3d7983ade358c659f8f15e`.
Restore/audit actor, critic and both optimizer trees, align the separate adaptive
actor learning-rate scalar to the restored optimizer LR, and do not reset sigma.
Fresh initialization must instead show iteration zero, empty optimizer states
and fresh learnable sigma. Neither run restores simulator/RNG trajectories.

Both use concave clipped `2*x-x*x`, simultaneous contact-and-body-velocity exit,
valid-launch-qualified landing/payment/recovery, readiness weights1/5 and launch
delay1.1. Other coefficients, observations (no actor base linear velocity),
controller/physics, seed17, 4096 Warp worlds, 65536 transitions/update (16 steps,
0.32s/world), minibatch32768, max-gradient-steps24, gamma.99/lambda.95 stay fixed.
Each run adds 65,536,000 control transitions. Persist the fresh weight10 override
in its saved config and all runtime selectors in metadata; defaults stay unchanged.

Mechanisms: higher small-ascent incentive may promote coordinated push-off;
longer optimization may strengthen the V19 signal beyond its slowing growth.
Both can instead reinforce moderate upward-motion occupancy. Weighted reward
growth alone is not success. Compare coefficient-adjusted curves, raw common
scores, sampled physical upward velocity and valid launch/apex/landing counts.
The fresh-weight branch is compared descriptively with V19 fresh weight1; these
are not two matched continuation arms and cannot isolate every history effect.

Verification: focused launcher/config/snapshot/restoration tests, default unit
and colocated suites, real Warp smoke, scoped Ruff/build and real CPU prepare
for both modes. Final checkpoints1000/2000 are prespecified for saved-config
CPU/Warp checks (seed17,16 replicas per height .45/.55/.65, all failures retained).
Report 100-update windows and assess plateau after the fixed budget; no automatic
early-stop rule or extension is approved. Preserve prior curriculum above.

Baseline: product branch `bh574/final/dev/offline_RL` ahead4 with ongoing session
changes; config repo ahead3 with14 pre-existing dirty entries; CORL aligned at
`02c9aa6ffbbf75229b9272d677b23684efd39da3`. User approval continues this known
dirty session; preserve unrelated work. No staging/commit/archive authorized.

### Verification result — V20 launcher contracts

- Command: scoped pytest for the follow-up launcher and existing fresh/snapshot
  contracts, plus scoped Ruff format/check (delegate execution).
- Expectation: fresh branch never loads a checkpoint; continuation restores four
  trees exactly before learning, preserves sigma and aligns adaptive LR; copied
  config round-trips weight10 without mutating defaults/parent. Budgets remain
  exactly1000 additional updates with final iterations1000/2000.
- Actual:397 focused tests passed; scoped style passed. New study launcher and
  its regression file only; no generic train/PPO/backend changes.
- Evidence: delegate terminal output; full-gate and real-prepare logs follow in
  `/tmp/opencode/jump-exec-20261128/followup-*`. Result:PASS for mocked wiring,
  not yet real simulator startup or learning quality.

### Verification result — V20 full gate and real preparation

- Commands: `uv run --frozen python -m pytest -q`; explicit `pytest gym learning
  -q`; `pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`; two-file Ruff
  format/check; `uv build --wheel`; follow-up launcher `--branch fresh_x10` and
  `--branch continue`, each `--device cpu --num_envs 2 --prepare-only`.
- Expectation: portable/backend gates pass and both initialization paths verify
  actual configs/snapshots/selectors and exact1000-update budgets without learning.
- Actual:1248 default unit tests passed,105 deselected;52 colocated passed,
  9 skipped/1 deselected;1 real Warp passed; scoped style and wheel build passed.
  Real CPU fresh and restored preparation passed. Artifacts respectively
  `Dec01_11-04-50_jump-v20-fresh_x10-cpucheck-20261201-a` and
  `Dec01_11-04-52_jump-v20-continue-cpucheck-20261201-a` under `logs/go2jump/`.
  Fresh optimizers empty; continuation four-state restore and LR alignment
  checked; no sigma reset. Actual prepare geometry is2worlds, not GPU training.
- Logs: `/tmp/opencode/jump-exec-20261128/followup-{ruff,unit,colocated,warp,
  fresh_x10-prepare,continue-prepare,build}.log`. Result:PASS. Known unrelated
  whole-repo Ruff baseline remains; skips are not backend proof.

Approved training command (independent histories, sequential GPU execution):

```bash
for branch in fresh_x10 continue; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
    docs/plans/supplements/jump_controller/train_launch_followup.py \
    --branch "$branch" --run_name "jump-v20-${branch}-20261201-a"
done
```

Tee each branch to `followup-<branch>-training.log` in the evidence directory.
Only these2000new updates are approved; no continuation until plateau by an
open-ended budget, no default changes or automatic promotion.

### Verification result — V20 completed training and checkpoint audit

Command: the approved sequential launcher loop above. Expectation: exactly1000
new updates per run, truthful initialization/restoration and finite model/task
state; behavioral success requires physical valid launch, not scaled credit.

Artifacts under `logs/go2jump/`:

- Fresh:`Dec01_11-05-16_jump-v20-fresh_x10-20261201-a/model_1000.pt`, SHA256
  `7b78dc3f948d1934770174d499354fc756a81ed6d1b1cc7a680a954617027ae2`.
- Continue:`Dec01_11-20-56_jump-v20-continue-20261201-a/model_2000.pt`, SHA256
  `1406c3564621f775a7094c323473ff4361ad9b36062dec74510f6c408e2689ab`.
- Both saved task SHA256
  `408929c6833562d8c60459f4edfed5a377a9e6b6591ebce0ac54f65008fdb5a2`.

Each has1000 vitals records and65,536,000new control transitions. Fresh sigma
starts at1 with empty optimizers; continuation audits all four parent trees
exactly and preserves sigma, aligning the separate adaptive LR scalar from.001
to restored actor optimizer2e-5 (critic.001). Fresh has no undefined episode
averages. Continuation relative log indices1–6 have empty episode averages
before any finish; use994 defined rows for whole-budget reward means while
retaining all1000 updates for counters/transition denominators. These startup
NaNs are not nonfinite task/optimizer evidence. Actual geometry4096x16/.32s,
65536samples/32768minibatch/24gradientsteps remains unchanged.

Mean logged launch reward by100-update window (not physical velocity/raw return):

| Fresh updates | Fresh weighted launch (w=10) | Continued updates | Continued launch (w=1) |
| --- | ---: | --- | ---: |
| 1–100 | 0 | 1001–1100 | .0191734 |
| 101–200 | 0 | 1101–1200 | .0215408 |
| 201–300 | .0537334 | 1201–1300 | .0219255 |
| 301–400 | .1038790 | 1301–1400 | .0219053 |
| 401–500 | .0597434 | 1401–1500 | .0227439 |
| 501–600 | .1295698 | 1501–1600 | .0222792 |
| 601–700 | .1865858 | 1601–1700 | .0217137 |
| 701–800 | .2556832 | 1701–1800 | .0220842 |
| 801–900 | .3056168 | 1801–1900 | .0216619 |
| 901–1000 | .3555349 | 1901–2000 | .0200035 |

Divide fresh rates by10 before comparing with V19/continuation. Final fresh
adjusted rate.0355535 is about72% above V19 final.0207152; last-window fresh
growth16.3%, so selected credit has not visibly plateaued at this budget.
Continuation is flat/nonmonotonic across much of1100–1900 and declines7.7% in
the last window, below V19 final100. This supports diminishing reward progress,
not a proof of a hard physical limit or an irreversible optimum. Exposure and
episode-duration changes influence these logged rates.

| Generated counter / statistic | Fresh weight10 | Continue weight1 |
| --- | ---: | ---: |
| Readiness best-progress units | 216015.0722 | 285407.5630 |
| Readiness completions | 178887 | 273848 |
| Stable pending physics samples | 95207704 | 69750046 |
| Accepted triggers | 157044 | 261394 |
| Finished episodes | 357812 | 288266 |
| Readiness deadlines | 179562 | 17595 |
| Final mean sigma | .0162948 | .0178492 |

Tiny nonzero apex-rate entries appeared in fresh updates289,916,944,948,998
and continuation1638; these logger entries are not event counts or evidence of
valid A-and-B launch. Landing reward remains zero throughout both runs. Fresh
weight10 reduces trigger exposure versus V19 fresh weight1 (157044 vs234388
over equal1000-update budgets). All observed apex pulses require final physical
inspection before calling this learned jumping.

Evidence: `followup-{fresh_x10,continue}-training.log` and corresponding
`-summary.json` under `/tmp/opencode/jump-exec-20261128/`; local
`summarize_followup.py` audits initial/final checkpoints and uses fresh versus
restored paths explicitly. Training budget PASS; physical outcome pending the
prespecified checks below. No extra budget is implied by continued fresh growth.

Final probe command, each branch with its selected final checkpoint1000/2000:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run <run> --checkpoint <1000-or-2000> --original_cfg \
  --device <cuda:0-or-cpu> --seed 17 --replicas 16 \
  --output /tmp/opencode/jump-exec-20261128/followup-<branch>-eval-<backend>.json
```

Expectation: correct checkpoint/config/selectors and all16 replicas retained per
height .45/.55/.65, including failures; report raw scores, physical velocities
and valid launch/apex/qualified recovery separately. No checkpoint cherry-picking.

### Verification result — V20 final physical evaluation

Command: the four prescribed saved-config CPU/Warp probes above, then local
`compare_followup.py` writing `followup-evaluation-summary.json`. Expectation:
matching final checkpoint/task/reward config/runtime selectors, all16 replicas
retained per case, and no unqualified landing/payment/recovery.

Actual: all192 trials reached deadlines; zero selected A-and-B launch, scored
apex, landing or recovery. Fresh accepted86/96 (Warp14/14/13,CPU15/15/15 across
ascending heights), continued91/96 (Warp16/16/13,CPU16/15/15). The remaining10/5
are readiness failures, included in deadline totals—not omitted successes.
No physical failures or unfinished horizons; all height errors null because
no eligible apex. Fresh had two force-threshold flight/touchdown detections
(Warp/.55 andCPU/.45); continuation had32 (Warp3/7/8,CPU5/4/5). These are not
valid launch or meaningful geometric clearance evidence; no 200Hz trajectory
classification of these events was performed here. Rare training apex credit
did not reproduce as a final mean-policy scored apex.

Mean per-world active upward maxima sampled at50Hz, plus common unweighted
quadratic score integrated at200Hz (sum raw integral/sum actual launch duration):

| Backend / height | Fresh weight10 upward max m/s | Continued weight1 upward max m/s | Fresh raw quadratic score | Continued raw quadratic score |
| --- | ---: | ---: | ---: | ---: |
| Warp/.45 | .461483 | .173981 | .00991680 | .00172876 |
| Warp/.55 | .443079 | .178352 | .00562109 | .00105579 |
| Warp/.65 | .456436 | .171447 | .00411340 | .00071938 |
| CPU/.45 | .382839 | .161246 | .00695382 | .00143983 |
| CPU/.55 | .377100 | .162079 | .00404135 | .00085083 |
| CPU/.65 | .377309 | .166300 | .00283922 | .00064415 |

Available active samples correspond to accepted-trigger counts above, not all16
replicas; physical means are conditional on active exposure while all outcome
counts retain16. Fresh durations are41.92997/41.92997/38.93497s Warp and44.92497s
each CPU case; continued47.91997/47.91997/38.93497s Warp and47.91997/44.92497/
44.92497s CPU. This matters for readiness/survival selection. The historical
V19 parent had all16 active in every case, with upward maxima .138–.139m/s Warp
and .122–.124m/s CPU: fresh weight10 shows roughly3.1–3.3x larger sampled upward
maxima among active replicas, and continuation roughly1.25–1.36x. Common raw
quadratic scores increase in both arms versus that parent. Maxima are50Hz, not
true200Hz extrema; score also depends on remaining height and positive-motion
occupancy, so neither is proof of a coordinated push or achieved target height.

Common raw concave scores, ascending heights: fresh Warp .0985083/.0752603/
.0657507,CPU .0800838/.0616595/.0516954; continued Warp .0508244/.0401333/
.0339806,CPU .0460889/.0360727/.0315651. Selected weighted reward is deliberately
not used for cross-weight physical conclusions. JSONs preserve per-replica data.

Checkpoint/source hashes match the training artifacts above; saved-config
round-trip preserves fresh weight10 and continued weight1, with concave/
contact_and_velocity/valid_launch restored from metadata. Initial/final tensor
audits passed; continuation initial four trees equal the unchanged parent;
fresh initial optimizers empty and sigma1. No sigma intervention in either.
All accepted replicas satisfy readiness history; no landing/payment/recovery
without launch_complete. Evidence: `followup-<branch>-eval-<backend>.{json,log}`,
`followup-<branch>-summary.json`, `followup-evaluation-summary.json`, and local
analysis scripts under `/tmp/opencode/jump-exec-20261128/`.

Result: implementation/provenance PASS; requested valid-jump behavior NOT MET.
Fresh higher weight is a useful partial physical-ascent improvement in this
single-seed comparison, at the cost of lower readiness/trigger exposure. It has
not visibly plateaued in selected launch credit, but its .38–.46m/s sampled
upward maxima remain far below roughly2m/s needed for requested heights.
Continuation shows a flat/nonmonotonic then declining logged launch rate despite
some improved physical maxima versus checkpoint1000; reward plateau is not a
physical-capacity proof. These arms have different histories and one seed;
matched nominal heights are not independent reliability trials or statistical
causal evidence. Full post-trigger profiles could distinguish growing pushes
from moderate-motion occupancy but are not automatically authorized by this run.

Both approved1000-update budgets are exhausted. Retain defaults and previous
curriculum; no additional training, weight promotion, commit or archive. User
chooses the next phase/direction.

### Verification result — V20 final workspace audit

- Commands: two new Python files Ruff format/check, `git diff --check`, changed/
  untracked product file-size guard, final evaluation JSON invariant checks.
- Expectation: scoped style/whitespace and100000byte/file guard pass, correct
  actual reward weights/config/provenance and retained all-failure denominators.
- Actual:PASS;45session paths under limit, rootplan99916bytes, secondExec69227
  before this short entry. All192 weight/deadline/null-apex invariants passed;
  comparison also verified checkpoint/task/selectors and qualified-payment rules.
  No code changes after1248unit/52colocated/1realWarp/build gates. Unrelated
  global Ruff baseline preserved, no staging/commit/archive.
- Evidence:terminal audit output and followup-evaluation-summary.json; no separate
  final-audit log. Result:PASS for verification, not learned-jump success.

## Exec — 2026-12-01 — phase edit (V21 — continue weight10)

User approved exactly1000 additional updates of the V20 fresh-weight10 policy:
parent `Dec01_11-05-16_jump-v20-fresh_x10-20261201-a/model_1000.pt`, SHA256
`7b78dc3f948d1934770174d499354fc756a81ed6d1b1cc7a680a954617027ae2`.
New branch `continue_x10` restores/audits actor, critic and both optimizers,
preserves learned sigma and aligns the separate adaptive actor LR scalar to
the restored optimizer LR. Fresh simulator/RNG, seed17; not trajectory-exact
resume. Updates1001–2000, save every100, final checkpoint2000 prespecified.

Unchanged: concave clipped2x-x², simultaneous contact_and_velocity launch exit,
valid_launch-qualified landing/payment/recovery, weights launch10/delay1.1/
readiness1/5, all other rewards, observations (no actor base linear velocity),
controller/physics/gains,4096Warp worlds/16steps/.32s,65536transitions/update,
minibatch32768/maxgrad24/gamma.99/lambda.95. This adds65,536,000control
transitions. Parent/defaults must remain unchanged; persist copied config and
runtime selectors for reproducible evaluation.

Motivation: V20 fresh weight10 selected credit still rose16.3% in its final
100-update window and active sampled upward maxima reached.38–.46m/s, but no
valid takeoff and only86/96evaluation triggers. The read-only crouchness replay
then showed27–29mm body dips around.30s, calf folding.13–.25rad and upward
peaks50–100ms later. All-leg flexion occurred only1/15CPU and2/14Warp accepted
cases;3–8repeated dips and asymmetric thigh motion. These are shallow repeated
compression/extension, not clean coordinated takeoff. Evidence:
`/tmp/opencode/jump-exec-20261128/crouchness-v20/REPORT.md` and raw traces.

Hypothesis: further optimization may grow productive push-off; alternative is
reward growth from repeated moderate motion with no launch. Report every100
updates, coefficient-adjusted launch rate plus delay/readiness exposure; assess
flattening/decline descriptively at fixed budget, not a proven hard plateau or
automatic stopping/extension rule. Final2000CPU/Warp seed17/16replicas per
height.45/.55/.65, all failures retained; compare actual ascent/events and
crouch/extension coordination with parent1000, not weighted reward alone.

Scope: study launcher/tests, actual execution docs, local analysis/observers.
No generic PPO/backend/default changes. Existing session/unrelated dirt and
ahead commits preserved, CORL aligned; baseline snapshots:
`/tmp/opencode/jump-exec-20261128/weight10cont-baseline-{product,config}.log`.
No further training beyond1000new updates, default promotion, commit or archive.

### Verification result — V21 scoped continuation contracts

- Command: scoped pytest over follow-up/fresh/snapshot contracts and two-file
  Ruff format/check (delegate execution).
- Expectation: `continue_x10` selects the pinned weight10 parent/hash, preserves
  its full saved configuration/sigma and four checkpoint states, aligns adaptive
  LR, persists snapshots/selectors, and adds exactly1000updates to2000. Existing
  V20 branches and malformed-parent rejection must remain intact.
- Actual:420 scoped tests passed, touched-file style passed. Only the study
  launcher and regression test changed; no simulator/training/build in this run.
- Evidence:delegate terminal output; full-gate/real-prepare logs follow as
  `/tmp/opencode/jump-exec-20261128/weight10cont-*`. Result:PASS for wiring,
  not simulator startup, physical coordination or learned jump quality.

### Verification result — V21 full gate and real prepare

- Commands: two-file Ruff format/check; default `python -m pytest -q`;
  explicit `pytest gym learning -q`; real `test_go2jump_warp.py -q -m warp`;
  `uv build --wheel`; launcher `--branch continue_x10 --device cpu --num_envs 2
  --prepare-only --run_name jump-v21-continue-x10-cpucheck-20261201-a`.
  Python commands use `uv run --frozen`, OMP/MKL threads1.
- Expectation: portable/backend/style/build gates and actual continuation audits
  pass before learning; copied weight10/metadata restore the approved setup.
- Actual:1271 default tests passed,105 deselected;52 colocated passed,9 skipped/
  1 deselected;1 real Warp passed; scoped style and wheel passed. Real CPU
  artifact `logs/go2jump/Dec01_13-21-14_jump-v21-continue-x10-cpucheck-20261201-a`
  passed exact four-state/config/snapshot/selector/LR/budget audits, no learning.
  Actual2world preparation geometry is not the4096world training geometry.
- Logs: `/tmp/opencode/jump-exec-20261128/weight10cont-{ruff,unit,colocated,
  warp,prepare,build}.log`. Result:PASS. Known unrelated whole-repo Ruff baseline
  untouched; skipped tests are not backend proof.

Approved training command from product root:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/train_launch_followup.py \
  --branch continue_x10 --run_name jump-v21-continue-x10-20261201-a
```

Tee `weight10cont-training.log` in the evidence directory. Exactly1000additional
updates, no open-ended plateau search or default promotion.

### Verification result — V21 completed training

Command: approved `continue_x10` launcher above. Expectation:1000additional
updates1001–2000, unchanged weight10/selectors/geometry, truthful checkpoint
restoration and finite tensors. Physical launch behavior is checked separately.

Actual run `logs/go2jump/Dec01_13-21-34_jump-v21-continue-x10-20261201-a`,
checkpoint2000 SHA256
`76a127b585321814cfa25ee9760397bf1559e3e2128937f7516a055bcfef3001`.
Saved task SHA256
`408929c6833562d8c60459f4edfed5a377a9e6b6591ebce0ac54f65008fdb5a2`.
Exactly1000 vitals rows/65,536,000new control transitions/262,144,000physics
samples. Relative log indices1–6 have undefined episode averages before the
first finished episode; use994 defined rows for whole-budget episodic means,
all1000 for generated counters. Optimizer/task finiteness is audited separately
from this logger empty-history condition. Adaptive actor LR scalar aligned from
.001 to restored optimizer2e-5, critic.001; sigma is not reset.

| Updates | Logged launch velocity (w=10) | Launch delay | Readiness completion | Apex | Landing |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1001–1100 | .3539643 | -.4983603 | .8060732 | .00008282 | 0 |
| 1101–1200 | .3678360 | -.4784035 | .7891988 | .00019730 | 0 |
| 1201–1300 | .4163978 | -.4960725 | .8154345 | .00025737 | 0 |
| 1301–1400 | .4578001 | -.5160289 | .8397264 | .00041962 | 0 |
| 1401–1500 | .5126822 | -.5587363 | .8942706 | .00051793 | 0 |
| 1501–1600 | .5509276 | -.5763439 | .9192870 | .00076564 | 0 |
| 1601–1700 | .5563925 | -.5743449 | .9195190 | .00062772 | 0 |
| 1701–1800 | .6026369 | -.6034655 | .9593191 | .00121055 | 0 |
| 1801–1900 | .6292677 | -.6220277 | .9895844 | .00104983 | 0 |
| 1901–2000 | .6531216 | -.6352457 | 1.0074719 | .00103090 | 0 |

These are mean episode-normalized logged reward rates, not velocity or event
counts. Selected launch credit rises84.5% first-to-last continuation window,
83.7% versus parent901–1000(.3555349), and3.8% final-versus-previous window.
Growth slows but no clearly flat selected-credit plateau is demonstrated at
this budget. Divide launch values by10 for unweighted credit; changed active
exposure/delay/readiness also influences the rates.602 log rows have nonzero
apex rate, not602apex events, and apex does not itself require B1achievement.
Landing rate is zero in every recorded row. No takeoff conclusion from rates alone.

Final generated counters: readiness progress264605.3586, completions242192,
stable pending physics samples93563710, accepted triggers228921, finished
episodes269358, readiness deadlines30621. These cumulative counters restart
for this fresh simulator and must not be added implicitly to parent metrics.
Final mean learned sigma.0157091, per-action values retained in summaryJSON.
Evidence: `weight10cont-training.log`, `weight10cont-summary.json` and local
`summarize_followup.py` in `/tmp/opencode/jump-exec-20261128/`.

Final checks use checkpoint2000, saved configs/runtime metadata, deterministic
mean inference, seed17,16replicas per.45/.55/.65 onCPU/Warp, all failures retained:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run Dec01_13-21-34_jump-v21-continue-x10-20261201-a --checkpoint 2000 \
  --original_cfg --device <cuda:0-or-cpu> --seed 17 --replicas 16 \
  --output /tmp/opencode/jump-exec-20261128/weight10cont-eval-<backend>.json
```

Also replay.55m with a temporary200Hz observer to compare actual flexion/
extension/body dips against parent1000; raw profiles, not target-only motion.
The1000new-update budget is exhausted; no automatic continuation or default change.

### Verification result — V21 fixed2000 CPU/Warp evaluation

Command: the prescribed two saved-config final2000 probes above; local JSON
analysis writes `weight10cont-evaluation-summary.json`. Expectation: matching
checkpoint/task/config/selectors, all16 replicas per height retained, no landing
payment/recovery without selected valid launch; independently assess ascent.

Provenance PASS: saved checkpoint/hash/task match training, launch10/delay1.1/
readiness1/5 and concave/contact_and_velocity/valid_launch restored. Local
`summarize_followup.py` additionally passed exact initial actor/critic/both
optimizer equality against unchanged pinned parent, finite initial/final
checkpoint tensors and monotonic generated counters. Sigma remains learned;
no separate intervention.

All96 trials reached deadlines;88/96 accepted triggers (Warp16/15/14 and
CPU14/14/15 by ascending height),8 readiness failures retained in the deadline
denominator. No physical failures or unfinished horizons. Force-threshold
flight/touchdown33/96 (Warp7/5/6,CPU5/5/5); zero selected A-and-B launches,
qualified landing or recovery. One Warp/.65 replica2 scored an eligible apex
at rootheight.3395146m, missing its.65m goal by.3104854m; launch_complete=false.
Other cases have no eligible apex and null height error. An apex pulse and
threshold contact loss are not evidence of reaching the requested height or
passing B1. Do not label all these brief force events geometric flight.

| Backend / height | Active sampled replicas /16 | Mean max active upward m/s | Raw quadratic score | Raw concave score |
| --- | ---: | ---: | ---: | ---: |
| Warp/.45 | 16 | .683184 | .02179976 | .13676468 |
| Warp/.55 | 15 | .651338 | .01269945 | .10762577 |
| Warp/.65 | 14 | .675587 | .00907699 | .09183674 |
| CPU/.45 | 14 | .634662 | .01733640 | .11780431 |
| CPU/.55 | 14 | .586150 | .00997876 | .09346270 |
| CPU/.65 | 15 | .584002 | .00664421 | .07617622 |

Maxima are per-world50Hz active-state sampled maxima averaged only over available
active replicas—not true200Hz extrema or all16 unconditional physical means.
Scores=sum raw200Hz unweighted integrals/sum actual launch duration, not average
of per-replica ratios. Durations Warp47.91997/44.92497/41.92997s;CPU41.92997/
41.92997/44.92497s. All16 outcomes remain counted, including readiness failures.

Compared with parent1000, maxima increase roughly1.47–1.66x across the six cases
(.38–.46 to.58–.68m/s), common raw quadratic/concave scores rise in all six.
This is useful partial physical progress, not solely scaled reward growth,
although active-replica selection differs (parent86/96 vs88/96accepted), remaining
height/occupancy affects normalized scores, and no matched unchanged checkpoint
control or independent training seeds establish causality/reliability.

Evidence: `weight10cont-eval-{warp,cpu}.{json,log}`, `weight10cont-summary.json`
and `weight10cont-evaluation-summary.json` under the evidence directory. Result:
verification PASS; requested valid-launch/height-conditioned jump NOT MET. The
additional200Hz.55m coordination comparison follows separately; no extra training.

### Verification result — V21 crouch coordination and consequences

Test: deterministic checkpoint2000 replay at.55m, seed17,16replicas perCPU/Warp,
same saved config/selectors and immutable parent1000 definitions. A temporary
observer copies exact trigger baseline and200Hz live root/joint/contact state
after original task calls, without control writes or RNG draws. Expectation:
distinguish productive coordinated push from increased repeated oscillations;
preserve task/config/assets/evaluator/checkpoint hashes and all failure outcomes.

Command/procedure: local `crouchness_v21_observer.py` with standard evaluator
arguments `--load_run Dec01_13-21-34_jump-v21-continue-x10-20261201-a
--checkpoint 2000 --original_cfg --device <cpu-or-cuda:0> --seed 17 --replicas 16
--heights .55 --output <new-V21-prefix>.json`, followed by cloned V21 analyzers.
Historical parent scripts/artifacts are not overwritten. Report includes exact
commands, hashes and raw paths:
`/tmp/opencode/jump-exec-20261128/crouchness-v21/REPORT.md`.

| Measurement | Parent1000 CPU / Warp | Continued2000 CPU / Warp |
| --- | --- | --- |
| Accepted triggers /16 | 15 /14 | 14 /15 |
| First resolved dip median depth, mm | 26.7 /29.2 | 38.98 /44.19 |
| First dip median time, ms | 295 /320 | 280 /290 |
| All-four actual thigh AND calf flexion | 1/15 /2/14 | 0/14 /2/15 |
| All-four calf fold | 14/15 /14/14 | 14/14 /15/15 |
| All-four thigh extension dip to push | 8/15 /9/14 | 10/14 /13/15 |
| All-four calf unfolding dip to push | 15/15 /14/14 | 14/14 /15/15 |
| Resolved dips before termination | 3–8 /3–8 | 3–8 /3–8 |
| Global200Hz upward max median, m/s | .331 /.455 | .638 /.681 |

First dip uses raw-height5mm reversal hysteresis relative to exact trigger,
without smoothing; next push=max upward velocity within250ms after that dip.
V21 next-peak median delay65msCPU/55msWarp; first-dip tilt1.72–8.58°CPU/
1.06–9.18°Warp. Actual calf folding and unfolding establish real joint motion,
not merely root-height/tilt artifact; settling/rocking is not causally isolated.
Actual first-dip thigh flexion radians inFL/FR/RL/RR order:
CPU[.319,.219,-.104,.110],Warp[.348,.255,-.036,.170]. Rear-left still typically
extends while other thighs flex. Thus deeper crouches have not become an
all-leg coordinated single push, although subsequent extension is more common.

All32 observer trials deadline; accepted14CPU/15Warp, readiness failures2/1
retained. Five force-flight/touchdown flags per backend, zero selected launch,
apex or recovery at this.55m diagnostic height. This does not contradict the
independent all-height evaluation's one small apex atWarp/.65. Source/config/
assets/evaluator/checkpoint hashes and HEAD preserved; git statuses recorded,
not asserted equal while main-session docs change. Observer and independent
evaluation counts/non-float fields match; minor numerical differences exist on
both backends, no bitwise replay claim. Raw200Hz NPZ and per-replica summaries
are linked in report. Result: verification PASS, coordinated takeoff NOT MET.

Consequences: the approved1000-update continuation has meaningful physical
ascent growth and deeper compression/extension; selected launch credit is still
rising at the fixed budget, with no demonstrated hard plateau. The policy
continues3–8 asymmetric dips rather than a decisive launch; no B1qualified
launch or safe qualified landing was discovered. This supports increased
oscillation amplitude descriptively, not guaranteed eventual convergence to a
jump. Different accepted cohorts, one height/seed and deterministic simulation
do not establish robustness or isolate the unique learning/controller cause.
All requested training is exhausted. Defaults, checkpoint sigma behavior and
reward coefficients are not promoted/changed; no further budget, commit or
archive authorized. Prior curriculum remains intact above and in earlier Exec.

### Verification result — V21 final workspace audit

Command: two study Python files `ruff format --check`/`ruff check`,
`git diff --check`, all session modified/untracked paths checked against100000
bytes, final96replica readiness/launch/landing/null-ineligible-apex invariants.
Expectation: reviewable scoped changes and truthful failed-outcome records.
Actual:PASS all checks,45paths within limit; rootplan99907bytes,secondExec85987
before this audit entry. Terminal output is evidence; no separate audit log.
No code changes after1271defaultunit/52colocated/1realWarp/build gates. Known
unrelated global Ruff baseline preserved; no staging, commit or archive.
