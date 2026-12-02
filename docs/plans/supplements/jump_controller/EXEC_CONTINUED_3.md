# Jump controller — actual execution continuation (V22 onward)

This is the actual Exec section: approved setups, commands, observations and
consequences, not a replacement for the prior curriculum. Earlier history:
[V1–V8](../../jump_controller_plan.md), [V9–V15](EXEC_CONTINUED.md),
[V16–V21](EXEC_CONTINUED_2.md). Previous files remain intact.

## Exec — 2026-12-01 — phase edit (V22 — bounded plateau continuation)

User explicitly approved Edit and the following conditional budget/rule:

1. Continue weight10 checkpoint2000 unchanged for1000 updates to3000.
2. Let P be mean logged `rewards/jump_launch_velocity` over relative updates
   601–800 of this new block, and L over801–1000. If `(L-P)/P > .05`, run exactly
   one more1000-update continuation from3000 to4000. Otherwise stop at3000.
3. Both means must use all200 finite entries. No silently dropping bad values.
   P=L=0 is plateau; P=0,L>0 is increasing (growth ratio undefined, explicit
   reason); missing/nonfinite/negative launch rates are errors, not permission.
4. No extension after4000 regardless of growth; total maximum2000new updates.

This is an operational reward-growth stopping rule, not proof of convergence,
a physical cap or coordination. A slower than5% positive trend counts as plateau
for this decision only. Physical ascent/readiness/selected-launch/apex/landing
checks are reported at each trained endpoint, not used to cherry-pick endpoints
or change the approved trigger for stage2. Unchanged launch coefficient10 makes
relative weighted/unweighted credit growth identical, but episode exposure and
duration still affect the logger averages.

Pinned initial parent:
`logs/go2jump/Dec01_13-21-34_jump-v21-continue-x10-20261201-a/model_2000.pt`,
SHA256 `76a127b585321814cfa25ee9760397bf1559e3e2128937f7516a055bcfef3001`.
Any second stage must verify the first stage's metadata/checkpoint hash, valid
2000→3000 chain and nonplateau decision; no arbitrary parent or third stage.

Unchanged settings: clipped concave2x-x², simultaneous contact_and_velocity
launch exit, valid_launch-qualified landing/payment/recovery, launch10,
delay1.1, readiness1/5 and all other rewards; original learned sigma preserved,
47actor/51critic observations/12actions, no actor base linear velocity; gains
80/2,control50Hz/physics200Hz,seed17,4096Warpworlds,65536samples/update→16
steps/world/.32s, minibatch32768/maxgrad24/gamma.99/lambda.95. Each stage adds
65,536,000control transitions. Restore and audit actor/critic/both optimizers;
align separate adaptive actor LR scalar to restored optimizer LR. Each resumed
stage initializes fresh simulator/RNG and counters, not an exact trajectory
resume. No sigma reset, default promotion, reward/controller/PPO change.

Prediction: V21 selected credit still grew3.8% in the last100window and upward
speed reached.58–.68m/s with39–44mm first dips, but3–8asymmetric oscillations/
no B1launch. Further growth may remain oscillation occupancy, not takeoff.
Report100-update curves, fixed200-window stopping calculation, final sampled
physical velocities and raw common scores, all readiness failures retained.
Use saved configs/runtime metadata, deterministic mean inference, seed17,
16replicas at.45/.55/.65 onCPU andWarp per trained endpoint. One training seed/
matched nominal replicas do not establish robust superiority; sampled50Hzmaxima
are not200Hzextrema, and remaining-height/occupancy influence normalized scores.

Freshness/resumption: known ongoing product/config session dirt and unpushed
commits preserved, product branch `bh574/final/dev/offline_RL` ahead4, sibling
config branch `course/MAE5110/BigRedGym` ahead3/14dirty entries, CORL aligned
`02c9aa6ffbbf75229b9272d677b23684efd39da3`. Resuming after verified V21, not a new
implementation start. Baseline snapshots are retained in the evidence directory.
No staging, commit, completion/archive or training beyond the approved bound.

### Verification result — V22 scoped launcher/decision tests

Scope: new `train_plateau_continuation.py` and `test_go2jump_plateau.py`; existing
`train_launch_followup.audit_continuation` accepts optional starting iteration,
default1000 so prior callers retain behavior. No generic training/task/PPO edits.
The study requires exact restored state/configs and saved weight10, validates
pinned parent and first-stage lineage, recomputes the200-window decision before
stage two, persists metadata and `plateau_decision.json`, never starts at4000.

Command: delegate scoped pytest for new plateau and existing follow-up contracts,
scoped Ruff. Expectation: equality5% stops, true greater growth permits, declines/
zero/invalid records handled explicitly, truthful prepare-only and exact resume.
Actual:106focused tests passed, touched Ruff passed; no real environment/training
or build performed by delegate. Terminal evidence. Result:PASS for scoped logic;
full gates and CPU preparation follow before training.

Baseline GPU observation also found an unrelated `.venv-learned/bin/python`
compute process using about900MiB. It was not stopped or modified. This does not
change the approved configuration; timing/throughput comparisons cannot assume
exclusive GPU ownership.

### Verification result — V22 full preflight

Commands (from product root, frozen uv/OMP_NUM_THREADS=1/MKL_NUM_THREADS=1):
scoped `ruff format --check`/`ruff check` on the three study Python files;
`python -m pytest -q`; `python -m pytest gym learning -q`;
`python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`;
CPU2 prepare-only plateau launcher pinned to parent2000; `uv build --wheel`.
Expectation: passing regression/backend gates and exact real checkpoint/config/
optimizer/sigma restoration before any new update; truthful CPU preparation.

Actual:1331default tests passed/105deselected;52colocated passed/9skipped/
1deselected;1realWarp passed; scoped style/lint and wheel build PASS. CPU artifact
`logs/go2jump/Dec01_13-55-34_jump-v22-plateau-cpucheck-20261201-a` passed all
four restored state/config/snapshot/selector/LR/budget audits, no learning,
actual2world geometry (not the intended4096world training geometry). Evidence
`/tmp/opencode/jump-exec-20261128/plateau-{ruff,unit,colocated,warp,prepare,build}.log`.
Unrelated whole-repo Ruff baseline remains untouched; skips are not backend proof.
Result:PASS, approved first1000-update block can execute.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/train_plateau_continuation.py \
  --parent-run Dec01_13-21-34_jump-v21-continue-x10-20261201-a \
  --checkpoint 2000 \
  --parent-sha256 76a127b585321814cfa25ee9760397bf1559e3e2128937f7516a055bcfef3001 \
  --run_name jump-v22-plateau3000-20261201-a
```

Training log: `/tmp/opencode/jump-exec-20261128/plateau3000-training.log`.
After completion, audit initial/final states, compute approved fixed-window rule,
evaluate checkpoint3000CPU/Warp and launch stage2 only if its rule permits.

### Verification result — V22 first stage2000→3000 and stopping decision

Actual run `logs/go2jump/Dec01_13-55-58_jump-v22-plateau3000-20261201-a`,
model3000 SHA256 `243069f71df6518fd572c6d59de3a3d91213bc34f2f019c74f8940fa5833aadd`.
Task SHA256 `408929c6833562d8c60459f4edfed5a377a9e6b6591ebce0ac54f65008fdb5a2`.
Exactly1000 new updates2001–3000/65,536,000control transitions/262,144,000physics
samples. Local `summarize_plateau.py` passed parent hash/exact initial actor,
critic and both optimizer trees, finite initial/final checkpoint tensors,
monotonic generated counters and persisted-decision equality. No sigma reset;
final mean sigma.01485995. Relative episode-average indices1–6 undefined before
first finished episode; all1000task/learner rows finite,994defined episode means;
counter denominators remain1000. These means are logger episode-normalized rates,
not raw returns or physical velocity.

| Updates | Mean weighted launch rate | Mean delay rate | Mean apex rate |
| --- | ---: | ---: | ---: |
| 2001–2100 | .64947529 | -.61723274 | .00114903 |
| 2101–2200 | .70553737 | -.65748344 | .00158630 |
| 2201–2300 | .72370624 | -.66442684 | .00138585 |
| 2301–2400 | .76018429 | -.67877961 | .00230086 |
| 2401–2500 | .76421346 | -.66941121 | .00244495 |
| 2501–2600 | .79453776 | -.67887408 | .00251326 |
| 2601–2700 | .78535892 | -.65684502 | .00313177 |
| 2701–2800 | .79000953 | -.65135834 | .00332219 |
| 2801–2900 | .80945724 | -.65174524 | .00354645 |
| 2901–3000 | .84753875 | -.66965796 | .00368637 |

Landing rate remains zero throughout. Whole-block rates:launch.76368716,
delay-.65983707,readinesscompletion1.04720820/progress.22458009. Generated totals:
progress276349.78012694,completion268414,stable physics samples85365184,
accepted255907,finished274624,readiness deadlines9714. Counters start fresh at
resume and are not lifetime sums from earlier runs. Per100-block counters and
per-action sigma arrays remain in `plateau3000-summary.json`.

Approved decision command: launcher writes `plateau_decision.json`; independent
local audit recomputes and exact-compares it. Expectation: all200 finite entries
per fixed window, strict greater-than5% permits stage2, no metric substitution.
Actual P(updates2601–2800)=.7876842287182808;
L(2801–3000)=.8284979990124702;
(L-P)/P=.051814888258714484 = **5.1814888%**. Result:PASS/nonplateau under the
approved operational rule, eligible exactly1000more updates. This is narrowly
above the threshold, not strong statistical evidence against a plateau or proof
of physical convergence. No threshold/window alteration after observing data.

### Verification result — V22 checkpoint3000 CPU/Warp

Command: frozen-uv evaluator with saved configs/runtime metadata, checkpoint3000,
seed17,16replicas at.45/.55/.65, eachCPU/Warp; local `compare_plateau.py plateau3000`.
Expectation: truthful all-failure denominators, matching checkpoint/task/config/
selectors and qualified-landing invariant; independent physical evidence.
Actual all96deadline,94accepted (Warp16/16/16,CPU16/15/15);2readiness failures
retained in deadlines. Force-defined flight/touchdown57/96 (Warp13/10/12,
CPU8/7/7), zero selected A-and-B launch, scored/eligible apex, landing/recovery;
no physical failures/unfinished horizons. Height errors null. Threshold flight
alone is not geometric clearance or target success; no200Hz classification of
these events was performed.

| Backend / height | Active sampled /16 | Mean max active upward m/s | Raw quadratic score | Raw concave score |
| --- | ---: | ---: | ---: | ---: |
| Warp/.45 |16|.845195|.03468634|.16676211|
| Warp/.55 |16|.845489|.02035411|.13275055|
| Warp/.65 |16|.838076|.01379802|.11139514|
| CPU/.45 |16|.764926|.02621967|.14086363|
| CPU/.55 |15|.775303|.01537527|.11221875|
| CPU/.65 |15|.794063|.01106346|.09649789|

Maxima50Hz not true200Hz extrema; means conditional on available active replicas,
not unconditional over16, with every failed trial retained in outcome counts.
Scores=sum raw200Hz integrals/sum actual eligible duration; duration47.91997s
perWarp case andCPU/.45,44.92497sCPU/.55/.65. All provenance/selector/accepted
readiness-history and no-unearned-landing checks passed. Upward maxima and raw
scores increase all six cases versus2000, but eligibility cohorts/exposure and
remaining-height effects differ. One seed/matched nominal trials, not robust
reliability or causally isolated superiority. No requested-height launch yet.

Evidence under `/tmp/opencode/jump-exec-20261128/`: `plateau3000-training.log`,
`plateau3000-summary.json`, `plateau3000-eval-{warp,cpu}.{json,log}`,
`plateau3000-evaluation-summary.json`; run-local `plateau_decision.json`.
Result:verification PASS, desired valid launch NOT MET. Approved conditional
second stage will execute unchanged from this exact model3000 to4000; no third stage.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/train_plateau_continuation.py \
  --parent-run Dec01_13-55-58_jump-v22-plateau3000-20261201-a \
  --checkpoint 3000 \
  --parent-sha256 243069f71df6518fd572c6d59de3a3d91213bc34f2f019c74f8940fa5833aadd \
  --run_name jump-v22-plateau4000-20261201-a
```

### Verification result — V22 second stage3000→4000

Command: the approved conditional continuation above, tee
`/tmp/opencode/jump-exec-20261128/plateau4000-training.log`; local
`summarize_plateau.py <actual-run>` audits artifacts and exact decision agreement.
Expectation: correct first-stage lineage and recomputed eligibility before
learning; preserve all four restored state trees/settings/sigma; exactly1000
additional updates, finite final checkpoint, no extension beyond4000.

Actual run `logs/go2jump/Dec01_14-21-46_jump-v22-plateau4000-20261201-a`,
model4000 SHA256 `f00563ceed6e2728d4b8d80948de109c18c0dae8f56c1d55d634db4246a4659c`.
Same task SHA256 as stage1. Initial four state trees exactly match the unchanged
model3000 parent; parent SHA/config/snapshot/metadata lineage checks PASS. Final
checkpoint tensors finite, sigma remains learned (final mean.01408648), no reset.
Exactly1000records/updates3001–4000,65,536,000newcontrol/262,144,000physics samples.
All1000task/learner records finite; relative1–6 episode averages undefined until
first finished episode,994defined episode-rate rows. Counters use all1000updates.
Both-stage total2000newupdates/131,072,000control transitions exhausts approval.

| Updates | Mean weighted launch rate | Mean delay rate | Mean apex rate |
| --- | ---: | ---: | ---: |
|3001–3100|.82462326|-.64103992|.00396040|
|3101–3200|.86626685|-.65608412|.00370025|
|3201–3300|.86066884|-.63660152|.00426369|
|3301–3400|.87543423|-.64014663|.00560101|
|3401–3500|.89833853|-.64661964|.00578820|
|3501–3600|.90197434|-.63911670|.00859189|
|3601–3700|.90299132|-.63542459|.00801459|
|3701–3800|.95088674|-.65609072|.01160704|
|3801–3900|1.00503437|-.68057246|.01408253|
|3901–4000|1.01852228|-.68395196|.01611189|

Landing rate zero in every recorded window. Whole-block launch.91099229,
delay-.65162836,apex.00819757,readinesscompletion1.05855234/progress.22889150.
Generated totals:progress279843.37950982,completion270702,stable physics samples
79455916,accepted251755,finished277945,readiness deadlines10823. Counters restart
at this resume; not totals since fresh initialization. Full100-update counters/
per-action sigma arrays remain in `plateau4000-summary.json`. Means are logged
episode-normalized reward rates, not raw returns, event counts or physical speed.

Approved plateau calculation: P(updates3601–3800)=.9269390311837197;
L(3801–4000)=1.011778326332569;growth=.0915262949284894 = **9.1526295%**.
This is again nonplateau under the fixed5% rule. Persisted decision explicitly
has `eligible_extra_updates=0,budget_exhausted=true`; the boolean `continue=true`
describes the metric rule, NOT further authorization. No third stage launched.
Independent recomputation and exact JSON equality PASS.

### Verification result — V22 checkpoint4000 CPU/Warp and consequences

Command: frozen-uv evaluator with saved configs/runtime metadata, model4000,
seed17,16replicas each at.45/.55/.65 onCPU/Warp; local `compare_plateau.py plateau4000`.
Expectation: match checkpoint/task/reward config/selectors, retain all failures,
enforce no unqualified landing and distinguish upward motion from goal success.

Actual all96ready/accepted and all96deadline; no physical/readiness failure or
unfinished horizon. All96 crossed the force-threshold flight/touchdown detector;
28scored eligible apices (Warp2/3/5,CPU8/5/5), **zero selected A-and-B launches,
qualified landing or recovery**. Scored apex heights.30707–.37203m, below all
requested goals; these are first eligible scored apices, not a claim about every
trajectory's global maximum height. Detachment/apex flags do not establish B1,
geometric clearance or safe height-conditioned jumping. Full200Hz classification
or crouch-coordination inspection was not added for these endpoints.

| Backend / height | Active sampled /16 | Mean max active upward m/s | Raw quadratic score | Raw concave score | Eligible apex /16 | Eligible-only mean absolute height error m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
|Warp/.45|16|1.041442|.05159250|.19335370|2|.088338|
|Warp/.55|16|1.059366|.03002246|.15634419|3|.188583|
|Warp/.65|16|1.071704|.02106551|.13523410|5|.290769|
|CPU/.45|16|.973783|.04209812|.17409393|8|.107996|
|CPU/.55|16|.959743|.02384826|.13722431|5|.198856|
|CPU/.65|16|.945414|.01608373|.11575939|5|.297958|

All16per case have active samples; every outcome retained.50Hz maxima are not
true200Hz extrema. Raw scores=sum unweighted200Hz integral/sum eligible duration
(47.91996765s each case), not mean of ratios or weighted logger rates. Height
errors condition on rare eligible apices; not all-replica success/error estimates.
Remaining height/occupancy and changed readiness cohorts affect cross-endpoint
comparisons. One training seed, matched nominal probes, no statistical confidence
or robust superiority claim. Unrelated GPU activity makes timing nonexclusive.

Consequences: approved metric plateau was not reached at either endpoint:5.18%
at3000 then9.15%at4000. Sampled ascent improves physically2000(.58–.68)→3000
(.76–.85)→4000(.95–1.07m/s), with raw common scores also increasing all six cases.
This is more than a mere coefficient increase (all settings fixed), yet no
selected valid takeoff/goal height/safe landing emerged. More force events/apex
credit can still reflect stronger repeated motion, not a single coordinated push;
V21's asymmetric repeated-bobbing diagnosis is not automatically extrapolated as
a newly measured V22 trajectory result. No demonstrated plateau is not evidence
that indefinite training will converge or that physical limits are irrelevant.

Evidence under `/tmp/opencode/jump-exec-20261128/`: `plateau4000-training.log`,
`plateau4000-summary.json`, `plateau4000-eval-{warp,cpu}.{json,log}`,
`plateau4000-evaluation-summary.json`, plus run-local `plateau_decision.json`.
Result:verification PASS, requested valid jump NOT MET. Approved maximum budget
exhausted; no additional training, changed defaults, staging, commit or archive.
Await user direction in the selected next phase.

### Verification result — V22 final workspace audit

Commands: scoped three-file Ruff format/check; `git diff --check`; terminal JSON
audit of both endpoints/checkpoint/task/actual reward config and all192replicas'
accepted-readiness history, null ineligible-apex fields and qualified-landing
payment/recovery invariant; session changed/untracked file-size guard.
Expectation: unchanged tested code, coherent evidence and no oversized docs.
Actual:all PASS;48session paths≤100000bytes, root plan99904bytes, third Exec18318
bytes before this entry. Terminal evidence, no separate log. No code changes
after1331default/52colocated/1realWarp/build gates. Known unrelated global Ruff
baseline preserved; no staging, commit or archival action. Result:PASS.

## Exec — 2026-12-01 — phase edit (V23 — further bounded plateau checks)

User requested continuation with a plateau check every1000 updates and approved
the explicit maximum3000 additional updates: checkpoint4000→5000, then conditionally
6000 and7000. This is new authorization after V22 exhausted its separate budget.
Earlier curriculum/setup/results remain above and in linked prior continuations.

Pinned initial parent:
`logs/go2jump/Dec01_14-21-46_jump-v22-plateau4000-20261201-a/model_4000.pt`,
SHA256 `f00563ceed6e2728d4b8d80948de109c18c0dae8f56c1d55d634db4246a4659c`.
Each stage independently restores the preceding endpoint actor, critic and both
optimizer trees exactly; preserves learned per-action sigma and aligns PPO's
separate adaptive LR scalar to restored actor optimizer LR. Simulation/RNG is
fresh seed17, not exact trajectory resumption. No reward/default/observation,
actuator, controller or PPO changes: concave clipped2q−q²; simultaneous
contact_and_velocity exit; valid_launch landing/recovery; launch10, delay1.1,
readiness progress1/completion5;4096Warp worlds,50Hz control/200Hz physics,
65536transitions/update=16steps/world(.32s), minibatch32768/maxgrad24,
gamma.99/lambda.95. Each stage adds65,536,000control transitions.

**Fixed stopping rule:** compare the completed stage's final200 logged
`rewards/jump_launch_velocity` values against the preceding200. Growth≤5%
(including equality/decline/both zero) stops; >5% permits the next1000 only while
the new maximum7000 has not been reached. Zero baseline/positive last mean is
explicit non-plateau with null percentage; missing/nonfinite/negative values fail,
not permission to continue. Stage eligibility is recomputed from actual vitals,
not a cached assertion. At7000 budget is exhausted regardless of reward slope.
Do not reinterpret this operational rule as proof of physical convergence.

V22 context: growth9.15% at4000 with sampled upward maxima.95–1.07m/s, yet no
valid launch/qualified landing in96endpoint probes. Hypothesis: more optimization
may strengthen ascent further; it can instead reinforce repeated motion or
plateau without coordinated takeoff. Assess fixed100-update curves and the rule,
plus every completed endpoint's deterministic saved-config CPU/Warp16replicas at
.45/.55/.65m, all readiness/failure denominators retained. Report raw common
physics-integrated scores, available50Hz upward maxima, valid launch/apex/landing
and eligibility-only height error; do not infer physical improvement from scaled
reward alone. One seed/nominal cohorts,50Hz extrema and remaining-height/occupancy
limitations remain. No new crouch-coordination claim without200Hz inspection.

Git baseline snapshots:
`/tmp/opencode/jump-exec-20261128/extension-baseline-{product,config}.log`.
Same product ahead4/config ahead3, ongoing session/unrelated dirt and aligned CORL
preserved. GPU already active3925MiB/75%; unrelated work is not stopped, timings
cannot assume exclusiveGPU. No staging, commit, completion/archive, default
promotion or automatic extension beyond approved maximum3000 new updates.

### Verification result — V23 scoped contract tests

Implementation: new `train_plateau_extension.py` and
`test_go2jump_plateau_extension.py`, leaving V22 launcher/authorization unchanged.
Reuse the exact V22 plateau function and checkpoint/config/restoration helpers;
new study_kind `plateau_extension_x10` with evaluator-compatible `concave_launch`.
Validate every ancestor's actual source/config/checkpoint/metadata, recompute
applicable prior-stage vitals decisions, require unchanged weight10 and selectors,
and cap starts at4000/5000/6000. At7000 zero eligibility regardless of slope.

Command: delegate scoped extension/V22/follow-up pytest and touched Ruff format/
check. Expectation: truthful CPU prepare geometry, immutable parent/configs,
correct checkpoint/lineage, recomputed stopping rules and hard budget cap.
Actual:169focused tests passed; scoped Ruff checks PASS. No real simulator,
training or build executed by delegate. Evidence terminal result. Result:PASS for
contracts; real CPU startup and full/backend gates follow before training.

### Verification result — V23 full preflight

Commands from product root with frozen uv/OMP_NUM_THREADS=1/MKL_NUM_THREADS=1:
two-file `ruff format --check`/`ruff check`; `python -m pytest -q`;
`python -m pytest gym learning -q`;
`python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`;
extension launcher CPU2 prepare-only pinned4000; `uv build --wheel`.
Expectation: full regression/backend gates and exact real restoration/config/
snapshot/lineage/selector/additional-budget audit before training.
Actual:1394default tests passed/105deselected;52colocated passed/9skipped/
1deselected;1realWarp passed; scoped style/lint and wheel build PASS. Real CPU
artifact `logs/go2jump/Dec01_15-43-23_jump-v23-extension-cpucheck-20261201-a`
passed audit; no learning, actual2world prepare geometry. Logs
`/tmp/opencode/jump-exec-20261128/extension-{ruff,unit,colocated,warp,prepare,build}.log`.
Unrelated global Ruff baseline preserved; skips not proof. Result:PASS.

Approved first stage command:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/train_plateau_extension.py \
  --parent-run Dec01_14-21-46_jump-v22-plateau4000-20261201-a \
  --checkpoint 4000 \
  --parent-sha256 f00563ceed6e2728d4b8d80948de109c18c0dae8f56c1d55d634db4246a4659c \
  --run_name jump-v23-extension5000-20261201-a
```

Log `/tmp/opencode/jump-exec-20261128/extension5000-training.log`. Audit and
evaluate fixed5000 before another stage; continue only under the approved rule.

### Verification result — V23 completed4000→5000 and stopping decision

Command: approved first-stage launcher above, completed exactly1000 updates
4001–5000 (65,536,000control transitions/262,144,000physics samples). Run:
`logs/go2jump/Dec01_15-43-46_jump-v23-extension5000-20261201-a/model_5000.pt`,
SHA256 `6629f59b1f07ecdc374c909d3e832447db1048d97ae076115e9b866830ac80cc`.
Saved task SHA256 `408929c6833562d8c60459f4edfed5a377a9e6b6591ebce0ac54f65008fdb5a2`.
Parent4000 remains pinned/unchanged. Exact initial actor/critic/both optimizer
trees, preserved sigma, actual configs/selectors/geometry and finite checkpoint
tensors audited by local `summarize_plateau.py`; four restoration flags true.
Adaptive LR scalar .001 aligned to restored actor2e-5; criticLR .001.

Relative episode-average records1–6 are undefined before first episode finishes;
all1000task/learner records finite,994defined episode-average rows. Means exclude
only those empty-history rows; counters/transition denominator retain all1000.
These are episode-normalized logged rates, not raw returns or physical velocities.

| Actual updates | Mean launch rate | Mean delay rate | Mean apex rate | Mean readiness completion |
|---|---:|---:|---:|---:|
|4001–4100|.9898217811|−.6661902933|.0171445632|1.0567326351|
|4101–4200|1.0682042938|−.7072273797|.0192647591|1.1223422825|
|4201–4300|1.0897745013|−.7212064326|.0203695376|1.1373176730|
|4301–4400|1.0843013334|−.7190758795|.0235821148|1.1310079122|
|4401–4500|1.0830042177|−.7070978689|.0225878989|1.1183904529|
|4501–4600|1.1056647336|−.7165240401|.0266855258|1.1287268138|
|4601–4700|1.1248717320|−.7266322106|.0285353291|1.1385101211|
|4701–4800|1.1264915133|−.7315767056|.0316843361|1.1410955489|
|4801–4900|1.1390305042|−.7356104916|.0342830608|1.1464011478|
|4901–5000|1.1457774198|−.7400919789|.0379113064|1.1506908238|

Landing rate zero in every record; apex rates are not event counts or proof of
valid launch. Final generated counters restart at resume: progress292324.9151063,
readiness completions288232, stable pretrigger physics samples75133168, accepted
triggers276766, finished episodes289611, readiness deadlines4949. Final mean
learned sigma.0142830722; per-action values and100-window counter deltas in JSON.

**Predeclared decision:** previous200 mean(4601–4800)=1.1256816226243973;
last200(4801–5000)=1.1424039620161057; growth=.01485530105103982
(1.4855301%). This is≤5%: `plateau=true`, `continue=false`,
`eligible_extra_updates=0`, `budget_exhausted=false`. Stop at5000 despite unused
conditional budget. No6000/7000 block is authorized under the rule; no threshold
or window changed after viewing results. This is an operational reward plateau,
not proof of a hard physical limit or perfectly flat future learning.

Evidence: `/tmp/opencode/jump-exec-20261128/extension5000-training.log`,
`extension5000-summary.json`, and run-local `plateau_decision.json`.
Result:training/restoration/decision verification PASS; physical outcome follows.

Endpoint check command (both devices, same saved runtime metadata and config):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run Dec01_15-43-46_jump-v23-extension5000-20261201-a \
  --checkpoint 5000 --original_cfg --device <cuda:0|cpu> --seed 17 --replicas 16 \
  --output /tmp/opencode/jump-exec-20261128/extension5000-eval-<warp|cpu>.json
```

### Verification result — V23 fixed5000 physical endpoint and consequences

Command: both CPU/Warp endpoint commands above, followed by local
`compare_plateau.py extension5000`. Expectation: retain all16 outcomes per case,
restore saved settings, test whether stronger motion reaches a valid launch and
requested apex/qualified landing; never infer these from logged reward alone.
Actual checkpoint/task SHAs match training and actual weights/selectors match
the unchanged contract. All96replicas ready/accepted and all96deadline, with no
physical/readiness failure or unfinished horizon. All96confirmed force-threshold
flight/touchdown,45eligible first-apex detections (Warp5/10/7, CPU9/4/10), but
**zero selected A∧B1 launch, qualified landing or recovery**. First scored apex
heights.319697–.376763m, all below requested goals. They are not global trajectory
height maxima; force-defined flight is not geometric-clearance validation.

| Backend | Goal m | Mean per-world active upward max m/s (50Hz) | Raw quadratic score (200Hz) | Raw concave score (200Hz) | Eligible-only mean absolute height error m |
|---|---:|---:|---:|---:|---:|
|Warp|.45|1.0980659313|.0599025170|.2091880664|.0835645497|
|Warp|.55|1.1114786416|.0350719289|.1685186486|.1870896846|
|Warp|.65|1.1204022020|.0248971535|.1464638822|.2931673765|
|CPU|.45|1.0311662629|.0460711313|.1814149475|.0954406116|
|CPU|.55|1.0463708639|.0277354728|.1481096270|.1876118883|
|CPU|.65|1.0047595911|.0184616754|.1244256444|.2975478381|

All16 per case had active velocity samples; eligible launch duration47.91996765s
per case. Scores are sum of unweighted physics integrals divided by sum of
eligible duration, not averages of per-replica ratios or scaled logger rates.
Selected means/available maxima improved all6 cases versus4000 (.95–1.07→
1.00–1.12m/s), despite the operational reward-growth criterion now stopping.
One training seed, matched nominal replicas,50Hz rather than true200Hz maxima,
remaining-height/occupancy/eligibility caveats still apply.45apices are not45
requested-height successes. No fresh200Hz crouch/coordination inspection was
performed in V23, so stronger motion alone does not establish coordinated push.

Evidence: `/tmp/opencode/jump-exec-20261128/extension5000-eval-{warp,cpu}.{json,log}`,
`extension5000-evaluation-summary.json`, artifact summary/training log above.
Local audit confirms exact four initial state trees/unchanged parent and finite
initial/final checkpoint tensors, accepted-readiness history, null ineligible
height fields and no landing/recovery/payment without selected launch.
Result:verification PASS; requested valid jump NOT MET.

**Consequence:** consumed only1000 of conditionally approved3000 extra updates.
The fixed1.4855% decision stops at5000; no6000/7000 runs were launched. This is
a predeclared logged-reward plateau, not a physical ceiling/convergence theorem.
Physical ascent still increased but did not reach launch qualification or safe
height-conditioned jumping. All product defaults/weights/observations remain
unchanged; no further training, staging, commit or completion/archive authorized.
Await user direction/next phase after reporting.

### Verification result — V23 final workspace audit

Commands: two-file scoped Ruff format/check; `git diff --check`; terminal
JSON audit of96endpoint checkpoint/task/reward config, accepted-readiness history,
null ineligible height and qualified landing/payment/recovery rules; session
changed/untracked file-size guard. Expectation: coherent stopped experiment and
no oversized docs. Actual:all PASS,50session paths≤100000bytes; root99907bytes,
third Exec31448bytes before this entry. No code changes after1394defaultunit/
52colocated/1realWarp/build gates. Known unrelated global Ruff baseline remains;
no staging, commit or archive. Evidence terminal, no separate log. Result:PASS.

### Progress checkpoint — user-authorized commit — 2026-12-01

User requested committing current progress after checkpoint5000 playback and a
temporary five-second triggered MP4. Commit scope is this session's BigRedGym
implementation, regression tests, study helpers and execution documentation.
The plan remains active: no completion/archive or default promotion is implied.
Separate .opencode dirt and all simulator logs/checkpoints/temporary video and
bytecode remain excluded. Prior statements withholding commit authorization
describe their historical execution points; this request authorizes this commit.

## Exec — 2026-12-01 — phase edit (V24 — best-attained launch progress)

User requested a different symbol from S, plan Extra update and a real test;
explicit budget answer was **paired1000+1000**, not the proposed300+300.
[Extra 3](EXTRA_LAUNCH_PROGRESS.md) records approved C(q)=2q−q² math before
implementation. Runtime accounting alone changes: integrated velocity rate
versus discrete increments of C(best q); history resets per-world only. Keep
delay, simultaneous A∧B1 launch exit and qualified landing/recovery unchanged.
Weight10 in both is not scale-equivalent (progress total bound10/event).

Both independent forks from V23 checkpoint5000:
`Dec01_15-43-46_jump-v23-extension5000-20261201-a/model_5000.pt`, SHA
`6629f59b1f07ecdc374c909d3e832447db1048d97ae076115e9b866830ac80cc`.
Restore/audit actor, critic and both optimizers, preserve sigma, align adaptive
LR scalar; fresh simulator/RNG with seed17, not exact trajectory continuation.
Concave/contact_and_velocity/valid_launch; launch10/delay1.1/readiness1/5;
4096Warp×16steps(.32s),65536samples/update,batch32768,maxgrad24,gamma.99/lam.95,
50Hz control/200Hz physics, unchanged gains80/2 and observations. Each1000new
updates5001–6000,65,536,000new transitions; final6000 fixed, no conditional
extension. Compare unweighted physical metrics and repeated-pulse behavior,
not unlike selected-reward scales. Prediction: repeated pulses cease paying;
better physical launch is a hypothesis, not guaranteed by anti-farming math.

Baseline: product branch `bh574/final/dev/jump`, clean, no unpushed commits,
CORL aligned. Separate .opencode ahead3 with14known pre-existing dirty entries
preserved, not part of this study/commit. Prior progress commit88f99a8/user
branch changes are retained. This is a fresh implementation step, not a resumed
training run. No new commit/archive/default promotion authorized.

Session verification: analytic/core/runtime/state-isolation tests; full default
and colocated suites, real Warp, scoped style/wheel, CPU prepare-only; then paired
training, artifact/resume audits, fixed6000CPU/Warp16replicas×.45/.55/.65 with
all failure denominators, and200Hz.55m coordination/repeated-dip replay. Actual
commands/results/consequences will be appended here, preserving prior curriculum.

### Verification result — V24 core accounting and integrated compatibility

Core delegate scoped tests:335passed, assigned-file format/Ruff PASS. New
runtime `set_launch_reward_accounting("integrated"|"best_progress")` defaults to
integrated, rejects active changes and preserves historical best until masked
reset. Selected progress increments carry no physics-dt factor; raw diagnostic
integrals and delay retain their original dt. Existing threshold-crossing sample
exclusion/order is unchanged, so this is not a launch-completion modification.
Expectation:anti-farming arithmetic/reset/dt contracts and no legacy reward
regression; these tests do not establish learned launch improvement.

Main command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python
/tmp/opencode/jump-exec-20261128/verify_quadratic_equivalence.py`.
Actual:8192mixed-mask samples each on CPU/CUDA,dt.005/.02, archived quadratic
velocity/delay integrals equal current default integrated outputs **bitwise**.
Temporary harness explicitly initializes new accounting/history fields. Log:
`/tmp/opencode/jump-exec-20261128/progress-integrated-equivalence.log`.
Local artifact-analysis scripts compile; `git diff --check` PASS. Result:PASS;
full study wiring/preparation/build/backend gates precede actual training.

### Verification result — V24 study wiring

Study delegate scoped pytest:369passed; assigned-file Ruff PASS, real pinned
parent SHA/config validation PASS. New `train_launch_progress.py` runs exactly
one branch per invocation, validates checkpoint5000 and saved active settings,
audits four restored state trees before selecting accounting, preserves parent
snapshot/metadata bytes, and records actual prepare/training geometry. Both
branches copy the same saved configs; only runtime reward accounting differs.
Evaluator restores explicit accounting before reset, rejects inconsistent V24
study metadata, and explicitly infers integrated accounting for older artifacts.
No delegate simulation/training/build/commit. Expectation:correct controlled
fork/artifact routing, not physical improvement; actual:PASS. Scoped evidence
reported in delegate terminal output; full real-environment gate follows.

### Verification result — V24 full gate and real checkpoint preparation

Commands from product root, `uv run --frozen`, OMP/MKL threads1:
`python -m pytest -q`; `python -m pytest gym learning -q`;
`python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`;
six touched-file `ruff format --check`/`ruff check`; `uv build --wheel`.
Expectation:portable/core/regression suites, real Warp startup and distributable
package pass before spending the approved training budget.
Actual:**1530default passed,105deselected;52colocated passed,9skipped/1deselected;
1real Warp passed; scoped format/Ruff and wheel build PASS**. Skips are not
backend proof; unrelated whole-repo Ruff baseline remains outside scope.

Real command: `python docs/plans/supplements/jump_controller/train_launch_progress.py
--branch progress --device cpu --num_envs 2 --prepare-only
--run_name jump-v24-progress-cpucheck-20261201-a` with frozen uv/OMP/MKL1.
Actual artifact `logs/go2jump/Dec01_20-23-36_jump-v24-progress-cpucheck-20261201-a`:
exact four-state restore, active configs, copied snapshot, selectors/accounting,
LR and1000additional budget audit PASS; no learning. Actual prepare geometry is
2worlds, not the4096-world GPU study. Evidence logs:
`/tmp/opencode/jump-exec-20261128/progress-{ruff,unit,colocated,warp,prepare,build}.log`.
Result:PASS.

Authorized execution, each branch independently from pinned5000 (not chained):
```bash
for branch in integrated progress; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
    docs/plans/supplements/jump_controller/train_launch_progress.py \
    --branch "$branch" --run_name "jump-v24-${branch}-20261201-a"
done
```
Tee logs `progress-<branch>-training.log` under the evidence directory. Exactly
1000new updates per arm to6000; no automatic plateau extension or commit.

### Verification result — V24 completed training and artifact audits

Both authorized1000-update forks completed, updates5001–6000 each; per arm
65,536,000control transitions/262,144,000physics samples. Commands above, logs
`/tmp/opencode/jump-exec-20261128/progress-{integrated,progress}-training.log`.
No additional continuation is authorized. Actual run/checkpoint6000 identities:

| Accounting | Run under logs/go2jump | model_6000.pt SHA256 |
|---|---|---|
| integrated | Dec01_20-23-57_jump-v24-integrated-20261201-a | e8dcbd6a720599c5fc16e102893d331c99b6f5c6b5336563a6b5b0005c64e44a |
| best_progress | Dec01_20-39-42_jump-v24-progress-20261201-a | 0be8a1cdce2c70ca49d74258e76caaaae563001665089e4b25a037eb44762e0e |

Both saved task SHA256:
`2655169575d10c4238356bf33a55e2d85e8e9d55828c6f770288f1244d3904df`.
Read-only audit command: frozen-uv Python
`/tmp/opencode/jump-exec-20261128/summarize_progress.py <actual-run>`.
Expectation:1000records, correct accounting/configs, identical initial actor,
critic and both optimizer trees against pinned5000; parent hash unchanged,
initial/final tensors finite, no sigma intervention, monotonic direct counters.
Actual:PASS both. Relative log indices1–6 contain undefined episode averages
before first finished episode; all1000task/learner records finite,994defined
episode-average rows. Reward means use available episode rows; counters retain
all1000update denominators. These logged rates are not velocities/raw returns.

| Whole new budget | Integrated | Best progress |
|---|---:|---:|
| Generated readiness progress units | 292674.9315 | 313272.5164 |
| Readiness completions | 288434 | 312647 |
| Stable pending physics samples | 72155361 | 63524948 |
| Accepted triggers | 279414 | 311062 |
| Finished episodes | 289858 | 309556 |
| Readiness deadlines | 5014 | 538 |
| Mean ready-progress rate | .23452717 | .24334618 |
| Mean ready-completion rate | 1.13034397 | 1.20461609 |
| Mean selected velocity reward rate | 1.17862879 | 1.89877027 |
| Mean delay rate | -.72173743 | -.78770018 |
| Mean apex rate | .05078519 | .05623803 |
| Mean qualified-landing rate | 0 | 0 |
| Final mean sigma | .0140871881 | .0137909157 |

| Actual update window | Integrated selected velocity rate | Best-progress selected velocity rate |
|---|---:|---:|
| 5001–5100 | 1.08337398 | 1.61236407 |
| 5101–5200 | 1.16879818 | 1.78307685 |
| 5201–5300 | 1.18499132 | 1.82231849 |
| 5301–5400 | 1.18892494 | 1.86355583 |
| 5401–5500 | 1.17314596 | 1.91019684 |
| 5501–5600 | 1.19503429 | 1.93549672 |
| 5601–5700 | 1.20418829 | 1.97266401 |
| 5701–5800 | 1.20130239 | 1.99561265 |
| 5801–5900 | 1.19143452 | 2.02427311 |
| 5901–6000 | 1.18937871 | 2.05095976 |

Do not treat the higher treatment rate as a same-scale reward improvement:
discrete bounded payments replace per-second occupancy, changing magnitude and
timing. More readiness/trigger exposure is observed, not isolated causally.
Summary JSONs `progress-{integrated,progress}-summary.json` retain all100-update
counter/rate blocks, per-action sigma, actual configs/geometry and audit flags.

### Verification result — V24 fixed6000 CPU/Warp evaluation

Command per actual run/backend, frozen uv/OMP/MKL1:
```bash
python docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run <actual-run-name> --checkpoint 6000 --original_cfg \
  --device <cuda:0|cpu> --seed 17 --replicas 16 \
  --output /tmp/opencode/jump-exec-20261128/progress-<branch>-eval-<backend>.json
```
Expectation:strict accounting/selectors/config/checkpoint provenance and bounded
treatment payment, then assess physical launch rather than reward scale.
Read-only `compare_progress.py` validated all192replicas and produced
`progress-evaluation-summary.json`; checkpoint/task hashes match training.
Both use identical score/gate/physics definitions for raw diagnostics.

Each row has16replicas per height, heights ordered .45/.55/.65:

| Policy/backend | Accepted | Force-flight/touchdown | Eligible first apex | Physical failure | Deadline |
|---|---|---|---|---|---|
| integrated/Warp | 16/14/14 | 16/14/14 | 8/8/4 | 0/0/0 | 16/16/16 |
| integrated/CPU | 16/16/15 | 16/16/15 | 2/2/8 | 0/0/0 | 16/16/16 |
| progress/Warp | 16/16/16 | 16/16/16 | 6/9/7 | 0/1/1 | 16/15/15 |
| progress/CPU | 16/16/16 | 16/16/16 | 6/6/6 | 0/0/0 | 16/16/16 |

Integrated91/96accepted,5readiness failures included in deadlines; treatment
96/96accepted but2physical failures. **Both0/96 selected A∧B1 launch,
qualified landing or recovered success**; no unfinished horizon. Force flags
are threshold-defined, not proof of requested-height clearance. Apex errors
are eligible-only, null otherwise; an apex need not imply valid launch.

Mean available per-world maximum active upward velocity at50Hz, and common raw
quadratic200Hz integral divided by summed actual eligible duration:

| Backend/goal | Integrated max vz m/s | Progress max vz m/s | Integrated quadratic score | Progress quadratic score |
|---|---:|---:|---:|---:|
| Warp/.45 | 1.187336 | 1.321643 | .07330580 | .08250003 |
| Warp/.55 | 1.182349 | 1.303225 | .04239594 | .04606735 |
| Warp/.65 | 1.181732 | 1.311360 | .02958039 | .03119523 |
| CPU/.45 | 1.136634 | 1.284292 | .06154151 | .06839880 |
| CPU/.55 | 1.132800 | 1.287246 | .03454362 | .03640468 |
| CPU/.65 | 1.118991 | 1.272054 | .02480051 | .02589502 |

Active-sampled denominators equal accepted counts above, not unconditionally16
when readiness failed. Failure denominators remain16. Actual durations and
common concave scores are preserved in the comparison JSON; remaining height,
occupancy, early physical termination and readiness cohorts affect scores.
Maxima are50Hz samples, not200Hz extrema. Common quadratic score and sampled
upward maxima improve all6cases; mean concave occupancy is mixed, not a
contradiction for a peak-progress objective. One training seed/matched nominal
replicas do not establish statistical superiority or reliable jumping.

All per-replica treatment selected velocity payments satisfy0≤credit≤10
(largest9.9439831). Delay and landing qualification remain active; no unearned
landing/recovery payment. Result:artifact/accounting checks PASS; valid-launch
goal NOT MET. Physical ascent improved descriptively, with a safety tradeoff.
The separately approved200Hz.55m coordination/dip replay completed below;
snapshot ascent gains alone do not establish disappearance of repeated bobbing.

### Verification result — V24 physics-step coordination and payment replay

Command: from product root, frozen uv Python
`/tmp/opencode/jump-exec-20261128/crouchness-v24/observer.py --load_run <run> --checkpoint 6000 --original_cfg --device cpu|cuda:0 --seed 17 --replicas 16 --heights 0.55 --seconds 7 --output <artifact.json>`.
Both fixed6000 run names/checkpoint hashes are recorded above; four exact
commands and analyzer/payment/finalizer invocations are preserved in the report.
Temporary observer calls original trigger/physics/accumulator functions once,
then copies tensors without control or RNG writes. No source edits/training.

Expectation: best-progress pays zero when historical ratio best does not improve;
test separately whether stronger physical ascent becomes a coordinated single
push rather than repeated oscillations. Preserve16-replica outcome denominators,
accepted-only motion denominators, source/config/checkpoint hashes and failures.

Actual: real CPU then Warp simulations and200Hz raw traces completed. Readiness
acceptance integrated/progress: CPU16/16 vs16/16; Warp14/16 vs16/16. Every accepted
trajectory has repeated dips; all cases have zero selected valid launch or final
success. Best-progress Warp has one physical failure at.55m (replica9), already
consistent with the independent final-height evaluation. Source/config/assets/
checkpoint and historical evidence hashes preserved; whole git status was not
asserted invariant while main edited docs. No bitwise observer equivalence claim.

Accepted-only medians below (CPU denominators16/16; Warp14/16) are descriptive,
not independent-seed estimates or identical policy-dependent trigger baselines:

| Metric | Integrated CPU | Progress CPU | Integrated Warp | Progress Warp |
|---|---:|---:|---:|---:|
| First dip depth mm | 57.25 | 57.05 | 76.40 | 57.04 |
| First dip time ms | 220 | 255 | 320 | 237.5 |
| Following250ms peak upward m/s | .985 | 1.052 | 1.117 | 1.074 |
| Resolved dips, median(range) | 7(5–8) | 6(5–8) | 6.5(5–7) | 6(5–8) |
| All4 thigh+calf flex at first dip | 7/16 | 6/16 | 9/14 | 5/16 |
| All4 thigh extension dip→push | 6/16 | 11/16 | 10/14 | 13/16 |
| Global200Hz upward peak m/s | 1.148 | 1.307 | 1.205 | 1.334 |
| Maximum episode tilt degrees | 12.96 | 16.87 | 13.66 | 17.39 |

All accepted worlds fold/unfold calves; rear-left thigh still often opposes
symmetric crouching. Global maxima usually occur well after the first push and
must not be called initial takeoff velocities. Unconditional accepted-cohort
first-push medians improve on CPU but decline on Warp; matched-accepted ID
contrasts are positive on both backends (median differences.133/.108m/s),
demonstrating cohort/aggregation sensitivity rather than a robust first-push
claim. Dip definition is unsmoothed base-height5mm reversal hysteresis; first
push is maximum upward velocity within250ms after first dip. Flexion means
positive thigh and negative calf angle changes relative to exact trigger state,
not COM reconstruction or a magnitude-qualified coordination guarantee.

Payment observation:3361CPU/3429Warp progress samples have positive common
integrated opportunity but no new historical best; selected raw credit on all
such samples is **exactly0**. Integrated control pays6.99071/6.87321 raw units
on its own3522/3120 corresponding no-record samples. Later non-record dip
windows also earn zero treatment credit (61CPU/55Warp windows), while later
record-setting pulses can still earn progress. Per-sample reconstructed selected
increments match within1.5e-8; raw sums match evaluator returns within2e-5.
The best is a height-dependent velocity RATIO, not velocity alone: a smaller
absolute velocity may set a new ratio record as remaining required rise changes.

Log/evidence: `/tmp/opencode/jump-exec-20261128/crouchness-v24/REPORT.md`,
four evaluator JSON/logs, `*-h0.55.npz`, `*-summary.json`, `*-payment.json`,
`quantitative.json`, `validation.json`, provenance snapshots and artifact hashes.
Report contains exact commands and all16 per-world records. One seed/height,
correlated nominal replicas and instrumentation synchronization limit inference;
200Hz is finite sampling, not continuous extrema. No GUI/hardware claim.
Result: payment mechanism and artifact invariants **PASS**; single coordinated
push/valid-launch behavioral goal **NOT MET**.

### V24 consequences and budget closeout

The proposed best-progress accounting removes demonstrated payment on repeated
non-record pulses, and the fixed6000 policy has higher common quadratic score
and upward maxima in all six final height/backend cases. It does **not** stop
bobbing:5–8 dips persist, initial coordinated flexion is not improved consistently,
and tilt/safety worsen in some trials. Both policies still have0/96 selected
valid launches and qualified landings. This is useful partial ascent progress,
not reliable height-conditioned jumping or a clean causal proof that anti-farming
alone improved learning. Equal coefficient10 does not equalize rate versus
bounded-payment magnitude/timing; exposure, baselines and remaining rise vary.

Approved paired1000+1000 budget is exhausted at6000; no extra training, default
promotion, commit or archive authorized. Legacy integrated default and all
physical/event/observation contracts remain unchanged; opt-in progress and
metadata restoration remain available for reproducibility. Prior execution
curriculum is retained. Root status, journal cycle and README now reflect this
completed verification/partial behavioral result, pending user direction.

### Verification result — V24 final workspace audit

Commands: scoped six-file `uv run --frozen ruff format --check` and `ruff check`,
`git diff --check`, Python audit of modified/untracked file sizes and all four
fixed6000 evaluation JSONs. Expect unchanged style/size and accounting/lifecycle
invariants. Actual: all PASS;13session paths≤100000bytes, rootplan99939bytes,
thirdExec51092bytes before this entry;192replicas satisfy runtime accounting,
accepted-readiness history, null ineligible height error, qualified payment/
recovery and treatment credit≤10 invariants. Evidence terminal audit output;
no separate log. No code changes after1530default/52colocated/1realWarp/build
gates. Unrelated global Ruff baseline preserved; no staging/commit/archive.

## Exec — 2026-12-01 — phase edit (V25 — fresh best-progress training)

User requested fresh1000updates and two separate checks: reward plateau and
whether the robot wobbles. Explicit approval: **Approve Edit1000**, no automatic
continuation. Not leaving launch may mean insufficient velocity; it is not by
itself evidence of repeated motion or reward exploitation. This study therefore
measures trajectories independently of the selected launch-exit flag.

Fresh actor/critic and empty optimizer states; no checkpoint, parent, optimizer
restore or sigma intervention. Fresh12learnable sigmas initially1. Seed17,
4096Warp×16steps(.32s),65536transitions/update,batch32768,maxgrad24,gamma.99/
lambda.95;1000updates0–1000,65,536,000controltransitions,save100/final1000fixed.
Best-progress accounting, concave C(q)=2q−q², simultaneous contact_and_velocity
exit, valid_launch landing/recovery; launch10/delay1.1/readiness1/5, all other
weights/observations/gains80/2/control50Hz/sim200Hz unchanged. Progress credit is
discrete/bounded10 per event; raw physical diagnostic integrals remain rates.
Freshness may escape inherited bobbing but must rediscover readiness; this is a
single-seed diagnostic, not a causal initialization trial with matched histories.

Plateau check prespecified: compare final200-update mean selected launch reward
(801–1000) against preceding200(601–800); growth≤5% meets historical operational
plateau rule, including equality/decline/bothzero. Invalid/nonfinite values or
unavailable completed-episode means make the check unavailable, not permission
for extension. Report100-update trends and readiness exposure; a reward plateau
does not establish a physical limit. No automatic additional budget either way.

Full tests/style/build/realWarp/CPUprepare audits precede training. At fixed1000,
CPU/Warp mean-policy nominal probes,seed17,16replicas per .45/.55/.65, retain all
failure/readiness denominators. Report physical upward maxima, common raw score,
force-threshold flight, apex, valid launch and qualified recovery separately.
Read-only200Hz.55m CPU/Warp replay records exact triggerbaseline, height, actual
named joint flexion/extension, velocities, tilt, contact and reward history;
5mm reversal-hysteresis dip counts and first-dip→following250ms peak compare
coordination/repeated oscillation, not merely failure to meet B1. Preserve
accepted-only motion denominators alongside all16 outcomes. No new actor
linear-velocity inputs, controller assistance, training curriculum or fallback.

Baseline: ongoing V24 changes preserved on `bh574/final/dev/jump`, no unpushed
product commits; CORL aligned. Separate .opencode has14known pre-existing dirty
entries, preserved. Snapshots: `/tmp/opencode/jump-exec-20261128/freshprogress-baseline-{product,config}.log`.
Session is fresh V25 implementation/training, not resuming V24 execution. Prior
Extra/Exec curriculum retained; no commit/archive/default promotion authorized.

### Verification result — V25 fresh-study wiring

Commands: delegate scoped fresh-progress/fresh/follow-up/evaluator pytest and
assigned-file Ruff format/check. Expect fresh iteration0/empty optimizers/no
checkpoint, fixed1000budget, launch10 override saved-config round-trip, correct
runtime selectors and strict metadata restored before evaluation reset.
Actual:259scopedtests and assigned style checks PASS; new launcher/test plus
strict `fresh_launch_progress → best_progress` evaluator routing, legacy intact.
No core/task/physics/PPO/default changes or delegate real simulation/training/
build. Evidence delegate terminal output; full real gates recorded separately.
Local fresh-artifact/plateau/physical aggregation scripts are temporary only;
an initial patch-format rejection creating the local summary helper was atomic
and corrected without product changes. Wiring correctness is not evidence of
learned takeoff or absence of wobble.

### Verification result — V25 full preflight and real fresh preparation

Commands: frozen uv scoped four-file Ruff format/check; `python -m pytest -q`;
`python -m pytest gym learning -q`; `python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`;
`python docs/plans/supplements/jump_controller/train_fresh_progress.py --run_name jump-v25-fresh-progress-cpucheck-20261201-a --prepare-only --device cpu --num_envs 2`;
`uv build --wheel`. Expect full portable correctness and actual fresh-start/
snapshot/selector audits without learning. Actual:**1562defaultpassed105deselected,
52colocatedpassed9skipped1deselected,1realWarp**, scoped style and wheel PASS.
Real preparation artifact `logs/go2jump/Dec01_21-19-10_jump-v25-fresh-progress-cpucheck-20261201-a`
passes iteration0/empty optimizers/fresh sigma/active configs/copied snapshot/
selectors/budget audits. Actual2world preparation geometry, not GPU study;
no learning. Logs `/tmp/opencode/jump-exec-20261128/freshprogress-{ruff,unit,colocated,warp,prepare,build}.log`.
Known unrelated global Ruff baseline preserved; skipped cases not backend proof.

Approved training command, from product root (OMP/MKL threads1):
```bash
uv run --frozen python docs/plans/supplements/jump_controller/train_fresh_progress.py \
  --run_name jump-v25-fresh-progress-20261201-a
```
Tee `/tmp/opencode/jump-exec-20261128/freshprogress-training.log`. Exactly1000fresh
updates, defaultCUDA4096, no parent/load or automatic continuation. Final1000
and prescribed plateau/physical/trajectory checks follow; no tuning mid-run.

### Verification result — V25 completed training and prespecified plateau

Command: approved fresh launcher above, unchanged. Expect exactly1000 fresh
updates and an independently computed final200/prior200 plateau decision.
Actual run `logs/go2jump/Dec01_21-19-32_jump-v25-fresh-progress-20261201-a`,
checkpoint `model_1000.pt`, SHA256
`11321b481d0b009d55de67c23fb07b3b7ffef07ed504938170ed8d3fe27c9e78`.
Saved task SHA256 `2655169575d10c4238356bf33a55e2d85e8e9d55828c6f770288f1244d3904df`.
1000records/65,536,000control transitions/262,144,000physics samples. All metrics
finite, no undefined completed-episode averages; initial optimizers empty,
initial12sigmas1, initial/final checkpoint tensors finite. No checkpoint loaded.

Mean logged episode-normalized rates (not velocities/raw event returns):

| Updates | Launch progress | Readiness completion | Apex | Landing |
|---|---:|---:|---:|---:|
| 1–100 | 0 | 0 | 0 | 0 |
| 101–200 | 0 | 0 | 0 | 0 |
| 201–300 | .121081 | .518363 | 0 | 0 |
| 301–400 | .128158 | .387425 | .001000 | 0 |
| 401–500 | .390613 | .495466 | .012477 | 0 |
| 501–600 | .486205 | .625059 | .038388 | 0 |
| 601–700 | 1.050875 | .849418 | .114701 | 0 |
| 701–800 | 2.168460 | 1.266770 | .351167 | 0 |
| 801–900 | 2.789084 | 1.527378 | .593212 | 0 |
| 901–1000 | 2.960471 | 1.591152 | .680087 | 0 |

Prespecified previous200mean **1.60966725737**, final200mean **2.87477765441**,
growth **78.5945%**: **not plateaued** under ≤5% rule. Final100 versus prior100
also increases~6.15%; readiness/exposure/episode duration affect these rates.
This is not physical-cap or motion-coordination evidence. Automatic eligibility
remains0: authorized fresh1000 budget exhausted regardless of decision.

Generated lifetime counters: ready progress238031.854258, completions198548,
stable pending samples102115224, accepted triggers159981, finished episodes379967,
readiness deadlines182299. These include early discovery and are not final
policy success fractions. Final mean sigma .01737141423. Landing logged0
throughout; increasing apex rates do not establish valid launch or safe recovery.
Artifact/plateau audit **PASS**; requested wobble and endpoint physics checks
remain separate. Evidence `/tmp/opencode/jump-exec-20261128/freshprogress-training.log`,
`freshprogress-summary.json`, local `summarize_fresh_progress.py`.

Fixed1000 post-training command: frozen uv evaluator `--load_run
Dec01_21-19-32_jump-v25-fresh-progress-20261201-a --checkpoint 1000 --original_cfg
--device <cuda:0|cpu> --seed 17 --replicas 16 --output
/tmp/opencode/jump-exec-20261128/freshprogress-eval-<warp|cpu>.json`, OMP/MKL1.
Separate read-only200Hz.55m replay assesses wobble/coordination without treating
insufficient exit speed as repeated motion. No further training authorized.

### Verification result — V25 fixed1000 physical evaluation

Command: fixed1000 saved-config evaluator above, CPU/Warp, seed17,16replicas per
requested .45/.55/.65m. Expect independent physical evidence, preserving failures
and separating launch completion from safe landing. Actual artifact/accounting
audit **PASS**: checkpoint/task SHA match training, all selectors/weights correct,
all96ready/accepted; no readiness failures/unfinished worlds. All96 confirmed
force-threshold flight/touchdown;92eligible first apices. Crucially, selected
simultaneous A∧B1 launch completes **15/16Warp and16/16CPU at .45m**; neither
higher target has a completed launch. No qualified landing/recovery in any case.

| Backend | Goal m | Launch /16 | Physical failure /16 | Deadline /16 | Mean active upward max m/s | Raw quadratic score | Eligible-only mean abs height error m |
|---|---:|---:|---:|---:|---:|---:|---:|
| Warp | .45 | 15 | 15 | 1 | 1.508802 | .12393048 | .026952 |
| Warp | .55 | 0 | 12 | 4 | 1.488629 | .06380102 | .094323 |
| Warp | .65 | 0 | 13 | 3 | 1.504831 | .03758232 | .192435 |
| CPU | .45 | 16 | 15 | 1 | 1.512776 | .11259918 | .034617 |
| CPU | .55 | 0 | 8 | 8 | 1.547375 | .06434617 | .095158 |
| CPU | .65 | 0 | 10 | 6 | 1.534733 | .03789348 | .193953 |

Counts retain16 per case:73physical failures,23deadlines; all96zero recovered
success. Physical failure classification is not a full causal landing analysis.
Maximum selected launch payment10.000000954 is within float32 tolerance of the
per-event bound10; all payments nonnegative/bounded. Common raw integrals remain
physics200Hz and independent of discrete reward payments. Table velocity is mean
per-world maximum sampled50Hz, not true200Hz extremum; raw score is summed
quadratic integral / actual eligible launch duration, not mean episodic reward.
Eligible-only height errors exclude missing scored apex; first scored apex is
not global maximum of a repeated trajectory. Launch completion is a ballistic
body-origin criterion plus force-threshold detachment, not safe target-height
tracking or a geometric-clearance oracle.

This is meaningful launch discovery at the lowest goal, unlike merely inferring
failure from launch state occupancy. Higher goals still lack sufficient valid
takeoff and safety/recovery is unmet. Historical continuation comparisons are
descriptive: one training seed, different initialization/history/data budgets,
remaining height/occupancy/exposure, no matched fresh integrated control. Do not
claim statistical robustness or that bobbing disappeared until200Hz inspection.
Evidence `/tmp/opencode/jump-exec-20261128/freshprogress-eval-{warp,cpu}.{json,log}`,
`freshprogress-evaluation-summary.json`, local `compare_fresh_progress.py`.

### Verification result — V25 phase-resolved200Hz motion and payment audit

Commands (product root, frozen uv): temporary
`/tmp/opencode/jump-exec-20261128/crouchness-v25/observer.py --load_run
Dec01_21-19-32_jump-v25-fresh-progress-20261201-a --checkpoint 1000 --original_cfg
--device <cpu|cuda:0> --seed 17 --replicas 16 --heights .55 --seconds 7 --output
<evidence>/progress-<cpu|warp>.json`, then local analyze/payment/phases/finalize
scripts listed in REPORT.md. Expect phase-resolved evidence, not inferring
wobble merely from unmet exit speed. Original hooks called once then copied;
no product/control/RNG writes, training or GUI. Checkpoint/source/config/assets
hash audits PASS; source/checkpoint match fixed1000 evaluation. Independent
replay numerical variation remains; no bitwise-equivalence claim.

**Not unchanged prelaunch bobbing.** Warp has exactly one resolved preflight
dip in16/16; CPU has one in12/16, with4 short early flights before their first
resolved dip. All16/backend extend allfour actual thighs and unfold allfour
calves from first resolved dip to following250ms upward maximum. Strict initial
allfour thigh+calf flexion only1/16/backend: compression remains asymmetric.
Historical5mm raw-height reversal hysteresis/no smoothing/exact triggerbaseline
retained; first resolved dip can follow an early flight, explicitly partitioned.

| Accepted-only median | CPU | Warp |
|---|---:|---:|
| First dip depth mm | 26.434 | 23.468 |
| First dip time ms | 382.5 | 210 |
| Following250ms upward max m/s | 1.463 | 1.392 |
| Global200Hz upward max m/s | 1.560 | 1.490 |
| First-flight max body height m | .4550 | .4674 |
| Flight confirmation→touchdown ms | 217.5 | 240 |
| Whole-event dip count | 4 | 4 |
| Whole-event max tilt degrees | 39.501 | 43.414 |

All16accepted each backend, all16forceflight/touchdown, no selected valid launch
at .55m/qualified recovery. CPU8physical failures+8deadlines; Warp13+3; all16
outcomes retained, no readiness failures. Repeated whole-event dips14/16CPU,
15/16Warp, **predominantly after touchdown**, not repeated prelaunch attempts.
Warp subsequent dip count0–6, CPU0–7; terminal failure can truncate dip counts.
Allfour coordinated extension does not mean symmetric preparation or safe jump.

Concrete single-push examples: CPU replica3 compresses26.47mm at430ms, peaks
1.436m/s at540ms, flight confirms575ms, first-flight apex.4842m, touchdown830ms,
then physical failure1100ms. Warp replica0 dips29.37mm at220ms, peaks1.426m/s
340ms, flight360ms and first-flight apex.467m485ms with allfour foot normal
forces zero, touchdown600ms, physical failure985ms. Genuine push/flight exists
despite insufficient selected exit speed for .55m. The numerical launch flag
alone would miss this useful distinction; first-force-flight flags can also
identify very short gaps, so not every confirmation is substantial clearance.

Payment audit PASS:3021CPU/2388Warp physics samples with positive common concave
opportunity but no new ratio record earn exactly zero selected credit. Later
non-record dip windows37CPU/33Warp likewise zero. Reconstruction error≤7.46e−9,
raw sums agree with evaluator within2e−5. Historical best is height-dependent
velocity ratio, not absolute velocity; changed remaining rise can create record
credit at a smaller absolute speed. Correct bounded accounting does not prohibit
landing rebounds or all repeated motion.

Evidence `/tmp/opencode/jump-exec-20261128/crouchness-v25/REPORT.md`, JSON/NPZ,
phase/payment audits, commands and artifact hashes therein. One seed/.55m,
correlated nominal replicas, base-origin/sign-only posture tests and finite200Hz
sampling: descriptive simulation evidence, not COM-work, robust recovery or
causal isolated initialization proof. No new code/control changes for replay.

### V25 consequences and authorized stopping point

1. Prespecified reward plateau **not met**: final200 grows78.6%; budget still
   ends at1000 with no automatic extension.
2. Fresh best-progress discovers meaningful coordinated extension/real flight,
   unlike inherited repeated prelaunch bobbing. This supports trying fresh
   initialization under the corrected objective, without isolating causality.
3. Lowest requested height meets selected launch in31/32CPU+Warp probes, but
   no qualified stable landing/recovery. Higher targets remain underpowered;
   .55m first-flight median heights~.455/.467m do not reach .55m.
4. Whole-event wobble remains mainly after touchdown; next problem is landing
   stability/height capability, not a blanket claim all failed exits are reward
   hacking.73/96physical failures in main probes are a major safety limitation.
5. Defaults unchanged, no extra training, commit, archive or promotion authorized.
   Prior Extra/Exec curriculum retained; user chooses next phase.

### Verification result — V25 final workspace audit

Four touched study/evaluator Python files Ruff format/check and `git diff --check`
PASS.15session modified/untracked paths≤100000bytes (root99934bytes,
thirdExec67719before this entry). All96final probe checkpoint/task/accounting/
accepted-readiness/qualified-landing and selected-payment≤10+float32 tolerance
invariants PASS. Evidence terminal audit plus comparison/observer artifacts above;
no separate audit log. No code changes after1562defaultunit/52colocated/1realWarp/
build gates. Unrelated global Ruff baseline preserved; no staging/commit/archive.

## Exec — 2026-12-02 — phase edit (V26 — progress continuation until plateau)

User requested1000-update blocks until plateau and explicitly approved
**Approve max +3000**: resume V25 checkpoint1000 to2000, then only if allowed
to3000 and4000. Stop early whenever final200 mean selected launch reward grows
≤5% over preceding200 in that completed1000-update block; equality, decline and
bothzero stop. Missing/nonfinite/invalid metrics fail the check, not permission
to continue. Same historical operational rule, not a physical-limit claim.
Maximum3000additional updates/hardcap4000, no open-ended continuation.

Pinned parent `logs/go2jump/Dec01_21-19-32_jump-v25-fresh-progress-20261201-a/model_1000.pt`,
SHA256 `11321b481d0b009d55de67c23fb07b3b7ffef07ed504938170ed8d3fe27c9e78`.
Preserve all four model/optimizer state trees and learned sigma; align separate
adaptive actor-LR scalar to restored optimizer LR. Fresh simulator/RNG and task
counters per block, not trajectory-exact resume. No controller/reward tuning.
Concave/best_progress/contact_and_velocity/valid_launch, launch10/delay1.1/
readiness1/5, other coefficients/47actor/51critic/12actions/gains80/2 unchanged.
Seed17,4096Warp×16steps(.32s),50Hzcontrol/200Hzphysics,65536transitions/update,
batch32768,maxgrad24,gamma.99/lambda.95;1000additional updates/save100 per block,
65,536,000control transitions each. Copied config and runtime metadata must
round-trip, parent immutable, legacy launchers/budgets not rewritten.

Prediction: fresh progress policy may improve launch height and recovery, but
V25 already showed unsafe landings; growing selected credit is not sufficient.
At each completed endpoint evaluate fixed checkpoint CPU/Warp,seed17,16replicas
per .45/.55/.65m, all failures retained. Report readiness, force-flight, apex,
selected valid launch, qualified landing/recovery, physical failures, conditional
sampled upward maxima and common raw diagnostics separately. Same definition of
plateau throughout; no checkpoint cherry-picking or threshold/window revision.
No need to label failed exit as wobbling without new phase-resolved evidence.

Resume existing execution at verified V25; active phase Edit. Product branch
bh574/final/dev/jump has15ongoing modified/untracked V24/V25 paths,0unpushed
commits; CORL aligned. Separate .opencode14pre-existing dirty paths preserved.
No staging/commit/archive/default promotion authorized. Actual setup/results in
this Exec, prior curriculum intact.

### Verification result — V26 scoped launcher and lineage contracts

Delegate reports79focused tests and assigned Ruff lint/format PASS. Real pinned
V25 parent SHA/config/metadata passed read-only validation; no delegate real
simulator/training/build/commit. New `train_progress_plateau.py` and its test
only; reuse historical strict plateau math and exact four-state restore audit.
New child study_kind launch_progress_best already restores strict best_progress
through evaluator; independent V26 identifier/contract disambiguates lineage.
Recursive actual metadata/config/hash validation recomputes vitals gates; fresh
initial parent correctly claims no restoration, children correctly claim restore.
Final4000 forces eligibility0; old budgets/launchers unchanged. Scoped evidence
is terminal delegate output, not learned-motion proof. Full gates and real CPU
preparation follow before authorized GPU training.

### Verification result — V26 full preflight and actual restore

Commands: frozen uv two-file Ruff format/check; `python -m pytest -q`;
`python -m pytest gym learning -q`; real `test_go2jump_warp.py -q -m warp`;
new launcher pinned1000/SHA above with `--prepare-only --device cpu --num-envs 2`;
`uv build --wheel`. Expect full correctness and real config/state restore audits
without learning. Actual **1641defaultpassed105deselected,52colocatedpassed
9skipped1deselected,1realWarp**, scoped style and wheel PASS. CPUprepare artifact
`logs/go2jump/Dec02_10-16-47_jump-v26-progress-cpucheck-20261202-a` validates exact
four-state/config/snapshot/selectors/LR/lineage and additional1000 budget;
actual2world preparation, no learning. Logs
`/tmp/opencode/jump-exec-20261128/progressplateau-{ruff,unit,colocated,warp,prepare,build}.log`.
Unrelated global Ruff baseline preserved; skips not backend proof.

Authorized first-block command, product root/OMP+MKL threads1:
```bash
uv run --frozen python docs/plans/supplements/jump_controller/train_progress_plateau.py \
  --parent-run Dec01_21-19-32_jump-v25-fresh-progress-20261201-a \
  --checkpoint 1000 \
  --parent-sha256 11321b481d0b009d55de67c23fb07b3b7ffef07ed504938170ed8d3fe27c9e78 \
  --run-name jump-v26-progress2000-20261202-a
```
Tee `/tmp/opencode/jump-exec-20261128/progress2000-training.log`. Exactly1000
additional updates to2000; evaluate endpoint/recompute gate before any next
approved block. Settings remain fixed, stop at plateau or latest4000.

### Verification result — V26 completed block and stopping decision

Training command above completed1000additional updates1001–2000. Artifact
`logs/go2jump/Dec02_10-17-12_jump-v26-progress2000-20261202-a/model_2000.pt`,
SHA256 `28fc178f1cf35d45981dabd65c1d59558f03b5233265683ea5e2ced6d7865731`;
saved task SHA256 `2655169575d10c4238356bf33a55e2d85e8e9d55828c6f770288f1244d3904df`.
Local `summarize_progress_plateau.py` audited exact initial actor/critic/both
optimizer trees against unchanged pinned parent and finite initial/final tensors.
1000records/65,536,000control/262,144,000physics samples. Relative episode-average
indices1–4 are undefined before first finished episode;996defined episode means,
all1000task/learner rows finite and all1000updates retained for counter budgets.

Mean logged episode-normalized rates (not physical velocities or raw returns):

| Updates | Launch | Delay | Apex | Landing |
|---|---:|---:|---:|---:|
|1001–1100|3.116994|−.636582|.739405|0|
|1101–1200|3.024718|−.630085|.703177|0|
|1201–1300|3.043815|−.607971|.726115|0|
|1301–1400|3.102746|−.589609|.744682|0|
|1401–1500|3.114745|−.573359|.739652|0|
|1501–1600|3.119730|−.556724|.742113|0|
|1601–1700|3.118791|−.539425|.723779|0|
|1701–1800|3.076325|−.537878|.692196|0|
|1801–1900|3.020621|−.535174|.689106|0|
|1901–2000|2.995445|−.536272|.683035|0|

Generated cumulative counters restart on resumed worlds: readiness progress
386377.4830units,385987completions,75125862stable samples,382613accepted triggers,
382828finished episodes,198readiness deadlines. Final mean sigma.0148606738.
Whole available episode-rate means: launch3.073218,delay−.574058,apex.718241,
landing0,readiness completion1.602154/progress.320655. Complete100-block data,
configs/geometry/per-action sigma/hashes in `progress2000-summary.json`.

Prespecified previous200(1601–1800) mean **3.097558294534683**; final200
(1801–2000) **3.008032741546631**, growth **−2.8901975%**. Actual run-local
`plateau_decision.json` exactly matches recomputation: plateau=true,
continue=false,eligible_extra_updates=0,budget_exhausted=false. **STOP at2000**;
unused conditional budget is not permission to train3000/4000. Rule verification
PASS; operational selected-reward plateau, not proof of physical saturation.
No threshold/window revision after observing result.

Endpoint command from product root, OMP/MKL threads1:
```bash
uv run --frozen python docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run Dec02_10-17-12_jump-v26-progress2000-20261202-a \
  --checkpoint 2000 --original_cfg --device <cuda:0|cpu> --seed 17 --replicas 16 \
  --output /tmp/opencode/jump-exec-20261128/progress2000-eval-<warp|cpu>.json
```
Expectation: fixed endpoint physical/readiness/safety evidence with all16case
denominators, independent of the stopping metric. Logs/summary under
`/tmp/opencode/jump-exec-20261128/progress2000-{training.log,summary.json,eval-*}`.

### Verification result — V26 endpoint physics and consequences

Both fixed2000 saved-config endpoint commands completed; local
`compare_progress_plateau.py progress2000` validates checkpoint/task/config/
accounting/selectors,16replicas per case, accepted⇒readiness best1/completion,
qualified payment/recovery⇒valid launch, ineligible height errorsnull and selected
progress payments≤10 within float32 tolerance. Result/artifact audit PASS.

| Backend | Goal m | Valid A∧B1 /16 | Physical failure /16 | Deadline /16 | Mean sampled active upward max m/s | Raw quadratic score | Eligible-only mean absolute apex error m |
|---|---:|---:|---:|---:|---:|---:|---:|
|Warp|.45|16|12|4|1.684123|.160770|.047420|
|Warp|.55|3|12|4|1.707733|.085164|.062285|
|Warp|.65|0|10|6|1.642210|.043207|.166717|
|CPU|.45|16|7|9|1.699886|.143461|.042497|
|CPU|.55|3|8|8|1.701909|.086809|.087521|
|CPU|.65|0|10|6|1.665683|.044196|.199048|

All96ready/accepted/force-defined flight/touchdown;89eligible first apices
(Warp16/15/16,CPU15/13/14), **zero qualified landing/recovery**,59physical failures
and37deadlines; no readiness failure or unfinished horizon. All16/case have
active velocity samples. Raw score is sum200Hz unweighted quadratic integral /
sum actual eligible launch duration, not mean per-world ratios or selected
discrete payments. Durations Warp6.2150/28.3750/33.2400s and
CPU8.9150/34.0800/36.2850s by ascending target. Selected payment maximum
10.000000954 is within float32 tolerance of the10bound.

Relative to fixed1000 V25: valid lowest-goal launch31/32→32/32, .55m0/32→6/32;
sampled upward maxima≈1.49–1.55→1.64–1.71m/s. Qualified landing remains0/96;
physical failures73→59 in these nominal probes. These descriptive improvements
are not reliable success probabilities: one training seed/correlated nominal
replicas, different trajectories/termination exposure, and no statistical control.
Velocity maxima are50Hz samples, not true200Hz extrema; raw scores depend on
remaining height/occupancy and exit timing, first scored apex is not global peak.
Valid launch is the selected simultaneous ballistic/body-origin criterion, not
a guarantee of accurate height or safe landing; force-defined flight alone is
not a geometric oracle. No new phase-resolved wobble/coordination replay was
requested or inferred for this endpoint.

Consequence: the requested operational launch-reward plateau **is met at2000**,
even while physical ascent improves. More optimization under this objective is
not automatically authorized; **no3000/4000 training**. Height-conditioned safe
landing/recovery remains unmet, not a verified physical cap. Defaults unchanged,
no commit/archive/promotion. Evidence summary/commands/JSON/logs:
`/tmp/opencode/jump-exec-20261128/progress2000-evaluation-summary.json`,
`progress2000-{summary.json,training.log,eval-{warp,cpu}.{json,log}}`.

### Verification result — V26 final workspace audit

Two new Python files Ruff format/check, `git diff --check`,17session-path
≤100000byte guard PASS (root99935bytes,thirdExec79114before this audit entry).
All96endpoint readiness/payment/no-qualified-recovery invariants PASS; comparator
also validates checkpoint/task/selectors, all failures and null-ineligible errors.
Terminal audit evidence, no separate log. No code changes after1641defaultunit/
52colocated/1realWarp/build gates; known unrelated global Ruff baseline preserved.
Stopped at2000 by approved rule, no further training/staging/commit/archive.

## Exec — 2026-12-02 — phase edit (V27 — all-reward plateau continuation)

User requested1000-update blocks until all rewards plateau and explicitly
approved **Approve rule, max +3000**. New authorization from V26 checkpoint2000,
not an override of that historical launch-only stop. Up to three1000-update
blocks2001–3000,3001–4000,4001–5000, stopping early on the fixed all-flat rule.
Pinned parent `logs/go2jump/Dec02_10-17-12_jump-v26-progress2000-20261202-a/model_2000.pt`,
SHA256 `28fc178f1cf35d45981dabd65c1d59558f03b5233265683ea5e2ced6d7865731`.

Approved decision for EVERY `rewards/*` component AND `rewards/total_rewards`:
use exactly1000vitals rows, previous200(relative601–800) and final200(801–1000).
For each signed mean P,L, define D=abs(L−P)/max(abs(P),abs(L),1e−5). A term is
flat iff D≤.05; stop iff ALL terms are flat. Both improvement and deterioration
count as change; zero landing is flat but **unlearned**, not recovered success.
Near-zero floor1e−5 prevents numerically tiny costs dominating the decision;
it is a denominator floor (allowed absolute change5e−7 near zero), not an
unreported reward drop. Require complete consistent configured reward keyset,
numeric finite values throughout decision windows; missing/invalid values fail
verification, never permission to continue. No posthoc tolerance/window changes.
Hardcap5000/max3000newupdates even if not all-flat. No automatic extra budget.

Keep concave C(q)=2q−q²/best_progress/contact_and_velocity/valid_launch,
launch10/delay1.1/readiness1/5 and all other coefficients unchanged. Preserve
exact actor/critic/both optimizer trees, learned sigma, saved configs/runtime
selectors; align separate adaptive LR scalar to restored actor optimizer LR.
Fresh simulator/RNGseed17 and task counters per block, not exact resumed
trajectory.4096Warp×16steps(.32s),50Hzcontrol/200Hzphysics,gains80/2,
65536transitions/update,batch32768,maxgrad24,gamma.99/lambda.95,save100;
65,536,000control transitions per1000updates. No core/PPO/controller changes.

Hypothesis: safety/posture may keep learning after launch credit flattens.
All-reward flatness remains an operational log criterion, not physical cap or
landing acceptance. At each completed endpoint run fixed saved-configCPU/Warp
seed17,16replicas at.45/.55/.65; retain failure/readiness denominators, compare
physical upward maxima/valid launch/apex/qualified recovery/safety separately.
No new wobble classification without phase-resolved trajectories.

Active Edit, resuming verifiedV26. Product bh574/final/dev/jump has17ongoing
session modified/untracked paths, no new unpushed product commits; CORL aligned.
Separate .opencode14pre-existing dirty paths preserved. Baselines
`/tmp/opencode/jump-exec-20261128/allplateau-baseline-{product,config}.log`.
Prior curriculum intact; no commit/archive/default promotion authorized.

### Verification result — V27 stopping/lineage contracts

Command: `uv run --frozen python -m pytest tests/unit_tests/test_go2jump_all_reward_plateau.py tests/unit_tests/test_go2jump_progress_plateau.py -q`.
Expectation: signed complete reward/total keys, inclusive5% boundary, finite
windows/near-zero floor, historical V26 compatibility, recomputed child gates,
new pinned authorization and5000 cap; exact restoration/no sigma reset.
Actual: **184passed**; assigned-file Ruff format/check passed. Delegate did not
run simulation, training or build. Evidence terminal output; subsequent full
gate/CPU preparation logs under `allplateau-*`. Result **PASS** for wiring,
not proof all rewards converge or landing is learned.

Implementation: new experiment-local `train_all_reward_plateau.py`, no changes
to V26 launcher/core/PPO/defaults. Each invocation adds exactly1000updates;
executor alone schedules already-approved next block if recomputed decision
permits, never beyond5000. `all_reward_plateau_decision.json` records signed
means/change/flatness for every term plus all-flat/cap eligibility. Configured
ordinary/terminal keys and total must match actual decision keyset. Parent
checkpoint/config/snapshots immutable; all four restoration trees audited,
separate adaptive LR aligned and learned sigma preserved. Historical launch-only
stop at2000 is not reapplied to this new first authorization.

### Verification result — V27 full preflight

Commands (product root, frozen uv, OMP/MKL1): two assigned Python files
`ruff format --check`/`ruff check`; `python -m pytest -q`;
`python -m pytest gym learning -q`;
`python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`;
new launcher with pinned2000 parent/SHA, `--prepare-only --device cpu --num-envs 2`;
`uv build --wheel`.
Expectation: portable contracts, real Warp smoke, exact restored state/config/
snapshot/selectors/LR/budget/lineage audit before any training.
Actual: **1746unit passed105deselected;52colocated passed9skipped1deselected;
1realWarp passed; scoped format/Ruff and wheel build PASS**. CPUprepare
`logs/go2jump/Dec02_10-58-14_jump-v27-allplateau-cpucheck-20261202-a`
passed restoration audit without learning; actual2world preparation geometry
is not4096world training. Logs
`/tmp/opencode/jump-exec-20261128/allplateau-{ruff,unit,colocated,warp,prepare,build}.log`.
Result **PASS**; unrelated whole-repo Ruff baseline preserved, skipped tests not
backend proof.

Approved first1000-update block command:
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python docs/plans/supplements/jump_controller/train_all_reward_plateau.py \
  --parent-run Dec02_10-17-12_jump-v26-progress2000-20261202-a --checkpoint 2000 \
  --parent-sha256 28fc178f1cf35d45981dabd65c1d59558f03b5233265683ea5e2ced6d7865731 \
  --run-name jump-v27-allplateau3000-20261202-a
```
Tee `allplateau3000-training.log` in evidence root. This is2001–3000,
not an open-ended run; actual all-component decision gates any next block.

### Verification result — V27 checkpoint3000 decision

Completed exactly1000additional updates2001–3000. Artifact
`logs/go2jump/Dec02_10-58-38_jump-v27-allplateau3000-20261202-a/model_3000.pt`,
SHA256 `241ae6350d1211f712b1d00c3e7881928f372fd05fbecdd47bd5abf18ca47878`.
Command above; expectation complete finite configured terms/total and fixed
previous2002601–2800 versus final2002801–3000 rule. Actual run-local
`all_reward_plateau_decision.json`: **not all flat**, eligible_extra_updates1000,
budget_exhaustedfalse. Non-flat components improve (less-negative costs):

| Component | Previous mean | Final mean | Symmetric change |
|---|---:|---:|---:|
| Drift | −.141168146 | −.123837623 |12.2765%|
| Terminal unsafe | −.625853753 | −.469055202 |25.0535%|
| Tilt | −.033072190 | −.029984513 |9.3362%|

Launch2.748524630→2.646057688(3.7281%change), total3.643865157→3.645459353
(.0437%change) and all other components are flat under the approved rule.
Landing remains zero/unlearned. No threshold/window changes; an apparent launch
plateau cannot veto the separately approved all-component rule. Result **PASS**
for stopping decision, not safe-landing success. Evidence training log and
actual run-local JSON; independent state/metric audit and fixed3000CPU/Warp
probes run before next block, outputs `allplateau3000-{summary.json,eval-<backend>.json,eval-<backend>.log}`
under evidence root. No new coordination inference from rounded training logs.

### Verification result — V27 checkpoint3000 state and physical checks

Command: local `summarize_all_plateau.py <run>` then saved-config evaluator
`--load_run Dec02_10-58-38_jump-v27-allplateau3000-20261202-a --checkpoint 3000 --original_cfg --device cuda:0|cpu --seed 17 --replicas 16`,
and local `compare_progress_plateau.py allplateau3000`.
Expectation exact four initial trees against unchanged parent, finite initial/
final tensors,1000rows and recomputed all-reward decision, unchanged selectors/
weights/geometry; preserve all failure denominators and payment qualification.
Actual all audits **PASS**; taskSHA
`2655169575d10c4238356bf33a55e2d85e8e9d55828c6f770288f1244d3904df`.
Undefined episode-average rows1–4 before first finished episode;996defined
means,all1000task/learner rows finite and all1000counter denominators retained.
65,536,000control transitions/262,144,000physics samples. Generated progress
356693.56646,completion356354,stable samples68796826,accepted355092,
finished353173,readiness deadlines176; final mean sigma.014457509.
Whole-block logged launch2.8456583/delay−.5355272/apex.6864435/landing0;
rates are episodic normalized means, not physical velocity or event counts.

Each height has16replicas; order.45/.55/.65. All96ready/accepted/flight/touchdown;
91eligible first apices,zero qualified landing/recovery;24physical failures and
72deadlines,no readinessfailure/unfinished. Warp launch16/4/0,fail4/3/5;
CPU launch16/7/0,fail4/4/4. Relative V26 endpoint59failures→24 is descriptive,
not robustness/causal proof. No successful quiet recovery despite safety gain.

| Backend | Height | Mean active upward max m/s(50Hz) | Raw quadratic score(200Hz) |
|---|---:|---:|---:|
|Warp|.45|1.740158|.15964059|
|Warp|.55|1.726901|.09382894|
|Warp|.65|1.753831|.05736948|
|CPU|.45|1.757450|.15369918|
|CPU|.55|1.758875|.09256666|
|CPU|.65|1.728232|.05649209|

All16per case sampled. Raw score=sum unweighted physics integral/sum eligible
duration, not mean ratios. Exposure differs with launch exit/termination; base
height influences normalized ratio.50Hz maxima are not200Hz extrema, first
scored apex is not global trajectory peak, one trainingseed/nominal correlated
replicas do not establish statistical superiority. Largest progress payment
10.00000191 within float32tolerance; no payment/recovery without qualification.
Evidence `allplateau3000-{summary,evaluation-summary}.json` and eval JSON/logs.
Result verification **PASS**, recovery objective **NOT MET**.

The approved non-flat rule now permits block3001–4000, same launcher/args except
`--parent-run Dec02_10-58-38_jump-v27-allplateau3000-20261202-a --checkpoint 3000 --parent-sha256 241ae6350d1211f712b1d00c3e7881928f372fd05fbecdd47bd5abf18ca47878 --run-name jump-v27-allplateau4000-20261202-a`.
Tee `allplateau4000-training.log`; no changes to thresholds/settings or cap5000.

### Verification result — V27 checkpoint4000 training and decision

Above authorized command completed1000updates3001–4000. Artifact
`logs/go2jump/Dec02_11-15-50_jump-v27-allplateau4000-20261202-a/model_4000.pt`,
SHA256 `99c31c767cc5f0db9b9c0aeefa88e2d2c69263f20efc00c3f6d7fad782f87480`.
Expectation fixed signed200-window all-component rule with unchanged keyset,
threshold/settings, completefinite windows. Actual **not all flat**; previous
window3601–3800,final3801–4000. Only non-flat costs:

| Component | Previous mean | Final mean | Change |
|---|---:|---:|---:|
|Drift|−.0879946882|−.0805923140|8.4123%less negative|
|Terminal unsafe|−.2815882886|−.2441229142|13.3050%less negative|

Other terms flat: actionchange.8354%,apex.7799%,launchdelay.3267%,launchvelocity
.6953%,postmotion1.0744%,readycompletion.7289%,readyprogress.7476%,tilt1.8370%,
torque.00259%,unsafe.5537%(withfloor),total.5737%;landing0/unlearned.
Launch2.559021077→2.541227769 and total3.778963199→3.800769626 are flat;
non-flat improving safety/drift still permit final1000under approved rule.
Persisted all_reward_plateau_decision.json:all_flatfalse/continue true,
eligible_extra_updates1000,budget_exhaustedfalse. Result **PASS** for decision,
not physical convergence. No threshold/window redefinition.

|Update window|Mean logged launch|Mean apex|Mean total|
|---|---:|---:|---:|
|3001–3100|2.73213648|.72140509|3.75826376|
|3101–3200|2.56142590|.67396873|3.63210788|
|3201–3300|2.56549001|.68497649|3.6640000|
|3301–3400|2.53356341|.67514909|3.65168021|
|3401–3500|2.52730943|.67206509|3.65916319|
|3501–3600|2.54234308|.70091012|3.71412601|
|3601–3700|2.56538432|.73148737|3.78489958|
|3701–3800|2.55265784|.72287825|3.77302682|
|3801–3900|2.55109561|.73454430|3.80261616|
|3901–4000|2.53135992|.73125258|3.79892309|

Landing zero throughout; rates are episode-normalized, not physical velocity
or event counts. Generated counters restart per block:progress329621.433129,
completion329310,stable samples60426903,accepted328593,finished326099,
readinessdeadlines162;final mean sigma.0161676165. Exact state/finite tensor
audit and fixed4000saved-configCPU/Warp16replica probes are run next, before
the conditionally permitted final block. Evidence `allplateau4000-training.log`,
run-localdecision and `allplateau4000-{summary.json,eval-<backend>.json,eval-<backend>.log}`
under temporary evidence root. No new coordination classification from logs.

### Verification result — V27 checkpoint4000 physical endpoint

Command: local `summarize_all_plateau.py <run>`, fixed4000saved-config evaluator
CPU/Warpseed17/16replicas/defaultthreeheights, then
`compare_progress_plateau.py allplateau4000` (same flags as3000,checkpoint4000).
Expectation unchanged parent/initialfourtrees,finitecheckpoints,complete1000rows/
decision recomputation and qualifiedpayment/readiness invariants. Actual all
**PASS**. Same taskSHA2655169575d10c4238356bf33a55e2d85e8e9d55828c6f770288f1244d3904df.
All96ready/accepted/flight/touchdown,91eligiblefirstapices,zeroqualifiedlanding/
recovery. Only5physicalfailures and91deadlines (versus24failures at3000), no
readinessfailure/unfinished. Launch criteria:Warp16/3/0 andCPU16/5/0 byheight.

|Backend|Height|Upward max mean m/s(50Hz)|Raw quadratic score(200Hz)|Failures|
|---|---:|---:|---:|---:|
|Warp|.45|1.724186|.19081574|1/16|
|Warp|.55|1.743063|.09959381|1/16|
|Warp|.65|1.744379|.05619550|0/16|
|CPU|.45|1.773846|.23132612|0/16|
|CPU|.55|1.739446|.09419683|3/16|
|CPU|.65|1.791013|.06077078|0/16|

All16sampled/case. Actual eligible durationsWarp5.4050/39.0400/47.9200s,
CPU3.9050/35.9700/47.9200s; rawscore=sum integral/sumduration. Improved safety
does not imply stable recovery; landing remains0/96. Peakvelocity mixed versus
3000, not a large new takeoff advance. Eligibility/remainingheight/exposure
affect score; sampled maxima not truephysics extrema,one seed/correlatednominal
replicas not reliability evidence. Largestpayment10.00000095 withinfloat32
tolerance; qualifiedpayment invariantsPASS. Evidence
`allplateau4000-{summary,evaluation-summary}.json` andCPU/WarpJSON/logs.

Non-flat drift/terminalunsafe costs authorize **final** block4001–5000 under
unchanged approved rule. Command same launcher with
`--parent-run Dec02_11-15-50_jump-v27-allplateau4000-20261202-a --checkpoint 4000 --parent-sha256 99c31c767cc5f0db9b9c0aeefa88e2d2c69263f20efc00c3f6d7fad782f87480 --run-name jump-v27-allplateau5000-20261202-a`.
Tee `allplateau5000-training.log`; hard stop5000 irrespectiveofnextdecision,
no further authorization/defaultpromotion/commit/archive.

### Verification result — V27 final5000 / budget exhausted

Completed exactly1000updates4001–5000; V27 total3000newupdates exhausted.
Run `logs/go2jump/Dec02_11-32-57_jump-v27-allplateau5000-20261202-a`,
model5000SHA256 `e2cc30f789a35797a91facd2c6a98ca7e9f8178712daa09edecc7fe5477c607c`.
Parent4000SHA99c31c767cc5f0db9b9c0aeefa88e2d2c69263f20efc00c3f6d7fad782f87480;
taskSHA unchanged2655169575d10c4238356bf33a55e2d85e8e9d55828c6f770288f1244d3904df.
Command above; audit/evaluation: `summarize_all_plateau.py <run>`, evaluator
fixed5000/originalconfigs/seed17/16replicas/defaultheights onCPU/Warp, then
`compare_progress_plateau.py allplateau5000`. Expect exactfourinitialtrees,
finiteinitial/finaltensors,1000records,complete configuredreward/total keys,
recomputedfixeddecision and payment/qualification/readiness invariants.
Actual all **PASS**. Episode-averageindices1–4undefinedbeforefirstfinish,
996definedepisodemeans; all1000task/learnerrecords finite, counterdenominators
all1000.65,536,000control/262,144,000physics samples; originalsigma preserved
atload, separateadaptiveLRaligned, unchangedsettings/snapshots/parents.

Decision previous2004601–4800 versus final2004801–5000: **NOT all flat**.
Only terminalunsafe remainsnonflat: −.254338818→−.223886904,
11.97297%lessnegative. Launch2.537041235→2.499863929(1.46538%change),
total3.862588677→3.816339508(1.19736%change). Other symmetricchanges:
actionchange3.1112%,apex2.2798%,drift3.3766%,landing0%,delay2.0276%,
postmotion3.1425%,readycompletion1.5414%,readyprogress1.5341%,tilt2.4250%,
torque.3779%,unsafe.2237%(floor). Allthese≤5%; landing0 is UNLEARNED.
Saved continue=true describes the metric only: eligible_extra_updates=0 and
budget_exhausted=true prohibit moretraining under this authorization.

100-update meanlogged launch4001–5000:
2.72507224,2.53216444,2.52609463,2.52362364,2.52012497,2.50055949,
2.53474782,2.53933465,2.52598431,2.47374355. Landing0throughout.
Wholebudget meanlaunch2.53940229/delay−.49185413/apex.75932545;
readyprogress.25939134/completion1.29674046. Generatedprogress324809.28318,
completion324590,stable58403759,accepted323952,finished321223,
readinessdeadlines31; finalmeanstd.0157117043. Rates areepisode-normalized,
notphysicalvelocities/rawreturns/eventcounts; full100-blockmetrics and
peractionsigma in summaryJSON.

Endpoint all96ready/accepted/forceflight/touchdown,95eligiblefirstapices,
zeroqualifiedlanding/recovery;8physicalfailures88deadlines, no readinessfailure
orunfinishedhorizon. SelectedA∧B1launch at.45/.55/.65: Warp16/10/0,CPU16/13/0.

|Backend|Goal|Mean upwardmax50Hz m/s|Raw quadratic200Hz|Failures/16|
|---|---:|---:|---:|---:|
|Warp|.45|1.821872|.20667026|0|
|Warp|.55|1.828757|.10974059|1|
|Warp|.65|1.779309|.06431820|3|
|CPU|.45|1.845151|.24528322|2|
|CPU|.55|1.877728|.11182894|0|
|CPU|.65|1.815851|.07761127|2|

All16sampled/case; actualeligible durationWarp5.1500/26.6200/42.6950s,
CPU3.7050/20.3750/44.0950s. Score=sumrawintegral/sumduration. Largestselected
payment10.00000191 withinfloat32tolerance. Eligible-onlymeanabsfirstapexerror
Warp.068743/.053249/.118783m,CPU.074963/.034583/.126511m. Sampledmaxima not
200Hzextrema; firstscoredapex notglobalheightmaximum, contactflags notgeometric
clearanceoracle. One seed/correlatednominalreplicas, remainingheight/occupancy/
differenteligibleexposure caveats; no new200Hzcoordination classification.

Consequences: lowesttargetlaunch32/32, middle23/32 versus8/32at4000, high0/32;
sampledupwardmaxima increase all6cases. Failures8versus5at4000 are notmonotonic
safety improvement, but farbelow59at2000. No quietlanding/recovery discovered.
Operationalall-reward plateau stillnotmet because terminalcostimproves; this
doesnotauthorizeextra budget orproveeventualconvergence. Defaults unchanged,
no commit/archive. Evidence under temporaryroot: `allplateau5000-training.log`,
`allplateau5000-{summary,evaluation-summary}.json`, CPU/WarpJSON/logs andactual
run-local `all_reward_plateau_decision.json`. Artifact/ruleverification **PASS**;
stablelanding objective **NOT MET**. Stop at5000; awaituserdirection.

### V27 final workspace audit

Two studyPython files format/Ruff **PASS**, `git diff --check` **PASS**,
19modified/untracked sessionpaths ≤100000bytes **PASS** (root99930bytes,
thirdExec98700beforethisentry). Final96checkpoint/task/config/accounting,
accepted-readiness, nullineligibleheight, qualifiedpayment/recovery and
progresscredit≤10+float32tolerance invariants **PASS** in comparator. No code
changes after1746default/52colocated/1realWarp/build gates; unrelatedglobalRuff
baseline preserved. Terminalaudit evidence, no separatelog. No staging/commit/
archive or furthertraining. Remaining long Exec entries require a new linked
continuation to preserve the per-file size cap.
