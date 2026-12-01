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
