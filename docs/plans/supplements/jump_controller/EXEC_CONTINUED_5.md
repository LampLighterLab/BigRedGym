# Jump controller — execution continuation V

Part of the [authoritative jump controller plan](../../jump_controller_plan.md).
Prior execution history remains intact: V1–V8 in the plan,
[V9–V15](EXEC_CONTINUED.md), [V16–V21](EXEC_CONTINUED_2.md),
[V22–V27](EXEC_CONTINUED_3.md), [V28–V33](EXEC_CONTINUED_4.md).
This continuation avoids exceeding the per-file size limit.

## Exec — 2026-12-03 — phase edit (V34 — fresh height-gated stability)

User answered **“Approve Edit +1000”**: one fresh1000-update experiment with
the verified standing-height predicate, full0.45–0.65m command range and all
other settings unchanged. Stop after fixedcheckpoint1000 and report for user
review. No automatic continuation, hardware operation, commit or archive.
The old V32checkpoint3000 continuation remains paused; it is not loaded.

Baseline: branch `bh574/final/dev/jump`, five commits ahead of configured
upstream, ongoing approved source/doc/test dirt preserved; aligned CORL
`02c9aa6ffbbf75229b9272d677b23684efd39da3`; sibling `.opencode` dirt untouched.
Status snapshots and frozen core/config/custom-source manifest are under
`/tmp/opencode/go2jump-height-standing-fresh-20261203/`. An unrelated GPU
workload was present at preflight (RTX5090:3945MiB/62%utilization); do not infer
exclusive-GPU throughput. No other process was modified.

Approved fixed setup:

- Fresh actor/critic/optimizers; initial12sigma parameters1, no parent, no
  checkpoint restoration, no sigma intervention. Seed17, headless CUDA.
- Aligned `deploy_v1`:100Hz policy/control,200Hz physics,decimation2,
  simulation80/2 PD exception,95ms EMA once per policy action, previous applied
  residual observations,47actor/51critic/12actions,fixed2Hz oscillator.
  Physical deployment remains30/2 and is not authorized or calibrated here.
- Shared readiness / Extra4 / qualified landing stability now additionally
  requires strict `abs(root_z - 0.319) < 0.04`. Same other contact/motion
  thresholds, no separate height reward, no actor-height input, no automatic
  touchdown timer reset. Existing post-latch recovery semantics unchanged.
- Concave launch score `C(q)=2q-q*q`, best-progress accounting,
  simultaneous contact-and-body-velocity launch exit, valid-launch-qualified
  landing/recovery. Weights launch10/delay1.1/readiness1&5/touchdown stability5;
  all other reward weights unchanged. Full uniform0.45–0.65m goal range.
- One software command per physical training episode after0.3+U[0,1]s,
  independent of measured readiness; actor clock continuous until rearm.
- 2048worlds×32steps/world,65536transitions/update,.32s/world/buffer,
  minibatch32768,maxgrad24,physical discount horizons2.0/.4s,
  derived gamma.995/lambda.975.1000updates=65,536,000control transitions and
  131,072,000physics samples. Save every100; fixed1000 endpoint, not best-of-run.

Mechanism/prediction: the old objective admitted a quiet low crouch; the new
shared predicate cannot pay stable-hold/readiness/qualified-landing progress
for that posture. It may encourage nominal-height settling, but can also
increase sparse-reward difficulty. It does not prove posture discovery or
height tracking. Fresh initializations avoid silently changing old checkpoint
semantics. No matched fresh old-predicate control is authorized; historical
comparisons are descriptive, single-seed and unequal-history.

Verification before training: V33 gates passed2172default/52colocated/2real
Warp tests, scoped lint and wheel;64 unrelated existing whole-repo Ruff errors
remain. Reuse the already-tested fresh launcher, with explicit new-field
config checks and a new CPU2prepare-only audit. No extra PPO smoke budget.
Fresh run command, from product root with OMP/MKL threads1:

```bash
uv run --frozen python docs/plans/supplements/jump_controller/train_fresh_settling.py --run_name jump-v34-fresh-height-stability-20261203-a
```

Prespecified posttraining checks: audit1000vitals/model0 empty optimizers/sigma1,
finite initial/final checkpoint tensors and config/source hashes;100-update
reward/counter windows and final200 versus previous200 symmetric5% changes
(1e-5 denominator floor, zero landing unlearned). This is reporting, not an
extension authorization. Fixedcheckpoint1000 saved-config deterministic CPU
and Warp probes:16nominal replicas per0.45/0.50/0.55/0.60/0.65m,
fixed0.3s software trigger and read-only200Hz diagnostics. Keep every failure
denominator and separate physical hold, new-height-eligible hold, takeoff
qualification and recovered landing. Assess low posture, pretrigger motion
and posttouchdown support losses without equating force flags to commanded
rejumps. A bounded phase-resolved CPU replay at0.45/.55m may clarify commands.
100Hz sampled maxima are not true200Hz extrema; first scored apex is not
global trajectory peak; correlated nominal replicas are not robustness trials.

### Verification result — V34 real fresh CPU preparation

Command: frozen-uv `train_fresh_settling.py --prepare-only --device cpu
--num_envs 2 --run_name jump-v34-height-cpucheck-20261203-a`, OMP/MKL1.
Expectation: correct registered new height fields/full range/current weights,
fresh iteration0/no checkpoint or optimizer restore, empty optimizers/sigma1,
saved-config round-trip, exact observations/actions/selectors and truthful
CPU2geometry; no learning. Actual **PASS**. Artifact:
`logs/go2jump/Dec03_00-26-09_jump-v34-height-cpucheck-20261203-a/`.
Full metadata explicitly records height0.319/tolerance0.04, start0/final1000,
prepare-only, `checkpoint_loaded=false`, `optimizer_restored=false`.
Frozen core/config/custom-source SHA and `git diff --check` PASS.
Log `/tmp/opencode/go2jump-height-standing-fresh-20261203/prepare.log`;
metadata audit terminal output, source audit `source-check.log`.

The V33 full correctness gate remains current:2172default/52colocated/2Warp,
scoped lint/build PASS,64 unrelated full-Ruff baseline errors. No source
changes between that gate and training; only new execution docs/temp analysis.
The approved fresh1000 command above now runs once, logging to
`/tmp/opencode/go2jump-height-standing-fresh-20261203/training.log`.

### Verification result — V34 completed training and artifact audit

The approved command completed exactly1000 fresh updates; no continuation was
started. Run `logs/go2jump/Dec03_00-26-47_jump-v34-fresh-height-stability-20261203-a/`.
Fixed `model_1000.pt` SHA256:
`1772e2981639bfba026cf186c6fe340d49b1bebd5d5122e3eb75497c3f225850`.
Saved task source SHA256:
`9f8e18f4e2693426a9609b0e5ffc94fa327a9f15928350f4619388179adb18aa`.
Frozen core/config/custom-source checks and whitespace audit PASS.

Command: local `summarize_training.py <run>` under the V34 evidence root,
frozen uv/OMP/MKL1. Expectation:1000vitals/start0/final1000, new height config,
no restored checkpoint/optimizers, initial sigma1/empty optimizer states,
finite initial/final tensors and learner/task metrics, monotonic lifetime
counters, original geometry/weights. Actual **PASS**. Exactly65,536,000control
transitions and131,072,000physics samples. Initial actor and critic tensors
match historical V31model0 bitwise; this is an initialization control, not an
independent-seed causal or robustness study.

Episode-average records1–10 are undefined until the first finished episode;
990available episode means, while all1000task/learner records and counter
denominators are retained. Means below are episode-normalized logged rates,
not physical velocity, raw event counts or raw episodic return:

| Updates | Launch credit | TD stability | Qualified landing | Apex | Total |
|---|---:|---:|---:|---:|---:|
|1–100|3.44049|0.002153|0|0.55419|1.32019|
|101–200|3.11280|0.167185|0.000577|0.73056|2.34940|
|201–300|2.88929|0.658497|0.125035|0.72806|2.79626|
|301–400|3.18018|1.254242|0.505306|0.82022|4.03612|
|401–500|3.14830|1.452681|0.707657|0.88671|5.15432|
|501–600|3.07584|1.528631|0.733544|0.84108|5.25421|
|601–700|3.08676|1.569750|0.749661|0.81514|5.32100|
|701–800|3.13343|1.593950|0.768306|0.81905|5.42209|
|801–900|3.16372|1.600110|0.803991|0.88467|5.57709|
|901–1000|3.14636|1.633644|0.836247|0.88830|5.65855|

Generated lifetime counters: readiness progress1226.449917, completions0,
stable pretrigger physics samples95,586, accepted triggers205,029,
finished episodes203,776, legacy-named readiness deadlines108,574.
The last counter can include accepted aligned events lacking readiness; it
is **not** a count of readiness-gated command rejections. Final mean action
sigma0.198792905; per-action initial/final values remain in the summary JSON.

Reporting-only final200 versus preceding200 symmetric5%/1e-5 comparison:
launch3.110094→3.155038(D1.4245%), TD stability1.581850→1.616877(D2.1663%),
total5.371544→5.617821(D4.3838%) are flat by that convention. Qualified landing
0.758984→0.820119(D7.4545%) and apex0.817097→0.886486(D7.8274%) are still
changing; drift/tilt/torque/unsafe also change by more than5%, and readiness
progress decreases. Thus **not all reward terms are flat**. No additional
updates are authorized regardless of that result. Ready completion remains0.

Interpretation before physical probes: unlike V31fresh1000, this run has
substantial trained settling/landing credit. The hard height gate is active,
but logged reward cannot establish nominal posture, goal-specific takeoff,
indefinite standing or safe hardware use. Await the prespecified fixed1000
CPU/Warp probes and phase-resolved replay; no checkpoint cherry-picking.

Evidence: `/tmp/opencode/go2jump-height-standing-fresh-20261203/`:
`training.log`, `training-summary.json`, local audit script, frozen-source
manifest and `source-check.log`. Fixed endpoint command:

```bash
uv run --frozen python docs/plans/supplements/jump_controller/evaluate_checkpoint.py --load_run Dec03_00-26-47_jump-v34-fresh-height-stability-20261203-a --checkpoint 1000 --original_cfg --device <cuda:0|cpu> --seed 17 --replicas 16 --heights 0.45 0.50 0.55 0.60 0.65 --physics_diagnostics --output <V34-evidence>/eval-<warp|cpu>.json
```

All failures remain in the16-world denominators. The separate bounded32-world
CPU phase inspection uses0.45/.55m, saved same policy/config and read-only
200Hz hooks; force-support cycles alone are not classified as commanded
rejumps. Both evaluations run without learning or modifying policy inputs.

### Verification result — V34 fixed1000 height-stratified endpoints

The prespecified command completed CPU and Warp probes:16nominal replicas per
five heights, saved configs, seed17, deterministic mean inference, fixed0.3s
software trigger, read-only200Hz diagnostics. Local `compare_evaluation.py`
wrote `evaluation-summary.json`; checkpoint/task SHA, actual weights/new height
fields, selectors, every16-world denominator, trigger timing, qualified
payment/recovery and bounded-progress invariants **PASS**. No failure replacement.
Finished batch worlds can physically continue while others finish; recorded
snapshots/diagnostics are first-done truncated.

Both backends agree closely. All160trials accept, confirm flight, detect first
apex and touch down. No trigger/readiness failure, physical failure or
unfinished horizon. Each cell below is per backend, out of16:

| Goal(m) | Valid launch | Qualified landing/recovery | Deadline | Mean first apex(m), approx. |
|---|---:|---:|---:|---:|
|0.45|16|16|0|0.49575|
|0.50|16|16|0|0.49788|
|0.55|0|0|16|0.50038|
|0.60|0|0|16|0.50190|
|0.65|0|0|16|0.49676|

Total64low-goal **task-defined** recoveries and96higher-goal deadlines. First
scored peaks stay near0.50m, not full-range height tracking. All160earn full
Extra4 best fraction1/payment approximately5.000000477(float32 tolerance),
with height-inclusive stable holds approximately0.495/0.480/0.490/0.480/0.485s
by increasing goal. No ≥10ms post-touchdown force-threshold support loss is
measured; force flags alone cannot establish absence/presence of commanded
motion, which the bounded joint replay checks separately.

**Remaining gap:** every first-done body height is BELOW the height band.
Recovered0.45/0.50cases end near0.27284/0.27205m; higher cases near0.25281/
0.25270/0.25275m. All160final-height-in-band counts are0. The predicate blocks
NEW stable-hold credit outside its band, but historical best remains earned
and the existing landing latch/recovery does not require continued stability
or height. Therefore these recoveries are **not maintained nominal standing**.
This recovery behavior was deliberately unchanged in V33, not tightened
after observing results. Trace timing/posture interpretation follows separately.

Mean per-world active upward maxima sampled100Hz, ordered by increasing goal:
Warp1.87906/1.91262/1.91914/1.92575/1.90076m/s; CPU nearly identical. These are
not detachment velocities or true200Hz extrema. Common quadratic200Hz
sum-integral/sum-eligible-duration scores are approximately0.333632/0.309495/
0.036479/0.027390/0.021072; exposure sums2.880s for each low goal versus
47.919964s for each higher goal. Remaining height/occupancy/eligibility differ,
so do not equate these scores to a common amplitude measure. Eligible-only
mean absolute first-apex errors approximately0.04575/0.00212/0.04962/0.09810/
0.15324m; first scored apex is not necessarily global maximum. Posttouchdown
maximum upward-speed means approximately0.263–0.284m/s across cases.

Result: accounting/protocol **PASS**, temporary height-inclusive settling and
low-goal task recovery observed; persistent nominal posture/full-range height
accuracy **NOT MET**. One seed/correlated nominal replicas are not independent
reliability evidence. Simulation80/2 remains distinct from deployment30/2;
no hardware claim. Evidence: V34 `eval-{warp,cpu}.{json,log}`,
`evaluation-summary.json`, local scripts. An initial documentation patch
failed atomically on a wrapped anchor; corrected, no source/measurement change.
No additional training authorized; the remaining inspection is read-only.

### Verification result — V34 phase inspection and requested MP4

Read-only CPU32world-trials completed once (16each at0.45/0.55m), no rerolls,
saved same policy/config, seed17 and fixed0.3s command. Report:
`/tmp/opencode/go2jump-height-standing-fresh-20261203/motion-inspection/replay-v34-a/REPORT.md`.
Precommand hop peaks0.3839m at0.175s; all worlds are already descending at
trigger(z0.3077m,vz−1.1285m/s). Pretrigger trajectories match across goals;
this is not demonstrated command-initiated movement. First touchdown0.77s.
Full height-inclusive quiet hold lasts1.02–1.51s(0.45goal)/1.015–1.50s(0.55),
then exits the lower band at1.56/1.545s; finalz0.2728/0.2528m. Subsequent low
pose is asymmetric posture drift/settling, not quiet standing. No post-TD
≥10ms support loss or strong target+actual extension→loss association is
observed. Smaller upward motion lacks extension evidence. All32earn full
Extra4;16low-goal recoveries/16higher deadlines. Near-identical replicas are
not independent robustness samples. Protected325code/config/run hashes
unchanged; resources clean in git but outside that prepared manifest, so do
not claim every asset was separately hashed. First-done truncation/batch
finished-world stepping caveat retained.

User then requested an MP4. One deterministic CPU1/seed17/goal0.55trial,
no timer intervention/readiness fallback: fixed trigger0.30s, first scored
apex0.50038m/control-sampled global0.50036m, deadline3.00s after trigger,
finalz0.25281m; no valid launch/landing/recovery. Verified H264960×720,
50fps265frames5.30s including0.30pretrigger and two labeled frozen terminal
seconds, no postdone physics/reset. Setup-only scalar TypeError preserved;
no trial was run at that failure, one actual recording/no reroll. MP4/script/
metadata/provenance/log under V34 `video/`; source/config/checkpoint preserved.
V34 completed its exact1000fresh budget; subsequent V35 is new authorization.

## Exec — 2026-12-03 — phase edit (V35 — height-gated all-term continuation)

User requested MP4 plus1000-update blocks until ALL terms plateau, selected
**“10000total (Recommended)”**, then explicitly requested an MP4 at EVERY
1000checkpoint. This authorizes at most9000additional updates from V34model1000
to10000total, stop earlier on all-term flatness; not10000additional. No old
V32resume, source/reward/controller tuning, hardware, commit, archive or push.

Pinned parent: `Dec03_00-26-47_jump-v34-fresh-height-stability-20261203-a/model_1000.pt`,
SHA`1772e2981639bfba026cf186c6fe340d49b1bebd5d5122e3eb75497c3f225850`.
Each block restores/audits actor, critic and both optimizer trees; learned
sigma preserved and separate PPO adaptive LR scalar aligned to restored
actor optimizer. Fresh simulation/RNG/counters each block, not exact resumed
physics trajectory. Configs and parent snapshots remain immutable.

All V34 settings fixed: strict aligned standing height0.319±0.04m;47/51/12
inputs/critic/actions;100/200Hz, simulation80/2 versus unchanged physical
deployment30/2, EMA0.095s, previous applied residual, fixed2Hz phase,
one preparation0.3+U[0,1] readiness-independent command per episode, no
touchdown actor-time reset. Full0.45–0.65m command range; concave/best_progress/
contact_and_velocity/valid_launch; launch10/delay1.1/readiness1/5/TDstability5,
other weights fixed. Seed17/CUDA2048×32(.32s),65536transitions/update,
minibatch32768/maxgrad24/gamma0.995/lambda0.975, physical horizons2.0/0.4s,
save100.65,536,000control/131,072,000physics samples per1000-update block.

EXACT prior all-term rule: every configured ordinary AND terminal reward plus
total; final200updates versus preceding200 within each1000-row block. Signed
means P,L; change=abs(L−P)/max(abs(P),abs(L),1e−5). Stop iff EVERY change≤5%.
Both improvement and deterioration count as change; zero landing is flat but
UNLEARNED. Missing/inconsistent/nonfinite window data fails verification,
not permission to continue. Actual parent vitals are recomputed, not cached
decisions trusted. Hard10000cap sets eligibility0 even if not all flat.

Verification: new bounded study launcher/lineage/restoration/stop tests,
scoped style, full portable/colocated/realWarp/build, real CPUprepare before
training; no extra PPO smoke budget. Each completed block is artifact-audited,
fixed-endpoint CPU/Warp16replicas×fiveheights with physics diagnostics, then
one CPU1seed17/goal0.55MP4, same0.3pre+5post seconds/no intervention/firstdone
halt/labeledheldframe remainder. Do not confuse first/global apices or
task recovery with maintained nominal standing. Videos are inspections, not
an extra user-review pause unless the user requests one. Schedule next block
only if verified nonflat and belowcap. Same one-seed/correlatedreplica/100Hz
maxima/remaining-height-occupancy/exposure limitations apply. Flatness does
not prove good landing or physical maximum.

Baseline ongoing approved dirty tree preserved; branch`bh574/final/dev/jump`,
fiveahead/CORL aligned/sibling.opencode dirt untouched. Fresh snapshots and
frozen core/config/custom manifest:
`/tmp/opencode/go2jump-height-settling-plateau-20261203/`. No staging/revert.

### Verification result — V35 bounded launcher contracts

Implemented only new `train_height_settling_plateau.py` and
`test_go2jump_height_settling_plateau.py`; existing historical launchers,
evaluator, learning/controller/deployment sources remain unchanged. User-
requested delegate model `opencode-go/deepseek-v4.1-flash` used. Commands from
product root, frozen uv:

```bash
uv run --frozen python -m pytest tests/unit_tests/test_go2jump_height_settling_plateau.py -q
uv run --frozen python -m pytest tests/unit_tests/test_go2jump_fresh_settling.py tests/unit_tests/test_go2jump_settling_plateau.py tests/unit_tests/test_go2jump_all_reward_plateau.py tests/unit_tests/test_go2jump_followup.py tests/unit_tests/test_go2jump_standing_height.py -q
uv run --frozen ruff check docs/plans/supplements/jump_controller/train_height_settling_plateau.py tests/unit_tests/test_go2jump_height_settling_plateau.py
```

Expectation: separately pinned V34 root, explicit required height/trigger
fields, exact restored state/configuration, immutable snapshot and complete
actual reward windows, recursive lineage/nonflat checks not cached permits,
truthful CPUpreparation, fixed1000blocks and hard10000cap. Actual delegate
result: **68new tests +292relevant historical tests PASS; scoped format/Ruff
PASS**. Real pinned metadata also validated read-only; no delegate simulation,
training, build or git operations. Main source review confirms strict cap and
all-component rule; fresh worlds are not an exact simulator/RNG continuation.
Full gate/realCPU restoration follows before any training.

TEMP artifact auditor `summarize_block.py` under V35 evidence root independently
checks1000vitals, parent SHA/four initial state trees, finite tensors, preserved
settings/new height fields, monotonic counters, available episode-average
windows, exact recomputed persisted all-term decision and cap. TEMP endpoint
comparator retains all16failures/case and adds first-done height/band counts,
so task recovery cannot be conflated with maintained standing. Historical
analysis artifacts are not overwritten. Video CLI preparation is separate;
each actual checkpoint recording is one fixed trial, not a rerolled success.

### Verification result — V35 full gate and real CPU restoration

From product root, frozen uv/OMP/MKL1: scoped two-file format/Ruff, default
pytest, explicit `python -m pytest gym learning -q`, real legacy and aligned
jump Warp suites, wheel build, frozen existing-deployment source hashes,
and full-repository Ruff JSON. Actual **2240default tests PASS(106deselected),
52colocated PASS(9skipped/1deselected),2realWarp PASS, scoped style/build/source
preservation PASS**. Full Ruff exits1 on exactly64pre-existing errors confined
to untouched GPU supplement scripts; global lint is not clean. No unrelated
cleanup, hardware or extra PPO smoke. Logs under V35 evidence root:
`{ruff,unit,colocated,warp,build,deployment-source}.log`, `ruff-all.json`.

Real preparation command:

```bash
uv run --frozen python docs/plans/supplements/jump_controller/train_height_settling_plateau.py --parent-run Dec03_00-26-47_jump-v34-fresh-height-stability-20261203-a --checkpoint 1000 --parent-sha256 1772e2981639bfba026cf186c6fe340d49b1bebd5d5122e3eb75497c3f225850 --run-name jump-v35-prepare-20261203-a --prepare-only --device cpu --num-envs 2
```

Artifact `logs/go2jump/Dec03_01-14-19_jump-v35-prepare-20261203-a/` PASS:
all four exact restoration flags, strict height/config/source/snapshot/lineage
audits and additional1000budget1000→2000; no learning. Separate adaptive LR
scalar0.001 aligned to restored actor optimizer0.000045; critic0.001 unchanged,
sigma preserved. Actual2-world preparation geometry recorded, not the GPU
training geometry. Evidence `prepare.log` and branch metadata.

The authorized first training command is the same parent/checkpoint/SHA,
without prepare/device/world overrides and with unique run name
`jump-v35-height-settling2000-20261203-a`. Tee `stage2000-training.log` under
V35 evidence root. Next stage only after actual all-term nonflat verification,
fixed endpoint probes and its requested MP4; hard total10000 ceiling remains.

### Verification result — V35 updates1001–2000 and actual stop rule

Completed the approved first1000-update block with frozen uv/OMP/MKL1:

```bash
uv run --frozen python docs/plans/supplements/jump_controller/train_height_settling_plateau.py --parent-run Dec03_00-26-47_jump-v34-fresh-height-stability-20261203-a --checkpoint 1000 --parent-sha256 1772e2981639bfba026cf186c6fe340d49b1bebd5d5122e3eb75497c3f225850 --run-name jump-v35-height-settling2000-20261203-a
```

Run `logs/go2jump/Dec03_01-14-54_jump-v35-height-settling2000-20261203-a/`;
training log `stage2000-training.log` under V35 evidence root. All four initial
restoration flags are true. The adaptive scalar0.001 was aligned to restored
actor optimizer0.000045; critic0.001 unchanged, no sigma reset. Each block uses
65,536,000 new control transitions /131,072,000 physics samples. Independent
checkpoint/tensor audit and fixed2000 endpoint/video artifacts follow below.

Actual previous200(1601–1800) versus final200(1801–2000), signed means and
symmetric absolute relative changes with the approved1e-5 denominator floor:

| Term | Previous mean | Final mean | Change | Flat? |
|---|---:|---:|---:|---|
| Launch velocity |3.002033732|2.994645168|0.2461%|yes|
| Touchdown stability |1.491618293|1.479409041|0.8185%|yes|
| Qualified landing |0.575628371|0.575530505|0.0170%|yes|
| Total |5.031283617|5.026455096|0.0960%|yes|
| Drift cost |−0.070601845|−0.048212709|31.7118%|no, improves|
| Ready progress |0.000001809|0|18.0923%|no, decreases|
| Terminal unsafe |−0.088308708|−0.080401274|8.9543%|no, improves|
| Tilt cost |−0.007864972|−0.007036297|10.5363%|no, improves|
| Unsafe cost |−0.000232090|−0.000205968|11.2550%|no, improves|

All other components are flat, including ready completion0 (unlearned).
Persisted decision: `all_flat=false, plateau=false, continue=true,
eligible_extra_updates=1000, budget_exhausted=false`. Thus the unchanged rule
permits another block **after** endpoint verification and the requested MP4;
changes include deterioration as well as improvement, not just good trends.
The small ready-progress decrease is retained, not silently discarded.

100-update mean episode-normalized rates (not velocities, raw returns or event
counts; finite episode-average rows only) show no launch/landing breakthrough:

| Updates | Launch | TD stability | Landing | Apex | Total |
|---|---:|---:|---:|---:|---:|
|1001–1100|3.365922|1.586301|0.776837|0.969736|5.612432|
|1101–1200|3.084885|1.545316|0.698661|0.856984|5.231045|
|1201–1300|3.095109|1.604680|0.746236|0.868298|5.464167|
|1301–1400|3.090849|1.592003|0.718314|0.863285|5.436215|
|1401–1500|3.012466|1.566898|0.662483|0.836895|5.281531|
|1501–1600|3.024615|1.550262|0.628915|0.833802|5.220320|
|1601–1700|3.008642|1.512956|0.586077|0.801422|5.060819|
|1701–1800|2.995426|1.470281|0.565180|0.806328|5.001748|
|1801–1900|3.006094|1.475048|0.585144|0.797084|5.043302|
|1901–2000|2.983197|1.483770|0.565917|0.780734|5.009608|

Final lifetime generated counters within this fresh-world continuation:
ready progress1.6999999, completions0, stable pretrigger samples102,
accepted triggers199150, finished episodes197613, legacy-named readiness
deadlines132012. That last counter is **not** readiness-gated command rejection.
Final mean learned sigma0.1456931084. Counters restart at resume and are not
parent totals; reward rates depend on exposure and episode durations.

Fixed endpoint commands use `evaluate_checkpoint.py --checkpoint 2000
--original_cfg --device cuda:0|cpu --seed 17 --replicas 16 --heights 0.45 0.50
0.55 0.60 0.65 --physics_diagnostics`, plus the temporary generic recorder
at0.55m. Evidence `stage2000-summary.json`, `stage2000-eval-{warp,cpu}.{json,log}`,
`stage2000-evaluation-summary.json` and `video/stage2000/`. These probes do not
learn or alter actor inputs. Next training is conditional on completed audits,
not rounded stdout or a cached permit.

### Verification result — V35 checkpoint2000 artifacts, endpoints and MP4

Independent TEMP `summarize_block.py` PASS: exact four initial state trees equal
the unchanged parent; initial/final checkpoint tensors finite; all1000direct
task/learner records finite. Episode-average indices1–2 are undefined before
first finish, leaving998available episode means; counters retain all1000.
Checkpoint `model_2000.pt` SHA256:
`f1354fcd475952a68d7a15281d0bb0e0c9535117e6363835f707386571db9eb6`;
saved task source SHA256:
`9f8e18f4e2693426a9609b0e5ffc94fa327a9f15928350f4619388179adb18aa`.
Full metadata/config/height fields/weights/geometry/accounting and recomputed
persisted all-term decision match. Whole-block mean logged rates: launch
3.066120727, TD stability1.538656129, landing0.653128960, apex0.841199637,
total5.235364577. These are episode-normalized, not raw returns or velocities.

Commands: frozen uv/OMP/MKL1 `evaluate_checkpoint.py` with the exact run above,
`--checkpoint 2000 --original_cfg --device cuda:0|cpu --seed 17 --replicas 16
--heights 0.45 0.50 0.55 0.60 0.65 --physics_diagnostics`, followed by TEMP
`compare_block.py stage2000`. PASS preserves every16-world case denominator,
checkpoint/task/config/selector identity, accepted software-trigger timing,
qualified payment/recovery rules, null ineligible errors and payment bounds.

Both backends closely agree. All160accepted fixed0.300s command, confirmed
flight, first apex and touchdown; zero physical/trigger/readiness failure or
unfinished horizon. Perbackend/height:

| Goal m | Valid launch / landing / recovery | Deadline | Final body z m | In height band? |
|---|---|---:|---:|---|
|0.45|16 /16 /16|0|0.283361|16/16|
|0.50|16 /16 /16|0|0.281614|16/16|
|0.55|0 /0 /0|16|0.276802|0/16|
|0.60|0 /0 /0|16|0.276337|0/16|
|0.65|0 /0 /0|16|0.276113|0/16|

Thus64lower-goal task recoveries and96higher-goal deadlines, with no full-range
height tracking. First scored apices remain approximately0.494–0.497m,
regardless requested height. Eligible-only mean absolute first-apex errors
are approximately0.045362/0.003478/0.052738/0.102570/0.155684m byheight.
All160earned full Extra4 fraction1 and payment≈5.000000477 (float32 tolerance),
with continuous physical height-inclusive stable holds≈0.540–0.555s; no
post-touchdown≥10ms force-threshold support-loss episodes. Low-goal first-done
heights now lie just inside the strict band, unlike parent1000, but are near
its lower edge; first-done recovery is not indefinite nominal standing.

Mean perworld active upward maxima sampled100Hz, all16/case, Warp/CPU nearly
identical:1.855687/1.863172/1.870832/1.873504/1.857033m/s bygoal. These are not
release velocities or true200Hz extrema. Raw common quadratic200Hz score
(sum integral /sum eligible duration)≈0.347496/0.318519/0.035080/0.026132/0.020641;
durations3.04replica-seconds for each lowgoal versus47.919964 for each highgoal.
Different remaining height/occupancy/exposure prevents direct amplitude or
cross-case superiority claims. Post-TD max upward means≈0.441–0.497m/s; absent
support-loss flags alone do not classify commanded motion. One training seed,
correlated nominal replicas, no robustness/hardware/indefinite-recovery claim.

MP4 setup initially failed at import phase with `No module named
'evaluate_checkpoint'`, before environment/physics/trigger/frames. Preserved
`video/stage2000/` and `stage2000-video.log`. Corrected ONLY the TEMP generic
recorder's import paths to product root and evaluator directory; no product or
controller change and no completed-trial reroll. One actual recording in
`video/stage2000-b/`, log `stage2000-video-rerun.log`: deterministicCPU1/seed17,
goal0.55, accepted fixed0.30s independently of readiness, no actor timer input
intervention. Verified5.30s/265frames/50fps/960×720/H264. First scored peak
0.497262m; control-sampled global peak0.497175m. Event deadline3.00s after
trigger, finalheight0.276802m, no qualification/landing/recovery; last2.00s
explicitly held terminal scene, no reset or post-done physics. Protected hashes
unchanged. File:
`Dec03_01-14-54_jump-v35-height-settling2000-20261203-a_ckpt2000_goal0.55.mp4`.

Artifact/evaluation/video verification **PASS**; maintained standing and
high-goal recovery remain unproven. Actual rule is nonflat, so user-authorized
next1000updates2001–3000 may proceed unchanged, not a reward/controller tune.
Evidence root `/tmp/opencode/go2jump-height-settling-plateau-20261203/`, prefixes
`stage2000-{summary.json,eval-*,evaluation-summary.json}`, video directory above.
No hardware, new commit, archive or extension beyond total10000 authorized.

Next command, frozen uv/OMP/MKL1:

```bash
uv run --frozen python docs/plans/supplements/jump_controller/train_height_settling_plateau.py --parent-run Dec03_01-14-54_jump-v35-height-settling2000-20261203-a --checkpoint 2000 --parent-sha256 f1354fcd475952a68d7a15281d0bb0e0c9535117e6363835f707386571db9eb6 --run-name jump-v35-height-settling3000-20261203-a
```

Tee `stage3000-training.log`; next endpoint receives the same fixed five-height
CPU/Warp checks, all-component decision and requested0.55m MP4 before proceeding.

### Verification result — V35 checkpoint3000 training and decision

Command: the approved continuation above, frozen uv/OMP/MKL1, tee
`stage3000-training.log`. Expected1000 additional updates2001–3000, unchanged
configuration, actual all-component decision and no next block until endpoint
artifact/physics/video checks complete. Actual1000 records completed. Run
`logs/go2jump/Dec03_01-46-23_jump-v35-height-settling3000-20261203-a/`,
`model_3000.pt` SHA256
`02c4e39429e88e9d94352e1fdb5af10eaa27ea3bd15bbd7d3876e905291226f8`.
Metadata reports all four actor/critic/optimizer restoration flags true;
independent saved-initial/final tensor and source audits accompany the endpoint
summary. Final mean sigma0.1465432495; no sigma intervention. Per-block budget
65,536,000 new control transitions/131,072,000 physics samples.

Mean logged rates by100-update window (episode-normalized, not physical
velocities, raw returns or event counts):

| Updates | Launch | TD stability | Qualified landing | Apex | Total |
|---|---:|---:|---:|---:|---:|
|2001–2100|3.090726276|1.450635699|0.635170321|0.857788841|5.186993341|
|2101–2200|2.977229221|1.434213688|0.542052433|0.815288666|4.952431340|
|2201–2300|2.978078551|1.427677482|0.536629558|0.815638897|4.931026363|
|2301–2400|2.949252076|1.403524141|0.514226764|0.819297959|4.858360572|
|2401–2500|2.975175197|1.436634101|0.550146410|0.833292453|4.986669598|
|2501–2600|2.984147153|1.421268699|0.528722821|0.814226636|4.900276637|
|2601–2700|2.971238165|1.413295274|0.523543033|0.808680947|4.872712226|
|2701–2800|2.956919549|1.407534989|0.503659077|0.787798907|4.798813405|
|2801–2900|2.979707620|1.415684321|0.516430945|0.789535155|4.843524809|
|2901–3000|2.979058669|1.373029842|0.482519189|0.791425607|4.716384902|

Actual signed previous200(2601–2800)/final200(2801–3000) decision:

| Component | Previous mean | Last mean | Symmetric change | Flat? |
|---|---:|---:|---:|---|
|Terminal unsafe|−0.1345796527|−0.1607760270|16.2937% worse|No|
|Tilt|−0.0057848053|−0.0072216255|19.8961% worse|No|
|Unsafe|−0.0001385733|−0.0001088082|21.4797% better|No|
|Launch|2.9640788567|2.9793831444|0.5137%|Yes|
|TD stability|1.4104151314|1.3943570817|1.1385%|Yes|
|Qualified landing|0.5136010548|0.4994750667|2.7504%|Yes|
|Total|4.8357628155|4.7799548554|1.1541%|Yes|

All other configured ordinary/terminal components are flat, including both
zero readiness terms (not proof readiness learned). Exact rule unchanged:
changes in either direction count. Persisted `all_flat=false,plateau=false,
continue=true,eligible_extra_updates=1000,budget_exhausted=false`. This permits
another block under the existing authorization only after current endpoint
checks; it does not indicate that every nonflat term improved. No tuning or
training beyond total10000 is authorized.

Posttraining commands: local `summarize_block.py <run>` writes
`stage3000-summary.json`; fixed3000 evaluator with `--original_cfg --seed 17
--replicas 16 --heights 0.45 0.50 0.55 0.60 0.65 --physics_diagnostics` on
`cuda:0` and `cpu`, then `compare_block.py stage3000`. Requested single CPU1
goal0.55 MP4 uses TEMP `video-tools/record_checkpoint_video.py --load_run <run>
--checkpoint 3000 --outputroot <evidence>/video/stage3000 --goal_height 0.55`.
Evidence root remains `/tmp/opencode/go2jump-height-settling-plateau-20261203/`,
prefix `stage3000-`; recording halts at first done and labels any held remainder.
Endpoint results follow after those checks finish. No hardware/commit/archive.

### Verification result — V35 checkpoint3000 endpoint and MP4

Commands above completed: independent `summarize_block.py`, both fixed3000
five-height CPU/Warp evaluations and `compare_block.py stage3000` **PASS**.
Exact four initial state trees match unchanged parent; initial/final checkpoint
tensors finite; checkpoint/task/config/selector/height/payment invariants pass.
Checkpoint SHA `02c4e39429e88e9d94352e1fdb5af10eaa27ea3bd15bbd7d3876e905291226f8`,
task SHA `9f8e18f4e2693426a9609b0e5ffc94fa327a9f15928350f4619388179adb18aa`.

All160 nominal trials accepted at0.300s, confirmed flight/apex/touchdown; no
physical/trigger/readiness failure or unfinished horizon. Per backend16/trial:

| Goal m | Valid launch / landing / recovery | Deadline | Mean final body height m |
|---|---|---:|---:|
|0.45|16 / 16 / 16|0|0.277955|
|0.50|16 / 16 / 16|0|0.277011|
|0.55|0 / 0 / 0|16|0.250636|
|0.60|0 / 0 / 0|16|0.250226|
|0.65|0 / 0 / 0|16|0.249688|

CPU/Warp agree to displayed height precision. All160 first-done heights are
outside strict standing band(0.279,0.359), including task-defined recoveries;
unlike checkpoint2000's lower-goal endpoints, they no longer finish inside it.
The shared predicate guards new hold credit, not continued height after the
historical completion latch. This remains a maintained-posture limitation, not
evidence that the predicate or returned success should be silently redefined.

Every trial earned full Extra4 best fraction1/payment≈5.000000477 within float32
tolerance, with maximum continuous height-inclusive physical stable holds
0.570/0.540/0.530/0.510/0.465s by goal. No post-TD≥10ms threshold-support-loss
episodes. Force-cycle absence alone is not a joint-command/motion classification.
Mean per-world100Hz active-upward maxima Warp1.833834/1.867382/1.873730/1.870848/
1.907155m/s, CPU nearly identical. First-apex absolute errors≈0.045422/0.001558/
0.047590/0.098776/0.145515m; first apices near0.50m, not full-range tracking.
Common unweighted quadratic200Hz integral/summed eligible duration Warp
0.326631/0.305118/0.036972/0.026871/0.022216; durations3.20replica-s low goals
versus47.919964 high. Exposure/remaining height/occupancy prevent direct amplitude
or cross-case superiority claims. All16 outcomes remain in each denominator;
one training seed/correlated replicas,100Hz maxima not true200Hz extrema,
first-scored apex not global maximum, no hardware/robustness/indefinite stand proof.

One requested CPU1 goal0.55 recording completed, no setup failure/reroll:
`video/stage3000/Dec03_01-46-23_jump-v35-height-settling3000-20261203-a_ckpt3000_goal0.55.mp4`.
H264/960×720/50fps/265frames/5.30s verified. Accepted0.30s independent of ready,
no actor-input intervention. First-scored peak0.502410m;100Hz global sample
0.502351m. No selected qualification/landing/recovery; event deadline3s after
trigger, finalheight0.250636m. Terminal scene held and labeled2s, no reset or
post-done physics; protected hashes unchanged. Actual video/provenance/trace/log
retained, not committed. Summary/evaluation evidence `stage3000-*` in V35 root.

Artifact/physics/video verification **PASS**; maintained standing and higher-goal
recovery remain absent. All-term decision remains nonflat, including worsening
terminal-contact/tilt costs, so another unchanged block is permitted by the
approved rule (not a claim of uniform improvement). Next command frozen uv/OMP/MKL1:

```bash
uv run --frozen python docs/plans/supplements/jump_controller/train_height_settling_plateau.py --parent-run Dec03_01-46-23_jump-v35-height-settling3000-20261203-a --checkpoint 3000 --parent-sha256 02c4e39429e88e9d94352e1fdb5af10eaa27ea3bd15bbd7d3876e905291226f8 --run-name jump-v35-height-settling4000-20261203-a
```

Tee `stage4000-training.log`. Same audit/five-height CPU/Warp protocol and MP4 at
4000; no tuning or permission beyond total10000, no hardware/commit/archive.

### Verification result — V35 checkpoint4000 training and all-term check

The preceding command completed exactly1000 additional updates3001–4000.
Run `logs/go2jump/Dec03_02-16-42_jump-v35-height-settling4000-20261203-a/`,
model4000 SHA256 `8db56c6de06b9ea644a6684907f279f9bb0dbb3e70ba55b55b7730dfb9305fa0`.
All four startup restoration flags are true; no sigma intervention or setting
changes. Each block adds65536000 control transitions/131072000 physics steps.

Expectation: recompute the approved complete component/terminal/total rule from
1000 actual vitals rows, rather than rounded stdout. Previous200 means are
iterations3601–3800; final200 are3801–4000. Actual **NOT all flat**:

| Component | Previous mean | Final mean | Symmetric change | Interpretation |
|---|---:|---:|---:|---|
| drift | -0.057504228 | -0.063284094 | 9.1332% | nonflat, worse |
| terminal unsafe | -0.150991630 | -0.114044380 | 24.4697% | nonflat, less negative |
| tilt | -0.012961322 | -0.011865904 | 8.4514% | nonflat, less negative |
| unsafe | -0.0000966454 | -0.0001165060 | 17.0468% | nonflat, worse |
| launch | 2.987023627 | 2.957992233 | 0.9719% | flat |
| touchdown stability | 1.382379932 | 1.399592116 | 1.2298% | flat |
| qualified landing | 0.517403435 | 0.521272273 | 0.7422% | flat |
| total | 4.797288380 | 4.787347271 | 0.2072% | flat |

All remaining terms are flat. Zero readiness completion is not learned readiness.
Persisted decision: `all_flat=false`, `continue=true`, `eligible_extra_updates=1000`,
`budget_exhausted=false`. Deterioration also counts as change under the fixed rule;
nonflat does not mean uniformly improving. Endpoint and MP4 checks run before
scheduling any next block. No new budget beyond total10000.

| Actual update window | Launch | TD stability | Qualified landing | Apex | Total |
|---|---:|---:|---:|---:|---:|
| 3001–3100 | 3.236215 | 1.383983 | 0.587005 | 0.925813 | 5.112047 |
| 3101–3200 | 2.981198 | 1.379265 | 0.479530 | 0.787880 | 4.718781 |
| 3201–3300 | 2.984643 | 1.376546 | 0.493512 | 0.804332 | 4.748647 |
| 3301–3400 | 2.984585 | 1.388877 | 0.504860 | 0.804152 | 4.794938 |
| 3401–3500 | 2.972968 | 1.409683 | 0.526273 | 0.808316 | 4.855300 |
| 3501–3600 | 2.952354 | 1.399380 | 0.516715 | 0.796045 | 4.800610 |
| 3601–3700 | 2.988305 | 1.376710 | 0.512411 | 0.807476 | 4.783538 |
| 3701–3800 | 2.985743 | 1.388050 | 0.522396 | 0.809887 | 4.811039 |
| 3801–3900 | 2.961733 | 1.395604 | 0.518897 | 0.778527 | 4.782568 |
| 3901–4000 | 2.954251 | 1.403581 | 0.523647 | 0.772047 | 4.792127 |

These are available episode-normalized reward means, not physical velocities,
raw returns or event counts. Relative episode-average records1–2 are undefined
before first finished episode; first table row uses98 available records and all
later rows100. Direct counters/transition denominators retain all1000 updates.
Evidence `stage4000-training.log`, run-local `all_reward_plateau_decision.json`,
independent `stage4000-summary.json` and fixed4000 CPU/Warp/MP4 artifacts in V35
evidence root. Artifact/restoration and physical results are recorded next;
rounded stdout or these training rates alone do not establish safe standing.

### Verification result — V35 checkpoint4000 physical endpoint and MP4

Commands: local `summarize_block.py <run>`; evaluator fixed4000, original configs,
seed17,16 replicas at0.45/0.50/0.55/0.60/0.65m with `--physics_diagnostics`, CPU and
Warp; `compare_block.py stage4000`; one generic recorder CPU1 goal0.55 invocation.
Expectation: retain all failure denominators, verify artifact/config/accounting,
and independently record actual landing posture rather than infer it from rewards.

Actual artifact verification **PASS**: exact four initial trees equal unchanged
parent, initial/final tensors finite, checkpoint SHA above, task SHA
`9f8e18f4e2693426a9609b0e5ffc94fa327a9f15928350f4619388179adb18aa`.
All160 trials accepted fixed0.300s command, flight/apex/touchdown; no physical,
trigger/readiness failures or unfinished horizon. CPU/Warp agree on all outcomes:

| Goal m | Valid launch / recovery, each backend | Deadline, each backend | Mean final body z m | Final in band, each backend |
|---|---:|---:|---:|---:|
| 0.45 | 16 / 16 | 0 | 0.283381 | 16 |
| 0.50 | 16 / 16 | 0 | 0.282282 | 16 |
| 0.55 | 0 / 0 | 16 | 0.268612 | 0 |
| 0.60 | 0 / 0 | 16 | 0.268314–0.268336 | 0 |
| 0.65 | 0 / 0 | 16 | 0.268050 | 0 |

All trials earned full bounded Extra4 credit (about5.000000477 with float32
tolerance), physical height-inclusive stable holds about0.705/0.705/0.845/0.850/
0.820s by goal, and zero post-touchdown≥10ms threshold-support-loss episodes.
Lower-goal first-done heights return inside the band, near its bottom; this is not
evidence of indefinite nominal standing. Higher-goal quiet intervals still precede
unqualified deadlines and final heights outside the band. Historical best/latch
semantics remain unchanged. First scored apices remain approximately0.505–0.507m
across commands, not full-range height tracking.

Mean active upward maxima sampled100Hz: Warp1.920344/1.926283/1.932746/1.938568/
1.944488m/s, CPU nearly identical. Common raw quadratic200Hz integral divided by
eligible launch duration: about0.289867/0.266058/0.038882/0.028894/0.023299.
Duration summed over16 is3.200000replica-seconds at low goals versus47.919964 at
higher goals. These differing exposures, remaining height and occupancy prevent
interpreting normalized scores as proportionate impulse or amplitude. Sampled
maxima are not true physics extrema/release speeds; first apex is not global peak.
One training seed/correlated nominal replicas do not establish robust hardware
safety or a causal comparison. No new joint-command motion classification.

Requested MP4 succeeded once, no setup failure or reroll:
`video/stage4000/Dec03_02-16-42_jump-v35-height-settling4000-20261203-a_ckpt4000_goal0.55.mp4`.
H264960×720/50fps/265frames/5.30s, policy-only fixed0.30s trigger, no timer-input
intervention. First scored/control-sampled peak0.505300m; deadline3.00s after
trigger, finalz0.268612m, no launch qualification/landing/recovery. Final2s scene
held and labeled; no reset or post-done physics, protected hashes unchanged.
Evidence `stage4000-{summary,evaluation-summary}.json`, both eval JSON/logs,
`stage4000-video.log` and adjacent video metadata/provenance. All comparator
payment/height/qualification invariants pass. Artifact/physics/video **PASS**;
maintained nominal standing and higher-target recovery remain absent.

Not all terms are flat, so next unchanged authorized block4001–5000 may proceed:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python docs/plans/supplements/jump_controller/train_height_settling_plateau.py --parent-run Dec03_02-16-42_jump-v35-height-settling4000-20261203-a --checkpoint 4000 --parent-sha256 8db56c6de06b9ea644a6684907f279f9bb0dbb3e70ba55b55b7730dfb9305fa0 --run-name jump-v35-height-settling5000-20261203-a
```

Tee `stage5000-training.log`; same artifact audit, all-term decision, five-height
CPU/Warp endpoint and requested MP4 before another block. Hard total10000;
no tuning, hardware, commit or archive.

### Verification result — V35 checkpoint5000 — 2026-12-03

Commands: authorized block4001–5000 above; local `summarize_block.py <run>`;
fixed5000 evaluator with original configs, seed17,16 replicas per height
0.45/0.50/0.55/0.60/0.65m on CPU and Warp, `--physics_diagnostics`;
`compare_block.py stage5000`; single CPU1 goal0.55 recorder invocation.
Expectation: exact parent restoration, finite tensors/data, unchanged runtime,
recomputed all-term plateau decision and complete physical/video evidence.
Actual artifact/protocol verification **PASS**, not a full-range task-success claim.
Run `Dec03_02-47-54_jump-v35-height-settling5000-20261203-a`, checkpoint SHA256
`1363b2a4021c6a2d5651b0cba3641c7040bfdbbe0849d480fbed693386d8ba5f`;
parent4000 SHA and frozen task SHA remain as above. Four restored state trees
match parent exactly; all tensors finite. Actor LR scalar aligned to restored
0.00002; critic LR0.001. Same2048×32 geometry,65,536,000 control transitions,
131,072,000 physics samples; startup episode means1–2 undefined,998 finite means,
all1000 updates retained in counter/transition denominators.

Previous200(4601–4800) versus last200(4801–5000), unrounded data in
`stage5000-summary.json` and run-local `all_reward_plateau_decision.json`:

| Reward | Previous | Last | Relative change % | Flat |
|---|---:|---:|---:|---|
| action change | -0.0000838083 | -0.0000843953 | 0.6955 | yes |
| apex | 0.769226 | 0.784825 | 1.9876 | yes |
| drift | -0.0990093 | -0.0933439 | 5.7220 | no |
| landing | 0.581046 | 0.593964 | 2.1749 | yes |
| launch delay | -0.601628 | -0.593713 | 1.3156 | yes |
| launch velocity | 2.901568 | 2.901949 | 0.0131 | yes |
| postmotion | -0.0636082 | -0.0649370 | 2.0462 | yes |
| ready completion | 0 | 0 | 0 | yes, unlearned |
| ready progress | 0 | 0 | 0 | yes, unlearned |
| terminal unsafe | -0.0833391 | -0.0835100 | 0.2046 | yes |
| tilt | -0.0130187 | -0.0139849 | 6.9094 | no |
| torque | -0.000782381 | -0.000813033 | 3.7701 | yes |
| touchdown stability | 1.428655 | 1.431832 | 0.2219 | yes |
| unsafe | -0.000248302 | -0.000266679 | 6.8910 | no |
| total | 4.818775 | 4.861916 | 0.8873 | yes |

These are episode-normalized training reward rates, not physical measurements.
Decision independently agrees: all_flat=false, continue=true,
eligible_extra_updates=1000, budget_exhausted=false. Drift improves, tilt/unsafe
worsen; deterioration also prevents plateau under the approved symmetric rule.

All160 accepted fixed0.30s trigger, confirmed flight and touched down; no physical,
readiness/trigger failures or unfinished horizon. Both backends agree:

| Goal m | Valid launch / recovery, each backend | Deadline, each backend | Mean final z m | In-band, each backend |
|---|---:|---:|---:|---:|
| 0.45 | 16 / 16 | 0 | 0.285692 | 16 |
| 0.50 | 16 / 16 | 0 | 0.286869–0.286895 | 16 |
| 0.55 | 0 / 0 | 16 | 0.295462 | 16 |
| 0.60 | 0 / 0 | 16 | 0.296874 | 16 |
| 0.65 | 0 / 0 | 16 | 0.296969 | 16 |

All earn full bounded Extra4 credit≈5.000000477 and temporary uninterrupted
height-inclusive physical holds≈0.700/0.704–0.705/0.720/0.725/0.635s. Unlike4000,
all160 have one post-touchdown≥10ms threshold-support-loss episode. None records
a task-defined apex (eligible apex count0); first-flight tracking and later
motion must not be conflated. Task code `go2jump.py:573–607` gates peak/apex on
`~touchdown`; once first touchdown latches, later flight cannot update that first
flight apex. Support-loss diagnostics alone do not classify joint-command intent.
Final heights now in band do not prove indefinite maintained standing, requested
height tracking or hardware safety. One training seed/correlated nominal trials.

Warp100Hz active upward maxima1.974389/2.002897/1.981748/2.015219/2.020398m/s;
CPU agrees closely. Raw quadratic200Hz integral/eligible duration≈0.299026/
0.282901/0.044096/0.032985/0.026399; summed durations3.440000 replica-s at low
goals versus47.919964 at high goals. Different exposure/remaining height prevents
reading these as proportional impulse/amplitude or causal superiority.

MP4 (one actual trial, no reroll):
`video/stage5000/Dec03_02-47-54_jump-v35-height-settling5000-20261203-a_ckpt5000_goal0.55.mp4`
under `/tmp/opencode/go2jump-height-settling-plateau-20261203/`.
H264960×720,50fps,265frames/5.30s; mean policy, seed17, fixed0.30s trigger,
no readiness fallback/timer intervention. Global control-sampled peak0.514469m
at0.69s after reset; retained task peak0.327236m. Recorder's field named
`first_scored_apex_m` is this peak tracker, **not a detected/scored apex here**.
Deadline3s after trigger, finalz0.295462m; no qualification/landing/recovery.
Last2s held/labeled, no post-done physics/reset; protected hashes unchanged.
Evidence `stage5000-{summary,evaluation-summary}.json`, both eval JSON/logs,
training/video logs and video-adjacent trace/provenance. All comparator payment,
height and qualification invariants pass. No tuning or source changes.

Nonflat and below cap: proceed only with unchanged block5001–6000:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python docs/plans/supplements/jump_controller/train_height_settling_plateau.py --parent-run Dec03_02-47-54_jump-v35-height-settling5000-20261203-a --checkpoint 5000 --parent-sha256 1363b2a4021c6a2d5651b0cba3641c7040bfdbbe0849d480fbed693386d8ba5f --run-name jump-v35-height-settling6000-20261203-a
```

Tee `stage6000-training.log`; audit, fixed five-height CPU/Warp endpoint and MP4
before another block. Stop at all-term plateau or total10000, whichever first.

### Verification result — V35 checkpoint6000 — 2026-12-03

Command: unchanged launcher above, then `summarize_block.py <run>`, saved-config
`evaluate_checkpoint.py --checkpoint 6000 --original_cfg --device cuda:0|cpu
--seed 17 --replicas 16 --heights 0.45 0.50 0.55 0.60 0.65
--physics_diagnostics`, `compare_block.py stage6000`, and temporary recorder
`--load_run <run> --checkpoint 6000 --outputroot <evidence>/video/stage6000
--goal_height 0.55`. Expectation: immutable lineage, finite complete budget,
independent all-term decision, fixed endpoint accounting and single-trial MP4.
Actual: artifact/protocol **PASS**, not full-range task success.

Run `Dec03_03-20-01_jump-v35-height-settling6000-20261203-a`, updates5001–6000.
Checkpoint SHA256 `68bc5f242dd2c7e6819b06c9724cc2efedae95e375053b97406cc8aa69dc006c`;
parent5000 `1363b2a4021c6a2d5651b0cba3641c7040bfdbbe0849d480fbed693386d8ba5f`.
Task source `9f8e18f4e2693426a9609b0e5ffc94fa327a9f15928350f4619388179adb18aa`.
Four initial state trees exactly match parent; tensors finite; restored actor LR
scalar0.00002, critic0.001. Unchanged2048×32 geometry/65536transitions per update,
32768minibatch/maxgrad24:65536000control transitions/131072000physics samples.
Only startup episode averages1–2 undefined;998valid averages,1000counter rows.
Fresh simulator/RNG/counters, not exact resumed physics trajectory.

Independent previous200(5601–5800)/last200(5801–6000) reward-rate means:

| Term | Previous | Last | Relative change | Flat |
|---|---:|---:|---:|---|
| action change | -0.0000911675684983 | -0.0000934218818657 | 2.413046% | yes |
| apex | 0.777239492238 | 0.795117281973 | 2.248447% | yes |
| drift | -0.090861806460 | -0.085176390931 | 6.257212% | no |
| landing | 0.574621342272 | 0.602693949193 | 4.657854% | yes |
| launch delay | -0.602760680020 | -0.589964355081 | 2.122953% | yes |
| launch velocity | 2.877648825645 | 2.908931226730 | 1.075392% | yes |
| postmotion | -0.068760247491 | -0.070822045766 | 2.911238% | yes |
| ready completion | 0 | 0 | 0% | yes/unlearned |
| ready progress | 0.0000294798829600 | 0.0000223336134150 | 24.241173% | no |
| terminal unsafe | -0.086961086635 | -0.080032126899 | 7.967885% | no |
| tilt | -0.021481680507 | -0.022971762512 | 6.486581% | no |
| torque | -0.000918079385 | -0.000926668530 | 0.926884% | yes |
| touchdown stability | 1.431964322329 | 1.447954201698 | 1.104308% | yes |
| unsafe | -0.000335491698 | -0.000336757247 | 0.375805% | yes |
| total | 4.789331898689 | 4.904394152164 | 2.346105% | yes |

Rule unchanged: abs delta/max(abs means,1e-5)≤5%, every ordinary/terminal/total
term. Drift and terminal unsafe improve; readiness progress and tilt worsen.
Decision `all_flat=false, continue=true, eligible_extra_updates=1000,
budget_exhausted=false`. Readiness completion remains unlearned; small readiness
progress still exceeds denominator floor. Total flat alone does not permit stop.

Both backends,16replicas/goal: .45/.50 each16valid launch/landing/task recovery;
.55/.60/.65 each0qualification/recovery,16deadlines. All160trigger/confirm flight/
touch down; no detected/eligible apex, physical/readiness/trigger failures or
unfinished horizons. All160have one post-touchdown≥10ms threshold-support-loss
episode; this is not a commanded-rejump classification. Every trial earns full
Extra4≈5.000000477; physical uninterrupted stable holds by goal≈.700/.705/.700/
.735/.735s. Final heights by goal≈.291866/.291638/.259592/.258189/.256636m:
64low-goal endpoints in strict(.279,.359)band,96high-goal endpoints outside.
Temporary bounded payment and task recovery do not establish maintained standing.

Warp100Hz active upward maxima1.903293/1.906673/1.919586/1.943018/1.939180m/s;
CPU closely agrees. Raw quadratic200Hz integral/eligible duration≈.275124/.252963/
.035606/.028223/.022564; summed duration3.200000replica-s lowgoals versus
47.919964high. Different exposure/remaining heights preclude impulse/amplitude or
causal superiority claims;100Hzmaxima are not true200Hzextrema.

MP4 `video/stage6000/Dec03_03-20-01_jump-v35-height-settling6000-20261203-a_ckpt6000_goal0.55.mp4`
under `/tmp/opencode/go2jump-height-settling-plateau-20261203/`: one CPU1 mean-policy
seed17 trial, no reroll, fixed readiness-independent.30s trigger, no timer
intervention/fallback. H264960×720/50fps/265frames/5.30s. Global100Hzpeak
.494507968426m at.67s after reset; retained task peak.308497548103m, **not a
detected/scored apex** despite recorder field `first_scored_apex_m`. First-flight
confirmed z.302325338125m; deadline3s after trigger, finalz.259591966867m outside
band; no launchcomplete/landing/recovery.99strictly-postdone frames plus boundary
100≈2s labeled held still; no reset/postdone physics. Protected hashes unchanged,
docs unchanged during recording. One seed/correlated nominal trials, no robustness
or hardware safety proof; deployment unchanged.

Log location: evidence root above, `stage6000-training.log`,
`stage6000-summary.json`, `stage6000-eval-{warp,cpu}.{json,log}`,
`stage6000-evaluation-summary.json`, `stage6000-video.log`, video-adjacent trace/
provenance. Comparator height/payment/qualification invariants pass.

Approved nonflat continuation: exactly unchanged6001–7000, then audit/endpoints/
MP4 before any next block. No reward/controller/source tuning or commit/archive.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python docs/plans/supplements/jump_controller/train_height_settling_plateau.py --parent-run Dec03_03-20-01_jump-v35-height-settling6000-20261203-a --checkpoint 6000 --parent-sha256 68bc5f242dd2c7e6819b06c9724cc2efedae95e375053b97406cc8aa69dc006c --run-name jump-v35-height-settling7000-20261203-a
```

Tee `stage7000-training.log`; stop on all-term plateau or total10000.

### Verification result — V35 checkpoint7000 — 2026-12-03

Command: unchanged launcher above; `summarize_block.py <run>`; saved-config
`evaluate_checkpoint.py --checkpoint 7000 --original_cfg --device cuda:0|cpu
--seed 17 --replicas 16 --heights 0.45 0.50 0.55 0.60 0.65
--physics_diagnostics`; `compare_block.py stage7000`; temporary recorder
`--load_run <run> --checkpoint 7000 --outputroot <evidence>/video/stage7000
--goal_height 0.55`. Expectation: immutable finite lineage/budget, independently
recomputed all-term decision, fixed endpoint accounting, one MP4. Actual:
artifact/protocol **PASS**, not full-range task success.

Run `Dec03_03-50-55_jump-v35-height-settling7000-20261203-a`, updates6001–7000.
Checkpoint SHA256 `b152706bdecee440824f691cbba5f916d889026f39b21cdc2f45a5afd4f1a50d`;
parent6000 `68bc5f242dd2c7e6819b06c9724cc2efedae95e375053b97406cc8aa69dc006c`.
Task source `9f8e18f4e2693426a9609b0e5ffc94fa327a9f15928350f4619388179adb18aa`.
Four initial state trees exactly parent; tensors finite; actor adaptive scalar
aligned restored0.00002, critic0.001. Unchanged2048×32/.32s geometry,
65536transitions/update,32768minibatch/maxgrad24:65536000control transitions/
131072000physics samples. This block startup episode averages1–3 undefined,
997valid averages; all1000updates retained for transition/counter denominators.
Fresh physics/RNG/counters, not exact resumed simulator trajectory.

Previous200(6601–6800)/last200(6801–7000), episode-normalized reward rates:

| Term | Previous | Last | Relative change | Flat |
|---|---:|---:|---:|---|
| action change | -0.0000964845582348 | -0.0000988530407631 | 2.395963% | yes |
| apex | 0.773061432540 | 0.790470849276 | 2.202411% | yes |
| drift | -0.099432041869 | -0.108266140372 | 8.159613% | no |
| landing | 0.580280124396 | 0.608052873015 | 4.567489% | yes |
| launch delay | -0.601356242895 | -0.580493680537 | 3.469252% | yes |
| launch velocity | 2.879008669853 | 2.916420853138 | 1.282812% | yes |
| postmotion | -0.075437995605 | -0.077984012850 | 3.264794% | yes |
| ready completion | 0 | 0 | 0% | yes/unlearned |
| ready progress | 0.0000265902990941 | 0.0000547333849136 | 51.418501% | no |
| terminal unsafe | -0.064589616628 | -0.071828012839 | 10.077400% | no |
| tilt | -0.024824264767 | -0.023937626621 | 3.571659% | yes |
| torque | -0.000954952129 | -0.000945842487 | 0.953937% | yes |
| touchdown stability | 1.442010861635 | 1.434365527630 | 0.530186% | yes |
| unsafe | -0.000381808052 | -0.000375788900 | 1.576486% | yes |
| total | 4.807312979698 | 4.885433635712 | 1.599053% | yes |

Unchanged5% symmetric-relative/floor1e-5 all-term rule: drift and terminal unsafe
worsen; tiny readiness progress improves but completion remains0. Decision
`all_flat=false, continue=true, eligible_extra_updates=1000,
budget_exhausted=false`. Flat total alone is not a stopping criterion.

Both backends:16/16low-goal(.45/.50) valid launch/landing/task recovery per case;
0/16at each higher goal,16deadlines/case. All160trigger/confirm flight/touch down;
no detected/eligible apex, physical/readiness/trigger failure or unfinished
horizon. Full Extra4≈5.000000477 per trial; physical uninterrupted stable holds
by goal≈.700/.700/.755/.690/.675s. Final height means≈.302919/.302455/.247322/
.244764/.244714m:64low-goal endpoints inside(.279,.359),96high outside. All160
show post-touchdown≥10ms threshold-support loss: **two episodes per replica at
.45/.50/.55/.60, three at.65**, not prior checkpoint's one. Support loss alone
does not classify commanded rejumping. Temporary bounded hold/payment/recovery
does not prove maintained nominal standing.

Warp100Hz active upward maxima1.915693/1.919607/1.943826/1.951811/1.949455m/s;
CPU close. Raw quadratic200Hz integral/eligible duration≈.261536/.238448/.039602/
.029477/.023981; summed duration3.280000replica-s low versus47.919964high.
Exposure/remaining heights differ; no proportional impulse/amplitude or causal
claim.100Hzmaxima are not true200Hzextrema. First-flight tracker is gated by
first touchdown, so later motion cannot update its apex (see5000 diagnosis).

MP4 `video/stage7000/Dec03_03-50-55_jump-v35-height-settling7000-20261203-a_ckpt7000_goal0.55.mp4`
under `/tmp/opencode/go2jump-height-settling-plateau-20261203/`. Single CPU1
mean-policy seed17 trial/no reroll, fixed readiness-independent.30s trigger,
no timer intervention/fallback. H264960×720/50fps/265frames/5.30s. Global100Hzpeak
.501543819904m at.68s after reset; retained task peak.333470016718m **not a
detected/scored apex**, despite `first_scored_apex_m` recorder field. Flight
confirmed z.322572410107m. Deadline3s after trigger; finalz.247321829200m outside
band; no launchcomplete/landing/recovery.99strictly-postdone frames plus boundary
100≈2s labeled terminal still; no reset/postdone physics. Protected hashes and
docs unchanged during recording. One seed/correlated nominal replicas, no
robustness/hardware proof; deployment unchanged.

Log location: evidence root above, `stage7000-training.log`,
`stage7000-summary.json`, `stage7000-eval-{warp,cpu}.{json,log}`,
`stage7000-evaluation-summary.json`, `stage7000-video.log`, video trace/provenance.
Comparator height/payment/qualification invariants pass. No source/reward tuning.

Approved unchanged continuation7001–8000, with audit/endpoints/MP4 before next:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python docs/plans/supplements/jump_controller/train_height_settling_plateau.py --parent-run Dec03_03-50-55_jump-v35-height-settling7000-20261203-a --checkpoint 7000 --parent-sha256 b152706bdecee440824f691cbba5f916d889026f39b21cdc2f45a5afd4f1a50d --run-name jump-v35-height-settling8000-20261203-a
```

Tee `stage8000-training.log`; stop on all-term plateau or total10000. No commit
or archive authorized.

### Verification result — V35 checkpoint8000 — 2026-12-03

Command: unchanged launcher above; `summarize_block.py <run>`; fixed evaluator
`--checkpoint 8000 --original_cfg --device cuda:0|cpu --seed 17 --replicas 16
--heights 0.45 0.50 0.55 0.60 0.65 --physics_diagnostics`;
`compare_block.py stage8000`; recorder `--checkpoint 8000 --goal_height 0.55
--load_run <run> --outputroot <evidence>/video/stage8000`.
Expectation: unchanged lineage/geometry, finite complete budget, independent
all-term decision, endpoint accounting and one MP4. Actual: protocol/artifact
**PASS**, not full-range task success. Logs: `/tmp/opencode/go2jump-height-settling-plateau-20261203/`,
`stage8000-{training.log,summary.json,evaluation-summary.json,video.log}`,
`stage8000-eval-{warp,cpu}.{json,log}`, video-adjacent trace/provenance.

Run `Dec03_04-21-51_jump-v35-height-settling8000-20261203-a`, updates7001–8000.
SHA256 `831be6e799d047a3bf73c6f99221d5798ede06e2610f091fa9b17f99498c80d6`;
parent7000 `b152706bdecee440824f691cbba5f916d889026f39b21cdc2f45a5afd4f1a50d`.
Task source `9f8e18f4e2693426a9609b0e5ffc94fa327a9f15928350f4619388179adb18aa`.
Four restored state trees exactly parent; checkpoint finite; actor scalar aligned
to restored0.00002, critic0.001. Unchanged2048×32/.32s rollout,65536transitions/
update,32768minibatch/maxgrad24;65536000control transitions/131072000physics
samples. Startup averages1–3 undefined;997finite averages,1000counter/budget rows.
Fresh simulator/RNG/counters, not exact resumed physics trajectory.

Previous7601–7800 versus last7801–8000 episode-normalized reward-rate means:

| Term | Previous | Last | Change | Flat |
|---|---:|---:|---:|---|
| action change | -.000105302863 | -.000106730636 | 1.337735% | yes |
| apex | .850150907934 | .858468631208 | .968902% | yes |
| drift | -.127973708846 | -.145214349851 | 11.872546% | no |
| landing | .744070955366 | .718195074946 | 3.477609% | yes |
| launch delay | -.517869371027 | -.520682797730 | .540334% | yes |
| launch velocity | 2.979470754862 | 2.969649887085 | .329618% | yes |
| postmotion | -.086037611626 | -.087222755663 | 1.358756% | yes |
| ready completion | 0 | 0 | 0% | yes/unlearned |
| ready progress | .00000626140401437 | .00000394000275264 | 23.214013% | no |
| terminal unsafe | -.087319960329 | -.091148541719 | 4.200376% | yes |
| tilt | -.021870319555 | -.020141323907 | 7.905672% | no |
| torque | -.000912730467 | -.000907694527 | .551744% | yes |
| touchdown stability | 1.481864151955 | 1.461589242816 | 1.368203% | yes |
| unsafe | -.000361754724 | -.000365880290 | 1.127573% | yes |
| total | 5.213111174107 | 5.142115561962 | 1.361866% | yes |

Independent exact rule matches persisted decision: all_flat=false,continue=true,
eligible_extra_updates=1000,budget_exhausted=false.5% symmetric-relative rule
unchanged; readiness progress now uses denominator floor1e-5 (both means below
floor), still nonflat. Drift/readiness worsen, tilt improves. Zero completion is
unlearned; flat total alone cannot stop.

Both backends each16replicas/goal: .45/.50 all valid launch/landing/task recovery;
.55/.60/.65 all deadline/no qualification/recovery. All160trigger/flight/touchdown,
zero detected/eligible apex; no physical/readiness/trigger failure or unfinished
horizon. Every trial full Extra4≈5.000000477; physical uninterrupted holds by
goal≈.625/.600/.610/.585/.585s. Final heights≈.302461/.304258/.232406/.233597/
.229665m:64low-goal endpoints inside(.279,.359),96high outside. PostTD≥10ms
threshold-support-loss episodes per replica1/1/3/4/3 on both backends; not a
commanded-rejump classifier. Temporary payment/recovery is not maintained standing.

Warp100Hzactive upward maxima1.941815/1.943857/1.955996/2.000390/2.008908m/s;
CPU close. Raw quadratic200Hzintegral/eligible duration≈.282479/.259693/.039164/
.030893/.025296, summed durations3.440000replica-s low versus47.919964high.
Varying exposure/remaining heights preclude proportional impulse/amplitude or
causal claims;100Hzmaxima are not200Hzextrema.

MP4 `video/stage8000/Dec03_04-21-51_jump-v35-height-settling8000-20261203-a_ckpt8000_goal0.55.mp4`
under evidence root. Single CPU1 mean-policy seed17 trial, no reroll, independent
.30s trigger/no timer intervention/fallback. H264960×720/50fps/265frames/5.30s.
Global100Hzpeak.497787982225m at.68s; retained task peak.340985268354m **not a
detected/scored apex**, despite recorder `first_scored_apex_m` label. First
flight-confirmedz.335684418678m; deadline3s after trigger, finalz.232406377792m
outside band, no launchcomplete/landing/recovery.99strictly-postdone frames plus
boundary100≈2s labeled still, no postdonephysics/reset. Protected hashes/docs
unchanged during recording. One seed/correlated replicas, no robustness/hardware
proof; deployment unchanged. No reward/controller/source tuning.

Approved nonflat continuation8001–9000, then audit/endpoints/MP4:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python docs/plans/supplements/jump_controller/train_height_settling_plateau.py --parent-run Dec03_04-21-51_jump-v35-height-settling8000-20261203-a --checkpoint 8000 --parent-sha256 831be6e799d047a3bf73c6f99221d5798ede06e2610f091fa9b17f99498c80d6 --run-name jump-v35-height-settling9000-20261203-a
```

Tee `stage9000-training.log`; hard stop at all-term plateau or total10000.

### Verification result — V35 checkpoint9000 — 2026-12-03

Command: unchanged launcher above, independent `summarize_block.py <run>`;
fixed saved-config evaluator `--checkpoint 9000 --original_cfg --device cuda:0|cpu
--seed 17 --replicas 16 --heights 0.45 0.50 0.55 0.60 0.65
--physics_diagnostics`; `compare_block.py stage9000`; single-trial recorder
`--load_run <run> --checkpoint 9000 --goal_height 0.55
--outputroot <evidence>/video/stage9000`. Expectation: finite immutable lineage,
complete unchanged budget, exact all-term decision, endpoint accounting and MP4.
Actual: artifact/protocol **PASS**, not full-range task success. Log location:
`/tmp/opencode/go2jump-height-settling-plateau-20261203/`,
`stage9000-{training.log,summary.json,evaluation-summary.json,video.log}`,
`stage9000-eval-{warp,cpu}.{json,log}`, video-adjacent trace/provenance.

Run `Dec03_04-53-04_jump-v35-height-settling9000-20261203-a`, updates8001–9000.
SHA256 `5a21c8242875a254fbae6a53f0b6575a0d9a0e64027628b05b58e479724ba4b0`;
parent8000 `831be6e799d047a3bf73c6f99221d5798ede06e2610f091fa9b17f99498c80d6`.
Task source remains `9f8e18f4e2693426a9609b0e5ffc94fa327a9f15928350f4619388179adb18aa`.
Four restored trees exact parent, finite checkpoint, actor scalar aligned restored
.00002/critic.001. Unchanged2048×32/.32s rollout,65536transitions/update,
32768minibatch/maxgrad24:65536000control transitions/131072000physics samples.
Startup averages1–3 undefined;997finite averages,1000counter/budget rows.
Fresh simulator/RNG/counters, not exact physics resumption.

Previous8601–8800 versus last8801–9000 episode-normalized reward-rate means:

| Term | Previous | Last | Change | Flat |
|---|---:|---:|---:|---|
| action change | -.000108581671 | -.000111463414 | 2.585372% | yes |
| apex | .854039605856 | .874085909724 | 2.293402% | yes |
| drift | -.144019663408 | -.136075597927 | 5.515959% | no |
| landing | .805553019345 | .836557258964 | 3.706171% | yes |
| launch delay | -.479888277650 | -.453304977715 | 5.539477% | no |
| launch velocity | 2.984004172087 | 3.021301565170 | 1.234481% | yes |
| postmotion | -.091519055776 | -.096181101687 | 4.847154% | yes |
| ready completion | 0 | 0 | 0% | yes/unlearned |
| ready progress | .00000813269083665 | .00000341125152772 | 47.214393% | no |
| terminal unsafe | -.073829465723 | -.091778727416 | 19.557105% | no |
| tilt | -.020777541390 | -.025831305599 | 19.564494% | no |
| torque | -.000761634259 | -.000735952054 | 3.371987% | yes |
| touchdown stability | 1.512228713036 | 1.505545192957 | .441965% | yes |
| unsafe | -.000284008879 | -.000275041361 | 3.157478% | yes |
| total | 5.344644370079 | 5.433198211193 | 1.629866% | yes |

Exact independent decision matches saved: all_flat=false,continue=true,
eligible_extra_updates=1000,budget_exhausted=false. Unchanged5% symmetric-relative
all-term rule/floor1e-5; readiness progress uses floor, completion0 is unlearned.
Drift/launch delay improve; readiness/terminal unsafe/tilt worsen. Total flat
alone cannot stop. Exactly one final1000-update block remains within total10000.

Both backends each16replicas/goal: lowgoals.45/.50all valid launch/landing/task
recovery; highergoals all deadline/no qualification/recovery. All160trigger/flight/
touchdown, no detected/eligible apex, physical/readiness/trigger failures or
unfinished horizons. AllfullExtra4≈5.000000477. Finalheight≈.296913/.296946/
.235199/.233765/.227370m:64low endpoints inside(.279,.359),96high outside.
Physical uninterrupted holds≈.630/.630/.320/.320/.610s. PostTD≥10ms threshold
support-loss episodes per replica4/4/2/2/2 on both backends, not commanded-rejump
classification. Temporary payment/recovery does not establish maintained standing.

Warp100Hzactive upward maxima2.013087/2.015067/2.014619/2.019456/2.042523m/s;
CPU close. Raw quadratic200Hzintegral/eligible duration≈.274360/.253322/.040662/
.031139/.026700, summed durations3.680001replica-s low versus47.919964high.
Exposure/remainingheight differs; no proportional impulse/amplitude/causal claim;
100Hzmaxima not200Hzextrema.

MP4 `video/stage9000/Dec03_04-53-04_jump-v35-height-settling9000-20261203-a_ckpt9000_goal0.55.mp4`
under evidence root: single CPU1 mean-policy seed17 trial/no reroll, independent
.30s trigger/no timer intervention/fallback. H264960×720/50fps/265frames/5.30s.
Global100Hzpeak.498331367970m at.70s; retained task peak.346494764090m **not
detected/scored apex** despite recorder label; flight-confirmedz.336534798145m.
Deadline3s after trigger, finalz.235199153423m outsideband; no launchcomplete/
landing/recovery.99strictly-postdone frames+boundary100≈2s labeled still, no
postdonephysics/reset; protected hashes/docs unchanged during recording.
One seed/correlated nominal replicas, no robustness/hardware proof. Deployment,
controller/reward/source unchanged; no commit/archive.

Approved final continuation9001–10000, then audit/endpoints/MP4 and **stop regardless
of plateau**, no10001+ authorization:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python docs/plans/supplements/jump_controller/train_height_settling_plateau.py --parent-run Dec03_04-53-04_jump-v35-height-settling9000-20261203-a --checkpoint 9000 --parent-sha256 5a21c8242875a254fbae6a53f0b6575a0d9a0e64027628b05b58e479724ba4b0 --run-name jump-v35-height-settling10000-20261203-a
```

Tee `stage10000-training.log`.

### Verification result — V35 checkpoint10000 — 2026-12-03

**STOP: hard10000total cap reached; all-term plateau NOT reached.** No10001+
training, tuning, hardware operation, commit or archive is authorized. This
bounded experiment has stopped; task completion still requires user confirmation.

Run `Dec03_05-24-02_jump-v35-height-settling10000-20261203-a`, updates9001–10000.
Checkpoint SHA256
`bb260ab8ebb22f6ce25cfadad8582057b0d106aa740b6306139a85fd05962f0f`;
parent9000 `5a21c8242875a254fbae6a53f0b6575a0d9a0e64027628b05b58e479724ba4b0`.
Frozen task source remains
`9f8e18f4e2693426a9609b0e5ffc94fa327a9f15928350f4619388179adb18aa`.
Initial actor, critic and both complete optimizer trees exactly match parent;
all checkpoint tensors finite. Actor adaptive LR scalar aligned from.001 to
restored.00002; critic.001. Geometry unchanged2048×32/.32s,65536transitions/update,
32768minibatch,maxgrad24. This block consumed65536000control transitions and
131072000physics samples. Startup means1–3 undefined before finished episodes;
997finite episode averages, all1000budget/counter rows retained. Resume starts
fresh simulator/RNG/counters, not an exact continued physics trajectory.

Commands (product root; all Python commands prefixed
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python`):

```text
docs/plans/supplements/jump_controller/train_height_settling_plateau.py --parent-run Dec03_04-53-04_jump-v35-height-settling9000-20261203-a --checkpoint 9000 --parent-sha256 5a21c8242875a254fbae6a53f0b6575a0d9a0e64027628b05b58e479724ba4b0 --run-name jump-v35-height-settling10000-20261203-a
/tmp/opencode/go2jump-height-settling-plateau-20261203/summarize_block.py logs/go2jump/Dec03_05-24-02_jump-v35-height-settling10000-20261203-a
docs/plans/supplements/jump_controller/evaluate_checkpoint.py --load_run Dec03_05-24-02_jump-v35-height-settling10000-20261203-a --checkpoint 10000 --original_cfg --device cuda:0 --seed 17 --replicas 16 --heights 0.45 0.50 0.55 0.60 0.65 --physics_diagnostics --output /tmp/opencode/go2jump-height-settling-plateau-20261203/stage10000-eval-warp.json
docs/plans/supplements/jump_controller/evaluate_checkpoint.py --load_run Dec03_05-24-02_jump-v35-height-settling10000-20261203-a --checkpoint 10000 --original_cfg --device cpu --seed 17 --replicas 16 --heights 0.45 0.50 0.55 0.60 0.65 --physics_diagnostics --output /tmp/opencode/go2jump-height-settling-plateau-20261203/stage10000-eval-cpu.json
/tmp/opencode/go2jump-height-settling-plateau-20261203/compare_block.py stage10000
/tmp/opencode/go2jump-height-settling-plateau-20261203/video-tools/record_checkpoint_video.py --load_run logs/go2jump/Dec03_05-24-02_jump-v35-height-settling10000-20261203-a --checkpoint 10000 --outputroot /tmp/opencode/go2jump-height-settling-plateau-20261203/video/stage10000 --goal_height 0.55
```

Expectation: exact parent restoration, finite artifacts, saved/independent
all-term rule agreement, unchanged selectors/config/source, five-height endpoint
accounting and single-trial MP4. Actual: all these artifact/protocol gates
**PASS**, not full-range task success. Evidence root
`/tmp/opencode/go2jump-height-settling-plateau-20261203/`: training log
`stage10000-training.log`, audit `stage10000-summary.json`, raw endpoints
`stage10000-eval-{warp,cpu}.{json,log}`, comparator
`stage10000-evaluation-summary.json`, video log `stage10000-video.log`.

Previous9601–9800 versus last9801–10000; episode-normalized reward rates,
not raw returns, physical velocities or event counts. Symmetric relative change
uses denominator `max(abs(previous), abs(last), 1e-5)` and5% threshold:

| Term | Previous200 | Last200 | Change% | Flat |
|---|---:|---:|---:|---|
| action change | -.000111412466 | -.000110268207 | 1.027047 | yes |
| apex | .886542574167 | .862225506604 | 2.742910 | yes |
| drift | -.153500334583 | -.143065606728 | 6.797853 | **no** |
| landing | .821928110123 | .808703468740 | 1.608978 | yes |
| launch delay | -.432984955013 | -.438283045441 | 1.208829 | yes |
| launch velocity | 3.024675562382 | 2.999012134075 | .848469 | yes |
| postmotion | -.096153424047 | -.095459453128 | .721733 | yes |
| ready completion | 0 | 0 | 0 | yes, unlearned |
| ready progress | .000003105766664 | .000016586277980 | 81.275084 | **no** |
| terminal unsafe | -.084977001688 | -.074582591616 | 12.232027 | **no** |
| tilt | -.032169357147 | -.033922387948 | 5.167769 | **no** |
| torque | -.000630673921 | -.000612095546 | 2.945797 | yes |
| touchdown stability | 1.471628747582 | 1.467585082054 | .274775 | yes |
| unsafe | -.000210725690 | -.000198209214 | 5.939701 | **no** |
| total | 5.404039280415 | 5.351308186054 | .975772 | yes |

Drift, readiness progress, terminal unsafe and unsafe improve; tilt worsens.
Both directions are nonflat. Saved and independently recomputed decision:
`all_flat=false, plateau=false, continue=true, eligible_extra_updates=0,
budget_exhausted=true`. Here `continue=true` describes nonflat rewards, **not
permission**: zero eligible updates and the hard cap prohibit continuation.

CPU/Warp seed17,16replicas×five goals×two backends=160nominal trials. Every
trial accepted trigger, confirmed flight and touched down; zero detected or
eligible first-flight apex. No physical/readiness/trigger failures or unfinished
horizons. Both backends recover16/16 at each0.45/0.50m case;0.55/0.60/0.65m
each have0qualified launch/landing/recovery and16deadlines. Thus64task recoveries
and96deadlines, unchanged full-range failure despite increased training return.

All160 receive full bounded Extra4≈5.000000477, and all160 finish inside strict
(.279,.359)m height band. Final means by goal≈.292549/.290872/.348059/.348563/
.347823m; physical uninterrupted stable holds≈.525/.550/.540/.555/.575s.
Post-touchdown≥10ms threshold-support-loss episodes per replica4/3/3/3/4 on both
backends. Temporary hold/payment and a first-done height in band do not imply
maintained nominal standing; support loss alone is not commanded-rejump intent.
Warp100Hzactive upward maxima2.038978/2.045503/2.051654/2.057123/2.071347m/s;
CPU close. Quadratic200Hzintegral/eligible-duration≈.286804/.267988/.044616/
.033474/.027709; summed eligible duration3.760000replica-s at low goals versus
47.919964 at higher goals. Exposure/remaining-height differences preclude
proportional impulse, amplitude or causal-superiority claims;100Hz samples are
not true200Hz extrema. First-flight peak tracking stops after touchdown, so
later global motion cannot be relabeled as a detected first-flight apex.

MP4 `video/stage10000/Dec03_05-24-02_jump-v35-height-settling10000-20261203-a_ckpt10000_goal0.55.mp4`
under evidence root, plus full trace/provenance/recorder log. One actual CPU1
mean-policy seed17 trial/no reroll; readiness-independent.30s trigger, no actor
timer intervention or readiness fallback. H264960×720/50fps/265frames/5.30s.
Global100Hzpeak.510746717453m at.71s after reset; retained task peak
.363577365875m is **not a detected/scored apex**, despite recorder field
`first_scored_apex_m`. Flight-confirmedz.359110146761m. Deadline3s after trigger,
finalz.348058789968m insideband; no qualified launch/landing/recovery.
99strictly-postdoneframes+boundary100≈2s labeled terminal still; no postdone
physics or reset. Protected hashes and docs unchanged during recording; final
`sha256sum -c` frozen-source check also PASS. Deployment remains30/2 versus
simulation80/2; unchanged, no hardware validation.

Final V35 disposition: all authorized blocks1001–10000 executed unchanged,
9000additional updates=589824000control transitions/1179648000physics samples
beyond V34's1000. MP4s exist at every1000 checkpoint (V34 provides1000; V35
provides2000–10000). One training seed and correlated nominal replicas are not
robustness or hardware-safety proof. Root plan status, README and existing
journal cycle updated in place. No automatic next block, tuning, commit or
archive; awaiting user direction within the phase model.

Final documentation/artifact gate: `git diff --check --` the four maintained
Markdown files PASS; all four below100000bytes (root plan99894, journal90557,
README83360, this supplement82973 before this gate note). Independent Python
check confirms exactly one nonempty successful MP4 per2000–10000 stage, all
nine finite/restored checkpoint audits, final iteration10000 and zero eligible
updates. Frozen task/config/custom-deployment SHA256 checks PASS. No product
Python changed during this final documentation step; preflight unit/colocated/
Warp/scoped-lint/build evidence above remains distinct from physical outcomes.
