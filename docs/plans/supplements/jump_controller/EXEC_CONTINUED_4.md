# Jump controller — actual Exec continuation IV

Prior curriculum: [root V1–V8](../../jump_controller_plan.md),
[V9–V15](EXEC_CONTINUED.md), [V16–V21](EXEC_CONTINUED_2.md),
[V22–V27](EXEC_CONTINUED_3.md). This is execution history, not a replacement plan.

## Exec — 2026-12-02 — phase edit (V28 — bounded all-reward extension)

User approved **Edit +2000 maximum**, from V27 checkpoint5000 in1000-update
blocks, stop early if all reward components AND total are flat. No automatic
extension past7000, default promotion, commit or archive. New authorization
does not alter V27's exhausted5000cap. Preserve ongoing session/unrelated dirt:
product `bh574/final/dev/jump`, no extra unpushed commits, aligned CORL
`02c9aa6ffbbf75229b9272d677b23684efd39da3`; sibling `.opencode` pre-existing
fourteen dirty entries untouched. Baselines under temporary evidence root
`/tmp/opencode/jump-exec-20261128/`, prefix `allrewardextension-baseline-`.

Pinned parent `logs/go2jump/Dec02_11-32-57_jump-v27-allplateau5000-20261202-a/model_5000.pt`,
SHA256 `e2cc30f789a35797a91facd2c6a98ca7e9f8178712daa09edecc7fe5477c607c`.
Each block restores actor, critic and both optimizers exactly, preserves learned
sigma, aligns separate PPO adaptive LR to restored actor optimizer LR, and
starts fresh simulator/RNG with seed17—not a trajectory-exact resume.

Unchanged best_progress, concave `C(q)=2q−q²`, simultaneous contact_and_velocity
exit and valid_launch landing/recovery. Launch10, delay1.1, readiness1/5 and
all other coefficients/observations/controller settings unchanged. Actor has
no base/COM linear velocity input.4096Warp worlds,16controlsteps/world(.32s),
65536transitions/update, batch32768, maxgradient24, gamma.99, lambda.95,
control50Hz/physics200Hz/gains80/2; save100. Each1000-update block adds
65,536,000control transitions. Starts5000/6000 only, final7000hardcap.

Fixed all-component rule reused verbatim: complete configured ordinary and
terminal `rewards/*` terms plus `rewards/total_rewards`; previous200(relative
601–800) versus final200(801–1000), signed means P,L. A term is flat iff
`abs(L−P)/max(abs(P),abs(L),1e−5) <= .05`. Stop iff EVERY term is flat;
improvement and deterioration both count as change. Zero landing is flat but
**UNLEARNED**. Invalid/missing/nonfinite windows fail, never authorize a block.
Recompute actual parent vitals before second stage; cached JSON alone cannot
authorize. At7000 zero eligibility regardless of descriptive metric result.

Mechanism/hypothesis: V27 terminal-contact cost remained improving while launch
and total flattened; unchanged optimization may improve settling. Falsifier:
all-term flatness with no recovery or budget exhaustion without recovery.
Neither flatness nor improving safety establishes correct landing. The recent
read-only V27 inspection found commanded later pushes both before and after
launch qualification; qualified stable holds reached at most.060s versus.200s
required. Launch credit and delay were zero after qualification. Inspection
evidence `landing-v27-inspection/REPORT.md` under temporary root; not proof of
indirect reward farming or future convergence.

Verification: scoped launcher/lineage/gate/restoration tests; full default unit,
explicit gym/learning, real Warp, scoped Ruff/format, wheel and CPU2prepare-only.
Every completed endpoint: saved-config deterministic mean CPU/Warp, seed17,
16replicas at.45/.55/.65, all-failure denominators, selected launch/landing/
recovery/contact failures, physical upward velocity and common raw scores.
Temporary200Hz landing/re-jump checks distinguish qualified/insufficient
launches and post-touchdown stability blockers, not failure-to-launch alone.
One training seed/correlated nominal replicas, sampled maxima and differing
height/occupancy/exposure preclude statistical robustness claims.

### Verification result — V28 scoped launcher contracts

Expectation: new authorization from pinned5000 does not reopen historical V27
budget; optional6000parent requires recomputed nonflat configured reward keys,
immutable lineage/configs/checkpoint hashes and unchanged restoration controls.
Actual delegate scoped pytest:80new tests,185combined V27/V28 tests **PASS**;
assigned Ruff format/check **PASS**. Real pinned V27 lineage read-only validation
**PASS**. Only new study launcher/test changed; historical V27 and generic/core
code untouched. No delegate real simulation/training/build/commit. Terminal
scoped evidence; full executor gate logs use `allrewardextension-*` prefix.
Review confirms all-term function reused by identity, starts5000/6000 only,
7000forces zero eligibility regardless of descriptive metric. Wiring correctness
does not establish learned landing. Full gates/CPU initialization run next.

### Verification result — V28 full preflight

Commands (product root, frozen uv, OMP/MKL1 for Python): `ruff format --check`
and `ruff check` on the two new files; `python -m pytest -q`;
`python -m pytest gym learning -q`;
`python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`;
launcher pinned5000 with `--prepare-only --device cpu --num-envs 2`; `uv build --wheel`.
Expectation portable/optional backend wiring, real exact restoration/config/
snapshot/runtime selectors and no learning in preparation. Actual **1826default
unit PASS**,105deselected; **52colocated PASS**,9skipped/1deselected;
**1real Warp PASS**; scoped format/Ruff and wheel **PASS**. Real CPU artifact
`logs/go2jump/Dec02_15-02-45_jump-v28-extension-cpucheck-20261202-a` passes
four-state/lineage/config/snapshot/selector/LR/additional-budget audits, no
learning; actual2world prepare geometry is not GPU training geometry. Evidence
temporary root `allrewardextension-{ruff,unit,colocated,warp,prepare,build}.log`.
Unrelated global Ruff baseline remains; skipped tests are not backend proof.

Approved stage5001–6000 command (product root):
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/train_all_reward_extension.py \
  --parent-run Dec02_11-32-57_jump-v27-allplateau5000-20261202-a \
  --checkpoint 5000 \
  --parent-sha256 e2cc30f789a35797a91facd2c6a98ca7e9f8178712daa09edecc7fe5477c607c \
  --run-name jump-v28-extension6000-20261202-a
```
Tee `allrewardextension6000-training.log`. Recompute actual all-component gate
and audit endpoint before optional second1000; never exceed7000.

### Verification result — V28 checkpoint6000

Completed1000updates5001–6000 in
`logs/go2jump/Dec02_15-03-10_jump-v28-extension6000-20261202-a/model_6000.pt`,
SHA256 `0bf2d1a72fd456caf1876e43f7956b988d3f0142ac4a20f4fc8db0769150670f`.
Saved task SHA `2655169575d10c4238356bf33a55e2d85e8e9d55828c6f770288f1244d3904df`.
Local `summarize_all_extension.py <run>` verifies parent hash, exact initial
four state trees, finite initial/final tensors, configs/selectors,1000rows and
recomputed decision **PASS**. Relative episode-average indices1–4 undefined
before first finish;996defined episode means, all1000task/learner rows finite
and counter denominators retained.65,536,000control/262,144,000physics samples.
Generated progress309740.699746, completions309359, stable samples62233710,
accepted308745, finished306290, readinessdeadlines149; final mean sigma.014329585.

|100-update window|Mean logged launch rate|
|---|---:|
|5001–5100|2.672052437|
|5101–5200|2.453827453|
|5201–5300|2.417740617|
|5301–5400|2.410148702|
|5401–5500|2.397417769|
|5501–5600|2.379134066|
|5601–5700|2.378018789|
|5701–5800|2.342312317|
|5801–5900|2.318350551|
|5901–6000|2.337476833|

Whole-block mean logged launch2.409598136, delay−.449845222, apex.712786207,
landing0, readinessprogress.245595295/completion1.227034590. Rates are episode-
normalized, not physical velocity/raw returns/event counts. Full counters,
100-update blocks and per-action sigma in summaryJSON.

All-component rule previous2005601–5800 vs final2005801–6000: **NOT all flat**.
Only terminalunsafe (−.176598589→−.166308788,5.826661%) and tilt
(−.022705662→−.021284761,6.257915%) nonflat, both less negative. Launch
2.360165553→2.327913692(1.366508%) and total3.607331626→3.545990599(1.700454%)
flat, all other terms flat; landing0/UNLEARNED. Persisted decision exactly
recomputed: continueTrue, eligible1000, budget_exhaustedFalse. Fixed windows/
threshold/floor unchanged. This permits the already-approved final block,
not proof of convergence or an open-ended extension.

Fixed6000 evaluator `--original_cfg --device cuda:0|cpu --seed 17 --replicas 16`
at.45/.55/.65, then `compare_progress_plateau.py allrewardextension6000`:
all96ready/accepted/flight/touchdown,94eligible first apices; no qualified
landing/recovery,5physicalfailures91deadlines,no readinessfailure/unfinished.
Selected A∧B1launch Warp16/13/0,CPU16/12/0. All16sampled/case.

|Backend|Goal|Mean active upward max50Hz m/s|Raw quadratic200Hz score|Physical failures|
|---|---:|---:|---:|---:|
|Warp|.45|1.899057|.20573719|0|
|Warp|.55|1.897509|.11167599|1|
|Warp|.65|1.883816|.07060902|0|
|CPU|.45|1.876623|.18463310|1|
|CPU|.55|1.845412|.11189694|1|
|CPU|.65|1.853149|.07142379|2|

Score=sum unweighted physics integral/sum actual eligible duration; Warp durations
4.5250/17.0650/47.9200s,CPU5.9750/19.3800/45.5400s. Maximum selected payment
10.000000954 within float32 tolerance. Eligible-only mean abs first-apex errors
Warp.088003/.035694/.097031m,CPU.070325/.030710/.114090m. Payment/readiness/
qualification/null-ineligible-height and checkpoint/task/config invariants PASS.
One seed/correlated replicas,50Hz maxima not200Hz extrema, remaining height/
occupancy/exposure and first-scored-apex limits remain. Launch at.55m25/32 vs
23/32at5000, physicalfailures5vs8 descriptive; stable recovery still absent.
Evidence temporary root `allrewardextension6000-{summary,evaluation-summary}.json`,
training log, CPU/Warp evalJSON/logs, run-local all-reward decision. Temporary
phase-resolved landing check is separate; no motion classification from these
aggregate counts alone. Artifact/rule PASS; stable-landing objective NOT MET.

Approved final6001–7000 command: same launcher, parent
`Dec02_15-03-10_jump-v28-extension6000-20261202-a`, checkpoint6000,
SHA `0bf2d1a72fd456caf1876e43f7956b988d3f0142ac4a20f4fc8db0769150670f`,
run-name `jump-v28-extension7000-20261202-a`, frozen uv/OMP/MKL1;
tee `allrewardextension7000-training.log`. No settings changes;7000hardstop
regardless of descriptive flatness result.

### Verification result — V28 checkpoint6000 landing/re-jump inspection

Temporary deterministic saved-config CPU16 replay at.55m/seed17,200Hz,
first-done-truncated records, no product/control/RNG writes. Expectation:
separate qualified launches from insufficient launches and measure actual
quiet-stance holds rather than infer landing from absence of a fall.
Actual12/16qualified, zero landing/recovery,15deadlines/1physicalfailure;
11/12qualified trials show subsequent commanded upward pushes. Maximum eligible
stable hold.080s (replica4,1.765–1.840s), below.200s requirement. Full3D linear/
angular motion and incomplete four-foot support dominate blockers.
Selected launch credit AND delay exactly zero after qualification; continued
pushes therefore are not directly paid by those terms. Preconditions/retries
were analyzed separately. All16outcomes retained,641source/config/checkpoint
hashes unchanged, checkpointSHA matches stage6000 above. Report discloses that
batch evaluator physically steps finished worlds until all finish; observation
records exclude all post-first-done samples. One height/seed/nominal correlated
replicas is descriptive, not causal robustness or hardware validation.
Evidence `/tmp/opencode/jump-exec-20261128/landing-v28-6000-inspection/REPORT.md`
and adjacent per-touchdown traces/blockers/joint/payment/provenance artifacts.
Diagnostic validity PASS; stable recovery NOT MET. No training/default changes.

### Verification result — V28 final block6001–7000 and all-term decision

Approved final command above completed successfully, exactly1000updates:
`logs/go2jump/Dec02_15-20-49_jump-v28-extension7000-20261202-a/model_7000.pt`,
SHA256 `394a01c7df2bd4a9184f30e3cb54fa9be5d612f2c6a9e56c2b1d11bc60e27b22`.
Saved task SHA256 `2655169575d10c4238356bf33a55e2d85e8e9d55828c6f770288f1244d3904df`;
parent6000 SHA unchanged `0bf2d1a72fd456caf1876e43f7956b988d3f0142ac4a20f4fc8db0769150670f`.
Command `python /tmp/opencode/jump-exec-20261128/summarize_all_extension.py <run>`
(frozen uv/OMP/MKL1) verifies exact four initial model/optimizer trees against
parent, finite initial/final checkpoint tensors,1000rows, actual config/selectors,
and recomputed persisted decision. All PASS. No sigma intervention; adaptive LR
aligned to restored actor optimizer LR as in previous blocks.65,536,000new
control transitions/262,144,000physics samples. Relative log indices1–4 have
undefined episode averages until first finished episode;996available episode
means, all1000task/learner records finite and counter denominators retain1000.

|Updates|Mean logged launch|Mean apex|Mean delay|Mean landing|
|---|---:|---:|---:|---:|
|6001–6100|2.474040|.721014|−.419233|0|
|6101–6200|2.316233|.664088|−.426066|0|
|6201–6300|2.292789|.659089|−.419735|0|
|6301–6400|2.309778|.674433|−.416487|0|
|6401–6500|2.294453|.674582|−.401567|0|
|6501–6600|2.314922|.683388|−.415583|0|
|6601–6700|2.324584|.693295|−.410079|0|
|6701–6800|2.347125|.705286|−.406254|0|
|6801–6900|2.340556|.705246|−.387273|0|
|6901–7000|2.352725|.719618|−.389545|0|

Whole-block logged means readiness progress.2403276854/completion1.1866076845,
launch2.3361690210,delay−.4091418631,apex.6898794365,landing0. Generated counter
totals progress302194.165887,readiness completions300235,stable pending physics
samples64637942,accepted299663,finished299214,readiness deadlines2183. Final
mean sigma.0129118068. Rates are episode-normalized, not physical velocity,
raw returns or event counts. Full counters/per-action sigma/config/geometry/
100-update blocks in `allrewardextension7000-summary.json`.

Prespecified previous2006601–6800/final2006801–7000 decision:

|Term|Previous signed mean|Final signed mean|Symmetric change %|
|---|---:|---:|---:|
|action change|−.0009930915|−.0010135809|2.0215|
|apex|.6992903045|.7124320143|1.8446|
|drift|−.0999760973|−.1021027212|2.0828|
|landing|0|0|0 — UNLEARNED|
|launch delay|−.4081664163|−.3884088518|4.8406|
|launch velocity|2.3358547235|2.3466404080|.4596|
|postmotion|−.1670803981|−.1674601085|.2267|
|ready completion|1.1849524730|1.1886015290|.3070|
|ready progress|.2386926403|.2396596622|.4035|
|terminal unsafe|−.1819760083|−.1799068777|1.1370|
|tilt|−.0226224737|−.0217551675|3.8338|
|torque|−.0005430125|−.0005448514|.3375|
|unsafe|−.0000005687|−.0000006726|1.0382 (floor)|
|total|3.5774323189|3.6261410058|1.3433|

**ALL terms flat**, plateau true, continue false, eligible_extra_updates0,
budget_exhausted true. Rule verification PASS; stop at7000. This operational
flatness does not establish optimality, physical capacity limits or learned
landing. No posthoc rule/window/floor changes, and no further training.

### Verification result — V28 fixed7000 CPU/Warp endpoint

Command from product root, frozen uv/OMP/MKL1:
`python docs/plans/supplements/jump_controller/evaluate_checkpoint.py --load_run Dec02_15-20-49_jump-v28-extension7000-20261202-a --checkpoint 7000 --original_cfg --device cuda:0|cpu --seed 17 --replicas 16 --output <temporary-root>/allrewardextension7000-eval-<backend>.json`.
Then local `compare_progress_plateau.py allrewardextension7000`. Expect exact
saved config/runtime metadata, full failure denominators and physical outcomes
separate from logged plateau. Actual96ready/accepted/flight/touchdown,
95eligible first apices, **zero qualified landing/recovery**,6physical failures
and90deadlines; no readiness failure/unfinished horizon. Selected A∧B1 launches
Warp16/14/1,CPU16/13/0 by.45/.55/.65m; landing objective NOT MET.

|Backend|Goal|Mean active upward max50Hz m/s|Raw quadratic200Hz score|Physical failures|Eligible mean abs first-apex error m|
|---|---:|---:|---:|---:|---:|
|Warp|.45|1.956971|.19018108|1|.106562|
|Warp|.55|1.931803|.14372937|1|.037470|
|Warp|.65|1.974535|.08804901|2|.086012|
|CPU|.45|1.925957|.16679337|0|.079217|
|CPU|.55|1.955757|.10750518|1|.061708|
|CPU|.65|1.955401|.08862840|1|.118432|

All16/case have active samples. Raw score=sum unweighted200Hz integral/sum
actual eligible launch duration, not average per-world ratios. Durations Warp
5.5900/12.8200/41.1650s,CPU5.7000/23.5100/46.8850s; common concave scores
Warp.32055719/.27306426/.23212270,CPU.30495704/.23620051/.23768962.
Maximum selected payment10.000000954 within float32 tolerance of bound10.
Checkpoint/task/actual rewards/accounting/readiness/qualified-payment and
null-ineligible-height invariants PASS.50Hz maxima are not true200Hz extrema;
scored first apex is not global trajectory maximum. Remaining height/occupancy/
duration and correlated nominal replicas/one training seed limit comparisons.
Selected launch at.55m27/32 versus25/32at6000; physical failures6vs5 are not
monotonic improvement. Stable recovery remains absent despite all-term flatness.
Evidence temporary root `allrewardextension7000-{summary,evaluation-summary}.json`,
CPU/Warp evalJSON/logs, training log and run-local all-reward decision.
Both authorized1000blocks are exhausted. Final200Hz landing inspection separate;
no new motion classification from these aggregate tables alone. Defaults stay
unchanged; no commit/archive or additional budget authorized.

### Verification result — V28 final200Hz landing/re-jump inspection

Temporary saved-config deterministic CPU16 replay,goal.55m/seed17/model7000;
same observer method as6000, no product/control/RNG writes. Expect separate
qualified from insufficient launches, actual stable holds/blockers and commanded
postqualification pushes, retaining every first-done outcome.
Actual13/16qualified,zero landing/recovery,15deadlines/1physicalfailure.
11/13qualified trials show strong subsequent commanded upward pushes;10also
show associated support loss. Three never-qualified launches analyzed separately.
Longest eligible hold.025s versus.080s at6000, both below.200s criterion.
Replica3holds2.300–2.320s; angular speed breaks stability at2.325s, another
commanded push follows at2.330s. Selected launch credit AND delay remain zero
after qualification. Thus all-term flatness has not produced quiet landing,
and these later pushes are not directly paid by launch credit/delay.

Checkpoint SHA matches final7000 above; source/config/checkpoint hashes
preserved. Concurrent main-agent doc change detected and left untouched, not
misrepresented as exact whole-worktree invariance. All16first-done records
retained; batch evaluator continues physically stepping finished worlds while
others finish, but post-first-done observations are excluded. One CPUheight/
seed/nominal cohort is descriptive, not causal proof or robust/hardware success.
Evidence `/tmp/opencode/jump-exec-20261128/landing-v28-7000-inspection/REPORT.md`
and adjacent traces/blockers/named joint/payment/provenance artifacts.
Diagnostic validity PASS; learned quiet landing NOT MET. No training/source edits.

### V28 consequences and handoff

Both authorized1000-update blocks completed and all-component/total rule now
stops at7000; budget exhausted independently. Readiness and takeoff at lower
goals improved, but zero qualified recovery persists despite every logged
reward term being operationally flat. Landing reward staying zero is UNLEARNED,
not evidence of successful convergence. Strong repeated postqualification
extensions and short motion-broken quiet holds remain in the final CPU replay;
their causal incentives/controller explanation is not isolated by this study.
No current claim of repeated launch-payment farming, physical capacity limit,
global optimum or statistical robustness. Next changes require user decision;
no further training, default promotion, commit or archive authorized.

### Verification result — V28 final workspace audit

Scoped two-new-file `ruff format --check`/`ruff check`, `git diff --check`,
modified/untracked file-size guard and independent endpoint JSON audit PASS.
22session paths remain≤100000bytes; root plan99924bytes, this continuation
20166bytes before this audit entry. All192endpoint records at6000/7000 pass
checkpoint/task/actual-reward-config/accepted-readiness/qualified-payment/
null-ineligible-height/selected-credit-bound invariants. Evidence terminal audit
output and temporary artifact JSONs, no separate audit log. No code changes
after1826defaultunit/52colocated/1realWarp/build preflight; unrelated whole-repo
Ruff baseline preserved. Prior curriculum and sibling.opencode dirt untouched;
no staging, commit, archive or default promotion. V28 verification complete;
user decides next phase, not task completion automatically.

## Exec — 2026-12-02 — phase discussion (V29 — touchdown input playback)

User approved a new MP4, then read-only post-touchdown incentive inspection;
subsequently specified first touchdown should make actor elapsed input−1,
playback only/no training, and requested a second trial at goal.65m. Complete
durable methods/results/limitations: [post-touchdown report](POST_TOUCHDOWN_INPUT_REPORT.md).
This section is actual execution history, not a training-plan proposal.

### Verification result — V29 incentive audit

Same pinned7000policy as V28. Temporary exact-video CPU1 and CPU16.55m/seed17
200Hz observers, control-reader payment/mask reconciliation, source audit and
hash preservation. Expect identify what actually pays for later pushes rather
than infer reward hacking from motion. Exact video qualifies.270s, touches down
.655s; later strong commanded pushes1.095/2.040s earn **no positive payments**.
Post-touchdown credited sum−1.777145, mostly postmotion−1.057308/drift−.663072.
Launch credit/delay stop permanently on qualification; postmotion persists
through rebounds. Across16worlds,13qualify (five before touchdown/eight later),
three never qualify. Post-touchdown/prequalification retries can still receive
new best-progress credit (+13.506394 cohort) and incur delay (−18.161000).
These regimes are different. No matched attainable settling counterfactual or
new coding bug established; sparse unachieved landing hold and absent explicit
actor lifecycle/contact state are candidate mechanisms, not proven causes.
Accounting reconstruction/trace parity/hash preservation PASS. No training,
controller/product-code edits or default promotion.

### Verification result — V29 first-touchdown actor input tests

Temporary observation clone, actual47D actor column6/scale1/no normalization:
override elapsed to−1 only after first task touchdown at the next action call.
All other actor columns bitwise unchanged; raw event time/critic/state/weights
untouched. Internal deadline/qualification/landing logic unchanged. Deterministic
CPU1/seed17, policy-only readiness, same saved7000policy/configs.

|Trial|Peak base height|First TD / input change|Late strong pushes|Outcome|
|---|---:|---|---:|---|
|.55m baseline|.593998m|.655s / none|2|3.000s deadline|
|.55m actor-time−1|.593998m|.655s / .660s|0|2.000s successful recovery|
|.65m actor-time−1|.589451m|.625s / .640s|0|3.000s deadline; unqualified launch|

.55m landing latch1.495s/recovery1.995s, maximum task hold.700s (sampling.705s),
one small rebound but no strong late push. Trajectories match baseline before
changed input.67intervened calls verified. At.65m first apex/global peak6.05cm
below goal; physical stable hold1.180s but task-eligible hold0 because A∧B1
never qualifies. This separates landing-phase response from insufficient
takeoff; no separate.65m baseline rerun. Single trials, not robust recovery or
causal height-tracking proof. First.55m post-run validator rejected legitimate
terminal clock freeze; corrected from saved traces with no second rollout.
All original validation failure/provenance limits retained in linked report.

MP4s verified5.000s/250frames/50fps/960×720/H264. Physics stops first done, no
reset/post-done stepping; labeled held final frames3s/.55m and2s/.65m. Temporary
videos/rawtraces/scripts/checkpoints excluded from git. Artifacts under
`/tmp/opencode/jump-exec-20261128/` with names/provenance in linked report.
Diagnostic/test-play validity PASS; product intervention not implemented,
no training/default changes or automatic extension. Current conclusion:
actor phase-input change is promising for settling in this one.55m trial;
policy still underpowered for.65m. Further implementation/experiments require
user approval. Plan remains active, not completed/archived.

### Progress commit authorization — 2026-12-02

User requested recording current findings and committing accumulated product
progress since88f99a8. This authorizes one product commit including V24–V28
best-progress code/tests/study launchers and V29 diagnostic documentation.
Earlier no-commit statements remain historical. Preserve sibling.opencode dirt;
exclude all logs/checkpoints/temp recordings. Verification results recorded
below before commit; no push or archive requested.

### Verification result — progress commit preflight

From product root with frozen uv/OMP/MKL1: `python -m pytest -q`:
**1826passed,105deselected**; `python -m pytest gym learning -q`:
**52passed,9skipped,1deselected**; explicit
`python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`:
**1passed**. `uv build --wheel` PASS. All14modified/new Python files pass
scoped `ruff format --check` and `ruff check`; `git diff --check` and23-path
100000byte guard PASS. Full `ruff check .` exits1 with64pre-existing errors,
all exclusively in untouched `gpu_qp/scripts` and `gpu_unconstrained/scripts`
supplement directories; no unrelated cleanup. Thus global lint is NOT clean.
Evidence `/tmp/opencode/jump-exec-20261128/progress-commit-{unit,colocated,warp,build,ruff-all}.log`
and machine-readable `progress-commit-ruff-all.json`; scoped/size/diff output
in terminal. This rerun verifies committed code contracts, not broad playback
robustness; V29 remains single-trial temporary inference evidence.
Commit only the23recorded product session paths; `.opencode`, simulator logs,
checkpoints, generated wheels, raw traces and MP4s remain excluded. Plan stays
active and defaults unchanged; actor-time intervention is documentation only.

## Exec — 2026-12-02 — phase edit (V30 — touchdown stability progress)

User approved implementation/testing of [Extra 4](EXTRA_TOUCHDOWN_STABILITY.md)
at weight **5**, retaining **all commanded heights 0.45–0.65 m**. The earlier
suggested below-0.50 training restriction is superseded. Initial expectations
above 0.50 m may be weaker; retain height-stratified outcome reporting rather
than excluding those commands. Existing launch/height/completion rewards,
qualification, safety, deadlines and controller settings remain unchanged.
No PPO budget, hardware operation, commit or archive is approved.

Resuming the existing dirty execution session, not a clean source baseline:
product `bh574/final/dev/jump`, five commits ahead of its configured upstream,
ongoing Stage 1/2 and diagnostic/documentation changes preserved; CORL aligned
`02c9aa6ffbbf75229b9272d677b23684efd39da3`. Separate `.opencode` has its same
fourteen pre-existing dirty entries, left untouched. No staging/revert.

Scope: per-event historical-best stable-hold increments after confirmed flight
and touchdown, while the accepted event has not been rearmed/finished. Use the
same stable predicate as readiness and a 0.20 s hold denominator. No ballistic
launch qualification is required for this shaping; existing qualified landing
completion remains separate. Physics increments are discrete payments, reader
compensates control dt exactly once, total generated weighted credit is at most
5/event, no equal-hold farming or reset through rebounds/rejected triggers.
Manual rearm resets the new history without changing the deployed clock/action
contract or erasing earned same-control-step pulses.

Verification this session: V30a focused analytic/lifecycle/config tests; V30b
portable default and colocated suites, explicit real legacy/aligned Warp tests,
touched formatting/lint, wheel build and deployment-source preservation. These
checks establish implementation wiring and invariants, not learned settling.
No trained-policy improvement claim until a separately approved experiment.

### Verification result — V30a implementation and focused oracles

Core implementation adds separate current-hold, historical-best and discrete
control-step pulse buffers, masked world/event reset handling, and pure reader
`_reward_jump_touchdown_stability()`. Only the aligned runner selects weight 5;
legacy coefficients, full height range, actor inputs, landing qualification,
controller and all other reward weights remain unchanged. Recovery outcome 1
is still a running event until its existing completion latch; account the
current physics interval before a later completion clears eligibility, retaining
earned pulses for the runner. Forbidden contacts immediately exclude progress;
the existing runner physical-termination mask can further suppress payment.

Delegate focused/core tests: **590 passed**, assigned formatting/lint PASS.
New file contains 24 analytic/lifecycle cases: strict shared stability,
no accepted-event/flight/touchdown payment, unqualified touchdown guidance,
interrupted/repeated holds, total bound, three dt/decimation combinations,
partial reset/rearm isolation, constructor/warmup exclusion, pure reader,
completion/recovery/forbidden-contact pulse and termination-mask ordering.
These are synthetic measurements with real CPU construction, not a learned
trajectory or successful physical landing.

The study evaluator now recognizes the optional configured reward family
without requiring it for older reward sets; its previous exact-keyset rejection
remains for unknown terms. Extracted family selection only, no change to
historical rollout/trigger/recording behavior. Exact command from product root:
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest tests/unit_tests/test_go2jump_evaluation.py -q`.
Expectation: new optional family is reported and legacy families unchanged.
Actual: **229 passed**, scoped format/lint PASS. Log:
`/tmp/opencode/go2jump-touchdown-stability-20261202/evaluator-focused.log`.
Full V30b gates are recorded separately after completion.

A documentation patch with a stale multiline anchor was rejected atomically;
corrected against the existing line. No partial source change or reward-math
correction resulted from that failed patch.

### Verification result — V30b complete implementation gate

Commands below run from `BigRedGym/` with frozen uv and OMP/MKL thread counts 1
for pytest. Expectation: new discrete accounting is bounded/reset-safe, old
contracts still pass, native CPU/CUDA state remains finite, package includes the
registered aligned term, and existing deployment code remains unchanged.

| Exact command (after `uv run --frozen`) | Actual | Result |
|---|---|---|
| `python -m pytest tests/unit_tests/test_go2jump_touchdown_stability.py tests/unit_tests/test_go2jump_training_alignment.py tests/unit_tests/test_go2jump_evaluation.py -q` | 291 passed | PASS |
| `python -m pytest -q` | 2010 passed, 106 deselected | PASS |
| `python -m pytest gym learning -q` | 52 passed, 9 skipped, 1 deselected | PASS |
| `python -m pytest tests/unit_tests/test_go2jump_warp.py tests/unit_tests/test_go2jump_aligned_warp.py -q -m warp` | 2 real CUDA/Warp tests passed | PASS |
| `ruff format` and `ruff check` on six current Python files | unchanged formatting; no scoped errors | PASS |
| `uv build --wheel` (direct uv command) | q2 wheel built | PASS |

The aligned native Warp test also checks finite, device-correct, zero new
reward before flight/touchdown. New synthetic CPU trajectories exercise nonzero
payments, interrupted holds, cap, reset and terminal boundaries; the Warp stance
test does not claim a real simulated landing occurred.

Evidence directory `/tmp/opencode/go2jump-touchdown-stability-20261202/`:
`focused.log`, `unit.log`, `colocated.log`, `warp.log`, `ruff-touched.log`,
`build.log`. The shell exits 1 only on final whole-repository
`uv run --frozen ruff check . --output-format json`: **64 existing errors**, all
in untouched `gpu_qp/scripts` and `gpu_unconstrained/scripts` supplement paths.
Global lint is NOT clean; no unrelated cleanup. Details `ruff-all.json`.

`sha256sum --check /tmp/opencode/go2jump-stage2-20261202/deployment-source.sha256`
passed (`deployment-source.log`): existing deployment sources, including the
new Stage 1 custom implementation, were not changed by this reward work.
No actor observation, hardware control, gain/EMA, trigger/reset/clock, launch
criterion, completion or timeout change.

Wheel installed without dependencies into a temporary isolated target; corrected
`uv run --frozen python -I` import audit verifies installed module origin,
registered aligned weight 5, full 0.45–0.65 range, new reader, and absence of the
term from explicit legacy runner weights. PASS (`wheel-install.log`,
`wheel-import-rerun.log`). First inline audit incorrectly imported the registry
module instead of its registry instance and raised `AttributeError`; preserved
in `wheel-import.log`, corrected only the audit harness, not package code.
No bundled-assets or learned-policy claim follows from this import check.

Independent read-only review found no concrete actionable reward-contract
issues; no tests or simulations were run by that reviewer. Accounting and
integration are verified, **learned settling is untested**. Full-range fresh
training still requires a separate budget/launch authorization; especially
monitor hard-predicate sparsity, smaller-hop settling incentives, launch and
height outcomes independently, and all failure denominators by commanded
height. No training, hardware, staging, commit, archive or default deployment
promotion performed in this session.

### Verification result — V30 final workspace audit

`git diff --check`, frozen deployment-source SHA verification, and the
100000-byte limit across all 30 ongoing-session modified/new files: PASS.
Root plan 99882 bytes; this continuation remains well below the limit. CORL
still aligned at the baseline commit; no staging/commit, source revert, or
sibling `.opencode` change. The final check log is `deployment-source-final.log`
in the V30 evidence directory; size/whitespace output is terminal evidence.
Only documentation changed after the complete implementation gate. Plan remains
active awaiting user direction; verification is not task completion/archive or
authorization for fresh training.

## Exec — 2026-12-02 — phase edit (V31 — fresh aligned settling study)

User answered **Approve Edit +1000**: exactly one fresh 1,000-update run,
no parent/checkpoint/optimizer restoration, no automatic continuation, hardware
use, commit or archive. Preserve the current approved aligned software profile
and all existing weights, including the new touchdown-stability weight **5**;
commanded peak body-height range remains **0.45–0.65 m**, not a low-height-only
curriculum. Initial readiness and takeoff discovery may still be challenging.

Fresh-start controls: seed 17; CUDA/Warp; **2048 worlds × 32 policy steps**,
65,536 transitions/update, 65,536,000 over the full budget; minibatch 32,768,
24 maximum gradient steps; control/actor 100 Hz, native physics 200 Hz,
decimation 2; physical discount/GAE horizons 2.0/0.4 s derive gamma 0.995 and
lambda 0.975. Simulated PD **80/2** is the explicitly approved temporary
exception to the unchanged deployment 30/2; EMA remains 95 ms. Same 47 actor
inputs (no privileged linear velocity), 51 critic inputs, 12 residual actions,
nominal posture, fixed 2 Hz oscillator and previous-applied-action history.
New networks and empty Adam states, 12 initial learned sigmas equal to 1;
fresh world/clock/phase/EMA state, one scheduled command per physical episode
after 0.3 + U[0,1] s independent of measured readiness. Manual rearm remains
operator driven, never automatic touchdown → actor-time −1.

Reward/runtime contract: concave C(q)=2q−q², best-attained launch progress,
simultaneous contact-and-body-velocity exit, valid-launch-required completion
and recovery. Launch weight 10, delay 1.1, readiness progress/completion 1/5,
touchdown stability 5; all other coefficients unchanged. Underpowered genuine
flight/touchdown can earn new settling guidance but cannot become a qualified
landing success merely by receiving it. Best-hold credit is bounded and resets
only on actual world/event reset. No controller/reward redesign in this run.

Half-finished check: V30 implementation is verified, no V31 training started
before this authorization. Product HEAD `faeb390d386d19cf2c4a5406b57378d7223980b1`,
branch `bh574/final/dev/jump`, five ahead of configured upstream; same ongoing
dirty Stage 1/2/V30 source and docs preserved. CORL aligned at its recorded
baseline; sibling `.opencode` fourteen pre-existing dirty entries untouched.
Snapshots `/tmp/opencode/go2jump-fresh-settling-20261202/baseline-{product,config}.log`.
GPU was idle before setup; no unrelated processes are stopped. Current train/
play help captured in the same evidence directory.

Prediction and falsifier: settling progress should become available after
actual touchdown even when ballistic height qualification fails. We expect
some discovery of longer quiet holds, not guaranteed qualified recovery in
1,000 updates. A nonzero shaped reward alone is insufficient: separately report
hold durations, valid launches, qualified landing/recovery, post-touchdown
support-loss episodes and physical failures for every height. Flat zero landing
reward means unlearned, not a successful plateau. Historical old-controller
studies are context, not a matched causal weight-5 ablation.

Verification protocol: fresh-only launcher/config/initial-state/saved-config
round-trip tests, real CPU prepare-only setup before learning, then fixed final
checkpoint **1000**, not selected retrospectively. Record 100-update reward
curves and final-200 versus preceding-200 descriptive changes. No plateau-based
extension is authorized. Evaluate deterministic mean policies on CPU and Warp,
seed 17, 16 replicas each at **0.45, 0.50, 0.55, 0.60, 0.65 m**, retaining all
failure denominators. Aligned evaluation must rearm once and trigger after a
fixed preparation interval independent of physical readiness; the old helper's
legacy readiness-gated protocol must not silently block the new software API.
Report height error only for eligible measured apices, and settled stability
separately from qualified success. Physics-step post-touchdown contact/hold/
upward-motion diagnostics distinguish renewed support losses from successful
settling; force thresholds or an upward rebound alone do not prove intentional
commanded rejumping. Source hashes, configurations, metadata, checkpoints and
evidence paths accompany actual results below.

### Verification result — V31 fresh startup and study wiring

Command: `uv run --frozen python -m pytest
tests/unit_tests/test_go2jump_fresh_settling.py -q`, and frozen-uv Ruff format/
check on the new launcher/test. Expect explicit no-resume fresh state, aligned
config/weights/geometry, exact source-snapshot round-trip and cleanup; no learning
on the prepare-only path. Actual **62 tests passed**, scoped Ruff passed. The
delegate also reported 111 combined nearby tests passing. No historical legacy
launcher is repurposed as if it selected aligned settings.

Real command (product root, OMP/MKL threads 1):

```bash
uv run --frozen python docs/plans/supplements/jump_controller/train_fresh_settling.py \
  --prepare-only --device cpu --num_envs 2 \
  --run_name jump-v31-settling-cpucheck-20261202-a
```

Actual startup **PASS**: artifact
`logs/go2jump/Dec02_22-21-38_jump-v31-settling-cpucheck-20261202-a/` audits
iteration/timestep zero, empty actor/critic optimizer states, initial learned
sigma vector of ones, current aligned raw snapshot and actual runtime configs,
all selectors/weights, 47/51 observations and 12 actions. Actual preparation
geometry is **two CPU worlds**, not the intended training geometry; no learning
call occurs. Logs in `/tmp/opencode/go2jump-fresh-settling-20261202/`:
`launcher-tests.log`, `launcher-ruff.log`, `prepare.log`.

Evaluator implementation consequence: legacy artifacts retain their original
ready-gated behavior. Explicit `deploy_v1` evaluation rearms once after reset,
latches the requested goal only at the accepted command at 0.3 s, never waits
for physical readiness and never resets actor elapsed time on touchdown.
Aligned trigger failure is not mislabeled physical readiness failure. Optional
`--physics_diagnostics` adds read-only 200 Hz stable-hold and post-touchdown
threshold-support-loss observations, restores its hook, and excludes subsequent
completed-world control transitions. Same ordinary/terminal reward dt/masks and
all failure denominators retained. Post-touchdown support loss is **not** proof
of a commanded re-jump. New study metadata must explicitly restore best-progress
accounting, with existing strict concave/exit/landing selection checks.
Delegate reported **294 focused CPU tests and Ruff passed** for these changes;
real CPU evaluation smoke and the full project gate follow before training.

### Verification result — V31 project gate and smoke-harness correction

Commands (frozen uv, product root, OMP/MKL threads 1): `python -m pytest -q`;
`python -m pytest gym learning -q`; `python -m pytest
tests/unit_tests/test_go2jump_warp.py tests/unit_tests/test_go2jump_aligned_warp.py
-q -m warp`; four touched launcher/evaluator/test files Ruff format/check.
Expectation: preserve existing legacy/aligned/controller/reward regressions and
execute both native Warp checks before the fresh run. Actual **2083 default
unit tests passed, 106 deselected; 52 colocated passed, 9 skipped, 1 deselected;
2 real Warp tests passed**; scoped formatting and lint passed. Logs `unit.log`,
`colocated.log`, `warp.log`, `ruff.log` in the V31 evidence directory.

Separate untrained CPU evaluation command: `uv run --frozen python
/tmp/opencode/go2jump-fresh-settling-20261202/evaluation_smoke.py`. Expected two
fresh worlds exercise fixed-delay commands and read-only physics diagnostics,
with zero learning/optimizer updates. First attempt stopped **before evaluation**
on `AttributeError: 'PPO2' object has no attribute 'switch_to_eval'`: the temporary
script called the algorithm instead of the runner's public evaluation API.
Corrected only the temporary harness to `runner.switch_to_eval()` and changed
its run label from suffix `a` to `b`; no production controller or reward edits.
Failed log `evaluation-smoke.log` retained. Corrected smoke/build/source-preservation
and whole-repository lint results follow; no training began on the failed harness.

Corrected smoke **PASS**: two untrained CPU worlds accepted their one command
at exactly 0.30 s independent of readiness; both later reached the existing
event deadline without flight, touchdown, failure or unfinished horizon. Physics
observer restored its hook; reward/credit bounds passed; iteration remained zero
and both optimizers remained empty. This validates evaluation wiring, **not**
learned behavior. Logs `evaluation-smoke-rerun.log`, `evaluation-smoke.json`.
Wheel build and frozen existing deployment-source hashes **PASS** (`build.log`,
`deployment-source.log`); core/config/custom pretraining hash check also passed.
Whole-repository Ruff still reports exactly **64 pre-existing errors**, all in
untouched GPU QP/unconstrained supplement scripts (`ruff-all.json`). The shell's
final exit 1 is this baseline lint failure, not a smoke/test/build failure; do
not claim global lint is clean or optional skips establish backend execution.

Approved training command, product root, with OMP/MKL threads 1:

```bash
uv run --frozen python docs/plans/supplements/jump_controller/train_fresh_settling.py \
  --run_name jump-v31-fresh-settling-20261202-a
```

Tee `/tmp/opencode/go2jump-fresh-settling-20261202/training.log`. One fresh run,
fixed 1,000 updates, no checkpoint continuation. Save every 100; evaluate the
prespecified final 1000 artifact. All learning-source/profile values above are
frozen before launch. No automatic extension, controller change, hardware use,
staging or commit.

### Verification result — V31 completed training and artifact audit

The approved command completed exactly **1,000 fresh updates**, with final
artifact `logs/go2jump/Dec02_22-25-14_jump-v31-fresh-settling-20261202-a/model_1000.pt`.
Checkpoint SHA256:
`d69aeee1f0c11ce90c78eeceb7456207893f335a1f72c846cb8a13bd158eedfb`.
Saved task SHA256:
`16521bab9c99f56cc055d8f7b5f9dce69db27bb5bd43e5ecc32f9498009cf1a6`.
No parent checkpoint or optimizer restore; initial model 0 has both optimizer
state dictionaries empty and all 12 learned sigmas exactly 1. Initial/final
checkpoint tensors finite, exact current aligned config/weights/controller
version/geometry audited. Final mean sigma **0.352769345**, still learned rather
than held or floored. All control/profile sources remained unchanged.

Artifact command: frozen-uv Python
`/tmp/opencode/go2jump-fresh-settling-20261202/summarize_training.py <run>`;
expect 1,000 records, correct fresh initialization and fixed profile, finite
learning/task values, exact budget and meaningful unrounded reward curves.
Actual **PASS**, `training-summary.json`. The first **10** relative log rows have
undefined episode reward/time averages while no episode has yet finished;
all 1,000 task/learner records are finite, and remaining **990** episode-average
records are defined. Means use available finite episode rows; counter and sample
denominators retain all 1,000 updates. Budget: **65,536,000 control transitions**,
**131,072,000 physics steps** (new decimation 2, not historical decimation 4).
No additional training is authorized.

Mean logged episode-normalized reward rates (not raw return or velocity):

| Updates | Launch progress | Touchdown stability | Apex | Qualified landing |
|---|---:|---:|---:|---:|
| 1–100 | 3.335835754 | 0.0154207443 | 0.578207847 | 0 |
| 101–200 | 2.920855978 | 0.0017849985 | 0.635828521 | 0 |
| 201–300 | 2.856496286 | 0 | 0.689115230 | 0 |
| 301–400 | 2.680903003 | 0.0000809228 | 0.573873089 | 0 |
| 401–500 | 2.666373663 | 0.0000552995 | 0.573106453 | 0 |
| 501–600 | 2.665613086 | 0.0000228129 | 0.564478267 | 0 |
| 601–700 | 2.623557308 | 0.0000173499 | 0.519887674 | 0 |
| 701–800 | 2.660527790 | 0.0000037764 | 0.513372502 | 0 |
| 801–900 | 2.639591861 | 0.0000128554 | 0.528007739 | 0 |
| 901–1000 | 2.563465106 | 0.0000029138 | 0.535463449 | 0 |

New settling credit is genuinely enabled: **156** of 990 defined iteration log
windows are nonzero, max logged rate 0.083042905. These are logging windows,
**not** 156 event counts. It becomes extremely rare, not increasingly useful:
final-200 mean **0.00000788458** versus preceding-200 **0.00001056315**, a 25.36%
decrease. Whole-budget mean 0.001601980 is dominated by early windows. Qualified
landing and readiness completion remain exactly zero in all defined windows.

Descriptive final-200 versus prior-200 symmetric changes using the historical
5%/1e−5 rule: launch **2.642042549 → 2.601528484**, −1.53%, flat; total
**2.348038665 → 2.326929291**, −0.90%, flat. **Not all terms are flat**: drift and
delay costs worsen, while tilt/torque/unsafe/terminal-contact costs improve;
tiny settling credit changes without being learned. No rule authorizes an
extension in this fixed-budget experiment. Flat zero landing is unlearned.

Lifetime generated task counters: best-readiness progress 642.616618 units,
readiness completions 0, stable pretrigger physics samples 61,274, accepted
commands 183,728, finished episodes 182,346. The retained legacy-named
`metric_readiness_deadlines` counter is 155,672; its code counts deadline
outcomes with no historical ready hold, **not blocked aligned triggers**. It
must not be reported as 155,672 readiness-gated command failures: aligned
commands deliberately ignore physical readiness. Whole-budget reward-rate,
per-action sigma, all-component changes and exact counter/window data are in
`training-summary.json`; stdout's rounded `0.00` was insufficient evidence.

### Verification result — V31 fixed final height-stratified evaluation

Commands from product root (frozen uv, OMP/MKL threads 1):

```bash
uv run --frozen python docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run Dec02_22-25-14_jump-v31-fresh-settling-20261202-a \
  --checkpoint 1000 --original_cfg --device cuda:0 --seed 17 --replicas 16 \
  --heights 0.45 0.50 0.55 0.60 0.65 --physics_diagnostics \
  --output /tmp/opencode/go2jump-fresh-settling-20261202/eval-warp.json
```

Repeat with `--device cpu` and `eval-cpu.json`; local `compare_evaluation.py`
writes `evaluation-summary.json`. Expect correctly versioned same-checkpoint
mean inference, fixed software trigger, all failure denominators, independent
stable-hold/qualified-recovery measures, no post-touchdown observation reset or
state intervention. Actual artifact/protocol/invariants **PASS**; desired safe
recovery **NOT MET**. Both backends use the training task hash/config/weights,
100 Hz control sampling and 200 Hz physics observations. Observer hooks restored.

Every case has 16 nominal replicas/backend. All **160/160** accept the fixed
0.30 s command and record confirmed flight, first apex and touchdown. All 160
end at the existing event deadline: **zero physical failures**, trigger failures
or unfinished horizons. **Zero qualified landing/recovery, zero new settling
payment, and zero physical stable samples after touchdown** in these deterministic
nominal probes. A zero hold here is stricter than merely failing the 0.20 s
criterion: no sampled instant met the complete support/motion predicate.

| Goal m | Valid launch Warp / CPU | Landing/recovery Warp / CPU | Mean first-apex abs error Warp / CPU, m | Max physical stable hold |
|---|---:|---:|---:|---:|
| 0.45 | 16/16 / 16/16 | 0/16 / 0/16 | 0.049589 / 0.049590 | 0 |
| 0.50 | 16/16 / 16/16 | 0/16 / 0/16 | 0.000378 / 0.000377 | 0 |
| 0.55 | 16/16 / 16/16 | 0/16 / 0/16 | 0.050339 / 0.050338 | 0 |
| 0.60 | 0/16 / 0/16 | 0/16 / 0/16 | 0.100290 / 0.100289 | 0 |
| 0.65 | 0/16 / 0/16 | 0/16 / 0/16 | 0.150231 / 0.150230 | 0 |

First scored apices are approximately **0.500 m across commands**, not reliable
height tracking; a valid launch latch and the first-apex error are distinct
measurements, not interchangeable success definitions. Mean active upward
maxima sampled at **100 Hz** are Warp 2.10808/2.12567/2.13254/2.11866/2.11184 m/s
and CPU 2.10809/2.12568/2.13255/2.11867/2.11185, ordered by height. Physics-rate
post-touchdown support-loss episodes total **16/48/48/48/16 per backend**; every
replica has at least one later threshold-unloaded episode. Post-touchdown maxima
are about 2.13–2.15 m/s. These show renewed physical motion but do **not alone**
prove fresh commanded jumps rather than rebounds. A separate bounded CPU
joint/phase replay at 0.45/0.55 m addresses that distinction below.

Raw common quadratic score means (sum unweighted 200 Hz integral / sum actual
eligible launch duration), Warp/CPU by height: 1/1, 1/1,
0.211310/0.211312, 0.055792/0.055793, 0.041225/0.041226. At 0.45/0.50 each
case integrates only **0.080 replica-seconds** before qualification; a saturated
average of 1 over this tiny interval is not a physical performance score and
cannot be compared as equal exposure to 47.92 seconds at the higher goals.
The scheduled command may occur amid pre-existing motion; the replay must
check the pretrigger trajectory before attributing all push-off to the command.

Limits: one training seed, correlated nominal replicas (near-identical CPU
trajectories), not 160 independent generalization trials. Mean inference differs
from stochastic training. Control-sampled maxima are not true physics extrema;
first scored apex is not the global trajectory maximum. Remaining height,
occupancy, qualification and exposure influence score ratios. No matched
current-controller no-Extra4 training control was run, so historical improvements
or regressions cannot be attributed causally to this term alone. No extra
training, hardware use, controller/reward tuning, default promotion, commit or
archive is authorized by these results.

### Verification result — V31 phase-resolved joint and stability inspection

Bounded read-only follow-up completed **32 CPU trials**, 16 at 0.45 m and 16 at
0.55 m, same checkpoint, saved configuration, seed 17 and deterministic mean
inference. No completed trial rerun, actor-input intervention, control/RNG
write, training, GUI, hardware or product-source change. Temporary observer
calls each original update once and then copies actual/raw/applied-target
joints, root/contact state, lifecycle and new reward buffers at 200 Hz. All
outcomes retained through first-control-done; batch physics may still step
finished worlds while others finish, but later observations/credit are excluded.

Commands from product root, frozen uv:

```bash
uv run --frozen python /tmp/opencode/go2jump-fresh-settling-20261202/motion-inspection/inspect_motion.py
uv run --frozen python /tmp/opencode/go2jump-fresh-settling-20261202/motion-inspection/analyze.py
uv run --frozen python /tmp/opencode/go2jump-fresh-settling-20261202/motion-inspection/verify_saved_config.py
```

Expectation: distinguish a push associated with the command from motion already
underway, then separate fresh post-touchdown motor extension from passive
support loss; measure stable-hold blockers independently of launch qualification.
Actual **measurement/provenance PASS**, desired command-conditioned single jump
and settled recovery **NOT MET**. Report, summary, provenance and NPZ evidence:
`/tmp/opencode/go2jump-fresh-settling-20261202/motion-inspection/REPORT.md`.

**Initial push precedes the command.** In both height cases, upward onset is
**0.195 s**, before the scheduled **0.300 s** trigger. The preceding root-height
dip reaches about **0.206 m at 0.185 s**. The first supported applied-target/actual
calf extension averages approximately **0.631/0.329 rad** and upward speed peaks
near **2.000 m/s at 0.280 s**. Pretrigger root/contact/raw/applied commands and
actual joints are bitwise equal across heights. At the exact trigger, all 32
worlds are already upward at approximately **1.798 m/s**; representative root
height is **0.355336 m**, with one foot still carrying **29.45 N**. None is
airborne at that instant, though earlier pretrigger support loss exists.
The postcommand flight latches at **0.310 s**, first apex is near 0.500 m at
0.470 s, first touchdown **0.615 s**. Thus the first flight is **not evidence of
a push initiated by the software command**; subsequent modulation is possible,
but no causal intervention was made.

**Fresh supported extension after touchdown is present.** All 16 replicas per
height show both new applied-target and actual calf extension followed by
support loss under the declared threshold test. At 0.45 m the second upward
episode starts **0.760 s**, peaks **2.131 m/s at 0.825 s**, with target/actual
extension approximately **0.852/0.634 rad**, and support loss beginning 0.845 s.
At 0.55 m it starts **0.765 s**, peaks **2.152 m/s**, with extension
**0.832/0.630 rad** before renewed support loss. This is stronger evidence than
labeling a force-threshold rebound as a commanded jump, but remains descriptive
association, not proof of the policy's causal objective. Smaller later motion
fails the strong-extension threshold and remains ambiguous.

Qualification timing explains the primary table: at **0.45 m**, all qualify at
0.310 s before first touchdown; at **0.55 m**, all are still unqualified at first
touchdown and second-push onset, and qualify only at **0.845 s during later
motion**. Eventual 16/16 valid-launch latches at 0.55 m therefore must **not** be
reported as 16 first-push successes. Phase-wise unqualified intervals are kept
separately from final ever-qualified cohorts.

**No instantaneous physical settling is sampled in any of the 32 trials.**
Unrounded maximum physical stable hold, new reward best fraction, raw credit and
weighted payment are all exactly **zero**, regardless of launch qualification.
For the representative world, tilt fails the **10°** condition throughout the
post-touchdown interval: minimum tilt approximately **10.254° / 10.372°** for
0.45/0.55 m. Other overlapping failures are incomplete all-four support
(1.865/1.780 s), full linear speed (1.040/0.985 s) and angular speed
(0.895/0.900 s); no forbidden contact contributes to these durations. Durations
overlap and must not be added. All trials reach deadline without qualified
landing/recovery. This directly demonstrates the hard-predicate sparsity for
these trajectories, not a missing reward reader or rounded small payment.

Payment accounting samples cumulative pulses only once per 100 Hz control,
not twice at 200 Hz. Declared strong-extension check requires applied-target
AND actual mean calf extension >0.15 rad from 100 ms before upward onset to
the peak, with at least 10 ms supported in that interval; upward episode needs
vz>0.1 m/s for at least 20 ms and peak≥0.2. Raw-height extrema use 5 mm reversal
hysteresis, no smoothing. These thresholds are diagnostic definitions, not new
training or deployment gates. Single seed/two heights/correlated replicas and
post-warmup start remain explicit limitations.

Provenance: 164 recorded checkpoint/current-source/config/run-metadata files
unchanged by SHA, including custom deployment sources, and product git status
unchanged by the temporary replay. Saved original configs were independently
reread without constructing another environment and matched canonical logical
hashes; saved-archive after-only byte hashes are labeled, not retroactively
claimed as a before/after comparison. Offline NumPy-boolean serialization and
registry-module-versus-singleton analysis harness errors were corrected from
saved data/configs only; no completed physical trial rerun or source fix.

### V31 consequences and budget boundary

The fresh aligned policy discovers substantial upward pushes but does not
learn to wait for the command, settle after touchdown, or track the full height
range. Both late event qualification and precommand movement must be retained
when interpreting apparent launch success. The new hard-gated progress term is
correctly bounded and sometimes paid during stochastic training, yet provides
no signal on these final nominal trajectories because instantaneous stability
is never achieved. It is therefore **not** evidence of learned landing merely
because launch/total reward is flat or deadlines replace crashes.

No unique cause is isolated: strict all-at-once stability gating, preparation
incentives, lifecycle observability, short credit propagation, finite training
and coordinated command discovery remain hypotheses. This experiment has no
matched current-profile no-Extra4 control. Results do not justify silently
loosening thresholds, automatically resetting actor time at touchdown, changing
weights, extending training, or claiming hardware safety. **Exactly the approved
1,000 updates were consumed; no automatic continuation, commit or archive.**

### Verification result — V31 final workspace audit

Commands: Ruff format/check on all 22 ongoing modified/new Python files,
`git diff --check`, pretraining core/config/custom SHA verification, frozen
deployment-source SHA manifest, JSON checkpoint/task/reward-config and final
landing/payment invariants, plus session file-size guard. Actual **PASS**:
all 160 final records consistent with the stated deadline/no-settling outcome;
32 session paths ≤100,000 bytes, root plan 99,892 bytes and this continuation
60,308 bytes before this short audit entry. CORL remains at baseline
`02c9aa6ffbbf75229b9272d677b23684efd39da3`. Terminal audit evidence; deployment
hash log `.../go2jump-fresh-settling-20261202/deployment-source-final.log`.
No behavioral source edits after the 2,083-unit / 52-colocated / 2-real-Warp
gate; evaluator sampling-frequency description alone was corrected and its
240 regressions/scoped style passed. Whole-repo Ruff retains 64 unrelated
baseline GPU-study errors, not a clean global gate. Sibling `.opencode` dirt,
pre-session changes and unpushed commits preserved; no staging, commit, archive,
hardware operation or extra training.

## Exec — 2026-12-02 — phase edit (V32 — aligned all-term plateau continuation)

User explicitly answered **Approve Edit max +3000**: continue the fresh V31
checkpoint 1000 unchanged, in blocks of exactly 1,000 additional updates,
checking after 2000, 3000 and (if reached) 4000. Stop earlier if all terms are
flat; **never exceed checkpoint 4000 / 3,000 new updates**. This is separate
authorization after V31's fixed budget, not a retrospective extension of it.
No hardware use, commit, archive, intervention or tuning is approved.

Pinned initial parent:
`logs/go2jump/Dec02_22-25-14_jump-v31-fresh-settling-20261202-a/model_1000.pt`,
SHA256 `d69aeee1f0c11ce90c78eeceb7456207893f335a1f72c846cb8a13bd158eedfb`.
V31 is fully verified; V32 starts fresh execution, not a partially trained
continuation. Restore actor, critic and both optimizer trees exactly from each
actual parent; preserve learned sigma and align the separate adaptive learning
rate scalar to the restored actor optimizer LR. Simulator/RNG/world counters
start anew with seed 17, so this is not an exact trajectory resume.

**Fixed stopping contract:** use every configured ordinary reward component,
every termination component and `rewards/total_rewards`, including Extra 4.
After each completed block, compare signed means P over relative updates
601–800 and L over 801–1000:

`D = abs(L-P) / max(abs(P), abs(L), 1e-5)`.

A component is flat iff D ≤ 0.05; stop iff **all** components and total are
flat. Improvement and deterioration both count as change. Exactly 5% is flat;
zero-to-zero landing is flat but **UNLEARNED**, not successful landing.
The 1e−5 value is a denominator floor, not a rule to discard small components.
Require complete consistent finite configured keysets/windows; missing or
nonfinite data fails verification rather than authorizing more training.
Recompute decisions from actual parent vitals, not a cached permit. The first
block has new user authorization even if the parent has flat terms. At the
hard cap eligible extra updates are zero regardless of descriptive flatness.

Everything else remains V31: aligned `deploy_v1`, simulated 80/2 exception,
100 Hz control / 200 Hz physics, EMA 95 ms, 47 actor / 51 critic / 12 actions,
fixed 2 Hz oscillator and previous-applied-residual observation. Concave
C(q)=2q−q², best-progress accounting, simultaneous contact-and-velocity exit,
valid-launch completion/recovery; launch 10, delay 1.1, readiness 1/5,
touchdown-stability 5, other weights unchanged. Full height range 0.45–0.65 m,
one command per physical episode after 0.3+U[0,1] s independent of readiness;
no automatic touchdown timer reset. CUDA2048×32 / 65,536 transitions per
update, minibatch32,768 / maximum24 gradient steps, gamma0.995 / lambda0.975,
physical horizons2.0/0.4 s, save every100. Each block adds **65,536,000**
control transitions and **131,072,000** physics steps. No reward/controller/
observation change or hidden new height curriculum.

Hypothesis: longer unchanged optimization might improve preparation and
settling, but V31 showed precommand pushes and no final instantaneous stable
post-touchdown samples. The hard-predicate shaping may remain unlearned;
all-term flatness or exhausted budget without qualified recovery is a negative
behavioral result, not hardware readiness. No matched alternative objective is
being tested, so do not isolate a causal reason from this continuation.

Verification: new bounded study routing/parent hashes/config snapshots/actual
four-state restoration/LR/unchanged-sigma/strict full-keyset decisions, real CPU
prepare-only before learning, portable/colocated/nativeWarp/style/build gates.
At every reached endpoint evaluate fixed checkpoint with saved configs on CPU
and Warp, seed17,16 replicas at 0.45/0.50/0.55/0.60/0.65 m, fixed .30 s software
command and read-only 200 Hz hold/support-loss diagnostics. Keep every failure
denominator, measured hold separate from ballistic qualification, first scored
apex separate from global height, force-threshold episodes separate from proof
of commanded rejumps. No new commanded-motion claim without joint trajectories.
Mean inference, one seed and correlated nominal replicas are not robustness
evidence; height/occupancy/exposure influence reward rates and common scores.

Baseline remains product branch `bh574/final/dev/jump`, five ahead of configured
upstream, ongoing Stage1/Stage2/V30/V31 source and docs preserved; CORL aligned,
sibling `.opencode` dirt untouched. Snapshots:
`/tmp/opencode/go2jump-settling-plateau-20261202/baseline-{product,config}.log`.
GPU initially idle (873 MiB); no unrelated processes stopped. Existing deployment
sources remain frozen. Details/results below are actual Exec, preserving prior
curriculum rather than rewriting historical budgets or failures.

### Verification result — V32 launcher and evaluator wiring

New experiment-local `train_settling_plateau.py` and synthetic regression file
are implemented; evaluator/test changes only recognize the resumed aligned study
kind and strict selector/physics-diagnostic routing. Existing training task,
controller, reward math/weights, deployment code and historical launchers are
unchanged. One invocation performs one 1,000-update block; the executor invokes
the next block only if the approved actual-vitals gate permits it.

Delegate scoped tests: **71 passed**, assigned-file Ruff format/lint **PASS**.
They cover exact all-reward decision reuse, aligned profile and fresh-parent
claims, recursive hashes/configs/metadata/actual-vitals checks, complete keysets
including Extra4, four-tree restoration/LR/sigma/config snapshots and hard cap.
No delegate simulator setup, training, build, hardware or commit. This is wiring
evidence, not learned-landing evidence; real prepare-only and full gates below.

Local artifact analysis is separate temporary tooling:
`/tmp/opencode/go2jump-settling-plateau-20261202/summarize_block.py` audits exact
initial actor/critic/optimizer states against the actual parent, finite final
tensors, 1,000 records and complete recomputed saved decisions; it retains all
counter/sample denominators while reporting empty-history episode averages
separately. `compare_block.py <prefix>` validates final checkpoint/config/hash
and qualified-payment bounds and aggregates all five height cases on CPU/Warp.
No learning/controller changes are made by these JSON/checkpoint analyses.

### Verification result — V32 full preflight and real restoration

Commands from product root, frozen uv / OMP/MKL threads 1: four touched-file
Ruff format/check; `python -m pytest -q`; `python -m pytest gym learning -q`;
`python -m pytest tests/unit_tests/test_go2jump_warp.py tests/unit_tests/test_go2jump_aligned_warp.py -q -m warp`;
new launcher with pinned parent1000/SHA above, `--prepare-only --device cpu
--num-envs 2 --run-name jump-v32-prepare-20261202-a`; `uv build --wheel`;
frozen deployment source SHA manifest and full-repository Ruff JSON.

Expectation: portable/native correctness, exact restored parent and unchanged
profile, no learning during preparation, then build/source preservation.
Actual **2,149 default unit passed / 106 deselected; 52 colocated passed /
9 skipped / 1 deselected; 2 real Warp passed; scoped style, wheel build and
deployment hashes PASS**. Real CPU prepare artifact:
`logs/go2jump/Dec02_23-10-33_jump-v32-prepare-20261202-a`.
All four actor/critic/optimizer restoration flags true; restored sigma not reset.
Adaptive scalar **0.001 → restored actor optimizer LR 0.00013168724279835395**;
critic optimizer LR remains 0.001. Correct selectors, weights, snapshots,
additional1000/start1000/final2000 audits passed. Actual two-world geometry is
recorded honestly; this prepare-only run did not learn and is not GPU rollout
evidence. No configuration or parent mutation.

Logs: `/tmp/opencode/go2jump-settling-plateau-20261202/{ruff,unit,colocated,warp,prepare,build,deployment-source}.log`.
Whole Ruff retains exactly **64** unrelated existing GPU-study-script errors,
all in untouched `gpu_qp/scripts` or `gpu_unconstrained/scripts`; that final
command explains shell exit1, not a test/restore/build failure. Global lint is
not claimed clean; optional skips are not hardware/backend proof.

Approved first-block command (independent fresh simulator/RNG, restored policy):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/train_settling_plateau.py \
  --parent-run Dec02_22-25-14_jump-v31-fresh-settling-20261202-a \
  --checkpoint 1000 \
  --parent-sha256 d69aeee1f0c11ce90c78eeceb7456207893f335a1f72c846cb8a13bd158eedfb \
  --run-name jump-v32-settling2000-20261202-a
```

Tee `.../go2jump-settling-plateau-20261202/stage2000-training.log`. Exactly
1,000 new updates, checkpoint2000 fixed for subsequent evaluation and decision.
The approved gate—not elapsed wall time or an appealing video—determines
whether another block is allowed. No tuning/default promotion/hardware/commit.

### Verification result — V32 checkpoint2000 training and all-term decision

The approved first block completed, updates **1001–2000**, not a fresh restart:
`logs/go2jump/Dec02_23-11-26_jump-v32-settling2000-20261202-a/model_2000.pt`.
Checkpoint SHA256:
`9b3e68720bc72d14742d12a88bf03e0cccf5c17d2432be6fe10fec91566c3e64`.
All four startup restoration flags true; sigma preserved at load and learned
normally thereafter. Adaptive LR alignment remains the preflight value above.
Exactly 1,000 new vitals rows; 65,536,000 new control transitions and 131,072,000
physics substeps. Counter totals restart with fresh simulator worlds, not parent
lifetime totals. They finish at accepted203731 / finished202286 /
legacy-named readiness-deadlines70767; the latter includes accepted aligned
events without pretrigger readiness, **not command rejection**. Readiness
progress/completions/stable-pretrigger-sample counters remain zero. Final mean
learned sigma **0.1565723270**.

Mean logged episode-normalized reward rates (not raw event counts, velocities
or returns). The first block's means use available finite episode averages;
counter/sample denominators retain all updates:

| Updates | Launch progress | New settling progress | Qualified landing | Apex | Total |
|---|---:|---:|---:|---:|---:|
|1001–1100|2.963194|0.00006169|0|0.677465|2.333886|
|1101–1200|2.614352|0.00028543|0|0.541436|2.362517|
|1201–1300|2.599683|0.00445731|0|0.547633|2.408325|
|1301–1400|2.877094|1.047123|0.559510|0.629727|4.257979|
|1401–1500|3.283340|1.646542|1.072144|0.721617|5.459191|
|1501–1600|3.296142|1.669689|1.020497|0.732217|5.327664|
|1601–1700|3.285527|1.656524|0.989481|0.745523|5.214212|
|1701–1800|3.315450|1.589938|0.916752|0.726888|5.011992|
|1801–1900|3.330759|1.536732|0.923827|0.752021|5.106565|
|1901–2000|3.296810|1.515193|0.942055|0.736905|5.337533|

Unlike V31, **qualified landing reward is now nonzero in training**. This is
promising task-defined settling evidence under sampled actions/randomized
episodes, not yet a deterministic per-height success rate or proof that the
push is initiated by the command. Fixed2000 endpoint probes are separate.

Approved rule recomputed from actual rows1601–1800 versus1801–2000:
**not all flat**, permit one next1,000 block (subject to remaining cap4000).
Non-flat signed means and symmetric changes:

| Term | Previous200 | Final200 | Change | Direction |
|---|---:|---:|---:|---|
|Drift|−0.08647419|−0.09183447|5.8369%|worse|
|Terminal unsafe|−0.80967068|−0.59151226|26.9441%|better|
|Tilt|−0.03374975|−0.03698905|8.7575%|worse|
|Torque|−0.00069757|−0.00074670|6.5801%|worse|
|New settling|1.62323080|1.52596278|5.9922%|decrease|
|Unsafe|−0.00006297|−0.00012657|50.2483%|worse|

All remaining terms flat: action-change0.1228%, apex1.1092%,
landing2.1168%, launch-delay0.2360%, launch-progress0.4012%, postmotion2.5115%,
readiness progress/completion0%, total2.0863%. Landing is no longer zero, but
flat logged landing reward does not establish reliable recovery. The approved
gate treats deterioration as change too; it is not an improvement-only rule.
`all_flat=false`, `plateau=false`, `continue=true`,
`eligible_extra_updates=1000`, `budget_exhausted=false`.

Audit command: frozen-uv local
`/tmp/opencode/go2jump-settling-plateau-20261202/summarize_block.py <run>`;
expected exact parent/four initial trees, finite tensors, unchanged profile,
complete decision keys and persisted/recomputed decision agreement. Artifact
audit and fixed2000 physical results are recorded next after probes complete.
Evidence: `stage2000-training.log`, `stage2000-summary.json`, and run-local
`all_reward_plateau_decision.json` under the V32 evidence/run directories.

### Verification result — V32 fixed2000 physical endpoint and next block

Commands: local `summarize_block.py <run>` (exact four initial parent trees,
parent SHA, finite checkpoints, complete 1,000-row artifact/profile/decision
audits); frozen-uv evaluator with `--checkpoint 2000 --original_cfg --device
cuda:0|cpu --seed 17 --replicas 16 --heights 0.45 0.50 0.55 0.60 0.65
--physics_diagnostics`; local `compare_block.py stage2000`.
Expectation: all failures retained, qualification distinct from physical
settling/height, optional reward bounds and first-done observations correct.
Actual **PASS** all artifact/measurement invariants. Source task SHA remains
`16521bab9c99f56cc055d8f7b5f9dce69db27bb5bd43e5ecc32f9498009cf1a6`.
Initial four model/optimizer trees equal parent; initial/final tensors finite.
Relative episode-average records1–2 are undefined before first finish:
**998** available episode means, all1,000 task/learner rows finite and included
in counter/sample denominators.

All160 trials accepted the fixed0.300s software command, confirmed flight,
apex and touchdown. No trigger failure, unfinished horizon or deadline.
Each cell below uses **16 nominal replicas/backend/height**, not independent
training seeds:

| Goal m | Warp qualified/recovered/failure | CPU qualified/recovered/failure | Mean first-apex absolute error m (Warp/CPU) |
|---|---|---|---|
|.45|16/16/0|16/16/0|.10205924/.10205929|
|.50|16/16/0|16/16/0|.05206292/.05206299|
|.55|16/16/0|16/16/0|.00206666/.00206674|
|.60|0/0/16|0/0/16|.04792937/.04792944|
|.65|0/0/16|0/0/16|.09792552/.09792551|

**96/96 lower-goal trials now complete task-defined landing and recovery**;
all64 higher-goal trials physically fail later, without qualifying launch.
This is the first aligned fresh lineage endpoint here with nonzero qualified
recovery, not proof of safe hardware operation or generalization. First scored
apices are approximately **.552m irrespective of requested goal**: good .55m
agreement is not full-range height tracking, and these are not global maxima.

Every case earns the full new shaping payment (raw fraction1, weighted about
**5.00000048**, within float32 bound) and has **zero post-touchdown ≥10ms
threshold-support-loss episodes** before first done. Read-only200Hz physical
stable-hold maxima for the displayed nominal trajectory, Warp/CPU approximately
identical: .700/.685/.635/.640/.625s for goals .45/.50/.55/.60/.65.
Thus shaping can reward real settling even at unqualified high goals; it does
not grant recovery or prevent later collapse. Lower-goal first-done body heights
are approximately .212–.216m; this is a low settled posture, not a certified
nominal standing posture. Higher-goal physical failure ends near .176m.

Mean active upward maxima sampled100Hz are approximately2.235m/s across all
goals/backends; these are not velocity at detachment or true200Hz maxima. First
apex/error, force-defined flight, qualification and quiet recovery are separate
measurements. Full timing/credit/exposure/hold/support-loss data in
`stage2000-evaluation-summary.json` and per-replica evaluator JSONs. No new
joint-command/pretrigger replay is claimed; V31's pre-command push concern is
not automatically resolved by this endpoint. One training seed, correlated
nominal replicas, first-apex/exposure/remaining-height limitations remain.

Logs/evidence under `/tmp/opencode/go2jump-settling-plateau-20261202/`:
`stage2000-summary.json`, `stage2000-eval-{warp,cpu}.{json,log}`,
`stage2000-evaluation-summary.json`. Training/harness checks PASS; reliable
full-range height-conditioned landing remains NOT established.

Since actual reward terms are not all flat, the next already-approved block
is permitted, without reward/controller/observation changes:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/train_settling_plateau.py \
  --parent-run Dec02_23-11-26_jump-v32-settling2000-20261202-a \
  --checkpoint 2000 \
  --parent-sha256 9b3e68720bc72d14742d12a88bf03e0cccf5c17d2432be6fe10fec91566c3e64 \
  --run-name jump-v32-settling3000-20261202-a
```

Tee `stage3000-training.log` in the V32 evidence directory. Exactly updates
2001–3000; fixed3000 endpoint and unchanged rule, then at most one remaining
authorized block to4000. No automatic extension beyond4000, hardware or commit.

This new policy-training authorization is separate from the earlier scripted
capability prerequisite: restored 80/2 standing and hops were demonstrated,
but no bounded 95 ms EMA script has yet reached 0.65 m. The full command range
is retained by explicit user choice, with weaker high-target outcomes expected,
not presumed impossible. Training permission is not hardware permission or a
claim that the scripted target-height prerequisite passed.

### V32 checkpoint3000 review gate — user-directed pause

After the 2001–3000 block began, the user requested an MP4 at checkpoint3000
**before any further training**, even if the unchanged plateau rule permits
continuation. This supersedes automatic scheduling of the remaining block:
audit the completed artifact, evaluate checkpoint3000, record a deterministic
0.55m clip, and pause for explicit user review. No checkpoint4000 training may
start without the user's subsequent go-ahead. The maximum authorized ceiling
remains4000; this is not an extra budget or a changed plateau threshold.

The 2001–3000 training process completed successfully. Rounded stdout is not
the plateau measurement; the saved 1,000-row vitals and final checkpoint are
being audited. No settings/core/reward changes, hardware operation or commit.

### Verification result — V32 completed2001–3000 artifact and plateau check

Command: frozen-uv local `summarize_block.py <run>` from the V32 evidence
directory. Expectation: exactly1,000 new records, unchanged configuration and
parent, exact four initial actor/critic/optimizer trees, finite checkpoint
tensors, complete configured reward keys and recomputed/persisted decision
agreement. Actual **PASS**.

Run: `logs/go2jump/Dec02_23-30-28_jump-v32-settling3000-20261202-a/`.
Checkpoint `model_3000.pt` SHA256:
`38039dfe846227d7ee186beb83c5a0cd69ad73d747fe67bbab49cb7d0d13f85c`.
Parent2000 SHA remains
`9b3e68720bc72d14742d12a88bf03e0cccf5c17d2432be6fe10fec91566c3e64`;
saved task source SHA remains
`16521bab9c99f56cc055d8f7b5f9dce69db27bb5bd43e5ecc32f9498009cf1a6`.
No sigma reset: adaptive LR scalar aligned from0.001 to restored actor LR
0.00002, critic LR0.001. Final mean learned sigma0.15095256.

Exactly updates2001–3000,65,536,000 control transitions and131,072,000 physics
samples. Only relative episode-average record1 is undefined before the first
finish: **999** available episode means, all1,000 task/learner rows finite and
retained in counter/sample denominators. Generated counters restart with new
worlds: accepted250,992, finished249,571, readiness progress/completions/stable
pretrigger samples0. Legacy-named `readiness_deadlines`6,968 includes accepted
aligned events without a ready hold; it is not a command-rejection count.

Mean logged episode-normalized rates, not physical velocities, raw returns or
event counts:

| Updates | Launch progress | New settling | Qualified landing | Apex | Total |
|---|---:|---:|---:|---:|---:|
|2001–2100|3.340593|1.477079|0.932586|0.741054|5.066857|
|2101–2200|3.579604|1.636574|0.975017|0.795244|5.419451|
|2201–2300|3.726521|1.699874|0.960048|0.826371|5.470373|
|2301–2400|3.795745|1.723305|0.966260|0.844001|5.533002|
|2401–2500|3.798774|1.726801|0.944623|0.828583|5.493579|
|2501–2600|3.837117|1.756611|0.982687|0.815952|5.651328|
|2601–2700|3.807904|1.783874|1.009428|0.799143|5.741974|
|2701–2800|3.833676|1.795463|1.014517|0.794630|5.769550|
|2801–2900|3.808741|1.802387|1.025776|0.787498|5.776860|
|2901–3000|3.794016|1.805086|1.079716|0.792107|5.892165|

Whole-block means: launch3.73266116, new settling1.72094911,
qualified landing0.98912221, apex0.80251981, delay−0.38121614,
total5.58202898. Readiness completion remains zero. Nonzero landing rates are
not a per-height recovery rate; fixed-checkpoint physical tests follow.

Unchanged rule, previous2002601–2800 versus final2002801–3000:

| Non-flat term | Previous mean | Final mean | Symmetric change | Direction |
|---|---:|---:|---:|---|
|Drift|−0.08196973|−0.09273775|11.6113%|worse|
|Terminal unsafe|−1.01808696|−0.96108752|5.5987%|better|
|Unsafe|−0.00010037|−0.00010894|7.8648%|worse|

All other components and total are flat under the approved5% rule: launch
0.5081%, settling0.7799%, landing3.8731%, total1.3497%; action-change0.5442%,
apex0.8890%, delay1.5118%, postmotion1.1927%, tilt1.3625%, torque1.2643%,
both readiness terms0%. Thus `all_flat=false`, `plateau=false`,
`continue=true`, `eligible_extra_updates=1000`, `budget_exhausted=false`.
This is descriptive eligibility only: **the user's checkpoint3000 video/review
pause overrides scheduling. No further training starts before review.**

Evidence: `stage3000-training.log`, `stage3000-summary.json` and run-local
`all_reward_plateau_decision.json`. Exact restoration/measurement agreement
PASS; physical performance and MP4 are checked separately. Deterioration counts
as non-flat by design, not proof that continuing would improve the objective.

### Verification result — V32 fixed3000 CPU/Warp endpoint

Commands: frozen-uv evaluator `--checkpoint 3000 --original_cfg --device
cuda:0|cpu --seed 17 --replicas 16 --heights 0.45 0.50 0.55 0.60 0.65
--physics_diagnostics`; local `compare_block.py stage3000`. Expectation:
unchanged checkpoint/config/selector provenance, all failure denominators,
qualified recovery distinct from shaping/height, correct bounded credit and
read-only first-done diagnostics. Actual **PASS** those artifact/measurement
invariants; reliable full-range recovery is **NOT MET**.

All160 nominal trials accepted the fixed0.300s command, confirmed flight,
first apex and touchdown. No rejected trigger, deadline or unfinished horizon.
Each backend/height cell has16 replicas (one training seed, not16 independent
training experiments):

| Goal m | Warp valid launch/recovered/failure | CPU valid launch/recovered/failure | Mean first-apex absolute error m (Warp/CPU) |
|---|---|---|---|
|.45|16/16/0|16/16/0|.07052622/.07052599|
|.50|16/16/0|16/16/0|.02058722/.02058703|
|.55|0/0/16|0/0/16|.02935291/.02935313|
|.60|0/0/16|0/0/16|.07929411/.07929424|
|.65|0/0/16|0/0/16|.12923610/.12923613|

**64/64 trials at .45–.50m complete task-defined qualified recovery. All96
at .55–.65m physically fail later without qualifying launch.** In particular,
the .55m nominal result regresses from32/32 recoveries at2000 to0/32 at3000.
More optimization and larger aggregate training rates have not guaranteed
monotonic deterministic per-height performance. No checkpoint cherry-picking
or goal-range exclusion is applied.

Every trial still earns the full new settling progress payment (raw fraction1,
weighted about5.00000048 within float32 tolerance), with maximum uninterrupted
physical stable holds approximately .700/.705/.715/.745/.739–.745s across
the five goals. Thus the policy can settle temporarily even on unqualified
trials; the shaping is not a success grant and does not prevent later failure.
Zero post-touchdown force-threshold support-loss episodes are recorded in all
160 trajectories before first done; this alone does not classify all possible
small joint motions or demonstrate indefinite stability.

First scored apices are approximately **.521m across commands**, lower than
the approximately.552m at2000, not precise height tracking or global maxima.
Mean per-world active upward maxima sampled100Hz, and common raw quadratic
200Hz score (sum integral / sum eligible launch duration):

| Goal m | Warp sampled vz m/s | CPU sampled vz m/s | Warp quadratic score | CPU quadratic score |
|---|---:|---:|---:|---:|
|.45|2.157823|2.157822|1.000000|1.000000|
|.50|2.158093|2.158092|1.000000|1.000000|
|.55|2.158360|2.158359|.06584114|.06584095|
|.60|2.158626|2.158625|.04536506|.04536498|
|.65|2.158890|2.158890|.03542371|.03542376|

All16 have samples per case. Eligible launch durations summed over16 replicas:
.480s at .45/.50,30.320s at .55/.65 and30.400s at .60. Saturated scores on
shorter launch windows are not equal-exposure superiority evidence. These
100Hz maxima are not takeoff release velocities or true200Hz extrema;
remaining height, occupancy and first-done timing affect the score. No new
joint-command/pretrigger replay is claimed: V31's early-push concern is not
resolved by these endpoint metrics. Task-defined recovery is not hardware
safety, indefinite standing or repeated-use generalization.

Evidence under `/tmp/opencode/go2jump-settling-plateau-20261202/`:
`stage3000-summary.json`, `stage3000-eval-{warp,cpu}.{json,log}`,
`stage3000-evaluation-summary.json`. The requested separate deterministic
0.55m MP4 follows the same software interface and is recorded next. **Training
remains paused for user review regardless of the non-flat reward decision.**

### Verification result — V32 requested checkpoint3000 MP4 and pause

One deterministic CPU1/seed17/goal0.55 recording used the saved profile and
all runtime selectors, with the ordinary0.300s software command, no physical
readiness fallback or touchdown-time observation intervention. Included0.300s
pre-command plus5.000s post-command: verified H.264,960×720,50FPS,265frames,
5.300s. Expectation: preserve actual control/EMA/clock/state, stop physics at
first done without reset/post-done stepping, label held final image. **PASS**.

Trigger video time0.300s; relative flight+0.040s, scored apex+0.220s,
touchdown+0.410s. First scored apex and global control-sampled maximum both
approximately0.520647m (sampled maximum at+0.210s). No launch qualification,
qualified landing or recovery. Physical termination at+1.900s (video2.200s);
remaining3.100s is clearly labeled held final pose, not continued physics.
All485 scoped protected checkpoint/source/config/custom-deployment/historical
artifact hashes unchanged; no recording reroll or product/source change.

Artifact `/tmp/opencode/go2jump-settling-plateau-20261202/jump-v32-checkpoint3000-height055.mp4`,
with adjacent JSON metadata, frozen temporary recorder and execution log.
This single nominal clip illustrates the0.55m regression, not robustness.
**Checkpoint3000 is paused for the user's video review. No next training block
starts without explicit subsequent permission**, despite metric eligibility.

Final checkpoint3000 review audit: four study/evaluator Python files pass Ruff
format/check; `git diff --check`, frozen core/config/custom-deployment SHA
manifest and34-session-path ≤100,000-byte guards PASS. Rootplan99,893bytes,
this continuation88,372bytes before this short audit entry. Endpoint160-replica
artifact/qualified-payment/credit-bound invariants and485video provenance
hashes PASS. No learning-source changes after the2,149unit/52colocated/2realWarp
and wheel gate; the64 unrelated whole-repository Ruff baseline errors remain.
No further training, hardware, staging, commit or archive. Audit evidence is
terminal output plus the linked JSON/log artifacts, not a new test run.

## Exec — 2026-12-03 — phase edit (V33 — standing-height stability)

User wants one fixed reward design for a future fresh run, rather than staged
reward tuning. After nominal-standing verification, the user approved “test
it”: add only the shared strict standing-height condition
`abs(root_z - 0.319) < 0.04` for the aligned profile; no separate height reward.
Readiness, Extra4 progress and qualified landing use that shared predicate.
All launch/crouch/flight gates, reward weights, actor inputs, control/EMA,
event/rearm/deadline/safety semantics and full0.45–0.65 goal range stay fixed.
Explicit legacy stability remains unchanged. See amended Extra4 for math and
the measured CPU/Warp reference. No PPO, hardware, commit or archive approval.

Baseline: ongoing dirty jump worktree, branch `bh574/final/dev/jump`, aligned
CORL `02c9aa6ffbbf75229b9272d677b23684efd39da3`; sibling configuration dirt
preserved. Read-only freshness and status baselines are recorded under
`/tmp/opencode/go2jump-standing-height-20261203/`. Prior V32 checkpoint3000
training remains paused; this new test authorization does not resume it.

Verification scope: center/inside/outside/strict height boundaries, unchanged
support/tilt/full-velocity requirements, low-crouch readiness/settling/landing
rejection, anti-farming/reset/dt/pulse semantics, nominal zero-command physical
stance, legacy preservation, focused/full/colocated/native Warp gates,
style/build and unchanged existing deployment code. Correct predicate math
does not demonstrate learned standing or landing; fresh training needs a
separate explicit budget.

### Verification result — V33 focused implementation checks

Core delegate changed only the shared aligned predicate, aligned config and a
new regression file. Required config values `standing_height=0.319` and
`stable_height_tolerance=0.04` are read before backend setup; missing historical
aligned fields fail with an `AttributeError` naming the missing field, rather
than silently applying new reward semantics. Explicit legacy fields/predicate
are unchanged. No actor inputs, controller gains/EMA, weights or launch gates
changed. Existing recovery remains latched after qualified stable landing;
this amendment does not add a continuous-height requirement to that recovery.

Delegate commands: frozen-uv `pytest` on the new standing-height file, relevant
core event/readiness/landing/alignment/Extra4 suites, and deployment parity /
evaluation / fresh-study suites. Expectation: nominal stance admitted, quiet
low/high poses rejected by all shared stability consumers, strict band math,
other predicates unchanged, no repeated-hold farming and legacy preservation.
Actual **23 new tests PASS**, **306 core tests PASS**, **392 additional/new
tests PASS**; scoped Ruff format/check PASS. Terminal delegate evidence;
independent combined gate logs follow in the V33 evidence directory.

The new real CPU test runs two nominal worlds through the ordinary zero raw
action→EMA→PD path, no state injection, and confirms supported standing near
0.319m and readiness. Additional main-owned native-Warp assertions isolate the
height predicate on GPU sensor tensors after real controller/reset steps;
those synthetic low-height values are not a claim of physically supported
low crouching. No PPO, hardware or commit. One unrelated skill-doc patch used
an incorrect anchor and failed atomically; corrected without source impact.

### Verification result — V33 full gate and final scope audit

Commands, from product root with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`:

```bash
uv run --frozen python -m pytest tests/unit_tests/test_go2jump_standing_height.py tests/unit_tests/test_go2jump_touchdown_stability.py tests/unit_tests/test_go2jump_readiness.py tests/unit_tests/test_go2jump_landing_qualification.py -q
uv run --frozen python -m pytest -q
uv run --frozen python -m pytest gym learning -q
uv run --frozen python -m pytest tests/unit_tests/test_go2jump_warp.py tests/unit_tests/test_go2jump_aligned_warp.py -q -m warp
uv build --wheel
```

Expectation: new nominal-height gate and lifecycle/math regressions pass,
legacy/controller/deployment contracts remain unchanged, native CUDA executes,
package builds and unrelated pre-session changes are preserved. Actual:

- **92 focused tests PASS** (4.01s).
- **2,172 default tests PASS**,106deselected (73.41s).
- **52 colocated tests PASS**,9skipped,1deselected (2.15s).
- **2 real Warp tests PASS** (6.67s), including aligned synthetic live-tensor
  normal/low/high-height discrimination after actual controller/reset steps.
- Four touched Python files Ruff format/check **PASS**; wheel build **PASS**.
- Existing deployment/export/remote source SHA manifest **unchanged**.
- Full-repository Ruff is **not clean**: exactly64 pre-existing errors, all in
  untouched GPU study supplement scripts. The combined shell exits1 only at
  that final lint check, not because tests/build/preservation failed.

Logs under `/tmp/opencode/go2jump-standing-height-20261203/`:
`focused.log`, `unit.log`, `colocated.log`, `warp.log`, `ruff.log`, `build.log`,
`deployment-source.log`, `ruff-all.json`. Independent read-only review found
no concrete regression; it did not execute tests or establish learning quality.

Consequences: a quiet low crouch can no longer build aligned readiness,
Extra4 stable-hold progress or qualified landing hold. Nominal loaded standing
does pass in real CPU simulation; the earlier bounded CPU/Warp measurement
supports the0.319m reference. This is predicate verification, not proof that
fresh PPO will learn a normal posture, attain goal heights or land robustly.
The strict band can increase reward sparsity, and height alone does not define
all joint posture. No PPO, hardware, staging, commit or archive occurred.

Whitespace and35-session-path ≤100,000-byte guards PASS before this short
result entry; rootplan99,890bytes and continuation92,516bytes then. Existing
dirty work, sibling configuration changes and aligned CORL are preserved.
Historical aligned config snapshots missing either required height field fail
before backend setup; they are not silently evaluated under a new objective.
Prior checkpoint3000 continuation remains paused. A fresh training design and
budget require the user's next explicit approval.
