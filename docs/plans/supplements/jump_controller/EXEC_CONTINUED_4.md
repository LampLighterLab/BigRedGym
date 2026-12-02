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
