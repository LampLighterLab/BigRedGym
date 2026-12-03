# Jump controller execution — continuation 6

Parent: [jump controller plan](../../jump_controller_plan.md).
Prior experiments: [V34–V35](EXEC_CONTINUED_5.md).
Status: **EDIT — V36 stopped at4000 cap, not plateau; checkpoints verified — 2026-12-03**.

### Documentation and commit handoff — 2026-12-03

The user requested two commits: deployment integration first, then training
alignment and the new training routine with their tests and experiment records.
The deployment plan records the earlier clean `faeb390` baseline; the V36 dirty
baseline was an intermediate experiment boundary, not the start of that work.
Keep the separate `.opencode` repository untouched. No push, archive, task
completion, hardware operation or further training is authorized by this handoff.

Current findings remain unchanged: V36 stopped at4000 by budget rather than
plateau; drift and unsafe cost worsened in the final comparison, while total
and touchdown stability were flat. Fixed manual probes recover at0.45–0.55m;
0.60–0.65m still reach the event deadline. First-flight apex remains near0.53m
across goals. Clips stop physics at first done, so successful recovery does not
demonstrate maintained standing. Separate in-flight horizontal displacement
from post-touchdown motion before proposing another intervention.

### Verification result — commit handoff

- Deployment integration committed separately as `0a45bdd`; its104 offline
  tests, scoped Ruff/format, staged diff and file-size checks passed.
- Training commit gate, product root with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`:
  `uv run --frozen python -m pytest -q` —2440 passed,107 deselected;
  `uv run --frozen python -m pytest gym learning -q` —52 passed,9 skipped,
  1 deselected; `uv run --frozen python -m pytest
  tests/unit_tests/test_go2jump_scheduled_readiness.py
  tests/unit_tests/test_go2jump_aligned_warp.py -q -m warp` —2 passed,
  10 deselected. Expectations: no unit/colocated regressions and actual native
  Warp readiness/contract checks pass. Actual: PASS.
- `sha256sum -c frozen-continuation-source.sha256`, scoped `git diff --check`
  and `uv build --wheel --out-dir <evidence>/commit-dist` passed. No source or
  training settings changed for committing. Whole-repository Ruff retains the
  previously documented64 unrelated errors; it is not claimed clean.
- Logs: `/tmp/opencode/go2jump-ready-trigger-fresh-20261203/commit-default.log`,
  `commit-colocated.log`, `commit-warp.log`, `commit-wheel.log`; `<evidence>` is
  that same directory. No further policy training, push or archive.

## Exec — 2026-12-03 — phase edit (V36: V1–V6)

### Verification result — checkpoint4000 / hard-cap stop — 2026-12-03

Final documentation/artifact gate: scoped `git diff --check` and
`sha256sum -c <root>/frozen-continuation-source.sha256` PASS. Independent
Python gate confirmed exactly one nonempty MP4 for each1000/2000/3000/4000,
finite/restored continuation audits, final exhausted budget/zero eligibility,
and modified plan/journal/README/supplement/new launcher/tests≤100000bytes.
Root plan99880bytes; no long result append there. No commit or archive.

- Commands: unchanged bounded launcher with parent3000/checkpoint3000/SHA
  below, `--run-name jump-v36-ready-trigger4000-20261203-a`, followed by
  evidence-root `audit_continued.py <run>`; product `evaluate_checkpoint.py
  --load_run <run> --checkpoint 4000 --original_cfg --device <cuda:0|cpu>
  --seed 17 --replicas 16 --heights 0.45 0.50 0.55 0.60 0.65
  --physics_diagnostics --output <root>/stage4000-eval-<warp|cpu>.json`;
  `compare_endpoint.py stage4000`; temporary `record_checkpoint_video.py
  --load_run <run> --checkpoint 4000 --outputroot <root>/video/stage4000
  --goal_height 0.55`. All product-root `uv run --frozen python`, OMP/MKL1.
- Expectation: exactly final1000 authorized updates, all state/config/source/
  raw-log audits and fixed endpoints/one MP4, then STOP at4000 whether flat or
  nonflat. Actual **artifact/protocol PASS**, not full-range task success.
- Run `Dec03_13-57-18_jump-v36-ready-trigger4000-20261203-a`,3001–4000;
  checkpoint SHA `6a756e9b7c4504dd71979e0f98f63d1cff5556a3e16e5a685b33648399758c3b`;
  parent3000 SHA `0e2dafef4007336745f6e995895da4b7b4050557b218858d319ff4f9cc845396`;
  task SHA `6e14a4c364c772ae77c76648bea5b3179d73ec41dc4194845b24f9fff044b7f4`.
  Four initial trees exact parent, finite initial/final checkpoints, sigma
  preserved, actor scalar.001 aligned restored.00002, critic LR.001. No undefined
  startup means;1000 local rows and independently cumulative checkpoint4000.
  Geometry unchanged2048×32/.32s,65536 transitions/update,32768 minibatch,
  maxgrad24;65,536,000 control transitions/131,072,000 physics samples in block.
- Whole block counters:211277 accepted,4377 scheduled not-ready failures,
  212591 ready completions,214168 finished; last200:41684 accepted,877 scheduled
  failures,41987 ready completions,42568 finished. Legacy readiness_deadlines
  104476 is not the new failure count. Final mean sigma.152218044; one sigma
  component.008568198 remains positive/finite, without intervention.
  These windows are not matched survival cohorts; counters/simulator/RNG
  restart each block, not exact physical-trajectory continuation.

Previous3601–3800 versus last3801–4000 episode-normalized reward rates:

| Term | Previous | Last | Relative change | Flat |
|---|---:|---:|---:|:---:|
| action change | -.000092274094 | -.000093771373 | 1.5967% | yes |
| apex | 1.285396855 | 1.290218912 | .3737% | yes |
| drift | -.138034913 | -.152259767 | 9.3425% | no |
| landing | .923503204 | .914275877 | .9992% | yes |
| launch delay | -.379925558 | -.389007253 | 2.3346% | yes |
| launch velocity | 3.417119300 | 3.406700867 | .3049% | yes |
| postmotion | -.137055673 | -.132795232 | 3.1085% | yes |
| ready completion | 1.744299911 | 1.748217130 | .2241% | yes |
| ready progress | .393074964 | .389608304 | .8819% | yes |
| terminal unsafe | -.131586203 | -.109368100 | 16.8848% | no |
| tilt | -.029724278 | -.027961984 | 5.9288% | no |
| torque | -.000480531243 | -.000503476280 | 4.5573% | yes |
| touchdown stability | 1.661679758 | 1.652843646 | .5318% | yes |
| unsafe | -.000075299784 | -.000094477014 | 20.2983% | no |
| total | 8.608098800 | 8.589780200 | .2128% | yes |

- Independent exact all15-term decision matches persisted artifact:
  all_flat=false,plateau=false,continue=true,**eligible_extra_updates=0,
  budget_exhausted=true**. Nonflat drift9.3425% worsens, terminal unsafe16.8848%
  improves, tilt5.9288% improves, unsafe20.2983% worsens. `continue=true` denotes
  nonflatness only, NOT authorization past hard4000. Training stopped.
- Fixed manual endpoints, both backends16 replicas×5 goals=160 nominal trials:
  all unready at.30s but accepted interactively, all flight/apex/touchdown.
  Launch complete at all except.65. Both backends goals.45/.50/.55 each16
  qualified landing/task recovery; .60/.65 each16 deadlines/no landing or
  recovery:96 recoveries/64 deadlines, no physical/trigger/readiness failures
  or unfinished horizons. This manual protocol intentionally bypasses training
  readiness failure, not a randomized gated-training outcome study.
- First apices≈.527552/.528593/.531052/.533451/.535759m: weak commanded-height
  tracking remains. All160 final heights in strict(.279,.359), goalwise means
  ≈.300661/.299438/.299091/.329265/.330056m. All full bounded Extra4≈5.000000477;
  physical max stable holds≈.620/.530/.515/.520/.485s. PostTD≥10ms force-threshold
  support-loss episodes/replica0/0/0/**3/3**. Higher-goal sampled active upward
  maxima≈2.229/2.226m/s. Thus high-goal endpoint-in-band/payment do not establish
  qualified landing or maintained standing; support loss alone not jump-intent
  classification.100Hz maxima not true200Hz extrema; quadratic diagnostic
  values differ in exposure/remaining-height scaling, not causal impulse proof.
- MP4 `/tmp/opencode/go2jump-ready-trigger-fresh-20261203/video/stage4000/Dec03_13-57-18_jump-v36-ready-trigger4000-20261203-a_ckpt4000_goal0.55.mp4`:
  one CPU1 mean-policy seed17 trial/no reroll, manual.30s unready trigger,
  detected scored first apex.531052410603m, equal100Hz global max at.55s;
  landing latch1.15s, recovery-done1.65s after reset/1.35s after trigger,
  finalz.299090653658m.265frames/50fps/5.30s, remainder≈3.65s labeled held
  terminal image. No postdone physics/reset; the still does NOT show continued
  standing. Protected source/docs unchanged during recording; freeze PASS.
- Logs: `/tmp/opencode/go2jump-ready-trigger-fresh-20261203/`:
  `stage4000-{training,audit,video}.log`, `stage4000-summary.json`, raw
  `stage4000-eval-{warp,cpu}.{json,log}`, `stage4000-evaluation-summary.json`,
  video trace/provenance. Every reached1000 checkpoint has its own MP4.
- Overall: fresh1000 plus3000 resumed updates=4000 total,
  262,144,000 control transitions/524,288,000 physics samples. Scheduled
  not-ready failures by block57678/25925/10746/4377, but counts alone do not
  establish comparable survival probabilities or gate-only causality. Initial
  seeds/weights/rewards controlled, physics/RNG and optimizer evolution differ;
  one seed/correlated nominal endpoints are not robustness/hardware evidence.
  Rule and tests verified; no full-range success/indefinite landing claim.
- Maintained actual plan/README/journal status in place. No further learning,
  tuning, deployment change, hardware use, task-completion/archive or commit.
  Await user's explicit phase choice; no automatic phase change.

### Verification result — checkpoint3000 — 2026-12-03

- Command: unchanged bounded launcher, parent2000/checkpoint2000/SHA below,
  `--run-name jump-v36-ready-trigger3000-20261203-a`; then evidence-root
  `audit_continued.py <run>`, product `evaluate_checkpoint.py --load_run <run>
  --checkpoint 3000 --original_cfg --device <cuda:0|cpu> --seed 17 --replicas 16
  --heights 0.45 0.50 0.55 0.60 0.65 --physics_diagnostics
  --output <root>/stage3000-eval-<warp|cpu>.json`,
  `compare_endpoint.py stage3000`, temporary `record_checkpoint_video.py
  --load_run <run> --checkpoint 3000 --outputroot <root>/video/stage3000
  --goal_height 0.55`; product-root `uv run --frozen python`, OMP/MKL1.
- Expectation: exactly1000 additional updates, identical treatment, four-state
  restoration/finite state/raw decision audits, endpoints/one MP4 before next
  block. Actual **artifact/protocol PASS**, not full-range learned success.
- Run `Dec03_12-52-26_jump-v36-ready-trigger3000-20261203-a`,2001–3000;
  checkpoint SHA `0e2dafef4007336745f6e995895da4b7b4050557b218858d319ff4f9cc845396`;
  parent2000 SHA `bc649ffd56cdc6371194e207790084548221bc52c7c22dd643f2890e6692b793`.
  Task SHA unchanged `6e14a4c364c772ae77c76648bea5b3179d73ec41dc4194845b24f9fff044b7f4`.
  Four initial trees exactly parent, sigma preserved, finite checkpoint;
  actor scalar.001 aligned restored.00011561019943888411, critic LR.001.
  No undefined startup means;1000 local log rows,2048×32 unchanged,
  65,536,000 control transitions/131,072,000 physics samples. Fresh simulator,
  RNG and counters per block, not exact physical-trajectory continuation.
- Whole block:222636 accepted,10746 scheduled not-ready failures,223682 ready
  completions,231908 finished; last200:43264 accepted,1079 scheduled failures,
  43405 ready completions,44357 finished. Final mean sigma.143860623.
  Window-edge active episodes mean counters are not matched survival
  denominators; legacy readiness_deadlines35346 is not the new failure metric.

Previous2601–2800 versus last2801–3000 reward rates (not raw event counts):

| Term | Previous | Last | Relative change | Flat |
|---|---:|---:|---:|:---:|
| action change | -.000083385325 | -.000085391003 | 2.3488% | yes |
| apex | 1.360334930 | 1.345366426 | 1.1004% | yes |
| drift | -.134994654 | -.144494123 | 6.5743% | no |
| landing | 1.000720193 | 1.009529614 | .8726% | yes |
| launch delay | -.363212554 | -.366755129 | .9659% | yes |
| launch velocity | 3.528362985 | 3.504286925 | .6824% | yes |
| postmotion | -.118959795 | -.121639289 | 2.2028% | yes |
| ready completion | 1.783734606 | 1.767109351 | .9320% | yes |
| ready progress | .429767304 | .416756912 | 3.0273% | yes |
| terminal unsafe | -.425091513 | -.269758184 | 36.5412% | no |
| tilt | -.034528336 | -.033942046 | 1.6980% | yes |
| torque | -.000451005854 | -.000456718038 | 1.2507% | yes |
| touchdown stability | 1.699347976 | 1.692400960 | .4088% | yes |
| unsafe | -.000054141862 | -.000056196976 | 3.6570% | yes |
| total | 8.724892316 | 8.798262551 | .8339% | yes |

- Exact independent decision matches persisted all15-term rule:
  all_flat=false,plateau=false,continue=true,eligible_extra_updates1000,
  budget_exhausted=false. Only drift6.5743% worsens and terminal unsafe36.5412%
  improves nonflat; total and touchdown stability flat. No tuning.
- Fixed manual CPU/Warp endpoints,160 nominal correlated trials:
  all accepted while not ready at.30s (manual bypass, NOT gated randomized
  training protocol), all confirmed flight/detected apex/touchdown. Both
  backends each16 qualified landing+recovery at goals.45/.50/**.55**;
  .60/.65 each16 deadlines/no landing or recovery: **96 recoveries/64 deadlines**.
  No physical/trigger/readiness failure or unfinished horizon. Launch complete
  at all goals except.65. First apices≈.529–.538m, still weak goal tracking.
- All160 full Extra4≈5.000000477 and final heights in strict(.279,.359):
  goalwise means≈.295193/.296949/.296839/.295522/.31509m, max physical stable
  holds≈.700/.560/.605/.625/.540s. PostTD≥10ms force-threshold support-loss
  episodes/replica0/0/0/1/1; high-goal sampled active upward maxima≈2.21/2.24m/s.
  This nominal improvement over2000 does not establish maintained standing,
  full-range goal tracking, causal superiority, robustness or hardware safety.
  Payment/landing/recovery are bounded/latching; support loss alone does not
  classify command intent;100Hz maxima are not200Hz extrema. Diagnostic
  quadratic integrals differ in eligible exposure/remaining-height scaling.
- MP4 `/tmp/opencode/go2jump-ready-trigger-fresh-20261203/video/stage3000/Dec03_12-52-26_jump-v36-ready-trigger3000-20261203-a_ckpt3000_goal0.55.mp4`:
  single CPU1 seed17 mean-policy/no reroll/manual.30s unready command;
  detected first apex.533342301846m, equal100Hz global sampled max at.55s.
  Landing latch1.16s, first-done recovery1.66s after reset/1.36s after trigger,
  finalz.296838581562m, in band; no postdone physics/reset.265frames50fps5.30s,
  181 strictly postdone frames+boundary182≈3.64s labeled held still, NOT
  additional simulated standing. Protected source/docs unchanged during
  recording; frozen continuation source checks PASS.
- Logs: `/tmp/opencode/go2jump-ready-trigger-fresh-20261203/`:
  `stage3000-{training,audit,video}.log`, `stage3000-summary.json`,
  `stage3000-eval-{warp,cpu}.{json,log}`, `stage3000-evaluation-summary.json`,
  video-side trace/provenance. Physical outcomes retained without reroll.
- Approved final continuation: parent
  `Dec03_12-52-26_jump-v36-ready-trigger3000-20261203-a`, `--checkpoint 3000
  --parent-sha256 0e2dafef4007336745f6e995895da4b7b4050557b218858d319ff4f9cc845396
  --run-name jump-v36-ready-trigger4000-20261203-a`. Exactly3001–4000, then
  audit/endpoints/MP4 and STOP regardless of plateau. No4001+, no tuning,
  deployment change, commit or archive authorization.

### Verification result — checkpoint2000 — 2026-12-03

- Commands: approved bounded continuation launcher (parent1000 SHA below,
  `--checkpoint 1000 --run-name jump-v36-ready-trigger2000-20261203-a`), then
  evidence-root `audit_continued.py <run>`, product `evaluate_checkpoint.py
  --load_run <run> --checkpoint 2000 --original_cfg --device <cuda:0|cpu>
  --seed 17 --replicas 16 --heights 0.45 0.50 0.55 0.60 0.65
  --physics_diagnostics --output <root>/stage2000-eval-<warp|cpu>.json`,
  `compare_endpoint.py stage2000`, temporary `record_checkpoint_video.py
  --load_run <run> --checkpoint 2000 --outputroot <root>/video/stage2000
  --goal_height 0.55`. Product-root `uv run --frozen python`, OMP/MKL1.
- Expectation: one unchanged1000-update block, exact four-state restoration,
  independently matched raw all-term decision, fixed endpoints and one MP4
  before continuation. Actual **artifact/protocol PASS** after documented
  temporary audit index correction; not a learned-performance/safety PASS.
- Run `Dec03_11-46-46_jump-v36-ready-trigger2000-20261203-a`, updates1001–2000;
  checkpoint SHA `bc649ffd56cdc6371194e207790084548221bc52c7c22dd643f2890e6692b793`.
  Parent1000 SHA `4ffda3f80ec268e289a06f5f34023c12cee8919b37f5d15e96947f46679d0d2b`;
  frozen task SHA `6e14a4c364c772ae77c76648bea5b3179d73ec41dc4194845b24f9fff044b7f4`.
  All four initial state trees exactly parent, finite initial/final tensors,
  sigma preserved; actor LR scalar.001 aligned restored.00026012294873748923,
  critic LR.001. No undefined startup means in this block. Unchanged2048×32,
  65,536,000 control transitions/131,072,000 physics samples,32768 minibatch,
  maxgrad24. Final mean actor sigma.167343840.
- Whole block counters:199399 accepted,25925 scheduled not-ready failures,
  202673 ready completions,223886 finished; last200:42475 accepted,3550
  scheduled failures,42962 ready completions,46041 finished. Window-edge active
  episodes prevent interpreting these as matched survival denominators.
  Legacy readiness_deadlines98549 is not scheduled-trigger failure count.
  Fresh physics/RNG/counters per block, not exact resumed physical trajectory.

Previous1601–1800 versus last1801–2000 episode-normalized reward rates;
raw local logger indices601–800/801–1000:

| Term | Previous | Last | Relative change | Flat |
|---|---:|---:|---:|:---:|
| action change | -.000060332175 | -.000072128177 | 16.3542% | no |
| apex | 1.132271512 | 1.230553159 | 7.9868% | no |
| drift | -.104159133 | -.132449289 | 21.3592% | no |
| landing | .720121324 | .822499471 | 12.4472% | no |
| launch delay | -.402076781 | -.360945985 | 10.2296% | no |
| launch velocity | 3.060311385 | 3.259836932 | 6.1207% | no |
| postmotion | -.094864481 | -.108942510 | 12.9224% | no |
| ready completion | 1.586956214 | 1.692958401 | 6.2614% | no |
| ready progress | .501754437 | .508639676 | 1.3537% | yes |
| terminal unsafe | -.123598206 | -.701086917 | 82.3705% | no |
| tilt | -.018825907 | -.024254629 | 22.3822% | no |
| torque | -.000439458207 | -.000426229590 | 3.0102% | yes |
| touchdown stability | 1.506194391 | 1.598839520 | 5.7945% | no |
| unsafe | -.000019250016 | -.000031080298 | 38.0636% | no |
| total | 7.763565035 | 7.785117803 | .2768% | yes |

- Independently recomputed15-term decision exactly matches persisted decision:
  all_flat=false,plateau=false,continue=true,eligible_extra_updates1000,
  budget_exhausted=false. Terminal unsafe cost substantially worsened despite
  flat total; flat total alone cannot stop or establish success. No tuning.
- Fixed manual endpoints: all160 not ready at.30s but accepted by interactive
  protocol, so this is explicitly NOT gated training evaluation. Both backends
  all flight/apex/touchdown; launch complete16/case except goal.65 zero.
  Goals.45/.50 each16 qualified landing/task recovery per backend; higher
  goals each16 **physical failures**, not checkpoint1000's deadlines:
  64 recoveries/96 physical failures. No trigger/readiness failure or unfinished
  horizon. Both backends agree on classifications, not identical trajectories.
- All160 earned full bounded Extra4≈5.000000477. Holds by goal≈.460/.445/.460/
  .460/.425s; final heights≈.275907/.276218/.1597–.1599/.1559–.1560/.2637m:
  **all160 outside strict(.279,.359)**, even low-goal task recoveries.
  PostTD≥10ms threshold-support-loss episodes/replica0/0/2/2/1; higher-goal
  sampled active upward maxima≈2.24–2.28m/s. First scored apices≈.508–.519m
  across goals; later rebound/motion does not demonstrate commanded goal
  tracking. Temporary hold/payment/recovery latches do not guarantee standing.
  Support loss alone does not identify command intent. One seed/correlated
  nominal replicas,100Hz sampled maxima not200Hz extrema; no robustness or
  hardware-safety proof. Quadratic diagnostics have unequal exposure and
  remaining-height denominators, not proportional impulse/amplitude evidence.
- MP4 `/tmp/opencode/go2jump-ready-trigger-fresh-20261203/video/stage2000/Dec03_11-46-46_jump-v36-ready-trigger2000-20261203-a_ckpt2000_goal0.55.mp4`:
  one CPU1 mean-policy seed17 trial/no reroll, unready manual.30s trigger,
  detected/scored first apex.513674497604m, later100Hz global peak.612659573555m
  at2.08s. Physical termination at3.06s after reset/2.76s after trigger,
  finalz.159889861941m; launch complete, no landing/recovery.265frames/50fps/
  5.30s,111 strictly postdone held frames+boundary112≈2.24s labeled terminal
  still; no postdone physics/reset. Protected source/docs unchanged during
  recording, frozen continuation source check PASS.
- Logs: `/tmp/opencode/go2jump-ready-trigger-fresh-20261203/`:
  `stage2000-{training,audit,video}.log`, `stage2000-summary.json`, raw
  `stage2000-eval-{warp,cpu}.{json,log}`, `stage2000-evaluation-summary.json`,
  video trace/provenance. All actual failures retained; no reroll.
- Continuation decision: user already authorized up to3000 additional updates
  with all-term checks/MP4s. Audit text's generic separate-authorization caveat
  does not negate that standing approval. Verified nonflat2000 permits exactly
  unchanged2001–3000 under same treatment, then audit/endpoints/MP4/check.
  Next launcher parent `Dec03_11-46-46_jump-v36-ready-trigger2000-20261203-a`,
  `--checkpoint 2000 --parent-sha256 bc649ffd56cdc6371194e207790084548221bc52c7c22dd643f2890e6692b793
  --run-name jump-v36-ready-trigger3000-20261203-a`. Hardtotal4000, no4001+,
  no controller/reward/deployment change, commit or archive.

### Verification result — checkpoint2000 audit tooling correction

- Command: evidence-root `audit_continued.py <actual2000run>` after completed
  training1001–2000. Expect1000 local log rows and independently verified
  cumulative checkpoint iteration2000/parent1000.
- Actual first attempt: **FAIL**, before endpoints/recording; temporary audit
  incorrectly expected log `iteration`1001–2000. Actual Logger initializes
  `iteration_counter=0` per invocation (`learning/utils/logger/Logger.py:29`,
  `:54–76`), so raw row indices1–1000 are correct. This is distinct from
  checkpoint/metadata cumulative iteration and reset simulation counters.
- Edit: temporary audit now requires exact local1–1000 sequence; cumulative
  metadata and initial/final checkpoint `iter` checks remain unchanged. No
  raw log, metadata, product source, policy, or learning budget changed.
- Log: failed shell `sh_23d05720d0019gXN1QETDTZbiA` retained by tool; corrected
  attempt stderr explicitly saved as evidence-root `stage2000-audit.log`.
  Audit/evaluation/video pipeline restarted; no training repeated, no actual
  video trial was attempted on the failed audit path.

### Verification result — continuation preflight / root permit

- Command: `uv run --frozen python -m pytest
  tests/unit_tests/test_go2jump_readiness_plateau.py
  tests/unit_tests/test_go2jump_evaluation.py -q`; default
  `uv run --frozen python -m pytest -q`; scoped Ruff format/check and wheel
  build. Expect root1000 plateau checking, all-term guard, immutable provenance
  and historical/manual evaluator compatibility before resumed learning.
- Actual: **356 focused passed** (86 continuation/270 evaluator), **2440
  default passed,107 deselected**; scoped lint/format and rebuilt wheel PASS.
  Root1000 now computes the same15-term decision as independent raw-log
  analysis; flat/malformed/nonfinite/short roots refuse even with forged cached
  permission. No continued learning occurred before this correction.
- CPU2 command: `uv run --frozen python
  docs/plans/supplements/jump_controller/train_scheduled_readiness_plateau.py
  --parent-run Dec03_10-36-36_jump-v36-ready-trigger-fresh1000-20261203-a
  --checkpoint 1000
  --parent-sha256 4ffda3f80ec268e289a06f5f34023c12cee8919b37f5d15e96947f46679d0d2b
  --run-name jump-v36-ready-trigger-prepare2000-20261203-a
  --prepare-only --device cpu --num-envs 2` (OMP/MKL1).
- Actual prepare run `Dec03_11-44-32_jump-v36-ready-trigger-prepare2000-20261203-a`:
  four state trees exact parent, sigma preserved, selector ready_or_terminate,
  actor adaptive scalar.001 aligned to restored.00026012294873748923,
  critic LR.001. Only snapshot/metadata, no model or vitals/learning. CPU2
  preparation geometry is not the GPU training geometry.
- Evaluator compatibility edit only adds continuation study-kind allowance
  and required selector classification; unchanged fixed manual protocol.
  Completed1000 evidence used the original evaluator/freeze. Preserved that
  evaluator as evidence-root `evaluate_checkpoint-stage1000-frozen.py`, kept
  `frozen-source.sha256` unchanged, and created separate
  `frozen-continuation-source.sha256` covering the compatibility version and
  new continuation launcher. Task/config/custom deployment unchanged.
- Logs: V36 evidence-root `v1-final-plateau-evaluator.log`,
  `v3-continuation-prepare.log`, `v2-continuation-default.log`,
  `v2-continuation-wheel.log`. Result **PASS**. Next authorized command:
  same continuation launcher/parent/checkpoint/SHA, training CUDA2048 defaults,
  `--run-name jump-v36-ready-trigger2000-20261203-a` (no prepare flag).
  Exactly1001–2000, then audit/five-height CPU-Warp/MP4/rule before any3000.

### Verification result — V4/V5/V6 checkpoint1000 — 2026-12-03

- Command: approved fresh launcher `train_scheduled_trigger_readiness.py
  --run-name jump-v36-ready-trigger-fresh1000-20261203-a`; then evidence-root
  `audit_fresh.py <run>`; product evaluator `evaluate_checkpoint.py
  --load_run <run> --checkpoint 1000 --original_cfg --device <cuda:0|cpu>
  --seed 17 --replicas 16 --heights 0.45 0.50 0.55 0.60 0.65
  --physics_diagnostics --output <root>/stage1000-eval-<warp|cpu>.json`;
  `compare_endpoint.py stage1000`; temporary `record_checkpoint_video.py
  --load_run <run> --checkpoint 1000 --outputroot <root>/video/stage1000
  --goal_height 0.55`. Product root, `uv run --frozen python`, OMP/MKL1.
  All-term decision recomputed from raw vitals using
  `all_reward_plateau_decision` and exact configured expected keyset.
- Expectation: exactly fresh1000, finite state, unchanged selectors/settings,
  distinct readiness-failure accounting, fixed manual endpoints and one MP4;
  all artifacts verified before deciding continuation.
- Actual run: `logs/go2jump/Dec03_10-36-36_jump-v36-ready-trigger-fresh1000-20261203-a`.
  Checkpoint SHA `4ffda3f80ec268e289a06f5f34023c12cee8919b37f5d15e96947f46679d0d2b`;
  saved task SHA `6e14a4c364c772ae77c76648bea5b3179d73ec41dc4194845b24f9fff044b7f4`.
  Audit PASS: initial actor/critic match fresh V34 bitwise, sigma ones, empty
  initial Adam states, finite final checkpoint, identical reward/config gates.
  65,536,000 control transitions/131,072,000 physics samples. Final mean sigma
  .206035018, value loss2.624622, surrogate loss-.00469004, actor LR.000260122949.
  Finite metrics alone do not demonstrate convergence or policy quality.
-1000-row lifetime counters:179423 accepted commands, **57678 distinct
  scheduled not-ready failures**,200630 ready completions,235610 finished
  episodes. Last200:39353 accepted,4063 scheduled failures,40926 ready
  completions,43428 finished. Accepted episodes can remain active at window
  edges; these are not matched survival denominators. Legacy
  `readiness_deadlines`109273 is NOT the new failure count. Readiness is
  nonzero unlike V35, but causal superiority is not established.

Previous601–800 versus last801–1000 episode-normalized reward rates:

| Term | Previous | Last | Relative change | Flat |
|---|---:|---:|---:|:---:|
| action change | -.000066125258 | -.000063642181 | 3.7551% | yes |
| apex | 1.205425065 | 1.076081967 | 10.7301% | no |
| drift | -.067739264 | -.039632776 | 41.4922% | no |
| landing | .787482190 | .662286828 | 15.8982% | no |
| launch delay | -.406591455 | -.360665098 | 11.2955% | no |
| launch velocity | 3.307333578 | 3.008932683 | 9.0224% | no |
| postmotion | -.128657385 | -.128428503 | .1779% | yes |
| ready completion | 1.842375596 | 1.772385384 | 3.7989% | yes |
| ready progress | .380853134 | .475670216 | 19.9334% | no |
| terminal unsafe | -.191649833 | -.098279001 | 48.7195% | no |
| tilt | -.021039587 | -.023370167 | 9.9725% | no |
| torque | -.000465909806 | -.000464896196 | .2176% | yes |
| touchdown stability | 1.632414613 | 1.490132142 | 8.7161% | no |
| unsafe | -.000031358927 | -.000043915375 | 28.5924% | no |
| total | 8.339643052 | 7.834541204 | 6.0566% | no |

- Decision: **not plateau**, all_flat=false, continue=true,
  eligible_extra_updates1000, budget_exhausted=false. Both deterioration and
  improvement count as nonflat. Exact values and denominator floor in JSON.
- Fixed manual endpoints deliberately bypass training gate: all160 not ready
  at .30s but accepted interactively. Both CPU/Warp, seed17,16 replicas per
  goal: all flight/apex/launch-complete/touchdown. Goals.45/.50 each16 qualified
  landing+task recovery per backend; .55/.60/.65 each16 deadline/no landing or
  recovery:64 recoveries/96 deadlines. No physical/trigger/readiness failures
  or unfinished horizons. This does NOT measure randomized training readiness.
- All full Extra4≈5.000000477. Goalwise max stable holds≈.600/.705/.610/.675/.590s;
  final means≈.281329/.279812/.627513/.64446–.64460/.647391m:64 low in band,
  96 high outside. PostTD≥10ms force-threshold support-loss episodes/replica
  0/0/2/2/2, higher-goal sampled upward maxima≈2.44–2.46m/s. Later height/motion
  is not first-flight goal tracking or maintained standing. Support loss alone
  does not classify jump intent; correlated replicas/one seed do not prove
  robustness, causality, or hardware safety.
- MP4: `/tmp/opencode/go2jump-ready-trigger-fresh-20261203/video/stage1000/Dec03_10-36-36_jump-v36-ready-trigger-fresh1000-20261203-a_ckpt1000_goal0.55.mp4`.
  Single CPU1 mean-policy seed17 trial, no reroll, manual .30s trigger unready.
  Apex flag TRUE, first scored peak.498741954565m; later100Hz global max and
  final z.627512037754m at first-done3.30s. Launch complete, no landing/recovery,
  event deadline3s after trigger. H264960×720/50fps/265frames/5.30s, including2s
  labeled held terminal still,99 postdone frames+boundary100; no postdone
  physics/reset. Protected hashes/docs unchanged during recording.
- Log location: `/tmp/opencode/go2jump-ready-trigger-fresh-20261203/`:
  `stage1000-training.log`, `stage1000-summary.json`,
  `stage1000-plateau-decision.json`, `stage1000-eval-{warp,cpu}.{json,log}`,
  `stage1000-evaluation-summary.json`, `stage1000-video.log`, video-side
  trace/provenance. Original frozen-source check PASS before pipeline.
- Result: artifact/protocol **PASS**, not full-range task success. Before next
  unchanged1000 block: verify root-decision guard and actual four-state CPU
  preparation. Review found initial continuation launcher skipped root1000
  plateau computation; it has NOT learned. Correct that guard before use.

### Preserved V35 outcome and corrected video-trace interpretation

V35 stopped at the hard10000total cap, **not plateau**, without further training,
commit or archive. Full audits,15-term windows, five-height CPU/Warp probes and
per1000 MP4s remain in [actual V35](EXEC_CONTINUED_5.md). Final checkpoint
`Dec03_05-24-02_jump-v35-height-settling10000-20261203-a/model_10000.pt` SHA256
`bb260ab8ebb22f6ce25cfadad8582057b0d106aa740b6306139a85fd05962f0f`.
Final nonflat terms: drift6.797853%, readiness progress81.275084%, terminal
unsafe12.232027%, tilt5.167769%, unsafe5.939701%. Total0.975772% and touchdown
stability0.274775% were flat; readiness completion remained zero/unlearned.
Nominal probes:64/160 low-goal qualified recoveries,96/160 higher-goal deadlines;
all160 full bounded settling payments and first-done heights inside the band,
but repeated support loss is not maintained standing or hardware proof.

User visually identified **two actual hops, all four feet clear**, already at1k
and still at10k. Read-only examination of both original video's331-row100Hz
control traces corrects the earlier overgeneralization that both lack an apex:

| Signal, seconds since reset | Fresh1k (V34) | Final10k (V35) |
| --- | ---: | ---: |
| First visible height maximum | .17, .383776m | .20, .412963m |
| Independent software trigger | .30 | .30 |
| `flight_confirmed` first true | .48 | .31 |
| `apex_recorded` first true | **.65** | **never** |
| `touchdown` first true | .77 | .32 |
| Larger control-sampled height maximum | .64, .500364m | .71, .510747m |

At1k the larger post-trigger hop is tracked and its apex detected (retained
200Hzpeak.500378728m). At10k the command arrives during descent from the
pre-trigger hop: its tail confirms flight and latches touchdown before the
later hop, closing first-flight tracking. No post-trigger confirmed ascent/apex
is detected in that first segment. Retained task peak.363577366m is **not an
apex signal**; the recorder's `first_scored_apex_m` label must not be taken as
proof. Timestamps above are control-sampled, not exact200Hz event timestamps.
The video traces do not contain every contact/ascent substep; they establish
the latched signals and ordering, not complete causal attribution of thrust.

Original evidence (do not overwrite):
- `/tmp/opencode/go2jump-height-standing-fresh-20261203/video/jump-v34-checkpoint1000-height055.json`
- `/tmp/opencode/go2jump-height-settling-plateau-20261203/video/stage10000/Dec03_05-24-02_jump-v35-height-settling10000-20261203-a_ckpt10000_goal0.55.json`
- Side-by-side derived MP4 in the latter evidence root:
  `video/comparison-1000-vs-10000-goal055.mp4`,1kleft/10kright, original5.30s timing.

### Approved V36 treatment and prediction

User approved edit-phase execution on the existing dirty trees (product37
entries/ahead5; config14/ahead3; CORL aligned). Baseline branch/status/HEAD files
are in `/tmp/opencode/go2jump-ready-trigger-fresh-20261203/`. Preserve all
pre-session work. No commit, deployment/hardware operation or extra training.

**Only training's scheduled command changes:** independently schedule once per
episode at `.30 + U[0,1]` seconds since reset, unchanged uniform.30–1.30s window.
At that decision boundary, inspect **current `ready` before rearm/reset** (not
sticky ever-ready history). If false, immediately terminate with distinct
`not_ready_at_trigger` outcome4, no accepted trigger/event start/queue/delay,
no subsequent launch/apex/landing/settling payment. This is true termination,
not timeout; do not bootstrap through it. Preserve ordinary runner terminal
masking, existing reward coefficients and physical safety precedence. There is
**no new terminal penalty coefficient**: absent a physical unsafe event the
failed step's terminal reward is zero; lost future opportunity is the pressure.
This may still be an attractive failure mode and must be reported, not tuned
away without approval. Count scheduled-readiness failures distinctly.

Use an opt-in runtime selector `scheduled_training_trigger=ready_or_terminate`;
historical artifacts/default remain `permissive`. Manual software arming and
`trigger()` remain **readiness-independent**, including deployment and fixed
evaluation. User determines physical jump timing; this is not safety validation.
The rule incentivizes reaching and maintaining readiness until command, but
does not guarantee suppression of pre-command hops or post-landing rebounds.

**Initial authorization: one fresh1000-update run**, seed17, CUDA2048worlds×32controlsteps/.32s,
65536transitions/update,32768minibatch,maxgradient24,save100. No parent checkpoint
or optimizer restoration, no continuation. Keep V35's full.45–.65m goal range,
47actor/51critic/12actions,100Hzcontrol/200Hzphysics, simulation80/2 (deployment
still30/2), EMA.095s, prior applied residual, fixed2Hzphase, readiness height
.319±.04m strict band, concave/best-progress launch10/delay1.1, valid-launch
qualified landing, Extra4weight5/.20s, readiness weights1/5 and all remaining
reward/PPO settings. New source/config/runtime/initial-state audits and hashes.

Prediction: trained policy should become ready before independent commands;
pre-command motion should decrease, with failures visible if readiness remains
unlearned. Falsifiers include near-zero accepted triggers, no readiness
completions, persistent preliminary hops, failed higher-goal launches or only
temporary standing despite payment. Do not select a favorable intermediate
checkpoint or equate early termination with improved task behavior.

### Verification plan

- **V1 — focused contracts:** current-vs-sticky readiness, mixed masks, exact
  scheduled boundary, one consumption, outcome/true-terminal/no-bootstrap,
  no jump credit on failure, metric accounting, safety/horizon precedence,
  explicit/manual/interactive behavior unchanged, permissive historical default.
  Fresh launcher fixed budget/config/state and artifact selectors round-trip.
- **V2 — repository gate:** default unit suite, colocated gym/learning, relevant
  real Warp tests, touched-file Ruff/format, whole-repo Ruff (known unrelated
  errors reported separately), wheel build. No vendor/setup changes.
- **V3 — real CPU2 preparation:** new launcher `--prepare-only --device cpu
  --num-envs 2`; verify fresh initialization, selector/config/source audit, no
  learning. This is not training-geometry or quality proof.
- **V4 — exactly fresh1000 training:** unique name
  `jump-v36-ready-trigger-fresh1000-20261203-a`, frozen deployment hashes,
  checkpoint/sigma/optimizer/finiteness and1000-row geometry/budget audits;
  inspect every reward, readiness completion, accepted commands vs failures,
  survival, losses/KL and action statistics. No additional PPO smoke budget.
- **V5 — final fixed endpoint:** original saved configs/runtime selectors,
  checkpoint1000, seed17,16replicas×five goals(.45/.50/.55/.60/.65) on CPU/Warp,
  same readiness-independent.30s manual command as V35. This tests deployment-like
  timing and is explicitly **not** the new gated training protocol. Report
  readiness at command, first-flight/apex/touchdown/qualification/settling/failure
  and support loss, with no reroll or changed criteria.
- **V6 — MP4 and handoff:** single deterministic CPU1 mean-policy goal.55,
  fixed.30s manual command, full trace/provenance, labeled terminal still/no
  postdonephysics; preserve previous recordings. Maintain plan/README/journal,
  originally stop at1000; the later bounded extension below supersedes this stop.
  No completion/archive/commit by default.

### Verification result — V1 evaluator compatibility

- Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest tests/unit_tests/test_go2jump_evaluation.py -q`.
- Expectation: historical selectors/protocol stay valid; V36 best-progress
  accounting and strict training-gate metadata resolve, and fixed manual probes
  record current readiness without gating their trigger.
- Actual: **261 passed**,1.63s. Touched evaluator/test Ruff format unchanged and
  scoped check PASS. New `not_ready_at_trigger_failure` is distinct from physical
  failure/deadline; fixed evaluation remains interactive/manual.
- Log: `/tmp/opencode/go2jump-ready-trigger-fresh-20261203/v1-evaluator.log`.
- Result: **PASS** (contract evidence, not policy behavior).

### Verification result — V1 fresh launcher/evaluator; V3 CPU preparation

- Commands: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest tests/unit_tests/test_go2jump_readiness_fresh.py tests/unit_tests/test_go2jump_evaluation.py -q`;
  scoped `uv run --frozen ruff format --check` and `ruff check` on these tests,
  `train_scheduled_trigger_readiness.py` and `evaluate_checkpoint.py`;
  `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python docs/plans/supplements/jump_controller/train_scheduled_trigger_readiness.py --prepare-only --device cpu --num_envs 2 --run_name jump-v36-prepare-20261203-b`.
- Expectation: fixed fresh1000/no-parent CLI, strict configs/runtime/snapshots,
  historical/manual evaluation compatibility; real CPU2 initialization audits
  current-ready selector and never learns.
- Actual: **345 passed**,1.82s; scoped format/check PASS. Real CPU prepare
  returned successfully at `Dec03_10-31-35_jump-v36-prepare-20261203-b` with
  `ready_or_terminate` set and no training. The runner correctly computes32768
  steps/world for CPU2 preparation, not the GPU32steps/world training geometry.
  An earlier agent CPU prepare (`Dec03_10-30-01_jump-v36-prepare-20261203-a`)
  also passed before simplifying the required API read to a direct method call;
  it learned no updates and is preserved. Only `-b` verifies the final launcher.
- Logs: `/tmp/opencode/go2jump-ready-trigger-fresh-20261203/v1-launcher-evaluator.log`,
  `v3-prepare.log` in that root; each prepare run's `branch_metadata.json` and
  source/config snapshot. No extra PPO smoke budget was used.
- Result: **PASS** for launcher/CPU preparation; policy and GPU geometry untested.

### Verification result — V2 repository/build gate

- Commands (product root, `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`):
  `uv run --frozen python -m pytest -q`;
  `uv run --frozen python -m pytest gym -q`;
  `uv run --frozen python -m pytest learning -q`;
  `uv run --frozen python -m pytest tests/unit_tests/test_go2jump_aligned_warp.py -q -m warp`;
  `uv run --frozen ruff check .`;
  `uv build --wheel --out-dir /tmp/opencode/go2jump-ready-trigger-fresh-20261203/dist`.
- Expectation: portable regressions and actual aligned Warp path pass; wheel
  builds; any unrelated existing lint failures remain visible, not auto-fixed.
- Actual: **2344 passed,106 deselected** default; **28 passed** gym;
  **24 passed,9 skipped,1 deselected** learning; **1 passed** actual Warp.
  Wheel PASS. Whole-repo Ruff exits1 with the same **64 pre-existing errors**,
  all in untouched `gpu_qp/scripts/` and `gpu_unconstrained/scripts/` supplement
  trees. Do not interpret scoped-clean lint as whole-repo lint cleanliness.
  Frozen custom deployment SHA check PASS; no deployment implementation edits.
- Logs: evidence root `/tmp/opencode/go2jump-ready-trigger-fresh-20261203/`,
  `v2-{default,gym,learning,warp,whole-ruff,wheel}.log` and `v2-results.log`.
- Result: test/build **PASS**; whole-repo lint **baseline failure retained**.
  New scheduled-readiness focused review and scoped lint precede training.

### Verification result — V1 final core review; V2 native gate

- Commands: `uv run --frozen python -m pytest tests/unit_tests/test_go2jump_scheduled_readiness.py tests/unit_tests/test_go2jump_readiness_fresh.py tests/unit_tests/test_go2jump_evaluation.py -q`;
  `uv run --frozen python -m pytest tests/unit_tests/test_go2jump_scheduled_readiness.py tests/unit_tests/test_go2jump_aligned_warp.py -q -m warp`.
- Expectation: current-readiness sampling, mixed-world consumption, terminal
  flags/GAE, physical-failure precedence, manual backward compatibility and
  actual native CUDA failure/reset path agree with the approved contract.
- Actual: **355 passed,1 deselected** focused; **2 passed,10 deselected** actual
  Warp. The new native test uses a test-only 10-second readiness hold to isolate
  failure at the 0.30-second boundary; it does not change the production hold
  or establish learned readiness. Physical failure already present at a
  scheduled boundary remains outcome2; only the unready world becomes outcome4.
  All seven touched Python files pass scoped Ruff and format checks.
  `git diff --check`, deployment SHA, final CPU prepare/no-learning metadata and
  touched-file <=100000-byte guards PASS.
- Logs: evidence root `v1-final-focused.log`, `v2-final-warp.log`.
- Result: **PASS**. No new reward coefficient. Existing terminal joint-safety
  cost can still apply on a failed step if unsafe joints coincide with outcome4;
  zero explicit readiness penalty is not a promise of zero terminal cost.
  Ready-subset goal sampling can change RNG consumption relative to V35; this
  is a fresh-seed experiment, not a matched resumed trajectory.

### V4 authorized fresh training command

Following V1–V3 PASS, run exactly once from the product root:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/jump_controller/train_scheduled_trigger_readiness.py \
  --run-name jump-v36-ready-trigger-fresh1000-20261203-a
```

Log: `/tmp/opencode/go2jump-ready-trigger-fresh-20261203/stage1000-training.log`.
Fresh initialization, no parent, 1000 updates only. Frozen source hashes are
recorded before launch and must match after training/evaluation/recording.
After this run: artifact audit, five-height CPU/Warp fixed-manual endpoints and
one goal0.55 MP4, then stop. No automatic continuation, tuning or commit.

### Authorization update — after each MP4, plateau checks up to total4000

While the initial fresh run was in progress, the user requested: after the MP4,
check plateau every1000 for **another3000 updates maximum**, and explicitly
requested **an MP4 for every checkpoint**. This supersedes the original
1000-only stop/continuation prohibition, not the unchanged-rule/no-tuning scope.

- First audit/evaluate/record checkpoint1000. Then evaluate every configured
  ordinary reward, terminal reward and total from the1000-row raw block:
  preceding200 versus final200, `abs(L-P)/max(abs(P),abs(L),1e-5) <= .05`.
  Stop early only if **all** terms are flat. Improvement and worsening both
  count as nonflat; flat zero readiness is unlearned, not success.
- Missing, inconsistent or nonfinite comparison windows block continuation.
  Recompute from raw logs; cached decisions never authorize a block.
- If verified/nonflat, one unchanged1000-update continuation at a time,
  restoring actor, critic and both Adam states (including adaptive LR alignment).
  Fresh simulator/RNG/counters per block are not exact trajectory continuation.
- Checkpoints reached:1000,2000,3000,4000. **Every reached checkpoint requires
  artifact/state audits, the same fixed five-height CPU/Warp endpoints and one
  goal0.55 MP4 before another block.** No favorable rerolls or protocol changes.
- Hard cap **4000 total**, i.e.3000 beyond the original fresh1000; no4001+.
  Stop at cap even if some components are nonflat. No tuning, deployment,
  hardware operation, commit or archive. Remain in edit phase until handoff.

Bounded launcher: `train_scheduled_readiness_plateau.py`, new study kind
`scheduled_trigger_readiness_plateau`, valid parents1000/2000/3000 only; root
must be V36 fresh (not V34/V35), selector `ready_or_terminate` throughout.
Initial development verification: **81 focused tests passed**, scoped Ruff and
format PASS (subagent). Real parent restoration preparation and main review
are still required before any continued learning.
