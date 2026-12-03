# Go2 jump custom implementation and deployment contract

Status: Edit — larger movement verified; peak 0.519 m, target not met — 2026-12-02

## Goal and sequence

First build a guarded jump-specific CustomConfig and its written deployment
contract. Only after those files are built and verified, separately implement
training changes to match deployment. Do not retrain or operate hardware in this
plan's first stage. Existing deployment code must remain untouched.

## Baseline

- Product: `bh574/final/dev/jump`, HEAD `faeb390`, clean at inspection; five
  commits ahead of its configured offline_RL upstream. CORL is aligned at
  `02c9aa6ffbbf75229b9272d677b23684efd39da3`.
- Separate `.opencode` repository has pre-existing dirt and three unpushed
  commits; preserve it entirely.
- Existing jump checkpoints were trained at 50 Hz, PD gains 80/2, without the
  deployment action EMA. They are not compatible with the proposed target.
- Current DeployConfig defaults: 100 Hz, gains 30/2, EMA enabled with a 0.095 s
  time constant. CustomConfig does not expose constructor settings for these.
- Prior source audits and simulation findings remain in the jump controller
  plan and its linked Exec continuations; do not duplicate that curriculum.

## Stage 1 — two requested deliverables

### 1. `go2_deploy/custom_implementation/go2jump.py`

Create a discoverable CustomConfig subclass with task_name `go2jump` using the
existing extension hooks only. Do not modify DeployConfig, MainController,
remote handlers, exporter, bundle loader or existing custom implementations.

- Declare the exact 47-dimensional actor observation order and piece sizes:
  angular velocity, projected gravity, elapsed event time, goal height, relative
  joint positions, joint velocities, previous scaled residual action, oscillator
  sin/cos and oscillator frequency.
- Preserve canonical FL/FR/RL/RR hip/thigh/calf ordering, jump nominal stance
  `[0, 0.75, -1.5]` repeated four times, and existing observation/action scales.
  Do not add privileged height or linear velocity actor inputs.
- Own pending versus latched height, trigger timestamp, monotonic elapsed time,
  oscillator state, and explicit reset/rearm state. Waiting elapsed input is -1;
  accepted trigger starts at zero. Active goal is immutable; rejected trigger
  requests are not queued. Software state is not proof of physical readiness.
- User-confirmed lifecycle: no deployment readiness or touchdown detection is
  required. The timer advances continuously after trigger, including through
  landing. An explicit operator reset/rearm returns the actor timer to -1 and
  permits another trigger. Height edits affect only the next accepted jump.
  Reset/rearm is neither emergency stop nor evidence of safe physical support.
- Keep task-specific remote interpretation inside this class. Use unoccupied
  buttons only, consume held presses once, and document control-rate sampling
  limitations. Never override global emergency stop, custom-control activation,
  gain adjustment or controller-mode mappings.
- Current user-approved mapping supersedes the initial L1/R1/R2/L2 buttons:
  raw left-stick `Ly` adjusts pending height, Start triggers, Select resets.
  Dead zone +/-0.15, maximum rate 0.10 m/s, height bounded 0.45–0.65 m. Keep the
  two button actions in one mapping and axis/rate/dead-zone declarations adjacent
  in the custom implementation. No generic velocity-command observation added.
- Separate button sampling/edge handling from semantic actions. One action per
  observed button press; reset takes precedence over held/simultaneous trigger,
  and height edits never change the active goal. Accept
  task controls only in custom-control mode; require release/fresh presses after
  entering it. Do not replay input missed between control samples. Document
  packet/control-rate limitations and unverified firmware button combinations.
- Reject duplicate, unsupported or known globally reserved bindings rather than
  silently shadowing controls. This validation covers repository mappings, not
  unknown Unitree firmware behavior. Existing global controls remain unchanged.
- Guard required runtime settings: 100 Hz, kp 30, kd 2, EMA enabled and 0.095 s
  time constant, consistent derived EMA factor, posture, scales and dimensions.
  Fail explicitly on mismatch; do not silently modify the controller config.
- Validate relevant custom inputs/state, including finite bounded goal heights
  and monotonic time. Do not advertise these checks as a complete live sensor,
  stale-data, deadline or hardware safety validation layer.
- Determine exactly when guards can run through existing hooks. A guard in the
  first custom control tick is not a pre-activation safety gate. If a required
  guarantee is unavailable without another deployment-code edit, document it
  and stop for user decision rather than bypassing it.
- Do not infer that an old 47-input checkpoint matches new controller dynamics.
  Record the intended future artifact requirements and absent metadata checks.

### 2. `docs/notes/go2jump/deployment-contract.md`

Document the implementation API, control bindings, observation table (units,
frames, dimensions and scaling), joint/action mapping, stance, target timing,
PD/EMA semantics, previous-action meaning and oscillator initialization/reset.

Include a waiting/triggered/operator-reset transition table with exact sources
of each event. Touchdown causes no automatic input transition. Separate actor
inputs from simulation reward-only measurements.
Do not substitute an invented hardware height/vertical-velocity estimator for
the simulator's privileged launch qualification.

State prominently:

- This is guarded integration scaffolding, not authorization to move hardware.
- Existing checkpoints remain trained under the old dynamics until retraining.
- The custom class cannot configure global controller timing/gains/EMA merely
  by declaring attributes; it verifies the supplied DeployConfig instead.
- Existing bundle metadata is incomplete for certifying every behavioral
  setting; shape/hash checks alone do not establish semantic compatibility.
- Known landing reliability and process-dependent safety limitations remain.
- First-touchdown actor-time reset to -1 was a temporary playback intervention,
  not the deployment contract. Only operator reset/rearm resets this input;
  future training must reproduce that interface without requiring deployed
  physical readiness or touchdown detection.

## Decisions to settle before Stage 1 implementation

1. RESOLVED (revised after launcher-combination review): raw Ly height control,
   Start trigger, Select reset/rearm; centralized declarations specified above.
   Firmware-level conflicts still require verification before hardware use.
2. RESOLVED: no automatic hardware readiness or touchdown detection dependency;
   simulation may still detect these events for rewards and evaluation.
3. RESOLVED: continuously advancing actor timer after trigger, no touchdown or
   fixed-duration reset. Operator reset/rearm explicitly returns it to -1.
4. RESOLVED: explicit reset/rearm permits the next trigger, never automatic
   rearming. Initial/observed custom entry requires all-button release, explicit
   reset/rearm, release and fresh trigger. A pressed or held reset consumes
   trigger edges; observed mode exit disarms inputs without resetting event time.
   Entire mode excursions between callbacks remain undetectable and documented.
5. RESOLVED: user authorizes offline regression tests under `tests/unit_tests/`.
   Add `tests/unit_tests/test_go2jump_deployment.py` for custom implementation
   contracts, with synthetic controller/messages and no hardware/SDK connection.
   Existing deployment code remains untouched. The two requested deliverables
   are the new custom implementation and its deployment contract.

## Stage 1 verification

- V1: offline import/discovery without Unitree SDK or robot connection; confirm
  custom class selection and exact 47-input/12-action shape, order and scales.
- V2: synthetic controller/messages exercise configuration guard failures,
  height validation/latching, continuous timer, button consumption and explicit
  reset/rearm, with no sensor-event dependency. Compare assembled observations
  against the agreed task
  contract from identical synthetic inputs, not just dimensions.
- V3: run scoped Ruff and relevant existing offline deployment/jump tests using
  frozen uv; record exact commands, expectations, results and logs in Exec.
  No motor publication, hardware connection, export-as-safe claim or training.
- Review both deliverables with the user before proceeding to Stage 2. Commit
  only with separate user approval; do not archive the plan automatically.

## Stage 2 — training alignment (approved; no PPO budget)

After Stage 1 acceptance, the user approved implementation and offline/scripted
verification of the following alignment. No PPO training budget is authorized:

- 100 Hz policy control and PD gains 30/2.
- Applied residual action EMA with time constant 0.095 s, matching deployment
  initialization and update order. At 100 Hz, alpha = 1-exp(-0.01/0.095).
- Previous-action observations representing the same applied smoothed residual
  and observation scaling as deployment, not a mismatched raw actor output.
- Continuous post-trigger timer, explicit operator-style reset/rearm and agreed
  oscillator observation semantics. Simulator readiness/touchdown reward logic
  must not introduce a deployment-only event-detection requirement.
- Explicit physics frequency/decimation and physical discount/GAE/rollout
  durations. Doubling control frequency changes a 16-step buffer from 0.32 s
  to 0.16 s; do not silently change the temporal training experiment.

First run offline action/observation/EMA parity and scripted crouch-extension
capability diagnostics under these weaker gains and smoothing. The old
scripted takeoff capability result does not transfer automatically. Only then
propose a fresh training budget and physical takeoff/landing evaluation gates.

No training setting changes or training runs are part of Stage 1.

### Stage 2 authorization boundary

The initial **Approve Edit planning** authorization covered source inspection and
the draft below only. Subsequently the user chose one commanded jump per training
episode and repeated jumps in tests, accepted the suggested scheduling/reward/
verification direction, then explicitly selected **Approve Edit** for Stage 2
implementation, parity regressions and bounded scripted capability checks. No
PPO training-update budget, hardware operation, policy deployment/export, commit
or archive is approved.

### Proposed control and collection contract

| Setting | Current jump | Stage 2 recommendation |
|---|---|---|
| Policy/control rate | 50 Hz | 100 Hz, actor frequency explicitly equal to control |
| Physics rate | 200 Hz | Retain 200 Hz, decimation 2, physics dt 0.005 s |
| Nominal PD gains | 80/2 | 30/2; no changes to deployed global defaults |
| Residual action scaling | `[0.2,0.3,0.3]` repeated four times | Unchanged |
| Nominal posture | `[0,0.75,-1.5]` repeated four times | Unchanged |
| Action EMA | None | Time constant 0.095 s, once per 0.01 s policy tick |
| Previous-action observation | Unsmoothed scaled residual | Previous applied EMA residual, divided by the same scale |
| Oscillator | Random initial phase, frequency 1–3 Hz | Phase zero at first policy decision, fixed 2 Hz; continuous across trigger/rearm |
| Actor inputs | Explicit 47 fields | Same order, widths, frames and scales; no linear velocity/contact/lifecycle flags added |
| Critic inputs | Existing 51 fields | Unchanged unless a later separately approved design requires otherwise |
| New transitions/update | 65,536 | Recommend retain 65,536 |
| Environments × consecutive steps | 4096 × 16 (0.32 s) | Recommend 2048 × 32 (0.32 s) |
| Optimizer minibatch / max gradient steps | 32,768 / 24 | Retain, separate from collection geometry |
| Discount / GAE | Literal gamma 0.99 / lambda 0.95 at 50 Hz | Recommend physical horizons 2.0 s / 0.4 s, converted by repository convention |

The 2048-world recommendation preserves collection size and 0.32 s per-world
duration, but changes concurrent diversity, RNG population and utilization. The
alternative 4096 × 32 preserves worlds/duration but doubles collection size to
131,072 and changes sample reuse at fixed optimizer work. Leaving 4096 × 16
would instead shorten each trajectory to 0.16 s. The user accepted the suggested
2048 × 32 geometry and physical horizons. These changes are not a controlled
one-variable learning experiment.

The frequency converter uses `1 - 1/int(horizon/dt)`, not exponential decay.
At nominal dt 0.01 s, proposed horizons derive gamma 0.995 / lambda 0.975;
verify actual conversion and integer rounding. Exact continuous attenuation
would instead use `sqrt(0.99)` / `sqrt(0.95)`. The recommendation follows the
repository horizon convention, but these alternatives are not identical and
must not be silently interchanged. No PPO algorithm or generic timeout/GAE
rewrite is included.

### Applied action and EMA implementation design

For normalized actor output `u_k`, scale `S`, raw residual `r_k` and applied
residual `a_k`:

```text
r_k = S * u_k
alpha = -expm1(-control_dt / 0.095)
a_k = alpha * r_k + (1 - alpha) * a_(k-1)
joint_target_k = nominal_joint_position + a_k
actor_previous_action_k = a_(k-1) / S
```

At 100 Hz alpha is approximately 0.099912. Follow actual deployment order:
custom interface update → observation using previous applied residual → policy
inference → scaling → EMA/history update → PD target. Do not filter normalized
observations, add the nominal stance inside the EMA, or filter once per physics
substep. Simulation torque clipping remains a simulator feature, not proof of
an equivalent hardware clamp.

Recommended jump-only implementation:

1. Introduce independent jump-owned raw-command and applied-residual buffers.
   Keep `dof_pos_target` representing the applied residual used by observations
   and PD. A narrow `Go2Jump.set_state` interception for this action alone scales
   and copies the actor command to the raw buffer; other state names delegate.
2. At the start of jump's pre-decimation hook, update the EMA **once** in place,
   before existing action-change cost/history calculations and physics.
   `_previous_action` must remain an independent copy, not an alias to applied
   action. Generic assignment currently rebinds action attributes, so do not
   retain a presumed live alias across that assignment.
3. Generic target histories updated after physics must contain applied residuals.
   Preserve pure reward readers, event-pulse compensation, physics integrals and
   ordinary/terminal masks. Keep current action-change reward definition for
   this alignment scope, but explicitly acknowledge that a per-step difference
   is not physically invariant when the control rate changes; no silent
   reweighting or derivative normalization.
4. A fresh physical world/controller initializes raw/applied/history to zero.
   Operator reset/rearm preserves them. Test nonzero inherited history, including
   conceptual entry from intermediate control; zero at every activation would
   not match deployment. Do not introduce hidden filter precharge.

The lifecycle/controller alignment should not silently revert the selected
concave/best-progress/contact-and-velocity/qualified-landing study settings.
Their exact use/default or experiment-local routing must be explicit in the
implementation approval, because legacy constructors currently retain older
selector defaults. Changing controller dynamics does not by itself approve a
reward redesign or automatic promotion of historical study coefficients.

### Operator interface versus reward lifecycle

Keep software command state separate from simulator reward/event flags:

| Operation | Actor interface | Reward/physics bookkeeping |
|---|---|---|
| Fresh world/controller | Pending/last goal 0.55 m, timer -1, unarmed, phase zero, EMA/history zero | Initialize simulator event and reward buffers |
| Operator-style rearm | Timer -1; retain pending/last goal, phase and EMA; permit fresh trigger | Explicit event reset only, not physical world reset; clear per-event no-farming histories |
| Accepted trigger | Latch pending goal, timer zero, then advance continuously | Start a new bounded event; no simulator readiness test in the public trigger API |
| Touchdown / qualification / recovery | No actor timer reset or oscillator restart | Detectors remain for rewards, safety and evaluation |
| Training failure/deadline/world reset | Episode may end/reset | Distinguish episode termination/reset from a deployment automatic rearm |

The actor timer should have its own trigger latch and simulation-time origin,
not inherit the current reward `running` mask that stops on failure/recovery.
When physics continues and the latch exists, elapsed time advances until explicit
rearm or a fresh world reset. The actor is never given simulator readiness,
touchdown, world vertical velocity or height to implement this software timer.

Apply synthetic operator commands at a **policy decision boundary**, before the
next actor observation. Do not accept a scheduled trigger partway through a
physics decimation and present a nonzero first elapsed value without recording
that difference. Goal changes while waiting or active edit only pending height;
the actor sees the last latched goal until the next accepted trigger.

Approved initial scheduling is a sampled software trigger time independent
of measured readiness, with a fixed preparation delay plus a recorded random
wait. Retain simulator readiness detection for shaping/evaluation, not command
permission. A readiness-gated curriculum is an alternative, but conditions
exposure on privileged physical state and must be declared explicitly. Removing
the trigger gate also requires reviewing the existing readiness-failure timeout;
do not keep a hidden physical gate under a renamed software interface.

Rearm must be an explicit API/event, not a call to `_reset_idx`. Resetting event
histories must not erase already-earned control-step reward pulses before the
runner reads them. Reject active retriggers unless rearm was explicitly applied;
no queued trigger or touchdown-driven reset. Exercise at least two rearm/trigger
cycles in deterministic parity traces without resetting physical state.

**Approved exposure:** one commanded trigger per physical training episode, then
world reset. Repeated physical hops are not suppressed or relabeled as separate
commands. Test at least two manual rearm/trigger cycles without world reset,
preserving EMA/history/oscillator. These tests establish interface behavior, not
learned repeated-use generalization. No PPO episode/update budget is approved.

### Constructor, reset and oscillator boundaries

Current construction/public `reset()` performs a real warmup control step, while
runner partial `_reset_idx` calls return a fresh observation without that step.
Define the first **observable policy decision** as phase zero for both paths.
Use an explicit post-warmup interface initialization/rebase for public reset;
do not blindly skip the first physics phase increment after every partial reset,
which would duplicate phase zero for an extra policy decision. Do not rewind
physical time or states to fake parity. Constructor warmup must neither accept
synthetic commands nor generate new event payments/counters.

Thereafter fixed 2 Hz phase advances by real simulated dt while waiting/active,
and neither trigger nor manual rearm resets it. Only a fresh controller/world
initialization resets phase. Preserve per-world masking, independent clocks and
runner done-flag ordering: reward read occurs before physical reset, and done
flags must survive reset until storage consumes them. No generic runner or
normalization burn-in changes are included.

### Proposed source scope and compatibility

- Primary code: `gym/envs/go2/go2jump.py` and `go2jump_config.py`, jump-specific
  action filtering, software event clock/rearm API, oscillator and configuration.
- Focused tests: new training/deployment parity tests plus nearest jump event,
  observation/action/reset tests whose intentional contract changed. Keep the
  offline custom-deployment tests as the deployed reference, not rewrite them
  to conceal training disagreement.
- A bounded offline scripted capability helper and report under this plan's
  supplements may be proposed with the implementation approval; no arbitrary
  sweep or PPO training follows automatically.
- No edits to existing `go2_deploy/` code, global RC/controller/export paths,
  generic `TaskSkeleton`, `LeggedRobot`, `Go2Trot`, PPO/storage/runner or unrelated
  tasks unless a concrete blocking issue is raised and separately approved.
- Existing 50 Hz / 80–2 / unfiltered checkpoints are **not** compatible artifacts
  for the new controller. Detect and fail clearly on old saved configurations
  missing required new contract fields; no silent fallback, shape-only acceptance
  or automatic migration. Decide whether to preserve legacy replay via an
  explicitly versioned legacy path or keep those studies on their saved sources.
- Hash changed source/configs and record explicit controller/interface version,
  actual EMA alpha/order, timer/rearm/oscillator and geometry/discount settings in
  any later study metadata. Config source alone does not restore runtime selectors.

Gain/mass/friction randomization must be **disabled and recorded** for analytic
parity and the nominal scripted diagnostic. Any later training domain
randomization around nominal gains 30/2 is a separate explicit configuration
choice, not exact fixed-hardware parity. Old inherited gain randomization must
not go unnoticed in the nominal comparison.

### Stage 2 verification design (future implementation gate)

| Gate | Expected evidence |
|---|---|
| V4 EMA/action parity | Step, impulse and alternating anisotropic actions; exact scale → EMA → nominal order; initial/nonzero history; one update per 100 Hz tick, not per physics sample |
| V5 observation/interface parity | All 47 values against custom deployment from identical synthetic inputs; previous applied residual; goal latching, elapsed zero/continuous timing, explicit rearm preserving phase/history, no contact/readiness dependency |
| V6 reset/event accounting | Constructor/public warmup versus partial reset; masked two-event traces; no aliases or duplicate EMA; detector/pulse/integral/dt conservation, termination precedence, done flags; no history/pulse farming |
| V7 configuration/regressions | Explicit 100/200 Hz and decimation 2, actor frequency, selected discount conversion and actual rollout geometry; fail old config clearly; trot/base unsmoothed regressions unchanged |
| V8 portable/optional/build | Frozen-uv focused tests, default unit suite, explicit `gym` and `learning` suites, scoped/full Ruff classification and wheel; real CPU/Warp parity separately from skips |
| V9 scripted capability | Bounded nominal crouch/extension schedules through the **same actor scaling and EMA path**, unchanged 30/2 gains/limits/200 Hz physics, finite traces and safety-first stopping |

V9 must not bypass the filter, inject upward velocity, increase gains, precharge
action state or silently select a larger action range. Specify safe joint-target
bands and number of candidates/replicas before execution; record selected
commands and every failure. Measure root height/vertical velocity, foot support,
nonfoot contacts, flight/apex, landing/recovery, target/actual joint motion and
raw/applied torque clipping. A valid takeoff result would establish only nominal
simulated capability, not PPO discovery or hardware/landing safety. Failure
would require discussing this weaker controller before spending training budget.

### Decisions required before implementation approval

1. Collection/discount recommendation: **2048 worlds × 32 steps, 65,536 samples**,
   physical horizons **2.0 s / 0.4 s** with repository conversion. Alternative
   world/sample choices and exact-square-root discounts are documented above.
2. Synthetic trigger curriculum: recommend software-time scheduling independent
   of readiness; choose concrete preparation/wait ranges and one versus repeated
   events per physical episode. Readiness/landing reward detectors stay internal.
3. Choose explicit new controller/config version and old-artifact rejection or
   versioned legacy strategy. No accidental reinterpretation of old studies.
4. Approve implementation/verification and a **bounded** nominal scripted probe
   separately from any future PPO training budget. No training iterations are
   authorized by this draft.

## Exec — 2026-12-02 — phase edit (V1–V3)

User approved Stage 1 Edit after settling the operator-driven lifecycle, initial
button mapping and offline regression-test scope. Fresh implementation start;
no existing implementation or verification results to resume for this plan.
Baseline product HEAD faeb390 on bh574/final/dev/jump; only this untracked draft
plan is dirty, five commits ahead of its configured offline_RL upstream. CORL
aligned. Separate .opencode retains 14 pre-existing dirty entries and three
unpushed commits, outside scope. No commit, hardware, export or training run is
authorized. Existing deployment files and task/training configurations must
remain byte-for-byte unchanged.

Implementation review found two boundary limitations to preserve explicitly:
runtime hooks run after controller construction, and recovery/emergency-stop
intervals may have no custom-hook calls. Therefore runtime guard exceptions are
not certified pre-activation motor interlocks, and observed-mode button release
handling cannot prove detection of every transition between hook calls. The
contract must disclose these rather than monkeypatch global handlers/threads.
User explicitly approved proceeding with those documented limitations and
keeping hardware use blocked pending independent review. Existing deployment
and training source hashes were saved to
`/tmp/opencode/go2jump-deployment-20261202/existing-source.sha256` for the final
unchanged-source check.

### Verification result — V3 existing deployment regression subset

- Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest tests/unit_tests/test_deploy_optional_sdk.py tests/unit_tests/test_go2_deploy_obs.py -q`.
- Expectation: existing offline SDK-optional imports and trot observation/action
  behavior remain intact; no hardware connection.
- Actual: 11 passed in 3.04 s. PASS for this subset, not new jump implementation
  validation or hardware safety evidence.
- Log: `/tmp/opencode/go2jump-deployment-20261202/existing-deploy-tests.log`.
- A documentation patch initially used a nonexistent anchor and was rejected
  atomically; no implementation or test result was affected.

### Implementation and verification result — V1/V2 focused contracts

The new discoverable `Go2Jump` implementation and deployment contract now exist.
Public helpers are `validate_runtime(controller)` and
`set_pending_goal(controller, height)` alongside the standard CustomConfig hooks.
One `BUTTON_BINDINGS` table owns remapping. Per-controller state keeps pending
and latched height, trigger time, continuous elapsed time, fixed 2 Hz oscillator,
operator arming and observed current-level button history. No hardware-event
gate, automatic touchdown reset, motor/SDK operation or global-handler mutation
was added. Guards verify target settings, dimensions, scales, posture, bounded
goals and timing, without modifying configuration.

Review strengthened reset priority: a trigger edge while reset remains held is
discarded, not queued for release. A new regression covers this. Initial entry
also requires explicit rearm after all-button release; this conservative detail
is prominent in the contract. Observed mode exit does not reset timer or goal.
The contract discloses both invisible between-hook mode excursions and the
empty-observation-vector path that dispatches no custom getter; explicit
offline/pre-start validation is required and is not inserted into old startup.

- Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest tests/unit_tests/test_go2jump_deployment.py tests/unit_tests/test_deploy_optional_sdk.py tests/unit_tests/test_go2_deploy_obs.py -q`.
- Expectation: SDK-free discovery, analytic 47-input/12-action mapping, guard
  failures, operator timer/goal/edge semantics and existing deployment behavior.
- Actual: 75 passed in 3.74 s, with scoped Ruff passing. PASS for this version.
  A further static comparison of observation layout/scales/posture with current
  task config was then added; final focused/full results follow below.
- Logs: `/tmp/opencode/go2jump-deployment-20261202/focused.log` and
  `scoped-ruff.log` in the same directory.
- Delegate's initial focused implementation check passed 74 tests; subsequent
  main review added held-reset and task-config comparison coverage. Synthetic
  tests do not establish live sensor validity, real-time guarantees, firmware
  button compatibility, checkpoint semantics or physical safety.

### Verification result — V3 final offline gates and preservation

Commands ran from `BigRedGym/`, with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` for
pytest and frozen uv throughout:

| Command | Expectation | Actual / result | Log in `/tmp/opencode/go2jump-deployment-20261202/` |
|---|---|---|---|
| `uv run --frozen ruff format go2_deploy/custom_implementation/go2jump.py tests/unit_tests/test_go2jump_deployment.py` and `uv run --frozen ruff check <same two files>` | Scoped style clean | PASS, no formatting changes | `scoped-ruff-final.log` |
| `uv run --frozen python -m pytest tests/unit_tests/test_go2jump_deployment.py tests/unit_tests/test_deploy_optional_sdk.py tests/unit_tests/test_go2_deploy_obs.py -q` | New analytic/state/config contracts and existing deployment regressions | PASS: 76 tests, 3.76 s | `focused-final.log` |
| `uv run --frozen python -m pytest -q` | Default portable regression gate | PASS: 1891 passed, 105 deselected | `unit.log` |
| `uv run --frozen python -m pytest gym learning -q` | Explicit colocated suites | PASS: 52 passed, 9 skipped, 1 deselected | `colocated.log` |
| `uv build --wheel` | Package builds with new module | PASS | `build.log` |
| `sha256sum --check /tmp/opencode/go2jump-deployment-20261202/existing-source.sha256` | Every pre-session tracked file under `go2_deploy`, `gym`, `scripts` unchanged | PASS | `existing-source-check.log` |
| `uv run --frozen ruff check . --output-format json` | Whole-repository lint | Unrelated baseline failure; classification recorded below | `ruff-all.json` |

The final focused check includes direct comparison with current task observation
names/order, required scales and nominal posture. This is static interface
agreement, not matching the old 50 Hz/80-2 controller dynamics or existing policy
weights. No physics/backend code changed; no hardware, SDK connection, training,
policy inference/export-as-safe or optional-backend execution was performed.
Skips are not backend evidence. Stage 2 remains unapproved.

### Read-only integration review and known launcher combinations

An independent source review found no further concrete timer, goal-latching,
reset, observation-order/scaling or control-field-mutation defect. It identified
a missing contract warning: the existing launcher separately recognizes L1+R1
(start) and L2+R2 (stop) after a one-second hold. Custom cancellation and reset
priority cannot suppress that process's handlers. The contract and custom-file
docstring now name these combinations and warn against testing them with a live
launcher; process stop is not a certified motor-safe stop. Bindings remain as
user approved and all old deployment code remains untouched. This review does
not establish firmware compatibility or authorize motor activation.

Deliverables: new `go2_deploy/custom_implementation/go2jump.py` and
`docs/notes/go2jump/deployment-contract.md`, authorized new offline regression
file, and this plan/journal/test-catalog maintenance. Await user acceptance
before later training alignment; no commit, archive or default promotion.

### Verification result — V3 final scope/style audit

- Commands: scoped `uv run --frozen ruff format --check` and `ruff check` on the
  two new Python files; frozen-uv Python classification of `ruff-all.json`;
  `sha256sum --check` on the saved existing-source manifest; `git diff --check`;
  `git status --short` and per-file size checks.
- Expectation: no existing deployment/training source changed, no unrelated
  staged/source edits, style clean for new code, file-size limits respected.
- Actual: scoped style, source hashes and diff checks PASS. Whole-repo Ruff has
  exactly 64 pre-existing errors, exclusively in untouched
  `docs/plans/supplements/gpu_qp/scripts/` and `gpu_unconstrained/scripts/`.
  No error involves this session's new code. Thus global lint remains a known
  baseline failure, not a clean gate. The static observation/task-config
  comparison and held-reset test are covered by the final 76-focused/1891-default
  test runs above; later changes were documentation/docstring only.
- Logs: `ruff-all.json`, `existing-source-check-final.log`, plus terminal output
  for classification/style/scope. The six session paths are the two requested
  deliverables, approved new test, plan, journal and test catalog; no staging or
  commits. Separate `.opencode` dirt and the aligned CORL submodule are untouched.
- Limits: these are offline analytic/interface checks, not hardware clearance,
  old-checkpoint compatibility or completed Stage 2 training alignment.

## Exec — 2026-12-02 — phase edit (V1–V3 joystick mapping revision)

User approved the joystick proposal, then explicitly selected Edit with dead
zone +/-0.15 and maximum pending-height rate 0.10 m/s. This supersedes the
initial four-button height/trigger/reset mapping; previous verification entries
above remain historical. New controls are raw `Ly` for pending height, Start
trigger and Select reset. No velocity-command actor inputs, generic handler
edits, training changes, hardware operation, commit or archive are authorized.

Resuming the same uncommitted Stage 1 work on `bh574/final/dev/jump` at faeb390,
five commits ahead of its configured upstream. The same six product paths are
dirty; CORL aligned, no unrelated product changes. Pre-edit existing-source
manifest still matches, logged in
`/tmp/opencode/go2jump-deployment-20261202/joystick-baseline-source-check.log`.
Separate `.opencode` pre-existing dirt remains outside scope.

The implementation must sample raw normalized axis under the existing lock,
ignore generic velocity-command scaling, validate finite [-1,1] input, use a
proportional dead-zone remap and bounded 0.45–0.65 m pending height, and preserve
active-goal latching. Sampled height integration is capped at one control period
per callback to avoid catch-up jumps after gaps. Entry/remapping requires
neutral stick and released buttons, then explicit reset and fresh trigger;
observed mode exit disarms inputs without resetting event time. Button/axis
remapping remains in adjacent declarations in the custom file. All earlier
guard-timing, firmware, invisible-mode-transition and hardware limitations remain.

Verification scope: updated synthetic joystick/dead-zone/rate/dt/gap and
invalid-input tests, existing button/timer/observation/guard regressions, default
and colocated suites, scoped/full lint, wheel build and unchanged-source hash
check. The old deployment/training files must remain byte-for-byte unchanged.

### Verification result — V1–V2 joystick implementation and focused checks

- Command: `uv run --frozen python -m pytest
  tests/unit_tests/test_go2jump_deployment.py tests/unit_tests/test_go2_deploy_obs.py
  tests/unit_tests/test_deploy_optional_sdk.py -q`; scoped Ruff format/check on
  the two new Python files.
- Expectation: raw joystick edits only pending height with the agreed rate,
  dead zone, bounds and no catch-up; Start/Select preserve reset/latch/timer and
  observation guards; existing offline deployment contracts remain intact.
- Actual: **115 passed** (including **104** custom-jump cases), final delegate
  run 3.80 s. Scoped formatting and lint passed. Invalid raw samples are validated
  before clock/input mutation. Held reset suppresses both height editing and
  trigger edges. Mapping changes require neutral/rearm. Only the custom file and
  its authorized test were edited by the delegate.
- Log location: delegate terminal output; independent full verification below
  writes `joystick-focused.log` and the remaining `joystick-*` logs under
  `/tmp/opencode/go2jump-deployment-20261202/`.
- Result: **PASS**, offline contract evidence only, not hardware safety or
  compatibility of old 50 Hz / 80–2 / unsmoothed policy artifacts.

### Verification result — V3 joystick full regression and preservation

- Commands, from the product root with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`
  for pytest: `uv run --frozen python -m pytest
  tests/unit_tests/test_go2jump_deployment.py
  tests/unit_tests/test_deploy_optional_sdk.py tests/unit_tests/test_go2_deploy_obs.py
  -q`; `uv run --frozen python -m pytest -q`;
  `uv run --frozen python -m pytest gym learning -q`; `uv build --wheel`;
  scoped Ruff format/check on the two new Python files;
  `uv run --frozen ruff check . --output-format json`;
  `sha256sum --check
  /tmp/opencode/go2jump-deployment-20261202/existing-source.sha256`;
  `git diff --check`.
- Expectation: joystick and prior offline deployment contracts pass without
  changing existing deployment/training source or unrelated code; package builds;
  scoped formatting/lint stays clean. Full lint must distinguish existing
  unrelated failures rather than silently claim a clean repository.
- Actual: **115 focused passed** in 3.79 s; **1930 default unit passed,
  105 deselected** in 52.91 s; **52 colocated passed, 9 skipped, 1 deselected**
  in 2.53 s. Wheel built. Scoped format/lint, source-manifest checks and diff
  whitespace checks passed. Full Ruff returned exit 1 for exactly **64 existing
  errors**, all in untouched `gpu_qp/scripts/` or `gpu_unconstrained/scripts/`
  study directories; no session-file errors. The combined shell's exit 1 was
  this known global lint failure, not a test/build/source-preservation failure.
- Log location: `/tmp/opencode/go2jump-deployment-20261202/joystick-` prefixed
  `scoped-ruff.log`, `focused.log`, `unit.log`, `colocated.log`, `build.log`,
  `source-check.log`, `source-check-final.log`, `ruff-all.json`.
- Result: **PASS** for assigned offline tests, scoped style, build and source
  preservation; **global Ruff remains failing on unrelated baseline errors**.
  Skips are not backend evidence. No hardware, SDK connection, simulator training,
  policy export or Stage 2 training/controller changes were performed.

### Review and consequences

Independent read-only review found no concrete mismatch between the new code,
tests and contract for raw-axis/rate/dt behavior, entry/remap gating, held-reset
priority, continuous clock/oscillator, latched goals and validation before input
mutation. This was a source review, not hardware or runtime timing validation.

The current controls are raw left-stick height adjustment, Start trigger and
Select reset/rearm, with declarations confined to the new custom file. They
avoid the repository launcher's L1+R1 / L2+R2 pairs by default; firmware controls
remain unverified. Existing tracked deployment and training sources match the
pre-session manifest byte-for-byte. The same six product paths remain in scope;
separate `.opencode` dirt and aligned CORL submodule are untouched. File-size and
whitespace audits passed. No staging, commit or archive was authorized.

Stage 1 is verified, awaiting user acceptance/direction. Old jump artifacts
remain unapproved for this 100 Hz / 30–2 / EMA interface. Stage 2 training
alignment, scripted capability, fresh training and any hardware work require
separate approval; passing these offline tests does not authorize them.

## Exec — 2026-12-02 — phase edit (V4-design — Stage 2 planning)

The user accepted the Stage 1 direction and explicitly selected **Approve Edit
planning** for a detailed Stage 2 plan before training-code edits or runs. This
session therefore changes planning documentation only; previous no-Stage-2-edit
statements describe the earlier authorization boundary, not an implementation
already performed. Stage 1's verified custom files remain uncommitted.

Freshness check: continuing the same six dirty product paths at faeb390 on
`bh574/final/dev/jump`, five commits ahead of configured upstream; CORL remains
aligned. Separate `.opencode` retains its fourteen pre-existing dirty entries
and three unpushed commits. No new unrelated product dirt, staging, commits,
network operation, hardware, simulation, tests or training in this planning cycle.

### Verification result — V4-design source trace

- What/command: read-only source exploration and direct file review; no test
  command was run. Reviewed the current custom control implementation,
  `main_controller.py:166–204`, `task_skeleton.py:19–54`,
  `legged_robot.py:40–62,100–103,258–270`, `go2trot.py:116–189`,
  `go2jump.py:216–477`, jump/trot configs, frequency conversion,
  `on_policy_runner.py:25–33,127–243`, and discount/GAE utilities.
- Expectation: proposed training order must match actual deployed scaled-action
  EMA/history and software timer, not just observation width or nominal gains.
- Actual: deployment observes previous applied residual before inference, then
  scales and smooths the new action once per control tick. Current simulation
  directly assigns scaled residuals and rebinds the target tensor. Its trigger
  depends on readiness, clock depends on reward-state masks, and phase/frequency
  randomize on reset. Constructor reset executes a warmup physics/control step.
  Current discount/lambda are literals; unchanged values or steps at twice
  control frequency would alter physical horizons. These differences are now
  explicit in the Stage 2 design, with source-local changes and parity gates.
- Log location: source/exploration transcript; this section retains findings and
  anchors. No simulator, training or timing log exists for this planning cycle.
- Result: **Design audit complete**; implementation and physical capability
  remain unverified and unapproved. Detailed choices are listed above for user
  approval. No claim of old-checkpoint or hardware compatibility.

Planning-only final check: `git diff --check`, document size limits and the
pre-session tracked deployment/training source manifest all passed. Manifest
log: `/tmp/opencode/go2jump-deployment-20261202/stage2-planning-source-check.log`.
The journal contains one new planning-cycle entry. No code tests or simulator
runs were needed or performed for these documentation-only changes.

## Exec — 2026-12-02 — phase edit (V4–V9 Stage 2 implementation)

### Authorization, baseline and resolved choices

The user approved one commanded jump per training episode, repeated manual rearm
cycles in tests, readiness-independent software scheduling, unchanged latest
reward choices, preservation of physical collection/discount horizons, and
explicitly selected **Approve Edit** for implementation/parity/bounded scripted
checks. **No PPO training, hardware, commit, archive or deployment operation.**
Resuming the approved plan after Stage 1, not starting a new training campaign.
Product branch remains `bh574/final/dev/jump`; Stage 1's six dirty paths and the
separate `.opencode` repository's unrelated dirt are preserved. Git/submodule
baselines: `/tmp/opencode/go2jump-stage2-20261202/baseline-{product,config}.log`.
The CORL submodule is aligned. Initial GPU observation: RTX 5090, 867 MiB, 0%.

Implementation uses explicit controller profiles: retain `Go2JumpCfg` and
`Go2JumpRunnerCfg` as named, versioned legacy regression profiles; add
`Go2JumpAlignedCfg` and `Go2JumpAlignedRunnerCfg` and route the registered
`go2jump` task to the aligned profiles. This narrow task-registration change
does not alter generic runner/PPO/backend behavior or any deployment code.
Configs without the required controller-contract version must fail clearly,
not silently reinterpret old 50 Hz, unsmoothed checkpoints. Historical synthetic
saved-run tests must explicitly describe the legacy profile they test rather
than accidentally copy the newly registered defaults. Old artifacts are not
deployment-compatible merely because their actor observation width is 47.

The aligned profile selects concave/best-progress/contact-and-velocity/
valid-launch landing with launch weight 10, delay 1.1, readiness 1/5 and other
weights unchanged. Auto command time is a fixed 0.3 s preparation plus uniform
0–1 s software wait, independent of measured readiness; one auto trigger per
physical episode. Manual rearm is event-only and preserves applied action,
history, oscillator and physical state. Readiness still shapes rewards, not
command permission. Operator elapsed time is independent of the reward clock.

Verification will use actual 100 Hz/200 Hz/30–2/95 ms EMA dynamics, 2048 × 32
collection geometry and the repository's physical discount/GAE conversion.
No simulator/learnability outcome has yet been inferred from those settings.
Existing deployment sources, including the new Stage 1 custom implementation,
are separately frozen in
`/tmp/opencode/go2jump-stage2-20261202/deployment-source.sha256` for final checking.

### Bounded scripted capability protocol (V9)

After parity/regression checks, the nominal CPU diagnostic is bounded to standing
baseline plus three crouch thigh/calf pairs (0.90/−1.80, 1.05/−2.10,
1.20/−2.40 rad), each with 80/160 ms extension: seven conditions, two nominal
replicas each. Keep the schedule/extension target and safe joint bands explicit
in the frozen script/metadata. Zero-action preparation is fixed, not a hidden
physical-readiness gate. A failure during preparation is retained, not repaired
by a fallback or injected state. Randomization and pushes are disabled and
recorded for this nominal check only.

Every command goes through normal action scaling, one EMA update per policy
tick, PD and simulator effort clipping. No filter precharge, gain boost, velocity
injection, extra action clamp or direct torque path. Record normalized commands
outside ±1; their use does not prove bounded-policy/PPO learnability. Stop each
trial at first done and preserve every failure. Rank the completed CPU schedules
by observed peak height without concealing safety failures, freeze the two
selected schedules, and validate only those plus standing on Warp, two replicas
each (six Warp trials). No adaptive sweep or reward/controller retuning is
authorized by a failed capability result.

Capture 200 Hz root/joint/contact/command/EMA/PD/effort trajectories, first-done
outcomes, release height/upward velocity/ballistic requirement, physical flight
and apex, stability/recovery and finite-value/source/config provenance. These
nominal, correlated replicas test simulated capability, not reliable learned
landing or hardware safety. The earlier 80/2 unsmoothed capability result is not
evidence for this new controller. Temporary raw evidence lives under
`/tmp/opencode/go2jump-stage2-20261202/`; durable outcomes belong here.

One initial plan-status patch failed atomically on an outdated text anchor and
was corrected; no implementation or pre-session file was partly reverted.

### Verification result — V4–V7 aligned implementation and deployment parity

- **Command:** from `BigRedGym/`,
  `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest tests/unit_tests/test_go2jump_deployment_parity.py tests/unit_tests/test_go2jump_training_alignment.py -q`.
- **Expectation:** analytic EMA/lifecycle/reset/config contracts, plus numerical
  comparison of all 47 actor inputs against the unchanged deployment observation
  builder, and applied residuals against its EMA equation, over two explicit
  trigger/reset cycles without resetting the physical world.
- **Actual:** **39 passed in 1.00 s**. Raw action assignment does not replace the
  applied-action observation; rearm preserves applied history/phase; both cycles
  agree at the observation/action boundary. Core delegate separately reported
  325 focused alignment/legacy/deployment tests and scoped Ruff passing.
- **Logs:** `/tmp/opencode/go2jump-stage2-20261202/alignment-focused-final.log`;
  delegate's broader focused checks are terminal evidence.
- **Result:** **PASS for offline interface contracts**, not learned policy or
  hardware safety. No SDK/MainController, checkpoint inference or PPO was run.

Two main-owned parity harness mistakes were retained in the earlier logs:
passing the string `mujoco` directly to a constructor that requires a backend
object, then using nonexistent `DeployConfig.scaling` instead of
`DeployConfig.DeployScaling`. The fixture now uses the registry's backend factory
and the actual configuration attribute. Neither correction changed controller
math. Earlier logs: `alignment-focused.log`, `alignment-focused-rerun.log` in the
same evidence directory.

The registered task now chooses the aligned config/runner while retaining named
legacy config classes. The first full regression run reported **265 failed,
1719 passed, 105 deselected** (`unit-first.log`): one already-corrected parity
harness failure, and historical study fixtures that copied the *current* task
manifest into synthetic old saved runs. That accidental substitution selected
the new profile/launch weight 10 where those historical oracles require legacy
50 Hz/launch weight 1. Fix the synthetic manifests explicitly, without weakening
parent-weight/state-corruption assertions or rewriting historical launchers.
This initial full-suite run is **FAIL**, not a successful final gate.

### Verification result — V9 bounded nominal CPU/Warp capability

- **CPU command:** frozen uv/OMP/MKL1,
  `python docs/plans/supplements/go2jump_deployment_contract/scripted_capability.py --device cpu --output-root /tmp/opencode/go2jump-stage2-20261202/capability-cpu-a`.
- **Warp command:** same helper with `--device cuda:0`, output
  `capability-warp-a`, and `--selection-json /tmp/opencode/go2jump-stage2-20261202/capability-cpu-a/selection.json`.
- **Expectation:** complete the predeclared 14 CPU trials, freeze two CPU-ranked
  schedules without hiding failures, then six Warp trials, all through the
  aligned controller. Demonstrate capability or retain the first-done blocker;
  never repair a trial with extra gains, hidden filter history or injected state.
- **Actual:** **20/20 finite traces, 20/20 forbidden-contact terminations,
  zero flight/qualified launch/recovery**. Every trial accepted its software
  trigger despite physical readiness being false. All recorded joint-time
  torque-clipping fractions were zero. No trial reached its extension phase.
  The top-ranked schedules were both 0.90/−1.80 rad (80/160 ms); their identical
  behavior is expected because both stopped before their differing extension.
- **Logs/artifacts:** `capability-{cpu,warp}-a.log`, corresponding directories
  containing source/config hashes, settings, all per-trial JSON/NPZ and frozen
  selection; consolidated `capability-comparison.json`, under
  `/tmp/opencode/go2jump-stage2-20261202/`.
- **Result:** execution/finite-value/denominator checks **PASS**;
  **scripted capability prerequisite NOT MET**. This is a result, not permission
  to retune or start PPO.

Each row below represents two matching nominal repeats. Times are after the
accepted trigger, following the fixed 0.5 s zero-command preparation. The first
requested extension begins at 0.60 s. No script was allowed to continue past
first forbidden contact.

| CPU condition | First done (s) | Final base height (m) | First forbidden bodies |
|---|---:|---:|---|
| Standing, zero residual | 0.415 | 0.2467 | rear calves |
| 0.90/−1.80, either extension duration | 0.335 | 0.2323 | rear calves |
| 1.05/−2.10, either extension duration | 0.290 | 0.2246 | rear calves |
| 1.20/−2.40, either extension duration | 0.265 | 0.2188 | rear calves |

Warp reproduced the standing/shallow-crouch stop times and heights closely;
raw rear-calf contact forces at first done were approximately 115 N standing
and 173 N in shallow crouch, above the existing 5 N forbidden-contact threshold.
Post-trigger peak height was only approximately 0.280 m in these trials. The
nominal pose was already sinking during preparation. This shows that the chosen
zero/symmetric command schedule does not maintain sufficient clearance with
the new controller/stance; it does **not** prove that every learned command or
different posture is incapable of jumping. The old 80/2 unsmoothed script is not
a matched one-variable control and does not certify the new dynamics.

No safety threshold was relaxed and no controller/stance/schedule change was
made after observing these failures. Hardware remains blocked; there is no PPO
budget, and further controller/posture tuning requires user direction. The
remaining work in this edit phase is regression/packaging/source-preservation
verification and documentation, not another adaptive capability sweep.

### Verification result — V8 final portable/native/package gates

**Expectation:** after explicitly freezing synthetic legacy snapshots, preserve
historical reward/checkpoint oracles, pass the complete portable/colocated
suites, execute legacy and aligned native Warp regressions, build/import the
installed package, and prove deployment sources unchanged. No PPO run.

Commands from `BigRedGym/`, using `uv run --frozen` and OMP/MKL threads 1 for
pytest:

| Verification | Actual | Log under `/tmp/opencode/go2jump-stage2-20261202/` |
|---|---|---|
| Historical fixture correction, scoped pytest | 512 passed | `historical-focused.log` |
| `python -m pytest -q` | **1984 passed, 106 deselected** | `unit-final.log` |
| `python -m pytest gym learning -q` | **52 passed, 9 skipped, 1 deselected** | `colocated.log` |
| `python -m pytest tests/unit_tests/test_go2jump_warp.py tests/unit_tests/test_go2jump_aligned_warp.py -q -m warp` | **2 passed**, real CUDA | `warp.log` |
| Ruff format/check, all 17 touched/new Python files | PASS | `ruff-touched.log`, terminal formatting output |
| `uv build --wheel` | PASS | `build.log` |
| `uv pip install --no-deps --target <temporary directory> dist/q2-0.1.0-py3-none-any.whl`, then isolated Python import | PASS, installed origin and aligned config verified | `wheel-install.log`, `wheel-import-rerun.log` |
| `sha256sum --check deployment-source.sha256` | PASS, frozen deployment sources unchanged | `deployment-source-final.log` |
| Whole-repository Ruff JSON | **64 pre-existing errors** only in untouched GPU study directories | `ruff-all.json`, `lint-classification.log` |

The gate shell exits 1 at the final whole-repository Ruff command, **not** at
pytest, build or preservation checks. Do not claim globally clean lint. All
errors were classified as confined to `docs/plans/supplements/gpu_qp/scripts/`
and `gpu_unconstrained/scripts/`; no unrelated cleanup was performed. Optional
skips/deselections are not successes for those backends. Warp execution is a
short controller/reset oracle, not policy quality or hardware evidence.

Historical tests now AST-edit only temporary copied task manifests to select
their explicit legacy classes. Missing-weight corruption still targets the
legacy assignment rather than accidentally breaking an unrelated modern
subclass. Parent/source immutability and exact model/optimizer corruption checks
were not relaxed. No historical production study launcher was modified.

The first installed-wheel audit used nonexistent `runner.alg` on the *config*
object; corrected to actual `runner.algorithm` and reran the isolated audit
without rebuilding or changing source. The failure remains in `wheel-import.log`.
The successful run verified installed package origin, deploy_v1 registration,
legacy profile availability, 2048 × 32 geometry, 100 Hz/decimation 2 and converted
gamma 0.995/lambda 0.975. Dependencies were reused from the locked environment;
this is not an assets/hardware distribution claim.

### Review, consequences and next decision

An independent read-only source review found no concrete dynamics/lifecycle
defect in scaling → once-per-policy EMA → PD, previous-applied observations,
masked resets/warmup phase, decision-boundary triggering, independent actor
clock, preserved event rearm history, reward dt/terminal behavior or converted
horizons. Review is not a substitute for executed tests or hardware safety
verification. The capability helper's 15 non-simulation tests also passed; real
failed trials, not these tests, determine the capability result.

Implementation and offline/native compatibility checks are verified. The
**capability prerequisite remains blocked** by rear-calf contact before extension.
Durable details and reproduction:
[`supplements/go2jump_deployment_contract/REPORT.md`](supplements/go2jump_deployment_contract/REPORT.md).
No controller or forbidden-contact rule was tuned to obtain a nicer result.
All existing deployment code—including Stage 1 custom mapping—is unchanged.
No PPO training, hardware operation, checkpoint export, staging, commit or
archive has occurred.

The generic GUI remains a legacy readiness/world-reset client, not a newly
verified manual-rearm client. Repeated cycles were tested through the task API
against the unchanged custom implementation; no GUI or old-checkpoint
compatibility is implied. Before training, decide how to address the nominal
standing/crouch-clearance blocker under the target controller. Changing posture,
script timing, gains, smoothing or safety rules needs user direction.

A final result-document patch failed atomically on a wrapped-text anchor and
was reapplied correctly; it changed no implementation or verification result.

### Final workspace audit — 2026-12-02

`git diff --check`, frozen deployment-source SHA verification and the session
file-size/scope guard passed: 24 modified/new files, each at most 100000 bytes;
the plan was 58481 bytes before this short entry. CORL remains aligned at
`02c9aa6ffbbf75229b9272d677b23684efd39da3`. All 20 capability failures remain
represented, finite and unretouched; no false flight or successful recovery is
reported. Logs: `final-audit.log` and `deployment-source-audit.log` under the
Stage 2 evidence directory. No source changes followed the successful final
unit/colocated/Warp/build gates; only documentation was maintained. Existing
deployment code, pre-session work and the separate `.opencode` dirt are
preserved. No staging, commit, archive, PPO training or hardware operation.

## Exec — 2026-12-02 — phase edit (V10 — simulation gain exception)

The user explicitly requested a documented caution permitting simulation and
physical proportional gains to differ, and restoring simulation to **80/2 for
now**. This is an explicit new edit request after Discussion. The known dirty
session on `bh574/final/dev/jump` and aligned CORL submodule are preserved; no
unrelated baseline change was found. Existing deployment code is untouched.

Change only current `Go2JumpAlignedCfg.control.stiffness` from 30 to 80; damping
stays 2. Keep 100 Hz control, 200 Hz physics, 95 ms EMA, observation/software
interface, reward settings and rollout/discount geometry unchanged. Physical
`DeployConfig` and its custom guard remain 30/2. Regression assertions explicitly
check both sides of this allowed mismatch, not pretend they are equal.

The caution is in `docs/notes/go2jump/deployment-contract.md`: equal numerical
gains do not guarantee equal joint response/time constants between simulation
and hardware; distinct inertia, friction, compliance, actuator loops and delays
can matter. This allows separately calibrated settings, not arbitrary hardware
gain promotion, a guaranteed response match or safe deployment. The explicit
EMA time constant is not the same as a joint's closed-loop response time.

Update the capability helper's current nominal-gain guard and its config test
to 80/2, without running a new sweep. Preserve the completed 30/2 report/raw
artifacts and label that experiment historical so its failures are not falsely
reported as 80/2 measurements. A future probe must record its actual settings.
No PPO training, hardware, new capability sweep, commit or archive is authorized
by this edit. Run regressions/native-Warp checks/build and source-preservation
verification; retain the historical Stage 2 results above unchanged.

### Verification result — V10

- **Commands:** from `BigRedGym/`, frozen uv/scoped Ruff on the four touched
  Python files; `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest -q`;
  the same pytest invocation for `test_go2jump_warp.py` and
  `test_go2jump_aligned_warp.py` with `-q -m warp`; `uv build --wheel`;
  frozen deployment-source SHA check; `git diff --check`.
- **Expectation:** simulation uses 80/2 while deployment remains 30/2; EMA,
  timing, observations, trigger/rearm and legacy contracts remain unchanged;
  no unrequested deployment edit or capability/training run.
- **Actual:** **1984 passed, 106 deselected** (53.54 s); **2 native Warp tests
  passed** (5.12 s). Scoped formatting/lint, wheel build, deployment-source
  preservation and whitespace checks **PASS**. No full capability sweep or PPO
  run. Earlier whole-repository lint's 64 unrelated baseline errors are not
  claimed fixed by this scoped change.
- **Logs:** `/tmp/opencode/go2jump-stage2-20261202/gain80-{ruff,unit,warp,build,deployment-source}.log`.
- **Result:** **PASS for this requested configuration exception**, not proof of
  80/2 scripted capability, hardware equivalence, safe landing or trainability.

The caution/current values and historical 30/2 report labeling are maintained;
deployment guards were not weakened. No staging, commit or archive.

## Exec — 2026-12-02 — phase discussion (V11 — bounded 80/2 check)

User approved repeating the original bounded capability check after the
simulation-only gain change. No product implementation changes or PPO were
authorized. The fixed CPU grid comprised standing plus six existing crouch
schedules, two nominal repeats each; Warp validated standing and the frozen
top two CPU schedules, two repeats each.

### Verification result — V11

- **Command:** frozen-uv `scripted_capability.py --device cpu` followed by
  `--device cuda:0 --selection-json <CPU>/selection.json`, with output directories
  `capability-gain80-{cpu,warp}-a` under
  `/tmp/opencode/go2jump-stage2-20261202/`.
- **Expectation:** distinguish nominal stance collapse from takeoff capability
  with simulation 80/2, 100 Hz control, 200 Hz physics and unchanged 95 ms EMA;
  retain failures and stop at first done. No learned policy or hardware use.
- **Actual:** all **14 CPU and 6 Warp trials** completed. Standing held near
  0.319 m through the bounded event. The strongest schedule reached **0.4492 m**
  and failed on rear-calf landing contact; its release speed was **1.612 m/s**,
  versus **2.068 m/s** ballistically required for 0.55 m. The second frozen
  schedule reached **0.4033 m** and physically settled, but did not qualify task
  recovery. No qualifying 0.55 m launch in these 20 trials. CPU/Warp outcomes
  agreed; this is correlated nominal evidence, not robustness or learnability.
- **Output failure and recovery:** CPU serialization stopped on a NumPy scalar
  boolean after six published results and a seventh saved NPZ. Preserve those
  artifacts; reconstruct that seventh summary from its unchanged trace, use a
  temporary scalar-aware JSON serializer, and execute only the seven unrun CPU
  trials plus six Warp trials. No completed physics trial was repeated and no
  product serializer/controller was edited. All summaries matched trace
  recomputation; product hashes/status and historical evidence were preserved.
- **Evidence:** `REPORT-gain80.md`, `comparison-gain80.json`,
  `resume-provenance.json`, per-trial JSON/settings/NPZ, and original failed-run
  logs under the same temporary evidence root.
- **Result:** bounded diagnostic **PASS**; the observed standing collapse is
  resolved at 80/2, but the tested scripts did **not** establish 0.55–0.65 m
  capability with EMA. Output serialization needs a separately authorized
  product fix/regression; it was not a simulator crash.

## Exec — 2026-12-02 — phase edit (V12 — stronger scripted timing)

User approved a stronger scripted simulation check, explicitly narrowing the
capability criterion to **airborne body-origin world height at least 0.65 m**.
Safe landing is not required to pass that height criterion, but failures remain
reported and safety termination is not bypassed. No PPO, hardware, deployment
changes, gain increase, filter bypass, injected upward state, commit or archive.

Predeclare a finite timing grid before simulation: standing plus nine schedules
using thigh/calf crouch **1.20/-2.40 rad**, 0.40 s crouch ramp, crouch holds
**0.20/0.40/0.60 s**, crossed with extension holds **0.08/0.20/0.40 s**.
Extension ramp remains **0.08 s** to thigh/calf **0.50/-1.00 rad**, hips zero;
return ramp 0.20 s. Keep 0.50 s initial standing preparation and 3 s event
horizon. Two correlated seed-17 nominal repeats per condition yield **20 CPU
trials**. Freeze the top two CPU schedules by observed mean peak height, with
failures included, then run those and standing twice on Warp (**6 trials**).
There is no adaptive expansion if none reach 0.65 m.

Use the actual scaled-command/95 ms EMA/80-2 PD/200 Hz physics path, existing
motor-effort limits and 90% joint-target bands. Set the software goal to 0.65 m;
measure flight/height independently of reward qualification. Only temporary
wrappers/artifacts under `/tmp/opencode/go2jump-stronger-20261202/` may change;
the existing helper/product controller remain unmodified. Explicitly record the
temporary scalar-serialization correction and timing-only changes in provenance.
First done stops physics; never reset or continue after a safety failure.

Baseline inspection found the same ongoing Stage 1/Stage 2 session files on
`bh574/final/dev/jump`; CORL remains aligned at
`02c9aa6ffbbf75229b9272d677b23684efd39da3`. Preserve all unrelated work and
existing deployment sources. Results and physical-height interpretation follow
after the fixed CPU grid and frozen Warp validation complete.

### Verification result — V12 initial observer setup

- **Expectation:** record passive clearance/contact evidence while executing the
  predeclared grid through the unchanged real controller.
- **Actual:** the temporary observer referenced nonexistent task attribute
  `rigid_body_states`. It stopped on the first standing preparation after one
  5 ms physics step: **0/20 CPU trials completed, no accepted triggers, 0/6
  Warp trials executed**. This is an instrumentation failure, not a failed
  physical height test. Partial trace/declaration/provenance were preserved at
  `/tmp/opencode/go2jump-stronger-20261202/`.
- **Correction:** use the documented live task `_rigid_body_pos` / backend
  rigid-body-state view and validate dimensions before the diagnostic steps.
  Correct only temporary observation/output code; never controller, targets,
  filters, limits or timing-grid selection. Foot-body origins alone must not
  be described as geometric foot-surface clearance. Preserve the failed run
  and use a new output root
  `/tmp/opencode/go2jump-stronger-20261202-rerun/` for the identical fixed grid.
- **Result:** initial observer **FAIL**; height capability **NOT EVALUATED**.
  The corrected run remains within the approved completed-trial budget and is
  pending. No product implementation changes or PPO/hardware operation.

### Verification result — V12 corrected bounded timing grid

- **Command and evidence:** temporary frozen wrapper and reproduction commands
  in `/tmp/opencode/go2jump-stronger-20261202-rerun/REPORT.md`; adjacent
  comparison/provenance, per-trial settings, JSON and 200 Hz NPZ traces.
- **Expectation:** complete exactly the declared 20 CPU trials, freeze two
  schedules using all failures, then standing plus those schedules twice on
  Warp (6 trials). A pass requires actual airborne body-origin height at least
  0.65 m, not simply a launch reward or supported leg extension. Safe landing
  is not required for the height criterion; safety termination remains intact.
- **Actual:** **20/20 CPU and 6/6 Warp trials completed**, with **0/26 reaching
  0.65 m**. Standing remained supported through the 3 s event, peak 0.321301 m.
  The frozen deep-crouch schedules with 0.60 s crouch hold and extension holds
  0.40 / 0.20 s peaked at **0.454302 / 0.454220 m** on both backends; both
  repeats of each failed on calf contact at 1.845 / 1.615 s. The best release
  was **1.6385 m/s at 0.33093 m**, versus **2.5020 m/s** ballistically required
  for 0.65 m. All four foot normal forces and nonfoot forces were zero at the
  best airborne peak; recorded ascent/descent supports physical flight.
  Recorded foot positions are body origins, not a geometric surface-clearance
  oracle. Matched CPU/Warp peak differences were about 3e-8 m and outcome/stop
  flags agreed.
- **Limits/failures:** 14/20 CPU and 4/6 Warp physical failures are retained.
  All commanded/applied joint targets and measured positions remained in the
  recorded 90% bands. Best-case torque clipping was zero; grid maximum was
  0.6356% of joint-time samples. Normalized commands reached 3.0, so neither
  bounded-actor discoverability nor hardware capability is established.
- **Preservation:** product source/Git state, all 575 historical artifacts and
  the original failed observer's interrupted 5 ms preparation were preserved.
  Only temporary instrumentation/timing/output artifacts and main-session
  documentation changed. No PPO, hardware, deployed-gain/filter change, safety
  relaxation, adaptive grid expansion, staging, commit or archive.
- **Result:** experiment execution **PASS**, requested height demonstration
  **NOT MET**. This finite nominal seed-17 grid does not establish that 0.65 m
  is physically impossible with EMA. Longer preparation/extension holds alone
  produced only a small peak-height increase over the earlier 0.4492 m result;
  do not identify a unique limiting mechanism from this outcome. Further
  experiments require user direction and a new bounded scope.

Final documentation audit: `git diff --check` and per-file 100000-byte checks
passed; frozen deployment-source manifest remains unchanged (log
`/tmp/opencode/go2jump-stage2-20261202/stronger-deployment-source-check.log`).
No product Python code changed for V11–V12, so the earlier gain-exception test
gate remains applicable; this diagnostic is additional simulation evidence,
not a new PPO/hardware or implementation verification claim.

## Exec — 2026-12-02 — phase edit (V13 — larger scripted movement)

After V12 failed to demonstrate 0.65 m, user requested larger movement/extension
and explicitly selected **Approve Edit** for a new bounded test. No gain/filter
change, PPO training, hardware, existing deployment edit, commit or archive.
The criterion remains actual airborne body-origin height **at least 0.65 m**;
safe landing is not required, but every failure and first-done termination must
be retained. No further adaptive search is authorized.

The fixed CPU grid has standing plus four combinations: crouch thigh/calf
**1.20/-2.40 or 1.30/-2.60 rad**, crossed with extended thigh/calf
**0.50/-1.00 or 0.47/-0.94 rad**, hips zero. Two correlated seed-17 nominal
repeats give **10 CPU trials**. Freeze the top two CPU schedules by mean
post-trigger peak height, failures included/ties in grid order; standing plus
those schedules twice gives **6 Warp trials**, maximum **16 total**.

Keep V12's best timing unchanged: 0.50 s standing preparation, 0.40 s crouch
ramp, 0.60 s crouch hold, 0.08 s extension ramp, 0.40 s extension hold, 0.20 s
return and 3 s post-trigger horizon; command goal 0.65 m. Keep simulation 80/2,
100 Hz control/200 Hz physics, 95 ms EMA, existing effort limits and 90% joint
target bands. Larger posture excursion is about 19%; it is not a claim of a
19% impulse or height increase. Explicit URDF inspection found the FL calf
90% interval [-2.628453, -0.932007] rad; all twelve joint bands must be validated
before running. Do not command beyond the band, clamp targets silently, preload
the filter or inject upward state.

Use only frozen temporary wrappers/artifacts under
`/tmp/opencode/go2jump-larger-movement-20261202/`, building on V12's corrected
passive observer/serializer. Product implementation and all historical traces
remain unchanged; main-session plan/journal maintenance is separate. Record
release velocity/height versus ballistic requirement, airborne peak/contact
forces, raw/applied joint trajectories, clipping, task qualification and safety
failure. Normalized actions can exceed one; none of these scripted results
would establish bounded-actor learnability or hardware safety.

Verification/results follow the declared CPU grid and frozen Warp validation;
no new full implementation gate is claimed for temporary experiment-only work.

### Verification result — V13

- **Command/evidence:** frozen temporary commands, declaration, wrapper hashes,
  per-trial settings/JSON and 200 Hz NPZ in
  `/tmp/opencode/go2jump-larger-movement-20261202/REPORT.md` and adjacent
  artifacts. The temporary loader first failed before declaration or physics
  because the original helper's relative `__file__` depth did not apply under
  `/tmp`; only that loader's repository-path assumption was corrected. Both
  logs are preserved and no completed trial was rerun.
- **Expectation:** the declared 10 CPU + 6 frozen Warp trials, unchanged
  controller/EMA/effort limits, all twelve command bands checked upfront, and
  measured airborne body height at least 0.65 m. Safe landing is not a height
  prerequisite; first-done safety termination and all failures remain intact.
- **Actual:** **16/16 trials completed; 0/16 reached 0.65 m**. Matched CPU
  peaks for crouch/extension combinations were 0.454302 m (1.20/0.50),
  0.469697 m (1.20/0.47), 0.501411 m (1.30/0.50), and **0.518722 m
  (1.30/0.47)**, with calves paired as declared above. Both repeats matched.
  Warp reproduced the two deeper-crouch schedules to about 1.2e-7 m or better.
  The best airborne sample had all four foot normals and all nonfoot forces
  zero, with recorded ascent/descent. Standing held near 0.319 m through 3 s.
- **Impulse:** best observed peak upward velocity was **2.2923 m/s**; the
  last-supported release sample was **2.10525 m/s at 0.315442 m**, versus
  **2.56204 m/s** ballistically required for 0.65 m. Peak velocity during push
  must not be substituted for velocity at detachment. The measured 0.518722 m
  height is about 64.4 mm above V12's 0.454302 m reference, not a demonstration
  of the requested height or a global capability ceiling.
- **Failures/limits:** all 12 jumping trials ended on forbidden calf contacts;
  four standing trials reached their bounded deadlines. Commanded and applied
  targets stayed in the recorded 90% joint bands, but **actual joint positions
  exceeded those conservative bands in 8/16 trials**, with maximum excess
  about 0.0826 rad; these observations were retained, not clamped/discarded.
  Best-case clipping was 0.4644% of joint-time samples; grid maximum 0.77973%.
  Maximum normalized action was 3.6667. None establishes bounded-actor
  discoverability, safe landing or hardware capability.
- **Preservation:** product source/config/resources/deployment files and HEAD,
  earlier experiment artifacts and current failure evidence remain unchanged;
  only main-session plan/journal documentation and temporary artifacts changed.
  `preservation.json` records the permitted concurrent Markdown changes.
- **Result:** bounded execution **PASS**; 0.65 m demonstration **NOT MET**.
  Greater excursion increased physical takeoff/height, but this fixed grid
  does not establish impossibility with EMA or identify a unique bottleneck.
  No adaptive extension, PPO, hardware, deployment changes, commit or archive.
