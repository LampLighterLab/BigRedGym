Goal: A jump controller conditioned on time since an event trigger and goal height.
Status: Discussion — V29 playback verified; commit approved — 2026-12-02
Open questions: Robust landing/height tracking; no archive.

Latest actual Exec: [V28 onward](supplements/jump_controller/EXEC_CONTINUED_4.md).

This is the authoritative execution copy. Earlier planning blockers below are superseded by the approved parameter sheet in this execution log.

## Exec — 2026-11-28 — phase edit (V1, V2, V3)

User approved proceeding on the recorded git baseline: BigRedGym clean with four unpushed commits and aligned CORL submodule; .opencode with fourteen dirty entries and three unpushed commits. Preserve all pre-existing work; no commits authorized.

Approved starting settings: flat-ground in-place jump, base-origin height 0.45–0.65 m; nominal standing reset and near-zero velocity, no pushes. Initial support settling 0.3 s then training wait uniformly 0–1 s; pre-trigger time -1 s. One event per episode, active retriggers rejected. Interactive height step 0.02 m, next-event goal only. Flight: feet below 5 N for 10 ms, ascent above 0.1 m/s. Landing: all four feet above 5 N, tilt below 10 degrees, linear speed below 0.15 m/s, angular speed below 0.5 rad/s for 0.2 s; continue 0.5 s recovery, physical failure overrides success. Readiness deadline 2 s; triggered-event deadline 3 s. Deadline/no-takeoff adds no extra reward. Control 50 Hz, simulation 200 Hz. Interactive trials reset/rearm and await explicit trigger.

Approved reward coefficients: height 5 with 0.10 m scale; landing 5 once; tilt cost 0.1 with 20-degree scale; drift 0.2 with 0.20 m scale; post-motion 0.1 with 0.5 m/s and 2 rad/s scales; torque 0.01 normalized by effort limits; action change 0.01 per normalized policy-action unit; unsafe joint cost 1 using 90%-range safe bounds, forbidden non-foot contact cost 5 above 5 N. Severe forbidden contact terminates. Continuous costs are time-integrated; achievements are one-shot. These are initial experimental settings, not validated performance claims.

### Verification result — V1 — saved-config regression (initial)

- Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest tests/unit_tests/test_original_cfg.py -q`
- Expectation: existing saved-config selection/loading remains intact.
- Actual: 6 passed. This does not yet exercise jump-specific saved configurations.
- Log: `/tmp/opencode/jump-exec-20261128/original-config.log`.
- Result: PASS for this narrow regression, not the complete V1 gate.

### Verification result — V1 — explicit config migration

- Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest tests/unit_tests/test_original_cfg.py -q`
- Expectation: saved-config regressions pass and a config lacking the new initial-counter field fails with migration instructions before constructing a simulator.
- Actual: 7 passed, including the new migration regression.
- Log: `/tmp/opencode/jump-exec-20261128/config-migration.log`.
- Result: PASS for this narrow check.

### Verification result — V1 — initial integrated contracts

- Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest tests/unit_tests/test_go2jump.py tests/unit_tests/test_go2jump_playback.py tests/unit_tests/test_task_registry.py tests/unit_tests/test_original_cfg.py -q`
- Expectation: task dimensions, trigger/reset contracts, queued playback controls, registry, and config regressions pass.
- Actual: 59 passed in 1.20 s. The candidate jump config uses PD gains 80/2 rather than inherited 20/0.5; this departure requires user approval before adopting the result as the approved baseline.
- Log: `/tmp/opencode/jump-exec-20261128/focused-initial.log`.
- Result: PASS for candidate implementation; gain change pending approval.

### Verification result — V1 — standing-support discriminator

- Command: CPU zero-action two-environment probe, seed 17, randomization disabled, comparing stiffness/damping 20/0.5 and 80/2; executed with `uv run --frozen python` from stdin.
- Expectation: nominal support becomes ready without forbidden contact.
- Actual: 20/0.5 terminates at 0.48 s, base height 0.243 m, neither environment ready; 80/2 becomes ready at 0.34 s, height 0.319 m, neither terminated.
- Log: `/tmp/opencode/jump-exec-20261128/support-gains.log` (printed parameters/outcomes).
- Result: FAIL for inherited gains; PASS for candidate gains on nominal support only. This does not establish jump quality or justify unapproved tuning. Pause adoption of this change and ask the user.

User subsequently approved adopting stiffness/damping **80/2**. This is the explicit approved departure from inherited trot gains; actuator action type, routing, and scaling remain unchanged.

Event review corrections: foot support uses world-normal force rather than force magnitude, landing eligibility requires flight but not a detected apex, the three-second deadline includes recovery, and the existing seven-second training episode bound prevents indefinitely postponing automatic triggering after lost readiness. Interactive waiting remains unbounded once readiness was achieved.

### Verification result — V1 — synthetic event trajectories

- Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest tests/unit_tests/test_go2jump_events.py tests/unit_tests/test_go2jump.py tests/unit_tests/test_go2jump_playback.py tests/unit_tests/test_original_cfg.py -q`
- Expectation: first-flight-only pulses, sustained landing, rebound exclusion, continuous cost scales, contact normals, deadline and terminal precedence pass.
- Actual: 51 passed in 1.00 s.
- Log: `/tmp/opencode/jump-exec-20261128/events-focused.log`.
- Result: PASS for synthetic/CPU contracts, not learned quality.

### Verification result — V2 — initial CPU PPO smoke and reset defect

- Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python /tmp/opencode/jump-exec-20261128/cpu_smoke.py` (initial run label `jump-cpu-smoke-20261128-a`).
- Expectation: two updates, finite episodic metrics, checkpoint and identical reload actions. Geometry: eight CPU envs, rollout 2048 (256 steps/env), minibatch 256, two gradient steps/update, seed 17.
- Actual: checkpoint/reload matched, but episode metrics stayed NaN. Inspection found `_reset_idx` cleared done flags before `OnPolicyRunner` stored transitions/logged completed episodes, incorrectly erasing boundaries. This was not merely a lack of completed episodes.
- Log: `/tmp/opencode/jump-exec-20261128/cpu-smoke.log`.
- Result: FAIL for episode-boundary correctness; checkpoint wiring alone passed. Fix: preserve done flags through reset until inherited next-step buffer clearing; add a regression.

### Verification result — V1/V2 — reset fix and CPU rerun

- Commands: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest tests/unit_tests/test_go2jump_events.py tests/unit_tests/test_go2jump.py tests/unit_tests/test_go2jump_playback.py -q`; then the CPU smoke helper above with unique label `jump-cpu-smoke-20261128-b`.
- Expectation: exact safe-interval normalization, done flags survive reset for runner consumption, finite completed-episode metrics, two PPO updates and matching reload actions.
- Actual: 46 tests passed; both PPO updates completed with finite loss and episodic metrics. Average episode durations 1.28/1.50 s; height and landing achievements zero, as expected for this tiny wiring run. Reload actions match with shape (8,12).
- Checkpoint: `logs/go2jump/Nov28_19-50-33_jump-cpu-smoke-20261128-b/model_2.pt` (ignored local artifact).
- Logs: `/tmp/opencode/jump-exec-20261128/events-reset.log`, `cpu-smoke-b.log`; helper `cpu_smoke.py` in the same directory records smoke-only config overrides. Initial failed run retained.
- Result: PASS for wiring and boundary fix. No learning-quality claim.

### Verification result — V1 — portable gates and lint

- Commands (all via `uv run --frozen`, CPU threads limited to one): `python -m pytest -q`; `python -m pytest gym -q`; `python -m pytest learning -q`; `ruff format <touched Python files>`; `ruff check .`; and `ruff check <touched Python files>`.
- Expectation: full regressions and touched-file style pass; identify baseline lint separately.
- Actual: unit 391 passed / 105 deselected; gym 28 passed; learning 24 passed / 9 skipped / 1 deselected. Touched-file Ruff passes. Whole-repository Ruff reports 64 existing violations confined to untouched `docs/plans/supplements/gpu_qp/scripts/` and `gpu_unconstrained/scripts/`; git diff confirms neither directory changed this session.
- Logs: `/tmp/opencode/jump-exec-20261128/{unit,gym,learning,ruff,ruff-touched}.log`.
- Result: tests and touched lint PASS; global lint FAIL on out-of-scope baseline findings. No unrelated cleanup authorized or performed.

### Verification result — V2 — real Warp task smoke

- Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`.
- Expectation: actual CUDA worlds support nominal stance, accept triggers, remain finite, and report a no-takeoff deadline under zero residual actions.
- Actual: 1 passed in 5.30 s, not skipped. This is task wiring and event behavior, not policy quality or strict CPU/Warp trajectory parity.
- Log: `/tmp/opencode/jump-exec-20261128/warp.log`.
- Result: PASS for focused Warp smoke.

### Verification result — V1 — wheel and isolated task import

- Commands: `uv build --wheel`; `uv pip install --target /tmp/opencode/jump-exec-20261128/wheel-installed --no-deps dist/q2-0.1.0-py3-none-any.whl`; `.venv/bin/python -I` with the isolated target prepended, asserting imported task path and registry identity.
- Expectation: new task/config/interface are packaged and import without sourcing them from the editable tree.
- Actual: wheel built; registry resolves `go2jump` from the isolated wheel installation; keyboard adapter imports. Dependency environment is reused, but source modules are verified to come from the wheel target. No asset-installation/full simulator-in-wheel claim.
- Logs: `/tmp/opencode/jump-exec-20261128/{build,wheel-install,wheel-import}.log`.
- Result: PASS for packaging and isolated import.

### Verification result — V3 — native GUI key probe, teardown failure

- Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python /tmp/opencode/jump-exec-20261128/gui_probe.py`.
- Expectation: real X11 key events reach the MuJoCo viewer, change pending heights, trigger/reject/rearm correctly, and close with exit status zero.
- Actual: F8/F9/F10, latched goals, rejected active retriggers, deadline/reset, second trial, and viewer-close assertions passed, but the process exited 139 afterward. Treat this as failure, not a GUI pass. The probe loaded the smoke checkpoint and checked finite inference, but used zero residual actions to isolate keyboard/lifecycle behavior from the untrained actor.
- Cause: installed MuJoCo's public handle close requests exit without joining its daemon render thread; native rendering cleanup can race Python/GLFW atexit teardown.
- Fix under test: jump playback captures viewer threads created during environment construction and explicitly joins them with a bounded timeout before interpreter teardown. No physics backend change. Added mock ordering/stuck-thread regressions.
- Log/helper: `/tmp/opencode/jump-exec-20261128/gui-hidden-panels.log`, `gui_probe.py` (subsequently updated for teardown).
- Result: FAIL on clean exit; native key delivery and repeated-event wiring passed in isolation.

### Verification result — V1 — teardown regressions

- Command: `uv run --frozen python -m pytest tests/unit_tests/test_go2jump_playback.py -q`.
- Expectation: viewer close precedes joining only owned startup threads, then backend close; stuck cleanup fails explicitly.
- Actual: 20 passed in 0.03 s.
- Log: tool output in execution session (no separate file for this narrow run).
- Result: PASS for mocked teardown ordering, not yet native exit behavior.

### Verification result — V3 — asynchronous GUI probe correction

- Command: GUI probe rerun with explicit viewer-thread joining (log `gui-hidden-panels-b.log`).
- Expectation: native keys and clean process exit.
- Actual: exit status 1 from a pending-height assertion after rapid injected key events; no native crash. The probe assumed a fixed five physics frames implied asynchronous X11 callback delivery and assigned every injected event timestamp zero. Updated the probe to use distinct monotonic timestamps and bounded callback-delivery acknowledgement instead of fixed frame assumptions. No product binding change was made for this probe failure.
- Log: `/tmp/opencode/jump-exec-20261128/gui-hidden-panels-b.log`.
- Result: FAIL/inconclusive for that probe; clean non-crashing exception teardown observed. Corrected rerun pending.

### Verification result — V1 — final portable rerun after teardown fix

- Commands: touched-file `ruff format` / `ruff check`; `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest -q`; `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest gym learning -q`.
- Expectation: teardown changes preserve task and generic playback behavior.
- Actual: touched-file Ruff passes; 393 unit tests passed / 105 deselected; combined colocated suites 52 passed / 9 skipped / 1 deselected.
- Logs: `/tmp/opencode/jump-exec-20261128/{ruff-touched-final,unit-final,colocated-final}.log`.
- Result: PASS for portable gates. Global lint baseline violations remain unchanged.

### Verification result — V3 — corrected native GUI probe

- Commands: corrected GUI helper, once with default hidden panels and once with `--viewer_ui`; both via `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python /tmp/opencode/jump-exec-20261128/gui_probe.py`.
- Expectation: native key delivery acknowledged asynchronously, both height directions, active-goal immutability, rejected active retriggers, deadline/reset/rearm and second trigger, unchanged rendering flags/camera mode, and clean process exit.
- Actual: both probes passed and exited zero after joining owned viewer threads. F8 decreases, F9 increases, F10 triggers. The audit covers MuJoCo 3.11.0 native shortcut definitions; real X11 events were addressed only to the owned viewer window. Key-release metadata is still not available to the task adapter.
- Logs: `/tmp/opencode/jump-exec-20261128/gui-hidden-panels-c.log`, `gui-visible-panels.log`.
- Result: PASS for actual native GUI wiring/teardown, not trained jumping. The smoke checkpoint loaded and returned finite inference, but zero residual support isolated keyboard behavior from policy quality.

### Verification result — V3 — actual checkpoint headless playback CLI

- Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen scripts/play.py --task go2jump --device cpu --num_envs 1 --headless --no-keyboard --load_run Nov28_19-50-33_jump-cpu-smoke-20261128-b --checkpoint 2 --seed 17`.
- Expectation: public play entry point loads the jump checkpoint, runs deterministic actor inference, and exits cleanly without requiring GUI callbacks or inventing triggers.
- Actual: completed with exit zero.
- Log: `/tmp/opencode/jump-exec-20261128/play-headless.log`.
- Result: PASS for public CLI wiring, no successful-jump claim.

### Verification result — V1 — source-review timing regressions

- Read-only review found automatic triggers charged the preceding physics interval, and recovery completion could be overwritten by a later deadline substep before the control-step boundary.
- Fixes: accept automatic triggers after accounting for the current sample, begin wait timing after readiness is established, and latch recovery completion at physics resolution while preserving physical-failure priority. Added explicit regressions. Height-limit input feedback is now explicit.
- Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest tests/unit_tests/test_go2jump_events.py tests/unit_tests/test_go2jump.py tests/unit_tests/test_go2jump_playback.py -q`.
- Actual: 50 passed in 1.11 s.
- Log: `/tmp/opencode/jump-exec-20261128/review-timing-tests.log`.
- Result: PASS.

### Approved initial learning experiment — V2

User approved **100 GPU iterations**, 4096 Warp environments, seed 17, inherited PPO geometry (rollout 65536 = 16 control steps/env = 0.32 s; minibatch 32768; max gradient steps 24), followed by deterministic evaluation at heights 0.45, 0.55, 0.65 m. This is an exploratory baseline, not a predeclared learning-quality acceptance test. Keep all approved rewards unchanged and inspect no-takeoff/height/landing failures before proposing deferred shaping. No numeric reliability threshold or longer study is authorized by this approval.

### Verification result — V2 — event-level evaluator smoke

- Added approved study helper `docs/plans/supplements/jump_controller/evaluate_checkpoint.py`: deterministic nominal CPU/Warp evaluation, matched initial task RNG draws across requested heights, first-final-event snapshots before reset, all-replica denominators, per-term/family returns, and explicit null height errors without a valid apex. No acceptance threshold or reward change is introduced.
- Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python docs/plans/supplements/jump_controller/evaluate_checkpoint.py --load_run Nov28_19-50-33_jump-cpu-smoke-20261128-b --checkpoint 2 --device cpu --seed 17 --replicas 4 --output /tmp/opencode/jump-exec-20261128/eval-smoke-matched.json`.
- Expectation: finite strict JSON with correct failure denominators, not successful jumping from a two-update checkpoint.
- Actual: all four replicas accepted triggers at each of 0.45/0.55/0.65 m, then reached deadlines without confirmed flight/apex/landing/success; no physical failures or unfinished horizons. Apex errors remain null, not fictitious zeros. Touched helper Ruff passes.
- Logs/artifact: `/tmp/opencode/jump-exec-20261128/eval-smoke-matched.log`, `eval-smoke-matched.json`; earlier evaluator smoke `eval-smoke.json` retained.
- Result: PASS for measurement wiring; the checkpoint does not jump.

### Verification result — V2 — initial 100-iteration GPU experiment

- Preflight command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`; actual 1 passed in 4.81 s.
- Training command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen scripts/train.py --task go2jump --backend mujoco --device cuda:0 --num_envs 4096 --max_iterations 100 --save_interval 100 --headless --disable_wandb --seed 17 --run_name jump-gpu100-baseline-20261128-a`.
- Expectation: complete the approved finite exploratory budget, save a loadable checkpoint, and measure whether the selected rewards elicit jumping. No reliability threshold was predeclared.
- Actual: 100 updates and 100 finite vitals records, approximately 71.6k–78.9k collected control transitions/s. No constraint-capacity warnings or NaNs; only the expected disabled-W&B warning. Height and landing reward rates were exactly zero throughout all 100 iterations. Mean reward rate improved from -21.3333 to -0.01318, while completed-episode duration approached 2.02 s. Logger values are episode-normalized rates, not raw returns.
- Artifact: `logs/go2jump/Nov28_19-59-45_jump-gpu100-baseline-20261128-a/model_100.pt`, SHA-256 `50346250061fb1eae8fd391ce7af6851d24e4b2c5f45a5b3b9a3fbfede49043a`.
- Logs: `/tmp/opencode/jump-exec-20261128/{warp-final,gpu100-training}.log` and run `vitals.jsonl` (ignored).
- Result: PASS for execution/checkpoint integrity; FAIL to demonstrate the jump-controller behavioral goal. No additional training or deferred reward was introduced automatically.

### Verification result — V2 — initial trained-checkpoint evaluation

- Commands: study helper with the actual run/checkpoint above, `--device cuda:0` and separately `--device cpu`, `--seed 17 --replicas 16`, three default heights 0.45/0.55/0.65 m. These initial measurements used current task configs with nominal randomization disabled; saved-config final reruns are recorded separately.
- Expectation: count readiness, flight, scored apex, and recovered landing without dropping failed trials or inventing height errors.
- Actual: zero scored apices and zero recovered landings in 48 nominal trials/backend. Warp accepted 5/5/6 triggers and confirmed 2/0/5 flights by height; CPU accepted 10/9/9 and confirmed 2/2/2 flights. Every trial ended on a deadline, with no physical failures or unfinished horizons. No eligible height error exists. Brief contact loss alone is not a commanded jump.
- Logs/artifacts: `/tmp/opencode/jump-exec-20261128/gpu100-eval-{warp,cpu}.{log,json}`.
- Result: FAIL for learned jump performance, PASS for event-measurement wiring. Hypotheses include readiness gating and sparse exploration, not established causes. Summarized in [initial study report](supplements/jump_controller/REPORT.md).

### Additional peak-state correctness fix

Before final packaging/evaluation, corrected peak bookkeeping to start at the first airborne sample instead of retaining a potentially higher trigger stance, then freeze at the scored first apex. Added a regression for a low flight and subsequent body oscillation. The original 100-iteration run predates this bookkeeping correction; it observed no apex or landing reward at all. Final evaluation uses the corrected task and saved training configs, not a claim of retraining on that correction.

### Verification result — V1/V2 — final source and saved-config rerun

- Commands: touched-file Ruff (including study helper); `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest -q`; `... python -m pytest gym learning -q`; `... python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`; `uv build --wheel`; isolated target wheel install/import as in the earlier packaging check.
- Expectation: final timing/peak fixes pass full gates and package correctly.
- Actual: **396 unit tests passed / 105 deselected; 52 colocated passed / 9 skipped / 1 deselected; 1 real Warp smoke passed**. Touched Ruff passes, wheel builds, and registry/interface import from the isolated final wheel target. Global baseline lint violations remain out of scope.
- Logs: `/tmp/opencode/jump-exec-20261128/{ruff-release,unit-release,colocated-release,warp-release,build-release,wheel-release,wheel-release-import}.log`.
- Result: PASS for final implementation gates, not learned quality.

- Evaluation commands: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python docs/plans/supplements/jump_controller/evaluate_checkpoint.py --load_run Nov28_19-59-45_jump-gpu100-baseline-20261128-a --checkpoint 100 --original_cfg --device <cuda:0|cpu> --seed 17 --replicas 16 --output /tmp/opencode/jump-exec-20261128/gpu100-final-<warp|cpu>.json`.
- Expectation: reload actual saved training configs, measure corrected runtime with explicit source hash and diagnose readiness failures without dropping cases.
- Actual: same counts as initial evaluation, zero recovered landings/scored apices in all 96 trials, all deadline outcomes. Warp readiness failures 32/48; CPU 20/48. At the final snapshot, support was insufficient in 13/32 Warp and 12/20 CPU readiness failures; angular speed exceeded threshold in 11/32 and 5/20 respectively, with possible overlaps. No readiness failure exceeded the tilt threshold. Instantaneous stability still held in 17/32 Warp and 8/20 CPU failures, emphasizing that a final sample cannot establish a preceding sustained hold. Do not treat these endpoint diagnostics as a causal trajectory analysis.
- Logs/artifacts: `/tmp/opencode/jump-exec-20261128/gpu100-final-{warp,cpu}.{log,json}`. Report: [initial experiment](supplements/jump_controller/REPORT.md).
- Result: measurement/reload PASS; jump behavioral goal FAIL. The approved exploratory budget is exhausted. Keep deferred rewards deferred pending the user's next decision; do not archive or commit automatically.

## 1. Goal

### 1.a. Goal statements
- Produce one jump per event trigger, targeting peak body height above ground and a stable landing.
- Retain the `go2trot` task's observations except for the velocity-command inputs.
- Replace velocity commands with time since event trigger and goal height.

### 1.b. Success criteria
- The controller receives the retained trotting observations and both jump-command inputs, with no velocity command.
- Triggered jumps reach the requested height within an agreed tolerance over an agreed target range.
- Trigger timing has defined behavior before a trigger, during a jump, and after completion.

### 1.c. Constraints
- Begin with the `go2trot` observation baseline and unchanged actuator actions.
- Define landing rewards in Phase 2.
- Body-height reference point, trigger lifecycle, and quantitative acceptance limits require confirmation.

### 1.d. Questions
- [answered] Use `go2trot` observations and unchanged actuator actions; replace velocity-command inputs with elapsed trigger time and goal height.
- [answered] Goal height means peak body height above ground; each trigger requests one jump and a stable landing, with landing rewards defined in Phase 2.
- [open] Confirm the body-height reference point, trigger/reset/retrigger behavior, and acceptable height range/error during architecture design.

## 2. High-Level Architecture — Reward Design

The selected terms, initial formulas, and deferred scope are agreed as the starting experiment. Numerical parameters and explicitly marked assumptions remain open. The extension below is grounded in the current trot task; lifecycle choices must be confirmed before finalizing it.

### 2.a. Interfaces

All product paths below are relative to `BigRedGym/`. No backend or PPO algorithm changes are proposed.

```python
# gym/envs/go2/go2jump.py
# Retain trot observation features, action routing, and phase oscillator.
# Replace command behavior and reward selection, not the robot physics.
class Go2Jump(Go2Trot):
    def __init__(cfg, device, headless, backend=None):
        # Preserve the existing constructor contract.

    def trigger(mask: Bool[N], goal_height: Float[N, 1]) -> None:
        # Proposed command boundary: validate requested heights and start events
        # for selected environments. Active-event retrigger policy is unresolved.

    def _init_buffers() -> None:
        # Allocate jump state before the base constructor invokes reset().

    def _reset_idx(mask: Bool[N]) -> None:
        # Preserve atomic backend reset; clear only selected jump histories.

    def _resample_commands(mask: Bool[N]) -> None:
        # Keep legacy velocity commands zero. Never resample a jump goal here.
        # Preserve phase-frequency initialization without velocity sampling.

    def _post_physics_step() -> None:
        # Preserve the trot oscillator; update event detection from live state.

    def _post_decimation_step() -> None:
        # Preserve retained observations; publish event scores and elapsed time.

    def _check_terminations_and_timeouts() -> None:
        # Preserve physical failure detection; finalize jump outcome separately.
        # Success, deadline, and episode-ending policy require agreement.

    # Pure reward readers; each returns Float[N], never changes event state.
    def _reward_jump_height() -> Float[N]:
    def _reward_jump_landing() -> Float[N]:
    def _reward_jump_tilt() -> Float[N]:
    def _reward_jump_drift() -> Float[N]:
    def _reward_jump_post_motion() -> Float[N]:
    def _reward_jump_actuation() -> Float[N]:
    def _reward_jump_unsafe() -> Float[N]:

# gym/envs/go2/go2jump_config.py
# Reuse Go2 assets, limits, gains, and action scaling. Explicit jump settings
# replace locomotion command ranges, reset distribution, and reward choices.
class Go2JumpCfg(Go2TrotCfg):
    jump: JumpSettings

# Reuse the PPO/network structure, not the trot reward set.
# Replace inherited reward dictionaries completely, including terminal rewards.
class Go2JumpRunnerCfg(Go2TrotRunnerCfg):
    actor_observations = [
        base_ang_vel, projected_gravity, time_since_trigger, goal_height,
        dof_pos_obs, dof_vel, dof_pos_target, phase_obs, phase_frequency,
    ]  # 47 values; trot has 48.
    critic_observations = [
        base_height, base_lin_vel, base_ang_vel, projected_gravity,
        time_since_trigger, goal_height, dof_pos_obs, dof_vel,
        dof_pos_target, phase_obs, phase_frequency,
    ]  # 51 values; trot has 52.
    actions = [dof_pos_target]  # Existing 12 scaled residual position targets.
```

Preserving `phase_obs` and `phase_frequency` follows the agreed observation baseline literally. They are an independent trot oscillator, not jump phase; no gait-tracking reward remains. Reconsider removing them only as a separately approved observation change. Keep zero-valued legacy `commands` for base-class compatibility, but exclude it from actor and critic inputs. Add explicit scaling for both new command inputs. New observation dimensions require a fresh policy rather than directly loading a trot checkpoint.

Register `go2jump` in all four mappings in `gym/envs/__init__.py`. Existing setuptools discovery already includes `gym*`; no new dependency or package-discovery edit is expected. Retain shared CPU/Warp backend contracts and canonical semantic foot indices.

#### Jump playback with MuJoCo GUI

User requirement: provide a working jump playback entry point with the MuJoCo GUI. Preferred design is to patch `scripts/play.py` with task-aware configuration handling rather than duplicate checkpoint loading, inference, and viewer lifecycle in a separate script. Preserve existing trot playback behavior.

```python
# scripts/play.py — existing public entry point, extended for go2jump.
def play_jump_checkpoint(checkpoint, jump_config) -> None:
    # Construct go2jump on MuJoCo CPU with the passive GUI enabled.
    # Load jump actor weights and saved observation normalization; deterministic
    # inference uses the exact training observation/action contract.
    # Preserve jump reset/event settings instead of forcing locomotion defaults.
    # Advance event logic through env.step(), independently of reward evaluation.
    # Display the jump and reset/rearm according to the agreed event lifecycle.
```

The intended user flow is selecting `go2jump` and a trained jump checkpoint through the existing play CLI, using CPU and omitting `--headless`. MuJoCo Warp remains the training option, not the GUI backend. Exact CLI arguments will be pinned down in Phase 3. Do not silently substitute a trot checkpoint or a different observation layout.

Playback must expose the commanded height and event outcome for interpretation, and allow repeated jump trials without restarting the process. User-confirmed controls: two keys decrease/increase requested peak height, and a separate key triggers a jump. Exact bindings remain open until the installed MuJoCo viewer's built-in shortcuts and existing BRG callbacks are inspected. Do not assume literal plus/minus keys or Space are available, or that a callback consumes/prevents the viewer's own handling. Preserve built-in camera, pause, and other viewer controls.

```python
# Playback-side interactive command state; separate from policy observations.
class JumpPlaybackInput:
    pending_height: float  # Bounded by the approved training target range.
    # Key callbacks enqueue input only; the simulation loop owns task mutation.
    def on_key(keycode) -> None:
        # Map verified non-conflicting keys to decrease / increase / trigger.

    def apply_pending_inputs(env: Go2Jump) -> None:
        # Height keys change pending_height, not the active event's goal.
        # On an accepted trigger, latch pending_height through env.trigger().
        # Report rejected input; active-event retrigger policy remains open.
```

Proposed interaction semantics: show pending height, latched active height, and readiness/outcome; print the key legend at startup. Height increment is a configurable positive value, with explicit feedback at range limits. Changing pending height mid-jump affects the next accepted trigger only. Do not bind one jump to every simulation step while a key is held: inspect callback/repeat behavior and implement deliberate one-trigger-per-press handling where supported. Input handoff must be thread-safe and avoid mutating simulator state from the viewer callback. Automatic post-reset triggering is disabled in interactive playback; initial readiness and reset/rearm behavior must remain consistent with the agreed training lifecycle.

A real CPU GUI playback trial must demonstrate both height keys, one jump per accepted trigger, repeated trials, and absence of collisions with built-in viewer shortcuts. Headless smoke tests alone do not establish this feature. Detailed verification steps belong in Phase 3.

### 2.b. Data structures

```python
# Owned by Go2Jump; all state is batched on the environment device.
class JumpState:
    time_since_trigger: Float[N, 1]  # Seconds; not episode_length_buf.
    goal_height: Float[N, 1]         # Metres; fixed during an accepted event.
    trigger_xy: Float[N, 2]         # World position at trigger, removes grid offsets.
    peak_height: Float[N]
    flight_confirmed, ascent_seen, apex_paid: Bool[N]
    touchdown_seen, landing_paid, active: Bool[N]
    airborne_count, stable_count: Int[N]
    apex_pulse, settled_pulse: Bool[N]  # Accumulated until control-step reward read.
    previous_action: Float[N, 12]     # Snapshot, never an alias of rebound targets.
    outcome: Enum[N]                 # Pending / success / failure / deadline.

# Environment config owns command ranges, event thresholds, and lifecycle.
# Runner config owns reward coefficients and reward scales.
class JumpSettings:
    # Height reference, trigger scheduling, deadline, contact/stability thresholds,
    # and allowed target range must be agreed before concrete defaults are set.
    pass
```

Reset every event latch and history with the same environment mask. Reward calls are idempotent. A pulse occurring within physics decimation persists until the control-step read; it cannot disappear on the next physics substep. After touchdown, do not allow a rebound to earn the initial apex bonus. Freeze completed or failed events until the agreed next-event boundary.

Use simulation-step samples for the indicator definitions below, with hold counts derived from physical durations and simulation dt. Accumulate continuous costs over those samples where appropriate; action-change cost uses consecutive control actions. Semantic foot contacts use the shared world-force contract, not backend-native body order.

### 2.c. Pseudo code

```python
def jump_control_step():
    # Reset control-step pulses/integrals, not persistent per-event latches.
    clear_step_scores()

    for physics_substep in control_decimation:
        # Existing control path: residual position action -> PD torque -> backend.
        advance_robot_and_retained_trot_phase()
        sample_height_velocity_contacts_and_tilt()
        if event_active:
            advance_independent_trigger_clock()
            confirm_flight_and_track_initial_ascent_peak()
            latch_first_apex_or_touchdown_in_temporal_order()
            update_sustained_landing_counter_and_one_shot_success()
            accumulate_continuous_costs()

    refresh_retained_observations()
    apply_physical_failure_checks_and_agreed_event_deadline()
    finalize_outcome_and_control_step_scores()
    # Runner reads rewards before masked environment reset.
```

**Existing integration constraints:**

- `LeggedRobot.step()` runs physics substeps, then post-decimation observation updates and termination checks. `OnPolicyRunner` evaluates rewards once per control step, not per physics substep. Its reward plumbing multiplies every term by control dt. Return event bonuses divided by control dt, and accumulated continuous scores divided by control dt, so the existing integration applies exactly once. Keep positive outer coefficients for the signed formulas below.
- Ordinary rewards are masked off on physical termination; `termination_weight` is evaluated instead. Provide a distinct terminal unsafe-reward adapter so forbidden terminal contact is not silently unpenalized. Do not reuse the same reward dictionary key across groups, because updates overwrite duplicates. Successful landing must not accidentally invoke the inherited generic failure penalty. Whether success ends the episode is still open.
- `scripts/train.py` unconditionally randomizes initial episode counters; independent jump clocks do not prevent premature first-episode timeout. Proposed narrow integration: a default-true configuration switch for existing tasks, overridden false for jump. `scripts/play.py` forces a 50-second episode horizon and reset mode; jump event semantics must remain consistent rather than silently inheriting those overrides.
- `TaskSkeleton.reset()` executes a real control step before clearing episode counters. Trigger scheduling must explicitly account for this warm-up step; it must not consume the beginning of the commanded jump before the policy acts. Event advancement belongs in environment hooks so playback works without reward evaluation.

**Decisions required before completing architecture:**

- Proposed first experiment: one event per episode, automatic trigger after supported settling, near-stationary reset, flat ground, and external pushes disabled. This differs from trot's moving reset distribution and requires confirmation. Define the pre-trigger time signal and settling failure deadline.
- Confirm base-origin height above ground, in-place jumping, and all-four-foot stable support. Confirm whether success ends an episode immediately or is followed by a fixed recovery interval; a recovery interval would expose delayed rebounds.
- Choose allowed heights, event deadline, retrigger policy, physics sampling frequency, reward scales/weights, and whether a failed-to-jump event receives only zero achievement bonus or an explicit failure cost. No deferred takeoff, impact, or slip reward is added by this draft.

**Source basis:** `gym/envs/go2/go2trot.py`, `go2trot_config.py`, `go2_config.py`; `gym/envs/base/legged_robot.py` and `task_skeleton.py`; `learning/runners/on_policy_runner.py` and `BaseRunner.py`; `gym/utils/helpers.py`; `scripts/train.py` and `play.py`. Current rollout storage does not bootstrap timeouts, so timeout semantics must be deliberate; no learning-algorithm change is proposed.

### Selected rewards

Define the bounded score $S(e;\sigma)=\exp[-(e/\sigma)^2]$ and $[x]_+=\max(x,0)$. All weights, positive scales, and tolerances remain unset.

| Term | Proposed reward formula | Application / intended behavior |
|---|---|---|
| **Peak height** | $r_h=I_{\mathrm{apex}}S(h_{\mathrm{peak}}-h^*;\sigma_h)$ | Award once at the first valid airborne apex. Both overshoot and undershoot reduce reward. |
| **Stable landing** | $r_L=I_{\mathrm{settled}}$ | One-time bonus after sustained foot support, acceptable tilt, and low body velocity for $T_{\mathrm{settle}}$. Requires prior flight. |
| **Body tilt** | $r_{\mathrm{tilt}}=-(\theta/\sigma_\theta)^2$, with $\theta=\arccos(\operatorname{clip}(\hat z_{\mathrm{body}}\cdot\hat z_{\mathrm{world}},-1,1))$ | Throughout the event; does not penalize yaw. |
| **Horizontal drift** | $r_{xy}=-\lVert\mathbf p_{xy}-\mathbf p_{xy,\mathrm{trigger}}\rVert^2/\sigma_{xy}^2$ | Throughout the event. Proposes an in-place jump referenced to trigger position; requires confirmation. |
| **Post-landing motion** | $r_{\mathrm{motion}}=-I_{\mathrm{post}}(\lVert\mathbf v\rVert^2/\sigma_v^2+\lVert\boldsymbol\omega\rVert^2/\sigma_\omega^2)$ | After first touchdown, penalize residual translation, rotation, and rebound. |
| **Actuation regularization** | $r_{\mathrm{act}}=-\lambda_\tau\operatorname{mean}_j[(\tau_j/\tau_{j,\mathrm{ref}})^2]-\lambda_a\operatorname{mean}_j[((a_{t,j}-a_{t-1,j})/\sigma_{a,j})^2]$ | Throughout; weak effort and action-change penalties. These are regularizers, not a physical energy measurement. |
| **Unsafe motion/contact** | $r_{\mathrm{unsafe}}=-\lambda_q\operatorname{mean}_j[d_j^2]-\lambda_c I_{\mathrm{forbidden\ contact}}$, where $d_j=([q_j^- -q_j]_+ +[q_j-q_j^+]_+)/(q_j^+-q_j^-)$ | Penalize excursions outside agreed safe joint bounds and ground contact by forbidden body parts. Severe failures also require separate termination rules. |

Continuous terms are integrated with control-step duration; one-time bonuses are not. This avoids control-frequency-dependent relative weighting. Joint safe bounds must satisfy $q_j^+>q_j^-$. Forbidden body parts remain to be selected.

The proposed height reference is the base-frame origin above ground, rather than whole-body center of mass; this is not yet confirmed. The in-place-jump assumption and all-four-foot landing requirement below also require confirmation.

### Remarks — deferred pending actual experiments

Do not implement these reward terms until actual experimental results justify reconsideration.

| Deferred term | Reconsider if experiments show… |
|---|---|
| Triggered-takeoff reward | The policy fails to initiate jumps or responds too slowly. |
| Landing-impact penalty | Successful landings still have excessive touchdown loads. |
| Foot-slip penalty | The robot slides during launch or landing despite acceptable body drift. |

Deferring these rewards does not remove the need to detect flight and touchdown for scoring.

### Event indicator definitions

These are proposed discrete-time definitions. Threshold values remain to be chosen.

- $c_t=1$ when any foot has ground-normal contact force above $F_{\min}$; otherwise $0$.
- $s_t=1$ when all four feet exceed $F_{\min}$; otherwise $0$. All-four-foot support is a proposed landing requirement, not yet confirmed.
- $v_{z,t}$ is vertical base velocity; $\mathbf v_t$ and $\boldsymbol\omega_t$ are base linear and angular velocity.

Define

$$
\operatorname{hold}_N(b,t)=\bigwedge_{k=t-N+1}^{t}b_k,
$$

which is false if fewer than $N$ samples exist since the trigger. All event state resets on a new accepted trigger. Retriggers during an active jump remain unspecified. Each minimum below is restricted to the active event; an empty set has minimum $+\infty$. An event that never occurs has an indicator of zero at every finite sample.

#### 1. Apex indicator

First confirm flight:

$$
t_f=\min\{t:\operatorname{hold}_{N_f}(c=0,t)\}.
$$

Then detect the first airborne apex after upward motion:

$$
t_a=\min\left\{
t\ge t_f:
c_t=0,\quad v_{z,t}\le0,\quad
\exists k\in[t_f,t):v_{z,k}>v_{\mathrm{up}}
\right\}.
$$

$$
I_{\mathrm{apex}}(t)=\mathbf1[t=t_a].
$$

Here $v_{\mathrm{up}}>0$ rejects noise-only ascents. The pulse occurs once. Measure $h_{\mathrm{peak}}$ as the maximum sampled body height from confirmed flight through $t_a$.

#### 2. Post-landing indicator

First touchdown after confirmed flight:

$$
t_d=\min\{t>t_f:c_t=1\}.
$$

$$
I_{\mathrm{post}}(t)=\mathbf1[t_d\le t\le t_{\mathrm{end}}].
$$

This indicator remains true through rebounds or temporary contact loss. $t_{\mathrm{end}}$ is event completion, timeout, or failure; the final transition is included. Exact completion, timeout, and failure rules remain to be agreed.

#### 3. Settled-landing indicator

Define instantaneous landing stability:

$$
b_t=
s_t
\land(\theta_t<\theta_L)
\land(\lVert\mathbf v_t\rVert<v_L)
\land(\lVert\boldsymbol\omega_t\rVert<\omega_L)
\land\neg I_{\mathrm{forbidden\ contact}}(t).
$$

With $N_L=\lceil T_{\mathrm{settle}}/\Delta t\rceil$:

$$
t_s=\min\left\{
t\ge t_d+N_L-1:
\operatorname{hold}_{N_L}(b,t)
\right\}.
$$

$$
I_{\mathrm{settled}}(t)=\mathbf1[t=t_s].
$$

This pays once, only after actual flight and sustained stable support, not merely first contact. $N_f$ and $N_L$ must be positive integers.

## Extra — launch shaping proposal before further implementation

Discussion update after the unsuccessful initial 100-iteration experiment.
The user requested recording this proposal before implementation. **Subsequently
approved for implementation with the settings recorded below.** This revises the previously deferred takeoff
reward, not permission to add the other deferred impact/slip terms.

### Dense takeoff velocity plus time before leaving ground

Use current base-origin height $h_t$, commanded absolute peak height
$h_{\mathrm{des}}$, and world-frame upward base velocity $v_z(t)$. The required
remaining ballistic rise, not the absolute height, sets the velocity target:

$$
v_{\mathrm{req}}(t)=
\sqrt{2g\max(h_{\mathrm{des}}-h_t,\epsilon_h)}.
$$

Here $\epsilon_h>0$ is a finite denominator guard, initially unset and subsequently approved at 0.001 m.
The guard also requires a deliberate semantic decision for a target already
reached while still in contact; it must not silently turn that state into a
successful jump.

Define $I_{\mathrm{launch}}$ to be active after an accepted trigger and before
the first takeoff, and zero before the trigger and after that takeoff. Proposed
dense reward rate:

$$
r_{\mathrm{launch}}(t)=I_{\mathrm{launch}}(t)
\left[
w_v\left(\operatorname{clip}\left(
\frac{v_z(t)}{v_{\mathrm{req}}(t)},0,1
\right)\right)^2-w_t
\right].
$$

The terms may be exposed separately as takeoff-velocity reward and takeoff-delay
cost for logging and tuning; their sum is the expression above. Both are
continuous rates integrated once over physical time, not one-shot bonuses.
The existing runner already multiplies by control dt, so the adapter must avoid
double integration when aggregating physics-substep samples.

| Component | Formula while launch is active | Intended effect |
|---|---|---|
| Upward velocity | $w_v[\operatorname{clip}(v_z/v_{\mathrm{req}},0,1)]^2$ | Zero for stationary/downward motion; increasing credit toward sufficient upward speed, saturated above the target. |
| Delay before leaving ground | $-w_t$ | Integrated cost $-w_t$ times supported pre-flight duration; equals $-w_tT_{\mathrm{takeoff}}$ when support is uninterrupted. Unconfirmed airborne gaps pause the cost. |

Start with a constant time penalty rather than $-w_t t$, which would instead
produce a quadratic accumulated delay cost. Weights were unset in the initial
discussion; the subsequent execution approval supplies them below.

### Approved implementation settings

User approved velocity coefficient **1.0**, delay coefficient **1.1**, height
guard **0.001 m**. Use standard flat-ground gravity 9.81 m/s². Apply both terms
after an accepted trigger while any foot supports the robot; unconfirmed
airborne gaps pause both terms, contact flicker may resume them, and confirmed
flight permanently ends them. No restart on landing/rebound/recovery. For
nonpositive remaining rise, velocity credit is zero but supported delay cost
continues. Failures/deadlines stop both. Keep all other rewards, deadlines,
readiness logic and PPO geometry unchanged. No new training budget approved.

Implementation exposes `jump_launch_velocity` and `jump_launch_delay` separately
in runner weights and existing physical-time integrals. Numeric guard/gravity
are explicit class constants, so old saved configs retain their original reward
sets without silent config backfilling. The study evaluator recognizes either
the original reward set or the complete two-term extension; partial pairs fail
explicitly. Old checkpoints remain compatible in observation/action width, but
measurements must identify which reward configuration is in use.

### Event boundaries and safeguards to resolve

- Use the same ground-normal foot-contact threshold and confirmed-flight
  definition as the existing jump task. A pending airborne interval is not
  ground-supported launch: propose gating out samples with no supporting foot,
  then permanently latching the launch phase off when flight is confirmed.
  Decide explicitly how contact flicker before confirmation affects the gate;
  do not assume confirmation happened at the initial contact-loss sample.
- Never reactivate launch rewards during touchdown, rebound, or recovery. Stop
  them on event failure/deadline as well. Rejected triggers do not start them.
- Bound launch duration using the agreed finite event deadline. Whether a
  separate shorter launch deadline is needed remains open.
- If $w_v>w_t$, high-scoring upward motion while retaining contact can still
  yield positive return and encourage contact-retaining oscillations. If
  $w_t>w_v$, every launch interval has negative rate, but a tiny premature hop
  may become attractive. Neither weight ordering alone proves useful jumping.
- Retain actual peak-height and stable-landing rewards; sufficient estimated
  speed is not a substitute for observed apex or recovered landing.
- The ballistic relation is approximate for the base origin because internal
  posture changes move it relative to the center of mass. Do not silently
  replace the agreed height reference with COM height.
- This reward starts only after an accepted trigger. It does **not** directly
  address the substantial pre-trigger readiness failures in the baseline.

### Verification before adopting this revision

Add deterministic checks for zero/downward speed, saturation at and above
required speed, finite near-target arithmetic, correct absolute-height
subtraction, dt-independent accumulated delay, trigger gating, contact flicker,
first-flight latching, and no reward after rebound/failure/deadline. In a
separately approved experiment, log the two components independently alongside
time to takeoff, readiness failure, contact-retaining oscillations, actual peak
error, and recovered-landing rate. Keep the baseline artifacts and change no
other reward family in that comparison.

## Extra 2 — readiness reward proposal before further implementation

Discussion proposal recorded at the user's request after the unsuccessful
launch-shaping experiment. **Implementation subsequently approved: progress
weight 1.0, first-completion bonus 5.0; a fresh 100-iteration experiment approved.** This section does not authorize changing the stability
guard, trigger lifecycle, other rewards, or training budget.

### Readiness progress and first-completion bonus

Let $T_{\mathrm{stable}}(t)$ be the current uninterrupted stable-hold duration
under the existing instantaneous stability conditions. The readiness threshold
remains $T_{\mathrm{ready}}=0.3$ s. Define

$$
p_t=\operatorname{clip}\left(
\frac{T_{\mathrm{stable}}(t)}{T_{\mathrm{ready}}},0,1
\right),\qquad
m_t=\max(m_{t-1},p_t).
$$

Here $m_t$ is the best normalized hold duration achieved in the current episode,
initialized to zero at reset. Proposed reward:

$$
r_{\mathrm{ready}}(t)=
w_p(m_t-m_{t-1})+
B_{\mathrm{ready}}I_{\mathrm{first\ ready}}(t).
$$

| Component | Purpose | Payment rule |
|---|---|---|
| Best-hold progress | Encourage increasingly long uninterrupted stable holds before triggering. | Pay only for increases in the episode's best hold fraction; total progress payment is bounded by $w_p$. |
| First readiness completion | Encourage actually crossing the readiness threshold rather than stopping just short to avoid jump costs. | Pay $B_{\mathrm{ready}}$ once when readiness is first achieved; never again for losing/regaining readiness in that episode. |

The first-readiness indicator is a one-sample pulse at the first qualifying
0.3-second hold, evaluated before any automatic trigger clears the current
readiness flag. Do not derive this pulse from a later observation of `ready`
alone. The subsequently approved weights are $w_p=1.0$ and $B_{\mathrm{ready}}=5.0$.

### Scope, timing, and risks

- Apply only to pre-trigger preparation. Never pay during launch, flight,
  touchdown, or recovery, and do not introduce a second payment for post-jump
  stable landing, which already has its own reward.
- Losing stability resets the current hold duration but not its episode-best
  history. Regaining the same duration therefore cannot farm progress reward.
- Reset the best-hold history and completion latch only for reset environments;
  repeated or rejected trigger requests must not reset them.
- Progress differences and the completion bonus are discrete payments, not
  continuous rates. Preserve physics-substep increments/pulses through the
  control-step boundary and compensate for the runner's control-dt multiplier
  exactly once, as for existing event bonuses. Reward readers remain pure.
- The completion bonus is important because progress alone may encourage
  remaining just short of readiness to avoid subsequent jump costs. No finite
  untested weight is claimed to solve that tradeoff automatically.
- This proposal still needs some samples satisfying the instantaneous stability
  predicate. If stochastic actions never produce even a brief stable interval,
  it supplies no progress signal; smoother posture/support shaping or a separate
  preparation controller may be needed instead. Neither is implemented or
  authorized by this proposal.
- This directly rewards the readiness prerequisite without relaxing the
  existing all-four-foot support, tilt, speed, angular-speed, or safe-contact
  conditions. It is not evidence that those conditions are appropriate.

### Verification required before adoption

Test increasing holds, interrupted/repeated holds, bounded total progress,
exactly-once completion, completion on the same substep as automatic triggering,
masked reset isolation, no post-trigger/landing reward, and control/physics-dt
compensation. In a separately approved experiment, log progress and completion
components, readiness achievement and accepted-trigger counts directly—not
only rolling reward windows—alongside jump/landing outcomes. No new experiment
is authorized by this documentation update.

## Extra 3 — launch progress

[Approved math and experiment](supplements/jump_controller/EXTRA_LAUNCH_PROGRESS.md).

## 3. Refined steps

Instructions, not execution; paths are product-relative. Phase approval does not resolve missing settings.

### Setup

1. Resolve the remaining task-definition gate before implementing dependent behavior: height reference, in-place target, landing support requirement, initial settling and pre-trigger signal, recovery interval, active-event retrigger policy, event deadlines, target range, and reward/physics parameters. Proposed defaults in Phase 2 remain proposals until explicitly confirmed. Use an explicit parameter sheet; do not silently inherit trot values for these choices.
2. Preserve unrelated work and use the existing uv lock/environment. CPU validation precedes GPU training; GPU work requires the locked `gpu` extra. No new dependency is expected. Keep actor/control frequency aligned initially and confirm reward scales against the actual control dt.
3. Audit the installed MuJoCo 3.11.0 native viewer shortcut handling and the existing keyboard interface before assigning keys. The installed Python wrapper confirms callback support, but neither exclusive key consumption nor conflict-free bindings has been established. Verify candidate bindings with viewer panels shown and hidden; do not promise repeat/release semantics the callback does not expose.

### Edit

#### E1 — Add the jump task and explicit configuration

Purpose: introduce jump state and rewards without changing Go2 actuator control or existing trot behavior.

- New: `gym/envs/go2/go2jump.py` and `gym/envs/go2/go2jump_config.py`.
- Modified: `gym/envs/__init__.py` for all four registry mappings.
- Deleted: none.

Expected impact:
- Expose `go2jump` with experiment name `go2jump`, 47 actor inputs, 51 critic inputs, and the unchanged 12 position-target actions; use explicit command scales and a fresh policy.
- Implement masked state initialization/reset, independent trigger time, flight/apex/touchdown/settling state, and pure reward readers; keep one-shot pulses across physics substeps and clear them only at the next control-step boundary.
- Preserve the trot oscillator while suppressing velocity-command sampling and replacing the complete inherited reward configuration; implement only the seven selected reward families.
- Apply control-dt compensation exactly once and a separately named terminal unsafe adapter; reject invalid external goals, keep active goals latched, and prevent rebound rewards or stale action history after reset.
- Finalize termination and recovery logic only from the approved parameter sheet; resolve physical failure before granting simultaneous success and keep progression independent of reward evaluation.
- Log event counts, no-takeoff/deadline outcomes, apex error, landing success, drift, and per-term rewards so initial experiments can distinguish inactivity from genuine success.

#### E2 — Prevent truncated initial jump episodes

Purpose: make initial episode-counter randomization configurable without changing existing tasks' defaults.

- Modified: `gym/envs/base/legged_robot_config.py`, `gym/envs/base/fixed_robot_config.py`, and `scripts/train.py`.
- Modified: new `gym/envs/go2/go2jump_config.py` from E1.
- Deleted: none.

Expected impact:
- Add `env.randomize_initial_episode_counters=True` to both independent base config families and guard the existing training helper call with direct attribute access.
- Override the field to false for jump while preserving other tasks' behavior; separately account for the real physics step executed during constructor reset.
- Check saved-config loading compatibility explicitly; if old saved configs omit the new field, propose an explicit migration rather than masking the omission with a default-valued attribute read.

#### E3 — Integrate interactive MuJoCo playback

Purpose: provide repeated user-triggered jump trials in the existing CPU GUI playback path.

- New: `gym/utils/interfaces/MujocoJumpKeyboardInterface.py`.
- Modified: `scripts/play.py`.
- Deleted: none; existing backend callback plumbing should need no changes.

Expected impact:
- Select a jump-specific queued keyboard adapter instead of the velocity keyboard/visualizer pair; the backend has one callback slot, so do not install competing adapters.
- Drain a thread-safe input queue before inference, adjust a bounded pending height, and latch it only on an accepted trigger; provide explicit feedback for range limits or rejected triggers.
- Display or print pending/active height, readiness/outcome, and the verified key legend without relying on undocumented overlay APIs.
- Preserve the jump event/reset configuration instead of forcing the generic 50-second/reset-mode overrides; use one visible CPU environment and deterministic inference with saved normalization.
- Disable automatic trigger scheduling in interactive mode, handle reset/rearm explicitly, and keep the GUI running for repeated trials until exit; the current finite play loop and lack of runner resets must not silently prevent this.
- Use the existing dynamically installed `_viewer_key_callback` path; viewer-thread callbacks never write task or simulator tensors, and closing the window must stop playback cleanly.
- Preserve normal trot playback, checkpoint selection, keyboard behavior, and headless support; fail clearly when interactive jump GUI is requested on a backend without a viewer.

#### E4 — Add regression coverage

Purpose: protect reward/event semantics, integration, and existing playback behavior before training.

- New: `tests/unit_tests/test_go2jump.py` and `tests/unit_tests/test_go2jump_playback.py`.
- Modified as needed: `tests/unit_tests/test_task_registry.py`, `tests/unit_tests/test_original_cfg.py`, and `tests/unit_tests/test_teleop_keyboard.py`.
- Deleted: none.

Expected impact:
- Cover analytic reward optima/signs/scales, no-flight behavior, one-shot events, bounce handling, masked resets, and simultaneous terminal contact versus landing.
- Exercise control/physics timestep conversion, reward masking, initialization warm-up, observation/action shapes, command suppression, and no unintended gait rewards.
- Test queued input order, height bounds, active-goal immutability, accepted/rejected triggers, checkpoint/config handling, and unchanged trot playback; mocked keys do not substitute for a real shortcut-conflict test.

### Build

Run from `BigRedGym/`, sequentially. No native source build is planned; packaging uses `setuptools.build_meta`. Cap native-library threads for CPU smoke runs (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), use eight environments, and do not launch concurrent training or build jobs. Do not introduce pytest-xdist workers. GPU environment count and rollout geometry must be selected together rather than inferred from trot throughput.

```bash
uv sync --frozen
uv run --frozen ruff format <touched-python-files>
uv run --frozen ruff check .
uv build --wheel
```

Inspect the built wheel for both new task modules and the keyboard adapter, then smoke-import the registered task in an isolated installation. Existing `gym*` discovery is expected to suffice; an editable-tree import alone is not packaging evidence.

### Verification

#### V1 — Deterministic contracts and regression gates

```bash
uv run --frozen python -m pytest tests/unit_tests/test_go2jump.py tests/unit_tests/test_go2jump_playback.py tests/unit_tests/test_task_registry.py tests/unit_tests/test_teleop_keyboard.py tests/unit_tests/test_original_cfg.py -q
uv run --frozen python -m pytest -q
uv run --frozen python -m pytest gym -q
uv run --frozen python -m pytest learning -q
```

Expected: exact one-time event scoring, no apex or landing achievement without flight, equivalent integrated scores for equivalent sampled trajectories at different dt, isolated partial resets, correct terminal penalties, and no regressions in trot/fixed-task startup. Use explicit synthetic trajectories including a short flight, contact flicker, rebound, and failure at the same sample as a would-be success.

#### V2 — CPU training/checkpoint wiring, then controlled GPU experiment

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen scripts/train.py --task go2jump --backend mujoco --device cpu --num_envs 8 --max_iterations 2 --save_interval 1 --headless --disable_wandb --run_name jump-smoke-20261128-a
```

Use a new unique run name if already taken. Expected: finite observations/rewards, actual PPO updates, checkpoint save/reload with normalization, and event timers unaffected by initial episode-counter randomization. Two iterations establish wiring, not jump quality. The inherited rollout size is large for eight environments; agree a smoke-only rollout configuration with sufficient minibatch samples rather than treating this command as guaranteed fast.

After CPU gates, use the GPU extra and focused Warp task checks before a fixed-seed training study. Record backend, physical/control dt, reward coefficients, target distribution, and rollout geometry. Assess no-takeoff fraction, target-height error, stable landing rate, and failure/drift metrics over the approved height range; do not use aggregate reward as proof. Experiment budget and numeric acceptance thresholds remain to be agreed. Do not add deferred rewards before reviewing actual results.

#### V3 — Real interactive MuJoCo GUI acceptance

```bash
uv run --frozen scripts/play.py --task go2jump --backend mujoco --device cpu --num_envs 1 --experiment_name go2jump --load_run '<actual-run-directory>' --checkpoint <saved-iteration>
```

`--load_run` is the run-directory name under the experiment, not a checkpoint path. Omit `--headless`; the jump-specific keyboard adapter is selected by task. Exact keys are assigned only after the shortcut audit.

Expected: both height keys change the displayed pending goal within bounds; one accepted trigger starts one event; active height remains fixed; repeated trials work without restart; exit/window close is clean. Verify built-in viewer shortcuts remain functional and jump keys do not also pause/reset/change viewer settings. A smoke checkpoint proves only GUI wiring; a trained checkpoint must separately demonstrate successful height-conditioned jumps and stable landings. Warp training success does not by itself establish CPU playback quality.

## 4. Review

### Findings requiring decisions before implementation

| Boundary / risk | Review finding | Required resolution |
|---|---|---|
| Waiting for an interactive trigger | A policy trained only with immediate triggers has no demonstrated waiting behavior. Zero elapsed time cannot unambiguously mean both waiting and just triggered. | Agree a pre-trigger encoding within the existing scalar, such as a negative sentinel, and train waiting intervals with that encoding; this is a proposed semantic change, not an approved default. |
| Landing ends the event | Immediate completion after stable support stops post-landing penalties and can hide delayed rebound. GUI rearming may then differ from training. | Agree a recovery interval and whether the policy remains active through it; use the same event state machine in train and play. |
| No jump / late jump | Positive apex reward reduces the incentive problem but does not guarantee exploration. Triggered events may remain inactive indefinitely without a deadline. | Set a finite deadline and explicit no-takeoff outcome. Retain the agreed initial rewards; do not silently add the deferred takeoff reward. |
| Physical reward target | Base origin versus center of mass and ground-relative versus world height are still unresolved. A reset body may initially be above a low requested target. | Confirm reference and flat-ground scope, then choose a feasible height range relative to supported stance; count height only during the first valid flight. |
| Landing support | Requiring all four feet can reject otherwise stable landings; accepting any one foot can accept transient unstable support. | Explicitly approve the support criterion and settle duration rather than inheriting contact assumptions from trot. |
| Short flight and contact flicker | Flight confirmation can occur after the true apex, leaving no qualifying upward sample. A brief contact interruption may falsely start a jump. | Choose a flight-confirmation duration compatible with minimum flight time and simulation frequency; test the exact strict indicator definitions. If these reject valid jumps, bring a proposed definition change back for approval. |
| First-flight scoring | The apex definition as written searches after confirmed flight but has no explicit upper bound at first touchdown. A later rebound could otherwise supply a missing apex. | Restrict eligible apex detection to the first flight, before first touchdown; mark a first flight without a detected apex explicitly. This narrows the formal definition consistently with the architecture's no-rebound invariant. |
| Callback limitations | The passive viewer callback may not expose key release, modifiers, or consumption. One event per key press cannot be promised from keycodes alone. | Verify native callback behavior and built-in shortcuts; use an explicit accepted-trigger/rearm gate. If press-level guarantees are unavailable, document the limitation or approve another input path rather than claiming debounce fixes it. |

### Implementation safeguards

- **Event sampling:** define height/velocity/contact samples from the same refreshed backend state. Preserve per-control-step pulses across decimation. Confirm ascent and peak tracking reset with each accepted trigger, and prevent an initial reset drop from qualifying as a jump.
- **Reward timing:** choose either accumulated physical-time integrals divided by control dt or instantaneous rates for each continuous term; do not apply both integrations. One-shot scores are divided by control dt only at the runner adapter boundary. Action-change cost is evaluated once per control action, not repeatedly per physics substep.
- **Terminal precedence:** a forbidden contact and apparent settled landing on the same step must produce failure, not success. Existing terminal masking suppresses ordinary rewards; the distinct terminal unsafe adapter must score the current violation without duplicate dictionary keys or accidental success penalties. Timeouts do not automatically use terminal rewards.
- **Masked arithmetic:** reward functions run even where their masks are zero. Do not form undefined expressions such as an uninitialized or infinite peak-height error and then multiply by zero; retain finite initialized buffers and use event eligibility to select valid scores.
- **Observation aliasing:** preserve action scaling and copy previous actions because action assignment rebinds the target attribute. Keep phase clock features unchanged as agreed, while recognizing that their usefulness to jumping is unproven. New input dimensions invalidate direct trot checkpoint reuse.
- **Reset and playback:** constructor reset performs physics before normal inference; it must not automatically consume an interactive trigger. Playback currently lacks runner-managed resets, so explicitly handle success/failure/deadline, reset only the intended environment, and restore pending user height without carrying stale event latches.
- **Config compatibility:** both fixed and legged task families need the new randomization field. Old saved configs may require explicit migration; regression checks must establish the behavior rather than introduce silent fallback. Preserve existing play overrides for non-jump tasks.
- **GUI ownership:** only one keyboard adapter owns the callback slot. Drain queued input before observations are read, keep tensors off the viewer thread, and handle viewer close as an exit even when no further key callback arrives. Do not assume the generic velocity overlay can display jump state.
- **Scope:** CPU/Warp use shared state and semantic foot indices; no physics backend or PPO rewrite is justified by this task. Offline recording/capture/replay support is not promised: inherited trot snapshots omit jump latches and must not be advertised as exact jump-state restoration without a separately scoped extension.

### Verification refinements

The three Phase 3 gates remain the verification structure. Within V1, add assertions for pre-trigger versus triggered input semantics, a reset drop, apex before flight confirmation, touchdown before a qualifying apex, no rebound apex, simultaneous landing/failure, finite masked rewards, and old-config compatibility. Within V3, exercise waiting before the first trigger, holding/repeating a trigger key, failure followed by rearm, and window closure.

Keep GUI wiring, physical event detection, and learned jump quality as separate evidence claims. A two-iteration checkpoint does not establish useful jumping; headless tests do not establish GUI key compatibility; CPU behavior does not establish Warp parity. No tests, builds, training, or GUI trials have been executed during this planning session.

### Review disposition

The extension boundaries are suitable for implementation once the open task semantics and numerical parameter sheet are approved. The plan is not yet execution-ready: phase approval has not resolved these unanswered choices. No new reward family is introduced by this review, and deferred takeoff/impact/slip rewards remain deferred until experimental evidence is reviewed.

## 5. Documentation and handoff

These are documentation tasks for the implementer. Scaffold writes only this workspace plan, not the product documentation, journal, skills, or operational todos.

### Journal and plan publication

- On execution handoff, follow workspace `AGENTS.md` §Docs: publish the approved plan under `BigRedGym/docs/plans/jump_controller_plan.md`, preserving open-decision status until resolved. If a product plan already exists, reconcile it rather than overwrite it. Keep a single explicitly identified execution copy and link it from product documentation.
- After execution, record the plan-action cycle in `BigRedGym/docs/journal.md` using the dev-journal format: context, approved scope, actual changes, results, deviations, and remaining limitations. Link the published plan and distinguish tests run from tests proposed, skipped, or unavailable. Do not mark the plan completed merely because planning phases are approved.
- Update `.opencode/workspace/todos.md` only with user approval, recording remaining decisions and experimental follow-ups rather than treating deferred rewards as approved implementation tasks.

### User and developer documentation

| Documentation path | Planned update | Evidence required before stating support |
|---|---|---|
| `BigRedGym/README.md` | Add a concise `go2jump` train/play entry and link to detailed jump usage. | Registered task and verified commands. |
| `BigRedGym/genAI_skills/README_MUJOCO.md` | Add the task to the available-task table and document CPU GUI versus Warp training, checkpoint selection, height units/reference, trigger readiness, verified key bindings, range limits, reset/rearm, and viewer shortcut coexistence. | Real GUI trial for controls; backend-specific results for supported execution claims. |
| `BigRedGym/genAI_skills/README_MUJOCO.md` — limitations and validation scope | Record unresolved or observed failures, waiting/recovery limitations, short-flight detection limits, and the distinction between smoke wiring and trained jump quality. | Actual measurements and explicit untested boundaries. |
| `BigRedGym/tests/TEST_CATALOG.md` | Describe jump event/reward and playback regressions, their synthetic/CPU/GUI oracles, and what they do not prove. | Tests present and results recorded. |
| Published jump plan and any study supplement under `BigRedGym/docs/plans/supplements/jump_controller/` | Record approved parameter values, exact reward math, event lifecycle, run/checkpoint identifiers, per-term and task metrics, and the decision whether deferred rewards are justified. | Actual experiment output; no invented results or raw large artifacts committed. |

Document the accepted height increment and keys only after verification. Explain that changing the pending height does not alter an active jump. Include how to exit, what happens after failure, and which saved config/checkpoint versions are compatible. Keep hardware deployment out of scope; simulator success does not establish safe Go2 hardware operation.

### Matching skill updates

| Skill document path | Behavior to capture |
|---|---|
| `BigRedGym/genAI_skills/.agents/skills/q2-task-authoring/SKILL.md` | Jump task lifecycle, explicit command replacement, retained oscillator features, masked event reset, and per-task initial-counter randomization. |
| `BigRedGym/genAI_skills/.agents/skills/q2-rl-development/SKILL.md` | Event bonuses versus continuous rates under existing dt integration, terminal masking, pure reward readers, and the new observation/checkpoint contract. |
| `BigRedGym/genAI_skills/.agents/skills/q2-train-and-evaluate/SKILL.md` | Verified jump training/playback commands, CPU interactive controls, trigger/height semantics, and learning-quality evidence boundaries. |
| `BigRedGym/genAI_skills/.agents/skills/q2-testing-and-debugging/SKILL.md` | Focused jump regressions and the real-GUI acceptance requirement, including shortcut/repeat and delayed-rebound cases. |

Keep skill changes concise and link to detailed task documentation instead of duplicating the full plan. Update only behavior actually implemented and verified; no backend skill update is needed unless implementation scope explicitly changes backend behavior.

### Handoff gate

Documentation planning does not close the Phase 4 blockers. Before execution, obtain explicit decisions on the parameter sheet, waiting/trigger/recovery lifecycle, height/support semantics, and no-takeoff outcome. The implementer must also complete the native viewer shortcut audit before fixing the control bindings. Any resulting architectural change comes back for approval; no extra reward family is authorized automatically.

## Exec — 2026-11-28 — phase edit (V4 — launch reward contracts)

Resuming existing execution changes, with launch shaping now explicitly approved
at the Extra section's parameter/boundary settings. Verification covers analytic
gating, time integration, CPU/Warp contracts, legacy reward-set compatibility,
and full regression/style/build gates. No new training run or commit authorized.

### Verification result — V4 — initial launch math/gating tests

- Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest tests/unit_tests/test_go2jump_events.py tests/unit_tests/test_go2jump.py -q`.
- Expectation: correct velocity target, gate boundaries, finite guards, and physical-time delay integration.
- Actual: 48 passed, 2 failed only on the final weighted-sum tolerance: float32 cancellation produced -0.00200000219 versus analytic -0.002. Individual velocity and delay integrals passed; difference 2.2e-9 slightly exceeded the test's default absolute tolerance 2e-9.
- Fix: explicit absolute tolerance 1e-8 for the small difference of the two float32 returns, without changing reward math or sign checks.
- Log: `/tmp/opencode/jump-exec-20261128/launch-focused.log`.
- Result: initial FAIL on numerical test tolerance; rerun pending.

### Verification result — V4 — launch integration and full gates

- Commands: touched-file Ruff format/check; `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest -q`; `... python -m pytest gym learning -q`; `... python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`; `uv build --wheel`.
- Expectation: analytic launch speed/sign/saturation/guard and dt scaling, supported contact gating and permanent flight latch, reset/failure/deadline behavior, existing task/GUI regressions, and actual CUDA reward wiring pass.
- Actual: **417 unit tests passed / 105 deselected; 52 colocated passed / 9 skipped / 1 deselected; 1 real Warp test passed**. Touched Ruff passes; wheel builds. Known whole-repository lint violations in untouched study scripts remain out of scope.
- Logs: `/tmp/opencode/jump-exec-20261128/launch-{ruff,unit,colocated,warp,build}.log`.
- Result: PASS for implementation contracts. No learned-performance claim; no training performed.

### Verification result — V4 — current and legacy reward-set evaluation

- Commands: study helper with `--load_run Nov28_19-50-33_jump-cpu-smoke-20261128-b --checkpoint 2 --device cpu --seed 17 --replicas 4`, once with current configs, once with `--original_cfg`, at all three default heights. Outputs `launch-eval-current.json` and `launch-eval-original.json` under the execution evidence directory.
- Expectation: new configuration logs both launch components with weights 1.0/1.1; old saved configuration retains its original reward set. Measurements use an existing checkpoint, not new training.
- Actual: both evaluations completed; all twelve trials per configuration accepted triggers then reached deadlines without flight/apex/landing. New-config launch delay total was -13.1780 per four-replica case; velocity totals were +0.0008467/+0.0004767/+0.0003309 at heights 0.45/0.55/0.65. Combined launch totals were negative. Legacy config omits both launch terms, as intended. Verified JSON coefficient values, finite totals and family signs explicitly.
- Logs/artifacts: `/tmp/opencode/jump-exec-20261128/launch-eval-{current,original}.{log,json}`; the final JSON sign/legacy assertions ran in the execution session.
- Result: PASS for wiring and compatibility, not improvement. An old policy evaluated with new rewards is not a policy trained on those rewards.

### Verification result — V4 — final launch wheel

- Commands: install built wheel with `uv pip install --target /tmp/opencode/jump-exec-20261128/launch-wheel --no-deps dist/q2-0.1.0-py3-none-any.whl`; isolated `.venv/bin/python -I` import asserting wheel module path, both reward methods, height guard and runner weights.
- Actual: all import/config assertions pass; `git diff --check` is clean.
- Logs: `/tmp/opencode/jump-exec-20261128/launch-wheel.log`, `launch-wheel-import.log`.
- Result: PASS. No commit/completion/archive authorized; next training budget remains open.

## Exec — 2026-11-29 — phase edit (V5 — launch shaping experiment)

User approved a fresh 100-iteration GPU run with launch velocity/delay weights
1.0/1.1, seed 17, 4096 environments and unchanged PPO geometry, followed by
CPU/Warp evaluation at 0.45/0.55/0.65 m. Start fresh rather than resume the
baseline policy. No additional reward, readiness, deadline, or optimizer change
authorized. The historical baseline predates the final peak-bookkeeping fix;
retain that limitation when interpreting the comparison. No numerical success
threshold, extra training budget, archive, or commit authorized.

Pre-evaluation hypothesis: dense supported launch shaping should produce some
qualified upward takeoffs/scored apices among triggered episodes, whereas the
baseline produced none. Report all-replica denominators as well as triggered
subsets; do not hide reduced readiness behind conditional success rates. A
second zero-apex result would fail to support that mechanism at this budget.
Because the combined launch rate is strictly negative and absent before the
trigger, readiness avoidance may persist or worsen. This is a prediction, not
an approved reliability threshold or permission to modify other rewards.

Evaluation protocol: use saved configs and the final iteration 100 checkpoint,
16 nominal replicas per height/backend, seed 17, heights 0.45/0.55/0.65 m,
current study helper, and no checkpoint selection after inspecting scores.
Record checkpoint/source hashes, all reward-family totals, event counts and
readiness diagnostics. Neither nominal success nor CPU agreement proves robust
performance or bitwise backend parity.

### Verification result — V5 — training execution

- Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen scripts/train.py --task go2jump --backend mujoco --device cuda:0 --num_envs 4096 --max_iterations 100 --save_interval 100 --headless --disable_wandb --seed 17 --run_name jump-gpu100-launch-20261129-a`.
- Expectation: execute the approved fresh budget, preserve unchanged controls, save iteration 100, and inspect exposure to launch/apex/landing rewards.
- Actual: 100 updates and 100 finite vitals records; both launch terms, apex and landing were exactly zero in every recorded completed-episode rolling window. Final average episode duration 2.02 s; final actor std 0.5868. No capacity warnings or NaNs. Rolling windows are not exhaustive event counters, so do not claim no world ever triggered.
- Artifact: `logs/go2jump/Nov29_11-37-29_jump-gpu100-launch-20261129-a/model_100.pt`; SHA-256 `bd8bdf47caaeb181df51190bbb42a3e053b54fe7d67681612d29507954299661`.
- Log: `/tmp/opencode/jump-exec-20261128/launch-gpu100-training.log`; run vitals retained in ignored logs.
- Result: execution PASS; no evidence of successful jumping. No extra budget authorized.

### Verification result — V5 — CPU/Warp comparison

- Commands: study helper with `--load_run Nov29_11-37-29_jump-gpu100-launch-20261129-a --checkpoint 100 --original_cfg --seed 17 --replicas 16 --device <cuda:0|cpu>` and separate output JSON files at the three default heights.
- Expectation: count qualified takeoff/apex/recovered landing with all failures retained, compare nominal outcomes to the original baseline, and verify actual saved reward coefficients and task source.
- Actual: zero scored apices/recovered landings across 96 trials, all deadline outcomes. Warp accepted 6/6/6 triggers, confirmed 0/0/0 flights; CPU accepted 9/9/9, confirmed 2/2/1. No physical failure/unfinished horizon; no eligible height errors. Both new terms are present at the approved coefficients and produce nonzero values in triggered deterministic evaluation. Training and evaluation task source hashes match. Initial actor/critic tensors match baseline bit-for-bit; final tensors differ, so do not claim identical policies merely because logged launch rewards are zero.
- Logs/artifacts: `/tmp/opencode/jump-exec-20261128/launch100-eval-{warp,cpu}.{json,log}`, `launch100-summary.log`, `launch100-{parameter,initialization}-comparison.log`.
- Result: measurement wiring PASS; behavioral goal FAIL; the prediction of qualifying apices is unsupported at this budget. Suspected readiness/trigger exposure bottleneck requires an explicit diagnostic, not an automatic reward or lifecycle change. See [launch experiment report](supplements/jump_controller/LAUNCH_REPORT.md).

## Exec — 2026-11-29 — phase edit (V6 — readiness reward and 100-iteration trial)

User approved implementing Extra 2 with progress weight **1.0** and completion
bonus **5.0**, then a fresh **100-iteration** trial using the same seed 17,
4096 Warp worlds and unchanged PPO geometry. This is an experiment in edit
phase, not the one-edit/one-test workflow phase. No relaxation of readiness,
change to launch/landing rewards, extra budget, or commit authorized.

Implementation adds separate `jump_ready_progress` and
`jump_ready_completion` discrete payments compensated for control dt. A best
hold/history and a separate completion latch reset only with their world;
constructor warm-up generates no payment, automatic triggering cannot erase a
same-substep completion, and reward readers are pure. Full readiness snaps the
normalized hold to one at the existing float-tolerant boundary.

To test the user's expected non-trivial readiness signal, add opt-in task metric
registration to the logger (empty default on BaseTask; no PPO/storage/action
change). Go2Jump exposes lifetime scalar counters for generated progress units,
first readiness completions, stable pre-trigger physics samples, accepted
triggers, finished episodes and readiness-deadline outcomes. Counters survive
world resets and are serialized per iteration under `task/`, outside rolling
episode averages. They count generated events, not reward after terminal
masking, and are not automatically per-episode success rates.

Prediction before training: progress should become nonzero as soon as there is
even one stable sample, rather than requiring a complete jump. We expect to
observe completion events if longer stable holds are learned, but do not
guarantee them or weaken thresholds to manufacture them. Compare early/late
reward and direct-count windows and subsequent trigger/flight/landing outcomes;
if progress remains zero, the instantaneous predicate still blocks shaping.
The previous trials lack direct training event counters, so do not invent a
numerical historical counter baseline. Keep readiness reward versus actual jump
success as separate claims.

### Verification result — V6 — focused readiness contracts

- Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest tests/unit_tests/test_go2jump_readiness.py tests/unit_tests/test_task_training_metrics.py tests/unit_tests/test_go2jump.py tests/unit_tests/test_go2jump_events.py -q`.
- Expectation: interrupted holds cannot farm progress, completion pays once before trigger clearing, dt compensation bounds payments at 6.0, masked resets preserve other worlds, and direct counters/logging are independent of reward windows.
- Actual: 79 passed in 2.50 s.
- Log: `/tmp/opencode/jump-exec-20261128/readiness-focused.log`.
- Result: PASS for focused contracts; full gates and actual trial pending.

### Verification result — V6 — initial style gate

- Command: touched-file `uv run --frozen ruff check` before the full gates.
- Actual: 12 F811 findings from importing fixtures into the readiness test module
  and then using their names as pytest-injected parameters. Full gates did not
  run because the sequential command stopped on lint failure.
- Fix: register the two existing fixture modules through `pytest_plugins` and
  import only the ordinary sample helper, avoiding shadowed unused imports.
- Log: `/tmp/opencode/jump-exec-20261128/readiness-ruff.log`.
- Result: initial FAIL on test fixture import style; rerun pending.

### Verification result — V6 — full implementation gates

- Commands: touched-file Ruff; `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -m pytest -q`; `... python -m pytest gym learning -q`; `... python -m pytest tests/unit_tests/test_go2jump_warp.py -q -m warp`; `uv build --wheel`; isolated wheel install/import assertions.
- Expectation: readiness bookkeeping and optional direct telemetry preserve old tasks and existing jump contracts.
- Actual: **444 unit passed / 105 deselected; 52 colocated passed / 9 skipped / 1 deselected; 1 actual Warp passed**. Touched lint, wheel build and isolated reward/config/metric imports pass. Existing unrelated global lint remains out of scope.
- Logs: `/tmp/opencode/jump-exec-20261128/readiness-{ruff-rerun,unit,colocated,warp,build,wheel,wheel-import}.log`.
- Result: PASS for implementation gates, not learned quality.

### Verification result — V6 — readiness wiring smoke

- Command: study helper with current configs and two-update checkpoint `Nov28_19-50-33_jump-cpu-smoke-20261128-b`, `--checkpoint 2 --device cpu --seed 17 --replicas 4` at default heights.
- Actual: all four worlds achieved readiness once at each height, completion return 20 per case and progress return 3.7333; final best fractions all one. Evaluator reset warm-up can consume some progress before its measured return window, so its readiness return need not equal exactly 6 per world. No flight/apex/landing followed; all event deadlines.
- Log/artifact: `/tmp/opencode/jump-exec-20261128/readiness-eval-smoke.{log,json}`.
- Result: PASS for real payment wiring; reset-window limitation recorded, no trained jump claim.

### Verification result — V6 — approved training trial

- Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen scripts/train.py --task go2jump --backend mujoco --device cuda:0 --num_envs 4096 --max_iterations 100 --save_interval 100 --headless --disable_wandb --seed 17 --run_name jump-gpu100-readiness-20261129-a`.
- Expectation: nonzero partial readiness signal and potentially completed holds, measured directly rather than inferred from rounded reward output. No threshold change or extra budget authorized.
- Actual: 100 updates/finite vitals records. Generated progress 18.0167 units, 867 stable pre-trigger physics samples, **zero readiness completions and zero accepted triggers**, 63,363 finished episodes and 60,645 readiness deadlines. Progress rate peaks at 0.005379 and ends 0.00008251; first-ten/last-ten means 0.0009974/0.0001568, not evidence of growing readiness. All completion/launch/apex/landing rates remain zero. No capacity warnings/NaNs. Direct counts establish the missing trigger exposure; cumulative progress alone is not learning success.
- Artifact: `logs/go2jump/Nov29_12-10-26_jump-gpu100-readiness-20261129-a/model_100.pt`; SHA-256 `cd3c92187dff7fbee7216649e94a56547bf6241e26eec66a50f8782cf1cc9004`.
- Logs: `/tmp/opencode/jump-exec-20261128/readiness-gpu100-training.log`, `readiness100-training-summary.log` and ignored run vitals. The prior interrupted assistant response did not restart the run.
- Result: execution/nonzero-progress wiring PASS; meaningful full readiness under stochastic training FAIL at the approved budget.

### Verification result — V6 — final checkpoint evaluation

- Commands: helper with `--load_run Nov29_12-10-26_jump-gpu100-readiness-20261129-a --checkpoint 100 --original_cfg --seed 17 --replicas 16 --device <cuda:0|cpu>`, heights 0.45/0.55/0.65 m.
- Actual: Warp readiness/trigger counts 10/10/9, CPU 10/12/12, versus launch-only 6/6/6 and 9/9/9. Nominal deterministic trigger acceptance improves to 29/48 and 34/48, but all 96 trials still deadline with zero scored apices/recovered landings. Confirmed flights Warp 2/4/1 and CPU 2/3/5; no physical failures/unfinished horizons. No eligible height error. Training/evaluation task hashes match. This is a single-seed matched-goal nominal probe, not robust improvement or backend parity.
- Logs/artifacts: `/tmp/opencode/jump-exec-20261128/readiness100-eval-{warp,cpu}.{log,json}`, `readiness100-evaluation-summary.log`.
- Result: mixed readiness result (better deterministic acceptance, zero training completions); jump goal FAIL. See [readiness report](supplements/jump_controller/READINESS_REPORT.md). Budget exhausted; no further edits to behavior/training, archive or commit without user direction.

Final comparison check: all nine initial actor tensors and six initial critic
tensors match the launch-only run bit-for-bit (log:
`/tmp/opencode/jump-exec-20261128/readiness100-initialization-comparison.log`).
This does not establish statistical significance. `git diff --check` passes;
plan and new report remain below the project's 100 KB per-file ceiling.

## Exec — 2026-11-29 — phase edit (V7 — fresh 600-iteration readiness test)

After reviewing V6, the user requested 600 iterations and explicitly selected
**Edit: fresh 600**, not resumption or 600 additional iterations. No reward,
threshold, observation, controller, noise, PPO geometry or readiness-guard change
is authorized. Use seed 17, 4096 Warp worlds, rollout 65536 (16 control steps per
world), batch 32768, max 24 gradient steps, control/physics 50/200 Hz, W&B off,
save every 100. Select checkpoint 600 for the final study before seeing scores.

Preflight: existing session dirt preserved (product 27 entries/ahead 4;
workspace config 14 entries/ahead 3); product HEAD
`41e70bff5d0bb6a9917f4a3deef527c6f5e0f45f`, CORL unchanged, GPU idle. No new
source change since V6's passing CPU/Warp/package gates. Current CLI help
confirms flags. Task hash remains
`216283bd056f46b9b9ec3506cee7b7caad52c31d760a63e386900b70df864481`;
config hash `db54006a44e55300fe054223bc6fbf87898ec48e61864d1c80c2b9e619758a64`.

Prediction/hypothesis: extra optimization may increase stable holds and expose
the launch phase, but the instantaneous-predicate bottleneck may persist.
Primary evidence is direct first-readiness completions and accepted triggers,
not merely increasing cumulative partial progress. Compare equal-budget
iteration windows 1–100 and 501–600 using counter differences and per-world-step
event rates, keeping startup caveats. Zero completions/triggers throughout 600
would reject adequate readiness learning at this budget. No numerical jump
reliability threshold or further budget is implied.

After the run, evaluate checkpoint 600 on CPU and Warp with saved configs,
seed 17, 16 nominal replicas per height 0.45/0.55/0.65 m, all outcomes included.
Compare to V6 checkpoint 100 without selecting favorable intermediate policies.
Retain raw training, checkpoints and vitals under ignored/local evidence paths;
put detailed findings in a separate supplement to preserve the plan size cap.

Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen scripts/train.py --task go2jump --backend mujoco --device cuda:0 --num_envs 4096 --max_iterations 600 --save_interval 100 --headless --disable_wandb --seed 17 --run_name jump-gpu600-readiness-20261129-a`.

Log: `/tmp/opencode/jump-exec-20261128/readiness-gpu600-training.log`.

### Verification result — V7 training and final evaluation

- Command: the fresh 600-iteration command above; then the existing checkpoint
  evaluator with `--load_run Nov29_12-57-20_jump-gpu600-readiness-20261129-a
  --checkpoint 600 --original_cfg --seed 17 --replicas 16`, separately on
  `--device cuda:0` and `--device cpu`.
- Expectation: increased complete readiness/accepted triggers, not merely
  cumulative progress; evaluate all nominal trials without selecting another
  checkpoint or changing thresholds.
- Actual: 600 finite vitals records; identical initial networks to V6 and
  unchanged source/config hashes. First readiness completion at iteration 199,
  first trigger 209. First/last 100 completions 0/22,309; triggers 0/18,766.
  Logged mean readiness completion rate rises 0→0.827817. Final totals 77,624
  completions and 57,577 triggers. No capacity/NaN/traceback warning.
- Evaluation: accepted 48/48 on each backend, versus V6's 29/48 Warp and 34/48
  CPU. Zero scored apices on both. Warp: no flight, all 48 deadline; CPU: one
  confirmed flight/recovered landing at 0.65 m and 47 deadline. The recovered
  landing has no eligible apex and is not target-height-qualified success.
  No readiness/physical failures or unfinished horizons. Height errors null.
- Logs: evidence prefix `/tmp/opencode/jump-exec-20261128/readiness600-`,
  training log above; full protocol, hashes, window table and reproduction in
  [600-iteration report](supplements/jump_controller/READINESS_600_REPORT.md).
- Result: **PASS** requested readiness-improvement experiment; **NOT
  ESTABLISHED** height-controlled jumping. V6 code gates remain applicable
  because no training/evaluation behavior changed. No further run or commit.

## Exec — 2026-11-29 — phase edit (V8 — paired checkpoint-600 fine-tuning)

User approved two **100-additional-update** forks of V7 checkpoint 600: control
readiness weights 1/5 versus half 0.5/2.5, both iterations 601–700, seed 17,
4096 Warp worlds and otherwise unchanged settings. Restore actor, critic and
both optimizers; new simulator/RNG state is not an exact trajectory continuation.
No task defaults, physics, guard, launch reward or PPO update changes.

The existing Exec entries are the requested training curriculum: V2 initial
weights/results, V4/V5 launch addition/results, V6 readiness addition/results,
V7 longer unchanged training/results. Do **not** duplicate that history. Append
this checkpoint-based tuning and its results here; detailed protocol/commands
and branch metadata go to
[paired fine-tuning report](supplements/jump_controller/FINETUNE_REPORT.md).
Keep the active plan below 100 KB. No extra training or commit is authorized.

### Verification result — V8 preflight

Focused launcher/evaluator/original-config tests: **18 passed**; touched Ruff
passed. CPU `finetune_readiness.py --branch half --device cpu --num_envs 2
--prepare-only --run_name jump-finetune-half-cpucheck-20261129-a` expected exact
restored state/config, but failed on the derived runtime `push_interval` key.
No updates ran. Log: `/tmp/opencode/jump-exec-20261128/finetune-half-prepare.log`.
Correct the study helper's explicit expected derived field; do not change task
configuration or relax comparison of arbitrary fields. Rerun pending.
The first rerun stopped on a test-only wrong interval expectation (300 versus
the actual 250 control steps); 12 passed/1 failed, no setup/update executed.
Correct that assertion and rerun; log `finetune-focused-rerun.log` in the same
evidence directory. The helper's derived-field calculation was correct.
Rerun **PASS**: 13 focused, 457 default, 52 colocated and 1 real Warp test;
touched Ruff/build passed. CPU prepare-only verified all four restored state
trees, half weights and snapshot round-trip; no updates. Commands/logs and LR
alignment are in the V8 report. The approved paired runs can now proceed.

### Verification result — V8 paired training/evaluation

Command/expectation: V8 report's fixed paired protocol; test launch improvement.
Actual: 100 new updates each, then 96 nominal trials each; all accepted, zero
apices. Half weights reduced training triggers without consistent launch benefit.
Execution/provenance **PASS**; improvement hypothesis unsupported. Early empty
episode averages and full results/logs are documented in the V8 report. Budget
exhausted; no further training, archive or commit authorized.

## Exec continuation

[Exec V9 onward](supplements/jump_controller/EXEC_CONTINUED.md).
