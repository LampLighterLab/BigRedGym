# Execution history — archived 2026-11-20

Historical snapshot of the plan and execution checkpoints before completion.
Status statements below describe their time of writing, not current status.
Relative path references retain their original `docs/plans/` base.
See the [completed plan](../../intervention_testing_plan.md) for the final outcome.

Goal: Reproducible headless Go2Trot intervention experiments with interchangeable artifacts and models.
Status: MJX float32 default approved, implemented and regression validated; awaiting review, not archived or committed — 2026-11-20.
Active phase: trial — user selected one matched deterministic-policy evaluation and verification.
Open questions: Accept measured limitations below; no task-completion or commit approval requested implicitly.

## 1. Goal

### 1.a. Goal statements
- Provide a reusable intervention library and reproducible headless evaluation script for Go2Trot joint-target actions.
- Support working max_Q, nearest-feasible Q threshold, sequential-rejection Q threshold, CBF, and MPPI methods.
- Allow experiments with user-selected policies, Q artifacts, dynamics models, barriers, and objectives.

### 1.b. Success criteria
- Every intervention method runs end-to-end with at least one compatible, documented artifact/model combination.
- Controlled comparisons report task performance, constraint violations, intervention frequency/magnitude, and computation cost.
- Experiments record inputs, settings, and randomness sufficiently for repeatable comparisons, with numerical nondeterminism disclosed.

### 1.c. Constraints
- Consume existing policies and Q artifacts; training them is outside scope.
- Permit alternative model fidelities without presuming which fidelity/performance tradeoff works best.
- Reject incompatible inputs and expose failures; empirical improvements are not safety guarantees.

### 1.d. Questions and status
- **Answered:** Initial scope is headless Go2Trot joint-target intervention, with all methods operational.
- **Answered:** Model and objective choices remain experimental; concrete implementations are required, not interfaces alone.
- **Open:** Which initial CBF/MPPI model and objective combinations and compatible dependency versions will be supported?

The approved architecture uses Warp/pytorch-mppi for single-environment MPPI and MJX/Optax Adam soft penalties for CBF. Plain/Q/CBF are batch-first. Height, angular-velocity, and contact-force Q artifacts are in scope; future observation schemas require registered builders. No QP/SQP implementation or hardware deployment is included.

Approved architecture and execution detail currently reside in the workspace supplement at `.opencode/workspace/plans/intervention_testing_architecture_plan.md` (workspace-relative). Consolidation into this product plan is part of execution. The optional `intervention` extra is approved subject to the dependency gate. No new todos or commits without user approval. The executor owns code edits and test audits; any delegation requires resolving the user's requested `opencode-go/dp v4.1 flash` model rather than substituting a model silently.

Dependency evidence: [compatibility research](intervention_testing_compatibility.md). Prior investigations do not establish compatibility with the current product lock.

## Exec — 2026-11-19 — phase edit (V1..V3)

Fresh implementation start. User approved proceeding on dirty product and workspace trees. Baseline snapshots: `/tmp/opencode/intervention-exec-20261119/baseline-product.txt` and `baseline-workspace.txt`; HEAD values stored alongside them. Preserve existing report moves and workspace edits. Product branch: `bh574/final/dev/offline_RL`, zero unpushed commits; workspace branch: `course/MAE5110/BigRedGym`, three unpushed commits. CORL submodule aligned.

- V1: Dependency gate and portable contract checks.
- V2: Runtime export audit and GPU prediction/composition checks.
- V3: Functional/controller performance and final regression gates.

Dependency resolution begins in disposable storage; product dependencies and environment remain unchanged until the gate is reviewed.

### Verification result — V1 (dependency preflight)

- Command: `uv pip compile --python-version 3.11 --constraint /tmp/opencode/intervention-exec-20261119/all-locked-constraints.txt /tmp/opencode/intervention-exec-20261119/requirements.in --output-file /tmp/opencode/intervention-exec-20261119/resolved-all-pins.txt`.
- Expectation: resolve released MPPI/Optax/JAX/MJX dependencies without changing existing registry package versions.
- Actual: PASS, constrained resolution succeeded; new dependencies include JAX 0.9.2, Optax 0.2.9, mujoco-mjx 3.11.0, pytorch-mppi 0.9.1. Existing registry pins were constrained, including CUDA libraries. This is a Linux Python 3.11 probe, not yet the universal product lock.
- Logs: `/tmp/opencode/intervention-exec-20261119/all-pins-resolution.log`; input requirements and constraints alongside it.
- Harness correction: initial scratch-generation command used system `python3`, which lacks tomllib. Re-ran using product `.venv/bin/python` (3.11.18). No product dependency change resulted.

### Verification result — V1 (isolated installation and GPU coexistence)

- Command: `uv pip sync --python /tmp/opencode/intervention-exec-20261119/env/bin/python /tmp/opencode/intervention-exec-20261119/resolved-all-pins.txt`, then a Python stdin smoke with `XLA_PYTHON_CLIENT_PREALLOCATE=false` importing Torch/JAX/Optax/MJX/mujoco-warp/MPPI, executing one jitted Adam update on CUDA data and returning it to Torch through DLPack, and initializing Warp CUDA.
- Expectation: installation succeeds; GPU frameworks coexist and the computed action remains finite and device-resident.
- Actual: PASS. Torch 2.13.0+cu130, JAX 0.9.2, MuJoCo 3.11.0, Warp 1.16.0; JAX CudaDevice(0), RTX 5090. This does not establish robot-model or controller correctness, zero transfers, or timing.
- Logs: `/tmp/opencode/intervention-exec-20261119/install.log`, `coexistence.log`.
- Product `pyproject.toml`, `uv.lock`, and `.venv` remain unchanged.

### V2 export audit — approval gate

Source inspection confirms `learning/offline/fixed_state_variance.py:WarpInsertionSnapshot` restricts capture to 1024 worlds (lines 68–70), copies native private integration/model fields (lines 86–104), and is unsuitable as the arbitrary-B public export API. `gym/envs/base/mujoco_warp_backend.py` holds native qpos/qvel and realized mass/inertia/friction tensors privately; `set_link_mass_scale` also updates derived model constants using `mjw.set_const`. A base `_mjm` copy alone cannot represent randomized worlds.

Approved narrow scope amendment (user approval received 2026-11-19):

- New `gym/envs/base/mujoco_prediction.py`: typed `MuJocoPredictionDescription` and `MuJocoPredictionSnapshot` structures for explicitly supported native state/model parameters and mappings. No reflective inventory of every backend attribute.
- Modify `gym/envs/base/mujoco_backend_base.py`: `describe_prediction_model() -> MuJocoPredictionDescription`, a build-time owned model copy plus native/canonical mappings and explicit capabilities.
- Modify `gym/envs/base/mujoco_warp_backend.py`: `capture_prediction_state(env_ids: torch.Tensor) -> MuJocoPredictionSnapshot`, owned GPU snapshots for selected worlds, including integration state and realized model parameters required to reproduce prediction. No writes, forwards, resets, or host tensor copies in capture. Model descriptions distinguish static structure from live randomized parameters.
- Task history, PD gains, action scales, and command/phase remain in the intervention Go2Trot adapter, not the physics backend export.
- Add `tests/unit_tests/test_mujoco_prediction_export.py`: snapshot ownership, selected-world ordering, distinct realized parameters, partial-reset refresh, no evaluator mutation, and one-step reproduction through the prediction adapter. The supported export is matched-prediction state, not a claim of bit-identical replay.

No CPU/VSim native-export implementation or SimBackend-wide abstract-method change is included. Existing backend step/reset behavior stays unchanged. The intervention adapter will reject unsupported export backends explicitly.

### Verification result — V2 (native export)

- Command: `uv run --frozen python -m pytest tests/unit_tests/test_mujoco_prediction_export.py tests/unit_tests/test_backend_contract.py -q -m 'not vsim'`.
- Expectation: selected/replicated worlds are captured without mutation; snapshots own storage; reset state and randomized parameters are current; a native consumer reproduces one step.
- Actual: PASS, 16 passed / 6 deselected. Includes CPU static-model ownership and Warp capture plus a separate-world randomized pendulum oracle. Full Go2Trot adapter/history parity remains pending.
- Log: `/tmp/opencode/intervention-exec-20261119/export-contract-tests.log`.
- Earlier focused run: `uv run --frozen python -m pytest tests/unit_tests/test_mujoco_prediction_export.py -q -m 'not vsim'`, PASS, 3 passed before the randomized native consumer test was added; `export-tests.log` alongside the later log.

### Verification result — V2 (backend regression)

- Command: `uv run --frozen python -m pytest -q -m warp`.
- Expectation: existing GPU backend contracts remain valid.
- Actual: PASS, 35 passed / 400 deselected, 18 existing MULTICCD unsupported-pair warnings.
- Log: `/tmp/opencode/intervention-exec-20261119/warp-suite.log`.
- Command: `uv run --frozen python -m pytest -q`.
- Expectation: portable cross-cutting regressions remain valid.
- Actual: PASS, 335 passed / 100 deselected.
- Log: `/tmp/opencode/intervention-exec-20261119/default-suite.log`.

### Verification result — V1 (lint gate)

- Command: `uv run --frozen ruff check .`.
- Expectation: repository-wide lint passes.
- Actual: FAIL, 64 errors confined to untouched investigation scripts under `docs/plans/supplements/gpu_qp/scripts/` and `gpu_unconstrained/scripts/`. No unrelated cleanup performed.
- Log: `/tmp/opencode/intervention-exec-20261119/ruff.log`; structured inventory `ruff.json`.
- Command: `uv run --frozen ruff check gym/envs/base/mujoco_prediction.py gym/envs/base/mujoco_backend_base.py gym/envs/base/mujoco_warp_backend.py tests/unit_tests/test_mujoco_prediction_export.py`.
- Actual: PASS for the backend-export change. New intervention contracts are verified separately below.

### Verification result — V1 (initial semantic contracts)

- Command: `uv run --frozen python -m pytest learning/intervention -q`.
- Expectation: fail unknown observation builders, semantic mismatches, unsupported batches/derivatives, and incorrect control-interval composition.
- Actual: PASS, 3 tests. `uv run --frozen ruff check learning/intervention` also passed after formatting touched files.
- Log: `/tmp/opencode/intervention-exec-20261119/spec-tests.log`.
- Implemented: versioned field/action/state/observation/dynamics identities, registered observation-builder resolution, and prediction compatibility validation in `learning/intervention/helpers/specs.py`. These contracts are not yet wired to artifact loaders or controllers.

### Execution checkpoint

Dependency preflight, approved native export, and initial semantic contracts are implemented/checked. Plan consolidation, actual Go2Trot model/observation adapters, artifact wrappers, controllers, tester, product extra/lock integration, full functional gates, and remaining documentation are still pending. No commits, new todos, or subagents. Full lint remains blocked on untouched investigation scripts; request approval before broadening edits to them rather than silently ignoring the gate.

### Edit continuation — 2026-11-19

User instructed leaving investigation-script lint failures recorded and continuing edit. Added the common batched controller API, plain controller, all three Q selectors, stable-ID Gaussian streams, legacy observation/action binding and all three Q loaders, frozen PPO wrapper, soft-penalty objective, and supplied-forward-gradient Optax Adam. These are not yet an end-to-end robot controller: task adapters, model integration, JAX artifact conversion, MPPI/CBF controller wiring, and tester remain pending. Invalid Q rows explicitly return a false finite flag and NaN action, to be rejected by the tester; Adam's numerical fallback is nominal, not guaranteed feasible or safe.

### Verification result — V1 (controller and artifact unit gates)

- Command: `uv run --frozen python -m pytest learning/intervention -q`.
- Expectation: batched selection equals independent rows, permutation preserves stable-ID streams, partial resets affect only selected streams, current policy/Q observations can differ, artifact normalization is unchanged.
- Actual: PASS, first 12 tests after controller implementation, then 16 after artifact wrappers. All three Q formats match their existing loaders. Policy-hash override is explicit and recorded; timing/scales mismatches reject.
- Logs: `/tmp/opencode/intervention-exec-20261119/controller-tests.log`, `artifact-controller-tests.log`.
- Formatting/check: `uv run --frozen ruff format learning/intervention` and `uv run --frozen ruff check learning/intervention`, PASS.

### Verification result — V1/V2 (supplied-gradient Adam)

- Environment: isolated dependency-preflight environment; installed pytest 9.1.1 there to run tests (`scratch-pytest-install.log`). Product environment unchanged.
- Initial full intervention-suite collection in that minimal environment FAILED because existing `learning.algorithms` imports require `tensordict`, which is not in its dependency-only preflight installation (`adam-tests.log`). No product source workaround made.
- Command: `XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=. /tmp/opencode/intervention-exec-20261119/env/bin/python -m pytest learning/intervention/test_objectives.py learning/intervention/test_solvers.py -q -m 'not vsim'`.
- Expectation: correct closed-set signs, stable extreme softplus, forward gradient vs finite difference, exact independent Adam updates, per-row numerical failure isolation, GPU output placement.
- Actual: PASS, 4 tests; no real MJX/model timing or zero-transfer claim.
- Log: `/tmp/opencode/intervention-exec-20261119/adam-focused-tests.log`.
- Command: `uv run --frozen python -m pytest learning -q`.
- Actual: PASS, 24 passed / 2 optional-dependency skips / 1 GPU test deselected. Skips are not JAX evidence; the isolated run above supplies that narrow evidence.
- Log: `/tmp/opencode/intervention-exec-20261119/learning-suite.log`.

### Dependency lock gate — blocked

Added the proposed optional `intervention` requirements to `pyproject.toml`; `uv lock` FAILED with `Distribution not found at: .../thirdparty/unitree_sdk2_python`. Directory discovery also confirms the configured licensed VSim wheel is absent. Neither optional source was fetched, fabricated, or removed. `uv.lock` and the product environment remain unchanged. The pending pyproject edit is not yet a usable frozen installation and must not be committed as a completed dependency change. Log: `/tmp/opencode/intervention-exec-20261119/product-lock.log`. Resolve local-source availability or approve a scoped dependency-source amendment before completing this gate.

### Approved dependency amendment — separate simulation project

User approved option 1: a separate simulation-only environment, excluding VSim
and Unitree. Implemented `environments/simulation/{pyproject.toml,uv.lock,README.md,check_gpu.py}`.
It installs Q2 editable as a path dependency with the `gpu` extra, plus released
MPPI/JAX/MJX/Optax. Target is Linux x86_64/NVIDIA/Python 3.11; not a uv workspace.
The superseded root-extra edit was stashed alone with message
`intervention: superseded root extra, simulation project approved`; root manifest
and lock match HEAD, with no change to the root environment. Do not reapply that
superseded stash as part of this plan.

The initial separate resolution selected newer shared packages. Aligned all
shared registry versions with the root lock before final verification; local
constraints additionally retain core Torch/physics/CUDA and base runtime pins.
An intermediate audit caught three newly introduced transitive packages still
on newer versions (importlib-metadata, orjson, sentry-sdk); those were aligned too.
Final audit passes: no shared-version differences, no `gym` distribution,
`vlearn`, or `unitree-sdk2py`, and generated lock below 100 KiB. Q2's own `gym`
Python namespace remains present. Setup README and environment skill updated.

### Verification result — V1/V2 (separate simulation environment)

- Commands: `uv lock --project environments/simulation`, then
  `uv sync --project environments/simulation --frozen`. Initial fresh environment
  and subsequent aligned frozen sync PASS. Logs: `simulation-lock.log`,
  `simulation-sync.log`, `simulation-align-lock.log`, `simulation-final-sync.log`
  under `/tmp/opencode/intervention-exec-20261119/`.
- GPU smoke command: `XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation --frozen python environments/simulation/check_gpu.py`.
  Expectation: same-process Torch/JAX/Warp/MJX/MPPI loading and compiled Optax
  GPU update with DLPack handoff, no CPU fallback. Actual: PASS on RTX 5090.
  Log: `simulation-final-smoke.log`. This is not zero-transfer or robot fidelity evidence.
- Focused intervention gate: 20 passed, including GPU Adam (`simulation-intervention-tests.log`).
- Sequential suites before final transitive alignment: default 335 passed /
  100 deselected; gym 28 passed; learning 26 passed / 1 GPU deselected;
  Warp 35 passed / 400 deselected. Logs: `simulation-{default,gym,learning,warp}-suite.log`.
- Final combined command after all alignment:
  `XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation --frozen python -m pytest tests/unit_tests gym learning -q -m 'not vsim and not unitree'`.
  Expectation: portable and Warp tests plus all intervention tests, with only
  licensed/hardware cases excluded. Actual: PASS, 425 passed / 65 deselected,
  18 existing MULTICCD warnings. Log: `simulation-final-tests.log`.
- Smoke script Ruff formatting/check PASS. Existing unrelated full-repo lint
  failures remain recorded, not edited. No commits or new todos.

Dependency installation is now unblocked through this explicit simulation
project; replace proposed root `--extra intervention` commands with
`--project environments/simulation --frozen`. End-to-end controller/model/tester
implementation and functional V3 evidence are still pending. Active phase: edit.

### Approved design retained with product documentation

The approved Phase 2–4 architecture, contracts, control flow and execution steps
are preserved in [approved_architecture.md](supplements/intervention_testing/approved_architecture.md),
copied unchanged from the workspace planning supplement. Its historical Phase 5
draft label is superseded by the user's execution approval and amendments in this
plan. The workspace source remains intact. The separate simulation project
supersedes the proposed root `intervention` extra; no QP/SQP is being implemented.

### Verification result — V2 (converters and real prediction adapters)

- Command: `XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation --frozen python -m pytest learning/intervention/test_jax_artifacts.py -q`.
  Expectation: all three Q formats and normalized/unnormalized actors agree with
  Torch values and derivatives; unknown layers fail. Actual: PASS, 6 tests.
  Log: `/tmp/opencode/intervention-exec-20261119/jax-artifact-tests.log`.
- Command: `XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation --frozen python -m pytest tests/unit_tests/test_intervention_prediction.py -q -m warp`.
  Expectation: owned Warp prediction worlds leave evaluator untouched, reproduce
  native one-step behavior, preserve history; MJX batches randomized parameters
  and matches smooth forward finite differences. Actual: PASS, 2 tests, 87.65 s.
  Log: `go2-model-tests.log` under the same scratch root. The first run failed on
  JAX's removed `experimental.enable_x64`; corrected to `jax.enable_x64(True)`.
  Collision exclusions remain explicit; this is not a full-fall parity guarantee.
- Command: `uv run --project environments/simulation --frozen python -m pytest learning/intervention/test_mppi.py -q`.
  Expectation: released-library integration, owned RNG, warmup/reset reproducibility,
  B>1 rejection. Actual: PASS, 1 analytic test; first run corrected a test-fixture
  unpacking error. Log: `mppi-contract-tests.log`.

### Verification result — V3 (initial real-artifact controller smoke)

- Command pattern: `XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation --frozen python scripts/test_intervention.py --method METHOD --policy logs/go2trot/Nov10_10-36-22_gpu-final-600-trot-hist-20261110/model_600.pt --q-artifact /tmp/opencode/height-q-exp-20261110-final-0p05-fair-v1/100pct --threshold=-5 --batch-size B --steps 3 --mppi-samples 16 --mppi-horizon 2 --mppi-proposals 2 --output /tmp/opencode/intervention-exec-20261119/METHOD-smoke`.
  Plain omitted the threshold/MPPI options. B=2 for plain and Q methods; B=1 for
  MPPI/CBF. Expectation: all six modes run with finite actions and result/provenance
  records. Actual: PASS, zero numerical failures. Per-mode logs and result dirs
  use the method name under the scratch root.
- Initial plain build rejected config-decimal scales against artifact float32
  scales. Adapter now binds actual runtime tensors (no relaxed compatibility
  check); repeated smoke passed.
- These are functional smoke tests, not tuning/efficacy or robust latency evidence.
  Longer timing, batched CBF, independent repeatability, profiling and final
  regression gates remain in progress. No commits or new todos.

### Verification result — V1/V2 (final regression and build)

- Command: `XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation --frozen python -m pytest tests/unit_tests gym learning -q -m 'not vsim and not unitree'`.
  Expectation: portable, Warp, artifact conversion, prediction, controller and
  runner tests pass, including numerical failure handling and partial resets.
  Actual: PASS, **441 passed, 65 deselected**, 18 existing MULTICCD warnings.
  Log: `/tmp/opencode/intervention-exec-20261119/final-regression-suite.log`.
- Command: `uv build --no-sources --out-dir /tmp/opencode/intervention-exec-20261119/dist-final`.
  Expectation: build wheel and source distribution without optional local sources.
  Actual: PASS. Log: `final-package-build.log` in the same scratch directory.
- Scoped Ruff, `git diff --check`, unchanged root manifest/lock and new-file
  size/ignore audits PASS. Whole-repository Ruff remains FAIL with the same 64
  pre-session investigation-script findings, left untouched by user direction;
  machine-readable inventory: `final-ruff.json`. No lint waiver is disguised as
  a clean repository-wide pass.

### Verification result — V3 (functional, timing and transfer boundaries)

Exact commands, artifact paths, configurations and profiling helper are retained
in [validation.md](supplements/intervention_testing/validation.md).

- All six modes run; non-MPPI batches are exercised, including real CBF B=3.
  All three Q formats pass Torch/JAX parity and real CBF loading/decision smoke.
  MPPI rejects B>1. Functional expectations PASS; usefulness/safety is not claimed.
- Default MPPI K=64/H=4: 30 decisions, max 43.32 ms. Two-update CBF:
  100 decisions, max 55.29 ms, three above 50 ms: **maximum-50-ms target FAIL**.
  One-update CBF, seeds 17 and 23, 100 decisions each, with
  `--adam-updates 1 --require-latency-ms 50`: measured gates PASS, maxima
  33.19 and 34.36 ms. Default remains two updates; this is a configurable
  latency/optimization tradeoff, not a guaranteed hardware deadline.
  Logs: `cbf-one-update-{17,23}.log`, `cbf-reuse-timing.log`, `mppi-timing.log`.
- Warmed Nsight decision ranges show small host transfers: MPPI 640 B HtoD /
  64 B DtoH; CBF 5 B DtoH. Strict zero-transfer expectation FAIL; GPU numerical
  computation is supported, not a host-transfer-free claim. Traces and SQL
  summaries are described in the validation report. Initial range-triggered
  capture produced no report; corrected direct-interpreter capture succeeded.
- Independent seeded GPU max-Q runs retain identical selected indices but differ
  in action components by up to 1.74e-5: exact replay FAIL. CPU runner and sampling
  unit oracles pass exact repeatability. Recorded in `repeatability-audit.json`.

### Review checkpoint — edit phase retained

Implementation, user guide, test catalog, applicable skills and journal are
updated. Dependency and native-export gates are resolved within approved scope.
Measured limitations above remain explicit. No commits, new todos, automatic
phase switch, task-completion status or archive operation have been performed.

## Exec — 2026-11-19 — phase trial (V3)

User approved one profiling trial. Added an isolated diagnostic harness,
`supplements/intervention_testing/profile_cbf.py`, without modifying production
controller code. It times warmed production actions, captures, conversion,
individual objective/gradient and Adam/check stages, final residual evaluation
and output exchange. Attribution executables are explicitly precompiled; the
production JIT cache size is observed. A split/production action parity check
guards the diagnostic decomposition. Results are not a matched historical-state
comparison; split-stage synchronization/fusion differences are explicitly labeled.

### Verification result — V3 (trial profiling preflight)

- Command: `uv run --project environments/simulation --frozen ruff format docs/plans/supplements/intervention_testing/profile_cbf.py && uv run --project environments/simulation --frozen ruff check docs/plans/supplements/intervention_testing/profile_cbf.py`, followed conditionally by the profiling command.
- Expectation: harness passes lint and profiles three B=1 states with ten repeats,
  two Adam updates, seed 17 and the previously validated height Q/checkpoint.
- Actual: FAIL at lint: `E501 Line too long (90 > 88)` on the diagnostic warning
  string (line 182 after formatting). The chained GPU profiling run never started;
  no timing results or profiling log were produced. Error is in tool output.
- Proposed fix: wrap the string expression, then rerun the same trial. Stopped
  for approval rather than performing another edit/run in this trial.

### Verification result — V3 (approved profiling retry)

- User approved the formatting fix and one rerun; active phase remains trial.
- Command: `XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation --frozen python docs/plans/supplements/intervention_testing/profile_cbf.py --output /tmp/opencode/intervention-exec-20261119/cbf-stage-trial --repeats 10 --method cbf --policy logs/go2trot/Nov10_10-36-22_gpu-final-600-trot-hist-20261110/model_600.pt --q-artifact /tmp/opencode/height-q-exp-20261110-final-0p05-fair-v1/100pct --threshold=-5 --seed 17 --steps 3 --adam-updates 2`.
- Expectation: three warmed B=1 states, ten repeats per stage, production/split
  action parity, stable production JIT cache, no production controller edits.
- Actual: PASS; lint passes, all three split actions match exactly. Production
  solve cache remains 1 before/after every measured state. Whole-action medians
  14.93–15.10 ms, excluding separately timed native capture (0.227–0.229 ms).
  Input exchange/conversion 2.29–2.40 ms; each objective/gradient 5.43–5.63 ms;
  each isolated Adam/check call 0.23–0.47 ms; final residuals 1.78–2.03 ms.
- Log: `/tmp/opencode/intervention-exec-20261119/cbf-stage-trial.log`;
  raw measurements: `cbf-stage-trial/stage-profile.json` under that scratch root.
  Instrumented runner summary latency is invalid as a performance benchmark.
- Limits: only the first three trajectory states, not the later slow states or
  matched historical investigation snapshots. Split-stage execution changes
  fusion and synchronization; stage times are not additive production costs.
  No evidence of repeated production tracing in this trial; no new optimization
  has been applied. Awaiting user approval before another trial or phase change.

## Exec — 2026-11-19 — phase trial (V2, V3)

User approved trying overhead reduction. First trial groups snapshot float64
casts into one JIT invocation while retaining the complete field inventory and
fresh values every decision. No parameter cache, physics change or objective
change. This is lower risk than dropping native fields or inventing reset-cache
invalidation. Extend the diagnostic harness with paired legacy/optimized
preparation and whole-action measurements on identical inputs; require exact
context/action parity. Extend the real-model test to check refreshed gains and
partial-reset state. Run one combined parity/profiling verification, then stop.

### Verification result — V2/V3 (grouped conversion trial)

- Command: `XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation --frozen python -m pytest tests/unit_tests/test_intervention_prediction.py -q -m warp`, followed conditionally by `profile_cbf.py --compare-legacy-prepare` with the prior height artifact, seed 17, B=1, three steps and ten repeats.
- Expectation: prediction/derivative checks and fresh partial-reset state pass,
  then paired legacy/optimized preparation timing with exact parity.
- Actual: FAIL, one passed / one failed. Prediction and derivative assertions
  reached the new reset check, which incorrectly supplied integer environment
  IDs to the task's boolean-mask `_reset_idx` API. Error: `where expected condition
  to be a boolean tensor, but got ... Long`. Scoped Ruff passed. A GPU timing
  warning appeared during compilation; no performance conclusion follows.
- Log: `/tmp/opencode/intervention-exec-20261119/cbf-cast-trial-tests.log`.
  The chained profiling run never started. No measured speedup claimed.
- Proposed next trial: correct only the test reset argument to a B-length boolean
  mask selecting row 1, then rerun parity and timing. Awaiting user approval.

### Verification result — V2/V3 (approved grouped-conversion retry)

- User approved correcting the test mask and rerunning the same combined trial.
- Command: `XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation --frozen python -m pytest tests/unit_tests/test_intervention_prediction.py -q -m warp`.
  Expectation: prediction, derivatives and refreshed gains/partial-reset state
  remain correct. Actual: PASS, 2 passed in 94.53 s. Log:
  `/tmp/opencode/intervention-exec-20261119/cbf-cast-trial-retry-tests.log`.
- Command: prior `profile_cbf.py` command with
  `--output /tmp/opencode/intervention-exec-20261119/cbf-cast-trial --compare-legacy-prepare`,
  keeping seed 17, three states, ten repeats and two Adam updates unchanged.
  Expectation: exact legacy/optimized prepared-context and action parity, with
  paired timing evidence. Actual: PASS. All three contexts/actions match exactly;
  production solve cache remains one entry. Preparation medians drop from
  2.24–3.05 ms to 1.21–1.32 ms. Paired whole-action medians (old → new):
  15.49 → 14.50, 15.79 → 14.34, 16.37 → 14.35 ms (about 6–12% reduction).
- Logs: `cbf-cast-trial.log` and `cbf-cast-trial/stage-profile.json` under the
  same scratch root. Only early states and fixed old/new timing order were tested;
  noise/order effects and later slow states remain uncharacterized. Instrumented
  runner summary is not a latency benchmark. No physics or optimizer change.
- Trial stopped for user review. The optimization remains uncommitted; no new
  todos, further trials, automatic phase change or completion declaration.

## Exec — 2026-11-19 — phase edit (V1..V3)

User explicitly approved edit mode. Extend paired legacy/optimized profiling to
100 trajectory states, alternating measurement order and warming both paths per
state. Retain exact input/action parity assertions and cache monitoring. Compare
later-state preparation and physics/gradient costs; report residual overhead and
latency tails without attributing differences to JIT compilation without evidence.
Then rerun regressions. No further physics/solver changes are implicit in this
validation step; no commits or new todos authorized.

### Verification result — V1..V3 (100-state paired conversion validation)

- Command: prior `profile_cbf.py` invocation, now with
  `--output /tmp/opencode/intervention-exec-20261119/cbf-cast-long --compare-legacy-prepare --repeats 5 --steps 100`,
  retaining B=1, seed 17, the height artifact, threshold -5 and two Adam updates.
  Expectation: exact legacy/optimized prepared-context and action parity across
  later states, stable compilation cache and alternating old/new timing order.
- Actual: PASS parity on all 100 states; solve cache always 1→1. Median paired
  per-state savings 1.07 ms; all 100 state medians improved. By timing order,
  savings medians are 1.06 and 1.08 ms. Preparation median-of-state-medians:
  2.27→1.32 ms. Across 500 warmed whole-action samples per path: median
  23.72→22.50 ms, p95 44.53→43.46 ms. Samples over 50 ms: 10→5; maxima
  52.28→53.18 ms. Thus a maximum-50-ms requirement is still NOT met.
- Slow state 25: objective/gradient calls 21.76 and 21.50 ms, final residuals
  6.20 ms, preparation 1.51 ms. State-dependent objective/gradient work dominates
  the tail, not repeated JIT compilation or the small Adam arithmetic. These
  stage measurements do not isolate the underlying contact/solver mechanism.
- Logs: `cbf-cast-long.log`, `cbf-cast-long/stage-profile.json` and derived
  `cbf-cast-long/comparison-summary.json` under the scratch root. Whole-action
  samples exclude separately timed capture; instrumented runner summary remains
  unsuitable for latency claims. Repeats share one 100-state trajectory.
- Regression command: `XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation --frozen python -m pytest tests/unit_tests gym learning -q -m 'not vsim and not unitree'`.
  Expectation: no regressions from grouped conversion. Actual: PASS, 441 passed,
  65 deselected, 18 existing warnings, 120.36 s. Log: `post-cast-regression.log`.
  Scoped Ruff also passes. No physics/solver modification, commit or new todo.

## Exec — 2026-11-19 — phase edit (V3 disposable physics probe)

Current whole-controller and physics-stage timing tables are consolidated in
[current_performance.md](supplements/intervention_testing/current_performance.md).
The proposed batched height/contact comparison awaits agreement on policy,
threshold calibration, batch sizes and evaluation geometry; no comparison runs
have been launched.

User requested a removable probe with no lasting runtime changes. All executable
instrumentation and captured inputs/traces live under
`/tmp/opencode/cbf-physics-probe-20261119/`, not the product tree. A process-local
controller hook selects trajectory states 0, 8 and 25, compares production and
split MJX forward stages, measures full objective/gradient versus primal physics,
and checks actions before/after probing. The hook restores in `finally`; source
hashes before/after include intervention Python files, tester and MJX forward/
solver sources. No installed package files or production code are edited.

Nsight captures warmed per-stage NVTX ranges. Split-stage timings are diagnostic,
not additive production costs; instrumented runner latency is invalid. MJX 3.11
does not return solver iteration counts in the inspected `Data`, so the probe
does not invent such counts or modify its solver to expose them. Contact-slot
and nonzero-constraint-row counts are limited diagnostics, not unique physical
contact counts. Saved states are from this run, not asserted bitwise copies of
earlier investigations.

### Verification result — V3 (disposable physics probe)

- Command: `XLA_PYTHON_CLIENT_PREALLOCATE=false nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --output=/tmp/opencode/cbf-physics-probe-20261119/trace environments/simulation/.venv/bin/python /tmp/opencode/cbf-physics-probe-20261119/probe.py`.
- Expectation: warmed matched-state attribution, split/primal numerical parity,
  exactly unchanged controller actions and no persistent runtime instrumentation.
- Actual: PASS. Three states, ten repeats per stage. Split qpos/qvel/qacc match
  production MJX within 1e-10 absolute/relative tolerance (largest observed
  absolute error 2.28e-13). Actions before/after the probe match exactly. The
  process-local hook restored, interpreter exited, and all monitored source hashes
  match. No production code or installed package was edited by this probe.
- Profiled stage medians (ms), state 0 / 8 / 25: full objective+gradient
  6.19 / 23.68 / 23.55; standalone constraint solve 2.29 / 7.14 / 7.24;
  collision 2.92 / 2.78 / 3.01. Penetrating contact slots: 0 / 5 / 5;
  nonzero constraint rows: 0 / 20 / 20. This associates the sampled slow states
  with contact-constraint solving, not slower collision detection. It does not
  identify exact iteration counts or establish a universal causal model.
- Split Data-returning stages carry materialization/dispatch/synchronization
  overhead, including roughly 1.7–2.0 ms on position-sensor stages. Do not add
  these numbers or interpret them as pure GPU arithmetic. Nsight instrumentation
  also affects elapsed timings; the runner summary is not a latency benchmark.
- Trace audit: graph execution is recorded separately from kernels. Kernel-only
  sums undercount GPU work. Graph records cover early measured ranges but are
  absent for state-25 probe ranges despite execution; therefore no GPU utilization
  or CPU-overhead percentage is claimed. In covered state-0/state-8 constraint
  ranges, median standalone kernel counts are 9/54 and graph counts 3/268,
  consistent with more execution work but not equal to solver iterations.
- Logs/evidence: `run.log`, `results.json`, `source-hashes-{before,after}.json`,
  `trace.nsys-rep`, `trace.sqlite`, `gpu-summary.json` in the temporary probe
  directory. Earlier `kernel-summary.json` is incomplete without graph records.
  Saved inputs and the probe are disposable; only documentation is retained
  in the product. No additional optimizer/physics changes or commits.

## Exec — 2026-11-19 — phase edit (V3 height/contact comparison)

Approved: use `model_616.pt` for both artifacts, explicitly override the height
Q's behavior-policy mismatch, and independently calibrate each CBF threshold as
the median nominal Q under 616. Keep investigation settings: two Adam updates,
learning rate .03, beta .9, tau .1, both penalty weights 10; maxQ draws eight.
Begin with one B=1 run per method/artifact, then seek B=1024 or the largest
practical common batch. The batch experiment has no 50-ms latency gate.

Calibration command uses `scripts/test_intervention.py --method plain`, policy
616, its explicit policy specification, `--allow-policy-mismatch --seed 1009
--batch-size 1 --steps 1000`, once per artifact. Result: PASS, 1000 finite nominal
Q values each, no numerical failures. Frozen thresholds: height
**-1.9459633231163025**, contact **-0.13133063912391663**. Contact calibration
includes positive Q estimates (maximum .06360); do not interpret learned values
as physical safety guarantees. Calibration is independent of evaluation seeds.

Study root: `/tmp/opencode/intervention-comparison-20261119/`; calibration logs,
`thresholds.json`, policy specification, per-run arguments and provenance live
there. Height artifact: `height-q-exp-20261110-final-0p05-fair-v1/100pct` under
`/tmp/opencode/`; contact: `contact_q_smoke/contact_q/data/100pct` there.

The study wrapper `supplements/intervention_testing/batch_evaluation.py` invokes
the existing tester API and records post-action/pre-reset physical height,
tracking and vertical foot-load exceedance using the contact artifact's thresholds
and realized bodyweight. All methods use the same physical definitions. Primary
statistical units are each world's **first episode**, with horizon censoring
reported explicitly, avoiding unmatched later reset histories. No frame-wise
independence assumption. Initial state hashes must match across methods.

Current sequence: six B=1, seed-17, 1000-step functional runs; then CBF capacity
probes at B=16/64/256/1024 for both artifacts, 20 steps each. Runs are sequential,
JAX preallocation disabled, with a 2-GiB device-free-memory reserve and 30-minute
per-run guard. These are capacity checks, not statistical samples; refine the
capacity interval if necessary and check plain/maxQ at the common batch before
statistical runs. GPU-memory samples include other processes; allocator-specific
peak counters are recorded separately. Statistical comparison will retain the
same commands/settings across methods and separate calibration from evaluation.

### Verification result — V3 comparison functional/capacity checks

All six B=1 seed-17 1000-step functional runs PASS without numerical failures;
initial hashes match across methods. Both CBFs PASS B=16/64/256, 20 steps each.
B=1024 height CBF FAILS during warmup with JAX RESOURCE_EXHAUSTED, requesting
another 15.30 GiB. Contact B=1024 was not attempted. Intermediate capacity
refinement is running; do not label 256 as the hardware maximum.
Exact commands/outputs: study-root `checks.json`, `functional-*.log` and
`capacity-*.log`. Findings/design: [batch_comparison.md](supplements/intervention_testing/batch_comparison.md).

Observed task timeout is 250 steps / 5 seconds. Primary episode statistics cover
each world's first episode; subsequent statistical runs therefore use 250 steps
to complete that population, not 1000 steps with 750 unused post-reset frames.
Report this short horizon explicitly; no long-horizon robustness claim. All
three evaluation seeds remain independent of calibration. This refines measurement
geometry without changing task physics, configured timeout or controller settings.

Study-analysis preflight: scoped Ruff passes on `batch_evaluation.py` and
`summarize_batch.py`. Analytic checks pass for known per-episode mean/contact
fractions, nonzero Wilson upper bound with zero observed failures, and a constant
paired bootstrap difference. Initial Ruff E501 findings in three explanatory
strings were corrected; no statistical run has been summarized prematurely.

### Verification result — V3 refined batch capacity

`/tmp/opencode/intervention-comparison-20261119/refine_checks.py` PASS common
B=512 for plain/maxQ/CBF and both artifacts. Both CBFs also pass B=448. Height
CBF fails warmup at B=576 (8.62-GiB allocation) and B=640 (9.57-GiB allocation).
This brackets practical capacity at [512, 576), resolution 64, rather than proving
512 is the exact maximum. Logs: `refine.log`, `capacity-refine-*.log`,
`capacity-control-*.log`, `capacity-refined.json`, cumulative `checks.json` in
the study root. No policy/controller/physics settings changed to force a fit.

Launched `statistical_runs.py` there: B=512, seeds 17/23/31, 250 steps per run,
six conditions, sequential processes. Planned 1536 first robot episodes per
condition; terminal failures remain included. Command records and raw outputs
stay in the study root. Analysis follows only after all runs succeed and initial
state hashes match across methods; no silent exclusion of failed runs.

### Verification result — V3 statistical matching gate (blocked)

`statistical_runs.py` completed the three seed-17 height conditions at B=512,
250 steps with no numerical failures, then FAILed the exact initial-hash gate.
The remaining 15 runs and statistical summary were not started. Outputs are
retained as pilot data; do not claim the 1536-episode comparison completed.
Log: study-root `statistical-runs.log`.

Initialization-only diagnostic command: simulation Python runs study-root
`initial_state_probe.py` for modes `a`, `b`, `jax`, then compares saved tensor
dictionaries. All three starts use B=512, seed 17. Actual: raw randomized mass/
inertia/friction and task/gain fields are exact; native initialized states and
derived parameters differ slightly (qpos <=1.39e-8, qvel <=6.94e-7, warmstart
<=2.93e-5, derived inverse-weight differences <=7.63e-5). PASS reproduction of
non-bitwise initialization, not proof about unavailable arrays from earlier
pilot runs. Full evidence: `initial-state-differences.json` and three saved
initial tensor dictionaries in the study root.

No equality tolerance, controller setting, or physics parameter was changed.
Stop for agreement on study-only shared-snapshot restoration versus an explicit
numerical-matching criterion. Shared-snapshot restoration is preferred to retain
the approved exact initial-condition gate. This is not yet implemented/tested.

### Approved amendment — numerical initialization matching

User approved accepting small numerical initialization differences and resuming
the statistical comparison without snapshot restoration. Keep completed seed-17
height runs, label their missing-array limitation, and check subsequent captured
arrays explicitly. Exact configuration/artifact/randomization checks and bounded
native initialization differences are specified in
`supplements/intervention_testing/batch_comparison.md`.

Verification: matching helper accepted saved repeated-initialization probes,
rejected deliberately altered raw mass, and allowed legacy runs only via explicit
flag. Scoped Ruff passed for the three study helpers. Driver resumed at B=512;
remaining runs execute sequentially and stop on numerical/matching failure.
Log: `/tmp/opencode/intervention-comparison-20261119/statistical-resume.log`.
Final results and seeds-23/31 sensitivity summary remain pending. No production
controller changes, commits, or new todo entries.

### Verification result — completed 5-second batch comparison (2026-11-20)

All 18 runs finished: B=512 × 250 decisions, three seeds, two Q artifacts,
plain/maxQ/CBF. No numerical failures, failure terminations, or censored first
episodes; all timed out at the configured 5 seconds. Numerical matching passed
for saved-array groups; seed-17 height retains its approved provenance-only
limitation. This is not the subsequently requested continuous 20-second test.

Computed Q(s,pi(s)) threshold occupancy from recorded post-action `successor_q`
(s1..s250), not executed-action `current_q`. Strict `>` gives the same result as
`>=` because no exact ties were recorded. Checked finite values and all first-
episode counts. Tables, interval interpretation, physical outcomes and timing:
`supplements/intervention_testing/batch_comparison.md`.
Command: simulation Python `docs/plans/supplements/intervention_testing/
summarize_occupancy.py /tmp/opencode/intervention-comparison-20261119`.
Output: `occupancy-summary.json`, log `occupancy-summary.log` in that directory.
PASS; scoped Ruff passed. Seeds-23/31 sensitivity summary also generated with
saved-array checks and no legacy override. User requested reviewing these
tables before the continuous 20-second follow-up; no new simulation launched.

### Verification result — realized returns from previous runs

Computed finite 250-step height returns using recorded post-action heights,
artifact gamma=0.99 and exact inclusive height-band reward, without bootstrap.
Plain -2.9442, MaxQ -3.0450, CBF -2.9562 (means over 1536 worlds each).
Contact discounted returns are **not recoverable exactly**: only aggregate
exceedance counts were logged. Reported exact undiscounted counts and timing
bounds instead; no fabricated per-step reward or expected-Q substitution.

Command: simulation Python `docs/plans/supplements/intervention_testing/
summarize_returns.py /tmp/opencode/intervention-comparison-20261119`.
Output: study-root `realized-returns.json`; tables and CIs in batch_comparison.md.
PASS height reconstruction/data geometry and scoped Ruff. Analytic verification
PASS: exhaustive short-sequence contact bounds and float32 height-boundary
parity with Torch. Contact exact-return request remains limited by missing data;
add time-resolved reward logging before future simulations. No reruns started.

## Exec — 2026-11-20 — phase edit (V3 paired contact follow-up)

User requested contact Q MaxQ versus stochastic plain, 128 worlds per controller,
1000 continuous steps, no sequential controller runs. Study-only helper
`supplements/intervention_testing/paired_contact.py` uses one 256-world evaluator
and one physics step per control interval for both groups. First 128 native/task
states and realized parameters are copied to the corresponding second-half
worlds; canonical parameter caches are kept consistent. Exported inputs and
policy observations must match exactly before scoring. No production edits.

Policy616 and its matching contact Q; seed 17; clean observations, held command
(1,0,0), no pushes. One shared Gaussian perturbation tensor per pair per step;
stochastic plain executes draw0, MaxQ selects argmax of eight using the existing
selection helper. The deterministic mean is not a candidate. Episode limit is
20 seconds; no resets during the 1000-step run. True failure ends that world's
scored trajectory, with contact terminal reward zero; inactive worlds remain
in the batch without contributing further reward. Gamma0.99, no Q bootstrap.

Per-step reward, normalized foot loads, live masks, failures, actions and selected
indices are saved in temporary JSONL. Summary includes exact discounted returns,
paired-world bootstrap intervals and physical metrics. Initialization snapshot
and full configuration/artifact provenance are saved outside the repository.

Initial Ruff preflight caught an 89-character line; formatter fixed it before
simulation launch. Command: frozen simulation Python runs `paired_contact.py`
with policy `logs/go2trot/Nov13_21-02-10_contact-bw-1m-20261113/model_616.pt`,
Q `/tmp/opencode/contact_q_smoke/contact_q/data/100pct`, output
`/tmp/opencode/contact-paired-128-20261120`. Log is that output path plus `.log`.
Verification result pending; do not infer old-study equivalence (initial-state,
observation-noise and disturbance protocols still differ).

### Verification result — V3 simultaneous stochastic/plain contact comparison

PASS: one256-world batch,128worlds/controller,1000steps; paired starts/parameters
exact, same noise perturbations, no sequential controller runs. Stochastic plain
mean discounted return -2.8956; MaxQ -1.5421. Paired gain+1.3534, bootstrap95%
[+1.0581,+1.6440]; failures1/128 versus0/128. Tracking worsens under MaxQ.
Loop wall time approximately11seconds excluding setup/warmup. Single-seed
evidence, not proof of baseline causality or old-study equivalence.

Independent `verify_paired_contact.py` reconstructed every logged reward/return,
validated1000steps/live masks/failures/initial pairing; PASS. Scoped Ruff passed
after preflight line wrapping. Details/commands/evidence:
`supplements/intervention_testing/paired_contact_results.md`.
No production code edits, commits or new todo entries. No additional runs launched.

### Approved follow-up — simultaneous CBF comparison

User requested CBF under the same setting. Extended the study helper with
`--with-cbf --initial-state <saved prior snapshot>`: one384-world evaluator,
128worlds each for stochastic plain, MaxQ and CBF;1000shared20ms steps. Original
two-controller helper source was preserved beside its temporary evidence as
`source.py` before extension. No production runtime edits.

All three groups restore the prior experiment's first128 native/task states and
realized parameters, including warmstart and derived mass coefficients. Canonical
mass/inertia/friction caches are reconstructed from the corresponding native
arrays. Exact exported-field and initial-observation pairing assertions gate
collection. No resets; true failure stops only that world's scored trajectory.
The stochastic/MaxQ Gaussian generator seed/shape remain unchanged. Their new
trajectories need not be bitwise identical after changing total simulator batch.

CBF uses the current production controller/MJX approximation, only for its128
rows, with deterministic-mean nominal objective, Adam2/lr0.03, beta0.9,tau0.1,
penalty weights10/10, frozen contact threshold -0.13133063912391663. Warmup is
outside collection. Finite checks stop on invalid live decisions; no fallback.

Preflight: scoped Ruff PASS; generalized independent verifier still PASSes the
old two-controller recording. Launched frozen simulation Python `paired_contact.py
--with-cbf --initial-state /tmp/opencode/contact-paired-128-20261120/initial-state.pt`
with the same policy/Q paths, output `/tmp/opencode/contact-three-way-128-20261120`;
log is that path plus `.log`. Results pending. Verify and report before any
further experiment; this is not three sequential simulation runs.

Three-way setup attempt failed before collection: study helper referenced
nonexistent `_canonical_to_native_body_t`. Corrected it to the approved public
`adapter.description.canonical_to_native_body` mapping. Scoped Ruff PASS.
Restarted with a fresh output path `/tmp/opencode/contact-three-way-128-20261120-r1`
and adjacent `.log`; prior failed output/log preserved. Same saved initial state,
policy, Q and CBF settings; no physics/production changes or measured steps in
the failed attempt. Awaiting completion of the restarted run.

### Verification result — V3 contact three-way and height follow-up

Contact retry PASS:384worlds,128/controller,1000sharedsteps, all survived.
Returns stochastic plain -2.8948,MaxQ -1.5628,CBF -1.1661; CBF-minus-MaxQ
paired gain+.3967, bootstrap95%[.1834,.6161]. Exact initial pairing and independent
per-step reward/return reconstruction PASS. Loop534.47s, excluding setup/warmup.
No deterministic-plain arm, so do not attribute all CBF benefit to intervention.
Full result: `supplements/intervention_testing/three_way_results.md`.

User approved running height after contact. Extended only study wrapper/verifier
for explicit reward format, separate policy spec/mismatch override and height
failure convention; previous contact source archived with its evidence. Scoped
Ruff and contact reconstruction PASS. Height run launched at
`/tmp/opencode/height-three-way-128-20261120` with same384-world simultaneous
geometry/initial snapshot,policy616,heightQ,threshold -1.9459633231163025. Other
CBF settings unchanged. Finite1000-step realized height reward, absorbing -1
after true failure, no Q bootstrap; all per-step heights/rewards retained.
Height verification pending. No production edits/commits/new todo entries.

### Verification result — V3 height three-way completed

PASS independent reconstruction via frozen simulation Python
`docs/plans/supplements/intervention_testing/verify_paired_contact.py
/tmp/opencode/height-three-way-128-20261120`: initial source/pairing exact,
1000steps, all128worlds/controller survive, reward/returns/contact counts verified.
Mean height returns plain -4.1002,MaxQ -3.2895,CBF -2.9446. Paired CBF-minus-MaxQ
gain+.3450,bootstrap95%[.0650,.6589]. Loop542.21seconds excluding setup/warmup.
Full tables/limitations in `supplements/intervention_testing/three_way_results.md`.
No deterministic-mean baseline, policy616/heightQ600 mismatch retained; these
single-seed results do not establish universal safety/quality. No further runs,
production edits, commits or new todo entries.

## Exec — 2026-11-20 — phase edit (V1/V2/V3 MJX configuration comparison)

User approved adding predictor precision/tolerance configuration and only two
additional contact-Q CBF groups (not rerunning the baseline): float64 with10x
the existing solver tolerance, and float32 with the original tolerance. One
256-world evaluator,128worlds/group,1000steps; reuse saved paired initial state
and existing contact CBF baseline. Policy/Q/Adam remain float64 internally;
only prediction physics changes precision. Evaluator settings unchanged.

Added `MJXPredictionConfig(dtype,solver_tolerance)` with historical defaults,
resolved settings/identity hash, consistent model/data/state/action precision,
dtype-aware observation builders, and tester CLI `--mjx-dtype` /
`--mjx-solver-tolerance`. Added invalid-config, evaluator-immutability, runtime
dtype and forward-derivative tests. Study helper `cbf_model_variants.py` constructs
only the two new controllers; alternates their timed-call order and records
synchronized per128-world `controller.action` times separately from shared
capture, evaluator physics and logging. These cannot be directly equated to the
existing baseline's whole-step time. Full-Q directional gradient checks on
three initial states gate the study; they are not contact-gradient certification.

Preflight initially blocked on import placement/long lines (fixed), then tests
reported3failures/2passes due a new metadata typo (`config_hash` versus
`resolved_config_hash`). Corrected to the actual ModelIdentity field. No
experimental trajectories started at that point. Retry tests pending, logs
`/tmp/opencode/mjx-config-tests-20261120{,-r1}.log`. Remaining verification:
focused and regression tests, then two-config run and independent reward/return
reconstruction. No baseline simulation rerun and no commits/todo additions.

Retry result:4passed/1failed in151.31s. Default and loose-tolerance f64 gates
passed; f32 failed during tracing inside MJX cylinder-cylinder SDF collision:
internal scan state initialized f32 but default constants promoted output to f64
under outer JAX x64. Added a scoped `jax.enable_x64` context around prediction
tracing only, leaving Q/Adam precision unchanged; rerunning focused tests at
`/tmp/opencode/mjx-config-tests-20261120-r2.log`. No upstream/site-package edits,
collision removals beyond the existing D1 approximation, or experimental runs.

Scoped-tracing retry:4passed/1failed in149.80s; SDF float mismatch resolved, but
scratch contact indices created under global x64 remained int64 while collision
outputs were int32. Aligned MJX model/data construction and index mappings to
the prediction precision, without changing Q/Adam/global x64 state. Focused
precision retry log `/tmp/opencode/mjx-config-tests-20261120-r3.log`. This is a
distinct setup mismatch, not a numerical-result waiver; study still gated.

Focused precision retry PASS:2passed/3deselected in141.01s. One int64 truncation
warning identified remaining index/counter defaults; made inverse indices and
episode-counter arithmetic explicitly match prediction precision, with a 32-bit
horizon guard for f32. Outer x64 and float64 action gradients remain checked.
Launched full regression suite followed conditionally by the two-variant study.
Logs `/tmp/opencode/mjx-config-regression-20261120.log` and
`/tmp/opencode/cbf-model-variants-20261120.log`; output
`/tmp/opencode/cbf-model-variants-20261120`. Study asserts the original evaluator
model hash matches the retained baseline's source model and never changes it.
Only the new two configurations are evaluated; baseline results are reused.

### Verification result — V1/V2/V3 MJX variants completed

Full frozen simulation regression PASS:444passed,65deselected,18existing warnings
in246.19s. Log `/tmp/opencode/mjx-config-regression-20261120.log`. Both requested
variants then completed simultaneously,128worlds/group,1000steps; no baseline
rerun. Smooth-state full-objective gradient checks passed before collection.
Evaluator source-model hash and tolerance unchanged. Independent verifier PASS
on `/tmp/opencode/cbf-model-variants-20261120`: initial pairing,1000step rewards,
returns, finite live actions and physical counts; no failures in either group.

Loose f64 tolerance1e-7: return -1.16556; mean isolated CBF call467.38ms.
F32 physics tolerance1e-8: return -1.14298; mean call103.46ms (4.52x faster than
the new loose-f64 configuration). Paired return difference intervals versus
retained baseline both include zero; no equivalence/safety claim. Baseline
timing was whole-step, so neither new isolated timing provides a precise
baseline speedup. Combined loop582.09s excluding setup/warmup. Defaults remain
float64/inherited tolerance. Details/commands/limitations:
`supplements/intervention_testing/cbf_model_variants.md`.
No additional simulations, commits, archived plans or new todos.

Post-study package gate PASS: `uv build --no-sources --out-dir
/tmp/opencode/mjx-config-dist-20261120` built wheel and sdist; log
`/tmp/opencode/mjx-config-build-20261120.log`. `git diff --check` PASS. Archived
study-helper source beside temporary evidence only (not plan archival).

### Approved default change — MJX prediction float32

User selected float32 prediction physics as the default. Updated
`MJXPredictionConfig` and tester `--mjx-dtype` default; tolerance still inherits
the model, Q/policy/Adam remainfloat64. Explicitfloat64 override retained.
Current user guide updated. Historical `paired_contact.py` now explicitly pins
float64 so rerunning its previous studies does not silently change precision.
Default-config/CLI assertions and real default-f32 prediction/gradient test
exercise the new path; stricter historical f64 fidelity gate pinsf64 explicitly.

First preflight blocked on a long comment, corrected before tests. Scoped Ruff
PASS; full simulation regression running, log
`/tmp/opencode/mjx-default-f32-tests-20261120.log`. No further simulations or
baseline reruns. User also requested an explanation of documentation needed to
teach future agents new-Q training/evaluation; workflow expansion is proposed
in conversation, not silently implemented as a new generic reward framework.

### Verification result — float32 default regression

PASS: `XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation
--frozen python -m pytest tests/unit_tests gym learning -q -m 'not vsim and not
unitree'`:444passed,65deselected,18existing MULTICCD warnings in247.06s.
Log `/tmp/opencode/mjx-default-f32-tests-20261120.log`. Scoped Ruff PASS.
Tests exercise the actual default-f32 predictor plus explicit-f64 fidelity and
loose-tolerance paths. No new experiments, commits or completion/archive action.

## Exec — 2026-11-20 — phase trial (V3 deterministic comparison)

User selected trial after requesting reevaluation of deterministic plain against
the prior20-second results. One study-only helper added:
`supplements/intervention_testing/deterministic_evaluation.py`. It uses the
production PlainController with policy616,128worlds, saved exact initial domains
and native/task state,1000steps, heldcommand(1,0,0), clean observations,no pushes,
no resets. Both height and contact rewards recorded from the same trajectory;
no critic inference or intervention. True failure ends physical scoring; reward
continuations follow the prior finite-horizon conventions.

One verification command will format/lint the helper, run the single rollout,
and independently reconstruct rewards/returns from JSONL before summarizing
paired-world differences against existing height/contact and contact-variant
results. Reference policy/reward/horizon and initial-array equality are checked.
Prior controllers are not rerun. These are cross-run comparisons with known
Warp numerical variation and single-seed conditional uncertainty. Output
`/tmp/opencode/deterministic-matched-128-20261120`, adjacent `.log`.
Stop after this trial result; no production edits or automatic further trials.

### Verification result — V3 deterministic trial

PASS: scoped Ruff and single128-world1000-step run via frozen simulation Python;
independent JSONL reward/return reconstruction, initial/reference equality and
live-mask/survivor checks passed. Output/log as above; loop6.67s. Zero failures.
Mean deterministic returns height -3.15603,contact -1.40379. Clear gains over
stochastic plain in conditional paired intervals; MaxQ difference unresolved;
CBF retains smaller gains over deterministic plain. Detailed table and caveats:
`supplements/intervention_testing/deterministic_results.md`.
Trial stopped; no further runs, production edits, commits or new todo entries.

## Exec — 2026-11-20 — phase trial (V3 seed23 four-way contact)

User requested a different seed and selected contact first. One study-only edit
extends the paired helper with `--four-way --with-cbf --mjx-dtype float32`:
512evaluator worlds,128each stochastic plain,MaxQ,CBF,deterministic plain,
1000lockstep steps/20seconds. Seed23 generates fresh initial domains; first128
native/task states and realized parameters are copied to all groups with exact
pairing checks. No seed17 snapshot is reused. Policy616,contactQ,heldcommand,
clean observations,no pushes,no resets and original calibrated threshold remain.

Record physical foot-threshold exceedance, discounted return, horizontal
tracking error,height,failures,action distance and separately pre-action nominal
Q>=threshold occupancy. The latter is not a physical safety metric. Added
paired-world return/contact/tracking differences against deterministic plain.
Verifier reconstructs rewards and recorded physical/action/Q metrics. No
production-controller edits. Single verification chain: format/lint,one run,
independent verifier; then stop for trial approval. Output/log
`/tmp/opencode/contact-four-way-seed23-20261120{,.log}`. Results pending.

### Verification result — V3 seed23 contact trial

PASS: scoped Ruff, one512-world simultaneous1000-step run and independent
verifier. Zero failures across all512worlds; exact initial pairing, rewards,
returns and recorded physical/action/Q metrics verified. Loop118.39seconds
excluding setup/warmup. Mean returns deterministic -1.5480,stochastic -3.2670,
MaxQ -1.8867,CBFf32 -1.3356. CBF-minus-deterministic gain+.2124 with paired95%
[.0399,.3908], but tracking error increases+.0192m/s. Physical contact
exceedance falls0.8656% to0.6547%. MaxQ beats stochastic but loses to
deterministic here. Details: `supplements/intervention_testing/contact_seed23_results.md`.
Trial stopped; no further runs/production edits/commits/todo entries.

## Exec — 2026-11-20 — phase trial (V3 seed23 tenth-std)

User requested stochastic plain/MaxQ at one-tenth standard deviation. One
study-only edit adds positive finite `--std-scale` (default1), records checkpoint
and effective sampling scales, and multiplies both branches' Gaussian noise by
that factor. Single256-world run,128/controller,1000steps,seed23,restore exact
first128 domains/states from the prior four-way run. Same Gaussian generator
and draw geometry,MaxQ8candidates,no mean candidate,no CBF rerun. Contact Q
still estimates its training continuation; altered sampling is experimental,
not a retrained critic. Horizon/reward/command/noise settings otherwise fixed.

One verification chain: format/lint,run `paired_contact.py --seed 23 --std-scale
0.1 --initial-state /tmp/opencode/contact-four-way-seed23-20261120/initial-state.pt`,
then independent verifier. Output `/tmp/opencode/contact-tenth-std-seed23-20261120`,
adjacent `.log`. Compare with retained seed23 references; acknowledge batch-layout
numerical variation. Trial stops after result; no production edits/new todos.

### Verification result — V3 seed23 tenth-std trial

PASS scoped Ruff,single256-world1000-step run and independent verifier; exact
source/group pairing, rewards/returns/physical counts/failures verified. No
failures. Reduced-std stochastic return -1.5738,MaxQ -1.5052; both improve versus
their original-std versions. MaxQ-minus-stochastic gain+.0685 with paired95%
[-.0482,.1896], unresolved; both also unresolved versus deterministic plain.
Physical exceedance0.8578%/0.7977%; tracking0.12785/0.12942m/s. Loop8.13s.
Full comparison: `supplements/intervention_testing/contact_tenth_std_results.md`.
Trial paused; no further simulations, production edits, commits or new todos.

## Exec — 2026-11-20 — phase trial (V3 shared CBF weights)

User requested m sweep[1,30,100],no sequential runs,targetunder10minutes.
Interpretation: m_b=m_c=m,three configurations,not a nine-point cross product.
One384-world evaluator,128worlds/m,1000steps,seed23 saved exact domains/states,
contact Q/policy616,float32 prediction,unchanged threshold/Adam/beta/tau/tolerance.
Retain prior m10 baseline; no rerun. Study-only SharedWeightObjective rescales
the unit-weight penalty using per-row context; one jitted vmapped Adam solve
advances all384 controller rows, not three sequential controller executions.
Analytic value/gradient equivalence to fixed-weight objectives gates warmup.

One trial verification command: format/lint,run `cbf_weight_sweep.py` under
600-second wall-time timeout (including process initialization/warmup),then
independent verifier. Timeout means incomplete evidence,never a shortened
successful horizon. Output `/tmp/opencode/cbf-weight-sweep-seed23-20261120`,
adjacent `.log`. Record per-step rewards/physical metrics, paired return
differences against retained m10/deterministic. Stop after this trial; no
production implementation changes or extra experiments.

### Verification result — V3 shared-weight trial

PASS scoped Ruff,analytic fixed/dynamic-weight value+gradient equivalence,
single384-world1000-step run,and independent verifier. All groups0failures.
Total process421seconds (including setup/warmup),loop330.37seconds;600s timeout
not reached. Returns m1 -1.4398,m30 -1.3721,m100 -1.3369 versus retained m10
-1.3356. All paired return intervals versus m10 include zero; no demonstrated
improvement from larger penalties. m1 reduces tracking/action changes with
numerically worse contact outcomes. Detailed table/limits:
`supplements/intervention_testing/cbf_weight_sweep_results.md`.
Trial paused; no further runs, production edits, default changes, commits or todos.
