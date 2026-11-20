# Intervention implementation validation — 2026-11-19

This is functional and numerical evidence, not an intervention-quality or safety
claim. The implementation is uncommitted pending user review. All logs and raw
Nsight traces below live in `/tmp/opencode/intervention-exec-20261119/`; they are
not committed. The [plan](../../intervention_testing_plan.md) records scope,
approval gates, dependency changes and earlier verification results.

## Environment

Linux, RTX 5090, Python 3.11.18; independent
`environments/simulation/{pyproject.toml,uv.lock,.venv}`. Torch 2.13.0+cu130,
MuJoCo/MuJoCo-Warp 3.11.0, Warp 1.16.0, JAX/JAXlib 0.9.2, Optax 0.2.9,
pytorch-mppi 0.9.1. Root manifest/lock and optional VSim/Unitree sources are
unchanged. Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` before starting Python.

## Reproduce functional and timing runs

From the product root, the common command is:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation \
  --frozen python scripts/test_intervention.py \
  --method METHOD --policy POLICY --q-artifact Q_DIRECTORY \
  --threshold=-5 --batch-size B --steps N --seed SEED --output NEW_DIRECTORY
```

The height Q directory was
`/tmp/opencode/height-q-exp-20261110-final-0p05-fair-v1/100pct`, with policy
`logs/go2trot/Nov10_10-36-22_gpu-final-600-trot-hist-20261110/model_600.pt`.
Every output directory contains arguments, artifact hashes, runtime specs/model
identity, resolved assumptions, package versions, step records and a summary.
Threshold `-5` is only a wiring-test choice, not a calibrated safe threshold.

| Trial/log prefix | Method | B | N | Seed | Additional arguments / result |
|---|---|---:|---:|---:|---|
| `plain-smoke` | plain | 2 | 3 | 0 | No threshold; finite actions |
| `max_Q-smoke` | max_Q | 2 | 3 | 0 | Finite actions |
| `nearest_feasible-smoke` | nearest_feasible | 2 | 3 | 0 | Finite actions |
| `sequential_rejection-smoke` | sequential_rejection | 2 | 3 | 0 | Finite actions |
| `mppi-smoke` | mppi | 1 | 3 | 0 | `--mppi-samples 16 --mppi-horizon 2 --mppi-proposals 2`; finite |
| `cbf-smoke` | cbf | 1 | 3 | 0 | Finite actions |
| `cbf-batch` | cbf | 3 | 10 | 17 | Finite; p50 61.37 ms, p95 98.80 ms; 51.4 worlds/s |
| `mppi-timing` | mppi | 1 | 30 | 17 | Default K=64, horizon=4, proposals=4; p50 41.19, p95 43.30, max 43.32 ms |
| `cbf-reuse-timing` | cbf | 1 | 100 | 17 | Two Adam updates; p50 26.25, p95 46.62, max 55.29 ms; 3/100 over 50 ms |
| `cbf-one-update-17` | cbf | 1 | 100 | 17 | One update; p50 16.25, p95 27.03, max 33.19 ms; 0 over 50 ms |
| `cbf-one-update-23` | cbf | 1 | 100 | 23 | One update; p50 17.62, p95 28.57, max 34.36 ms; 0 over 50 ms |
| `q-repeat-a`, `q-repeat-b` | max_Q | 3 | 10 | 17 | Same selected candidate indices; not bitwise identical actions |

No numerical failures occurred in these real-artifact runs. B>1 timing has no
50 ms requirement. The two-update CBF **does not meet a maximum-50-ms claim** on
this sample. An earlier version unnecessarily reevaluated final model conditions:
100 decisions had p50 26.63, p95 49.91, max 57.52 ms, with 4 over 50 ms. The solver
now returns its existing final objective values; CBF uses those instead of a
duplicate model prediction. Invalid-row diagnostics are marked invalid/NaN and
written as JSON null, not misreported as conditions of a safe fallback.

The one-update runs add `--adam-updates 1 --require-latency-ms 50` to the common
command and passed the explicitly requested measured gate. Two updates remain
the default. Fewer updates alter optimization behavior: these measurements do
not establish equivalent residual satisfaction, effectiveness or a guaranteed
deadline on future states/hardware.

The independent max-Q traces differ by at most `1.7404556274414062e-5` in action
components, starting after the first physics step. An exact-equality check and
an `atol=rtol=1e-5` check failed; do not call this bitwise replay. Per-world RNG,
warmup isolation and CPU runner repeatability pass their exact unit oracles.
`repeatability-audit.json` records the measured difference.

### Other Q artifacts

Three-step, B=1 CBF tests also loaded:

- Angular velocity: `/tmp/opencode/angular-vel-q-20261112/q/angular_vel_q/data/100pct`,
  same Nov10 policy; `cbf-angular.log`, finite, max 27.22 ms.
- Contact: `/tmp/opencode/contact_q_smoke/contact_q/data/100pct`, policy
  `logs/go2trot/Nov13_21-02-10_contact-bw-1m-20261113/model_616.pt`;
  `cbf-contact.log`, finite, max 25.44 ms.

These validate loading and differentiation, not usefulness of threshold -5 or
of the resulting tiny/zero intervention. Synthetic tests independently compare
Torch/JAX values and action derivatives for all three Q formats.

## GPU profiling — strict zero host traffic is false

Profile the interpreter directly and filter the warmed NVTX range; setup,
compilation, environment stepping and output serialization are excluded:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false nsys profile \
  --trace=cuda,nvtx --sample=none --cpuctxsw=none --output=TRACE \
  environments/simulation/.venv/bin/python scripts/test_intervention.py \
  --method METHOD --policy POLICY --q-artifact Q_DIRECTORY \
  --threshold=-5 --steps 1 --output NEW_DIRECTORY
nsys export --type sqlite --output=TRACE.sqlite TRACE.nsys-rep
environments/simulation/.venv/bin/python \
  docs/plans/supplements/intervention_testing/summarize_profile.py TRACE.sqlite
```

Results are `mppi-full-profile.*`, `cbf-full-profile.*` and corresponding
`*-profile-summary.json`. Each contains one measured `intervention.decision`
range, with no copies straddling its boundaries:

| Method | Host→device | Device→host | Device→device |
|---|---|---|---|
| MPPI | 20 copies, 640 B total, max 32 B | 16 copies, 64 B total, max 4 B | 111 copies, 660,992 B |
| CBF | None observed | 5 copies, 5 B total, max 1 B | 233 copies, 1,274,480 B |

MPPI also has 16 driver stream synchronizations, 20 runtime stream
synchronizations and the tester's one device synchronization. CBF has five
driver stream synchronizations, 138 stream-event waits and one tester device
synchronization. Event waits are not all host-blocking synchronizations.

The model, network and optimizer calculations use GPU arrays/kernels, but neither
decision path is strictly host-transfer-free. This trace rules out full payload
round trips for the observed decision, not every state/configuration. Small-copy
counts alone do not establish exact source attribution. Profiled timing includes
instrumentation overhead and is not the unprofiled latency benchmark.

Initial range-triggered capture through `uv run` produced no report; it is not
GPU-residency evidence. Direct interpreter capture and explicit SQL range
filtering produced the results above.

## Final regression and packaging

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation \
  --frozen python -m pytest tests/unit_tests gym learning -q \
  -m 'not vsim and not unitree'
uv build --no-sources --out-dir /tmp/opencode/intervention-exec-20261119/dist-final
```

PASS: **441 tests**, 65 deselected, 18 existing MULTICCD warnings; wheel and
source distribution built. Logs: `final-regression-suite.log` and
`final-package-build.log`. Scoped Ruff and whitespace checks pass. Root manifest
and lock are unchanged; 39 new session files fit the 100 KiB rule, with local
environments and bytecode excluded by git ignore rules.

## Evidence boundaries

### Follow-up trial: CBF stage timing

The standalone `profile_cbf.py` harness instruments the unchanged production
controller. Run command and artifact arguments are recorded in the plan under
"approved profiling retry". Seed 17, B=1, two Adam updates, first three trajectory
states, ten repeats per stage. Logs and `cbf-stage-trial/stage-profile.json` live
under the scratch root. All split/production actions agree exactly and the
production solve JIT cache stays at one entry.

Ranges of per-state medians (ms):

| Stage | Range |
|---|---:|
| Unchanged complete controller action, excluding capture | 14.93–15.10 |
| Native/task snapshot capture | 0.227–0.229 |
| Nominal Torch policy | 0.054–0.057 |
| Input Torch/JAX exchange and float64 conversion | 2.29–2.40 |
| Each objective plus forward gradient | 5.43–5.63 |
| Each isolated Adam update and finite checks | 0.23–0.47 |
| Final objective/residual evaluation | 1.78–2.03 |
| Output exchange only | 0.043–0.046 |

Attribution executables are explicitly precompiled. Separate-stage synchronization
and changed fusion mean these times are not additive; isolated Adam timings are
not its cost inside the fused production solver. The instrumented runner summary
includes profiling and must not be used for latency conclusions. This narrow
early-state trial does not explain the previous long-run tail or constitute a
matched-state comparison with the original investigation. Conversion is a
candidate for further optimization, not yet a demonstrated speedup.

### General limitations

### Longer paired conversion validation

### Disposable internal-physics probe — 2026-11-19

Executable, snapshots and trace: `/tmp/opencode/cbf-physics-probe-20261119/`.
No production/installed-source edits; process-local instrumentation restores in
`finally`. Before/after monitored source hashes match and controller actions are
exactly unchanged. All three split physics results match the production MJX step
within 1e-10 absolute/relative tolerance (maximum observed error 2.28e-13).

Ten warmed repeats per stage, under Nsight; **diagnostic, not deployment timing**:

| Stage median (ms) | State 0 | State 8 | State 25 |
|---|---:|---:|---:|
| Full objective + forward gradient | 6.19 | 23.68 | 23.55 |
| Standalone constraint solve | 2.29 | 7.14 | 7.24 |
| Collision | 2.92 | 2.78 | 3.01 |
| Position/mass calculations | 2.38 | 1.98 | 2.23 |
| Full prediction | 2.32 | 6.97 | 8.32 |
| Penetrating contact slots (count) | 0 | 5 | 5 |
| Nonzero constraint rows (count) | 0 | 20 | 20 |

Constraint solving changes substantially with these contact states; collision
timing does not. This is a useful optimization lead, not an exact solver iteration
count or proof that every slow state has the same cause. Differentiation is still
measured for the complete objective, not independently attributed to each stage.
Split stages materialize large Data objects and add dispatch/synchronization
boundaries; their timings cannot be added or subtracted as production costs.

Trace inspection must include CUDA graph records, not only standalone kernels.
Early state-0/state-8 solve ranges show median kernel counts 9/54 and graph counts
3/268. State-25 graph coverage is absent despite executed computations; no GPU
utilization or CPU-overhead fraction is inferred from this incomplete coverage.
`gpu-summary.json` records this distinction; `kernel-summary.json` alone is not
a complete GPU accounting. Full command and result are in the parent plan.

### Paired conversion details

Seed 17, 100 sequential states, five repeats per path/state, alternating which
path is measured first. Exact prepared-context/action parity holds at every state;
production solve JIT cache is always 1→1. All 100 paired state medians improve;
median paired saving is 1.07 ms (1.06/1.08 ms grouped by measurement order).

| Whole action, 500 samples per path | Original | Grouped conversion |
|---|---:|---:|
| Median ms | 23.72 | 22.50 |
| p95 ms | 44.53 | 43.46 |
| Maximum ms | 52.28 | 53.18 |
| Samples above 50 ms | 10 | 5 |

Preparation median-of-state-medians falls from 2.27 to 1.32 ms. Worst-state
objective/gradient stages reach about 21.5–21.8 ms **each**, and final residuals
about 6.2 ms; preparation stays near 1.5 ms. This localizes the tail to
state-dependent objective/gradient work, but does not yet distinguish physics
solver iterations, contact handling and other internal work. Recompilation is
not observed. The change improves central latency, **not a guaranteed maximum**.

Logs: `cbf-cast-long.log`, `cbf-cast-long/{stage-profile,comparison-summary}.json`.
Run the prior harness command with `--compare-legacy-prepare --steps 100 --repeats 5`
and a new output directory. Regression suite after this change: **441 passed,
65 deselected**, 18 existing warnings; `post-cast-regression.log`. These results
remain one trajectory with correlated repeats and exclude capture from the
whole-action timing, not a deployment benchmark.

### Initial grouped-conversion trial

Follow-up grouped-conversion trial: one JIT call converts all floating snapshot
leaves to float64 instead of separate eager casts. Every field remains present
and fresh; no parameter caching is introduced. Real-model tests pass (2), including
changed gains and a partial reset. Paired three-state/ten-repeat profiling checks
exact prepared-context and action parity against the original implementation.

| State | Original preparation ms | Grouped preparation ms | Original action ms | Grouped action ms |
|---|---:|---:|---:|---:|
| 0 | 2.324 | 1.212 | 15.485 | 14.503 |
| 1 | 2.242 | 1.319 | 15.785 | 14.337 |
| 2 | 3.047 | 1.321 | 16.371 | 14.347 |

Values are per-state medians; production solve cache stayed at one entry. Logs:
`cbf-cast-trial-retry-tests.log`, `cbf-cast-trial.log`, and
`cbf-cast-trial/stage-profile.json`. Fixed benchmark order and only early states
limit generalization: this is evidence of a useful local improvement, not proof
that long-run latency tails or a 50 ms deadline are resolved.

- MJX uses the explicitly recorded cylinder–box collision-mask approximation,
  not the unmodified simulator. Native model and realized parameter exports,
  action/history/normalization parity and forward finite-difference tests pass
  on their tested states; falls and long rollouts are not certified equivalent.
- Predicted failure uses artifact failure continuation; timeout bootstraps.
- MPPI is one evaluator with parallel candidate/proposal worlds. Independent
  controller batching is rejected, not silently serialized.
- Finite soft-penalty output need not satisfy either residual. No action bounds
  or safety guarantee are introduced. Hardware/real-time deployment, QP/SQP,
  full-scale experiments and training remain out of scope.
- Repository-wide Ruff still reports the same 64 pre-session investigation-script
  findings; the user explicitly requested leaving them unchanged.
