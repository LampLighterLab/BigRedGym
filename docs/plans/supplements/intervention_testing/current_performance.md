# Current performance snapshot — 2026-11-19

Recorded before the proposed batched height-Q/contact-Q comparison. RTX 5090,
independent simulation environment, height Q and its matching Nov10 policy,
B=1, two Adam updates. These are timing observations, not safety/quality results.

## Paired whole-controller timing

One 100-state trajectory, five warmed repeats per path/state, alternating order.
Grouped conversion is the current implementation; original is the eager-cast
comparison path. Times exclude separately measured snapshot capture, environment
stepping and logging. Repeats are correlated, not 500 independent trials.

| Whole-action latency | Original conversion | Current grouped conversion |
|---|---:|---:|
| Median | 23.72 ms | 22.50 ms |
| p95 | 44.53 ms | 43.46 ms |
| Maximum | 52.28 ms | 53.18 ms |
| Samples above 50 ms | 10 / 500 | 5 / 500 |

Exact prepared-context/action parity on all 100 states; JIT cache unchanged.
Median paired state-level saving: 1.07 ms. No guaranteed maximum-50-ms result.
Source: `/tmp/opencode/intervention-exec-20261119/cbf-cast-long/comparison-summary.json`.

## Disposable internal-physics probe

Ten warmed repeats per stage under Nsight, using matched states within the probe
run. Split stages introduce materialization/dispatch/synchronization boundaries;
their times are **not additive**, nor directly interchangeable with the table above.

| Profiled stage median | Fast state 0 | Slow state 8 | Slow state 25 |
|---|---:|---:|---:|
| Full objective + forward gradient | 6.19 ms | 23.68 ms | 23.55 ms |
| Standalone constraint solve | 2.29 ms | 7.14 ms | 7.24 ms |
| Collision detection | 2.92 ms | 2.78 ms | 3.01 ms |

Penetrating contact slots: 0 / 5 / 5; nonzero constraint rows: 0 / 20 / 20.
This points to contact-constraint solving as a candidate source of the sampled
slowdown; exact iteration counts and within-solver derivative costs remain
unmeasured. Source: `/tmp/opencode/cbf-physics-probe-20261119/results.json`.
Probe hooks were restored, the process exited and monitored source hashes match;
no runtime instrumentation or physics changes remain from the probe.

See [validation details](validation.md) for trace-coverage limitations and
[the parent plan](../../intervention_testing_plan.md) for commands and evidence.
