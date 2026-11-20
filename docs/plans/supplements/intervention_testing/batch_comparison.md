# Height/contact comparison — in progress, 2026-11-19

Policy: `model_616.pt` for all methods. Height Q was fitted under policy 600;
its explicitly approved mismatch is an experimental limitation. Contact Q matches
616. Q scales are not interchangeable. No training or optimization of settings.

Independent calibration: seed 1009, B=1, 1000 nominal steps per artifact.
Frozen median-Q thresholds: height **-1.9459633231163025**; contact
**-0.13133063912391663**. CBF: two Adam updates, lr .03, beta .9, tau .1,
weights 10/10. MaxQ: eight policy-distributed candidate actions. No action-bound
change; policies and controllers retain their documented semantics.

## Functional gate — B=1, seed 17

Each of six 1000-step runs passed with zero numerical failures. Initial state
hashes match within each artifact's methods. Physical metrics below use only the
first episode, not later resets. Each first episode reached the configured timeout
at 250 steps (5 seconds); none terminated by failure. N=1 is not statistical
evidence of improvement. Latency is across all 1000 decisions, so has a different
sampling population from the first-episode physical metrics.

| Q | Method | Median / p95 decision ms | Mean height m | Mean tracking error m/s | Foot-load exceedance fraction |
|---|---|---:|---:|---:|---:|
| Height | Plain | 0.186 / 2.282 | .33594 | .13649 | .004 |
| Height | maxQ | 0.481 / 2.385 | .33178 | .18776 | .028 |
| Height | CBF | 30.661 / 72.090 | .33496 | .13835 | .008 |
| Contact | Plain | 0.186 / 2.271 | .33594 | .13649 | .004 |
| Contact | maxQ | 0.473 / 2.384 | .32417 | .22545 | .008 |
| Contact | CBF | 31.759 / 71.790 | .33581 | .19097 | .004 |

CBF maxima: height 92.87 ms; contact 93.49 ms. Earlier 50-ms measurements do not
generalize to this policy/threshold/trajectory combination. Batch runs have no
50-ms gate. Foot loads use world vertical force divided by realized bodyweight,
with the same contact artifact thresholds for every condition; this is not a
certificate of mechanical safety. Raw exceedances include terminal transitions.

## Capacity gate

Twenty-step CBF checks, same seed and fixed settings, one process at a time:

| B | Height median ms | Contact median ms | Result |
|---:|---:|---:|---|
| 16 | 104.94 | 117.95 | Both pass |
| 64 | 309.42 | 297.86 | Both pass |
| 256 | 1145.59 | 1110.21 | Both pass |
| 1024 | — | Not attempted | Height warmup OOM, additional 15.30 GiB requested |

B=1024 failure is a device-allocation failure, not a numerical controller result.
Sampled device usage reached 28455 MiB before failure; the 2-GiB free-memory
guard cannot prevent an allocation request larger than remaining memory.
Intermediate capacity was refined at resolution 64, followed by
plain/maxQ checks at the common batch. This is a measured practical limit, not
a proof of the largest possible batch under every allocator/hardware setting.

Refinement completed: both CBFs pass B=448 and B=512. Height CBF at B=576
fails warmup requesting another 8.62 GiB; B=640 fails requesting 9.57 GiB.
Plain and maxQ also pass for both artifacts at **B=512**. This is the largest
tested common batch at 64-world resolution; sizes 513–575 were not tested.
At B=512, height/contact CBF median decisions are 2192/2320 ms over the short
capacity probes, about 245/237 controller-world decisions per second. These
throughput figures exclude simulator stepping and logging, and are not total
simulation throughput. Statistical runs at B=512 stopped at the matching gate
described below; the planned comparison is incomplete.

## Blocker — initial-state hash mismatch

**Resolved by user approval:** accept documented numerical initialization
differences rather than require bitwise equality. The account below preserves
the original failed check; shared-snapshot restoration was not implemented.

The seed-17 height runs for plain/maxQ/CBF each completed 250 steps without
numerical failure, but their initial hashes differ. The driver stopped before
contact or subsequent seeds; no paired statistical summary was produced.
These three outputs remain pilot data, not accepted matched trials.

A separate initialization-only probe ran B=512, seed 17 in three fresh processes
(two ordinary starts and one with JAX initialized). Nominal masses/inertias,
friction and captured task fields/gains match exactly. Native initialization
outputs differ: qpos up to 1.39e-8, qvel up to 6.94e-7, acceleration warmstart up
to 2.93e-5, and derived mass/inverse-weight terms up to 7.63e-5. This reproduces
small non-bitwise initialization differences, including without JAX. It does not
retroactively certify the uncaptured initial arrays of the three pilot runs.

Evidence: `initial_state_probe.py`, `initial-{a,b,jax}.pt`,
`initial-state-differences.json`, and `statistical-runs.log` in the study root.
Changing the equality criterion needs explicit agreement; no tolerance has been
silently substituted. Preferred resolution is one saved initialization snapshot
per seed, restored into each evaluator, including realized native parameters,
integration inputs and task state, then checked before scoring. This is additional
study-only restoration work; it is not claimed implemented or verified yet.

## Approved numerical matching and resumed comparison

**Runs completed:** all 18 conditions finished without numerical failures.
Results below describe only 250-step/5-second episodes. The user subsequently
specified a continuous 20-second run; that follow-up has not been launched.

The three completed seed-17 height runs are retained with an explicit
`provenance_match_only` label: their arguments, policy/Q identities and observation
bindings match, but original initial arrays cannot be recovered. The independent
probe is supporting evidence, not a retrospective measurement of those runs.

Subsequent runs save native integration inputs, realized parameters and task
state in `initial-state.pt` under the temporary study directory. Matching requires
identical environment configuration, seed, artifacts and experiment arguments
(except method/output), plus exact randomized physical/task fields. Only these
initialized numerical fields allow differences:

| Field | Absolute tolerance | Relative tolerance |
|---|---:|---:|
| Native qpos | 1e-6 | 0 |
| Native qvel | 1e-5 | 0 |
| Acceleration warmstart | 1e-3 | 0 |
| Derived subtree mass/body inverse weight/DOF inverse weight | 1e-4 | 1e-5 |

These are declared experimental matching bounds, not proof of insensitive
trajectories or robust hardware behavior. Raw masses, inertias, friction and
gains are not covered by those tolerances. Matching diagnostics retain actual
differences; larger or unlisted differences stop the driver.

Preflight passed on the saved initialization probe arrays, rejected a deliberately
changed raw mass, and accepted the old runs only with the explicit legacy flag.
Scoped Ruff passed. Resumed command: simulation Python runs study-root
`statistical_runs.py`; log `statistical-resume.log`. No controller/physics settings
changed. A separate seeds-23/31 sensitivity summary will exclude the legacy
height group and require saved-array checks for every included pair.

## Completed 5-second comparison — recorded nominal-Q occupancy

Each row contains 1536 trajectories (512 worlds × seeds 17/23/31), each 250
post-action states. All first episodes timed out at 5 seconds, with zero failure
terminations and no censoring. Mean trajectory fractions therefore also equal
the pooled state fractions. `successor_q` is Q(s,pi(s)) at s1 through s250;
initial s0 was not recorded separately. No terminal continuation substitutions
occurred. Occupancy uses strict `>` as requested; no exact threshold ties were
observed, so the closed-set fraction is identical here.

Thresholds: height -1.9459633231163025; contact -0.13133063912391663. Both use
policy616. Height Q was trained under policy600: it is a deliberately mismatched
score, not a validated estimate of policy616's expected return.

| Q | Controller | Q(s,pi(s)) > threshold, % [95% CI] | Mean height, m | Tracking error, m/s | Contact-exceedance states, % |
|---|---|---:|---:|---:|---:|
| Height | Plain | 66.80 [64.54, 69.00] | 0.3322 | 0.1830 | 1.052 |
| Height | MaxQ | 67.14 [64.85, 69.41] | 0.3282 | 0.2422 | 2.706 |
| Height | CBF | 67.31 [65.14, 69.49] | 0.3319 | 0.1904 | 1.095 |
| Contact | Plain | 47.30 [46.82, 47.74] | 0.3322 | 0.1829 | 1.047 |
| Contact | MaxQ | 43.88 [43.59, 44.16] | 0.3226 | 0.2495 | 1.497 |
| Contact | CBF | 48.07 [47.65, 48.49] | 0.3296 | 0.2126 | 1.048 |

Intervals use 2000 whole-trajectory bootstrap resamples within seeds, with fixed
RNG seed 20261120, conditional on these seeds/configuration/calibration. They are
group intervals, not paired-difference tests. Tracking error is horizontal
velocity error norm; contact exceedance is any named foot exceeding its fixed
reference vertical force/bodyweight threshold (same reference for all rows).

| Q | Controller | Executed Q(s,a) >= threshold, % | Actual forward residual >=0, % | Mean action-change L2 | Batched decision median / p95, ms |
|---|---|---:|---:|---:|---:|
| Height | Plain | 66.53 | 66.84 | 0.000 | 0.25 / 2.28 |
| Height | MaxQ | 68.03 | 67.02 | 0.867 | 3.14 / 3.59 |
| Height | CBF | 67.29 | 67.31 | 0.132 | 2477.15 / 2761.25 |
| Contact | Plain | 47.50 | 47.64 | 0.000 | 0.25 / 2.30 |
| Contact | MaxQ | 58.12 | 42.73 | 0.880 | 3.14 / 3.60 |
| Contact | CBF | 50.62 | 47.99 | 0.199 | 2481.94 / 2762.77 |

Action change is policy-unit distance from nominal. Actual forward residual is
the agreed action-referenced condition evaluated using the evaluator's next
state, not the MJX predicted residual. Controller latency covers all 512 worlds,
excluding evaluator stepping/logging; it is not per-robot latency or complete
simulation throughput. Zero numerical failures is not barrier satisfaction.

Descriptively, neither intervention improved tracking. Contact MaxQ improved
current-action score occupancy but reduced nominal-policy state occupancy and
increased physical contact exceedance. Contact CBF raised nominal-Q occupancy
slightly while leaving contact exceedance essentially unchanged. Do not infer
long-horizon robustness, hardware safety, or universal intervention quality.

Command: simulation Python runs `summarize_occupancy.py <study-root>`.
Source logs: each run's `steps.jsonl`, `episodes.json`, `provenance.json`.
Output: study-root `occupancy-summary.json`; all expected first-episode state
counts and finite Q metrics checked. Scoped Ruff passed. Also generated
`statistical-summary-verified-initial-states.json` using `summarize_batch.py
<study-root> --batch 512 --seeds 23 31 --output <that-path>` without legacy
matching permission. This sensitivity summary excludes the seed-17 height
provenance-only limitation; both-seed comparisons pass saved-array matching.

## Realized discounted returns from existing recordings

Use each artifact's gamma=0.99 and sum the 250 recorded post-action rewards,
with no Q bootstrap or horizon tail. Each condition contains 1536 episodes.
No true failures occurred, so terminal conventions do not affect these sums.

Height reward is 0 inside the inclusive 0.32±0.05 m band and -1 outside.
Per-step heights were recorded, allowing exact reward reconstruction using the
same float32 arithmetic as the relabeler. Higher return is better.

| Controller | Mean height return [95% bootstrap CI] | Paired change vs plain [95% CI] |
|---|---:|---:|
| Plain | -2.9442 [-3.0441, -2.8500] | — |
| MaxQ | -3.0450 [-3.1454, -2.9477] | -0.1008 [-0.2003, -0.0059] |
| CBF | -2.9562 [-3.0537, -2.8605] | -0.0121 [-0.0760, 0.0481] |

Whole-world bootstrap within each seed, 2000 resamples, RNG seed 20261120;
intervals are conditional on the study setup and fixed calibration, with the
previously disclosed seed-17 height initial-array limitation. This measures
realized reward, not accuracy of the mismatched height Q. CBF does not show a
clear improvement over plain here; MaxQ's paired difference is negative.

**Contact logging gap:** only per-trajectory exceedance counts were saved, not
their timestamps or per-step foot forces. Exact discounted contact return cannot
be recovered. Do not infer it from Q, mean contact rate, or nondeterministic
simulation replay. Counts give exact undiscounted return and conservative bounds
on discounted return: place the negative events earliest for the lower bound,
latest for the upper bound.

| Controller | Exact mean undiscounted contact return | Possible mean discounted contact return |
|---|---:|---:|
| Plain | -2.6185 | [-2.5550, -0.2199] |
| MaxQ | -3.7435 | [-3.6383, -0.3157] |
| CBF | -2.6191 | [-2.5552, -0.2200] |

Those contact ranges are mathematical timing bounds, **not confidence intervals**;
they do not establish a discounted-return ranking. The forthcoming 20-second
study needs per-step reward or online discounted-return logging from step zero.

Reproduction: simulation Python `summarize_returns.py <study-root>`; output
`realized-returns.json`. Scoped Ruff passed. Exhaustive enumeration of all
5-step binary event sequences verified the contact bounds for every count;
height-boundary classifications matched Torch float32 reward arithmetic.

## Statistical design

Use the largest validated common batch and evaluation seeds 17, 23, 31, independent
of calibration. Primary units are matched first robot episodes. The configured
task timeout is 250 steps / 5 seconds; therefore the statistical runs need only
250 steps to complete those first episodes, rather than spending another 750
steps on later episodes that are excluded from this primary comparison. Earlier
failures are outcomes, not dropped samples. If any first episode is unfinished,
report it as censored. This is explicitly a short-episode comparison, not a
long-horizon robustness test.

Report each seed, pooled episode means and paired method-minus-plain differences.
Bootstrap whole environment episodes within each seed, not frames; report falls
separately from tracking/height/contact averages so shorter failed episodes do
not masquerade as improvements. Different methods use different action changes
and compute budgets; these are fixed-setting comparisons, not tuned-optimum
comparisons. Raw Q values are only compared within an artifact.

Evidence root: `/tmp/opencode/intervention-comparison-20261119/`.
`checks.json` holds commands, exit codes, memory samples and wall times;
each successful run has provenance, step logs, summary and `episodes.json`.
Study wrapper: [batch_evaluation.py](batch_evaluation.py). Production controller
code is unchanged for this study. Initial capacity driver/refinement scripts
are retained in the evidence root, not installed into the runtime.
