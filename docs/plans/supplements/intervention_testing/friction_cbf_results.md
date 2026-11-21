# Low/high friction comparison — 2026-11-21

Seed37, one simultaneous384-world batch,128worlds/controller,1000steps/20s.
Each controller receives the same64 low-friction U[0.2,0.4] and64 high-friction
U[1.0,1.5] domains and exact initial states. Mass/inertia and PD-gain
randomization remain unchanged. Policy616/contact Q, frozen physical/Q
thresholds, float32 MJX, Adam2/lr.03,beta.9,tau.1,weights10/10. Clean
observations, heldcommand(1,0,0), no pushes/resets. All384worlds survive.

## Outcomes

| Friction | Controller | Contact return ↑ | Exceedance ↓ | Tracking error (m/s) ↓ |
|---|---|---:|---:|---:|
| Low | Deterministic plain | -5.2894 | 4.4063% | 0.3564 |
| Low | Nominal CBF | -4.7337 | 3.6391% | 0.3876 |
| Low | Privileged CBF | -4.5204 | 3.5828% | 0.3942 |
| High | Deterministic plain | -0.02957 | 0.003125% | 0.2790 |
| High | Nominal CBF | -0.01570 | 0.003125% | 0.2923 |
| High | Privileged CBF | -0.01501 | 0.001563% | 0.2915 |
| Overall | Deterministic plain | -2.6595 | 2.2047% | 0.3177 |
| Overall | Nominal CBF | -2.3747 | 1.8211% | 0.3400 |
| Overall | Privileged CBF | -2.2677 | 1.7922% | 0.3428 |

Return is recorded gamma.99 discounted contact penalty, zero terminal
continuation, no Q bootstrap. High-friction counts are only2/2/1 exceedance
frames across64000frames/controller, so this stratum supplies very little
information about contact-return improvements. Lower contact exceedance is not
proof of better locomotion: both CBF variants worsen tracking versus plain.

Paired return differences,10,000 whole-world bootstrap draws,seed20261121,
pointwise95% intervals; overall resampling preserves64+64 stratum sizes:

| Friction | Nominal minus plain | Privileged minus plain | Nominal minus privileged |
|---|---|---|---|
| Low | +0.5557 [0.1360,0.9758] | +0.7691 [0.3632,1.1764] | -0.2134 [-0.5631,0.1406] |
| High | +0.01388 [-0.00206,0.04369] | +0.01456 [0,0.04369] | -0.00069 [-0.00206,0] |
| Overall | +0.2848 [0.0718,0.4959] | +0.3918 [0.1887,0.5955] | -0.1070 [-0.2819,0.0699] |

Both CBF variants improve measured low-friction contact return versus plain in
this seed. The nominal-versus-privileged return difference remains unresolved;
the interval crossing zero is not equivalence. High-friction bootstrap
endpoints at zero reflect sparse events, not an established reliable advantage.

## Predicted feasibility versus actual successor Q

Both predicted margins b>=0,c>=0; count actual Q(s',pi(s'))<theta among those
live/nonterminated transitions. All1000successors are logged, no margin slack.

| Friction | Model | Predicted feasible | Actual successor outside |
|---|---|---:|---:|
| Low | Nominal | 21,767 | 1,734 (7.97%) |
| Low | Privileged | 20,767 | 0 |
| High | Nominal | 29,535 | 252 (0.85%) |
| High | Privileged | 30,341 | 0 |
| Overall | Nominal | 51,302 | 1,986 (3.87%) |
| Overall | Privileged | 51,108 | 0 |

Direct predicted successor membership alone, without both-margin feasibility:
nominal misses7149/34288low and874/35299high; privileged8/28780low and5/36686high.
Learned-Q membership is not physical safety. These are different closed-loop
trajectories, not an isolated same-state predictor comparison. Zero observed
privileged misses is not a general guarantee. Only one fresh seed was tested.

## Verification and reproduction

PASS: exact initial/native/task/domain pairing across methods, realized friction
ranges, nominal/live prediction overrides, matching artifacts/config, unchanged
evaluator through warmup, finite actions and1000steps. One vmapped256-row CBF
solve handles nominal/privileged groups; all384worlds step together, no sequential
controller runs. Independent NumPy reconstruction verifies raw rewards, returns,
physical rates, tracking/height/action metrics and failures, then computes
stratified paired intervals and successor counts. Scoped Ruff passes. Initial
lint caught three long metadata strings before simulation; corrected.

Total process **345seconds (5m45s)** including setup/warmup; rollout256.47seconds.
600-second timeout did not fire. No production code changes, no training.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false timeout --signal=TERM --kill-after=15s 600s \
  uv run --project environments/simulation --frozen python \
  docs/plans/supplements/intervention_testing/friction_cbf.py \
  --policy logs/go2trot/Nov13_21-02-10_contact-bw-1m-20261113/model_616.pt \
  --q-artifact /tmp/opencode/contact_q_smoke/contact_q/data/100pct \
  --reference /tmp/opencode/contact-four-way-seed23-20261120 \
  --output <new-output-directory>
uv run --project environments/simulation --frozen python \
  docs/plans/supplements/intervention_testing/verify_friction_cbf.py <output-directory>
```

Reference supplies frozen artifact/config/CBF settings only, not baseline
trajectories or results. Friction uses a separate seeded generator; realized
values in provenance/native snapshot supersede the configured startup range.
Nominal physics comes from a DR-off setup, not a sample average. Live native
state/warmstart/history remain available to both CBF variants, so nominal is a
parameter-information ablation, not a hardware state-estimation experiment.

Evidence: `/tmp/opencode/friction-cbf-seed37-20261121/` (initial and nominal
snapshots, provenance, steps.jsonl, summary.json, verification.json, elapsed.txt),
adjacent `.log`. No archival/commit requested and no todos added.
