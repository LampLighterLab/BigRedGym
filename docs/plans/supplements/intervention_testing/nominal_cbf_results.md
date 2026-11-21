# Fixed nominal versus privileged prediction — 2026-11-21

Only nominal CBF was newly run: 128 worlds, seed23, 1000 steps/20 seconds,
policy616 and the existing contact Q. Deterministic plain and privileged CBF
are retained from the seed23 four-way study. Exact saved initial states and
randomized domains were restored by world ID. This is not a simultaneous
comparison; batch-layout numerical variation remains a limitation.

## Results

| Controller | Contact return ↑ | Physical exceedance ↓ | Tracking error (m/s) ↓ | Action distance |
|---|---:|---:|---:|---:|
| Deterministic plain (retained) | -1.5480 | 0.8656% | 0.1273 | 0 |
| CBF nominal physics (new) | -1.3792 | 0.6672% | 0.1448 | 0.1896 |
| CBF privileged physics (retained) | -1.3356 | 0.6547% | 0.1465 | 0.1898 |

All rows: zero failures, all 128 worlds survive 1000 steps. Contact return is
the recorded gamma0.99 discounted penalty with zero terminal continuation,
without a Q bootstrap. Nominal CBF mean height: 0.33189m.

Paired nominal-minus-reference return differences, 10,000 whole-world bootstrap
draws, seed20261121, pointwise95% intervals:

- Versus deterministic plain: +0.1689 [ +0.0044, +0.3371 ].
- Versus privileged CBF: -0.0435 [ -0.1627, +0.0713 ].

Nominal CBF retains a measured contact-return advantage over deterministic plain
in this sample, at worse tracking. Its return difference from privileged CBF is
unresolved, not evidence of equivalence. Single-seed, retained-baseline evidence.

## Prediction feasibility changes materially

Both predicted margins b>=0 and c>=0, followed by actual successor nominal
Q below theta=-0.13133063912391663 (live, nonterminated transitions only):

| Model | Evaluable steps/world | Both predicted feasible | Actual successor outside |
|---|---:|---:|---:|
| Nominal (all logged successors) | 1000 | 54,623 | 3,048 (5.5801%) |
| Nominal (same observable horizon as retained log) | 999 | 54,578 | 3,045 (5.5792%) |
| Privileged (retained audit) | 999 | 52,310 | 0 (0%) |

Direct predicted successor membership alone, without both-margin feasibility:
nominal 11,915 misses /75,283 predictions over1000steps; privileged retained
audit5/65,263 over999steps. No numerical margin slack was used. These controller
trajectories differ: this is not a same-state isolated prediction-error test.
Learned-Q membership is not a physical safety label. The return metric can stay
similar while the prediction-feasibility audit deteriorates substantially.

## Implementation and verification

Nominal values come from the same task constructed with domain randomization
disabled, not the average of sampled domains. A one-world setup supplies fixed
mass/inertia, derived mass fields, geometry/pair friction and p/d gains to all
prediction rows. The helper changes only the owned prediction snapshot; live
integration state/warmstart, task history and other task inputs stay current.
Evaluator parameters and reward bodyweight remain randomized. This is a
parameter-information ablation, not a hardware-realistic state-estimation test.

Initial checks prove exact source pairing, config equality except world count,
matching artifact identities/prediction precision and unchanged evaluator state
through warmup. Parameter differences confirm actual nontrivial overrides of
mass, inertia, friction and both gains. All1000steps have finite live actions.
Independent NumPy verification reconstructs rewards, returns, physical rates,
tracking/height/action metrics, paired intervals and successor counts. PASS.
Scoped Ruff and whitespace checks pass; production code is unchanged.

Run time: **198seconds total process**, including nominal setup and compilation;
110.69seconds rollout loop. 600-second timeout did not fire. First preflight
failed before simulation because config comparison preceded derived-field
initialization; corrected by comparing after construction, without relaxing it.

Reproduction from product root:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false timeout --signal=TERM --kill-after=15s 600s \
  uv run --project environments/simulation --frozen python \
  docs/plans/supplements/intervention_testing/nominal_cbf.py \
  --policy logs/go2trot/Nov13_21-02-10_contact-bw-1m-20261113/model_616.pt \
  --q-artifact /tmp/opencode/contact_q_smoke/contact_q/data/100pct \
  --reference /tmp/opencode/contact-four-way-seed23-20261120 \
  --output <new-output-directory>
uv run --project environments/simulation --frozen python \
  docs/plans/supplements/intervention_testing/verify_nominal_cbf.py <output-directory>
```

Evidence: `/tmp/opencode/nominal-cbf-seed23-20261121-r2/` contains provenance,
nominal parameters, initial state, per-transition records, summary, elapsed time
and verification.json; adjacent `.log` records process output. Provenance retains
script/artifact/reference hashes and explicit parameter overrides. No baselines
rerun, no training, no todos, no commit or archival approval implied.
