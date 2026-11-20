# Seed23 contact CBF shared-weight sweep

2026-11-20, trial. m_b=m_c=m for m1,m30,m100, one384-world evaluator and one
jitted vmapped Adam solve,128worlds/configuration,1000steps/20seconds. Retained
prior m10 baseline; no sequential controller runs or baseline rerun. Exact
initial states/domains restored from the seed23 four-way study. Policy616,
contact Q,float32 physics,tolerance1e-8,Adam2/lr.03,beta.9,tau.1,threshold
-0.13133063912391663 unchanged. Heldcommand(1,0,0),clean observations,no pushes,
no resets. All384 worlds survived the full horizon.

## Results

| m (both penalties) | Contact return | Physical exceedance | Tracking error (m/s) | Action distance |
|---|---:|---:|---:|---:|
| Deterministic plain (retained) | -1.5480 | 0.866% | **0.1273** | **0** |
| 1 | -1.4398 | 0.7734% | **0.1374** | **0.1090** |
| 10 (retained) | -1.3356 | **0.6547%** | 0.1465 | 0.1898 |
| 30 | -1.3721 | 0.6719% | 0.1467 | 0.1981 |
| 100 | -1.3369 | 0.6898% | 0.1474 | 0.2006 |

Higher return/lower other metrics preferred. All rows0/128failures.
Mean heights m1/m30/m100:0.33236/0.33185/0.33177m. Reward is the same recorded
gamma.99 discounted contact penalty, zero terminal reward/continuation and no
Q bootstrap. Physical exceedance and reward discounting measure different
aspects; their sample rankings need not coincide.

Paired return gain relative to retained m10,10000 whole-world bootstrap
resamples,seed20261120:

- m1: -0.1042,95%[-0.2173,+0.0120].
- m30: -0.0365,95%[-0.1255,+0.0477].
- m100: -0.0012,95%[-0.0775,+0.0758].

None establishes a return improvement over m10. m1 makes smaller action changes
and has lower tracking error, with numerically worse contact outcomes. The
m30/m100 action changes are close despite their weight difference. Two fixed
Adam updates are not a converged optimizer, and Adam normalizes gradients, so
increasing penalty weights does not imply proportionally larger corrections or
monotonic realized-return gains. That mechanism is a possible explanation, not
an isolated causal test. Defaults remain m10. Single-seed conditional evidence;
retained baseline ran in a different total batch geometry, with known Warp
numerical variation. Bootstrap intervals are not multiplicity-adjusted.

## Timing and verification

**421seconds total process time (7m01s)** including initialization/warmup, under
the requested10-minute limit. Evaluation loop330.37seconds. This is the combined
384-world batch, not a per-controller latency measurement. Timeout did not fire.

Scoped Ruff PASS. Study-only dynamic per-world penalty weights pass analytic
value/gradient equivalence against existing fixed-weight objectives. One
compiled solver receives all384 rows; no production code changes. Independent
verifier PASS: exact prior-source/group pairing,1000steps,live finite actions,
contact rewards/discounted returns to1e-12,physical counts and failures.

Frozen simulation Python runs `cbf_weight_sweep.py` with policy616, contactQ
`/tmp/opencode/contact_q_smoke/contact_q/data/100pct`, reference
`/tmp/opencode/contact-four-way-seed23-20261120`, output
`/tmp/opencode/cbf-weight-sweep-seed23-20261120`. `timeout600s` guards total process
time. Evidence includes provenance,initial-state.pt,steps.jsonl,summary.json,
elapsed.txt and adjacent `.log`. Trial stopped; no further experiments launched.
