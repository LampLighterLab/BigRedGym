# Seed23 simultaneous four-controller contact comparison

2026-11-20, trial. Policy616 and matching contact Q; one512-world evaluator,
128worlds/controller,1000steps/20seconds, no resets. Fresh seed23 domains and
starting states are copied from the first128 into all groups; exported native,
task and observation equality is checked. No seed17 snapshot reused. Held
command(1,0,0),clean observations,no pushes. Stochastic plain executes draw0;
MaxQ selects among8 paired Gaussian perturbations. Deterministic plain executes
the mean. CBF uses float32 prediction physics, inherited tolerance1e-8,
float64 Q/Adam,2updates/lr.03,beta.9,tau.1,weights10/10. Threshold remains the
seed1009 calibration value -0.13133063912391663, not recalibrated on seed23.

## Results

| Metric | Deterministic plain | Stochastic plain | MaxQ | CBF float32 |
|---|---:|---:|---:|---:|
| Discounted contact return (higher better) | -1.5480 | -3.2670 | -1.8867 | **-1.3356** |
| Physical contact-threshold exceedance | 0.8656% | 2.5555% | 1.3961% | **0.6547%** |
| Horizontal tracking error (m/s) | **0.1273** | 0.1655 | 0.1917 | 0.1465 |
| Mean height (m) | 0.3330 | 0.3296 | 0.3233 | 0.3318 |
| Mean action L2 distance from nominal mean | 0 | 0.8361 | 0.8810 | 0.1898 |
| Pre-action nominal Q>=threshold states | 46.677% | 45.538% | 43.602% | 51.091% |
| Failures /128 | 0 | 0 | 0 | 0 |

All worlds complete1000steps. Physical exceedance means any foot's world vertical
load/bodyweight exceeds that foot's fixed contact-reward threshold. It is not
the learned-Q threshold. Q occupancy is measured at pre-action states s0..s999;
it is not the post-action occupancy used in some earlier reports and does not
establish physical safety. Action distances are normalized policy-action units.

Paired differences against deterministic plain,10000 paired-world bootstrap
resamples,seed20261120 (pointwise95%,not multiplicity-adjusted):

| Method minus deterministic | Return difference | Exceedance difference (percentage points) | Tracking difference (m/s) |
|---|---:|---:|---:|
| Stochastic | -1.7189 [-2.0393,-1.3959] | +1.6898 [1.4305,1.9516] | +0.0381 [0.0352,0.0411] |
| MaxQ | -0.3386 [-0.5876,-0.0901] | +0.5305 [0.3430,0.7070] | +0.0644 [0.0604,0.0685] |
| CBF | +0.2124 [0.0399,0.3908] | -0.2109 [-0.3109,-0.1203] | +0.0192 [0.0162,0.0222] |

CBF improves contact outcomes but sacrifices tracking relative to deterministic
plain. MaxQ improves strongly over stochastic plain, yet loses to deterministic
plain on these metrics in this seed. This is compatible with seed17's unresolved
MaxQ/deterministic return difference, not a universal ordering or safety result.
No pooling across different batch layouts/seeds is implied by this report.

## Verification and reproduction

Scoped Ruff PASS. Single study run and independent verifier PASS: exact group
pairing,1000steps,active masks,float32-threshold contact rewards, discounted
returns to1e-12,physical counts/failures,recorded tracking/height/action/Q means.
Deterministic action distance is checked to be exactly zero on live rows.
Return includes the first post-action reward at discount1; gamma.99, zero
terminal reward/continuation, no Q bootstrap. All rewards/foot loads retained.

Frozen simulation Python runs `paired_contact.py --four-way --with-cbf
--mjx-dtype float32 --seed 23` with policy616 and contact artifact
`/tmp/opencode/contact_q_smoke/contact_q/data/100pct`. Output/evidence:
`/tmp/opencode/contact-four-way-seed23-20261120/` (provenance.json,
initial-state.pt,steps.jsonl,summary.json), adjacent `.log`. Verify with
`verify_paired_contact.py <output-directory>`.

Combined evaluation loop including logging118.39seconds, excluding setup/JIT
warmup. This is not isolated CBF latency. No production-controller changes.
Trial stopped after this verification; no additional seed or height run launched.
