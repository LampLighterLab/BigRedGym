# Matched deterministic plain reevaluation

2026-11-20, trial phase. One128-world run of policy616's deterministic mean,
1000steps/20seconds; both rewards scored on the same trajectory. Saved starting
native/task states and domains match the prior studies exactly. Heldcommand
(1,0,0),clean observations,no pushes,no resets. Both rewards start at the first
post-action transition with discount weight1; gamma.99, no Q bootstrap.

## Results

| Controller | Height return | Contact return |
|---|---:|---:|
| Stochastic plain (prior runs) | -4.1002 | -2.8948 |
| Deterministic plain (new) | -3.1560 | -1.4038 |
| MaxQ (reward-specific prior runs) | -3.2895 | -1.5628 |
| CBF float64 (reward-specific prior runs) | -2.9446 | -1.1661 |
| Contact CBF, loose tolerance | not measured | -1.1656 |
| Contact CBF, float32 physics | not measured | -1.1430 |

Higher return is better. Reward columns have distinct meanings/scales and should
not be compared directly. Deterministic physical metrics: mean height0.33186m,
horizontal tracking error0.12967m/s, contact exceedance0.74219%, failures0/128;
all worlds completed1000steps. Evaluation loop6.67s excluding initialization.

Paired deterministic-minus-reference return differences,10000 whole-world
bootstrap resamples,seed20261120:

| Reference | Height gain [95% interval] | Contact gain [95% interval] |
|---|---:|---:|
| Stochastic plain | +0.9442 [0.5706,1.3132] | +1.4910 [1.2322,1.7528] |
| MaxQ | +0.1335 [-0.2158,0.4863] | +0.1591 [-0.0640,0.3833] |
| CBF float64 | -0.2114 [-0.4329,-0.0144] | -0.2377 [-0.3691,-0.1117] |
| Contact CBF loose tolerance | not measured | -0.2382 [-0.3706,-0.1119] |
| Contact CBF float32 | not measured | -0.2608 [-0.3952,-0.1309] |

In this conditional sample, deterministic plain clearly outperforms stochastic
plain. Its apparent advantage over MaxQ is not resolved by these intervals.
CBF retains an incremental reward gain over deterministic plain, substantially
smaller than its gain over stochastic plain. Height CBF's interval is near zero;
these unadjusted intervals are not multiple-comparison-corrected. This is one
seed and128paired domains, not general robustness/safety evidence. Height-Q
controllers retain the policy600-to616 mismatch. Cross-run Warp numerical
variation/batch layout differences remain despite exact initial-state matching.

## Trial verification

Helper `deterministic_evaluation.py` uses production PlainController, no critic
inference, and checks policy/reward/horizon/source-state compatibility with all
reference recordings. Scoped Ruff PASS. Run completed and independent CPU
reconstruction from saved float32 heights/foot loads matched every reward and
discounted return (absolute tolerance1e-12),1000step live masks and survivors.
No production code changed and no prior controller was rerun.

Evidence `/tmp/opencode/deterministic-matched-128-20261120/`:
initial-state.pt,provenance.json,steps.jsonl,summary.json. Adjacent `.log` records
the trial. Frozen simulation Python command runs the helper with policy616,
height/contact artifact paths from the original study, and references:

- height: `/tmp/opencode/height-three-way-128-20261120`
- contact: `/tmp/opencode/contact-three-way-128-20261120-r1`
- contact variants: `/tmp/opencode/cbf-model-variants-20261120`
- initial state: `/tmp/opencode/contact-paired-128-20261120/initial-state.pt`

Trial stopped after this verification; further edits/runs require approval.
