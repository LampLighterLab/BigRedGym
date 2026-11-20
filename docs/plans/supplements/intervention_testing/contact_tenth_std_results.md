# Seed23 contact comparison: one-tenth action standard deviation

2026-11-20, trial. Only stochastic plain and MaxQ rerun: one256-world evaluator,
128worlds/controller,1000steps/20seconds. Restored exact seed23 domains and
native/task state from the previous four-way study. Same policy616/contactQ,
commands/no-push/clean-observation settings, paired Gaussian generator and
8candidate geometry. Both branches use0.1times the checkpoint action standard
deviation; stochastic executes draw0, MaxQ the highest-Q draw. No mean candidate.
The Q was not retrained for reduced sampling variance, so its training-policy
continuation semantics remain unchanged. No failure or reset occurred.

| Controller | Contact return (higher better) | Physical exceedance | Tracking error (m/s) | Mean action distance |
|---|---:|---:|---:|---:|
| Stochastic, original std (retained) | -3.2670 | 2.5555% | 0.16546 | 0.83606 |
| Stochastic,0.1std | -1.5738 | 0.8578% | 0.12785 | 0.08361 |
| MaxQ, original std (retained) | -1.8867 | 1.3961% | 0.19175 | 0.88096 |
| MaxQ,0.1std | -1.5052 | 0.7977% | 0.12942 | 0.08881 |
| Deterministic plain (retained) | -1.5480 | 0.8656% | 0.12732 | 0 |
| CBFfloat32 (retained) | -1.3356 | 0.6547% | 0.14653 | 0.18976 |

All rows have0/128failures. Reduced-std mean heights: stochastic0.33300m,
MaxQ0.33238m. Pre-action nominal-Q threshold occupancy46.620% /46.370%; these
are learned-return margins, not physical contact exceedance rates.

Paired-world return differences,10000bootstrap resamples,seed20261120:

- Reduced-std stochastic minus original stochastic: +1.6932 [1.3930,1.9918].
- Reduced-std MaxQ minus original MaxQ: +0.3814 [0.1620,0.6024].
- Reduced-std MaxQ minus reduced-std stochastic: +0.0685 [-0.0482,0.1896].
- Reduced-std stochastic minus deterministic: -0.0257 [-0.1290,0.0800].
- Reduced-std MaxQ minus deterministic: +0.0428 [-0.0803,0.1650].
- Reduced-std MaxQ minus retained CBF: -0.1696 [-0.3190,-0.0089].

Reducing sampling variance improves both methods here. Neither reduced-std
method has a resolved return difference from deterministic plain; MaxQ's gain
over reduced-std stochastic is also unresolved. Retained CBF has a higher return
but larger tracking error than the reduced-std methods. These pointwise95%
intervals are conditional on this seed and not multiplicity-adjusted. Restored
initial fields are exact; changed evaluator batch layout still permits Warp
trajectory variation. No universal ordering, equivalence or safety claim.

## Verification

Scoped Ruff PASS. Independent verifier PASS: exact source/group pairing,
1000steps, live masks, contact rewards, discounted returns to1e-12 and physical
counts/failures. Mean stochastic action distance is0.1times the original, as
expected from the unchanged noise stream. All worlds complete1000steps.
Loop8.13seconds excluding setup. No production edits or CBF/deterministic rerun.

Frozen simulation Python command: `paired_contact.py --seed 23 --std-scale 0.1
--initial-state /tmp/opencode/contact-four-way-seed23-20261120/initial-state.pt`
with policy616/contactQ and output
`/tmp/opencode/contact-tenth-std-seed23-20261120`. Adjacent `.log` records execution;
directory holds provenance,initial state,steps,summary and comparisons.json.
Original references: [seed23 four-way](contact_seed23_results.md).
Trial stopped after this verification.
