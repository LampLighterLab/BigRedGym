# Contact Q: stochastic plain versus MaxQ, one simultaneous batch

2026-11-20. One evaluator, 256 worlds: 128 paired domains per controller,
1000 shared control intervals at 0.02 s (20 seconds). No sequential controller
runs, no resets or 5-second timeouts. A true failure ends that world's scoring;
remaining worlds continue. Policy616 and matching contact Q, seed17, held
command (1,0,0), clean observations and no pushes. This is not a reproduction
of the old noisy mid-gait/disturbance protocol.

## Pairing and selection

The first 128 worlds' realized native parameters, integration inputs and task
state were duplicated into the second half before stepping. Exact equality of
all exported fields and current policy observations was asserted. Canonical
mass/inertia/friction caches were updated consistently; bodyweight uses realized
mass. No task/backend source changed; this restoration is study-local.

Each pair receives the same eight Gaussian perturbations at each step, scaled
by the checkpoint's learned action standard deviation. Stochastic plain takes
draw0; MaxQ uses the existing intervention selection helper to choose the
highest-Q draw. Each branch evaluates its own current observation. The exact
policy mean is not included. One action tensor advances all 256 worlds together.

## Results

Realized contact return: sum over live steps of `0.99**t * r'_t`, with reward -1
for any threshold-exceeding foot load, otherwise0. The artifact specifies zero
terminal reward and zero continuation after true failure. No horizon bootstrap.

| Metric | Stochastic plain | MaxQ |
|---|---:|---:|
| Mean discounted contact return | -2.8956 | **-1.5421** |
| 95% bootstrap interval | [-3.2628, -2.5327] | [-1.7851, -1.3111] |
| Physical contact-exceedance state fraction | 2.2445% | **1.1883%** |
| True failures / 128 | 1 | 0 |
| Mean scored control steps | 995.328 | 1000 |
| Mean height | 0.3280 m | 0.3222 m |
| Mean horizontal tracking error | **0.1712 m/s** | 0.1956 m/s |

Paired MaxQ-minus-plain return gain: **+1.3534**, bootstrap95%
**[+1.0581, +1.6440]**. Bootstrap uses10000 resamples of whole paired worlds,
seed20261120. Conditional on this one initialization seed/configuration and
candidate stream, not a multi-seed robustness or hardware-safety result. Physical
fractions and means use each world's scored pre-failure duration; physical
contact exceedance includes the terminal transition even though terminal reward
is zero. Different exposure durations are disclosed, not dropped.

Simulation/evaluation loop including logging took about11seconds, excluding
construction/warmup. No CBF or JAX model was used. This confirms a MaxQ benefit
over stochastic plain in this setup, with a tracking tradeoff. It does not by
itself establish why the prior deterministic-baseline comparison differed:
baseline, horizon, initial world set and random sampling stream also changed.

## Reproduction and verification

From the product root, frozen simulation environment:

```bash
uv run --project environments/simulation --frozen python \
  docs/plans/supplements/intervention_testing/paired_contact.py \
  --policy logs/go2trot/Nov13_21-02-10_contact-bw-1m-20261113/model_616.pt \
  --q-artifact /tmp/opencode/contact_q_smoke/contact_q/data/100pct \
  --output /tmp/opencode/contact-paired-128-20261120
```

Output path must be new; do not overwrite existing evidence. The directory holds
initial-state.pt, provenance.json, steps.jsonl and summary.json. The adjacent
`.log` contains run output. Per-step rewards and foot loads are retained, fixing
the previous contact-return recording gap. Checkpoint/critic identities and
study-script hash are recorded. Raw artifacts remain outside the repository.

Independent check:

```bash
uv run --project environments/simulation --frozen python \
  docs/plans/supplements/intervention_testing/verify_paired_contact.py \
  /tmp/opencode/contact-paired-128-20261120
```

PASS: exact initial pairing;1000 logged batched steps; stochastic index0 and
index ranges; first-episode live masks; independently recomputed contact reward,
discounted returns to1e-12 and physical counts/failures. Scoped Ruff passed after
wrapping preflight long lines. No full-suite run needed for these study-only
scripts; production implementation unchanged. Old/new controller equivalence
audit and deterministic-baseline isolation remain separate questions.
