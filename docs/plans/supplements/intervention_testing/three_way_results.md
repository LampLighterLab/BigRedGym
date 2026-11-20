# Simultaneous stochastic plain / MaxQ / CBF comparison

2026-11-20. One384-world evaluator per reward,128worlds per controller,
1000lockstep20ms decisions, no resets; true failure ends physical scoring for
that world. Contact completed first; height then launched as requested. These
are not sequential controller runs. Each reward uses the same saved128 starting
domains/states from `/tmp/opencode/contact-paired-128-20261120/initial-state.pt`,
copied into all three groups with exact native/task/observation equality gates.

Policy616,seed17,heldcommand(1,0,0),clean observations,no pushes. Plain executes
Gaussian draw0; MaxQ takes argmax8, with paired noise perturbations per world.
CBF uses deterministic-mean nominal, Adam2/lr.03,beta.9,tau.1,weights10/10 and
the existing MJX collision approximation. CBF is independently batched at128;
all384 evaluator worlds advance together only after all actions are ready.

## Contact — verified result

Matching contact Q, threshold -0.13133063912391663, gamma.99, measured contact
reward -1 on any threshold exceedance,0 otherwise; zero terminal reward and
continuation. No Q bootstrap. All128 trajectories/controller survive20seconds.

| Metric | Stochastic plain | MaxQ | CBF |
|---|---:|---:|---:|
| Mean discounted return | -2.8948 | -1.5628 | **-1.1661** |
| Return bootstrap95% | [-3.2622,-2.5342] | [-1.8105,-1.3286] | [-1.3958,-0.9489] |
| Physical contact-exceedance states | 2.2617% | 1.2344% | **0.5727%** |
| Mean height (m) | 0.3283 | 0.3222 | 0.3306 |
| Horizontal tracking error (m/s) | 0.1689 | 0.1948 | **0.1505** |
| Failures /128 | 0 | 0 | 0 |

Paired return differences, whole-world bootstrap10000 resamples,seed20261120:

- MaxQ minus stochastic plain: +1.3320 [1.0357,1.6266].
- CBF minus stochastic plain: +1.7287 [1.4573,2.0082].
- CBF minus MaxQ: +0.3967 [0.1834,0.6161].

These are conditional single-seed results, not hardware or broad robustness
claims. There is no deterministic-plain group; CBF-versus-stochastic-plain gains
cannot isolate the contribution of the CBF intervention itself. Starting fields
are identical to the previous two-controller run, but trajectories are not
bitwise identical after changing simulator batch geometry (previous plain had
one failure, current plain has none); neither recording is silently replaced.

Evaluation loop including logging:534.47seconds (8.91minutes), excluding
construction/JAX warmup. Evidence `/tmp/opencode/contact-three-way-128-20261120-r1/`
holds source.py,provenance.json,initial-state.pt,steps.jsonl,summary.json. Adjacent
`.log` retains command output. The original attempt stopped before collection
on a study-wrapper mapping-name error; fixed via public model description.

Independent `verify_paired_contact.py` PASS: saved prior initial state matches;
all three groups paired exactly;1000steps,live masks,rewards,discounted returns
to1e-12,physical counts and failure totals. Scoped Ruff PASS. Production code
unchanged.

## Height — verified result

Same616policy and initial state; heightQ was trained under600, so explicit
`--allow-policy-mismatch` and separate matching616policy specification are used.
Threshold -1.9459633231163025; other CBF parameters unchanged. Reward0 inside
inclusive0.32±0.05m, -1outside,gamma.99. At failure use observed height reward,
then absorbing -1 for the remaining1000-step horizon; no infinite tail or
Q bootstrap. Physical metrics still stop at true failure. Contact-load metrics
use the same contact thresholds as the contact run.

Frozen simulation interpreter runs the study helper with `--with-cbf --reward
height --allow-policy-mismatch --policy-spec
/tmp/opencode/intervention-comparison-20261119/policy_spec.json`, the saved
initial state, policy616, and heightQ
`/tmp/opencode/height-q-exp-20261110-final-0p05-fair-v1/100pct`.
Output `/tmp/opencode/height-three-way-128-20261120`, adjacent `.log`.
Exact height is recorded at each step. Independent reconstruction PASS:
initial snapshot equality,1000steps,live masks,float32 height-band reward,
discounted returns to1e-12,contact counts and failure totals. All worlds survive
the full20seconds; no absorbing failure rewards were needed in this run.

| Metric | Stochastic plain | MaxQ | CBF |
|---|---:|---:|---:|
| Mean discounted height return | -4.1002 | -3.2895 | **-2.9446** |
| Return bootstrap95% | [-4.5881,-3.6442] | [-3.6717,-2.9346] | [-3.3080,-2.6163] |
| Mean height (m) | 0.3283 | 0.3279 | 0.3318 |
| Horizontal tracking error (m/s) | 0.1689 | 0.1860 | **0.1309** |
| Contact-exceedance states | 2.2664% | 2.2938% | **0.7742%** |
| Failures /128 | 0 | 0 | 0 |

Paired return differences with the same whole-world bootstrap protocol:

- MaxQ minus stochastic plain: +0.8107 [0.4199,1.2143].
- CBF minus stochastic plain: +1.1556 [0.8142,1.5160].
- CBF minus MaxQ: +0.3450 [0.0650,0.6589].

Loop including logging542.21seconds (9.04minutes), excluding setup/warmup.
Single-seed conditional evidence; policy mismatch remains explicit. Higher mean
height alone is not the height-band objective. As in contact, there is no
deterministic-plain arm, so the CBF intervention's benefit over its own nominal
mean policy is not isolated. Both reward comparisons are now verified; no
additional simulations launched.
