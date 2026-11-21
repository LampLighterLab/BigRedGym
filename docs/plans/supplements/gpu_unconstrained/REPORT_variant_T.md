# Companion: variant T, an explicit trust region on the correction

Full record of the follow-up summarised in `REPORT.md` section 14. Same
experiment directory, same artifacts, same objective; only the added penalty
term differs. Read `REPORT.md` sections 2-6 first for the conventions.

## 14. Follow-up: an explicit trust region on the correction (variant T)

After the main study, one variant was proposed: give plain GD a trust region by
adding a penalty that keeps the correction inside the policy's own predicted
std. This section reports it as a labelled variant. The primary objective of
§2 is unchanged, and none of the numbers in §7-§9 move; the variant appears only
here.

### 14.1 The radius that exists in the artifact

The policy checkpoint carries a log-std head, and the exported weights contain
it as `actor_std`: a **fixed, state-independent** 12-vector of values
0.223-0.298 in action units. (Verified against
`actor_state_dict["std"]` in `model_600.pt`: maximum absolute difference 0.0.)
So "the predicted std" is a constant per-joint ellipsoid — the exploration
scale the policy was trained with — not a state-conditional uncertainty. It
cannot express "this state is unusual", which is the property a trust region
would most want.

How large are the corrections that actually help, in those units
(`scripts/sigma_dist.py`, RMS over joints of `delta / sigma`, 105 states)?

| setting | median | p90 | max | max single joint | decisions outside 1 sigma |
|---|---|---|---|---|---|
| Adam `K = 2` | 1.92 | 2.25 | 2.46 | 2.69 | 100 % |
| Adam `K = 4` | 2.43 | 3.29 | 4.77 | 5.38 | 100 % |
| GD `m = 10, K = 4` | 0.62 | 1.00 | 19.74 | 42.27 | 10.5 % |

Every useful Adam correction is already **2-5 sigma**. A barrier at `r = 1`
therefore does not describe a trust region around the policy's own behaviour;
it describes a region the useful intervention never visits. This is the first
quantitative answer to the proposal: the literal version (`r = 1`) is far too
tight, and the natural radius is ~3 sigma.

### 14.2 What was run

`trust_penalty` in `scripts/uncon.py`, off by default, adds
`lam * B(t)` to `L`, where `t = mean_i ((a_i - a0_i)/sigma_i)^2 / r^2` is the
squared RMS deviation in sigma units:

* `hinge`: `lam * max(0, t - 1)^2` — zero inside the radius, quadratic outside,
  `C^1` everywhere;
* `log`: an extended-value logarithmic barrier, `-lam * log(1 - t)` inside,
  continued with a `C^1` quadratic beyond `0.95` so that a large step cannot jump
  the wall into a flat region with no force.

Both are analytic in `a`, so they add **no model evaluations** and no latency.
The grid was `K = 4`, `m` in {10, 100}, `lr` in {0.03, 0.1, 0.3, 1.0},
`r` in {1, 2, 4}, `lam` in {10, 100}, both forms — all on the whole 105-state
bank (`results/trust_*.json`).

| setting | both ok (nominal 0.343) | mean min(b,c) | &#124;da&#124; median / max | median RMS (sigma) |
|---|---|---|---|---|
| Adam, no trust (reference) | 0.90 | -0.111 | 1.08 / 1.20 | 2.43 |
| Adam `r = 4, lam = 10` | 0.90 | -0.111 | 1.08 / 1.20 | 2.92 |
| Adam `r = 2, lam = 10` | 0.88 | -0.127 | 0.89 / 1.20 | 2.17 |
| Adam `r = 1, lam = 10` | 0.51 | -0.249 | 0.45 / 1.10 | 0.84 |
| GD `m = 10`, no trust (reference) | 0.57 | -0.092 | 0.48 / 9.43 | 0.62 |
| GD `m = 10, lr = 0.03, r = 2` | 0.41 | -0.300 | 0.06 / 1.30 | 0.12 |
| GD `m = 10, lr = 0.1, r = 2` | 0.50 | -3.0e20 | 0.16 / 2.8e22 | 0.33 |
| GD `m = 10, lr = 1.0, r = 4, log` | 0.00 | -7.1e96 | 6.3e97 / 6.6e98 | 4.4e3 |
| GD `m = 100`, no trust (reference, `beta = 0.9`, `tau = 0.05`) | 0.72 | -11.688 | 16.65 / 262.5 | 1.07* |
| GD `m = 100, lr = 0.3, r = 4, lam = 10` | 0.62 | -1.3e42 | 1.2e42 / 1.2e47 | 2.75 |
| GD `m = 100, lr = 0.03, r = 2, lam = 10` | 0.63 | -5.4e26 | 0.47 / 5.0e28 | 0.93 |

### 14.3 What the variant shows

* **The barrier cannot bound a step that is already outside it.** At `a0` the
  barrier is inactive, so the first step is plain GD's step; at `m = 100` that
  step is already ~13 units, i.e. ~50 sigma, deep outside the wall. There the
  hinge force is *linear in the overshoot*, which is a stiff spring integrated
  explicitly with a fixed step: the next step is larger, and the iteration
  diverges to 1e42 within four updates. Adding the barrier made GD strictly
  worse at every weight (compare `-11.7` unbounded with `-1.3e42` bounded).
* **The log form is the worst of the three.** Its curvature diverges at the
  wall, so the explicit step condition `lr * curvature < 2` fails immediately:
  0 % of states satisfied, actions at 1e97, 100 % torque saturation. A log
  barrier is a *method* (interior point with a decreasing `lam` parameter and a
  line search), not a term to drop into a fixed-step optimiser.
* **When the spring is stable, the intervention disappears.** At `lr = 0.03`
  and `m = 10` the barrier holds (no divergence, RMS 0.12 sigma) and the result
  is indistinguishable from doing nothing: 0.41 satisfied against 0.42 nominal,
  `min(b,c) = -0.300` against `-0.383`. The stable operating point of a
  position-space barrier is the no-op point.
* **A radius large enough not to bite is inactive.** Adam at `r = 4` reproduces
  the unbounded result exactly (0.90 / -0.111 / RMS 2.92 — the barrier's `r`
  is above the p90 of its own corrections, so it never binds). Adam at `r = 2`
  binds and costs 2 points of satisfied fraction and 0.016 of `min(b,c)`.
  Adam at `r = 1` halves the benefit: 0.51 against 0.90.
* **The trust region has to act on the step, not on the position.** Adam's
  per-coordinate normalisation limits each update *before* the new point is
  evaluated; a penalty can only complain afterwards. That is why the same
  objective is stable under Adam and divergent under GD (§17.6 shows the limit
  is soft, `1.67*lr` per update in the worst case, not `lr`).

### 14.4 Verdict on the proposal

**An explicit `-log` penalty on the policy's std does not work in a fixed-step
first-order loop, and a hinge version does not either**, for a structural
reason rather than a tuning reason: it is applied to the position, after the
step, so it cannot prevent the step that leaves the region, and its stiffness
then amplifies the excursion.

Two variants would be worth trying if the formulation is revisited:

1. **Project the action onto the sigma-ball after each update** (or clip the
   update, not the action). This bounds the iterate by construction and is what
   Adam's normalisation approximates; the brief forbade it, which is precisely
   why Adam's behaviour had to be reported as an implicit trust region.
2. **Adam with the barrier as a *terminal* penalty** (evaluated but not
   differentiated through, or differentiated only in the last update), so the
   radius shapes the objective without participating in the step recursion.

Neither changes the main conclusions of §11: the budget at `K = 2` is set by
the physics tangent pass, the residual ceiling is set by the return threshold
and the equal penalty weights, and the sharpest limitation is the critic's
validity off-distribution. A trust region tight enough to make GD safe (about
1 sigma) removes most of the intervention's benefit; one loose enough to keep
the benefit (3-4 sigma) does not bind at all.
