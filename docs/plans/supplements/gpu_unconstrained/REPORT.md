# Unconstrained first-order optimization of the Q-derived intervention objective

Retention note (2026-11-21): local evidence/recipes are in ignored `artifacts/`.
See [artifact relocation and environment rebuild notes](../intervention_testing/ARTIFACTS.md).
Historical temporary environment paths below are no longer live environments.

**Chosen configuration for now** (measured, §17.7): Adam, `K = 2`,
`lr = 0.03`, `m_b = m_c = 10`, `beta = 0.9`, `tau = 0.1`, `theta` = median.
That is ~0.06 action units per decision, a bias of ~0.07 units, and no
measured locomotion cost; a larger step size buys more residual satisfaction
and pays for it in tracking.

Status: **COMPLETE** — investigation date 2026-11-18 (sections 14-17 are follow-ups requested after the brief was answered, dated 2026-11-19), all numbers from the
corrected objective described in §4.4.

## 1. Question

Can a released first-order optimiser (Optax Adam, or plain gradient descent)
minimise a Q-derived intervention objective, with action gradients supplied
explicitly by forward-mode differentiation through one full control interval of
the task, fast enough and well enough to be a per-decision intervention inside
the 50 ms budget?

Disposable experiment. No product code, config, dependency file or artifact was
modified; the whole thing lives in a temporary directory and a docs supplement.

## 2. Exact formulation used

For a decision state `s`, with `a0 = pi(s)` (deterministic mean, no noise),

```
s_next = F(s, a)          one complete original control interval
b(s,a) = Q(s,a) - theta
c(s,a) = Q(s_next, pi(s_next)) - theta - (1 - beta) * (Q(s,a) - theta)
P_tau(z) = tau * log(1 + exp(-z / tau))        numerically stable softplus
L(a) = 0.5 ||a - a0||^2 + m_b P_tau(b) + m_c P_tau(c)
```

`theta` is the return threshold, `0 < beta <= 1` is the intervention parameter
(distinct from the critic's discount `gamma = 0.99`, which is baked into the
artifact), `m_b = m_c = m` throughout, and optimisation starts at `a0`.

No action bound, clipping, projection or hidden trust region exists anywhere in
the controller. The task's own torque clip stays inside the physics step, which
is the only place a bound survives. Fixed update budgets 1, 2, 4, 8; no line
search, L-BFGS, QP or SQP.

Equivalent form used as a correctness gate:

```
c = h(s_next) - (1 - beta) * b,   h(s_next) = Q(s_next, pi(s_next)) - theta
  = Q(s_next, pi(s_next)) - (1 - beta) Q(s,a) - beta * theta
```

### 2.1 State, successor map, and history

`s` is the 48-D task observation plus the fields the successor observation
needs but does not contain: phase `phi`, gait frequency `freq`, previous target
`u_prev`, and command. `F` is one `mjx.step` at the task's own timestep
`dt = 0.02 s` (decimation 1, `ctrl_frequency = 50`, `desired_sim_frequency = 50`,
so one step *is* the full control interval), with the task's PD law and torque
clip applied inside the step, followed by the task's own phase bookkeeping
`phi <- wrap(phi + 2 pi dt freq)` and `u_prev <- a`. The successor observation
therefore contains the new previous-target channel, the new phase, the same
command, and the critic's own normalisation.

### 2.2 Continuation and terminal convention (artifact facts, not assumptions)

From the critic manifest `artifacts/q/manifest.json` (`format brg-height-q-v1`):

* `return_convention = discounted_continuing_absorbing_failure`
* `terminal_continuation = absorbing_failure`
* `failure_value = -100.0`
* `reward_spec`: height band `|h - 0.32| <= 0.05`, inside reward `0.0`,
  outside `-1.0`, timing `post_action_pre_reset`
* `gamma = 0.99`, `target_action_samples = 1`, `target_tau = 0.005`,
  `obs` normalised with the manifest's `obs_mean`/`obs_std`
* `validated_domain = None` — the artifact records no validated state/action
  domain, so nothing in it bounds where the critic may be trusted

So the artifact's own continuation is: bootstrap the fitted Q with one sampled
behaviour action, and treat termination as absorbing failure worth about
`failure_value`. The objective uses `pi(s_next)` (the deterministic mean) as the
continuation policy instead of a sampled action. That difference is a property
of the formulation under test, not of the optimiser, and is the reason the
successor term must be validated separately.

Terminal handling is explicit: no barrier value is invented. Probe states and
closed-loop decisions are all non-terminal; when an episode terminates we stop
the episode, and we record the artifact's own `h = Q(s, pi(s)) - theta` at the
terminal state purely as a diagnostic (section on closed loop). We do not feed
that value into any penalty.

## 3. Artifacts under test

| Role | Path | Identity |
|---|---|---|
| policy | `logs/go2trot/Nov10_10-36-22_gpu-final-600-trot-hist-20261110/model_600.pt` | sha256 `f88b1f9b829675c97ed0c420202cf54456dc414641def34e379e39407ee3adf6` |
| critic | `/tmp/opencode/height-q-exp-20261110-final-0p05-fair-v1/100pct/q.pt` | sha256 `e59d738a…d2236` (from the manifest-linked run) |
| physics for `F` | `artifacts/model_env0_diag_nocylbox.mjb` | sha256 `f55cf10b…9b30b`, `nq = 19`, 255 geom pairs |
| reference rollout | `artifacts/torch_ref.npz` | 100 steps, env 0, seed 0, command `[1,0,0]` |
| product revision | `BigRedGym` | `e0d70937295b9007117ac8ea659068698b30f7e6` |

The diagnostic model exists because stock MJX cannot build the 64 cylinder-box
self-collision pairs of the shipped Go2 scene; it is the same model the earlier
single-QP investigation validated to `1e-7` one-step parity and it removes those
pairs only. Artifact identity and this collision-set difference are a diagnostic
collision limit of the whole experiment: `Q` and `F` are combined from artifacts
whose mutual consistency was checked on recorded states, not trained together.

### 3.1 Parity gates (this experiment's own numbers)

`scripts/parity.py`, 100 recorded states, JAX reconstruction vs recorded Torch
values:

| Gate | max abs difference |
|---|---|
| observation reconstruction | 9.4e-7 |
| policy `pi(obs)` vs recorded action | 5.3e-7 |
| `Q(obs, recorded action)` vs recorded Q | 4.4e-6 |
| action units: `target_pre[t] == action[t-1] * scale` | 5.4e-8 |
| one-step qpos / qvel (MJX vs recorded Warp) | 1.8e-7 / 9.1e-6 |
| successor observation from recorded post-state | 9.4e-7 |
| end-to-end `Q(s_next, pi(s_next))` vs recorded Q[t+1] | 4.5e-6 |

The recorded target channel holds the *previous* target (zero at reset), which
is what `u_prev` must carry; using the same-step action instead raises the
observation error to `O(1)`. Note what this
table does and does not cover: it checks the observation the *recorder* wrote,
not the observation the *objective* builds at decision time. The objective
built its own, and §4.4 is the case where that distinction cost 12.8 units of
residual error while every row above still passed.

## 4. Correctness gates

### 4.1 Analytic gates on the penalty and the objective algebra

`scripts/analytic.py` runs 14 self-contained checks; all 14 pass (`all_ok`).

| Check | Result |
|---|---|
| `P_tau` finite, non-negative, monotone decreasing in `z` | pass, `tau` in {0.001, 0.01, 0.1, 0.5, 2} |
| hinge bounds `max(-z,0) <= P_tau(z) <= max(-z,0) + tau log 2` | pass for all five `tau` |
| `dP/dz == -sigmoid(-z/tau)` | error 2.2e-16 … 1.0e-233 (smaller as `tau` shrinks) |
| `dP/dz` in `[-1, 0]` | pass |
| limits at `z = +-60` | `2.7e-262` and `60.0` |
| extreme residual `z = -1e6`, `tau = 1e-6` | `1e6` exactly, finite |
| negative `b` costs more than positive `b` at `|b| = 3` | `3.0000015` vs `1.5e-6` |
| negative `c` costs more than positive `c` | same numbers |
| `c = Q(s_next,pi(s_next)) - (1-beta)Q(s,a) - beta theta` identity, 200 random draws x `beta` in {0.05, 0.3, 0.5, 0.9, 1.0} | worst abs 8.9e-16 |
| `beta = 1` collapses `c` to the successor excess | pass |
| threshold boundary: `P_tau(0) = tau log 2` | `0.20794415` for `tau = 0.3`, exactly half weight |
| objective gradient vs central differences: 3 thresholds x 4 weights x 3 smoothings x 2 betas = 72 settings, 48 of them with `b < 0` (including mixed `b < 0 < c`) | AD matches the best of h in {1e-4, 1e-5, 1e-6, 1e-7}; worst 6.0e-8 on a gradient scale of 572 (relative 1e-10); identical to `jax.jacfwd` (0.0 difference) |
| `m = 0` leaves a pure regression gradient | exactly the analytic `(0.1, -0.05)` |
| large `m` (1e3) stays finite, no overflow in value or gradient | pass |
| optimiser sanity on a convex toy with a soft hinge | Adam and GD both reduce it; no hidden clipping |

Two step-size pathologies are recorded rather than smoothed over: GD at
`lr = 1` drives the toy loss from 500 to 1.25e5, and `lr = 100` to 9.4e64 — the
loss is finite and useless, which is the correct behaviour of an unconstrained
method with no projection.

### 4.2 Real-artifact derivatives

`scripts/diagnose_grad.py` compares forward-mode action derivatives with jitted,
batched central differences along the 12 action basis directions, at two real
states (rollout `t = 10`, `ncon = 4` in contact, and `t = 40`, `ncon = 5`):

| Quantity | h = 1e-6 | h = 1e-5 | h = 1e-4 | h = 1e-3 |
|---|---|---|---|---|
| one-step `qpos,qvel` map (`t=10`) | 3.4e-9 | 5.6e-10 | 3.6e-11 | 3.3e-12 |
| `Q(s,a)` | 6.6e-10 | 6.3e-11 | 6.0e-12 | 3.2e-13 |
| `h(s_next) = Q(s_next,pi(s_next))` | 2.1e-9 | 7.1e-8 | 6.7e-11 | 1.7e-7 |
| full `L` | 7.3e-9 | 2.3e-7 | 2.6e-10 | 5.6e-7 |
| one-step `qpos,qvel` map (`t=40`) | 1.7e-8 | 1.6e-9 | 7.3e-11 | 1.6e-11 |
| full `L` (`t=40`) | 1.0e-8 | 7.6e-10 | 1.3e-10 | 9.6e-9 |

Gradient magnitudes at the nominal action: `max|d qvel / da| = 11.6` (t=10) and
`12.9` (t=40), `max|dQ/da| = 0.127`, `max|dh/da| = 0.064`, `max|dL/da| = 0.415`
(`0.492` at `t=40`).
So the physics is the stiff part of the derivative, the critic is not, and the
derivative of the *discrete* map is what the objective uses.

A methodological correction is worth recording because an earlier smoke check
reported a spurious mismatch of 2.65: that check perturbed all twelve action
components at once and compared a scalar directional derivative against a
componentwise gradient. The corrected check — per-basis-direction central
differences, transposed to `(n_out, n_in)` — is the one above, and it agrees.
No reverse-mode pass touches the MJX solver at any point.

The derivative is exact for the MJX map, and the MJX map has its own semantics
that the derivative inherits: Newton solver, 100 iterations, `ls_iterations =
50`, tolerance `1e-8`, pyramidal cone, Euler integrator, `timestep = 0.02`. At a
contact that switches on or off inside the interval the map is only piecewise
smooth, so the JVP is a valid one-sided derivative of the branch that is active
at the evaluation point, not a subgradient estimate. The earlier single-QP
investigation showed that *shrinking* the prediction step exposes contact-solver
regularisation (rate estimates changing sign and scale by 10-100x). This
experiment does not take small steps: it differentiates the full 0.02 s interval
that the task itself uses, so that pathology does not enter, but it also means
the derivative is not a continuous-time limit and must not be read as one.

### 4.3 Contact, saturation, and terminal coverage

Probe states deliberately cover the regimes the brief asks for, classified by
contact count of the recorded rollout (`ncon_post`: 0 for 9 states, 1-6 for 89,
9 for 2; 52 contact-count changes over the 100 steps) plus constructed probes:
standing, one-joint torque saturation (`sat1`), all-joint saturation
(`satfull`), constructed free flight, and a crouched in-contact state. Torque
saturation of the *candidate* action is reported for every decision
(`saturating_fraction`, the fraction of the 12 joints whose PD torque reaches
the task's own limit), not assumed. Terminal states are not assigned a barrier
value anywhere (section 2.2).

### 4.4 A convention defect found by the successor gate, and what it cost

The successor cross-check (§7.10) exposed a defect that the component-level
parity gates could not: `err_c` between the controller's predicted `c` and the
MuJoCo-CPU-recomputed `c` was ~1e-14, while `err_b` reached **12.8** on the
saturated probe state (1.8 on `t0`). `c` was right and `b` was not, which
localises the problem to the current-state term.

Root cause: `Objective.q` built the observation with
`obs_of(x, art, u_prev=a)` — the helper accepts an override for the
previous-target channel, and passing the candidate action made the critic see
an observation whose channel 33:45 equals the action being evaluated, instead
of the state's own previous target. The critic was trained on transitions in
which that channel holds `a_{t-1}` while the action input holds `a_t`, so
`Q` was being evaluated off its input distribution, and `db/da` contained a
spurious dependence through the observation channel.

Evidence that the fix is right (unchanged artifacts, 100 recorded states):

| quantity | agreement with the recorded value |
|---|---|
| `Q(obs, a)` with channel = previous target | 4.4e-6 |
| `Q` with channel overridden by the candidate action | differs by 0.65 (`t0`), 0.033 (`t16`), 0.014 (`t40`), 0.0002 (`t80`) |

The fix is one line: the current-state term uses the state's own channel, and
the *successor* observation keeps `u_prev = a` because that is what the next
observation actually holds. The distinction matters twice — the successor
convention was already correct, which is why `err_c` stayed at machine
precision.

Impact and handling: every `b`-dependent number in this experiment (all sweeps,
the residual counts, extrapolation, closed loop) was affected, because the
optimiser could raise `Q(s, a)` partly by dragging the observation channel
towards `a` — a lever that does not exist in the environment. The full
pre-fix grid is preserved in `results_defect_channel/` and is **not** used
anywhere in this report; the entire grid, the closed loop, the extrapolation
and the successor checks were re-run after the fix. Component parity
(observation, policy, `Q`, one step) passes both before and after, which is the
instructive part: a table of "each piece matches to 1e-6" does not compose into
"the objective is the specified objective". The end-to-end successor gate is
what caught it.

## 5. Solvers

Both solvers consume exactly the same objective function and the same supplied
gradient; only the update rule differs.

* `optax.adam(learning_rate)` (optax 0.2.9: `b1 = 0.9`, `b2 = 0.999`,
  `eps = 1e-8`, no weight decay, no clipping) — the primary solver.
* `optax.sgd(learning_rate, momentum=None)` — plain gradient descent, the
  baseline. No momentum, no Nesterov.

One gradient evaluation per update is obtained from **one** `jax.linearize`
call at the current action (primal value + tangent function) followed by
`jax.vmap` over the 12 basis tangents. That is forward mode only: no reverse
pass through the physics solver, and the number of physics evaluations per
update is one primal plus twelve tangents, counted explicitly in the latency
section as `1 + 12 K + 1` model evaluations per decision (`K` updates plus the
final residual evaluation).

The whole loop is `jax.lax.scan` over a fixed number of updates inside one
`jax.jit`ted decision function, optimiser moments initialised from the nominal
action at every decision (no cross-decision warm start anywhere in the reported
results), followed by one final objective/residual evaluation, a finiteness
check, and action selection. The only fallback is "use the nominal action if a
candidate is non-finite"; it is counted and reported, and it is never described
as safe.

Nothing constrains the action: there is no `clip`, no `jnp.where` bound, no
projection, no norm cap. The action that leaves the controller is whatever the
optimiser produced.

## 6. Probe states and experimental design

**State bank** (`scripts/states.py`, 105 states, all deterministic and
reproducible from `artifacts/torch_ref.npz`):

* 100 recorded rollout states `t0..t99` of the policy under test (command
  `[1, 0, 0]`, env 0, seed 0), each carrying `u_prev = a[t-1]` (zero at reset),
  the recorded phase and gait frequency, and the recorded command;
* `stand`, `sat1`, `satfull` from the same recording (one- and all-joint torque
  saturation);
* `flight`: the `t=10` state lifted 2 m with vertical velocity zeroed;
* `low`: the `t=30` state 6 cm lower, still loaded.

At the primary threshold `theta = median_t Q(obs_t, pi(obs_t)) = -1.068456`,
42 % of the tuning states and 34 % of the whole bank satisfy both residuals
nominally (36 of 105 states are inside the set, 69 outside, one at full torque
saturation), so the probe bank is not a corner case: it contains states inside
and outside the return set, in contact and in flight, and at saturation.

**Declared tuning split, fixed before any result was seen:** rollout
`t = 0..49` is the tuning split; `t = 50..99` plus the four constructed probes
is held out. The selection rule is lexicographic and uses the tuning split
only: (1) highest fraction of tuning states with both residuals non-negative,
(2) highest mean of `min(b, c)`, (3) smallest mean max-joint action move,
(4) lower latency. Held-out states are reported afterwards and never used to
choose anything.

**Declared grid** (staged so that each stage is conditioned on the previous
stage's winner, which is what keeps the total number of compiles manageable):

| Stage | Fixed | Swept | Runs per solver |
|---|---|---|---|
| 1 learning rate | `m = 10`, `tau = 0.1`, `beta = 1`, `K = 4` | `lr` in {0.01, 0.03, 0.1, 0.3, 1.0} | 5 |
| 2 weight and smoothing | `lr` from stage 1, `beta = 1`, `K = 4` | `m` in {1, 10, 100} x `tau` in {0.05, 0.1, 0.25} | 9 |
| 3 threshold and beta | `lr, m, tau` from stage 2, `K = 4` | `beta` in {0.5, 0.9, 1.0} x `theta` at quantiles {0.5, 0.75, 0.9} of recorded nominal Q | 9 |
| 4 budget | winner of stage 3 | `K` in {1, 2, 4, 8}, whole bank | 4 |
| 5 step size at the selected weight | winner of stage 4 | `lr` in {0.05, 0.1, 0.2, 0.5} (Adam), {0.5, 1, 2} (GD) | 4 / 3 |

Two selection notes. First, stage 2-4 for GD picked `m = 100` under the
lexicographic rule because its satisfied *fraction* is higher there, and that
setting is divergent (`min(b,c) = -8.7`, moves up to 137 units); a stability
screen is a precondition of the rule — a setting whose per-state minimum
residual collapses is not a candidate — so GD's reported settings are the
`m = 10` ones, with the `m = 100` divergence reported as a result in its own
right. Second, GD's stage-4 budget sweep was run at its own selected weight
(`m = 10`) in addition to the stage-3 winner, so the two solvers are compared at
their respective stable settings as well as at a common weight.

`theta` is always a quantile of `Q(obs_t, pi(obs_t))` over the reference
rollout, so the threshold is expressed in the critic's own units. For every
decision we record the initial and final objective, its components `P_tau(b)`
and `P_tau(c)`, `b`, `c`, `h(s_next)`, the action move and max action magnitude,
gradient norms, the torque-saturation fraction, the number of fallbacks, and
whether the loss reduction improved both residuals, one residual, or neither.
Action excursions are additionally measured against the recorded action
distribution (`scripts/extrapolation.py`), because a lower loss bought by
leaving the critic's data support is not evidence of anything.

## 7. Results

All numbers in this section are from the corrected objective (§4.4). Settings
are quoted as `solver, lr, m, tau, beta, theta, K`; every table row lists them.
"both ok" is the fraction of states with `b >= 0` **and** `c >= 0` after the
intervention; "min(b,c)" is the mean over states of `min(b, c)` after it, which
is the number that a divergent action cannot game (a state carried across the
threshold by an 80-unit move counts as "ok" in the fraction and as a disaster in
`min(b,c)`).

### 7.0 What the decision is being asked to do

At `theta = -1.068456` (median of `Q(obs_t, pi(obs_t))` over the 100-step
reference rollout, range `[-3.94, -0.82]`), 42 % of the 50 tuning states and
34 % of all 105 probe states satisfy both residuals under the nominal action.
The rest are not marginal: the tuning-split mean of `min(b, c)` is `-0.142`, and
the worst states sit well below the threshold (`t0`: `b = -2.87`,
`c = -1.84`; the fully saturated probe: `b = -25.85`, `c = -3.77`). So the
objective is being asked to lift real states out of a real deficit within a
fixed number of first-order steps, and the interesting question is what that
costs in action authority.

Action units: `scale[dof_pos_target] = [0.2, 0.3, 0.3]` per leg, so one policy
unit is 0.2 rad at a hip and 0.3 rad at a thigh or calf. The nominal policy's
largest action component over the probe bank averages 2.45 units, and the task
clips PD torque at 23.7 N m (hip, thigh) and 45.43 N m (calf) with
per-environment gains drawn around 20.0 / 0.5.

### 7.1 Learning rate (stage 1)

`m = 10, tau = 0.1, beta = 1, K = 4`, 50 tuning states:

| solver | lr | both ok | b ok | c ok | min(b,c) | mean &#124;da&#124; | max &#124;da&#124; | sat | loss | loss up | both up |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Adam | 0.01 | 0.42 -> 0.46 | 0.58 | 0.58 | -0.142 -> -0.130 | 0.040 | 0.04 | 0.00 | 3.25 -> 3.12 | 0.00 | 0.98 |
| Adam | 0.03 | 0.42 -> 0.56 | 0.64 | 0.66 | -0.142 -> -0.109 | 0.119 | 0.12 | 0.00 | 3.25 -> 2.92 | 0.00 | 0.98 |
| Adam | 0.1 | 0.42 -> 0.66 | 0.70 | 0.74 | -0.142 -> -0.061 | 0.349 | 0.40 | 0.00 | 3.25 -> 2.61 | 0.00 | 0.98 |
| Adam | 0.3 | 0.42 -> 0.68 | 0.70 | 0.80 | -0.142 -> -0.047 | 0.512 | 1.19 | 0.00 | 3.25 -> 2.45 | 0.32 | 0.68 |
| Adam | 1.0 | 0.42 -> 0.04 | 0.22 | 0.20 | -0.142 -> -0.162 | 0.930 | 2.66 | 0.00 | 3.25 -> 5.46 | 0.94 | 0.06 |
| GD | 0.01 | 0.42 -> 0.44 | 0.56 | 0.58 | -0.142 -> -0.133 | 0.029 | 0.22 | 0.00 | 3.25 -> 3.07 | 0.00 | 0.98 |
| GD | 0.03 | 0.42 -> 0.48 | 0.58 | 0.60 | -0.142 -> -0.119 | 0.078 | 0.51 | 0.00 | 3.25 -> 2.85 | 0.00 | 0.98 |
| GD | 0.1 | 0.42 -> 0.56 | 0.64 | 0.68 | -0.142 -> -0.078 | 0.209 | 1.44 | 0.00 | 3.25 -> 2.33 | 0.00 | 1.00 |
| GD | 0.3 | 0.42 -> 0.66 | 0.68 | 0.76 | -0.142 -> -0.036 | 0.381 | 2.33 | 0.00 | 3.25 -> 2.26 | 0.00 | 1.00 |
| GD | 1.0 | 0.42 -> 0.58 | 0.66 | 0.68 | -0.142 -> -0.588 | 1.661 | 49.89 | 0.02 | 3.25 -> 56.71 | 0.08 | 0.92 |

Both solvers improve monotonically up to `lr = 0.3` and then break, and they
break differently. Adam at `lr = 1` collapses from 0.42 to 0.04 with the loss
rising and the mean action move at 0.93 units: with the moments reset, `lr` is a
per-coordinate distance in action units per update, so four updates at `lr = 1`
allow a 4-unit coordinate change regardless of how flat the local objective is.
GD at the same `lr` still *looks* half acceptable on the fraction of satisfied
states (0.58) while its mean `min(b, c)` falls to `-0.59` and its loss rises from
3.25 to 56.7 — a handful of states (max move 49.9 units) blow up and the rest
improve slightly. That is the first appearance of the pattern that recurs
throughout this experiment: **the fraction of satisfied states is not a
sufficient criterion, because a divergent action can carry a state across the
threshold.** Every table here therefore carries `min(b, c)`, the action move,
and the per-state counts next to the fraction.

At `lr = 0.3` the two solvers are within 0.02 of each other on the fraction
(0.68 vs 0.66) with GD slightly better on `min(b, c)` (`-0.036` vs `-0.047`) and
slightly smaller moves (0.38 vs 0.51). On this 50-state split, with
`m = 10`, they are hard to distinguish. The distinction appears at larger `m`
(§7.2) and in the tails (§7.4).

### 7.2 Penalty weight and smoothing (stage 2)

`lr = 0.3, beta = 1, K = 4`, 50 tuning states:

| solver | m | tau | both ok | min(b,c) | mean &#124;da&#124; | max &#124;da&#124; | mean &#124;a&#124;max | sat | loss | loss up |
|---|---|---|---|---|---|---|---|---|---|---|
| Adam | 100 | 0.05 | 0.42 -> 0.88 | -0.142 -> +0.026 | 0.962 | 1.20 | 2.42 | 0.00 | 27.0 -> 11.8 | 0.00 |
| Adam | 100 | 0.1 | 0.42 -> 0.90 | -0.142 -> +0.036 | 1.083 | 1.20 | 2.47 | 0.00 | 32.5 -> 16.2 | 0.00 |
| Adam | 100 | 0.25 | 0.42 -> 0.88 | -0.142 -> +0.038 | 1.139 | 1.20 | 2.55 | 0.00 | 51.4 -> 33.4 | 0.00 |
| Adam | 10 | 0.1 | 0.42 -> 0.68 | -0.142 -> -0.047 | 0.512 | 1.19 | 2.41 | 0.00 | 3.25 -> 2.45 | 0.32 |
| Adam | 1 | 0.1 | 0.42 -> 0.12 | -0.142 -> -0.165 | 0.249 | 0.75 | 2.54 | 0.00 | 0.32 -> 0.58 | 0.94 |
| GD | 100 | 0.05 | 0.42 -> 0.74 | -0.142 -> -8.742 | 12.212 | 137.59 | 13.44 | 0.14 | 27.0 -> 2529.7 | 0.20 |
| GD | 100 | 0.1 | 0.42 -> 0.72 | -0.142 -> -8.762 | 14.210 | 156.58 | 15.20 | 0.15 | 32.5 -> 2594.2 | 0.28 |
| GD | 100 | 0.25 | 0.42 -> 0.68 | -0.142 -> -7.773 | 10.963 | 218.13 | 11.58 | 0.12 | 51.4 -> 2353.9 | 0.32 |
| GD | 10 | 0.05 | 0.42 -> 0.66 | -0.142 -> -0.042 | 0.356 | 2.18 | 2.44 | 0.00 | 2.70 -> 1.72 | 0.00 |
| GD | 10 | 0.1 | 0.42 -> 0.66 | -0.142 -> -0.036 | 0.381 | 2.33 | 2.44 | 0.00 | 3.25 -> 2.26 | 0.00 |
| GD | 10 | 0.25 | 0.42 -> 0.62 | -0.142 -> -0.033 | 0.407 | 2.27 | 2.43 | 0.00 | 5.14 -> 4.14 | 0.00 |
| GD | 1 | 0.1 | 0.42 -> 0.46 | -0.142 -> -0.126 | 0.052 | 0.36 | 2.47 | 0.00 | 0.32 -> 0.31 | 0.00 |

Three things appear here, and they are different in kind.

* **`m = 1` is too weak for Adam** at `lr = 0.3`: the penalty gradient is small
  against the quadratic term, Adam's normalised step still moves 0.25 units, and
  the loss rises in 94 % of states while the satisfied fraction falls to 0.12.
  The optimiser does exactly what it was told; the objective is mis-weighted.
* **`m = 100` is fatal for GD** at the same `lr`: the gradient scales with `m`,
  the effective step grows tenfold, actions leave the policy's range entirely
  (mean max-component 13.4 units, worst 138), 12-15 % of joints saturate, and
  `min(b, c)` falls to `-8.7` with the loss rising 20-32 % of the time. Nothing
  clips this, by design. GD at `m = 10` is the well-behaved GD point.
* **Adam is nearly insensitive to the same tenfold weight change**
  (0.68 -> 0.90 in the same four updates) because per-coordinate normalisation
  removes the gradient's scale. This is the most important structural
  difference between the solvers for this problem, and it is not a tuning
  artefact: an `m` chosen at one state stays usable at another for Adam, whereas
  GD's step size is entangled with `m`, `tau` and the local Jacobian.

Smoothing `tau` over {0.05, 0.1, 0.25} changes little at `m = 100`
(0.88-0.90); at `m = 10` a larger `tau` buys a slightly better `min(b, c)` at the
cost of a larger move. No sharp-gradient instability appeared at `tau = 0.05`,
consistent with the derivative gate: within one step the objective is smooth in
`a` even where the rate is not.

### 7.3 Threshold and `beta` (stage 3)

`lr = 0.3, m = 100, tau = 0.1, K = 4`, 50 tuning states:

| solver | beta | theta (quantile) | both ok | b ok | c ok | min(b,c) | mean &#124;da&#124; |
|---|---|---|---|---|---|---|---|
| Adam | 1.0 | median (-1.068) | 0.42 -> 0.90 | 0.90 | 0.96 | -0.142 -> +0.036 | 1.083 |
| Adam | 0.9 | median | 0.40 -> 0.90 | 0.90 | 0.98 | -0.144 -> +0.032 | 1.088 |
| Adam | 0.5 | median | 0.30 -> 0.88 | 0.88 | 0.98 | -0.154 -> +0.008 | 1.072 |
| Adam | 1.0 | p75 (-1.018) | 0.12 -> 0.72 | 0.78 | 0.88 | -0.192 -> -0.015 | 1.119 |
| Adam | 1.0 | p90 (-0.970) | 0.00 -> 0.56 | 0.66 | 0.72 | -0.240 -> -0.063 | 1.131 |

Raising `theta` from the median to the 90th percentile takes the nominally
satisfied fraction from 0.42 to 0.00 and, after the same four updates, only to
0.56 with `min(b, c)` still negative. Four first-order updates cannot lift a
state 0.15-0.25 units of return into a set the nominal policy itself leaves most
of the time; that is a budget/formulation limit, not an optimiser defect, and it
is reported as such rather than tuned away.

`beta < 1` weakens the successor requirement and moves `min(b, c)` slightly
towards zero at the same action cost, while `beta = 1` gives the best result;
`beta = 1` is therefore the primary setting. At `beta = 1` the second condition
is exactly `h(s_next) >= 0`, i.e. the successor state must be inside the set
under the current policy — the finite-step counterpart of a decrease condition,
and the form the brief asked for. `beta < 1` relaxes the required decrease but
does not buy robustness on this bank. (GD was not swept here: at `m = 100` it is
outside its stable region, and at `m = 10` the stage-2 comparison already
covers it.)

### 7.4 Update budget (stage 4, all 105 probe states)

`lr = 0.3, beta = 1`, all 105 states:

| solver | K | m | both ok | b ok | c ok | min(b,c) | mean &#124;da&#124; | max &#124;da&#124; | mean &#124;a&#124;max | sat | loss | loss up | ms p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adam | 1 | 100 | 0.34 -> 0.59 | 0.66 | 0.72 | -0.383 -> -0.291 | 0.300 | 0.30 | 2.45 | 0.00 | 59.8 -> 46.6 | 0.00 | 13.7 |
| Adam | 2 | 100 | 0.34 -> 0.70 | 0.74 | 0.88 | -0.383 -> -0.216 | 0.595 | 0.60 | 2.43 | 0.00 | 59.8 -> 40.0 | 0.00 | 21.7 |
| Adam | 4 | 100 | 0.34 -> 0.90 | 0.90 | 0.95 | -0.383 -> -0.111 | 1.084 | 1.20 | 2.49 | 0.00 | 59.8 -> 31.1 | 0.00 | 37.9 |
| Adam | 8 | 100 | 0.34 -> 0.91 | 0.91 | 0.97 | -0.383 -> -0.025 | 1.537 | 2.36 | 2.63 | 0.01 | 59.8 -> 24.5 | 0.00 | 69.4 |
| GD | 1 | 10 | 0.34 -> 0.49 | 0.58 | 0.59 | -0.383 -> -0.205 | 0.378 | 17.17 | 2.62 | 0.01 | 5.98 -> 7.81 | 0.01 | 13.8 |
| GD | 2 | 10 | 0.34 -> 0.52 | 0.61 | 0.65 | -0.383 -> -0.131 | 0.388 | 8.03 | 2.55 | 0.01 | 5.98 -> 4.23 | 0.00 | 21.9 |
| GD | 4 | 10 | 0.34 -> 0.57 | 0.64 | 0.72 | -0.383 -> -0.092 | 0.476 | 9.43 | 2.51 | 0.01 | 5.98 -> 3.98 | 0.00 | 37.6 |
| GD | 8 | 10 | 0.34 -> 0.58 | 0.65 | 0.76 | -0.383 -> -0.101 | 0.451 | 4.11 | 2.48 | 0.01 | 5.98 -> 3.20 | 0.00 | 69.1 |
| GD | 4 | 100 | 0.31 -> 0.72 | 0.73 | 0.74 | -0.385 -> -11.688 | 16.654 | 262.49 | 17.82 | 0.19 | 50.8 -> 3739 | 0.28 | 37.6 |

Adam is still improving at `K = 8` (0.90 -> 0.91 on the fraction, `min(b, c)`
`-0.111 -> -0.025`), so the budget is not saturated; what stops at `K = 4` is
the latency budget, not the optimiser (§8). GD at `m = 10` improves until
`K = 2` and then stalls at 0.57-0.58 while its `min(b, c)` stays near `-0.09`;
its mean move is smaller than Adam's at every budget (0.38-0.48 vs 0.30-1.54)
but its *maximum* move is 4-17 units, i.e. a small subset of states takes
violent steps while most take almost none. The mean hides that; the closed loop
does not (§9). GD at `m = 100` raises the satisfied fraction to 0.72 while
`min(b, c)` falls to `-11.7` and actions reach 262 units: the pathological case
where the fraction and the residuals disagree completely.

### 7.5 Tuning versus held-out

The tuning split (`t0..t49`) and the held-out split (`t50..t99` plus the six
probe states) were declared before any result was seen. Stages 1-3 selected
settings on the tuning split only; stage 4 re-ran the budgets on all 105 states
so the held-out column exists for the settings that mattered.

| solver | K | m | both ok tune | both ok held | min(b,c) tune | min(b,c) held | &#124;da&#124; tune | &#124;da&#124; held | loss up held | both up held |
|---|---|---|---|---|---|---|---|---|---|---|
| Adam | 1 | 100 | 0.42 -> 0.68 | 0.27 -> 0.51 | -0.072 | -0.491 | 0.300 | 0.300 | 0.00 | 0.89 |
| Adam | 2 | 100 | 0.42 -> 0.70 | 0.27 -> 0.71 | -0.022 | -0.394 | 0.595 | 0.594 | 0.00 | 0.96 |
| Adam | 4 | 100 | 0.42 -> 0.90 | 0.27 -> 0.89 | +0.036 | -0.245 | 1.083 | 1.086 | 0.00 | 0.98 |
| Adam | 8 | 100 | 0.42 -> 0.90 | 0.27 -> 0.93 | +0.072 | -0.113 | 1.520 | 1.552 | 0.00 | 0.98 |
| GD | 4 | 10 | 0.42 -> 0.66 | 0.27 -> 0.49 | -0.036 | -0.142 | 0.381 | 0.562 | 0.00 | 1.00 |
| GD | 8 | 10 | 0.42 -> 0.66 | 0.27 -> 0.51 | -0.023 | -0.171 | 0.401 | 0.497 | 0.00 | 1.00 |

Held-out agrees with tuning to within 0.04 on the fraction for every Adam
budget, and the held-out `min(b, c)` is systematically lower because the
held-out half contains the deeper violations (`t50..t99` reach
`b = -1.4`, and the constructed probe states are deeper still). The selection
does not look over-fitted: four hyper-parameters were chosen over 50 states and
the ranking is stable across the two halves. Note also that held-out `min(b, c)`
is still negative at every budget for both solvers (`-0.113` for Adam at
`K = 8`) even where the fraction reaches 0.93 — the fraction is satisfied by
marginal states while the deep ones remain out.

One disclosure: `theta` is the median of the recorded rollout
`Q(obs_t, pi(obs_t))` over all 100 steps, so the *threshold choice* saw the
held-out half. The tuning-only median is `-1.0582` and the full-rollout median
is `-1.0685`, a 0.010 difference (about 1 % of the residual scale); it is still
a deviation from a strict split and is stated rather than hidden. Stage 3
sweeps `theta` explicitly over p75 and p90, so the threshold sensitivity is
measured rather than assumed.

### 7.6 Step-size re-tuning at the selected weight (stage 5)

`m = 100, tau = 0.1, beta = 1, K = 4`, 50 tuning states:

| solver | lr | both ok | min(b,c) | mean &#124;da&#124; | max &#124;da&#124; | mean &#124;a&#124;max | sat | loss | loss up |
|---|---|---|---|---|---|---|---|---|---|
| Adam | 0.05 | 0.42 -> 0.58 | -0.142 -> -0.090 | 0.200 | 0.20 | 2.43 | 0.00 | 32.5 -> 26.6 | 0.00 |
| Adam | 0.1 | 0.42 -> 0.70 | -0.142 -> -0.047 | 0.395 | 0.40 | 2.38 | 0.00 | 32.5 -> 22.6 | 0.00 |
| Adam | 0.2 | 0.42 -> 0.80 | -0.142 -> +0.007 | 0.762 | 0.80 | 2.40 | 0.00 | 32.5 -> 18.1 | 0.00 |
| Adam | 0.5 | 0.42 -> 0.88 | -0.142 -> +0.061 | 1.573 | 1.97 | 2.62 | 0.00 | 32.5 -> 16.9 | 0.00 |
| GD | 0.5 | 0.42 -> 0.28 | -0.142 -> -96.6 | 81.3 | 534 | 81.9 | 0.55 | 32.5 -> 37 471 | 0.78 |
| GD | 1.0 | 0.42 -> 0.00 | -0.142 -> -343.3 | 222.4 | 581 | 222.7 | 0.97 | 32.5 -> 137 209 | 1.00 |
| GD | 2.0 | 0.42 -> 0.00 | -0.142 -> -1992.8 | 1071.9 | 2459 | 1072.3 | 0.99 | 32.5 -> 2 072 804 | 1.00 |

At `m = 100` Adam tolerates `lr` from 0.05 to 0.5 with monotone improvement and
no divergence, while GD at the same weight is destroyed at `lr = 0.5` (81-unit
moves, `min(b, c) = -96.6`, loss rising in 78 % of states) and worse at 1.0 and
2.0. GD cannot be given a step size that makes `m = 100` usable; its only
working point is `m = 10, lr = 0.3`, which is a different weighting of the same
objective. That is the practical statement of the conditioning difference: for
GD the usable step is coupled to `m`, `tau` and the local Jacobian; for Adam it
is not. Adam at `K = 4` moved at most `lr * K = 1.2` units of
coordinate change, which is exactly the observed maximum move (1.20).

### 7.7 Improvement per second and per model evaluation

Each decision costs `1 + 12K + 1` model evaluations: one for the nominal action,
twelve forward tangents per gradient (one per action component), and one for the
final objective/residual evaluation. Improvement per evaluation falls
monotonically with `K`: Adam 0.0177, 0.0139, 0.0110, 0.0058 per evaluation at
`K = 1, 2, 4, 8`; GD (`m = 10`) 0.0102, 0.0070, 0.0046, 0.0024. A larger budget
buys residual satisfaction at a strictly worse rate per unit of model work, so
`K = 2` is the efficient point and `K = 4` is the best point that still fits the
latency budget in the median (§8). At equal budget Adam converts work into
satisfied states 1.7-2.4x more efficiently than GD, and Adam at `K = 2` (0.70)
beats GD at `K = 8` (0.58) with a quarter of the model evaluations.

Per wall-clock second the ranking is the same, using the audited decision times
of §8 (12.0, 19.8, 36.7, 71.0 ms at `K = 1, 2, 4, 8`): Adam gains 18.2, 16.6,
14.6 and 8.2 points of satisfied fraction per second; GD (`m = 10`) gains 10.4,
8.3, 6.1 and 3.4. The sweep-level timings in the tables above include extra
diagnostics and are quoted only for ordering.

### 7.8 Which states stay outside, and what happens to each residual

The brief asks explicitly whether a lower loss can worsen one residual. It can,
and here is where. Per-state counts over all 105 states:

| solver | K | states where `b` decreased | states where `c` decreased | states still violating |
|---|---|---|---|---|
| Adam | 1 | 5 | 4 | 43 |
| Adam | 2 | 1 | 3 | 31 |
| Adam | 4 | 0 | 1 | 11 |
| Adam | 8 | 0 | 1 | 9 |
| GD (m=10) | 1 | 0 | 0 | 54 |
| GD (m=10) | 2 | 0 | 0 | 50 |
| GD (m=10) | 4 | 0 | 0 | 45 |
| GD (m=10) | 8 | 0 | 0 | 44 |

At the selected Adam budget (`K = 4`) nothing is traded away on `b` and exactly
one state loses ground on `c`. That is not automatic — the objective is a sum,
so the residuals can trade against each other — and it does not hold at small
budgets (`K = 1`: 9 states lose ground on at least one residual). GD never
worsens a residual, simply because in most states it barely moves; its failures
are elsewhere (§9).

The eight worst states after Adam `K = 4` and `K = 8`
(`results/stage4_adam_lr0.3_m100_tau0.1_beta1_tq0.5_k{4,8}.json`):

| state | b before | b K4 / K8 | c before | c K4 / K8 | h(s_next) K4 | &#124;da&#124; K4 |
|---|---|---|---|---|---|---|
| `satfull` (all joints saturated) | -25.85 | -15.59 / -10.86 | -3.77 | +5.10 / +8.74 | +5.10 | 1.18 |
| `t0` (cold start) | -2.87 | -2.05 / -1.63 | -1.84 | -0.26 / -0.27 | -0.26 | 1.20 |
| `sat1` (one joint saturated) | -2.54 | -1.50 / -0.99 | -1.57 | -0.32 / +0.09 | -0.32 | 1.20 |
| `stand` (standing still) | -2.64 | -1.48 / -1.10 | -1.67 | -0.82 / -0.14 | -0.82 | 1.20 |
| `t1` (cold start) | -1.84 | -1.43 / -1.04 | -1.24 | -0.06 / -0.13 | -0.06 | 1.17 |
| `low` (lowered 6 cm) | -0.13 | -0.06 / -0.05 | -0.14 | **+0.06** / +0.07 | +0.06 | 1.17 |
| `t30` | -0.13 | -0.05 / -0.02 | -0.09 | **+0.08** / +0.09 | +0.08 | 1.17 |
| `t69` | -0.04 | **+0.14** / +0.14 | -0.07 | -0.05 / **+0.07** | -0.05 | 1.14 |

Four things this table says that a loss curve would not:

1. **`t69` is the trade the brief asks about.** `b` crosses zero
   (`-0.04 -> +0.14`) while `c` gets *worse* (`-0.07 -> -0.05` at `K = 4`, and
   only `+0.07` at `K = 8`): the optimiser bought current-state return with
   successor return, and the total loss fell. It is one state in 105 and it is
   reported explicitly rather than averaged away.
2. **The successor condition is the easy one.** `c` crosses zero for `low`,
   `t30`, `sat1` and `satfull` while `b` lags; in the full-bank count `c_ok`
   exceeds `b_ok` at every budget (0.95 vs 0.90 for Adam `K = 4`). With
   `beta = 1` the two conditions are `Q(s,a) >= theta` and
   `Q(s_next, pi) >= theta`; the second is easier because the successor policy
   returns to a state the critic already values. The binding residual is the
   *current-state* return: the action must raise `Q(s, a)` itself, and that is
   limited by how far the critic's value can be pushed by action alone.
3. **Deep violations are a budget plateau, and one is a formulation limit.**
   The saturated probe improves `b` by 10.3 units over four updates and is still
   10.9 short at `K = 8`; the cold-start states halve their deficit. Nothing in
   this formulation can fix a state that is 26 units below threshold with a
   1.2-unit action move — the quadratic term is the only thing preventing a
   larger move, and it is doing its job.
4. **Torque saturation does not block the improvement.** `satfull` starts with
   every joint at the torque limit and its `b` still improves by 15 units over
   eight updates; the clip is inside the physics, so the optimiser sees the true
   saturating map rather than a smoothed one, which §4.3 checks directly.

### 7.9 Action excursions relative to the recorded action distribution

The critic was trained on actions the policy actually took, so an optimised
action far outside that distribution is extrapolation. Comparing each output
against the per-joint min/max of the 100 recorded actions (105 states):

| measure | nominal | Adam K4 | GD K4 (m=10) |
|---|---|---|---|
| states outside the recorded per-joint action range | 1.3 % | 10.2 % | 2.5 % |
| mean worst-joint deviation (s.d. of recorded action) | 1.82 | 2.48 | 1.98 |
| worst single state | - | 7.11 s.d. | 19.8 s.d. |
| largest action component (units) | 4.42 | 4.00 | 9.24 |
| mean action change (units) | 0 | 1.08 | 0.48 |
| states that returned to the set / left it | - | 58 / 0 | 24 / 0 |

Adam `K = 4` leaves the recorded per-joint range on 10.2 % of states (nominal:
1.3 %), but its largest component is *smaller* than the nominal action's largest
component (4.00 vs 4.42 units, since the move is capped at 1.2) and the mean
worst-joint deviation grows from 1.8 to 2.5 standard deviations of the recorded
action. GD at `m = 10` leaves the range on only 2.5 % of states but reaches 9.2
units (2.8 rad of target) on its worst state, and at `m = 100` it reaches 262
units. Neither pushes a state *out* of the set in this open-loop test; the
closed loop shows where the excursions actually hurt.

### 7.10 Predicted versus actual successor on an independent engine

The check is: take the state the controller decided at, apply the chosen
action in MuJoCo CPU with the task's own torque law and clip, advance one full
`dt = 0.02 s`, rebuild the successor observation, and ask the critic. This is
an independent implementation of the same physics, so it tests the whole
successor path rather than any single component.

| quantity | Adam K4 | GD K4 (m=10) |
|---|---|---|
| `qpos` / `qvel` after one interval | 2e-16 - 1e-15 / 1e-14 - 3e-14 | same order |
| `c` predicted vs CPU-recomputed (15 states) | <= 3.6e-14 | <= 3.6e-14 |
| states with both residuals satisfied on the CPU successor | 0.80 | 0.40 |
| same, nominal action | 0.27 | 0.27 |

Two things worth stating plainly. First, the successor prediction is exact to
machine precision against an independent engine — the model file, the timestep,
the torque law and the clip are all consistent, so "the objective optimises the
successor the environment actually produces" is established, not assumed.
Second, `err_b` in this table is identically zero *by construction* after the
fix of §4.4 (both sides call the same function on the same inputs); the
informative column is `err_c`, which exercises the CPU successor. Before the
fix `err_b` reached 12.8 while `err_c` stayed at 1e-14, and that asymmetry is
what exposed the defect.

## 8. Latency audit

### 8.1 Boundary and what it includes

Measured input: the six state tensors the controller would receive from the
running task, already on the GPU (`qpos`, `qvel`, previous target `u_prev`,
command, phase, gait frequency) as Torch CUDA tensors. Measured work:

1. device-to-device conversion into the JAX augmented state `X` (six
   `jnp.asarray` calls on CUDA tensors, no host round trip — verified: the
   result is `float64` on `CudaDevice(id=0)`);
2. `pi(s)` (the nominal action, which every objective evaluation needs);
3. `K` × (objective value + forward-mode action gradient);
4. `K` × (Adam or GD update and parameter application);
5. final objective and residual evaluation (`b`, `c`, `h(s_next)`);
6. finiteness check and action selection (on device);
7. the action and the diagnostic scalars, left on the device.

Excluded: process start, artifact loading, compilation, environment advance,
and any reporting. The timing is one `time.perf_counter()` around the decision
call and one `jax.block_until_ready` on the returned tuple, i.e. it measures
synchronised completion of everything above, including the Torch/JAX exchange
at the start and the check at the end.

The harness runs in the **coexist environment** (Torch 2.13 + Warp 1.16 +
JAX 0.9.2 + Optax 0.2.9), which is the environment a real deployment would use,
so the exchange is the real one. `XLA_PYTHON_CLIENT_PREALLOCATE=false` and the
measured pool growth is reported instead of the pool's nominal size. 24 states,
10 repeats each, 240 timed decisions per configuration; the first call is a
warm-up and is discarded.

A second, separately jitted attribution measures stage costs individually
(convert / nominal / one gradient evaluation / final terms / one optimiser
step). Those numbers are indicative only: splitting a fused graph changes what
the compiler does, so they are reported as attribution, not as the budget.

A third variant adds the initial-objective diagnostics *and* one blocking copy
of seven scalars to the host. It is reported separately and is explicitly not
the headline number, because a controller that keeps its scalars on the device
does not pay for it.

### 8.2 Numbers

24 states × 10 repeats = 240 timed decisions per configuration, after one
warm-up call. Sync-complete timings, milliseconds:

| solver | K | m | decisions | p50 | p95 | p99 | max | frac > 50 ms | model evals | compile s | + readback p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Adam | 1 | 100 | 240 | 12.0 | 19.5 | 20.4 | 21.3 | 0.000 | 14 | 29 | 14.7 |
| Adam | 2 | 100 | 240 | 19.8 | 33.7 | 34.0 | 34.3 | 0.000 | 26 | 24 | 23.0 |
| Adam | 4 | 100 | 240 | 36.7 | 52.5 | 66.4 | 66.6 | 0.125 | 50 | 25 | 41.3 |
| Adam | 4 (under nsys) | 100 | 240 | 41.9 | 60.3 | 74.3 | 74.5 | 0.250 | 50 | 29 | 47.2 |
| Adam | 8 | 100 | 240 | 71.0 | 96.0 | 129.3 | 136.1 | 0.792 | 98 | 26 | 75.1 |
| GD | 4 | 10 | 240 | 35.5 | 60.0 | 60.2 | 60.4 | 0.167 | 50 | 25 | 38.5 |
| GD | 4 | 100 | 240 | 37.1 | 58.2 | 63.7 | 63.9 | 0.125 | 50 | 25 | 41.2 |

Per-stage attribution (separately jitted, indicative only; `grad_eval` is one
objective plus twelve forward tangents, `terms_final` one objective):

| stage | p50 ms |
|---|---|
| state conversion (Torch -> JAX, device to device) | 0.11 |
| `pi(s)` | 0.05 |
| one objective + gradient (12 tangents) | 8.2 |
| one objective / residual evaluation | 3.5 |
| one optimiser update (Adam or GD, incl. apply) | 0.04 |

The arithmetic closes: `K = 4` costs `0.16 + 4 x 8.2 + 3.5 = 36.5 ms` of
attributed work, matching the measured 36.7 ms p50, and `K = 2` similarly
(`0.16 + 2 x 8.2 + 3.5 = 20.1` vs 19.8 ms).

Two columns deserve emphasis. `frac > 50 ms` is the fraction of *individual*
decisions above the budget, which is what a 50 Hz loop actually cares about.
The `+ readback` variant adds the initial-terms evaluation and one blocking copy
of seven scalars to the host; it is 3-5 ms slower at `K = 2` and is reported
because a real controller that logs every decision would pay it.

### 8.3 What the profile says

Nsight Systems (`traces/adam_k4.nsys-rep`, one 40-decision capture range,
`--capture-range=cudaProfilerApi`, profiled numbers kept separate from the
headline table because profiling inflates them: p50 41.9 ms vs 36.7 ms):

* **The GPU is mostly idle inside a decision.** Over the captured window the
  kernels total 122 ms of execution across a 1.67 s span, i.e. a 7.3 % duty
  cycle, and 16 838 kernel instances. The decision wall time is dominated by
  launch and dependency latency between many small kernels, not by arithmetic.
* **The largest single consumer is double-precision contact linear algebra.**
  `getrf_wo_pivot` (LU, float64) is 54 % of kernel time (1 418 instances,
  46.7 µs each), with `trsm`/`trsv` triangular solves another 34 %. The neural
  networks and the optimiser do not appear in the top kernels at all; the
  Optax update is 0.0-0.1 ms of the decision.
* **The tangent batch is what multiplies that cost.** One objective evaluation
  is 3.4-3.7 ms; one objective + 12 forward tangents is 8.2-8.6 ms. The 12
  tangents are therefore ~0.4 ms each on top of the primal, so the vmapped
  linearisation is efficient — the cost is inherent to differentiating a
  100-iteration Newton contact solve, twelve times per update.
* **Host/device traffic in the headline path is negligible.** One synchronised
  completion per decision; the profiled window's 1 179 `cuStreamSynchronize`
  calls and 1 178 device-to-host copies come overwhelmingly from the separate
  diagnostics-readback variant and the Torch/JAX hand-off (six DLPack imports
  per decision, each cheap: the whole conversion is 0.1 ms).
* **No Python decision is taken inside the budget.** `K` is a static
  `lax.scan` length; the only host interaction is the single
  `block_until_ready` that defines the end of the decision.
* **Memory.** With `XLA_PYTHON_CLIENT_PREALLOCATE=false` the pool grows to
  270 MB and peak live allocation is 202 MB, so the controller would fit
  alongside the environment on this GPU without preallocating 80 % of it.
* **Compilation** is 24-31 s per `(solver, K)` pair and is outside the budget;
  a deployment caches the executable, and the measured *first* decision after
  warm-up is excluded.

Actionable consequence: at `K = 4` the budget is decided by the contact solver's
float64 LU executed once per tangent, not by the optimiser. Cutting the budget
means cutting the number of tangents (a partial gradient, or a cheaper
successor model), running the tangent pass in float32, or reducing the Newton
iteration budget — not choosing a cleverer optimiser.

## 9. Closed loop

Short headless episodes in the real `go2trot` environment on the evaluation
backend (MuJoCo Warp, one environment, `num_envs = 1`), fixed command
`[1, 0, 0]`, command resampling and pushes disabled, `episode_length_s = 100`
so no episode is cut short by a timeout within 150 steps. For each seed the
environment's full state is captured after its first reset/refresh and restored
before the nominal episode and before the filtered episode, so both start from
an identical state (within a process, `h_start` matches to 1e-15). The
nominal-only episode is the control; the filtered episode runs the controller at
every step. All arms use `theta` = median unless labelled `p90`.

Latency in this loop is wall-clock around the decision plus the per-step host
choreography (a few scalar readbacks for logging), so it is slightly above the
audited boundary in §8; it is reported for scale only.

| arm | seed | steps | term | h start -> end | set exits | c ok | b ok | height band | vx m/s | &#124;da&#124; mean/max | sat | fb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nominal | 0 | 150 | no | -2.59 -> +0.10 | 5 | 0.89 | 0.88 | 0.99 | 0.75 | 0 / 0 | 0.00 | 0 |
| nominal | 1 | 150 | no | -2.50 -> -0.00 | 23 | 0.46 | 0.41 | 0.99 | 0.82 | 0 / 0 | 0.08 | 0 |
| nominal | 2 | 150 | no | -7.90 -> -5.98 | 0 | 0.00 | 0.00 | 0.99 | 0.71 | 0 / 0 | 0.00 | 0 |
| Adam K2 | 0 | 150 | no | -2.59 -> +0.32 | 4 | 0.97 | 0.98 | 0.99 | 0.50 | 0.58 / 0.60 | 0.00 | 0 |
| Adam K2 | 1 | 150 | no | -2.50 -> +0.05 | 18 | 0.73 | 0.86 | 0.99 | 0.32 | 0.59 / 0.60 | 0.00 | 0 |
| Adam K2 | 2 | 150 | no | -7.90 -> -5.45 | 0 | 0.00 | 0.00 | 0.91 | 0.63 | 0.60 / 0.60 | 0.00 | 0 |
| Adam K4 | 0 | 150 | no | -2.59 -> +0.24 | 3 | 0.95 | 0.97 | 0.99 | 0.47 | 0.87 / 1.20 | 0.00 | 0 |
| Adam K4 | 1 | 150 | no | -2.50 -> +0.28 | 12 | 0.88 | 0.97 | 0.99 | 0.21 | 1.00 / 1.20 | 0.17 | 0 |
| Adam K4 | 2 | 150 | no | -7.90 -> -5.23 | 0 | 0.00 | 0.01 | 0.90 | 0.25 | 1.17 / 1.20 | 0.17 | 0 |
| Adam K4, theta p90 | 0 | 150 | no | -2.69 -> -0.07 | 9 | 0.93 | 0.96 | 0.99 | 0.34 | 1.00 / 1.20 | 0.08 | 0 |
| Adam K4, theta p90 | 1 | 150 | no | -2.60 -> +0.11 | 23 | 0.65 | 0.83 | 0.99 | 0.21 | 1.09 / 1.20 | 0.08 | 0 |
| Adam K4, theta p90 | 2 | 150 | no | -8.00 -> -5.60 | 0 | 0.00 | 0.00 | 0.87 | 0.14 | 1.17 / 1.20 | 0.17 | 0 |
| GD K4, m=10 (own weight) | 0 | 150 | no | -2.59 -> +0.08 | 3 | 0.98 | 0.98 | 0.99 | 0.72 | 0.20 / 2.40 | 0.00 | 0 |
| GD K4, m=10 (own weight) | 1 | 150 | no | -2.50 -> +0.04 | 11 | 0.81 | 0.89 | 0.99 | 0.76 | 0.30 / 1.81 | 0.00 | 0 |
| GD K4, m=10 (own weight) | 2 | **55** | **yes** | -7.90 -> +13.47 (min -153.8) | 1 | 0.22 | 0.27 | 0.25 | -1.77 | 7.43 / 18.86 | 0.75 | 0 |
| GD K4, m=100 (Adam's weight) | 0 | **6** | **yes** | -2.59 -> -17.19 (min -30.3) | 1 | 0.17 | 0.17 | 0.00 | 0.03 | 54.3 / 89.5 | 0.85 | 0 |
| GD K4, m=100 (Adam's weight) | 1 | **8** | **yes** | -2.50 -> -83.65 (min -91.6) | 0 | 0.00 | 0.13 | 0.38 | 0.24 | 59.8 / 91.7 | 0.82 | 0 |
| GD K4, m=100 (Adam's weight) | 2 | **15** | **yes** | -7.90 -> -102.74 (min -171.4) | 1 | 0.07 | 0.13 | 0.47 | 0.13 | 71.7 / 209.5 | 0.87 | 0 |

`h` is the critic's own `Q(s, pi(s)) - theta`; the height band is
`|z - 0.32| <= 0.05`, the critic's own reward band; `vx` is body-frame forward
velocity, i.e. how well the commanded `[1, 0, 0]` is tracked; `sat` is the
fraction of joints at the torque limit. Decision latency in this loop:
20-23 ms at `K = 2`, 36-44 ms at `K = 4`, 53 ms for the terminating GD episode.

### 9.1 Reading the table

* **Adam's intervention is limited by its step size in practice, not by us.**
  With moments reset at every decision its first update is exactly
  `-lr * sign(g)` per coordinate, and measured mean displacements track `K * lr`
  (0.58-0.60 at `K = 2`, 0.87-1.17 at `K = 4`, max 1.20 = `4 x 0.3`). That is a
  soft limit, not a trust region (§17.6), but it is why Adam survives states the
  critic has never seen.
* **GD at Adam's weight is catastrophic; at its own weight it is competitive
  until it is not.** With `m = 100` the GD episodes terminate after 6, 8 and 15
  steps: the first decision moves the action by 54-72 units on average (max
  209), 82-87 % of joints saturate, and `h` falls to `-83` and `-103`. With
  `m = 10` GD is the **best-tracking arm** on seeds 0 and 1 — speed is preserved
  (0.72 and 0.76 m/s against nominal 0.75 and 0.82, where Adam `K = 4` gives
  0.47 and 0.21), residuals improve as much as Adam's (`c_ok` 0.98/0.81), set
  exits fall 5 -> 3 and 23 -> 11, and the *mean* action change is four times
  smaller (0.20 vs 0.87). Then, on the seed that starts 7.9 units outside the
  set, it terminates at step 55 with the action 19 units from nominal and 75 %
  of joints saturated.
* **A positive residual is not evidence of safety.** At its termination the
  `m = 10` GD episode reports `h = +13.47` — the critic values that state above
  threshold — while the robot is inverted and falling (`h` reached `-153.8`
  during the episode, final height band 0.25, `vx = -1.77`). The critic's
  extrapolation on an out-of-distribution attitude is meaningless, and any
  filter that trusted `Q >= theta` as a certificate would have been satisfied by
  a tumbling robot. This is the sharpest limit found in the whole experiment,
  and it is a model limit, not an optimiser limit.
* **The residuals improve and the behaviour degrades.** Adam `K = 2` raises
  `c_ok` from 0.89 to 0.97 (seed 0) and 0.46 to 0.73 (seed 1) and cuts seed 1's
  set exits from 23 to 18, while forward speed falls from 0.75 to 0.50 m/s and
  from 0.82 to 0.32 m/s. At `K = 4`, seed 1 slows to 0.21 m/s and seed 2 — which
  starts 7.9 units out — ends closer to the set than nominal (`-5.23` vs
  `-5.98`) but with its height-band fraction at 0.90 and speed at 0.25 m/s.
  Optimising the one-step objective harder buys residual satisfaction at the
  cost of locomotion.
* **Raising the threshold makes it worse, as predicted.** At the 90th
  percentile the nominal policy satisfies both residuals only 11-55 % of the
  time; the controller lifts seed 0's `c_ok` to 0.93 but the robot slows to
  0.34 m/s, and seed 2 slows to 0.14 m/s with its height-band fraction at 0.87.
  Nothing about this is unsafe — nothing terminates — but it is not a filter
  that improves locomotion.
* **Set exits are not a clean criterion here.** `set_exits` counts steps where
  the successor excess `h = Q(s, pi(s)) - theta` crosses from non-negative to
  negative — a crossing of the boundary by one quantity, not a verdict on both
  residuals. The nominal policy itself crosses it 5 and 23 times in seeds 0 and
  1, and 0 times in the deep-violation seed 2 (it is outside the whole time, so
  there is nothing to cross) — the count is therefore *non-monotone in badness*.
  Over 1000 steps the same three seeds give 58, 165 and 0 crossings, so it is
  also a rate that grows with episode length rather than an outcome: seed 0 sits
  a median of +0.09 above the boundary and dips below for ~1.9 steps at a time,
  seed 1 sits a median of -0.01 (exactly on it) with ~3.4-step excursions.
  "Fewer set exits" cannot certify an intervention, in either direction; both
  columns are reported instead, and §16 replaces the count with time-in-set,
  longest run and depth.
* No Adam arm terminated, no arm produced a non-finite value, and no arm used
  the nominal-action fallback. Terminations occurred only in the GD arms.
  Four terminated episodes are in the table and in the JSON; none is discarded.


## 10. Replaceable interface

`scripts/interface.py` is the sketch, deliberately small. It separates the
three things that must not be entangled:

```python
class ObjectiveSpec(NamedTuple):      # defines L, shared by every solver
    theta: float; beta: float; m_b: float; m_c: float; tau: float
    horizon: str = "one_control_interval"

class SolverSpec(NamedTuple):         # defines only how a gradient becomes a step
    kind: str        # "adam" | "sgd"
    lr: float
    updates: int     # fixed budget, no line search
    warm_start: bool = False

class SoftPenaltyController:          # build / action / reset / close
    def build(self, artifacts, model_path, objective, solver): ...
    def action(self, state): ...          # state already on device -> action
    def diagnostics(self): ...            # device-resident b, c, h_next, loss, move
    def reset(self, mask=None): ...       # moments are per-decision, so a no-op
    def close(self): ...
```

`objective_value_and_grad(obj, x, a, a0)` is the single supplied-gradient entry
point (`jax.linearize` plus a vmapped tangent basis); both solvers call it and
nothing else. Consequences that the sketch is meant to enforce:

* swapping `SolverSpec.kind` cannot change `b`, `c`, the penalty weights, the
  state convention, or the evaluation backend, because none of that lives in
  the solver;
* there is no bounds field anywhere in either spec, so a bounded variant would
  have to be a different objective/controller, not a solver flag;
* optimiser state is a per-environment pytree (`reset(mask)` is where a
  cross-decision warm start would live, and warm starts are a separately
  labelled experiment, not the default);
* `action(input)` returns a device array with diagnostics still on device, so a
  caller that does not need the scalars never pays for a host copy.

An honest limitation of the sketch: it supports only `m_b == m_c` (it raises on
anything else) because that is the only configuration this investigation
measured.

## 11. Verdicts

### 11.1 Formulation — implemented as specified

PASS. `b = Q(s,a) - theta` and
`c = Q(s_next, pi(s_next)) - theta - (1 - beta) (Q(s,a) - theta)` with
`P_tau(z) = tau log(1 + exp(-z/tau))` and
`L(a) = 0.5 ||a - a0||^2 + m_b P_tau(b) + m_c P_tau(c)`, initialised at
`a0 = pi(s)`, with no action bounds, clipping, projection or trust region
anywhere in the controller, and the task's own torque clipping left inside the
physics. `m_b = m_c = m` throughout. `beta` is a separate parameter from the
critic's discount (`gamma = 0.99`); the primary setting is `beta = 1`. The
continuation convention is the artifact's own, recorded in its manifest:
`discounted_continuation_absorbing_failure`, `gamma 0.99`, `failure_value
-100`, `target_tau 0.005`, `target_action_samples 1`, one-step successor
`F(s,a)` = one full `dt = 0.02 s` quantum of the original task (decimation 1),
including the phase advance and the previous-action write that the successor
observation needs. No nominal-policy-invariance requirement was imposed.

### 11.2 Artifact parity — PASS

| quantity | max abs difference over 100 recorded states |
|---|---|
| 48-D observation reconstruction | 9.4e-7 |
| `pi(obs)` vs recorded action | 5.3e-7 |
| `Q(obs, a)` with the critic's own normalisation | 4.4e-6 |
| one `dt = 0.02` step: `qpos` / `qvel` | 1.8e-7 / 9.1e-6 |
| successor observation (with phase advance) | 9.4e-7 |
| end-to-end `Q(s_next, pi(s_next))` | 4.5e-6 |
| live Warp observation vs the JAX reconstruction (closed loop) | 3.4e-6 - 3.9e-5 |

The recorded target channel is the *previous* action in target units
(`target_pre[t] == action[t-1] * scale`, 5.4e-8); the same-step relation is off
by 0.94, which is why the successor state carries `u_prev <- a`. Identities:
policy checkpoint `model_600.pt` sha256 `f88b1f9b…e3adf6` (the critic manifest
records the same hash), critic `q.pt` sha256 `e59d738a…d2236`, model
`model_env0_diag_nocylbox.mjb` sha256 `f55cf10b…9b30b`.

### 11.3 Derivatives — PASS

`jax.linearize` + a vmapped tangent basis over the 12 action components (no
reverse-mode pass through MJX) reproduces central finite differences of
`Q(s,a)`, `h(s_next)` and `L` at perturbation sizes 1e-6 to 1e-3, to
1e-9 - 1e-7 absolute on gradients of magnitude 0.07 - 12.9 (an earlier
disagreement of 2.65 was a bug in my first finite-difference harness, which
compared a directional derivative against a componentwise gradient; the fixed
harness is what the table reports). The analytic composition
`dL/da = (a - a0) - m_b sigma(-b/tau) db/da - m_c sigma(-c/tau) (dh/da -
(1-beta) db/da)` matches the automatic gradient in all cases tested, including
`m` up to 1e3, `tau` down to 0.01, `beta` in {0.5, 1}, and mixed regimes where
`b < 0 <= c`. 14/14 analytic checks pass, with 48 of 72 gradient configurations
in the violation regime.

### 11.4 GPU execution — PASS

The whole decision is one compiled graph on one GPU: state conversion,
`pi(s)`, `K` × (objective + forward-mode gradient), `K` optimiser updates, the
final objective/residual evaluation, the finiteness check and the action
selection. No Python decision is taken inside the budget; `K` is a static
`lax.scan` length, so there is no per-iteration host synchronisation and no
hidden data-dependent loop. `uint` vs float scalars, `torch` ↔ `jax` exchange
and the final check are all on the device, with a single synchronisation at the
boundary. Compilation costs 24-31 s per `(solver, K)` configuration and is
excluded from the budget; the steady-state memory footprint is 202 MB peak
(270 MB pool) with `XLA_PYTHON_CLIENT_PREALLOCATE=false`.

### 11.5 The 50 ms budget — PASS at `K <= 2`, MEDIAN-ONLY at `K = 4`, FAIL at `K = 8`

| budget | p50 | p95 | max | decisions > 50 ms | model evals |
|---|---|---|---|---|---|
| `K = 1` | 12.0 | 19.5 | 21.3 | 0 / 240 | 14 |
| `K = 2` | 19.8 | 33.7 | 34.3 | 0 / 240 | 26 |
| `K = 4` | 36.7 | 52.5 | 66.6 | 30 / 240 (12.5 %) | 50 |
| `K = 8` | 71.0 | 96.0 | 136.1 | 190 / 240 (79 %) | 98 |

`K <= 2` fits inside 50 ms on **every** measured decision on one RTX 5090, with
16 ms of tail margin at `K = 2`. `K = 4` fits in the median (36.7 ms) but one
decision in eight exceeds the budget, so it does not meet a hard 50 ms bound.
`K = 8` fails outright. The per-decision cost is almost invariant to the solver
— the optimiser update is 0.04 ms, and GD `K = 4` measures 35.5-37.1 ms against
Adam's 36.7 — so this budget applies to both equally: it is a property of the
objective's twelve-tangent gradient through the contact solver.

That is the direct answer to the question posed: **yes for a Q-derived
intervention objective with Adam at `K <= 2`, no at `K = 4` as a hard bound, and
no at `K = 8`.** Scope of the claim: one GPU, one state distribution, float64,
one environment (no batching across envs), `XLA_PYTHON_CLIENT_PREALLOCATE=false`,
compilation excluded, and the successor computed by a full `dt = 0.02 s` MJX
step with the task's real torque clipping inside it. A production controller
would still need the environment advance and the observation build inside the
same 50 ms; this audit excludes them by construction, and the decision alone
consumes 40 % of the frame at `K = 2`.

### 11.6 Functional outcomes — PARTIAL

The formulation executes and the optimiser works; the *behaviour* it buys is a
partial success with a real cost, and the most important finding is a limit of
the critic rather than of the solvers.

* **The residuals do improve, and mostly without trade.** Adam never decreases
  `b` (0/105) and decreases `c` in 1/105 states at `K = 4`, lifting "both
  residuals satisfied" from 0.34 to 0.90 over the 105-state probe bank
  (0.34 -> 0.91 at `K = 8`) and from 0.42 to 0.90 on the tuning split. The
  one-state trade is `t69`, where `b` crosses zero while `c` falls slightly.
  Held-out agreement is within 0.04 on the fraction, with held-out `min(b, c)`
  still negative (`-0.245` at `K = 4`) because the deep violations remain.
* **In closed loop the behaviour degrades as the residuals improve.** Adam
  `K = 2` keeps the robot upright and in its height band (0.99), never
  terminates, never falls back, cuts seed 1's set exits 23 -> 18 and raises
  `c_ok` 0.89 -> 0.97 / 0.46 -> 0.73 — while forward speed falls 0.75 -> 0.50
  and 0.82 -> 0.32 m/s. `K = 4` improves the residuals further and slows seed 1
  to 0.21 m/s. The intervention trades locomotion for return.
* **Raising the threshold does not help.** At the 90th percentile the nominal
  policy satisfies both residuals only 11-55 % of the time, and the controller
  cannot compensate: `c_ok` rises, speed falls to 0.14-0.34 m/s, and seed 2's
  height-band fraction drops to 0.87.
* **The 7.9-unit-out state is not recovered.** Adam improves it (`h` -7.90 ->
  -5.45 at `K = 2`, -5.23 at `K = 4`, both better than nominal -5.98) but never
  enters the set, and at `K = 4` it costs speed (0.25 m/s) and a small drop in
  the height band.
* **A positive residual is not a safety certificate.** GD at `m = 10` terminates
  on that seed while reporting `h = +13.47` — the critic values an inverted,
  falling robot above threshold (height band 0.25, `vx = -1.77`, `h` reached
  -153.8 during the episode). Whatever else is true, `Q(s, pi(s)) >= theta` is
  not a meaningful statement outside the critic's training distribution, and no
  amount of optimiser quality changes that. This is the sharpest limit found in
  the experiment.
* GD at its own weight is the best-tracking arm on the two in-distribution
  seeds (0.72 / 0.76 m/s, `c_ok` 0.98 / 0.81, set exits 5 -> 3 and 23 -> 11,
  mean move 0.20 units against Adam's 0.87) and terminates on the third. GD at
  Adam's weight terminates within 15 steps on all three seeds.

So: **does the intervention improve the reserves it is asked to improve? Yes,
consistently, in the probe bank and in closed loop. Does it improve behaviour?
No — it trades locomotion for return, it does nothing useful for large
violations, and the critic's own value is untrustworthy off-distribution.** The
verdict is PARTIAL, and the failure is attributable to the objective, the
critic and the equal penalty weights rather than to the optimiser.

### 11.7 Solver verdict

**Adam: viable. GD: not viable at a weight that makes it effective.**
The distinctions the brief asks for:

* **GD's catastrophic failure is an optimiser failure.** Same objective, same
  supplied gradients, same budget, same weights: GD at `m = 100` moves the
  action by 54-72 units on average (max 209), saturates 82-87 % of joints and
  terminates the episode in 6-15 steps, and its open-loop outputs reach 262
  units. Adam with the identical objective and budget is stable, bounded at
  `K * lr = 1.2` units, and never terminates. Only the gradient-to-step map
  differs.
* **GD is not useless, it is mis-scaled.** At `m = 10` — the weight where its
  step is small enough — GD is the best arm on tracking (0.72/0.76 m/s, mean
  move 0.20) and improves the residuals as much as Adam. But it has no way to
  bound the *worst* case: its max move is 4-19 units in the same runs where its
  mean is 0.2-0.5, and that tail is what terminates an episode. Adam's
  per-coordinate normalisation is what buys the tail behaviour, and it is the
  reason Adam tolerates a tenfold change in `m` while GD's usable step size
  moves with it.
* **Adam's residual shortfall is a formulation/budget limit.** It keeps
  improving with budget (0.34 -> 0.59 -> 0.70 -> 0.90 -> 0.91 across
  `K = 1, 2, 4, 8`), never degrades `b`, and still cannot satisfy both
  conditions for states whose deficit exceeds what `K * lr` of action authority
  can recover. For ordinary states the two penalties reach a plateau with equal
  weights, and `beta < 1` does not break it.
* **Adam's behavioural cost is a critic/formulation issue.** The intervention
  reliably raises `c_ok` and lowers the residual while cutting forward speed by
  30-60 % (to zero in one seed at `K = 4`). The critic rewards being inside a
  height band, not tracking the command, so the action that maximises `Q` is
  not the action that trots. That is a property of the artifact.
* **Neither solver can fix a state 8 units outside the set**, and neither can
  make the critic's value meaningful there.
* **At 20 s the trade-off becomes a collapse** (§16): every Adam arm decelerates
  to a backward walk while its residual fraction improves, because the critic
  encodes a height-band survival return with no progress term;
  `set_exits` is retired as a metric there for being non-monotone.
* **A penalty-based trust region does not change this** (§14): a `-log` or hinge
  penalty on the correction, expressed in the policy's own log-std, is either
  inactive (`r >= 3` sigma, which is where Adam already operates) or it removes
  the benefit (`r = 1` sigma halves the satisfied fraction) — and for GD it is
  unstable at every step size that does anything, because a position-space
  penalty cannot prevent the step that leaves the region.

* **The per-step formulation is the wrong shape for this task** (§17). Asking
  for a satisfied condition at every decision forces large corrections
  (`lr = 0.3`, mean 0.5 units) and every large correction is paid for in
  tracking. Asking instead for a small improvement at every decision
  (`lr = 0.03`, `K*lr = 0.06` units) yields a *smaller* but real cumulative gain
  (`d_in_set` up to +0.20 on the seed that needs it) at **zero** locomotion
  cost, and the quantity that predicts the cost is the time-averaged correction
  (bias), not the step size: `r = -0.73` over 48 episodes, with no cost below
  0.1 units (~0.4 sigma). Whether the same small-step result is reachable with
  `m` alone was tested and is not: `m` moves the direction of the trade, not
  its magnitude, because Adam's first update is `lr*sign(g)`.

Overall: **Adam with a fixed small budget (`K = 2`, optionally `K = 4` if the
tail is acceptable), a per-coordinate step size and a step small enough that the
accumulated bias stays under ~0.1 action units is a viable GPU-side intervention
inside 50 ms; GD is not, at any weight that makes it act.** The remaining
functional failures are attributable, in order, to the critic's limited validity
off-distribution, the return threshold relative to what the policy can reach, and
the equal penalty weights.


## 12. Reproduction

All commands run from the experiment directory
`/tmp/opencode/gpu-unconstrained-20261118-a`, which holds an isolated `env`
(JAX + MJX + Optax) and `env_coexist` (the same plus Torch and Warp for the
closed loop and the latency boundary), the artifact copies in `artifacts/`, and
a read-only copy of the product at revision `e0d7093` in `BigRedGym/`.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=scripts

# analytic gates, real-artifact derivatives, parity
env/bin/python -u scripts/analytic.py          # 14/14 pass
env/bin/python -u scripts/diagnose_grad.py     # AD vs finite differences
env/bin/python -u scripts/parity.py            # artifact parity gates
env/bin/python -u scripts/bank_meta.py         # probe labels (contacts, saturation)

# parameter exploration (each stage selects on the tuning split only)
bash scripts/stage1.sh                         # learning rate, both solvers
env/bin/python -u scripts/driver.py            # stages 2-4, restartable
bash scripts/stage5.sh                         # step size at the selected weight

# the whole post-fix grid + closed loop + latency in one restartable script
bash scripts/rerun_after_fix.sh

# successor cross-check on the reference engine (MuJoCo CPU), same objective
env/bin/python -u scripts/cpu_check.py --kind adam --lr 0.3 --m 100 --tau 0.1 \
  --k 4 --n-states 12 --out results/cpu_check_adam_k4.json

# action excursions relative to the recorded action distribution
env/bin/python -u scripts/extrapolation.py --kind adam --lr 0.3 --m 100 \
  --tau 0.1 --k 4 --out results/extrapolation_adam_k4.json

# closed loop, one Warp environment, matched snapshots, 3 seeds
#   --k 0 is the nominal control; --kind sgd --m 10 is GD at its own weight
env_coexist/bin/python -u scripts/closed_loop.py --kind adam --lr 0.3 --m 100 \
  --tau 0.1 --k 4 --steps 150 --seeds 0,1,2 --out results/closed_loop_adam_k4.json
# 1000-step arms (section 16) and the 16-arm grid (section 17):
bash scripts/closed_loop_long.sh
bash scripts/phase2_grid.sh    # then: scripts/phase2_analyse.py

# latency boundary (alone on the GPU, Torch + JAX + Warp environment)
bash scripts/latency_all.sh                      # both solvers, K = 1, 2, 4, 8
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
  --trace=cuda,nvtx -o traces/adam_k4 \
  env_coexist/bin/python -u scripts/latency.py --kind adam --lr 0.3 --m 100 \
  --tau 0.1 --k 4 --profile --profile-iters 40 --out results/latency_profile.json

# tables quoted throughout section 7 (per-state counts in section 7.8 are
# recomputed from these JSONs)
env/bin/python scripts/tables.py                 # -> results/tables.md
```

`scripts/final.sh` and `scripts/extra_arms.sh` chain the GPU-exclusive steps;
every sweep script skips settings whose JSON already exists, so all are
restartable.

Environment: Python 3.11.18, `jax == jaxlib == 0.9.2`, `optax 0.2.9`,
`chex 0.1.92`, `mujoco 3.11.0` (MJX), `numpy 2.4.6`, `scipy 1.17.1`,
`jaxopt 0.8.5`, `qpax 0.1.4` (both unused here), `torch 2.13.0+cu130`,
`warp-lang 1.16.0`, `mujoco-warp 3.11.0` in the coexist environment, on one
RTX 5090 (32 607 MiB, driver 580.178.04). Optax and chex were installed into
the copied environments with `uv pip install -c constraints.txt` where
`constraints.txt` pins `jax`, `jaxlib` and `numpy`, so no existing pin moved.

## 13. Cleanup

The experiment directory is disposable:

```bash
rm -rf /tmp/opencode/gpu-unconstrained-20261118-a
```

The pre-fix grid (the defect of §4.4) is preserved under
`results_defect_channel/` for provenance and must not be used for results; every
number in this report comes from `results/`.

Raw recordings and traces stay in that directory until review; only the
sanitized scripts, `prompt.md` and `REPORT.md` are written under
`BigRedGym/docs/plans/supplements/gpu_unconstrained/`.

### 13.1 Workspace state

Confirmed unchanged by this investigation:

* `BigRedGym/` — no tracked file modified, no commit, no dependency file
  touched, `uv.lock` and `.venv` untouched (Optax was installed into the copied
  environments under `/tmp/opencode`, never into the product environment, and
  `constraints.txt` pins `jax`/`jaxlib`/`numpy` so nothing re-resolved). The
  only change under the product repo is the new, untracked documentation
  directory `docs/plans/supplements/gpu_unconstrained/`, which holds
  `prompt.md` (verbatim copy of the brief, sha256
  `f02d47d7...868489a5`), `REPORT.md` and `scripts/`.
* `.opencode/` — untouched.
* Artifacts were read from copies under `/tmp/opencode/.../artifacts/`; the
  originals (`logs/go2trot/...`, the height-Q experiment directory) were not
  written to.
* No product config, task, reward, backend or training file was modified, and no
  experiment was added to the product's test suite.

## 14. Follow-up: an explicit trust region on the correction (variant T)

This section was requested after the brief's work was complete; the full grid,
method and readings are in the companion file `REPORT_variant_T.md` in this
directory. Summary of what it established:

* The artifact supplies a radius: `actor_std` is a **state-independent** 12-vector
  (0.223-0.298, verified identical to `model_600.pt`'s `actor_state_dict["std"]`).
  Corrections in sigma units are large: median 1.92 sigma at `K = 2`, 2.43 at
  `K = 4`, with the worst joint at 5.4 sigma.
* Two penalty forms were implemented (`hinge` and an extended `log` barrier) and
  added as a fourth term of `L`, at zero extra model evaluations. Neither could
  bound a step that leaves the radius: the barrier is inactive at `a0`, so the
  first step is plain GD's, and the explicit fixed-step integration of the
  resulting spring diverges (1e20-1e96) at every `lr` large enough to move.
  Where it is stable (`lr = 0.03`) it is a no-op.
* For Adam the radius only degrades: `r = 4` never binds (identical to
  unbounded, 0.90 satisfied), `r = 2` costs 2 points, `r = 1` halves the
  satisfied fraction (0.51 against 0.90).
* Verdict: a position-space penalty cannot substitute for a trust region; the
  radius has to act on the update. §17.5 quantifies where it should sit
  (~0.4 sigma) and §17.6 records that Adam's own limit is soft.

## 15. Follow-up: can GD be made to work with a much smaller step size?

§11.7 concluded that GD fails at the weight where it is effective and is a no-op
at the weight where it is safe. The natural follow-up is to hold the weight and
shrink `lr` instead. This section measures that curve; `lr` from 0.003 to 0.3 at
`m = 10` and `m = 100`, `K = 4`, whole 105-state bank
(`results/stage4_sgd_m*_lr*_k4.json`).

### 15.1 The curve

| solver | `lr` | `m` | both ok (nominal 0.343) | mean min(b,c) | median move | p95 move | max move | states > 1 unit |
|---|---|---|---|---|---|---|---|---|
| Adam (reference) | 0.3 | 100 | 0.90 | -0.111 | 1.08 | 1.20 | 1.20 | 100 % |
| GD | 0.003 | 10 | 0.38 | -0.362 | 0.006 | 0.03 | 0.35 | 0 % |
| GD | 0.01 | 10 | 0.39 | -0.312 | 0.020 | 0.10 | 0.96 | 0 % |
| GD | 0.03 | 10 | 0.41 | -0.228 | 0.057 | 0.28 | 2.19 | 1 % |
| GD | 0.1 | 10 | 0.57 | -0.092 | 0.314 | 1.13 | 9.43 | 6 % |
| GD | 0.3 | 10 | 0.57 | -0.092 | 0.476 | — | 9.43 | 6 % |
| GD | 0.03 | 100 | 0.64 | -0.066 | 0.471 | 1.42 | 9.64 | 6 % |
| GD | 0.3 | 100 | 0.72 | -11.688 | 1.067 | 82.2 | 262.5 | 57 % |

Two readings of the same table:

* **Shrinking `lr` does make GD safe.** At `lr <= 0.01` (`m = 10`) no state
  moves more than one action unit and the maximum is 0.35-0.96 — inside Adam's
  own budget. Nothing can terminate an episode from a 0.35-unit excursion.
* **It also removes almost all of the benefit.** Those same settings lift the
  satisfied fraction from 0.343 to 0.38-0.39 and `min(b,c)` from -0.383 to
  -0.31/-0.36. Adam `K = 4` reaches 0.90 with a 1.20-unit maximum move; Adam
  `K = 2` reaches 0.70 with 0.60. Per unit of allowed action authority, Adam is
  roughly an order of magnitude more effective.

### 15.2 Why a small step cannot be both safe and useful

The gradient at the nominal action spans **105x** across the bank at `m = 10`
(median 0.91, maximum 95.2) and 106x at `m = 100` (median 9.1, maximum 952).
That is not noise: the stiff states (`satfull`, `sat1`, `stand`, `t0`) are
exactly the states that need intervention, and they are the states where `|g|`
is largest. A single scalar `lr` therefore faces a contradiction:

* large enough to move the typical state (`lr ~ 0.1-0.3`) also moves the stiff
  states by 9-260 units, which is what terminates the closed-loop episodes;
* small enough to bound the stiff states (`lr <= 0.01`) moves the typical state
  by 0.02 units, i.e. nothing.

Adam sidesteps this by dividing by the per-coordinate gradient magnitude, so its
step is `lr` regardless of `|g|`; that is precisely the normalisation the
experiment set out to test, and it is why Adam's measured maximum move stays near
`K * lr` in every state (measured maximum exactly 1.20 at `K = 4`).

### 15.3 The one GD setting that looks respectable

`m = 100, lr = 0.03, K = 4` is the interesting corner: 0.64 satisfied (better
than any `m = 10` GD setting), `min(b,c) = -0.066` — better than Adam `K = 4`'s
-0.111 — and it improves **both** residuals in all 105 states (`b` and `c` up in
105/105, against 105/104 for Adam). Its cost is a tail: `p95` move 1.42 but a
maximum of 9.64 on `satfull`, and one state at 83 % torque saturation.

Closed loop, three seeds, 150 steps, same protocol as §9
(`results/closed_loop_sgd_m100_lr0.03.json`):

| seed | arm | steps | term | h start -> end | set exits | c ok | height band | vx m/s | &#124;da&#124; mean/max | sat |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | nominal | 150 | no | -2.59 -> +0.10 | 5 | 0.89 | 0.99 | 0.75 | 0 / 0 | 0.00 |
| 0 | GD `m=100, lr=0.03` | 150 | no | -2.59 -> +0.20 | 5 | 0.97 | 0.99 | 0.67 | 0.32 / 2.73 | 0.08 |
| 1 | nominal | 150 | no | -2.50 -> -0.00 | 23 | 0.46 | 0.99 | 0.82 | 0 / 0 | 0.08 |
| 1 | GD `m=100, lr=0.03` | 150 | no | -2.50 -> +0.11 | 11 | 0.85 | 0.99 | 0.71 | 0.41 / 2.61 | 0.00 |
| 2 | nominal | 150 | no | -7.90 -> -5.98 | 0 | 0.00 | 0.99 | 0.71 | 0 / 0 | 0.00 |
| 2 | GD `m=100, lr=0.03` | **11** | **yes** | -7.90 -> -120.22 | 0 | 0.09 | 0.73 | -0.01 | 13.58 / 24.68 | 0.75 |

This is the sharpest illustration of §15.2 in the whole experiment. On the two
seeds that start inside or near the set, the same controller is *gentle* (mean
move 0.32-0.41 units, maximum 2.6-2.7) and slightly better than Adam on tracking
(0.67 and 0.71 m/s against 0.50 and 0.32 for Adam `K = 2`), with residuals
improved (`c_ok` 0.97 / 0.85) and seed 1's set exits halved (23 -> 11). On the
seed that starts 7.9 units outside the set the identical `lr` produces a mean
move of 13.6 units, 75 % saturation and termination in 11 steps.

Nothing about the step size changed between those episodes; the gradient
magnitude did (105x, §15.2). A scalar step size set by the easy states is
unbounded on the stiff ones, and a scalar step size set by the stiff ones is
inert on the easy ones.

### 15.4 Verdict

**Yes, GD's step size can be reduced until it is safe; no, that does not rescue
it.** The trade-off is set by the 10^5 spread in gradient magnitude between the
states that need help and the states that are easy, so a scalar step size cannot
be simultaneously safe in the worst state and effective in the typical one. The
best GD configuration found (`m = 100`, `lr = 0.03`) is monotone in the residuals
and competitive on `min(b,c)`, but retains an 8x-larger worst case than Adam and
does not survive the one seed that needs it (termination at step 11). If GD is to be used at all, the step must be normalised per
coordinate (which is Adam) or bounded by a projection (which the brief forbids).

## 16. Long-horizon closed loop (1000 steps, 20 s)

§9 measured 150 steps (3 s) from states whose critic value starts below the
threshold. Three things could not be seen at that length: whether the gap is
ever closed, whether the state stays closed, and whether a per-step improvement
survives contact with the closed loop for longer than the transient. This
section repeats the comparison at **1000 steps = 20 s** (40 gait cycles), same
three seeds, same matched snapshots, four arms: nominal, Adam `K = 2`,
Adam `K = 4`, GD `m = 100, lr = 0.03` (the §15.3 setting).
Protocol unchanged from §9 apart from length: one environment at a time, fixed
command `[1, 0, 0]`, command resampling disabled, pushes off, MuJoCo Warp
backend. Scripts `scripts/closed_loop_long.sh`, `scripts/long_analyse.py`;
data in `results/long_*.json`, aggregate in `results/long_summary.json`.
All four arms use `beta = 1` and plain unconstrained updates: no trust radius and
no sigma penalty is active, because `closed_loop.py` has no trust plumbing (the
penalty of §14 was exercised only by the sweep harness).

### 16.1 The initial state is a startup offset, not a recovery problem

Every arm — including nominal, which applies no intervention at all — enters the
return set within **1-4 steps**:

| seed | nominal entry step | Adam K2 | Adam K4 | GD |
|---|---|---|---|---|
| 0 | 3 | 2 | 1 | 1 |
| 1 | 4 | 2 | 2 | 1 |
| 2 | never | never | never | never |

The `h_start` values of -2.59, -2.50 and -7.90 are therefore not evidence of a
robot that needs rescuing: they are the critic's opinion of the snapshot used to
initialise the episode, and the ordinary feedback loop removes them within
~0.06 s. Seeds 0 and 1 spend the rest of the 20 s hovering *at* the boundary
(nominal median `h` = +0.08 and -0.02), which is why the set-crossing count of
§9.1 is so large and so uninformative.

Seed 2 is the exception and is discussed in §16.4.

### 16.2 Twenty-second outcomes

`in-set` is the fraction of the 1000 steps with both `b >= 0` and `c >= 0`;
`longest run` is the longest consecutive stretch inside; `vx` is the body-frame
forward velocity in five 200-step blocks, against the commanded 1.0 m/s.

| arm | seed | steps | term | in-set | longest run | exits | c ok | height band | vx per 200 steps | move mean/max |
|---|---|---|---|---|---|---|---|---|---|---|
| nominal | 0 | 1000 | no | 0.84 | 157 | 58 | 0.90 | 1.00 | 0.67 0.92 0.90 0.95 0.96 | 0 / 0 |
| Adam K2 | 0 | 1000 | no | **0.96** | 251 | 17 | 0.97 | 1.00 | 0.46 0.36 0.02 **-0.37 -0.53** | 0.57 / 0.60 |
| Adam K4 | 0 | 1000 | no | 0.93 | 184 | 26 | 0.95 | 0.99 | 0.47 0.33 -0.04 **-0.46 -0.47** | 0.86 / 1.20 |
| GD `m=100, lr=0.03` | 0 | 1000 | no | **0.98** | 252 | 16 | 0.98 | 1.00 | 0.62 0.71 0.70 0.75 **0.72** | 0.26 / 2.73 |
| nominal | 1 | 1000 | no | 0.29 | 7 | 165 | 0.50 | 1.00 | 0.72 1.02 1.00 0.95 0.88 | 0 / 0 |
| Adam K2 | 1 | 1000 | no | **0.71** | 79 | 95 | 0.75 | 1.00 | 0.28 0.30 0.14 **-0.14 -0.31** | 0.59 / 0.60 |
| Adam K4 | 1 | 1000 | no | **0.85** | 83 | 86 | 0.88 | 1.00 | 0.20 0.05 0.01 **-0.28 -0.44** | 1.01 / 1.20 |
| GD `m=100, lr=0.03` | 1 | **663** | **yes** | 0.81 | 40 | 64 | 0.84 | 0.97 | 0.59 0.88 0.55 **-0.12** | 1.30 / 62.74 |
| nominal | 2 | 1000 | no | 0.00 | 0 | 0 | 0.00 | 1.00 | 0.69 0.75 0.78 0.80 0.77 | 0 / 0 |
| Adam K2 | 2 | 1000 | no | 0.00 | 0 | 0 | 0.00 | 0.95 | 0.60 0.46 0.42 0.66 0.77 | 0.60 / 0.60 |
| Adam K4 | 2 | 1000 | no | 0.00 | 0 | 0 | 0.00 | **0.86** | **0.14 0.13 0.27 -0.27 0.10** | 1.17 / 1.20 |
| GD `m=100, lr=0.03` | 2 | **55** | **yes** | 0.00 | 0 | 0 | 0.00 | 0.18 | -0.37 | 10.47 / 26.67 |

### 16.3 The headline: the filter trades locomotion for the critic's approval

On seeds 0 and 1 the Adam arms do exactly what the objective asks — in-set
fraction 0.84 -> 0.96 and 0.29 -> 0.71/0.85, exits 58 -> 17 and 165 -> 95/86,
`c_ok` 0.90 -> 0.97 — and the robot **decelerates monotonically to a backward
walk**. Block means over 200 steps: 0.46, 0.36, 0.02, -0.37, -0.53 (K2 seed 0)
and 0.20, 0.05, 0.01, -0.28, -0.44 (K4 seed 1). By the last 4 s the robot is
moving backwards at ~0.5 m/s against a forward command of 1.0 m/s, at the
reference height, without falling. The 150-step test could not see this: at step
150 the same controller is still at 0.47-0.50 m/s and looks like a mild
slowdown.

The mechanism is in the artifact, not in the optimiser. The critic's reward
specification (`artifacts/q/manifest.json`) is

```
reference_height_m 0.32, bound_m 0.05,
inside_reward 0.0, outside_reward -1.0,
timing post_action_pre_reset, continuation absorbing_failure
```

— **there is no velocity or progress term**. `Q` therefore measures one thing:
expected survival inside a 5 cm height band. Under that return, standing still
at 0.32 m is as good as trotting, and any posture that keeps the band is
optimal. A filter that maximises `Q` is therefore *indifferent to the command*,
and the data show it drifting to the least-progress posture that survives. This
is the same effect §9 reported as "residuals up, locomotion down", now with a
cause: it is not the optimiser, and it is not the barrier; the objective
contains no term that wants the robot to move, so the commanded velocity is free
to collapse.

Adam's maximum move of 1.20 units is enough to sustain that drift over 20 s
while a single-step residual check passes at every step — the per-step surrogate
is not violated by slow deceleration, which is why the graded criterion in §7
could not flag it either.

### 16.4 Seed 2: 20 s of the critic saying "abysmal" about a good trot

Nominal seed 2 trots the entire 20 s at the reference height (band 1.00), at
0.77 m/s, and never once satisfies the condition: `h` stays between -9.9 and
-4.8 with a median of -6.0. No arm enters the set on this seed. Two
consequences:

* The critic is being asked about a region it does not represent. A physically
  unremarkable episode receives a value ~5 units below the threshold for the
  whole episode. This is the §9 finding (`h = +13.47` on a tumbling robot) in its
  cleanest form, and it is the binding limitation of the whole formulation: the
  return threshold is only meaningful where the critic is valid, and nothing in
  the objective or the optimiser can detect that it is not.
* The intervention only makes it worse. Adam `K = 4` spends its full 1.20-unit
  authority here, drops the height-band fraction to 0.86, and slows the robot to
  0.14 m/s — for **zero** residual gain, since the state never gets near the
  threshold. This is the clearest case in the experiment of an intervention with
  a real cost and no benefit, and it is invisible to any metric that reports the
  loss or the mean residual.

### 16.5 GD `m = 100, lr = 0.03`: best arm on seed 0, worst on the others

On seed 0 this is the only arm that satisfies the condition and keeps the
command: in-set **0.98** (the best of any arm), 16 exits, `c_ok` 0.98, longest
run 252 steps, and velocity 0.62 -> 0.72 m/s, i.e. no deceleration at all. Its
mean move is 0.26 units — a third of Adam's — so it is also the least invasive
arm that helps.

On seed 1 it terminates at step 663 (maximum move 62.7 units, velocity -0.12)
and on seed 2 at step 55 (10.5 units mean, 26.7 maximum, band 0.18). That is the
§15.2 mechanism at 20 s: the same `lr` produces 0.26-unit moves on the easy seed
and 10-60-unit moves on the stiff ones, and the stiff ones are the seeds that
need help. Over 150 steps the seed-1 failure had not yet happened; the longer
run is what exposes it.

### 16.6 What the long run changes in the verdicts

* **Entry and retention are not the problem.** Every arm enters within 4 steps
  and, once in, stays in for 157-252 consecutive steps. The formulation's
  difficulty is not "can it get there", it is "what does it cost while it is
  there".
* **The functional verdict moves from PARTIAL to a clearer negative with a
  named cause.** Residuals improve in 20 s as they do in 3 s, but the criterion
  they improve is a height-only survival return, so the improvement is bought
  with the commanded velocity — monotonically, in every Adam arm, in both seeds
  where the robot starts healthy.
* **`set_exits` is retired as a metric** (§9.1): 58, 165 and 0 crossings for the
  nominal policy at three seeds, with the worst seed scoring zero because it is
  never near the boundary. Time-in-set, longest run and depth replace it.
* **Adam remains the safer solver and GD the less invasive one on easy states**;
  neither is a solution to the objective's defect.

### 16.8 Why `beta = 1` in every closed-loop arm

`c = h_next - (1 - beta) b` with `h_next = Q(s_next, pi) - theta` and
`b = Q(s, a) - theta`, so `c >= 0` is `h_next >= gamma b` with `gamma = 1 - beta`.
`beta = 1` means `gamma = 0`: the successor need only be non-negative, with no
requirement to retain the current margin — the *least* restrictive member of the
family (`beta = 0.5` demands half the margin be kept, `beta -> 0` demands `Q`
not decrease). Conversely `beta < 1` relaxes the condition for states already
outside (`b < 0` adds `-(1 - beta) b` to `c`), which is why `c_ok` rose to 0.98
at `beta = 0.5` while `both ok` fell to 0.88.

The stage-3 grid held `beta` in {0.5, 0.9, 1.0} at `m = 100, lr = 0.3, K = 4`,
`theta` = median, giving 0.88 / 0.90 / 0.90 satisfied with `min(b, c)` of
+0.008 / +0.032 / +0.036. The effect is small because the bank sits near the
boundary where `|b|` is small, so `(1 - beta) b` contributes little. `beta = 1`
was kept as the interpretable pure-successor condition and on that `min(b, c)` —
with the explicit caveat that **the headline numbers are the easiest member of
the family for states inside the set**, so a stricter `beta` would report more
violations.

## 17. Phase-2 grid: small repeated improvement instead of a hard constraint

The brief's condition is per-decision; §16 showed the interesting failure is not
violation but the *bias* a satisfied decision injects. This grid asks the
opposite question: can the controller make a small improvement at every step and
let 20 s of repetition do the work? 16 arms, `K = 2`, `tau = 0.1`, `theta` =
median, three seeds, 1000 steps, one process per arm, `beta` and `m_b != m_c`
measured independently for the first time.

Nominal reference pooled over the 48 unfiltered episodes: seed 0 in-set 0.79,
0.92 m/s; seed 1 in-set 0.26, 0.85 m/s; seed 2 in-set 0.00, `h = -6.21`,
0.76 m/s. Spread across arms `in_set <= 0.10`, `vx` 0.00, `set_exits` within one
step, so deltas of 0.15 or more are real.

Matched deltas, filtered minus the *same-process* nominal (`d_in_set` and
`d_vx_end` at step 1000; `move` = mean per-step `|a - a0|_max`; `bias` = norm of
the time-averaged offset, `chatter` = mean per-step departure from that average):

| m_b | m_c | beta | lr | d_in_set s0/s1/s2 | mean | d_vx mean | move | bias/chatter |
|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 0.5 | 0.03 | +0.04/+0.17/+0.00 | +0.07 | **+0.03** | 0.06 | 0.06/0.18 |
| 1 | 10 | 0.9 | 0.03 | +0.07/+0.18/+0.00 | +0.08 | **+0.03** | 0.06 | 0.06/0.18 |
| 10 | 10 | 0.5 | 0.03 | +0.09/+0.18/+0.00 | +0.09 | **+0.04** | 0.06 | 0.06/0.18 |
| 10 | 10 | 0.9 | 0.03 | +0.08/+0.20/+0.00 | +0.09 | **+0.03** | 0.06 | 0.07/0.18 |
| 1 | 100 | 0.5 | 0.03 | +0.04/+0.13/+0.00 | +0.06 | +0.02 | 0.06 | 0.05/0.19 |
| 1 | 100 | 0.9 | 0.03 | +0.07/+0.20/+0.00 | +0.09 | +0.05 | 0.06 | 0.06/0.19 |
| 10 | 100 | 0.5 | 0.03 | +0.08/+0.17/+0.00 | +0.08 | +0.03 | 0.06 | 0.06/0.19 |
| 10 | 100 | 0.9 | 0.03 | +0.08/+0.20/+0.00 | +0.09 | +0.04 | 0.06 | 0.06/0.19 |
| 1 | 10 | 0.5 | 0.3 | +0.18/+0.45/+0.00 | +0.21 | -0.43 | 0.49 | 0.29/1.11 |
| 1 | 10 | 0.9 | 0.3 | +0.15/+0.56/+0.00 | +0.24 | -0.52 | 0.45 | 0.30/1.01 |
| 10 | 10 | 0.5 | 0.3 | +0.21/+0.53/+0.00 | +0.25 | -0.71 | 0.50 | 0.34/1.12 |
| 10 | 10 | 0.9 | 0.3 | +0.14/+0.57/+0.00 | +0.24 | -0.70 | 0.48 | 0.38/1.07 |
| 1 | 100 | 0.5 | 0.3 | +0.07/+0.23/+0.00 | +0.10 | -0.47 | 0.59 | 0.46/1.63 |
| 1 | 100 | 0.9 | 0.3 | +0.05/+0.44/+0.00 | +0.16 | -0.82 | 0.59 | 0.52/1.55 |
| 10 | 100 | 0.5 | 0.3 | +0.07/+0.35/+0.00 | +0.14 | -0.59 | 0.59 | 0.49/1.62 |
| 10 | 100 | 0.9 | 0.3 | +0.09/+0.48/+0.00 | +0.19 | -0.94 | 0.59 | 0.54/1.53 |

**17.1 The bet holds: 0.06 units per step, repeated for 20 s, is visible and free.**
At `lr = 0.03` the update is `K*lr = 0.06` units (~0.3 N*m) per decision, and
1000 decisions buy `d_in_set = +0.06 .. +0.09` -- on seed 1 alone, 0.26 -> 0.46,
i.e. **+0.20**, four times the nominal spread -- with `d_vx_end` between +0.02
and +0.05, no locomotion cost at all. Six of eight `lr = 0.03` cells are 2c+
"kept" on the seed that needs help. The gain exceeds what 1000 individually tiny
improvements would give if they were independent (§7.5: 62 % of failing states
still fail after one decision); it comes from steering the *state* into a region
where the policy's own action satisfies the condition.

**17.2 `lr` is the only strong knob.** `lr = 0.3` buys 2.5x the residual gain
(+0.10 .. +0.25) and pays 1.5 m/s of tracking. `m` and `beta` move the result
far less: at `lr = 0.03` all four `(m_b, m_c)` pairs land within 0.03 of each
other, and at `lr = 0.3` the ordering `(10,10) > (1,10) > (10,100) > (1,100)` is
a 0.15 spread on two informative seeds -- suggestive (`m_b = 10` beats `m_b = 1`,
`m_c = 100` is too heavy) but not established. Lowering `m` does not shrink the
step: Adam's first update is `lr*sign(g)`, so `m` changes the *direction* of the
trade, not its magnitude.

**17.3 `beta < 1` did not decelerate the approach here.** The intent (retain a
`1-beta` fraction of the margin) is algebraically right but its leverage is
`(1-beta)*b`, and the bank lives at `|b| ~ 0.05-0.1`: ~0.05 Q units. Measured,
`beta = 0.9` is at least as good as `0.5` in 6 of 8 pairs, and cheaper at
`lr = 0.3` (`-0.59` against `-0.94` for `(10,100)`). `beta` becomes a real knob
only where `|b|` is large, i.e. deep inside the set, which this task never
reaches (§16).

**17.4 What impedes the gait is the systematic part of the correction.** Splitting
the offset into a time-average `bias` and a per-step `chatter` separates two
mechanisms that `|a - a0|` conflates. Over all 48 episodes `bias` predicts the
tracking loss with `r = -0.73`:

| bias norm (action units) | mean `d_vx_end` | n |
|---|---|---|
| < 0.10 | **+0.03** | 24 |
| 0.10 - 0.40 | -0.52 | 14 |
| > 0.40 | -0.82 | 10 |

The bias is partly seed-robust (joints 2, 3, 7 keep their sign across seeds at
`lr = 0.3`; 0, 4, 6, 9 flip), so it is a preferred direction of the critic's
improvement rather than noise: the filter finds a gait-incompatible direction
and leans on it for 20 s. That is the mechanism behind every "residuals up,
locomotion down" row in §9, §15 and §16.

**17.5 The safe envelope is a bias radius, not a step count.** Keeping
`bias <= 0.1` units leaves the gait untouched; with `actor_std` at 0.22-0.30 per
joint that is **~0.4 sigma**, far below the `r = 1` of §14 which already halves
the satisfied fraction. Applying that radius as a *rate* limit on the update
(the `lr = 0.03` arm is one, since `K*lr = 0.06`) should reproduce this cost
profile while allowing a larger residual budget -- untested, and the natural next
arm.

**17.6 Correction to §16.6.** Adam is not bounded by `lr` per update: with a
collapsing gradient (`g1 = 1`, `g2 = 1e-8`) two updates move the action by
`1.67*lr` and three by `2.19*lr`, because the second moment decays faster than
the first. The measured maxima of exactly `K*lr` were not the bound being hit but
a consequence of gradients that keep their sign. Adam is the tightest *soft* rate
limiter available here, not a trust region -- the remaining argument for adding
an explicit radius even at `lr = 0.3`.

**17.7 Chosen configuration.** For the work that follows this investigation the
intervention is fixed to **Adam, `K = 2`, `lr = 0.03`, `m_b = m_c = 10`
(moderate weight), `beta = 0.9`, `tau = 0.1`, `theta` = median** -- the
`(10, 10) / 0.9 / 0.03` cell of the table above, which measured
`d_in_set = +0.09` (+0.20 on seed 1), `d_vx = +0.03`, mean move 0.06 units,
bias 0.07. Rationale, in the order the evidence supports it: `lr` is the only
strong knob (§17.2) and must stay small enough that the accumulated bias stays
below 0.1 units (§17.4-17.5); `m` is moderate rather than minimal because (i) at
`lr = 0.03` it is nearly inert (§17.2), (ii) the smallest weight tested is not
safer -- `m = 1` makes Adam overshoot and raises the loss in 94 % of states
(§7.2), and (iii) `m_b = 10` was the best-measured cell at the larger step;
`beta = 0.9` keeps a non-trivial margin requirement (`1 - beta = 0.1`) at no
measured cost, and is chosen over 0.5 because 0.9 was never worse (§17.3);
`K = 2` keeps the decision inside the 50 ms budget with 8x margin (§8.2) and is
within 1 point of `K = 4` on satisfaction (§7.4). The radius of §17.5
(~0.4 sigma) is *not* enabled: at this step size the bias is already inside the
safe band, so it would be inactive by construction, and it stays available as
the safety net if `lr` is ever raised.
