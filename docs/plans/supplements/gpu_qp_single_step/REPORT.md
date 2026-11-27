# Single-QP continuous-time CBF from a small-step MJX predictor — investigation report

Retention note (2026-11-21): local evidence/recipes are in ignored `artifacts/`.
See [artifact relocation and environment rebuild notes](../intervention_testing/ARTIFACTS.md).
Historical temporary environment paths below are no longer live environments.

**Status:** investigation complete, 2026-11-18. Disposable feasibility work. No
product source, config, lockfile, `.venv`, artifact or log under `BigRedGym/`
was modified; the only product writes are this report plus `prompt.md`,
`results_tables.md` and `scripts/` inside
`docs/plans/supplements/gpu_qp_single_step/`.

**Question.** Can one local linearisation of a *small-step* MJX predictor plus
**one** QP produce a Q-derived control-barrier decision for Q2 `go2trot` — with
real artifacts, on the GPU, in at most 50 ms per warmed decision — and does the
resulting action actually improve the barrier over the nominal policy?

**Short answer.** The mechanism works and the latency target is met with a wide
margin: **p50 10.5–11.0 ms, p95 16.5–16.7 ms, max 17.2–18.2 ms, 0 of 480 warmed
decisions above 50 ms**, with every model evaluation, derivative and QP solve on the GPU. The
functional answer is negative. Three measured facts decide it:

1. **The continuous-time rate is not a well-conditioned quantity for this
   contact-rich task.** The nominal-action rate `grad_h · v_delta` moves from
   `+1.7` to `-28.5 Q/s` at `t=10` and from `-22.6` to `-593 Q/s` at `t=4` when
   `delta` goes from `ctrl_dt` to `ctrl_dt/10`, because the small-step estimate
   is dominated by the contact solver's instantaneous response. The action move
   the CBF then demands rises from a median of 0.64 policy units (`delta = 0.02`)
   to 7.3 units (`delta = 0.002`), i.e. past any bounded action box (81.6 % of
   states need more than 2 units). The QP is consequently accepted in only
   62 %-83 % of states at small `delta`, and where it is accepted the mean
   successor barrier falls (`-0.030` at `ctrl_dt/10`) even though the
   full-interval rate-condition pass fraction moves by one state
   (49.5 % vs 47.6 % nominal).
2. **Where the filter looks good, the improvement comes from the action box, not
   from the CBF.** 86.4 % of the nominal actions in the sampled states lie
   outside `[-2, +2]` policy units (the clamp inherited from the earlier MPPI and
   QP studies; in the real closed loop 48 %-80 % of steps exceed it). With that
   box the full-interval rate condition "passes" in 59.2 % of states versus
   47.6 % nominal — but the mean CBF-induced move is only 0.163 units while the
   mean box-clipping move is 0.562. With a non-binding `[-5, +5]` box the same
   controller gives 49.5 % versus 47.6 % (a one-state difference) with no change
   in set-keeping (86.4 % both).
3. **The local model is exact but not conservative.** Within a fixed contact set
   the small-step map is affine in the action to machine precision (relative
   error `1e-15`, forward-mode Jacobian equal to central differences to
   `1e-9`), so the *local* QP is solved correctly; but 42 of 103 accepted
   decisions at `delta = ctrl_dt` still fail the true full-interval condition,
   and 52 of 103 do so with a non-binding box. A solved local QP remains
   uninformative about the barrier, exactly as the earlier QP/SQP study found.

Recommendation in §6: **do not adopt this controller on the current evidence**,
and in particular do not report the `[-2, +2]` improvement as a CBF effect.

Temporary experiment directory (keep until reviewed):
`/tmp/opencode/gpu-qp-single-step-20261118-a/`.

---

## 1. Verdict

| # | Claim | Verdict | Basis |
|---|---|---|---|
| 1 | Mathematical formulation implemented as specified (one linearisation, one QP, continuous-time condition, local coordinates) | **PASS** | §2, `scripts/single_qp.py`; analytic references in §4.2 |
| 2 | Real-artifact parity established before any control claim | **PASS** | obs `9.4e-7`, policy `5.3e-7`, Q `5.9e-7`, end-to-end `h` `4.5e-6`, one step `qpos 1.5e-7` / `qvel 7.5e-6`; live MuJoCo Warp parity `1.0e-5` (§4.1) |
| 3 | State derivative resolved with a local construction, not quaternion subtraction | **PASS** | body-frame log/exp retraction, round-trip `1e-16`, body-vs-world hypothesis separated by `1.4e-2` (§4.2) |
| 4 | Action Jacobian validated by finite differences at several perturbation sizes | **PASS** | `2e-9 … 2e-3` absolute against central differences at `1e-4, 1e-3, 1e-2`, breakpoints identified (§4.3, §4.4) |
| 5 | GPU numerical execution of model, derivatives and QP | **PASS (qualified)** | all on `cuda:0` in f64; **21.6 one-byte device→host reads and 21.6 stream synchronisations per decision** on the QP path — not zero traffic (§4.9) |
| 6 | Single-QP compliance (no SQP, no relinearisation, no repeated solves, explicit fallback) | **PASS** | one `jacfwd` row + one `qpax.solve_qp`; the ~8-22 iterations counted are interior-point iterations of that one QP; fallback to the nominal action is explicit and counted (§2.6, §4.6) |
| 7 | 50 ms warmed latency target | **PASS** | p50 10.5–11.0 ms, p95 16.5–16.7 ms, max 17.2–18.2 ms, 0/480 over 50 ms, two `delta` settings, 24 states × 10 repeats, repeated once at `delta = ctrl_dt/10` (§4.8). Finite-sample statement only |
| 8 | Functional benefit: the filtered action improves the barrier over the nominal action | **FAIL as a claim; marginal at best** | §4.6, §4.7: with a non-binding box the rate-condition pass rate moves 47.6 % → 49.5 %, set-keeping is unchanged, and 50 % of accepted decisions violate the true condition; closed-loop mean Q is unchanged or worse; the larger `[-2,+2]` gain is box clipping |
| 9 | Set invariance / safety of the Q-defined set | **NOT ESTABLISHED / FAIL as a claim** | the nominal policy satisfies the `kappa`-rate condition in only 47.6 % of states and leaves the set in 13.6 %; no threshold `c` was found that is invariant |

Not assessed: hardware, VSim, multi-environment batching, long-horizon
stability, real-time guarantees, or any statement that the Q superlevel set is a
certified barrier.

---

## 2. Formulation implemented

### 2.1 Symbolic system

Augmented state (`X` in `scripts/q2cbf.py` / `single_qp.py`):

```text
x = (qpos, qvel, phi, f, u_prev, cmd)
qpos in R^19  (free joint: 3 position + quaternion (w,x,y,z) + 12 joints)
qvel in R^18  (3 world-frame linear, 3 body-frame angular, 12 joint)
phi  gait phase [rad], f gait frequency [Hz]
u_prev  previous action in policy units (the `dof_pos_target` obs channel)
cmd  velocity command (m/s, m/s, rad/s)
```

Barrier (`Barrier.h`), the artifact's own convention:

```text
obs(x) = [ qvel[3:6]/s_ang, quat_rotate_inverse(base_quat, [0,0,-1]),
           cmd/s_cmd, (qpos[7:] - default_dof)/s_pos, qvel[6:]/s_vel,
           u_prev (after scale round trip), [sin phi, cos phi], [f] ]
h(x) = Q(obs(x), pi(obs(x))) - c
```

`pi` is the artifact's deterministic mean (`act_inference`), which the earlier
MPPI and QP reports already used; it is a named approximation, **not** the
expectation of the stochastic actor. `c = -1.068456`, the median of
`Q(obs_t, pi(obs_t))` over the 100-step reference rollout (range
`[-3.94, -0.82]`, 90th percentile `-0.970`).

### 2.2 Local coordinates and the state derivative

The tangent coordinate is `xi in R^37 = (d qpos in R^18, d qvel in R^18, d phi)`.
The free-joint block is a **body-frame** retraction

```text
qpos + xi  :=  (p + xi[0:3],  q (x) exp(xi[3:6]),  q_j + xi[6:18])
```

(right quaternion multiplication, matching MuJoCo's free-joint angular-velocity
convention), with `exp`/`log` written from `|v|^2` so they stay differentiable at
zero. The state derivative over the small step is the **local state
difference**, never `F/delta`:

```text
v_delta(x, a) = ( log(q^-1 q') / delta [body frame],
                  (v' - v) / delta,
                  2 pi f )            with (q', v') = step_delta(q, v, tau(a))
```

and the barrier's spatial gradient is the forward-mode Jacobian of `h` at the
zero tangent, `grad_h(x) = d h(x + xi)/d xi |_0`, so both sides of the inner
product live in the same coordinates. The analytic tangent check (§4.3)
confirms the convention: `v_delta`'s position/rotation/joint blocks converge to
`qvel` as `delta -> 0` (`18.6 -> 0.95`, `20.6 -> 1.05`, … at `t=0`).

### 2.3 Which fields are continuous and which jump

| field | over the small step `delta` | at the control boundary |
|---|---|---|
| `qpos`, `qvel` | continuous flow (one PD + `mjx.step` advance) | — |
| `phi` | continuous, rate `2 pi f` (Q2: `2 pi dt f / decimation` per substep) | wrapped to `[0, 2 pi)` |
| `u_prev` | **held fixed, zero velocity** | **discrete write `u_prev <- a`** |
| `cmd` | held fixed | resampled only by the task (disabled here) |

`h(x)` is evaluated **before** the current action's discrete assignment: it uses
the observation the actor actually sees at decision time, whose
`dof_pos_target` channel is the previous action. The jump is never divided by
`delta`. Its size is measured rather than assumed: mean `|h` jump`| = 0.239,
max 17.30 Q-units at `delta = 0.02` (§4.6, `prev_target_jump`), and its effect on
the full-step condition is reported separately (`full_cond_exp_frozen`).

Observation construction, normalisation and policy/Q inference are
differentiated together through `jax.jacfwd` of the scalar `h`; no CPU
derivative path exists, and nothing in the barrier is differentiated
numerically.

### 2.4 Local model, condition and QP

```text
v_local(x, a) = v0 + B (a - a0),     v0 = v_delta(x, a0),  B = d v_delta / da |_(x,a0)
grad_h(x) . [v0 + B (a - a0)]  >=  -kappa h(x)
```

with `a0 = a_nom = pi(obs(x))` (the reference action is the nominal action).
Coefficients are derived explicitly, signs verified against a closed-form
solution and an affine surrogate (§4.2):

```text
r = grad_h(x) B                     (1 x 12, Q-units per second per policy unit)
s = -kappa h(x) - grad_h(x) . v0    (Q-units per second)
constraint:  r' a >= r' a0 + s
QP:  minimise 0.5 (a - a_nom)' W (a - a_nom)
     subject to  r' a >= r' a0 + s,  a_lo <= a <= a_hi  [, |a - a0|_inf <= trust]
```

`W = I` in policy units (fixed, not tuned). `a_lo, a_hi = -2, +2` for the
primary configuration (the clamp inherited from the previous studies — this
report shows that choice is *not* innocent) and `-5, +5` for the non-binding
variant. `kappa = 10 /s` primary; `{2, 35}` reported as an explicit comparison.
The documented conversion from the discrete parameter is
`kappa = -ln(1 - beta) / dt`, so the earlier `beta = 0.5` corresponds to
`kappa = 34.7 /s`; no discrete `beta` is substituted anywhere.

### 2.5 Small-step model

`PredictionModel` advances the **diagnostic** MJX model by one `mjx.step` with
`opt.timestep = delta`, applying Q2's own torque law

```text
tau = clip(p_gains (u * s_target + default_dof - q) - d_gains * qvel, -tau_lim, tau_lim)
```

and nothing else changes in the model (`tau_ff = 0`, `dof_vel_target = 0`,
`decimation = 1` for `go2trot`, so the evaluation step is one 0.02 s `mjx.step`
as well). `delta` values swept: `0.02, 0.01, 0.004, 0.002, 0.001`
(`ctrl_dt/1, /2, /5, /10, /20`). The full-step evaluation model is always the
unmodified 0.02 s model.

### 2.6 Solver, acceptance and fallback

* Solver: released **QPax 0.1.4**, Dense PDIP, f64, `solver_tol = 1e-6`,
  `max_iter = 30`, no warm start (each decision is an independent problem).
  Replaceable: `QPSettings` + one `solve_cbf_qp` call site.
* Acceptance, computed inside the measured boundary, from the matrices actually
  solved: finite action, inside the box, and the **recomputed** linear row
  residual `r'(a* - a0) + kappa h + grad_h v0 >= -1e-7`.
* Fallback: execute the nominal action `a_nom`; the reason and the rate are
  recorded. The fallback is **not** certified and the previous report's
  fallback chain was not reused.
* No precheck path: with `W` positive definite and `a_nom` feasible the QP
  returns `a_nom` to solver tolerance, so a separate admissible-nominal branch
  would be dead code (measured: `t=10` moves the action by 0.000).
* The nonlinear/full-interval checks in §4.6 are **validation only** and are
  excluded from the latency boundary (§4.8 states exactly what is inside).

---

## 3. Provenance

### 3.1 Machine

| item | value |
|---|---|
| GPU | NVIDIA GeForce RTX 5090, 32 607 MiB |
| driver | 580.178.04 (CUDA 13.0) |
| other GPU load | 0.9–1.9 GiB used before/during; no foreign compute process |

### 3.2 Product source (read-only)

| item | value |
|---|---|
| product revision | `e0d70937295b9007117ac8ea659068698b30f7e6` ("contact force intervention") |
| difference vs the earlier investigation's `5c7a793` | `gym/` unchanged; only `learning/offline/persistent_intervention.py` and scripts/docs changed — observation, action, step and reward code are the same code the earlier MJX parity was established on |
| experiment checkout copy | `/tmp/opencode/gpu-qp-single-step-20261118-a/BigRedGym/` (rsync, no `.git/.venv/logs/docs/thirdparty`) |

### 3.3 Artifacts

| item | identity (verified this run) |
|---|---|
| policy | `logs/go2trot/Nov10_10-36-22_gpu-final-600-trot-hist-20261110/model_600.pt`, sha256 `f88b1f9b…e3adf6` |
| Q | `/tmp/opencode/height-q-exp-20261110-final-0p05-fair-v1/100pct`, `q.pt` sha256 `e59d738a…d2236`, manifest `db267188…e0e9` |
| MJX model (diagnostic) | `…/mjx-go2trot-20261115-a/artifacts/variants/model_env0_diag_nocylbox.mjb`, sha256 `f55cf10b…9b30b`, 255 geom pairs, `nq = 19` |
| baseline model it derives from | `artifacts/nov10/model_env0.mjb`, sha256 `52eaf8c9…b7a8` (byte-identical to the model a fresh CPU rollout regenerates) |
| reference rollout | `artifacts/nov10/torch_ref.npz` (100 steps, env 0, seed 0, `cmd = [1,0,0]`, Q2 CPU + Torch) |
| weights | `artifacts/nov10/weights.npz`, sha256 `b59d985b…6188` |

**Diagnostic collision limitation (stated explicitly).** The MJX model removes
exactly the 64 unsupported (cylinder, box) self-collision pairs that MJX cannot
build. It is not the baseline robot contact model: all contacts in the reference
rollout are plane–sphere/plane–cylinder, where the variant was shown
bit-identical, but contact-rich behaviour in general is not reproduced. Every
numerical model claim here is about this diagnostic model; the closed-loop
episodes in §4.7 use the product's own MuJoCo Warp backend and are not affected
by it.

### 3.4 Environments (never the product `.venv`)

| env | contents |
|---|---|
| `env/` (copy of the earlier JAX freeze) | jax/jaxlib 0.9.2, jax-cuda13-plugin 0.9.2, mujoco 3.11.0, mujoco-mjx 3.11.0, numpy 2.4.6, scipy 1.17.1, **qpax 0.1.4** |
| `env_coexist/` (copy of the earlier coexistence env) | jax 0.9.2 + mujoco 3.11.0 + mujoco-mjx + qpax 0.1.4 **plus** torch 2.13.0+cu130, mujoco-warp 3.11.0, warp-lang 1.16.0, tensordict 0.13.0 — used for the real closed loop |

No dependency was installed or upgraded; both environments are copies of ones
built in the earlier investigations, and the earlier report's twelve
`nvidia-*` wheel upgrades relative to the product lock still apply to them.
Both ran with `XLA_PYTHON_CLIENT_PREALLOCATE=false`.

---

## 4. Evidence

### 4.1 Parity with the real artifacts (gate before any control claim)

Measured against the recorded Q2/Torch rollout (`scripts/parity.py`):

| quantity | max abs deviation |
|---|---|
| 48-D observation (100 steps) | `9.4e-7` |
| policy mean vs recorded action | `5.3e-7` |
| Q vs recorded Q (with normalisation) | `5.9e-7` |
| one-step `qpos` / `qvel` | `1.5e-7` / `7.5e-6` (the record is f32) |
| end-to-end `h(F(x_t,a_t))` vs `h(x_{t+1})`, 99 steps | `4.5e-6` |
| probe rows (`stand`, `sat1`, `satfull`) obs / policy / Q | `4.4e-6` / `7.2e-7` / `2.1e-7` |
| action→target semantics | `target_pre[t] = action[t-1] * scale` to `5.4e-8` |
| **live MuJoCo Warp closed loop**: JAX obs vs Q2 `get_states` | `1.0e-5` (max over 600 steps) |

The live gate matters: it shows the Torch→JAX state exchange used by the
controller reproduces the product's own observation, not just a recorded file.

### 4.2 Analytic validation of coordinates, row and QP (`scripts/synthetic.py`)

| check | result |
|---|---|
| retraction round trip `local_step(q, retract(q, xi))` | `1.0e-16` |
| body-frame vs world-frame rotation hypothesis | `0.0` vs `1.4e-2` separation (unambiguous) |
| gradient of an affine toy barrier in tangent coordinates | `0.0`; directional vs finite difference `7.7e-11` |
| row `r` and rate `grad_h v0` against an affine surrogate model | exact (`0.0`) |
| QP vs closed-form half-space solution (inactive / active / strong) | `3.2e-8`, `8.3e-8`, `1.4e-8`; iterations 6–7 |
| QP vs scipy SLSQP (box + halfspace, bound active) | `3.4e-8` |
| infeasible QP (zero row, positive requirement) | finite output but `converged = 0` after 30 iterations — rejected, **not** reported as proven infeasibility |
| acceptance predicate: NaN / out-of-box / row-violating / good | reject / reject / reject / accept |

### 4.3 Delta sweep: derivative accuracy and local-affine error (`scripts/derivatives.py`)

Excerpt (full table in `results_tables.md`); `rate0` is `grad_h v0` in Q-units/s
at the nominal action, `|r|` the row norm, `|B_pos|`/`|B_vel|` the position and
velocity blocks of the action Jacobian:

| delta | state | rate0 | \|r\| | \|B_pos\| | \|B_vel\| | FD err @1e-4 | FD err @1e-2 | v rel err @0.2 | h change error @0.2 |
|---|---|---|---|---|---|---|---|---|---|
| 0.02 | t0 | -29.37 | 43.47 | 13.04 | 652.2 | 2.1e-9 | 3.3e-11 | 5.8e-16 | +1.61 |
| 0.02 | t4 | -22.61 | 9.71 | 12.40 | 620.0 | 6.9e-9 | 5.6e-11 | 6.1e-16 | +0.299 |
| 0.02 | t10 | +1.72 | 8.81 | 11.64 | 582.0 | 2.1e-9 | 1.5e-11 | 1.7e-15 | -0.0287 |
| 0.02 | t76 | -1.05 | 5.54 | 11.20 | 559.9 | 3.2e-9 | **2.2** | 1.8e-15 | +0.0036 |
| 0.02 | satfull | -27.01 | 290.04 | 14.82 | 741.0 | 8.4e-9 | 5.4e-11 | 5.8e-16 | +22.6 |
| 0.004 | t10 | -9.38 | 4.38 | 0.380 | 95.0 | 1.3e-7 | 9.1e-6 | 9.2e-15 | +0.0431 |
| 0.002 | t0 | -65.93 | 36.51 | 1.331 | 665.5 | 1.8e-9 | 1.9e-11 | 6.5e-16 | +1.16 |
| 0.002 | t4 | **-593.32** | 8.38 | 1.264 | 632.0 | 1.9e-7 | 1.3e-9 | 6.7e-16 | +1.03 |
| 0.002 | t10 | **-28.52** | 4.33 | 0.190 | 95.2 | 1.8e-7 | 1.6e-9 | 8.8e-15 | +0.0626 |
| 0.002 | t76 | -85.05 | 3.97 | 1.140 | 570.1 | 1.6e-7 | 1.3e-9 | 6.9e-15 | +0.153 |
| 0.002 | satfull | -2416.1 | 161.91 | 1.517 | 758.6 | 2.2e-3 | 2.2e-5 | 1.2e-15 | +26.9 |
| 0.001 | t10 | -31.04 | 4.31 | 0.095 | 95.4 | 1.6e-7 | 1.7e-9 | 8.9e-15 | +0.0366 |

Reading:

* **The Jacobian is right.** Forward mode agrees with central differences to
  `1e-9`–`1e-11` for the smooth cases and degrades exactly where the map is
  non-smooth (t76 at `1e-2`, `satfull` under torque clipping, t28 at `1e-4`).
* **`v_delta` is a genuine state derivative.** Its position block scales like
  `delta` (`13.0 -> 1.33 -> 0.67`), its velocity block converges
  (`652 -> 666`), and the difference from `qvel` shrinks with `delta`
  (`18.6 -> 0.95` at `t=0`).
* **The rate does not converge to a usable limit.** For contact states `rate0`
  changes sign and grows by 1–2 orders of magnitude as `delta` shrinks
  (`t=4: -22.6 (0.02) -> -281 (0.004) -> -593 (0.002)`; `t=28:
  +1.70 -> -16.7 -> -44.3`). The `t=10` state even switches solver regime
  (`|B_vel| = 582 -> 95` between `delta = 0.01` and `0.004`). This is the
  timestep-dependent contact regularisation the brief warned about: with a much
  smaller step the constraint impulse needed to hold the same penetration is
  much larger, so the *instantaneous* acceleration — and therefore `dh/dt` —
  is a solver artefact, not a property of the trajectory.
* **Local-affine prediction error is zero until a discrete event.** At fixed
  `delta`, random action perturbations up to 0.2 policy units give relative
  errors `1e-15` for every state, because the map really is affine while the
  active contact set and the torque clip are unchanged. The error appears only
  at the events (§4.4).

### 4.4 Where the affine model stops being exact (`scripts/breakpoints.py`)

Per action component, a ±0.5 policy-unit grid (41 points) around the nominal
action; a breakpoint is the first grid point whose local-affine error exceeds
`1e-8` relative:

| delta | state | \|r\| | breakpoints (component: negative / positive) | max rate error |
|---|---|---|---|---|
| 0.002 | t0, t1, t4, t10, t28, t39 | 36.5 … 4.2 | **none within ±0.5** | 0.0 |
| 0.002 | satfull | 161.9 | joint 1 at -0.15, joint 4 at +0.30 (torque clip) | 8.6 Q/s |
| 0.02 | t4 | 9.71 | thigh 5 at +0.25 | 0.044 Q/s |
| 0.02 | t10 | 8.81 | calf 7 at -0.125, calf 8 at +0.325 | 0.99 Q/s |
| 0.02 | t28 | 4.76 | calves 5–8 at -0.15 … +0.30 | 1.15 Q/s |
| 0.02 | satfull | 290.0 | joints 1,2,4,5 (torque clip) | 30.5 Q/s |

So `delta = ctrl_dt/10` keeps the local model valid over the whole action box
for the sampled states, while `delta = ctrl_dt` does not (one or two joints
cross a contact-set change a quarter of a unit away). That is the one genuine
argument for a small `delta` — and it is exactly the setting where the *rate*
estimate becomes unusable (§4.3) and the required action move explodes (§4.5).

### 4.5 Authority versus requirement — why the small-`delta` QP is infeasible

The QP must move the action by at least `|s| / |r|` (with `W = I` this is the
minimum-norm move; a box makes it a lower bound):

| delta | median \|s\| [Q/s] | median required move [policy units] | p90 | states needing > 2 units |
|---|---|---|---|---|
| 0.02 | 2.76 | 0.638 | 1.79 | 6.8 % |
| 0.004 | 14.79 | 3.19 | 10.7 | 67.0 % |
| 0.002 | 31.77 | 7.31 | 27.0 | 81.6 % |

The actuator authority over the barrier rate is `|r| ≈ 3–40 Q-units/s per policy
unit` and does not grow as `delta` shrinks (it converges, §4.3), while the
demanded rate correction `-kappa h - grad_h v0` does. Consequently a decision is
accepted (solved, in box, row satisfied) in 100 % of states at
`delta = ctrl_dt`, 82.5 % at `ctrl_dt/5` and 62.1 % at `ctrl_dt/10` with a ±2
box — the QP here returns a non-finite point and `converged = 0` when no
feasible action exists, which the acceptance test reports as no accepted action
rather than as proven infeasibility. This is a structural statement about the
method on this task, not a solver issue.

### 4.6 State probes: local pass versus the real condition (`scripts/probes.py`)

103 states = the 100 reference-rollout steps (50 inside the set, 53 outside with
`c` = median) plus `stand`, `sat1`, `satfull`. One linearisation, one QP, then
three honest checks at the executed action:

* `lin_res` — the linear constraint recomputed from the QP solution;
* `true small rate residual` — `grad_h · v_delta(x, a_out) + kappa h(x)` using an
  extra small step (validation only);
* `full exp res` — the actual successor over one full 0.02 s evaluation step,
  `h(x_{t+1}) - h(x_t) exp(-kappa dt)`, with the action written into the
  previous-target channel.

Summary across configurations (only the last column counts states that were
*accepted* yet fail the true full-interval condition):

| config | accepted | fallbacks | nominal outside box | mean box clip | mean CBF move | full cond | nominal | set kept | nominal | accepted-but-true-fail |
|---|---|---|---|---|---|---|---|---|---|---|
| δ=0.02, box ±2, κ=10 | 103/103 | 0 | 0.864 | 0.562 | 0.163 | 0.592 | 0.476 | 0.883 | 0.864 | 42 |
| δ=0.02, box ±5, κ=10 | 103/103 | 0 | 0.000 | 0.000 | 0.160 | 0.495 | 0.476 | 0.864 | 0.864 | 52 |
| δ=0.004, box ±2, κ=10 | 85/103 | 18 | 0.864 | 0.562 | 0.737 | 0.447 | 0.476 | 0.845 | 0.864 | 46 |
| δ=0.002, box ±2, κ=10 | 64/103 | 39 | 0.864 | 0.562 | 0.504 | 0.495 | 0.476 | 0.835 | 0.864 | 34 |
| δ=0.002, box ±2, κ=2 | 64/103 | 39 | 0.864 | 0.562 | 0.504 | 0.524 | 0.495 | 0.835 | 0.864 | 31 |
| δ=0.002, box ±2, κ=35 | 65/103 | 38 | 0.864 | 0.562 | 0.567 | 0.427 | 0.456 | 0.825 | 0.864 | 40 |
| δ=0.02, box ±2, κ=10, trust 0.25 | 20/103 | 83 | 0.864 | 0.562 | 0.560 | 0.476 | 0.476 | 0.874 | 0.864 | 10 |

Per-state detail for the best-behaved configuration (`δ = 0.02`, box ±2, κ = 10):

| state | h0 | rate0 | \|r\| | move | box clip (max) | CBF extra (max) | full exp res | h after | h after (nominal) | in set after |
|---|---|---|---|---|---|---|---|---|---|---|
| t0 free flight | -2.869 | -29.37 | 43.5 | 0.992 | 0.992 | 0.769 | +0.673 | -1.676 | -1.843 | no |
| t1 free flight | -1.843 | +62.77 | 25.9 | 1.098 | 1.098 | 0.000 | +0.284 | -1.225 | -1.242 | no |
| t4 contact onset | +0.195 | -22.61 | 9.7 | 1.280 | 0.667 | 1.280 | -0.246 | -0.087 | +0.042 | **no** |
| t6 contact | +0.025 | -2.73 | 3.8 | 0.433 | 0.090 | 0.433 | -0.075 | -0.054 | -0.027 | **no** |
| t10 sustained | +0.065 | +1.72 | 8.8 | 0.000 | 0.000 | 0.000 | +0.017 | +0.071 | +0.071 | yes |
| t28 contact | +0.018 | +1.70 | 4.8 | 0.823 | 0.823 | 0.000 | -0.159 | -0.145 | -0.149 | **no** |
| t39 contact lost | +0.071 | +5.46 | 7.7 | 0.735 | 0.735 | 0.000 | -0.074 | -0.016 | -0.005 | **no** |
| t76 late | -0.047 | -1.05 | 5.5 | 0.230 | 0.230 | 0.193 | -0.013 | -0.052 | -0.065 | no |
| stand | -2.638 | +71.41 | 50.7 | 1.450 | 1.450 | 0.000 | +0.617 | -1.544 | -1.670 | no |
| sat1 | -2.545 | +60.93 | 33.5 | 1.262 | 1.262 | 0.000 | +0.521 | -1.562 | -1.567 | no |
| satfull | -25.85 | -27.01 | 290.0 | 1.209 | 1.209 | 1.038 | +20.90 | -0.269 | -3.773 | no |

What this shows, plainly:

* Of 103 accepted decisions, **42 satisfy the linear row and still violate the
  true full-interval condition**; 12 leave the set they started inside (the
  nominal policy leaves it in 14). The filter's successor barrier is higher than
  nominal in 73 of the 103 states and lower in 30, with a mean gain of `+0.047`
  Q-units — while the mean box-clipping component of the move is 0.562 and the
  mean CBF component 0.163 (§5.3). With a non-binding box the same comparison is
  69 better / 19 worse / 15 equal and `+0.029` mean gain.
* The intervention is not a small correction: 0.99–1.45 policy units on the
  free-flight and standing probes, of which **all** is box clipping.
* Of the tabulated states the filter is *worse* than nominal at t4, t6 and t39.
  The first two are the states where the CBF itself (not the clip) moves the
  action most (1.28 and 0.43 units), and both are inside-set states that the
  filter pushes out (t4: -0.087 vs +0.042, t6: -0.054 vs -0.027); t39 is
  clip-dominated (0.735 of the move) and lands marginally lower (-0.016 vs
  -0.005).
* A trust region of 0.25 makes the whole thing inert: 83/103 QPs become
  infeasible, the accepted ones move 0.014 units on average, and the measured
  outcomes equal the nominal column.

### 4.7 Closed-loop episodes (real Q2 environment, MuJoCo Warp)

One evaluation environment, `num_envs = 1`, headless, `cmd = [1,0,0]`, no pushes,
no command resampling, `episode_length_s = 100`. For each seed the same
`capture_state()` snapshot is restored for the nominal-only and filtered runs, so
both start from an identical state; 100 control steps each; nothing discarded.
Live observation parity in these runs: `1.0e-5` max.

| delta | box | seed | variant | h start | h end | Q mean | Q min | height mean | intervened | Δa mean | Δa max | accepted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.02 | ±2 | 0 | nominal | -2.595 | +0.084 | -1.019 | -3.663 | 0.3320 | 0.00 | 0.000 | 0.000 | 1.00 |
| 0.02 | ±2 | 0 | filtered | -2.595 | +0.131 | -1.017 | -3.663 | 0.3194 | 0.85 | 0.510 | 1.885 | 1.00 |
| 0.02 | ±2 | 1 | nominal | -2.498 | +0.003 | -1.147 | -3.567 | 0.3333 | 0.00 | 0.000 | 0.000 | 1.00 |
| 0.02 | ±2 | 1 | filtered | -2.498 | +0.119 | -1.161 | -3.567 | 0.3176 | 0.91 | 0.595 | 1.718 | 1.00 |
| 0.02 | ±2 | 2 | nominal | -7.902 | -6.759 | -7.082 | -8.971 | 0.3170 | 0.00 | 0.000 | 0.000 | 1.00 |
| 0.02 | ±2 | 2 | filtered | -7.902 | -6.715 | -7.256 | -12.567 | 0.2991 | 0.90 | 1.225 | 4.117 | 1.00 |
| 0.02 | ±5 | 0 | nominal | -2.595 | +0.084 | -1.019 | -3.663 | 0.3320 | 0.00 | 0.000 | 0.000 | 1.00 |
| 0.02 | ±5 | 0 | filtered | -2.595 | +0.030 | -1.059 | -3.663 | 0.3281 | 0.44 | 0.198 | 1.480 | 1.00 |
| 0.02 | ±5 | 1 | nominal | -2.498 | +0.003 | -1.147 | -3.567 | 0.3333 | 0.00 | 0.000 | 0.000 | 1.00 |
| 0.02 | ±5 | 1 | filtered | -2.498 | +0.035 | -1.133 | -3.567 | 0.3287 | 0.50 | 0.199 | 1.978 | 1.00 |
| 0.02 | ±5 | 2 | nominal | -7.902 | -6.759 | -7.082 | -8.971 | 0.3170 | 0.00 | 0.000 | 0.000 | 1.00 |
| 0.02 | ±5 | 2 | filtered | -7.902 | -6.579 | **-8.172** | **-29.164** | 0.3153 | 0.82 | 1.263 | 4.868 | 1.00 |
| 0.002 | ±2 | 0 | nominal | -2.595 | +0.084 | -1.019 | -3.663 | 0.3320 | 0.00 | 0.000 | 0.000 | 1.00 |
| 0.002 | ±2 | 0 | filtered | -2.595 | +0.121 | -1.235 | -8.984 | 0.3146 | 0.42 | 0.485 | 4.147 | 0.50 |
| 0.002 | ±2 | 1 | nominal | -2.498 | +0.003 | -1.147 | -3.567 | 0.3333 | 0.00 | 0.000 | 0.000 | 1.00 |
| 0.002 | ±2 | 1 | filtered | -2.498 | **-13.675** | -1.432 | -14.743 | 0.3137 | 0.55 | 0.548 | 4.869 | 0.69 |
| 0.002 | ±2 | 2 | nominal | -7.902 | -6.759 | -7.082 | -8.971 | 0.3170 | 0.00 | 0.000 | 0.000 | 1.00 |
| 0.002 | ±2 | 2 | filtered | -7.902 | -7.082 | -7.341 | -11.363 | 0.3200 | 0.46 | 0.516 | 3.179 | 0.68 |

(The nominal rows are identical across `delta` and box settings — the same
snapshots are restored, as intended.)

Interpretation:

* No episode terminated (no base contact) in either variant; this is a 2 s
  window on standing/trotting states, not a survivability test.
* **No closed-loop configuration improves.** With the non-binding box the mean Q
  is unchanged or worse (`-1.019 -> -1.059`, `-1.147 -> -1.133`,
  `-7.082 -> -8.172`) and the worst state degrades badly (`Q_min -8.97 ->
  -29.16`). The two seeds that gain slightly on one metric lose on another
  (seed 1: Q better by 0.014, final `h` better by 0.03, height lower).
* `delta = 0.002` is clearly harmful: only 42 %–69 % of decisions are accepted,
  the accepted ones move the action by up to 4.9 units after clipping, and seed 1
  falls from `h = +0.003` to `-13.675` within one episode.
* In the real environment 48 %–80 % of the *policy's own* steps have a joint
  target outside ±2, so the ±2 box trims the policy continuously even when the
  CBF does nothing.

### 4.8 Latency

Boundary actually measured (statement, as required):

```text
inside   torch CUDA state tensors
          -> jnp.asarray conversion (zero-copy on the state arrays; 2 scalar
             Host-to-Device copies, ~16 B, for phase and frequency)
          -> nominal policy + h + tangent gradient      (one executable)
          -> one small-step predictor call (v0)
          -> action-Jacobian row (12 forward JVPs)
          -> one QPax solve
          -> acceptance / fallback selection
          -> block_until_ready on the selected action (one synchronisation)
outside  environment construction, artifact loading, compilation, the
          full-interval validation checks, and advancing the environment
```

24 states × 10 repeats = 240 warmed decisions per configuration; every decision
is synchronised before the clock is read (no dispatch-only timing):

| delta | p50 | p95 | max | mean | > 50 ms | accepted |
|---|---|---|---|---|---|---|
| 0.002 | **10.50 ms** | 16.65 ms | 17.19 ms | 10.83 ms | 0/240 | 54 % |
| 0.02 | **10.97 ms** | 16.45 ms | 18.05 ms | 11.19 ms | 0/240 | 100 % |

(The `delta = ctrl_dt/10` measurement was repeated in a second independent process
and gave p50 10.61 ms, p95 16.71 ms, max 18.24 ms — run-to-run spread is ~0.1 ms
at the median and ~1 ms at the maximum. The table quotes the stored run; §1 and
the verdict quote the range.)

Stage medians (each stage measured separately with its own launch and sync, so
they do not add up exactly to the fused decision):

| stage | δ=0.002 p50 / p95 | δ=0.02 p50 / p95 |
|---|---|---|
| Torch→JAX conversion | 0.37 / 1.04 ms | 0.34 / 0.93 ms |
| nominal + h + gradient | 0.34 / 0.59 ms | 0.45 / 0.63 ms |
| small step `v0` | 2.46 / 4.33 ms | 3.71 / 5.14 ms |
| action Jacobian row | 4.47 / 8.93 ms | 6.84 / 10.79 ms |
| one QP solve | 3.50 / 5.24 ms | 1.51 / 1.89 ms |

Setup: compiling the controller (trace + XLA) takes **17–19 s** per
configuration; the first Warp step adds its own JIT (cached). Device memory
stayed at ≈1.9 GiB for the process with preallocation disabled.

The in-loop p50 in the closed loop (10.18, 9.89, 13.15 ms at δ=0.02, box ±2) is
consistent with the standalone measurement, so the boundary is representative of
production-like use.

**This is a finite-sample statement, not a real-time guarantee.** The margin is
~3× the target, but a decision is ~5–6× longer than Q2's 20 ms control interval
if "real time" means 50 Hz; see §4.9.

### 4.9 GPU residency and profiling (Nsight Systems 2026.1.3)

Trace: `traces/ctl-d0.002.nsys-rep` and `traces/ctl-d0.02.nsys-rep` (temporary),
40 profiled decisions each, `-c cudaProfilerApi`:

| metric | δ=0.002 | δ=0.02 |
|---|---|---|
| GPU kernel time per decision | 1.94 ms (14 260 kernels / 40) | 1.34 ms (9 282 / 40) |
| share of measured wall time | ≈18 % | ≈12 % |
| `cuGraphLaunch` per decision | 199.5 | 256.3 |
| `cudaLaunchKernel` + `cuLaunchKernel` per decision | 357 | 205 |
| device→device copies per decision | 90.8 | 89.3 |
| device→host copies per decision | 21.6 (≈1 byte each, 0.5 % of API time) | 14.7 (≈1 byte each, 0.3 %) |
| host→device copies per decision | 2 (16 B total: phase, frequency scalars) | 2 |
| `cuStreamSynchronize` per decision | 21.6 (68 % of API time) | 14.7 (74 %) |
| largest kernel | cuSOLVER `getrf_wo_pivot` 47 µs × 22.6/decision (55 % of GPU time), `trsv_*` (26 %) | same pattern |

Attribution: the GPU work is dominated by the QP's dense f64 cuSOLVER
factorisations, not by MJX physics. The 1-byte device→host reads and the stream
synchronisations scale with the QP's interior-point iteration count (median 8–10,
max 30, data-dependent), which is consistent with the QP loop being *host
synchronised per iteration* rather than device-resident — most plausibly because
cuSOLVER custom calls cannot live inside a device-side `while_loop`. That
mechanism is inferred, not proven; what is measured is that a decision contains
~15–22 host synchronisations and ~15–22 one-byte readbacks, so the honest
description is **device-resident model with a host-synchronised QP**, not "no
host traffic". The payload (action) never crosses the bus: it is handed to Torch
through DLPack, and its buffer pointer is shared (verified).

---

## 5. What was learned

### 5.1 Delta sensitivity

Small `delta` buys local validity and costs everything else:

* local-affine validity over the whole ±0.5 action box: δ ≤ 0.002 yes,
  δ = 0.02 no (contact-set breakpoints at 0.10–0.33 units);
* instantaneous rate stability: the opposite — `rate0` varies by factors of
  10–100 and changes sign between δ = 0.02 and δ = 0.002 for contact states;
* required action move: 0.64 units median at δ = 0.02 versus 7.31 at δ = 0.002;
* acceptance: 100 % versus 62 %;
* predicting the *actual* full-interval change: median error 0.05 Q-units at
  δ = 0.02, 0.30 at δ = 0.004, 0.67 at δ = 0.002 (the rate estimate is
  multiplied by 0.02 s and compared against the real 0.02 s successor with the
  history channel frozen). The residual is concentrated in transients: at
  δ = 0.02 the steady-contact states are predicted to 0.003–0.02 Q-units while
  the two free-flight states miss by 0.16 and 1.6; at δ = 0.002 the worst
  contact state (t4) is off by 11.7, which is exactly the `-593/s` rate applied
  to the interval while the real successor moves from `+0.195` to `+0.003`.

The mechanism is contact regularisation, not arithmetic: at a smaller timestep
the constraint impulse required to hold the same penetration is larger, so the
one-step acceleration — and `dh/dt` — reflects the solver's timestep scaling.
A "continuous-time CBF" cannot be evaluated more accurately by shrinking `delta`
here, because the quantity being estimated is dominated by how the engine
regularises contacts at that timestep. This also means the small-`delta` estimate
is not a better approximation of the true trajectory derivative; it is a
different, stiffer numerical system.

**The only `delta` at which the QP stays feasible and the rate estimate stays
stable is `delta = ctrl_dt`** — at which point the rate condition multiplied by
the interval *is* the discrete-time condition the brief asked not to substitute
silently. We therefore report it as a labelled
degenerate variant: `linearise-then-discretise` with `h(t+dt) >= h(t)e^{-kappa dt}`
and `kappa = -ln(1-beta)/dt`. It is not the continuous-time method as specified.

### 5.2 Local numerical success versus set maintenance

* Local success is real and cheap: within a contact regime the map is affine to
  machine precision, so `jacfwd` gives an exact Jacobian, and the QP solves a
  well-posed 12-variable problem in ~1.5–3.6 ms on the GPU with
  `3e-8` agreement against closed forms.
* Local success says nothing about the barrier: 41 %-50 % of accepted decisions
  fail the true full-interval condition, and the mean successor barrier only
  improves by 0.03-0.05 Q-units while the action moves by 0.16-0.60. This
  reproduces the earlier QP study's central finding on a different (rate-based)
  formulation — the tangent-plane solution is not conservative — and adds the
  observation that the Q-set is far from invariant under the nominal policy.
* The frozen-history approximation costs as much as the model error: the action
  written into the previous-target channel changes `h` by 0.24 on average (max
  17.3), which is comparable to the whole full-interval change. At δ = 0.02 the
  jump happens to help (`full_cond_exp_frozen` 0.505 vs `full_cond_exp` 0.592);
  at δ = 0.002 it hurts (0.398 vs 0.495). Any continuous-time formulation on this
  observation set inherits that ambiguity.
* The Q-defined set is not invariant under the nominal policy at the median
  threshold: only 47.6 % of states satisfy `h(t+dt) >= h e^{-kappa dt}`, and the
  nominal policy leaves the set in 14 of 103 steps (13.6 %). No barrier can be
  judged against a set the nominal controller does not respect; choosing `c`
  from nominal behaviour was not enough.

### 5.3 A measurement artefact worth recording

The `[-2, +2]` action box used by the earlier MPPI and QP studies is not a
property of this task: the trained policy exceeds it on 86.4 % of sampled states
and on 48 %–80 % of closed-loop steps. With that box, a QP whose objective is
distance to the nominal action is largely a **projector onto the box**, and any
apparent improvement must be separated from that effect before it is attributed
to the constraint. In this study the separation is decisive: box clipping moves
the action by 0.562 units on average, the CBF by 0.163, and removing the clip
removes the improvement.

---

## 6. Interfaces and recommendation

### 6.1 Interface sketch actually used (`scripts/single_qp.py`)

```python
class PredictionModel:                    # replaceable contact model
    @classmethod
    def build(cls, model_path, art, delta) -> "PredictionModel": ...
    def step(self, qpos, qvel, u) -> (qpos, qvel)      # one delta advance
    def v(self, x, a) -> Array[37]                     # local state derivative

class Barrier:                            # replaceable barrier
    def h(self, x) -> Float
    def h_from_obs(self, obs) -> Float
    def grad(self, x) -> Array[37]         # tangent-coordinate derivative

# module-level: one locally action-affine row from (model, barrier, x, a0)
cbf_row(model, barrier, x, a0) -> (r, grad_h.v0, h, grad_h)

class QPSettings:  W, lo, hi, trust, solver_tol, max_iter
solve_cbf_qp(row, s, a_nom, settings) -> (a, converged, iters)

def acceptance(a_star, a_nom, r, h, rate0, kappa, settings) -> (finite, in_box,
                                                               lin_res, ok, accept)

class SingleQPController:                 # the tester; knows no solver internals
    @classmethod
    def build(cls, model_path, art, delta, c, kappa, qp, *, jit=True): ...
    def nominal(self, x);  def h(self, x)
    def decide(self, x, a_nom) -> (a, diagnostics)
    def decide_x(self, x) -> (a, diagnostics)   # includes the nominal policy
    # reset lifecycle: stateless.  Nothing is carried between decisions, so a
    # task reset needs no controller reset; a stateful variant (warm start,
    # filtered previous action) would add `reset(state)`.
```

Boundaries preserved for the future: a better contact model or an analytic
control-affine model only has to provide `step`/`v`; the barrier only `h`/`grad`;
a different QP solver only `solve_cbf_qp`; an SQP/NLP strategy would sit beside
`SingleQPController` and consume `cbf_row` without changing the tester.

### 6.2 Recommendation

**Do not proceed with this single-QP controller on the current evidence.** The
latency premise is satisfied, the numerics are correct, and the single-QP scope
was respected — but the method does not improve the measured barrier, and its
apparent success at the inherited ±2 box is an action-clipping effect.

If the direction is to be revised rather than dropped, the specific assumptions
to change, in priority order:

1. **Replace the instantaneous-rate condition.** On this plant the usable
   condition is finite-step: `h(x_{t+1}) >= h(x_t) e^{-kappa dt}` predicted with a
   small-step *simulation* (not a rate linearisation), or a multi-step/backup
   condition. Anything that needs `dh/dt` at contact is measuring the solver.
2. **Choose the action box from the policy, or drop it.** Use the policy's
   support (±5 here), or make the box a soft reporting device; a ±2 hard box
   makes the controller a projector and invalidates comparisons.
3. **Establish an invariant set first.** Until a `(c, kappa)` pair exists that
   the nominal policy respects on held-out rollouts, a CBF filter is being
   measured against a set the plant does not maintain. The current Q is a
   discounted return whose per-step change is one discounted reward, which is
   the structural reason.
4. **Handle the previous-target jump explicitly** (e.g. treat it as part of the
   one-step map and state the discrete channel separately) instead of freezing
   it inside a "continuous" model.
5. Only then revisit solver throughput: the QP is already fast enough; the
   remaining latency is the 12-JVP Jacobian (~4.5–6.8 ms) and the QP's host
   synchronisation, both addressable (fewer JVP directions, device-side
   factorisation, CUDA-graph capture) if the method ever earns them.

---

## 7. Reproduction, cleanup and gaps

### 7.1 Permanent files

| file | note |
|---|---|
| `docs/plans/supplements/gpu_qp_single_step/prompt.md` | the brief, byte-identical (sha256 `c1e37bf5…e94f18`) |
| `docs/plans/supplements/gpu_qp_single_step/REPORT.md` | this report |
| `…/scripts/q2cbf.py` | artifacts, 48-D observation, policy/Q, local coordinates, PD+MJX step |
| `…/scripts/single_qp.py` | prediction model, barrier, row, QP settings, acceptance, controller |
| `…/scripts/states.py` | probe-state construction from the record |
| `…/scripts/parity.py` | artifact parity gate |
| `…/scripts/frames.py` | action/target alignment and free-joint frame diagnostics |
| `…/scripts/synthetic.py` | analytic coordinates/row/QP validation |
| `…/scripts/derivatives.py` | delta sweep, FD Jacobian checks, local-affine errors |
| `…/scripts/breakpoints.py` | affine breakpoints (torque clip, contact set) |
| `…/scripts/probes.py` | 103-state probe experiment, local vs full-step checks |
| `…/scripts/latency.py` | warmed latency boundary + nsys hook + stage attribution |
| `…/scripts/closed_loop.py` | real MuJoCo Warp episodes, matched nominal control |
| `…/scripts/analyse.py` | JSON → markdown tables |
| `…/results_tables.md` | the full tables this report quotes (copy of the temporary `results/tables.md`) |
| `…/scripts/README.md` | layout, environments, exact reproduction commands, seeds |

### 7.2 Commands

From `/tmp/opencode/gpu-qp-single-step-20261118-a` with `PYTHONPATH=scripts`:

```bash
# parity / frames / analytic gates
env/bin/python scripts/parity.py
env/bin/python scripts/frames.py
env/bin/python scripts/synthetic.py

# delta sweep, breakpoints, probes
env/bin/python scripts/derivatives.py results/derivatives.json
env/bin/python scripts/breakpoints.py
env/bin/python scripts/probes.py --delta 0.02 --kappa 10 --out results/probes_d0.02_box2.json
env/bin/python scripts/probes.py --delta 0.02 --kappa 10 --lo -5 --hi 5 \
    --out results/probes_d0.02_box5.json
env/bin/python scripts/probes.py --delta 0.002 --kappa-set 2,10,35 \
    --out results/probes_d0.002_kappa.json
env/bin/python scripts/probes.py --delta 0.02 --kappa 10 --trust 0.25 \
    --out results/probes_d0.02_trust0.25.json

# latency (real Torch/Warp/JAX exchange)
env_coexist/bin/python scripts/latency.py --delta 0.002 --repeats 10 --n-states 24 \
    --out results/latency_d0.002.json
nsys profile -o traces/ctl-d0.002 --trace=cuda -c cudaProfilerApi \
    --capture-range-end=stop env_coexist/bin/python scripts/latency.py \
    --delta 0.002 --repeats 2 --n-states 6 --profile --out results/latency_profile.json

# closed loop, one environment at a time
PYTHONDONTWRITEBYTECODE=1 env_coexist/bin/python scripts/closed_loop.py \
    --delta 0.02 --kappa 10 --steps 100 --seeds 0,1,2 --out results/closed_loop_d0.02.json

# tables
env/bin/python scripts/analyse.py > results/tables.md
```

Everything except the two `latency.py` runs is JAX-only and needs `env/`. All
runs used `XLA_PYTHON_CLIENT_PREALLOCATE=false` and f64. The shipped scripts are
Ruff-formatted copies of the files that ran (`ruff check` clean under the product
configuration); the parity, synthetic and table-generating gates were re-run from
the formatted copies with identical results.

### 7.3 Temporary evidence

`/tmp/opencode/gpu-qp-single-step-20261118-a/`: the two copied environments
(4.3 GiB + 7.3 GiB), the checkout copy, artifacts (model, weights, reference
rollout, checkpoint, Q manifest), every `results/*.json`, the `traces/*.nsys-rep`
profiles and their SQLite exports, and `results/tables.md`. It reads
read-only `/tmp/opencode/mjx-go2trot-20261115-a/` (diagnostic model, checkout)
and `/tmp/opencode/height-q-exp-20261110-final-0p05-fair-v1/100pct` (Q); neither
was modified. Cleanup: `rm -rf /tmp/opencode/gpu-qp-single-step-20261118-a`
after review; the Q artifact, checkpoint and MJX model are also temporary and
are needed to re-run any gate. No process was left running; the GPU returned to
its ~0.9 GiB desktop baseline.

### 7.4 Remaining gaps

* The model is the diagnostic collision variant; contact-rich behaviour beyond
  plane–foot contacts was never exercised in the JAX path. The closed-loop
  episodes use the product backend but only 3 seeds × 100 steps at one command.
* Only three closed-loop seeds, one command, and no perturbations: the episodes
  are wiring/behaviour evidence, not a performance study.
* Nothing here establishes forward invariance, safety, or that a Q superlevel set
  is a control barrier function. The `c` values are experiment settings.
* Multi-environment batching, VSim, hardware and long-horizon stability were not
  tested.
* The host-synchronisation mechanism inside QPax was inferred from counts, not
  from a per-call trace.
* No attempt was made to make the QP device-resident or to capture CUDA graphs;
  the latency budget did not require it.

### 7.5 Non-interference

`git -C BigRedGym status --short` before and after shows only the pre-existing
`docs/plans/investigations/mjx-jax/` deletion plus the untracked
`docs/plans/supplements/mjx-jax/` and this new
`docs/plans/supplements/gpu_qp_single_step/`. No product source, config,
`pyproject.toml`, `uv.lock`, `.venv`, `logs/`, artifact or `.opencode` file was
modified; nothing was committed and no todo was added.
