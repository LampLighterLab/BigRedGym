# Extra 4 — Post-touchdown stability progress

Date: 2026-12-02

Status: Implementation and verification approved — 2026-12-02. Approved weight
is 5.0; retain the full current command range, 0.45–0.65 m. No PPO training
budget, hardware operation, commit, or archive is authorized.

Initial implementation verification passed in [actual Exec V30](EXEC_CONTINUED_4.md).
Later V31–V32 training used the original five-condition predicate. The V33
standing-height amendment below is approved for implementation/testing only;
no new training budget is authorized by that amendment.

V33 verification passed: nominal zero-residual standing satisfies the band;
synthetic low/high supported poses fail shared stability, including CUDA
checks. Full regression/backend/build results are recorded in actual Exec V33.
No policy has been retrained with the standing-height amendment.

Parent: [Jump controller plan](../../jump_controller_plan.md), Extra 4.

## Goal and scope

Prioritize successful launch and safe settling before precise height tracking.
Supply landing guidance while the trigger timer remains active, without the
deployment-only touchdown-to-minus-one observation intervention. Operator
reset/rearm remains the only event-time reset; simulator contacts may still
define rewards and evaluation events.

The user clarified that training retains **all commanded heights 0.45–0.65 m**;
performance above 0.50 m is initially expected to be weaker, not excluded from
training. Report outcomes separately by commanded height. The earlier proposed
0.40–0.49 m restriction is superseded; do not alter or silently clamp bounds.
Keep existing launch qualification, height rewards, landing-completion rewards,
and other terms unchanged. Precise height tracking is not the initial success
expectation, but its existing objective is not removed by this change.

## Stability predicate

Use the same instantaneous predicate as pre-trigger readiness, with strict
thresholds matching the existing task:

| Condition | Required threshold |
| --- | --- |
| All four feet supported | Each world-up normal force exceeds 5 N |
| No forbidden contact | Existing non-foot contact threshold |
| Body tilt | Less than 10 degrees |
| Full 3D linear speed | Less than 0.15 m/s |
| Full 3D angular speed | Less than 0.5 rad/s |
| Standing body-origin height (V33 aligned profile) | Absolute error from 0.319 m less than 0.04 m |

$\mathrm{stable}_t$ is true only when **all six conditions** hold for the
V33 aligned profile. Explicit legacy profiles retain their historical five
conditions. Prior measurements and checkpoint results are not reclassified.

### V33 standing-height amendment — 2026-12-03

User requested the simpler shared-predicate change rather than a separate
height reward. Nominal zero-residual standing was measured for two CPU and two
Warp worlds, unchanged 80/2 simulation gains, 100/200 Hz and 95 ms EMA.
Last-second root-height means were approximately 0.31881785 m; full observed
range 0.31873286–0.31895509 m, quiet-supported fraction 100%. The configured
0.3337 m root reset height is not the standing equilibrium. Evidence:
`/tmp/opencode/go2jump-nominal-standing-20261203/REPORT.md` and adjacent traces,
script, config/source hashes and commands. This is body origin above flat
ground z=0, not COM height or a hardware calibration.

The added strict test is $|h_t-0.319|<0.04\,\mathrm{m}$ (approximately
0.279–0.359 m). It is shared by readiness, touchdown-stability progress and
qualified landing hold. It does not reward standing height during launch or
flight, alter takeoff qualification, add an actor height observation, reset
the timer, change existing weights or narrow the 0.45–0.65 m goal range.
Leaving the band interrupts a current stable hold, not its already-earned
historical best. Existing recovery and safety semantics remain unchanged.

User's “test it” authorizes implementation/regression checks, **not PPO
retraining**. Goal: reject a quiet low crouch and accept nominal supported
standing. Hard-gate sparsity remains a risk; normal height does not certify
normal joint posture or safe hardware recovery. New config requirements and
saved-artifact compatibility must be explicit; do not silently relabel an old
checkpoint as trained with this predicate.

Foot forces are world-up normal components. Forbidden contact retains the
existing task's non-foot force-magnitude threshold. Tilt excludes yaw;
linear and angular speed use full three-dimensional vectors.

## Activation indicator

Define $I_t^{\mathrm{settle}}=1$ only when **all** of these hold; otherwise it
equals zero:

1. This triggered event has confirmed flight followed by touchdown.
2. Its trigger timer has not been reset/rearmed.
3. The event has not finished.
4. There is no current forbidden contact.

Ordinary standing contact before flight is ineligible. Use the existing
confirmed-flight/first-touchdown bookkeeping; contact-force thresholds alone
are not a geometric-clearance oracle. Touchdown activation latches through
rebounds. Airborne or unstable samples interrupt the stable hold but do not
clear historical progress. No requested-height or ballistic launch
qualification is required for this **extra shaping term**: an underpowered
jump should still receive settling guidance.

The timer condition means an accepted event has not been explicitly reset,
not merely a floating-point comparison of the observation against minus one.
An advancing actor clock after event completion does not keep this reward
eligible: the separate event-finished gate takes precedence.

## Exact progress reward

Let $\Delta t$ be one physics-sampling interval and $H_t$ the current
uninterrupted eligible stable hold:

$$
H_t =
\begin{cases}
H_{t-1}+\Delta t, & \text{if eligible and stable}, \\
0, & \text{otherwise}.
\end{cases}
$$

Here, eligible means $I_t^{\mathrm{settle}}=1$. Normalize the hold duration:

$$
p_t=\min\left(\frac{H_t}{0.20\,\mathrm{s}},1\right).
$$

Maintain the historical best hold fraction for this event:

$$
b_t=\max(b_{t-1},p_t),\qquad b_{\mathrm{initial}}=0.
$$

The extra payment is

$$
\Delta R_t=w_{\mathrm{settle}}\,I_t^{\mathrm{settle}}\,(b_t-b_{t-1}).
$$

$\Delta R_t$ denotes the extra **touchdown-stability progress payment**.

- Total generated payment is bounded by $w_{\mathrm{settle}}$ per event.
- Equal or shorter repeated holds earn zero; a longer best hold pays only its
  additional fraction. No per-step occupancy bonus is added.
- Reset/rearm clears this event's hold and best history and disables payment
  until a new accepted trigger, confirmed flight, and touchdown. Partial
  physical resets clear only selected worlds. Contact flicker, rebounds, or
  rejected retriggers must not rearm payment.
- A completed event produces no further payment. Preserve already-earned
  control-step pulses until the runner reads them; do not erase them merely
  because completion occurs later in that control step.
- This is a discrete progress payment, not a reward rate. Accumulate physics
  increments without multiplying by physics dt again; a pure reward reader
  divides the control-step sum by control dt to compensate for the existing
  runner's single dt multiplication. Existing terminal masks still apply.
- Keep the existing one-shot landing-completion bonus and its qualification
  separate. This term does not itself grant successful landing/recovery or
  weaken forbidden-contact termination and other safety costs.

## Open settings and evidence requirements

Approved settings: $w_{\mathrm{settle}}=5$, existing command range 0.45–0.65 m,
unchanged launch-success criteria and existing reward weights. Add the term to
the registered aligned runner profile, leaving explicit legacy profiles and
saved legacy reward selections unchanged. A fresh training budget and launch
procedure still require separate approval after verification.

The hard predicate remains sparse: no progress is paid until all instantaneous
stability conditions hold together. Smooth component shaping is a separate
possible change, not part of this term. Settling reward after an underpowered
flight may also favor small hops; report launch achievement independently.

Required regression evidence: pre-trigger standing pays zero; touchdown must
follow confirmed flight; unqualified but real flight can earn shaping;
increasing/interrupted/repeated holds obey the bound; rebounds cannot farm it;
reset/rearm and masked resets isolate event histories; no payment after done
or unsafe contact; completion-step pulses survive until reward evaluation;
physics/control-frequency changes preserve the integrated payment.

For a separately approved experiment, record requested height (including
out-of-training-range evaluation commands), achieved eligible apex, launch
qualification, touchdown, instantaneous stability blockers, current and best
hold duration, generated and credited extra reward, landing/recovery outcome,
operator resets, and physical failures. Retain all trial denominators. Use
phase-resolved trajectories to distinguish repeated pre-launch wobble from
post-touchdown retries; insufficient launch velocity alone is not wobbling.
