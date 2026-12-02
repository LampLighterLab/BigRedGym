# Extra 3 — best-attained launch progress (V24)

Approved 2026-12-01 before implementation/training. This supplements the
[jump controller plan](../../jump_controller_plan.md); actual execution,
verification, training settings/results and consequences belong to
[Exec V24](EXEC_CONTINUED_3.md). Earlier launch/readiness Extra sections and
execution history are retained, not rewritten.

## Objective and exact accounting

Repeated upward phases currently accumulate concave velocity credit without
requiring increasingly strong pushes. Test whether paying only new best
attainment removes this repeated-payment opportunity. Do not declare launch
finished at the first local velocity peak: a tiny pulse could escape the delay.

Use **C**, not the previously used S notation:

\[
v_{\mathrm{req},t}=\sqrt{2g\max(h_{\mathrm{des}}-h_t,\epsilon_h)},\quad
q_t=\operatorname{clip}(v_{z,t}/v_{\mathrm{req},t},0,1),\quad
C(q)=2q-q^2.
\]

Here h and v_z are live world-frame body-origin height/velocity, g=9.81,
epsilon_h=.001m. If remaining rise is nonpositive, no velocity credit is due.
The actor observation list remains unchanged (no privileged linear velocity).

Let L_t be the existing eligible launch mask: accepted active event, no
forbidden contact, outcome pending, and no selected valid-launch completion.
For this experiment launch-exit mode is simultaneous contact-and-velocity;
shaping and delay may therefore continue through unsupported samples. Define
the best history m initially0, advancing only on eligible positive-rise samples:

\[
m_t=\begin{cases}\max(m_{t-1},q_t),&L_t\land(h_{\mathrm{des}}>h_t),\\
m_{t-1},&\text{otherwise},\end{cases}\qquad
\Delta R_{v,t}=w_v[C(m_t)-C(m_{t-1})].
\]

This is a **discrete payment**, without physics-dt multiplication. Sum physics
increments into the control-step accumulator, divide the pure reader by control
dt, then allow the runner's single dt multiplier. Per-event unmasked generated
credit is bounded by w_v; terminal reward masks may reduce credited return.
Equal/decreasing/repeated pulses earn nothing until the historical best improves.
Only masked environment reset clears history; contact flicker, rejected triggers,
control steps or selection changes must not rearm it.

Delay remains the original continuous cost:
\(\Delta R_{t,t}=-w_t L_t\Delta t\).
Valid takeoff/selected launch completion, event deadline, safety penalties,
readiness and qualified landing/payment/recovery are **unchanged**. The last
threshold-crossing sample retains the existing eligibility ordering; no extra
launch achievement payment or event-state change is introduced here.

The integrated control retains \(\Delta R_{v,t}=w_v L_t C(q_t)\Delta t\).
Raw linear/quadratic/concave physics-integrated diagnostics remain available and
unchanged in both branches, independent of selected reward accounting.

## Approved experiment and risks

User approved **1000+1000 additional updates**, replacing the suggested300+300.
Two independent forks from checkpoint5000, seed17, original4096-world/16-step
geometry, same model and both optimizer states, preserved sigma/adaptive-LR
alignment. One integrated control, one best-progress treatment; concave form,
launch weight10, delay1.1, readiness1/5, contact-and-velocity exit and valid-launch
landing in both. Final6000 prespecified, no automatic plateau continuation.
No default promotion, further budget, commit or archive authorized.

Weight10 is an initial choice, **not scale-equivalent** to the old per-second
rate: treatment total velocity credit is at most10, while control accumulates
with duration. Removing farming also changes reward magnitude and temporal
distribution; this is not a pure amplitude-only causal intervention.
Using a body-origin ballistic ratio can also increase attainment through height
changes without proportional velocity improvement. Already-earned credit is not
retracted after a fall; retained safety costs/deadlines still apply. Best-history
shaping may remain sparse after the first pulse and need different calibration.

Verify analytic C/sign/bounds, no repeated-pulse farming, finite denominator,
masked resets/history persistence, selector immutability, control/physics-dt
invariance, pure readers, unchanged delay/integrated default/raw diagnostics,
saved-runtime restoration and exact resume state. Then full portable/colocated,
real Warp, style/build and CPU preparation gates before training.

Evaluate fixed6000 mean policies on CPU/Warp,16 nominal replicas per goal
.45/.55/.65, seed17; retain all failures/readiness denominators. Compare physical
upward maxima, common raw quadratic score, valid launch/apex/landing, and a200Hz
.55m replay of repeated dips/coordinated push. Stronger selected reward alone is
not success; suppression of repeated payments alone does not prove learnability.
One training seed and matched heights do not establish statistical superiority.
