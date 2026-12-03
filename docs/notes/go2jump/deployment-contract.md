# Go2 jump deployment contract

Status: Software interface implemented; simulation-only gain exception below.
Not cleared for training or hardware use.

Implementation: [`go2jump.py`](../../../go2_deploy/custom_implementation/go2jump.py).
Plan and verification: [deployment contract plan](../../plans/go2jump_deployment_contract_plan.md).
Historical policy/landing evidence: [jump plan](../../plans/jump_controller_plan.md).

## Scope and deployment gate

This custom implementation provides observation layout, software commands,
timer and oscillator through the existing CustomConfig interface. It changes no
global deployment controller, remote handler, exporter or bundle loader.
Neither registration as `go2jump` nor a passing dimension check certifies that a
policy is compatible or safe. Do not activate motor control on that basis.

**Existing jump policies are not trained for this target contract.** They used
50 Hz policy control, gains 80/2, no deployment EMA and simulation-driven
episode/event handling. Stage 2 now provides the aligned simulation profile;
a new trained and verified artifact is still required. No PPO training has been
run as part of the alignment. Reliable landing has not been established for the
old policies. The completed 30/2 nominal script failed on rear-calf contact before its
extension, including a sinking standing baseline; see the
[capability report](../../plans/supplements/go2jump_deployment_contract/REPORT.md).

The registered `go2jump` task selects `Go2JumpAlignedCfg` and
`Go2JumpAlignedRunnerCfg` with explicit `deploy_v1` controller version. The
named `Go2JumpCfg` / runner remain legacy regression profiles, not deployment
defaults. Missing controller-version fields in saved configs fail explicitly;
no old checkpoint is silently reinterpreted. The aligned actor's clock advances
through touchdown and event completion until operator rearm, which preserves
applied EMA history and oscillator phase. Simulation-only reward detectors do
not gate public software triggering. One software-triggered training event per
physical episode and multiple manual rearm cycles are separate test contracts.

Required target runtime:

### Caution — simulation and physical proportional gains may differ

For now, the user explicitly permits **simulation kp/kd 80/2** while physical
deployment configuration remains **30/2**. Only simulation proportional gains
were restored: 100 Hz control, 200 Hz simulation physics and 95 ms action EMA
remain unchanged. The deployment runtime guard still requires its configured
30/2 values; it does not automatically retune the physical robot.

Identical numerical gains do **not guarantee** identical closed-loop response
or time constants in simulation and on the robot. Inertia, friction, compliance,
actuator/low-level control behavior, sensing and command delays can differ.
This motivates allowing separate calibration; it does not establish that 80/2
is safe on hardware or dynamically equivalent to hardware 30/2. EMA's explicit
95 ms filter time constant is separate from the joint's closed-loop response.

This is a documented controller-dynamics mismatch, **not full dynamics parity**.
Observation layout, scaling, software timing and filter equations can still
match. Future checkpoint records must include actual simulation gains and the
separate intended hardware gains, and physical validation remains required.
The earlier failed scripted capability check used 30/2; its result is preserved
but is not a capability result for the restored 80/2 profile. No new training or
hardware operation is authorized by this exception.

| Setting | Value |
|---|---|
| Task | `go2jump` |
| Policy/control frequency | 100 Hz |
| Physical deployment PD gains | kp 30, kd 2; both runtime gain multipliers 1 |
| Current simulation PD gains | kp 80, kd 2 — explicit temporary exception |
| Residual-action smoothing | EMA enabled, time constant 0.095 s |
| Derived EMA factor | `-expm1(-0.01 / 0.095)` |
| Nominal joint posture | `[0, 0.75, -1.5]` radians per leg |
| Joint order | FL, FR, RL, RR; hip, thigh, calf within each leg |
| Actor/action dimensions | 47 / 12 |

DeployConfig currently supplies the target frequency/gains/EMA by default. Merely
adding attributes with those names to CustomConfig does not override them.
The custom implementation checks supplied configuration rather than changing
it. D-pad gain changes can invalidate the required effective gains. A guard
failure must be diagnosed; it is not permission to relax a requirement or
silently substitute settings.

`validate_runtime(controller)` is an explicit offline/pre-start audit interface
and is also used by the custom runtime hook. A call from a running hook is NOT
a pre-activation motor interlock: MainController creates clients/threads through
its existing construction path, and recurrent-thread exceptions are caught and
printed. This file does not repair exception handling, stale-state checks,
inference deadlines, process-death behavior or emergency-stop delivery. Hardware
use remains blocked pending independent review of those mechanisms.

The standard custom-buffer/observation hooks own the runtime state. For an
external software height request, `set_pending_goal(controller, height)` validates
the bounded finite value and changes only the pending height; it does not trigger
a jump or alter the active goal. Per-controller buffers are independent even
when an implementation instance is shared.

Runtime observation getters validate the contract as well as the update hook.
An empty observation vector causes the existing generic builder to dispatch no
getter, so that path cannot be guarded by a custom getter: explicitly call
`validate_runtime` during an offline/pre-start audit. No validation method here
is automatically inserted into the existing startup or exporter path.

## Actor observation layout

Concatenate in the order below. Scale means **divide the physical piece by the
listed scale**. Do not apply these scales a second time to already-scaled data.

| Indices | Name | Size | Source and physical meaning | Scale |
|---|---|---:|---|---|
| 0:3 | `base_ang_vel` | 3 | IMU gyro, body angular velocity, rad/s | 0.3 |
| 3:6 | `projected_gravity` | 3 | Body-frame direction of world `[0,0,-1]` from IMU quaternion | 1 |
| 6:7 | `time_since_trigger` | 1 | Software seconds; -1 waiting, otherwise monotonic elapsed | 1 |
| 7:8 | `goal_height` | 1 | Latched requested peak body-origin height above flat ground, m | 1 |
| 8:20 | `dof_pos_obs` | 12 | Canonical joint positions minus nominal stance, rad | `[1.0472,2.53075,0.94247]` ×4 |
| 20:32 | `dof_vel` | 12 | Canonical joint velocities, rad/s | `[2,2,4]` ×4 |
| 32:44 | `dof_pos_target` | 12 | Previous applied, EMA-smoothed residual target, rad | `[0.2,0.3,0.3]` ×4 |
| 44:46 | `phase_obs` | 2 | `[sin(phase), cos(phase)]` | 1 |
| 46:47 | `phase_frequency` | 1 | Oscillator cycles/s | 1 |

The actor has no body/COM linear velocity, measured body height, contacts,
readiness, touchdown, launch-complete or landing-hold input. Goal height is an
operator command, not a measured height. The generic pipeline converts Unitree
IMU WXYZ quaternion to XYZW before inverse rotation. The supplied IMU convention,
joint calibration and frames still need receive-only hardware validation; this
class is not a complete sensor plausibility/quaternion-normalization/freshness
validator.

The existing joint permutation between SDK FR/FL/RR/RL and canonical FL/FR/RL/RR
is `[3,4,5,0,1,2,9,10,11,6,7,8]`. Use existing generic assembly/action routing,
not a second permutation in the custom implementation.

## Actions and history

The actor produces 12 normalized residual values. Existing RLController applies
`[0.2,0.3,0.3]` repeated four times to obtain radians. MainController smooths
that residual with the configured EMA, adds the nominal posture and permutes
to SDK motor order. Its PD command uses configured gains times runtime gain
multipliers. The previous-action observation is the applied smoothed residual,
not the raw normalized network output.

There is no new action/position/torque clamp in this custom class. Simulation
torque limits and physical actuator behavior are not equivalent merely because
position targets and PD gains match. The existing deployment code must be
reviewed separately for motor-command safety.

Reset/rearm below resets only the jump software event interface. It does not
clear global EMA/action history, reinitialize motors, invoke sport mode or
guarantee a standing posture. Later training must match the agreed history
semantics; do not silently copy the old simulation episode reset.

## Operator commands and timer

The task-specific `BUTTON_BINDINGS` table and adjacent `HEIGHT_AXIS`,
`HEIGHT_DEAD_ZONE`, `HEIGHT_RATE` settings live only in
`custom_implementation/go2jump.py`. Remapping requires editing only those
declarations, not global RC/keyboard handlers or observation fields.

| Action | Input | Effect |
|---|---|---|
| Height adjustment | Left stick forward/back, raw `Ly` | Rate-limited pending height, bounded 0.45–0.65 m |
| Jump trigger | Start | If waiting and armed, latch pending height and start event clock |
| Reset/rearm | Select | Return elapsed input to -1 and permit next jump |

Positive `Ly` increases height and negative decreases it. This reuses the raw
joystick input, **not a velocity observation or scaled velocity command**:
`lin_vel_x`, `command_limits` and the generic `last_command` do not drive jump
height. No velocity-command fields are added to the 47-input actor. The existing
parser still computes its generic velocity commands; this class does not modify
that parser or any other mode's interpretation.

For normalized axis `y` in [-1,1], dead zone `d = 0.15`, and maximum rate
`r = 0.10 m/s`, the signed rate fraction is zero when `abs(y) <= d`, otherwise
`sign(y)*(abs(y)-d)/(1-d)`. Pending height changes by this fraction times `r`
times sampled update duration, capped at one configured control period (0.01 s).
First update contributes no duration. Mode entry/remapping does not catch up
unsampled motion: require centered stick and released buttons first, then reset
and a fresh trigger. Deflections must be finite and within [-1,1], not silently
clamped; unsupported axes and invalid rate/dead-zone settings fail explicitly.
At full deflection a normal 100 Hz tick changes height by at most 0.001 m.
Long callback gaps cannot produce a large one-tick goal change; missed updates
can instead make actual adjustment slower. This is not a stale-sensor watchdog.

Initial pending and latched height are 0.55 m. Height edits only affect the next
accepted trigger, including while a jump is active. Rejected active triggers
are discarded, not queued. Trigger acceptance means software acceptance only;
it does not check physical support or authorize a safe maneuver.

| State/event | Result |
|---|---|
| Initial waiting | Elapsed -1, unarmed; center stick, release buttons, reset/rearm, release, then trigger |
| Waiting + trigger press | Latch height, elapsed 0, enter active |
| Active control tick | Elapsed `monotonic_now - accepted_trigger_time` |
| Takeoff, touchdown, elapsed deadline | No automatic input/state transition |
| Active + trigger press | Reject; no change to clock/latched height |
| Reset/rearm press | Waiting, elapsed -1; pending and last latched goal preserved |
| Reset pressed or held | Suppress stick editing and trigger; rejected trigger is not queued |
| Stick adjustment and trigger together | Apply the current tick's pending edit before accepting trigger |
| Observed non-custom mode | Ignore task buttons and disarm button acceptance |
| First observed custom entry | Require centered stick and all mapped buttons released before fresh reset/trigger |

No hardware readiness or touchdown detector is required. The timer continues
through landing and does not automatically become -1. There is no fixed-duration
automatic rearm. Reset/rearm is an operator instruction, **not emergency stop,
proof that the robot has landed, or a safe substitute for global mode control**.

The temporary first-touchdown → actor-time -1 playback intervention is NOT
implemented here. Its historical results do not certify this different manual
reset interface. Future policy training must use the deployed timer semantics;
simulator contact/readiness detection may still serve rewards/evaluation.

### Input limitations

Only custom-control mode accepts task commands. Keep global A activation, X
emergency stop, F1 mode handling and D-pad gain controls unchanged. Duplicate,
unknown or known reserved button bindings are invalid. The repository audit
found Start/Select unused by the active global remote handler and launcher.
That does NOT establish clearance from Unitree firmware or other processes.

**Known launcher combinations:** when `go2_deploy.launcher` is running, holding
**L1 + R1 for one second starts deployment**, and holding **L2 + R2 for one
second stops deployment** (`go2_deploy/combos.py:6–17`,
`go2_deploy/launcher.py:126–137`). These run independently of this custom hook.
The new stick/Start/Select defaults do not use any of those four buttons, so
task controls alone cannot form either launcher combination. The custom hook
still cannot disable launcher commands if those buttons are separately pressed.
Process stop is not a certified motor-safe stop. Unknown firmware combinations
require separate pre-hardware review. Existing launcher and global handlers
remain unchanged. The initial L1/R1/R2/L2 task mapping is superseded.

Use current sampled button levels and local edge history, not repeated use of
the parser's packet-local `[current,previous]` edge. A held button must not repeat.
A complete press/release between control samples can be missed; it is not queued
or replayed later. Synchronize remote snapshots using the existing controller
lock rather than introducing a second RC parser or monkeypatching callbacks.

Existing hooks cannot guarantee observation of every mode transition: recovery
or emergency-stop intervals may have no custom-buffer updates, and a departure
and return can occur between calls. Release gating covers initial and observed
entries only. It is not a reliable global mode-transition safety interlock.
Do not claim complete button freshness across unobserved transitions. Reliable
pre-start/transition interlocks require separately approved global integration.

On initial or observed custom-mode entry, centered stick plus all-button release
enables input sampling but does not arm a jump: an explicit reset/rearm press
is required before the next fresh trigger. Observed mode exit disarms input permission, not
the event clock or latched goal. A held reset suppresses trigger edges; release
and press trigger again rather than expecting a queued request.

## Oscillator

Initialize phase zero at the first custom update and use a fixed 2 Hz frequency,
within the old 1–3 Hz training range. Advance by monotonic elapsed seconds using
`2*pi*frequency*delta_t`, modulo `2*pi`. Trigger and timer reset do not restart
the oscillator. No random hardware phase reset is introduced. Documented pauses
in hook execution must not be mistaken for sampled policy actions; future
training must adopt the intended oscillator/reset interface explicitly.

## Artifact and release checklist

Before any hardware-control approval:

1. Complete Stage 1 offline tests and review this contract. These do not publish
   LowCmd, connect to a robot or establish real-time/hardware safety.
2. Separately align simulation training to 100 Hz, gains 30/2, identical EMA and
   previous-action update ordering, operator-style timer/reset, and oscillator
   semantics. Verify capability and obs/action parity before a training budget.
3. Identify exact policy checkpoint name/SHA, saved configs, custom source
   revision/hash and all behavior-critical settings. Compare actual trained
   observation names/order/scales, posture/actions and runtime settings—not only
   width or TorchScript output shape.
4. Review bundle/export limitations. Current bundle fields do not certify
   control frequency, EMA, oscillator/reset, jump software lifecycle or exact
   checkpoint lineage. Loading/exporting successfully is not this checklist.
5. Perform receive-only live sensor/frame/joint/freshness validation, independent
   motor-command/deadline/process-death/emergency-stop review, and a separately
   approved controlled hardware plan. Current software checks do not replace it.

Existing deployment code is deliberately unchanged. Missing guarantees must be
reported, not hidden by modifying controller fields, silently falling back to
another policy, assuming sensor availability or presenting old checkpoints as
newly retrained artifacts.
