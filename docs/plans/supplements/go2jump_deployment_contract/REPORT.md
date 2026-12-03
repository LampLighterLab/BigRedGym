# Aligned-controller scripted capability check — 2026-12-02

Part of [Stage 2 execution](../../go2jump_deployment_contract_plan.md).
This is a nominal simulation diagnostic, not PPO training or hardware clearance.

**Historical controller:** this report records the completed **30/2** check.
The user subsequently restored simulation gains to **80/2**, retaining 100 Hz
control and 95 ms EMA while permitting different physical gains. The current
helper now validates that 80/2 simulation profile; running its commands below
is a new experiment, not an exact reproduction of these 30/2 results. Original
settings, source hashes and raw traces remain in the referenced evidence paths.
No 80/2 capability rerun or training is reported here. See the caution in the
[deployment contract](../../../notes/go2jump/deployment-contract.md).

## Result

**Capability prerequisite not met:** all 14 CPU trials and all six frozen Warp
validation trials terminated on rear-calf ground contact before the requested
extension. Even the zero-residual standing baseline sank into forbidden contact.
No flight, qualified launch or recovery was observed. All 20 traces were finite;
all recorded joint-time torque-clipping fractions were zero.

Do not conclude that every possible command under this controller cannot jump.
The experiment establishes failure of the declared nominal stance/symmetric
schedule, and does not reach its takeoff-extension phase. A learned compensating
stance or different schedule was not tested. No gains, filters, forbidden-contact
thresholds, pose, timing or preparation were retuned after these results.

## Fixed protocol

- `Go2JumpAlignedCfg` / runner profile, explicit `deploy_v1` contract.
- 100 Hz commands, 200 Hz physics, kp/kd **30/2**, action EMA time constant
  **0.095 s**, anisotropic raw-action scaling `[0.2,0.3,0.3] × 4`.
- Nominal hip/thigh/calf posture `[0,0.75,-1.50] × 4`; zero initial raw/applied
  residual history. All domain randomization and pushes disabled and recorded.
- Each trial independently creates one world, uses seed 17, performs 0.5 s of
  zero-command preparation, explicitly rearms and triggers the 0.55 m goal,
  regardless of the simulation-only physical-readiness flag.
- Standing baseline plus crouches thigh/calf 0.90/−1.80, 1.05/−2.10,
  1.20/−2.40 rad, each with 80/160 ms extension: seven CPU conditions,
  two nominal repeats each. These repeats share seed/pose, not independent
  reliability samples.
- Crouch ramp 0.40 s, hold 0.20 s, extension to **0.50/−1.00 rad** over the
  declared duration, extended hold 0.08 s, nominal return 0.20 s. Each sampled
  target stays in the central 90% of the actual URDF joint range; violations
  fail rather than being silently clamped. No extra raw-action clipping.
- Scale → EMA once per policy tick → normal PD/effort clipping. No learned
  policy, filter precharge, gain boost, injected velocity, direct torque or
  physical reset after the trigger. First-done truncation is per single world,
  including the terminating physics sample; no later substeps are advanced.
- CPU selection ranked mean post-trigger peak height, retaining failed pairs
  and deterministic grid-order ties. Selected shallow 80/160 ms schedules plus
  standing were frozen for Warp, two repeats each; no GPU resweep.

## Observed failures

Times below are after trigger; add the fixed 0.5 s preparation to obtain elapsed
time after the observable reset. Each CPU row describes both identical nominal
repeats, and both durations where indicated. Extension would begin at 0.60 s.

| CPU command | First done (s) | Final base height (m) | Rear-calf forces at first done |
|---|---:|---:|---:|
| Standing / zero residual | 0.415 | 0.2467 | about 115 N each |
| Crouch 0.90/−1.80, 80 or 160 ms extension | 0.335 | 0.2323 | about 173 N each |
| Crouch 1.05/−2.10, 80 or 160 ms extension | 0.290 | 0.2246 | about 142 N each |
| Crouch 1.20/−2.40, 80 or 160 ms extension | 0.265 | 0.2188 | about 222 N each |

Warp matched the selected standing/shallow-crouch first-done times, with only
small numerical force differences. Root height was already about 0.280 m at
the end of preparation and continued sinking. All trial maximum post-trigger
vertical velocities were negative. Consequently the two shallow extension
durations produced identical traces through their identical pre-extension
prefix; their ranking is not evidence that either extension is better.

The existing forbidden non-foot-contact threshold remains 5 N. Observed contacts
were `RL_calf` and `RR_calf`, not inferred only from a generic task outcome.
The helper also records applied/desired joints, raw commands, EMA residuals,
requested/applied PD torque, contact forces, root trajectory and event flags at
200 Hz. The trajectories end before a release velocity or airborne apex exists;
there is no ballistic height comparison to report for these trials.

## Reproduction and evidence

From `BigRedGym/`, with fresh output directories:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/go2jump_deployment_contract/scripted_capability.py \
  --device cpu \
  --output-root /tmp/opencode/go2jump-stage2-20261202/capability-cpu-a

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
  docs/plans/supplements/go2jump_deployment_contract/scripted_capability.py \
  --device cuda:0 \
  --selection-json /tmp/opencode/go2jump-stage2-20261202/capability-cpu-a/selection.json \
  --output-root /tmp/opencode/go2jump-stage2-20261202/capability-warp-a
```

Existing output directories are deliberately not overwritten. The evidence root
contains `capability-{cpu,warp}-a.log`, both complete trial directories with
metadata/source hashes, settings, per-trial JSON/NPZ, frozen `selection.json`,
and generated `capability-comparison.json`. Raw recordings remain temporary and
are not committed. Static helper tests establish schedule/scaling/selection
contracts, not capability by themselves.

The earlier 80/2 unsmoothed scripted jump used a different controller and is not
a matched one-variable control here. Offline observation/action parity and
finite simulator execution do not establish robust landing, PPO learnability,
bounded-actor behavior, actuator-equivalent hardware dynamics or emergency-stop
safety. Further posture/controller investigation requires user direction;
this result does not authorize training or an adaptive sweep.
