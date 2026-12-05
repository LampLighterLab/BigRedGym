# Go2Osc policy and rewards

This file describes the current `go2osc` task on this branch. The actor is
trained with PPO2. It uses joint proprioception and body-frame IMU angular
velocity and gravity, with an eight-step history (0.16 s at 50 Hz). **Measured
ground reaction force and true base velocity are training targets, not actor
inputs.** The actor instead sees its requested 3D force on each foot. The
four targets come from one shared force ratio evaluated at each leg's phase.
Retrain before using the shared-command MPC; previous 402-input checkpoints
have the same tensor shapes but learned a different force-command distribution.

## Model

The actor has **402 inputs**. Two estimator heads, each with ELU hidden layers
of 128 and 64 units, predict body-frame forward/lateral velocity (2 values,
m/s) and vertical force on each foot (4 values, fractions of body weight).
The GRF head uses softplus to keep its outputs nonnegative. The policy head
receives the 402 inputs plus these six estimates and has ELU hidden layers
`256 → 256 → 128`, followed by 12 actions. The actor has no running-mean
normalization. PPO training starts with Gaussian action standard deviation
1.0; playback uses the mean action.

The critic has **78 inputs** and ELU hidden layers `128 → 64`, followed by
one value output. It receives true base height, true body-frame linear
velocity, measured GRF and target GRF as privileged training inputs. Its
running-mean normalization is enabled. Its running moments count every
environment sample in each rollout and use float64 accumulation; normalized
critic inputs are clipped to ±10 before the value network. Supervised
estimator losses use the
simulator's true body-frame planar velocity and measured vertical foot forces,
with smooth L1 loss to limit the effect of brief simulation outliers. The
coefficients are **1.0** for velocity loss and **4.0** for GRF loss. Velocity
targets are capped at ±5 m/s and normalized vertical force targets at 3 body
weights per foot.
Training logs record `algorithm/mean_velocity_loss` and
`algorithm/mean_grf_loss`.

### Actor observation order

| Piece | Length | Meaning and scaling |
| --- | ---: | --- |
| `base_ang_vel` | 3 | Body-frame IMU angular velocity, divided by 0.3. |
| `projected_gravity` | 3 | Gravity direction in the body frame, from IMU orientation. |
| `dof_pos_obs` | 12 | Joint angles minus default angles, divided by `[1.0472, 2.53075, 0.94247]` per leg. |
| `dof_vel` | 12 | Joint velocities, divided by `[2, 2, 4]` per leg. |
| `dof_pos_target` | 12 | Previous joint position offset targets, divided by `[0.2, 0.3, 0.3]` per leg. |
| `target_force_vector` | 12 | Requested `(forward, lateral, vertical)` force for FL, FR, RL, RR, in fractions of body weight. One shared 3D ratio multiplies each leg's phase-dependent stance envelope, so the four instantaneous forces can differ. Horizontal axes follow the robot's heading; vertical is world-up. Zero for a leg in swing. |
| `phase_obs` | 8 | Sine of four leg phases, then cosine of four leg phases. |
| `phase_frequency` | 4 | Instantaneous leg oscillator rates in Hz, computed from estimated GRF. |
| `proprio_history` | 336 | Eight most recent 42-value frames: scaled IMU angular velocity (3), gravity (3), joint position offsets (12), joint velocities (12), and previous joint target offsets (12), newest first. |

The actor outputs **12 joint position offset targets** in FL, FR, RL, RR
order, hip/thigh/calf within each leg. Outputs are multiplied by
`[0.2, 0.3, 0.3]` per leg before PD control adds the default angles
`[0, 0.66, −1.36]` rad. Nominal gains are **kp=20, kd=0.5**. Control is 50 Hz;
physics is 200 Hz.

The deployment bundle also exports the two estimated velocity values and
four estimated foot forces alongside the 12 actions. The controller keeps the
velocity estimate available and feeds the previous force estimate into the
next oscillator update. Existing checkpoints still load, but retraining is
needed for the shared force command used by the updated MPC.

At reset, the reference phase is uniform over a cycle and relative leg phases
are sampled independently, rejecting schedules that leave all four legs in
swing at any of 64 sampled points in a cycle. The training controller uses
these relative offsets as its initial targets and applies the same support
check when resampling phase targets. This checks the commanded schedule;
transient actual phases can still deviate during entrainment.
The latest *estimated* foot force is held for the next control interval.
Without gait control, the natural rate is
`2 − clamp(estimated_grf, 0, 1) × cos(phase)` Hz. During the new training run,
the controller adds a sampled common frequency shift, bounded per-leg rate
offsets, and a bounded phase correction toward the sampled offsets. Final rates
are clipped to **1–3 Hz**. True simulator GRF is used only for the reward,
critic input, and estimator supervision.
The nominal stance envelope is `(π/4) × max(0, −sin(phase))` body weights
per foot. During training, one shared `(forward, lateral, vertical)` ratio is
sampled per environment: forward and lateral are each within **±0.18** and
their combined magnitude is capped at **0.25**; vertical is **0.9–1.1**.
The same ratio multiplies all four leg envelopes, so legs with different
phases still have different instantaneous requested forces. Negative forward
ratios request backward horizontal GRF. At episode reset the shared ratio is
sampled across the stated bounds; during the episode, one component changes
by **−0.05, 0, or +0.05 every 0.2 s**, with clipping to those bounds.
These changes do not jump the current phases. The actor
sees the resulting 12 instantaneous force targets. During free-gait MPC
playback and deployment, the planner changes this shared 3D ratio within
the same bounds and independently changes the four oscillator rates, which
move the leg phases continuously. At MPC playback and deployment reset the
ratio is `(0, 0, 1)`; training starts with a randomized ratio.
With MPC disabled, the ratio remains nominal. Fixed-gait playback continues
to use its separate phase-rate controller and nominal force ratio.

There is no fixed gait mix in training. FL is the phase reference; FR, RL, and
RR each get a new relative phase target sampled uniformly over **0–360°** every
**3–6 s**. Each environment samples a common frequency in **1.5–2.5 Hz** and
per-leg rate biases in **±0.15 Hz**, resampled every **1–2.5 s**. Transitions
change desired rates without jumping the current phases. The phase correction
is capped at **±0.5 Hz**. Independently sampled −0.1, 0, or +0.1 Hz changes
are applied per leg every **0.2 s**, with the accumulated perturbation capped
at **±0.3 Hz**. Final rates remain clipped to **1–3 Hz**. The actor observes
the resulting phases and instantaneous rates, not a gait-name command. The
actor receives no velocity command; MPC velocity targets remain outside the
network and are used to choose per-leg phase-rate and shared-force changes. Training sets the
environment's unused velocity-command buffer to zero.

During training, the eight-frame history gets independent Gaussian noise of
0.02 rad/s (gyro), 0.01 (gravity components), 0.005 rad (joint angles), and
0.05 rad/s (joint velocities). A history frame is repeated with 3% probability
to represent a late sensor update. The current actor observation also gets
Gaussian noise at those scales. Training randomizes friction over 0.4–1.2,
link mass and inertia over 0.85–1.15 times nominal, and PD gains over
0.9–1.1 times nominal. A small push is applied every 3 seconds. Training
continues to use estimated force for oscillator feedback. The simulator still
uses a plane; contact variation comes from friction, pushes, and the phase
schedule above.

## Rewards

Every listed weight is multiplied by the **0.02 s** control period. Ordinary
terms are omitted on a termination step; the terminal term applies then.
Zero-weight inherited terms are removed before training.
The logger divides accumulated reward by episode duration, so
`rewards/total_rewards` is an average **reward rate**, not a sum over the
episode. Under these weights its positive ceiling is **7.5 per second**;
penalties can make it much lower or negative.

| Term | Weight | Measurement |
| --- | ---: | --- |
| `force_vertical_tracking` | 12.0 | Negative mean squared vertical-force error averaged across four feet, in body-weight fractions. Measured force is capped at 3 body weights per foot. The target is zero during swing and uses the shared randomized 0.9–1.1 stance multiplier. |
| `force_forward_tracking` | 24.0 | Negative mean smooth L1 loss of **3 × forward-force error**, averaged across four feet. The smooth L1 transition is at 0.5 scaled units (0.167 body weights of raw error). Measured force is capped at ±3 body weights. The forward axis follows the robot's heading. |
| `force_lateral_tracking` | 24.0 | Same scaled smooth L1 loss for lateral force. The lateral axis follows the robot's heading. |
| `rear_swing_clearance` | 0.5 | Negative squared shortfall of rear-foot clearance below 0.020 m during mid-swing (`sin(phase) > 0.5`), averaged over RL and RR. Approximate foot radius is 0.022 m. |
| `collision` | 2.0 | Negative count of thigh/calf contacts above 0.1 N; foot contacts are excluded. |
| `min_base_height` | 1.5 | Exponential reward for reaching **0.35 m** base height, saturating at or above that height. Below target, shortfall is divided by 0.30 m. |
| `orientation` | 3.0 | `2 × exp(−error/0.25)` with `error = 0.5 × sum((projected_gravity − upright_gravity)²)`. Maximum weighted rate is 6 when upright. |
| `torques` | 0.000005 | Negative mean squared commanded joint torque. |
| `action_rate` | 0.1 | Negative squared one-step and normalized two-step changes in joint targets. |
| `action_rate2` | 0.01 | Negative squared second difference of the last three joint targets. |
| `termination` | 10.0 | Direct reward **−0.2** when terminated (`−10 × 0.02`), plus loss of future positive rewards. |

Inherited `tracking_lin_vel`, `tracking_ang_vel`, `ang_vel_xy`, `lin_vel_z`,
`dof_vel`, `stand_still`, `dof_pos_limits`, `feet_contact_forces`, and
`dof_near_home` are disabled (weight 0). The velocity estimator remains
supervised by simulator ground truth so MPC can still use it; its loss is
separate from the reward.

Episodes last at most **16 seconds** (800 control steps). The runner default
is **2,000 training iterations**, although a notebook's `MAX_ITERATIONS`
argument overrides it. Episodes terminate on
base contact above **1 N** or if the body tilts more than **60°** from upright.
There is no low-base-height termination rule.

## Practical limitation

Velocity and foot force cannot be determined exactly from a single IMU and
joint reading. The short history improves observability but does not guarantee
an accurate estimate, especially for slipping or aerial contact. Evaluate
estimator MSE and walking stability across randomized friction, mass, and
PD gains before relying on this policy on a robot. Deployment must use the
same 402-input observation layout and estimated-force feedback.

After training, run `scripts/evaluate_go2osc_estimator.py --load_run RUN_NAME
--checkpoint ITERATION` to report velocity RMSE, per-foot force RMSE,
contact precision and recall, and episode terminations. It evaluates both
estimated-force and simulator-force oscillator feedback under the same seed.
The measured-force mode is a simulator-only diagnostic; the robot cannot use
ground-truth simulator force.

The horizontal tracking losses use a 3× error gain and smooth L1 with
`beta=0.5`: below **0.167 body weights** of raw error, each loss is
`9 × error²`; above that threshold it grows linearly as
`3 × |error| − 0.25`. This makes ordinary horizontal tracking errors nine
times more costly than before without squaring large contact impulses.
For the 8-second, 0.5 m/s MPC trace of the 500-iteration Dec05 checkpoint,
the measured forward-force error would incur about **0.95 reward units/s**
under this loss versus **0.11 units/s** under the old squared loss. These
figures are a retrospective calculation; that checkpoint was not trained
with the new reward. The vertical reward is unchanged, and the previous 3D
term that also counted vertical error remains disabled.
The shared randomized horizontal
component can produce net acceleration; the sinusoidal vertical profile does not
guarantee that its sum equals body weight at every instant. Check force-vector
error, slip, velocity tracking, and termination against a vertical-only
ablation. Set both horizontal weights to zero for that ablation. Existing
402-input checkpoints remain loadable, but retraining is required to evaluate
the new horizontal reward. A larger reward does not make every requested
horizontal force physically feasible or fix the MPC's approximate response
model.

## Optional gait-rate wrapper for simulation playback

`scripts/play.py --gait trot --gait_frequency 2.0` enables a playback-only
controller around the existing actor. It uses a shared phase clock and
gait-specific offsets (FL, FR, RL, RR): trot `[0, π, π, 0]`, walk
`[0, π, 3π/2, π/2]`, pace `[0, π, 0, π]`, bound `[0, 0, π, π]`, and pronk
`[0, 0, 0, 0]`. Each leg's phase rate is its original force-feedback rate
plus a bounded correction toward the desired phase. Target frequency is
limited to 1.5–2.5 Hz, correction to ±0.5 Hz, and final rate to 1–3 Hz.
The policy still chooses all 12 joint actions. In the MuJoCo viewer, keys
`1`–`5` select the gaits above and `[`/`]` lower/raise target frequency by
0.1 Hz. Gait changes entrain gradually; phases are never overwritten.
This fixed-gait wrapper does not use a velocity objective. The new training
controller uses the same bounded phase-rate idea, with independent random
phase targets and rate changes. The wrapper is not part of the robot deployment controller; hardware
gait commands would need a matching deployment implementation. Checkpoints
from before this training update, including `Dec02_03-59-30_`, were trained
without the gait schedule and should not be expected to follow its targets.

## Phase-rate and force-target MPC simulation prototype

`scripts/play_go2osc_mpc.py --load_run RUN_NAME --checkpoint ITERATION
--target-speed 0.5` uses the actor's own planar velocity estimator and the IMU
yaw rate. The MPC velocity target stays outside the policy; the planner
chooses leg phase rates and one shared 3D force ratio. The actor sees that
ratio after each leg's phase-dependent envelope is applied. By
default, `--gait free` starts from independent leg phases and chooses each
leg's phase rate every 0.2 s; no desired gait offsets are imposed. The
planner scores predicted forward/lateral speed, yaw rate, and total
phase-dependent foot support. Optional `--gait trot`
(or walk, pace, bound) instead uses a shared frequency and fixed gait offsets
as a comparison; these fixed-gait modes retain the older phase-rate-only
planner. Both modes limit requested frequency to 1.5–2.5 Hz. The
underlying oscillator still uses estimated-force feedback; the MPC does not
change joint actions directly. Use `--no-mpc` with
the same seed for a fixed-rate comparison. The speed response model was
estimated from a small set of trot simulations for the `mixed_gait_forward_500_b60bed9`
checkpoint, and free-phase speed tracking remains mixed across seeds; it needs
more validation before relying on it for other checkpoints or on hardware.
After a 1 s warmup, the free-phase planner compares 11 rate candidates and
seven force-command candidates every 0.2 s, jointly scoring **77** choices.
Rate candidates hold, change all legs ±0.1 Hz, or change one leg ±0.1 Hz.
Force candidates hold or change one of shared forward, shared lateral, and
shared vertical ratios by ±0.05. Forward and lateral commands are each
limited to **±0.18**, their combined magnitude to **0.25**, and vertical to
**0.9–1.1**, matching training. The planner predicts eight 0.05 s
steps (0.4 s total) and minimizes weighted squared forward (1), lateral (3),
and yaw (0.5) velocity errors, plus support error (0.08), rate change
(0.002), and small force effort/change costs (0.01 each). The fixed-gait
comparison only optimizes forward speed.
Forward response uses a locally measured 0.48 m/s per Hz gain. Lateral
response is a frozen leg-force geometry approximation, and yaw response is a
rough left/right support proxy. Force-command predictions use requested
horizontal and vertical forces at each foot, plus a foot-position yaw-moment
proxy. Because all legs use the same force ratio, yaw authority comes mainly
from different leg phases and contact timing. The current policy has no
velocity command or velocity-tracking reward;
MPC is responsible for velocity tracking. The planner never sees true
simulator velocity. Its simplified force response still needs validation.

The deployment adapter in
`go2_deploy/custom_implementation/go2osc_custom.py` implements this free-gait
planner in the single custom implementation used by this branch. Each 50 Hz
control step receives the actor's previous planar velocity estimate and
previous four estimated foot forces. It combines the velocity estimate with
IMU yaw rate to score candidate phase-rate and shared-force changes, while the
foot-force estimate feeds the oscillator. The policy receives joint and IMU
observations, phase, rate, history, and MPC-requested per-foot 3D force targets in the same
402-value order as training. It does not receive measured ground force
or true velocity. The deployed planner inherits the simulation response model
above; its gains have not been fitted to V3 or measured on the robot.

The playback viewer accepts `I/K` to change forward target by ±0.05 m/s,
`J/L` for lateral target by ±0.05 m/s, `N/M` for yaw target by ±0.1 rad/s,
and `0` to reset targets to `(0.5, 0, 0)`. Initial values can be set with
`--target-speed`, `--target-lateral`, and `--target-yaw`. Limits come from the
loaded task config (currently forward −1–1 m/s, lateral ±0.3 m/s, yaw
±0.6 rad/s). The former `--policy-command-speed` option remains obsolete.
The visual simulation continues through falls and episode timeouts until
Ctrl-C or the viewer is closed; `--seconds` limits headless runs only.
After playback or
Ctrl-C the script saves a PNG under `logs/go2osc/mpc_plots/` with the
integrated target path, actual path, estimated odometry, target/actual/estimated
velocities, requested leg rates, and requested horizontal foot forces. The target path visualizes the requested
velocity sequence; position itself is not an MPC objective. All PNGs are saved
without opening plot windows by default, so a graphical display is not needed
for plotting. Use `--plot-dir` to choose another output directory or
`--show-plot` to open plot windows after saving when a display is available.
For every gait, playback also saves `*_gait.png` and `*_gait_contact.png`.
It also saves `*_force_vectors.png`, with requested and measured forward,
lateral, and vertical foot force for each leg, plus per-axis RMSE. All force
vectors are in a heading-aligned frame and normalized by body weight, matching
the force reward. The same RMSE values are printed and added to `--summary-json`.
The former plots each leg's desired vertical foot-force profile against measured
simulator foot force, with RMSE in body weights. For selected fixed gaits it
also plots target versus actual oscillator phase and phase RMSE. Free gait has
no prescribed phase reference, so its force target comes from each leg's actual
oscillator phase and no phase-error plot is shown. The contact-timing chart
shows phase-implied desired and measured contact bars for each foot, with the
percentage of time their contact states agreed. These are simulator diagnostics;
the actor still receives estimated rather than measured foot forces.
Wide light-blue bars show desired contact; narrow orange bars show measured
contact. Contact means vertical force exceeded 0.05 body weights.

For a repeatable MPC comparison after training, run
`uv run --frozen scripts/evaluate_go2osc_mpc.py --load_run RUN_NAME --checkpoint ITERATION --seeds 1 2 3`.
It runs each seed and four constant forward/lateral/yaw target combinations
with MPC enabled and disabled, saves per-run JSON, `summary.json`, and
`comparison.png` under `logs/go2osc/mpc_comparison/`. Compare termination
time alongside velocity RMSE; early termination can make an unstable rollout
appear more accurate. The MPC response model still reflects the older
checkpoint and should be refitted from rollouts of a newly trained policy.

For plots, pass `--conditions nominal low_friction pushes high_noise randomized
--feedback estimated --plot_dir OUTPUT_DIR`. The script saves per-condition
velocity and four-foot force traces for environment 0, a condition summary
chart, and `summary.json` with metrics across all environments. Use several
seeds and enough steps to include pushes and complete episodes before drawing
conclusions; these are simulation results, not a real-robot accuracy measure.

Update this file whenever rewards, observations, estimators, or termination
rules change.
