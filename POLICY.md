# Go2Osc policy and rewards

## V3-inspired velocity and load tracking

The **`go2hipload`** task restores direct velocity commands and rewards and
tracks the body-frame upward reaction from each hip into the torso.
**`go2footload`** instead tracks the foot contact force along torso +Z and
adds stronger smoothness penalties and a wider peak-load curriculum. Both observe proprioception
and history, commanded forward/lateral speed and yaw rate, four oscillator
phases and rates, and four peak loads. Both use 397 observations and a
73-input critic. The foot-load actor adds two estimated planar velocities
and four estimated torso-frame foot loads to its joint policy input, for
403 values at the first policy layer. The estimator heads learn from
simulator body-frame velocity and measured foot loads with smooth L1
loss weights 1 and 4. The torso-frame load estimates can be signed.
The critic receives measured and requested loads, and the force reward
uses measured loads. The hip-load actor uses the original 397 inputs
directly. The new foot-load network requires a fresh training run.

Each leg uses a half-sine load pulse over the last 75% of its cycle and
a zero target over the first 25% (swing). Peaks are independently sampled
at reset and every 2 s. The hip task samples from 0.42–0.58 times total
robot weight. The foot task starts at the same range and widens it linearly
to 0.25–0.75 between iterations 300 and 1200. With the longer stance the
default peak is 0.50 body weights, giving a cycle-average total target of
about 0.95 body weights across four legs. This is the average of the target
waveform. Actual hip reactions depend on leg weight, motion, and contact. The load is projected onto torso +Z, which follows roll and pitch.
A positive hip value means the leg pushes up on the torso. Hip reactions
include leg gravity and inertia even during swing, so the load loss allows
an absolute 0.08 body-weight error in swing. It tracks signed load error
outside that tolerance. The same tolerance is used for the foot baseline.
The per-leg loss has weight 16 for feet and 4 for hips. No fixed horizontal force or impulse reward
is used. Planar and yaw velocity rewards have weights 3 and 2. Orientation
and height weights are 3 and 1.5, with the 60° tilt termination retained.

Training starts with a walk offset pattern of 0°, 180°, 270°, 90° in
FL/FR/RL/RR order. This schedules one foot in swing at a time, with three
in stance away from phase boundaries. Between iterations 300 and 1200,
the probability of adding up to ±15° of independent offset jitter at
episode reset increases to 50%. This preserves at least two scheduled
stance legs. The load waveform does not guarantee actual contact.

The common cadence target is sampled independently of velocity from
0.8–1.6 Hz at reset and every 4 s. Within an episode, the common cadence
slews toward its target at up to 0.5 Hz/s. Per-leg phase correction is capped
at ±0.5 Hz, with actual rates bounded to 0.5–2.1 Hz. Cadence and phase-offset
changes do not jump the phases during playback.

Velocity commands are sampled at reset and every 3 s. They start at half
range (±0.5 m/s forward/backward, ±0.15 m/s lateral, ±0.30 rad/s yaw) and
expand to full range (±1, ±0.30, ±0.60) over the same 300–1200 iteration
curriculum. Ten percent are zero commands. Negative forward commands are
available from the start. Playback can set cadence, velocity, phase offsets,
and peak loads separately. The `go2osc` task below retains its signed
phase interface.

The foot task raises the joint-target change penalty (`action_rate`) from
0.10 to 0.35 and the second-difference penalty (`action_rate2`) from 0.01 to
1.0. This penalizes abrupt changes in target direction at 50 Hz. Velocity
and load tracking objectives stay active, and the actor still commands joint
targets directly.

Train on foot forces with the wider load range, estimators and smoothness rewards:

```bash
.venv/bin/python scripts/train.py --task go2footload --headless --num_envs 64 --run_name footload_estimator
```

For the hip-load task, use:

```bash
.venv/bin/python scripts/train.py --task go2hipload --headless --num_envs 64 --run_name v3_hip_load
```

Play a newly trained checkpoint with the optional load trace. Offsets and
peaks are ordered FL, FR, RL, RR. Velocity units are m/s, m/s, and rad/s.

```bash
.venv/bin/python scripts/play.py --task go2hipload --load_run RUN_NAME --checkpoint 2000 --num_envs 1 \
  --velocity 0.5 0 0 --cadence-hz 1.2 --phase-offsets 0 180 270 90 --peak-loads 0.48 0.52 0.52 0.48 \
  --load-trace logs/go2hipload/playback.jsonl
```

In the MuJoCo viewer, use **I/K** for forward/back, **J/L** for strafe,
**N/M** for yaw, **0** to zero velocity, and **R** to reset the simulation.
Use **[ / ]** to change cadence by 0.1 Hz. Select FL/FR/RL/RR with **1–4**
or all legs with **5**, then use **- / =** for peak load in 0.02 body-weight
increments or **, / .** for phase offset in 5° increments. **G** restores
the walk offsets. Cadence and phase offsets slew during playback.

Add `--headless --steps 400` for an eight-second diagnostic. The trace records
target, hip and foot loads in the torso frame, velocity commands and measurements,
cadence and phase rates, and episode termination markers. Retrain checkpoints
for the new walk waveform and cadence ranges.


## Current interface: signed phase rates, fixed horizontal peak, shared vertical peak

The actor no longer receives or tracks a requested 3D ground-reaction-force
vector. All four feet use the same vertical-force waveform and shared peak
amplitude, with independently evolving phases:

`Fz_target[i] = peak_force_command * max(0, -sin(phase[i]))`

`Fx_target[i] = 0.05 * sign(signed_rate_hz[i]) * max(0, -sin(phase[i]))`

The horizontal peak is fixed at **0.05 body weights per foot**, independent
of the vertical peak and rate magnitude. Neither MPC, runtime commands, nor
training randomization can change it. The constant and waveform are shared
by training and deployment in `go2_deploy/custom_implementation/force_profile.py`.
Zero phase rate requests zero horizontal force. This is an initial training
choice, not a validated walking-force requirement.

For each foot, `phase += 2π * signed_rate_hz * dt`, wrapped to `[0, 2π)`.
Positive rates advance the oscillator; negative rates run it backward; zero
holds its phase. Reversing a rate does not jump the phase. Training and free
MPC use rates in **−2.5 to +2.5 Hz** directly, without GRF feedback modifying
the commanded rate. The shared peak is **0.9–1.1 × π/4 body weights**
(about 0.707–0.864), nominally π/4. It is the actual peak force on *each*
foot, not a multiplier or a total support-force command.

**Retraining is required for the fixed horizontal-force objective.** The
actor remains **391 inputs** and the critic **67 inputs**: the horizontal
peak is fixed, so phase and signed rate fully determine its target without
another observation. Earlier 391-input sign-only checkpoints can load but
have not learned this objective. Existing 402-input checkpoints are incompatible.
The local checkpoint inventory below is preserved as historical information;
its old commands require matching historical source.

## Observations and model

Actor observation order:

| Piece | Length | Meaning |
| --- | ---: | --- |
| `base_ang_vel` | 3 | Body-frame IMU gyro divided by 0.3. |
| `projected_gravity` | 3 | Body-frame gravity direction. |
| `dof_pos_obs` | 12 | Joint offsets divided by `[1.0472, 2.53075, 0.94247]` per leg. |
| `dof_vel` | 12 | Joint velocity divided by `[2, 2, 4]` per leg. |
| `dof_pos_target` | 12 | Previous target offsets divided by `[0.2, 0.3, 0.3]` per leg. |
| `peak_force_command` | 1 | Shared peak vertical foot force in body weights. |
| `phase_obs` | 8 | Four phase sines, then four cosines, FL/FR/RL/RR. |
| `phase_frequency` | 4 | Signed phase rates in Hz; sign determines desired forward GRF direction. |
| `proprio_history` | 336 | Eight 42-value proprioceptive frames, newest first. |

The actor receives neither measured GRF nor true base velocity, and no
velocity command. Two estimator heads (`128 → 64`, ELU) predict planar
velocity and four nonnegative vertical foot forces. The policy head takes
the observation plus these six estimates (`256 → 256 → 128`, ELU) and
outputs 12 joint offsets. Actor normalization is disabled. The critic
(`128 → 64`) uses privileged state and normalized observations, including
measured and target vertical force. PPO2 estimator loss coefficients remain
1 for velocity and 4 for GRF, using smooth L1 supervision with capped targets.
Estimated velocity drives MPC; the force estimates remain auxiliary policy
features, but no longer alter phase integration.

Actions are FL/FR/RL/RR hip/thigh/calf offsets, scaled by
`[0.2, 0.3, 0.3]`, added to `[0, 0.66, −1.36]` rad per leg.
Nominal PD gains are kp=20, kd=0.5. Control is 50 Hz and physics is 200 Hz.

## Rewards

Weights are multiplied by the 0.02 s control interval. Forward force is
measured in heading-aligned axes and normalized by body weight. The forward
reward tracks the specific signed waveform above:

`-mean(smooth_l1((measured_forward_force - Fx_target) / 0.05, beta=1))`

This loss penalizes undershoot, overshoot, wrong sign, and nonzero forward
force when the target is zero (swing or stopped phase). It is zero at exact
tracking. At a stance peak, zero measured force incurs an unweighted loss
of 0.5; equal-magnitude wrong-sign force incurs 1.5. Large errors grow
linearly rather than quadratically. Measured horizontal components remain
clipped to ±3 body weights before rotation into heading axes. Vertical
force tracking is unchanged.

| Term | Weight | Measurement |
| --- | ---: | --- |
| `force_vertical_tracking` | 12 | Negative mean squared vertical-force error. |
| `force_forward_tracking` | 2 | Negative normalized smooth L1 force error above. |
| `forward_impulse_tracking` | 0.5 | Negative smooth L1 of per-foot 0.25 s integrated forward-force error, divided by `0.05 × 0.25` body-weight seconds. |
| `lateral_drift` | 3 | Negative squared body-frame lateral velocity. |
| `yaw_drift` | 1 | Negative squared body-frame yaw rate. |
| `rear_swing_clearance` | 0.5 | Negative squared rear clearance shortfall below 0.020 m at mid-swing. |
| `collision` | 2 | Negative count of thigh/calf contacts above 0.1 N. |
| `min_base_height` | 1.0 | Exponential reward up to 0.35 m height. |
| `orientation` | 0.75 | Upright exponential reward (maximum weighted rate 1.5). |
| `torques` | 0.000005 | Negative mean squared joint torque. |
| `action_rate` | 0.1 | Negative squared target changes. |
| `action_rate2` | 0.01 | Negative squared second target difference. |
| `termination` | 10 | Terminal reward −0.2. |

Velocity-command tracking and the old horizontal force-vector losses are
absent. Drift penalties apply regardless of MPC targets, so lateral/yaw
commands compete with the policy's straight-line preference. The positive
reward-rate ceiling is 2.5. Episodes last 16 s; base contact above 1 N or
tilt above 60° terminates. No low-height termination is used.

## Training and MPC

Training starts with coordinated forward trot episodes: diagonal legs have
matching phases, the two diagonal pairs differ by π, and all four rates
share a sampled 1.5–2.5 Hz command. Rates can change every 1–2.5 s without
changing phase. Through iteration 300 all episodes use this schedule.
Between iterations 300 and 1200 the probability of a free-phase episode
increases linearly from 0 to 0.8; thereafter 20% of episodes remain trot.
Mode is sampled at episode reset, not switched mid-episode. The PPO runner
supplies its actual iteration, including the saved iteration on resume.
This is a time-based curriculum, not an automatic performance gate; inspect
force tracking before deciding whether to advance faster or slower.

Free episodes use supported initial phase offsets and independent rates
uniformly sampled in [−2.5, 2.5] Hz, with a 5% chance of exact hold per foot.
They resample every 1–2.5 s. Independently evolving signed phases do not
guarantee continuous support. Even coordinated trot's half-sine forces
approach zero at stance exchanges: this curriculum does not guarantee
constant vertical force or actual ground contact.

Vertical peak force is sampled uniformly at reset and changes by −0.05, 0,
or +0.05 times π/4 every 0.2 s, clipped to its bounds. The horizontal peak
remains fixed at 0.05 body weights. Rewards use completed-interval commands,
before resampling. Sensor noise, stale-history sampling, friction/mass/PD
randomization, and pushes remain enabled.

The impulse reward integrates **measured minus requested** forward force for
each foot at every 200 Hz physics step, using a 50-sample sliding window
(0.25 s). This is a local heading-frame force integral, not reconstructed
world-frame momentum. The window is cleared per environment on reset and
zero-padded during its first 0.25 s. Its normalizing scale is peak force times
window duration. Smooth L1 is quadratic near zero and linear for larger
errors. Each foot's error is penalized separately, preventing other feet
from cancelling it; the instantaneous force loss remains active so opposite
pulses within a window cannot eliminate all tracking penalties.

Orientation's maximum weighted rate is reduced from 6 to 1.5, and height's
from 1.5 to 1.0. Vertical tracking remains weight 12; there is no new incentive
to force the sum of measured vertical forces to a constant despite an
inconsistent target. The 60° termination threshold is unchanged. All reward
terms, including impulse, are logged separately by the existing runner.

Free MPC and deployment share `SignedPhaseMPC`. After 1 s warmup, every
0.2 s it evaluates rate increments, single-foot and all-foot reversals, and
an all-foot hold, jointly with three shared peak-force choices. The horizon
is 0.4 s (eight 0.05 s steps). It scores forward velocity, yaw, support, and
command changes. Vertical support error is penalized with weight 0.30
(previously 0.08). A second weight-0.30 term penalizes cumulative vertical
impulse imbalance across the prediction horizon, normalized by 0.20
body-weight seconds. This discourages sustained under/over-support more
than brief balanced oscillation; it is a soft cost, not a hard support
constraint. Its forward prediction uses the exact fixed 0.05-body-weight
horizontal waveform and signed rates, independently of its vertical peak
candidates. It integrates predicted force to obtain velocity changes.
**This assumes the policy can track the force target; it is not evidence of
actual tracking performance.** Validate a newly trained policy before relying
on these predictions. There is no
lateral actuation model; lateral target error currently contributes only a
constant cost. Fixed-gait comparison modes retain the older forward-speed
response heuristic and only use positive phase rates, bounded to 2.5 Hz.

Train a new model (choose device/backend and environment count for your machine):

```bash
uv run --frozen scripts/train.py --task go2osc --device cpu --num_envs 64 --headless --max_iterations 2000 --run_name signed_phase_peak
```

Then run its actual timestamped run directory:

```bash
uv run --frozen scripts/play_go2osc_mpc.py --load_run RUN_NAME --checkpoint 2000 --gait free --target-speed 0.5
```

`I/K` adjusts forward target, `J/L` lateral, `N/M` yaw, and `0` resets to
(0.5, 0, 0). Lateral tracking is not supported by the current prediction
model. Visual playback runs until Ctrl-C or viewer close. Use `--headless
--seconds 8 --seed 123` for a bounded run, or `--no-mpc` for a fixed signed
rate comparison. Saved plots show paths, velocities, phase rates, vertical
force targets and measured horizontal/vertical forces. Forward plots now show
the actual target waveform. JSON reports both `forward_force_rmse` and
`vertical_force_rmse` per foot. Estimator evaluation still measures velocity/force
accuracy; use `--feedback direct` (the default); the old estimated/measured feedback
comparison is removed. No full training or hardware validation is implied by tests.

Update this file whenever rewards, observations, estimators, termination
rules, or local model inventory change.

## Local checkpoint index

### Latest download: 57ou72xa, iteration 2000

W&B artifact `sidharthmrao/legged_robots/model-57ou72xa:v0`, uploaded
2026-12-06 at 19:07:02 UTC, is saved at
`logs/go2osc/wandb_57ou72xa_v0/model_2000.pt`. Run name:
`Dec06_17-58-03_VERT_GRF_ONLY`. Its 391-input actor matches the current
layout. The run's W&B config is empty, so the exact training settings have
not been verified. A headless free-phase MPC smoke test with seed 123 loaded
successfully but terminated after **0.12 s**, before MPC's 1 s warmup ended.
This is not a successful walking validation.

```bash
.venv/bin/python scripts/play_go2osc_mpc.py --load_run wandb_57ou72xa_v0 --checkpoint 2000 --gait free --target-speed 0.5
```


### Previous sign-only checkpoint (retraining needed)

Downloaded W&B artifact `sidharthmrao/legged_robots/model-rutuntum:v0` to
`logs/go2osc/wandb_rutuntum_v0/model_2000.pt`. The checkpoint records iteration
2000 and has 391-input estimator heads (397 policy-head inputs including
six estimates), matching the current architecture. A two-second headless MPC
smoke run with seed 123 completed successfully; this verifies loading and
execution, not locomotion performance. The artifact contains only the model,
so its exact training configuration is not independently established.

```bash
.venv/bin/python scripts/play_go2osc_mpc.py --load_run wandb_rutuntum_v0 --checkpoint 2000 --gait free --target-speed 0.5
```


These files are under `logs/go2osc/` in this workspace. The log directories
are local artifacts and are not included in the repository. A hash in a run
name is a label, not proof of the commit used for training; downloaded single
checkpoints do not include a saved training config. The table records the
latest available checkpoint in each run, rather than every intermediate
`model_*.pt` file.

### Former 402-input checkpoints (historical source required)

The commands in this subsection describe the previous source revision. These checkpoints had that revision’s
actor parameter layout, and their checkpoint loading was checked before the signed-rate interface change. The two `shared_grf_horizontal_scaled` checkpoints also completed a
brief headless smoke run; this does not establish gait or force-tracking quality.
Each visual command continues until Ctrl-C and saves trajectory and foot-force
plots in `logs/go2osc/mpc_plots/`.

| Checkpoint | Description |
| --- | --- |
| [shared_grf_horizontal_scaled_4c5b3c5_model2000/model_2000.pt](logs/go2osc/shared_grf_horizontal_scaled_4c5b3c5_model2000/model_2000.pt) | Newer 2,000-iteration download following the horizontal reward-scaling change. No saved config; training provenance is inferred from when it was supplied. |
| [shared_grf_horizontal_scaled_4c5b3c5_model500/model_500.pt](logs/go2osc/shared_grf_horizontal_scaled_4c5b3c5_model500/model_500.pt) | Newer 500-iteration download following the horizontal reward-scaling change. In one seed-123 MPC test it moved backward and sideways despite a 0.5 m/s forward target. No saved config. |
| [downloaded_model_500_dec05_1649/model_500.pt](logs/go2osc/downloaded_model_500_dec05_1649/model_500.pt) | Earlier 500-iteration shared-ratio download, before horizontal reward scaling; no saved config. |
| [force_vector_targets_no_velocity_reward_2000_731c234/model_2000.pt](logs/go2osc/force_vector_targets_no_velocity_reward_2000_731c234/model_2000.pt) | Saved training snapshot: independently varied per-leg horizontal force targets, vertical force target, random phases and rates, no velocity reward. Actor shape happens to match the current one, but command training differs. |
| [wandb_model_u57t7tnd_v0/model_500.pt](logs/go2osc/wandb_model_u57t7tnd_v0/model_500.pt) | 500-iteration W&B artifact download from the earlier force-vector experiments; no saved config. Previous actor shape matched, but training command distribution is unverified. |
| [wandb_artifact_model_5/model_5.pt](logs/go2osc/wandb_artifact_model_5/model_5.pt) | Five-iteration W&B artifact; useful only as an early training checkpoint. No saved config. |

```bash
.venv/bin/python scripts/play_go2osc_mpc.py --load_run shared_grf_horizontal_scaled_4c5b3c5_model2000 --checkpoint 2000 --target-speed 0.5
.venv/bin/python scripts/play_go2osc_mpc.py --load_run shared_grf_horizontal_scaled_4c5b3c5_model500 --checkpoint 500 --target-speed 0.5
.venv/bin/python scripts/play_go2osc_mpc.py --load_run downloaded_model_500_dec05_1649 --checkpoint 500 --target-speed 0.5
.venv/bin/python scripts/play_go2osc_mpc.py --load_run force_vector_targets_no_velocity_reward_2000_731c234 --checkpoint 2000 --target-speed 0.5
.venv/bin/python scripts/play_go2osc_mpc.py --load_run wandb_model_u57t7tnd_v0 --checkpoint 500 --target-speed 0.5
.venv/bin/python scripts/play_go2osc_mpc.py --load_run wandb_artifact_model_5 --checkpoint 5 --target-speed 0.5
```

The MPC code uses a response model calibrated on an older policy. Loading a
checkpoint does not establish that the MPC is effective for it. Add
`--no-mpc` to the same command for fixed-rate playback, or add `--headless
--seconds 8 --seed 123` for an eight-second reproducible simulation.

### Historical checkpoints

The actor layout or task interface in these runs differs from the current
source. To replay one, use a checkout of its matching historical code with
the checkpoint available under `logs/go2osc/<run>/`; then run:

```bash
.venv/bin/python scripts/play.py --task go2osc --load_run <run> --checkpoint <iteration> --original_cfg
```

Replace `<run>` and `<iteration>` with a row below. `--original_cfg` alone
does **not** make them runnable on this branch: it restores the saved config,
but still instantiates the current task code. This was confirmed with
`Dec02_03-59-30_`, which fails during setup because its old config has no
`force_vector_training` field. For timestamp-only runs, the checkpoint does
not establish an exact Git commit; consult its `files/gym/envs/go2/` snapshot
to identify the matching implementation.

| Latest checkpoint | Description from run name or saved config |
| --- | --- |
| [Nov16_05-45-05_/model_500.pt](logs/go2osc/Nov16_05-45-05_/model_500.pt) | Early oscillator with gait-contact reward. |
| [fixed_freq_90_deg_phase_710b053/model_500.pt](logs/go2osc/fixed_freq_90_deg_phase_710b053/model_500.pt) | Fixed-frequency, 90° leg phase offsets and gait-contact reward. |
| [varying_freq_90_deg_phase_9630c0c/model_1000.pt](logs/go2osc/varying_freq_90_deg_phase_9630c0c/model_1000.pt) | Randomized oscillator frequency with 90° leg offsets. |
| [varying_freq_standing_90_deg_phase_eb2bfdf/model_1000.pt](logs/go2osc/varying_freq_standing_90_deg_phase_eb2bfdf/model_1000.pt) | Variable frequency with standing behavior at zero frequency. |
| [varying_freq_standing_knee_clearance_90_deg_phase_aa3ea0f/model_1000.pt](logs/go2osc/varying_freq_standing_knee_clearance_90_deg_phase_aa3ea0f/model_1000.pt) | Previous setup with knee-clearance reward. |
| [Nov23_17-57-56_/model_1000.pt](logs/go2osc/Nov23_17-57-56_/model_1000.pt) | Gait-contact oscillator run; saved config lacks velocity rewards. |
| [Nov23_18-31-46_/model_1000.pt](logs/go2osc/Nov23_18-31-46_/model_1000.pt) | Later Nov 23 gait-contact oscillator run. |
| [Dec01_19-00-00_/model_1000.pt](logs/go2osc/Dec01_19-00-00_/model_1000.pt) | Vertical force tracking with rear swing clearance and low-height reward. |
| [Dec01_19-49-03_/model_1000.pt](logs/go2osc/Dec01_19-49-03_/model_1000.pt) | Saved config adds planar velocity and yaw-rate tracking to vertical force tracking. |
| [Dec01_20-46-31_/model_1000.pt](logs/go2osc/Dec01_20-46-31_/model_1000.pt) | Vertical force tracking without velocity rewards in its saved config. |
| [Dec01_21-31-47_/model_1000.pt](logs/go2osc/Dec01_21-31-47_/model_1000.pt) | Velocity weight 2, orientation weight 6, minimum-height weight 0.3. |
| [Dec01_21-48-39_/model_1000.pt](logs/go2osc/Dec01_21-48-39_/model_1000.pt) | Velocity weight 2, orientation weight 6, minimum-height weight 4 and stronger termination penalty. |
| [Dec01_21-53-18_/model_1000.pt](logs/go2osc/Dec01_21-53-18_/model_1000.pt) | Vertical force-tracking configuration with rear swing clearance. |
| [Dec01_22-09-09_/model_1000.pt](logs/go2osc/Dec01_22-09-09_/model_1000.pt) | Velocity and yaw-rate tracking alongside vertical force tracking. |
| [Dec01_22-10-21_/model_1000.pt](logs/go2osc/Dec01_22-10-21_/model_1000.pt) | Vertical force tracking without velocity rewards in its saved config. |
| [Dec01_22-27-37_/model_1000.pt](logs/go2osc/Dec01_22-27-37_/model_1000.pt) | Older gait-contact reward with velocity rewards disabled. |
| [Dec01_23-18-02_/model_500.pt](logs/go2osc/Dec01_23-18-02_/model_500.pt) | Force tracking with stronger rear swing clearance and calf-contact penalty. |
| [Dec01_23-26-47/model_500.pt](logs/go2osc/Dec01_23-26-47/model_500.pt) | Same reward family as the adjacent Dec 1 runs; separate download. |
| [Dec01_23-49-07_/model_500.pt](logs/go2osc/Dec01_23-49-07_/model_500.pt) | Same reward family as the adjacent Dec 1 runs; separate download. |
| [Dec02_03-20-10_/model_500.pt](logs/go2osc/Dec02_03-20-10_/model_500.pt) | Vertical force tracking and rear swing clearance before the estimator update. |
| [Dec02_03-59-30_/model_500.pt](logs/go2osc/Dec02_03-59-30_/model_500.pt) | Early velocity/vertical-force estimator model, with velocity-tracking reward. |
| [mixed_gait_forward_500_b60bed9/model_500.pt](logs/go2osc/mixed_gait_forward_500_b60bed9/model_500.pt) | Randomized gait phases and forward velocity tracking, 500 iterations. |
| [mixed_gait_forward_2000_b60bed9/model_2000.pt](logs/go2osc/mixed_gait_forward_2000_b60bed9/model_2000.pt) | Same training family at 2,000 iterations. |
| [random_phase_velocity_targets_2000_902a668/model_2000.pt](logs/go2osc/random_phase_velocity_targets_2000_902a668/model_2000.pt) | Random gait phase/rate changes and velocity targets, without 3D force-vector reward. |
| [random_phase_mpc_rate_3d_grf_2000_fa4b31e/model_2000.pt](logs/go2osc/random_phase_mpc_rate_3d_grf_2000_fa4b31e/model_2000.pt) | Random gait phase/rate changes, velocity target, and initial 3D force-vector reward. |

When a new checkpoint is added, add its path, training snapshot or provenance,
major reward/observation changes, and playback command here. Keep distinct
downloads separate unless their file hashes match.
