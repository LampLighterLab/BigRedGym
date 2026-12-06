# Go2Osc policy and rewards

## Current interface: signed phase rates and shared vertical peak

The actor no longer receives or tracks a requested 3D ground-reaction-force
vector. All four feet use the same vertical-force waveform and shared peak
amplitude, with independently evolving phases:

`Fz_target[i] = peak_force_command * max(0, -sin(phase[i]))`

For each foot, `phase += 2π * signed_rate_hz * dt`, wrapped to `[0, 2π)`.
Positive rates advance the oscillator; negative rates run it backward; zero
holds its phase. Reversing a rate does not jump the phase. Training and free
MPC use rates in **−2.5 to +2.5 Hz** directly, without GRF feedback modifying
the commanded rate. The shared peak is **0.9–1.1 × π/4 body weights**
(about 0.707–0.864), nominally π/4. It is the actual peak force on *each*
foot, not a multiplier or a total support-force command.

**Retrain from scratch.** The actor now has **391 inputs** and the critic
**67 inputs**. Existing 402-input force-vector checkpoints are incompatible.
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
measured in heading-aligned axes and normalized by body weight. The new
forward reward is **directional**, with no horizontal force target:

`mean(max(0, -sin(phase)) * tanh(sign(rate) * measured_forward_force / 0.05))`

Correct-sign force earns a bounded positive reward; opposite-sign force is
penalized. Swing and zero-rate legs contribute zero. The 0.05 body-weight
scale controls smooth saturation; it is not a requested force magnitude.
There is no reward incentive to generate arbitrarily large force. Vertical
force tracking still asks the policy to unload the foot during swing.

| Term | Weight | Measurement |
| --- | ---: | --- |
| `force_vertical_tracking` | 12 | Negative mean squared vertical-force error. |
| `force_forward_direction` | 2 | Bounded sign reward above. |
| `lateral_drift` | 3 | Negative squared body-frame lateral velocity. |
| `yaw_drift` | 1 | Negative squared body-frame yaw rate. |
| `rear_swing_clearance` | 0.5 | Negative squared rear clearance shortfall below 0.020 m at mid-swing. |
| `collision` | 2 | Negative count of thigh/calf contacts above 0.1 N. |
| `min_base_height` | 1.5 | Exponential reward up to 0.35 m height. |
| `orientation` | 3 | Upright exponential reward (maximum weighted rate 6). |
| `torques` | 0.000005 | Negative mean squared joint torque. |
| `action_rate` | 0.1 | Negative squared target changes. |
| `action_rate2` | 0.01 | Negative squared second target difference. |
| `termination` | 10 | Terminal reward −0.2. |

Velocity-command tracking and the old horizontal force-vector losses are
absent. Drift penalties apply regardless of MPC targets, so lateral/yaw
commands compete with the policy's straight-line preference. The positive
reward-rate ceiling is 9.5. Episodes last 16 s; base contact above 1 N or
tilt above 60° terminates. No low-height termination is used.

## Training and MPC

Training samples independent rates uniformly in [−2.5, 2.5] Hz, with a 5%
chance of an exact hold per leg, and resamples every 1–2.5 s without changing
phase. Initial phases use the supported-offset sampler; independently signed
rates do not guarantee continuous support thereafter. Peak force is sampled
uniformly at reset and changes by −0.05, 0, or +0.05 times π/4 every 0.2 s,
clipped to its bounds. Rewards use the commands from the completed control
interval, before the next commands are sampled. Existing sensor noise, stale-history sampling,
friction/mass/PD randomization, and pushes remain enabled.

Free MPC and deployment share `SignedPhaseMPC`. After 1 s warmup, every
0.2 s it evaluates rate increments, single-foot and all-foot reversals, and
an all-foot hold, jointly with three shared peak-force choices. The horizon
is 0.4 s (eight 0.05 s steps). It scores forward velocity, yaw, support, and
command changes. Its forward force model assumes a 0.10 traction ratio with
a smooth signed-rate dependence. **This is an uncalibrated prediction model,
not a force command or evidence of tracking performance.** Fit it to the
new trained policy before drawing performance conclusions. There is no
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
force targets, measured horizontal forces and desired forward-force sign.
JSON reports per-foot **vertical** force RMSE, not a fictional horizontal
force-target RMSE. Estimator evaluation still measures velocity/force
accuracy; use `--feedback direct` (the default); the old estimated/measured feedback
comparison is removed. No full training or hardware validation is implied by tests.

Update this file whenever rewards, observations, estimators, termination
rules, or local model inventory change.

## Local checkpoint index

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
