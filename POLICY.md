# Go2Osc policy and rewards

This file describes the current `go2osc` task on this branch. The actor is
trained with PPO2. It uses joint proprioception and body-frame IMU angular
velocity and gravity, with an eight-step history (0.16 s at 50 Hz). **Measured
ground reaction force and true base velocity are training targets, not actor
inputs.** A new checkpoint is required; older 65-input checkpoints are not
compatible with this policy. The current history includes previous joint
targets, so checkpoints from the earlier 297-input estimator are incompatible.

## Model

The actor has **393 inputs**. Two estimator heads, each with ELU hidden layers
of 128 and 64 units, predict body-frame forward/lateral velocity (2 values,
m/s) and vertical force on each foot (4 values, fractions of body weight).
The GRF head uses softplus to keep its outputs nonnegative. The policy head
receives the 393 inputs plus these six estimates and has ELU hidden layers
`256 → 256 → 128`, followed by 12 actions. The actor has no running-mean
normalization. PPO training starts with Gaussian action standard deviation
1.0; playback uses the mean action.

The critic has **69 inputs** and ELU hidden layers `128 → 64`, followed by
one value output. It receives true base height, true body-frame linear
velocity, measured GRF and target GRF as privileged training inputs. Its
running-mean normalization is enabled. Supervised estimator losses use the
simulator's true body-frame planar velocity and measured vertical foot forces;
the coefficients are **1.0** for velocity MSE and **4.0** for GRF MSE.
Training logs record `algorithm/mean_velocity_loss` and
`algorithm/mean_grf_loss`.

### Actor observation order

| Piece | Length | Meaning and scaling |
| --- | ---: | --- |
| `base_ang_vel` | 3 | Body-frame IMU angular velocity, divided by 0.3. |
| `projected_gravity` | 3 | Gravity direction in the body frame, from IMU orientation. |
| `commands` | 3 | Requested forward, lateral and yaw velocities, divided by `[3, 1, 3]`. |
| `dof_pos_obs` | 12 | Joint angles minus default angles, divided by `[1.0472, 2.53075, 0.94247]` per leg. |
| `dof_vel` | 12 | Joint velocities, divided by `[2, 2, 4]` per leg. |
| `dof_pos_target` | 12 | Previous joint position offset targets, divided by `[0.2, 0.3, 0.3]` per leg. |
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
next oscillator update. Existing checkpoints must be retrained for the new
393-input architecture; the older Phase 2 checkpoint is incompatible too.

Each leg phase starts independently in `[0, 2π)`. At reset, estimated GRF is
zero, so the oscillator starts at its nominal **2 Hz**. After the first policy
action, its latest *estimated* foot force is held for the next control interval
and changes phase rate at each physics step:
`frequency = 2 − clamp(estimated_grf, 0, 1) × cos(phase)` Hz. True simulator
GRF is used only for the reward, critic input, and estimator supervision.
The desired force is `(π/4) × max(0, −sin(phase))` body weights per foot.

During training, the eight-frame history gets independent Gaussian noise of
0.02 rad/s (gyro), 0.01 (gravity components), 0.005 rad (joint angles), and
0.05 rad/s (joint velocities). A history frame is repeated with 3% probability
to represent a late sensor update. The current actor observation also gets
Gaussian noise at those scales. Training randomizes friction over 0.4–1.2,
link mass and inertia over 0.85–1.15 times nominal, and PD gains over
0.9–1.1 times nominal. A small push is applied every 3 seconds. Training
continues to use estimated force for oscillator feedback. The simulator still
uses a plane; contact variation comes from friction, pushes, and independently
randomized leg phases.

## Rewards

Every listed weight is multiplied by the **0.02 s** control period. Ordinary
terms are omitted on a termination step; the terminal term applies then.
Zero-weight inherited terms are removed before training.

| Term | Weight | Measurement |
| --- | ---: | --- |
| `force_tracking` | 4.0 | Negative mean squared error of true measured versus desired vertical force, across four feet, in body-weight fractions. The desired force is zero during swing. |
| `rear_swing_clearance` | 0.5 | Negative squared shortfall of rear-foot clearance below 0.020 m during mid-swing (`sin(phase) > 0.5`), averaged over RL and RR. Approximate foot radius is 0.022 m. |
| `collision` | 2.0 | Negative count of thigh/calf contacts above 0.1 N; foot contacts are excluded. |
| `tracking_lin_vel` | 3.0 | Exponential reward for matching body-frame forward command 0.3–0.7 m/s and zero lateral velocity. Error is normalized by `1 + abs(command)`; tracking sigma is 0.25. |
| `tracking_ang_vel` | 2.0 | Exponential reward for matching zero yaw rate; yaw error is divided by 2.5 before squaring. |
| `min_base_height` | 1.5 | Exponential reward for reaching **0.35 m** base height, saturating at or above that height. Below target, shortfall is divided by 0.30 m. |
| `orientation` | 3.0 | `2 × exp(−error/0.25)` with `error = 0.5 × sum((projected_gravity − upright_gravity)²)`. Maximum weighted rate is 6 when upright. |
| `ang_vel_xy` | 0.01 | Small positive squared-exponential reward for low body-frame roll/pitch rates, each scaled by 0.3. |
| `torques` | 0.000005 | Negative mean squared commanded joint torque. |
| `action_rate` | 0.1 | Negative squared one-step and normalized two-step changes in joint targets. |
| `action_rate2` | 0.01 | Negative squared second difference of the last three joint targets. |
| `termination` | 10.0 | Direct reward **−0.2** when terminated (`−10 × 0.02`), plus loss of future positive rewards. |

Inherited `lin_vel_z`, `dof_vel`, `stand_still`, `dof_pos_limits`,
`feet_contact_forces`, and `dof_near_home` are disabled (weight 0).

Episodes last at most **8 seconds** (400 control steps). They terminate on
base contact above **1 N** or if the body tilts more than **60°** from upright.
There is no low-base-height termination rule.

## Practical limitation

Velocity and foot force cannot be determined exactly from a single IMU and
joint reading. The short history improves observability but does not guarantee
an accurate estimate, especially for slipping or aerial contact. Evaluate
estimator MSE and walking stability across randomized friction, mass, and
PD gains before relying on this policy on a robot. Deployment must use the
same 393-input observation layout and estimated-force feedback.

After training, run `scripts/evaluate_go2osc_estimator.py --load_run RUN_NAME
--checkpoint ITERATION` to report velocity RMSE, per-foot force RMSE,
contact precision and recall, and episode terminations. It evaluates both
estimated-force and simulator-force oscillator feedback under the same seed.
The measured-force mode is a simulator-only diagnostic; the robot cannot use
ground-truth simulator force.

Update this file whenever rewards, observations, estimators, or termination
rules change.
