# Staged research Go2 deployment

The deployment task is `go2trot_staged_v2`. It selects the standalone
`Go2TrotStagedV2` configuration and custom target processor. The standard
`go2trot` task continues to select `Go2TrotBase`.

## Export and required files

From the deployment worktree, with the research checkout and its Python
environment available, export one bundle per policy.

```sh
research_root="$HOME/BigRedGym"
checkpoint="$research_root/logs/go2_final_staged_baseline_seed_42/staged_research_v2/model_400.pt"
PYTHONPATH=. "$research_root/.venv/bin/python" -B scripts/export_go2_policy.py \
  --task go2trot_staged_v2 --checkpoint-path "$checkpoint" \
  --name staged_v2_baseline_42 --out_root logs/policies
```

Use a distinct bundle name for each checkpoint. The bundle contains
`policy.pt` (TorchScript actor) and `deploy_meta.json` (actor inputs,
action scaling, controller profile, hardware settings, and checkpoint and
policy hashes). Both files and this worktree's updated `go2_deploy` code are
required by the existing `--bundle` entry point. Export needs the original
`model_400.pt`. The bundle itself contains the weights needed for inference.

All 14 training runs contain the Go2Trot environment and configuration files
under `files/gym/envs/`. The archived registry declares the standard
Go2Trot task. The research controller was registered at runtime, and its
resolved profile is embedded in each checkpoint and mirrored in
`friction_experiment.json`. The staged exporter validates that profile and
loads the actor weights directly. It can run without the archived environment,
sidecar, intermediate checkpoints, or Unitree SDK.

## Actor inputs and joint targets

The actor is an ELU MLP with widths 48 → 256 → 256 → 128 → 12. Input values
are divided by the scales below. There is no learned observation normalization
or injected observation noise during deployment.

| Indices | Observation | Divisor |
| --- | --- | --- |
| 0–2 | Body-frame gyro, rad/s | 0.3 |
| 3–5 | World-down direction in the body frame, from the WXYZ IMU quaternion | 1 |
| 6–8 | Commanded body-frame forward/lateral speed and yaw rate | [3, 1, 3] |
| 9–20 | Joint angles minus nominal, rad | [1.0472, 2.53075, 0.94247] per leg |
| 21–32 | Joint velocities, rad/s | [2, 2, 4] per leg |
| 33–44 | Previous scaled actor residual, rad | [0.2, 0.3, 0.3] per leg |
| 45–46 | Sine and cosine of the current phase | 1 |
| 47 | Gait frequency, Hz | 1 |

Canonical order is FL, FR, RL, RR, with hip, thigh, calf within each leg.
The Unitree motor order is FR, FL, RR, RL. Per-leg nominal angles are
`[0, 0.96, -1.36]` rad. The actor's raw outputs are multiplied by
`[0.2, 0.3, 0.3]` per leg to get the residual. The custom processor adds the
nominal angles and the blended sine reference to that residual. The reference
has amplitudes `[0, -0.15, 0.30]` rad, zero offsets, and phase offsets
`[0, 0.5, 0.5, 0]` cycles in canonical leg order.

The 0.25 s linear ramp runs up when planar speed or absolute yaw rate exceeds
0.05 and down on stopping. Smoothstep `u²(3 − 2u)` converts the ramp into
reference amplitude. The combined targets are clipped using the training URDF
limits in radians.

| Joint | Limits (rad) |
| --- | --- |
| Hip | [−1.0472, 1.0472] |
| Front thigh | [−1.5708, 3.4907] |
| Rear thigh | [−0.5236, 4.5379] |
| Calf | [−2.7227, −0.83776] |

The actor and reference use the same phase. The 2 Hz oscillator advances once
after each 50 Hz target calculation, including during standing and stopping.
The next observation uses the scaled residual from that calculation before
reference addition and clipping. Entering custom control clears the residual
and ramp and sets phase to zero. Simulation resets sample the initial phase
uniformly. Parity tests set identical initial phases in both implementations.

## Deployment differences and open checks

- Training ran the actor, simulator, and software PD at 50 Hz. Deployment
  computes targets at 50 Hz and publishes each target twice at the existing
  100 Hz setting. Firmware PD frequency and missed sample behavior still
  need measurement. An overrun can slow the phase clock in wall time.
- Training used `kp=20`, `kd=0.5` and simulator torque limits. Deployment
  retains its configured `kp=30`, `kd=2`, gain controls, and recovery
  settings. The position clamp reproduces the simulated controller's range.
  Confirm physical soft limits, tracking and velocity/torque bounds
  independently before applying these targets.
- The staged policy bypasses the deployment EMA to match the training
  residual and targets. Standard policies and intermediate mode retain the
  configured EMA. Intermediate hold uses the measured absolute joint pose
  for the staged task. In staged control logs, the phase input is in
  `obs_phase_obs_*`, and `phase` holds the clock value for the next inference.
- Training sampled 0, 0.5 and 1 m/s forward with probabilities 0.2, 0.4 and
  0.4. The staged joystick accepts continuous forward speeds from 0 to
  1 m/s and sets lateral and yaw commands to zero. In-between joystick
  speeds, IMU calibration, motor mapping and signs need physical validation.
- Invalid sampled inputs or outputs request the existing in-process
  emergency stop. Message freshness, actual timing on the onboard computer,
  mode handoff, damping/recovery behavior, and an independent stop if the process or
  communications fail remain open. See [the deployment risk notes](README_DEPLOY.md#known-risks).

## Offline validation

Run the deployment tests from this worktree. The training-reference test
reads the original checkout and checkpoints and initializes one headless
CPU MuJoCo environment to compare observation and target calculations.
It does not train or use the Unitree SDK.

```sh
research_root="$HOME/BigRedGym"
BIGREDGYM_TRAINING_ROOT="$research_root" PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
"$research_root/.venv/bin/python" -B -m pytest -p no:cacheprovider -q \
  tests/unit_tests/test_staged_go2_deploy.py \
  tests/unit_tests/test_go2_deploy_obs.py \
  tests/unit_tests/test_deploy_optional_sdk.py \
  tests/unit_tests/test_hardware_research.py
```

The 33 deployment tests passed. Across 87 standing, walking, stopping, and
reset ticks, all 48 observation values and 12 targets matched the training
controller within 2e-6 absolute error. The cases exercised phase wrap, clipping,
and target hold. All 14 checkpoints exported and reloaded, and their outputs
matched training inference within 1e-6 on three probes each.

The default CPU suite passed 246 tests with 97 deselected. PyTorch issued
deprecation warnings for the existing TorchScript bundle format. Physical
locomotion, actuator limits, and emergency behavior remain unverified.

## Research trial capture

Use these instructions after the TA has approved the surface, robot setup,
and trial. Prepare one JSON manifest per trial and keep a copy with the data.
The example needs the real checkpoint hash and surface measurement. Read the
training fields from the run's `friction_experiment.json` and copy the hash
from `deploy_meta.json` → `provenance.checkpoint_sha256`. The launcher
verifies that the trial hash matches the loaded staged bundle.

```json
{
  "trial_number": 1,
  "maneuver": "stand_1_stop",
  "policy_id": "go2_final_staged_baseline_seed_42",
  "checkpoint_sha256": "<source checkpoint SHA-256>",
  "training_seed": 42,
  "training_friction_range": [1.25, 1.25],
  "training_noise_scale": 0,
  "surface_type": "<surface material>",
  "surface_id": "<test lane ID>",
  "measured_friction_coefficient": null,
  "friction_measurement": "<method and uncertainty when measured>"
}
```

Use a number for the measured friction and describe how it was obtained.
`null` records an unmeasured friction coefficient. The trial number is a
physical replicate, and the training seed identifies the policy.

### Manual and automated trials

A research capture defaults to joystick control. The following is the
deployment command for a TA-approved session. Set `robot_interface`,
`policy_bundle` and `trial_manifest` to the approved network interface
and paths on the deployment machine.

```sh
uv run --frozen --no-dev --extra unitree_sdk python -m go2_deploy.deploy \
  "$robot_interface" --bundle "$policy_bundle" --research-trial "$trial_manifest"
```

- Enter custom control with remote `A` or keyboard `c` followed by Enter.
  For a manual trial, press `t` followed by Enter to mark the start, operate
  the joystick, and press `e` followed by Enter to mark completion.
- To enable automation, add `--automated-trial` to the command and add a
  `ta_approval` object to the manifest. It needs the real TA name in
  `approved_by` and the reviewed `schedule` as pairs
  `[duration_s, forward_m_s]`. The approval field records the review.
  In custom control, center the sticks and wait for live low-state data.
  Start the automated trial with remote `B` or keyboard `t` followed by Enter.
  Only a new `B` press requests a start. The 50 Hz policy applies the approved
  stages. Lateral and yaw commands are zero.

| Maneuver | Simulation schedule and automation limits |
| --- | --- |
| `stand_1_stop` | `[[1.0, 0.0], [3.0, 1.0], [3.0, 0.0]]` |
| `steady_0p5` | `[[4.0, 0.5]]` |
| `steady_1p0` | `[[4.0, 1.0]]` |

An approved schedule can shorten stages or reduce walking speeds within
these limits. These schedules are grouped separately in the metrics.

- Deflect a joystick past the 0.10 normalized deadband to cancel automation
  and take over manually. Press `x` followed by Enter to abort the trial.
  The controller hands command authority back to the joystick.
- The remote `X` button and Enter on its own request the existing emergency
  stop. `X` takes priority over `B`. Press `f` followed by Enter to annotate a
  fall and request that stop.
  Automated trials also stop on stale low state, a rejected publish, or a
  missed stage. A terminal trial stays closed even if custom control is
  entered again. Start a new capture for another trial.
- The same TA-reviewed precautions apply to every hardware session. Verify
  timing, sensor frames, foot channels, and physical stopping on the
  deployment machine. An independent stop remains necessary if the Python
  process or DDS fails. Fall annotations come from an observer.

### Collect and analyze

Copy the full `logs/deploy/<capture>/` directory, including `meta.json`,
the raw CSVs, `events.csv`, and `logging_status.json`. Use the host monotonic
timestamps and consumed low-state sample IDs for alignment. The control
stream marks each fresh actor result and held publish. Raw network outputs
are recorded on fresh policy samples. `action_*` contains the scaled
residual and `lowcmd_q_*` contains the final targets in Unitree motor order.
`phase_used_rad` and `gait_reference_blend` refer to the published target.
Low state includes raw IMU, joint feedback, and scalar
`foot_force_*` and `foot_force_est_*` channels when available.

Provide a synchronized external pose CSV with
`t,x_m,y_m,z_m,qw,qx,qy,qz`. Position is the base origin in a fixed world
frame and the WXYZ quaternion rotates body vectors into that frame. An
optional `valid` column marks tracking dropouts. `t` is in deployment
host monotonic seconds. For clocks with a known constant offset, specify
`--pose-time-offset-s` to add it to source time. If the clocks drift, map
them to the host clock before import. Cover the entire trial, including
the stop window.

```sh
research_root="$HOME/BigRedGym"
PYTHONPATH=. "$research_root/.venv/bin/python" -B -m go2_deploy.hardware_metrics \
  "$capture_dir" --pose-csv "$external_pose_csv" \
  --output-dir "$hardware_results"
```

For a directory of captures, put a synchronized `external_pose.csv` inside
each capture and omit `--pose-csv`. The adapter writes separate hardware
`per_trial.csv`, `summary.csv`, and aligned time-series CSVs. It uses the
actual applied commands and timestamps. It calculates body-frame tracking
from external pose and uses the sustained 0.15 m/s stopping threshold for
the stand–walk–stop path length. The motion stream from SportMode is
diagnostic. Missing, stale, or unsynchronized measurements leave the
affected metrics blank. Short or mismatched command sequences remain
visible, with success unscored if they fail the planned-maneuver checks.
Scalar foot channels are archived for inspection. Hardware metrics omit
GRF ratios, friction-cone utilization, and foot slip.

### Research logging validation

The 28 research tests passed. They exercise all three schedules, remote
and keyboard initiation, emergency-stop priority, takeover, cancellation,
falls, stale messages, missing data, and queue saturation. With
the CSV writer held, 100 mocked control publishes completed and the
emergency-stop event remained in the capture.

A synthetic external pose trace with a 90° body yaw produced the expected
0.1458 m/s moving tracking RMSE and 8 mm stopping distance. Missing pose and
stale IMU data left the affected metrics blank.

In a separate CPU timing check with the baseline actor, mocked DDS, 100 Hz
control and five low-state samples per 10 ms slot, p99 work time was
2.05 ms with the CSV sink disabled and 2.37 ms with the writer enabled.
Both conditions had zero missed deadlines across 600 slots. These
measurements were taken on the development host. Onboard CPU contention,
DDS timing, and physical safety behavior still need TA validation.
