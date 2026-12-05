# Go2Osc training and deployment configuration

The training task on this branch is `go2osc`. The Phase 1 branches
`dev-straight-phase1-sim2real` and `dev-straight-phase1-safe-sim2real` also
use the task name `go2osc`; the branch and saved training snapshot determine
which policy was trained.

This branch has one deployment adapter:
`go2_deploy/custom_implementation/go2osc_custom.py`. It implements the
402-value actor observation with per-foot force targets, estimated-force oscillator feedback, and the
free-gait phase-rate and force-target MPC. There is no `GO2_PHASE` selector. The actor exports
12 joint actions, two estimated planar velocities, and four estimated
vertical foot forces. The custom adapter passes the previous step's velocity
estimate to MPC and previous force estimates to the oscillator. True force
and velocity are training targets only. The actor has no velocity command and
no velocity-tracking reward; MPC chooses phase-rate and per-foot force-target
changes from the estimated velocity. `POLICY.md` gives the reward weights,
randomization, observation order, and estimator architecture for this branch.

## Train

Train the `go2osc` task on this branch. The trainer writes its checkpoint and
source snapshot to `logs/go2osc/<run_name>/`. There is no checkpoint in the PR;
the instructors can train their own run from this source.

## Check a newly trained run in simulation

```bash
uv run --frozen python scripts/play_go2osc_mpc.py \
  --load_run <run_name> --checkpoint <iteration> --gait free
```

Use `--no-mpc` with the same seed for comparison. The viewer accepts `I/K`
for forward, `J/L` for lateral and `N/M` for yaw target changes. Visual
playback continues after falls and timeouts until Ctrl-C or viewer close;
`--seconds` applies only to headless playback. On exit, the script saves
trajectory, gait, and requested-versus-measured 3D foot-force plots.

## Export after training

```bash
uv run --frozen python scripts/export_go2_policy.py \
  --name <bundle_name> --run_name <run_name> --checkpoint <iteration>
```

The bundle is written to `logs/policies/<bundle_name>/`. Hardware control
remains gated until the Go2's joint position limits are verified and course
staff approve the configuration. The MPC response gains have not been fitted
to this policy on a robot; validate its velocity tracking and stability first.
