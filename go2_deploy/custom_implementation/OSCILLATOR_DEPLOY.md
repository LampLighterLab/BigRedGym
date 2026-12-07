# Oscillator deployment

The stock deployment files match `origin/main`. The oscillator policies need
a 50 Hz control loop, their training PD gains, and access to the policy estimator.
The task adapters, bundle export and loading, and controller runtime all live
in `oscillator_runtime.py`.

From the repo root, export a trained checkpoint and validate the bundle offline:

```bash
uv run --frozen python -m go2_deploy.custom_implementation.oscillator_runtime \
  export logs/go2osc_swing/Dec07_10-38-54_go2osc_swing/model_1700.pt logs/policies/go2osc_swing
uv run --frozen python -m go2_deploy.custom_implementation.oscillator_runtime \
  check logs/policies/go2osc_swing
```

The example uses this branch’s documented swing checkpoint. To export a
different run, pass its checkpoint path instead. For a signed waveform oscillator
checkpoint, pass `--task go2osc` at export.
The exporter takes the original training checkpoint directly; re-export old
bundles that returned 18 values. New bundles return 12 actions and expose the
estimator separately.

On the robot, use the normal deployment command in a supervised session:

```bash
uv run --frozen --no-dev --extra unitree_sdk python -m go2_deploy.deploy \
  eth0 --task go2osc_swing --bundle logs/policies/go2osc_swing
```

A bundle selects its task automatically, including when the stock wireless
launcher supplies the bundle without `--task`. With `--task go2osc_swing`
and no bundle, the runtime loads the latest checkpoint from a local training
run for that task; use a bundle if the robot has no training checkpoints.
The signed waveform task still requires hardware approval and configured joint
limits. Offline validation does not connect to the robot or grant approval.
