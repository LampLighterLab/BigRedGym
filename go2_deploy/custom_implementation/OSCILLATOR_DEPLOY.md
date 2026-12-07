# Oscillator deployment

The stock deployment files match `origin/main`. The oscillator policies need
a 50 Hz control loop, their training PD gains, and velocity and force estimates
for the command controller. The task adapters, bundle export and loading, and controller runtime all live
in `oscillator_runtime.py`.

Train a fresh impulse policy from the repo root:

```bash
uv run --frozen --extra gpu python scripts/train.py --task go2osc_impulse \
  --backend mujoco --device cuda:0 --num_envs 64 --headless --disable_wandb
```

This task trains a coordinated trot with a shared cadence of 1.5–2.5 Hz and
signed net fore–aft impulse commands over 240 ms windows. The swing task is
also registered, but its deployment bundle belongs on `phase2_vert_hor_amp`.

Export a trained checkpoint and validate the bundle offline:

```bash
uv run --frozen python -m go2_deploy.custom_implementation.oscillator_runtime \
  export /path/to/model_2000.pt logs/policies/go2osc_impulse
uv run --frozen python -m go2_deploy.custom_implementation.oscillator_runtime \
  check logs/policies/go2osc_impulse
```

For a signed waveform oscillator checkpoint, pass `--task go2osc` at export.
The exporter takes the original training checkpoint directly; re-export old
bundles that returned 18 values. New bundles return 12 actions and expose the
estimator separately.

On the robot, use the normal deployment command in a supervised session:

```bash
uv run --frozen --no-dev --extra unitree_sdk python -m go2_deploy.deploy \
  eth0 --task go2osc_impulse --bundle logs/policies/go2osc_impulse
```

A bundle selects its task automatically, including when the stock wireless
launcher supplies the bundle without `--task`. With `--task go2osc_impulse`
and no bundle, the runtime loads the latest checkpoint from a local training
run for that task; use a bundle if the robot has no training checkpoints.
The signed waveform task still requires hardware approval and configured joint
limits. Offline validation does not connect to the robot or grant approval.
