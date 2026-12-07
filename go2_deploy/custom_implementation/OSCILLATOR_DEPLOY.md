# Oscillator deployment

The stock deployment files match `origin/main`. The oscillator policies need
a 50 Hz control loop, their training PD gains, and velocity and force estimates
for the command controller. Those settings and checks are in the separate
oscillator entry point.

From the repo root, export a trained checkpoint and validate the bundle offline:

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

On the robot, use the oscillator entry point in a supervised session after
checking the robot-specific configuration:

```bash
uv run --frozen --extra unitree_sdk python \
  -m go2_deploy.custom_implementation.oscillator_runtime \
  deploy eth0 --bundle logs/policies/go2osc_impulse
```

The stock wireless launcher starts the stock deployment entry point. It does
not launch these oscillator policies. The signed waveform task still requires
hardware approval and configured joint limits. Offline validation does not
connect to the robot or grant hardware approval.
