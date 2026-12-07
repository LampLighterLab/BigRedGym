# Oscillator deployment

Use the standard exporter and remote deploy helper. The exporter records the
task's training gains and 50 Hz control rate, and saves the estimator alongside
the 12 joint actions in the same bundle.

From the repo root on your computer:

```bash
uv run --frozen python scripts/export_go2_policy.py \
  --task go2osc_swing --name go2osc_swing \
  --checkpoint logs/go2osc_swing/Dec07_10-38-54_go2osc_swing/model_1700.pt

uv run --frozen python scripts/deploy_go2_remote.py \
  --bundle logs/policies/go2osc_swing --host unitree@192.168.123.18
```

Replace the checkpoint path and robot address for your run. For a saved
training run, use `--run_name <run>` with an optional checkpoint iteration
(e.g. `--checkpoint 1700`). Without either option, the exporter uses the latest
checkpoint for the task.

The bundle carries the task, so the deploy helper does not need `--task`.
Stop any old deploy session before relaunching. For the signed waveform policy,
select `go2osc` at export; its hardware approval and joint limit checks still
apply.
