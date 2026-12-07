# Oscillator deployment

Use the standard exporter and remote deploy helper. The exporter records the
task's training gains and 50 Hz control rate, and saves the estimator alongside
the 12 joint actions in the same bundle.

Train a fresh impulse policy from the repo root:

```bash
uv run --frozen --extra gpu python scripts/train.py --task go2osc_impulse \
  --backend mujoco --device cuda:0 --num_envs 64 --headless --disable_wandb
```

This task trains a coordinated trot with a shared cadence of 1.5–2.5 Hz and
signed net fore–aft impulse commands over 240 ms windows. The swing task is
also registered, but its deployment bundle belongs on `phase2_vert_hor_amp`.

From the repo root on your computer:

```bash
uv run --frozen python scripts/export_go2_policy.py \
  --task go2osc_impulse --name go2osc_impulse \
  --checkpoint /path/to/model_2000.pt

uv run --frozen python scripts/deploy_go2_remote.py \
  --bundle logs/policies/go2osc_impulse --host unitree@192.168.123.18
```

Replace the checkpoint path and robot address for your run. For a saved
training run, use `--run_name <run>` with an optional checkpoint iteration
(e.g. `--checkpoint 1700`). Without either option, the exporter uses the latest
checkpoint for the task.

The bundle carries the task, so the deploy helper does not need `--task`.
Stop any old deploy session before relaunching. For the signed waveform policy,
select `go2osc` at export; its hardware approval and joint limit checks still
apply.
