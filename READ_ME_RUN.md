# Go2Osc Phase 1 submission

## Train

Use task `go2osc` for **1,000 training iterations**. The task uses 64 environments
by default. For example:

```bash
uv run --frozen --extra gpu --no-dev scripts/train.py \
  --task go2osc --device cuda:0 --headless --max_iterations 1000
```

The run is saved under `logs/go2osc/<run>/`. Submit that run folder after
training, including its `model_*.pt` checkpoint and automatically saved
`files/gym/envs/go2/go2osc.py` and `go2osc_config.py` snapshots. The custom
deployment implementation does not pin a run or checkpoint; deployment selects
the latest saved run and checkpoint, or a run supplied explicitly.

## Custom implementation

Use `go2_deploy/custom_implementation/go2osc_custom.py`, which defines the
`CustomConfig` subclass for task `go2osc`. The actor has **61 observations**:
base angular velocity (3), projected gravity (3), commands (3), joint position
offsets (12), joint velocities (12), previous joint targets (12), phase sine
and cosine (8), phase frequency (4), and measured vertical foot force (4).
The custom observation sizes, scaling, and default joint positions are written
in that file directly, without importing the training environment or config.

The actor outputs **12 joint position offsets**. Training and deployment use
50 Hz control, kp=20, kd=0.5, no action smoothing, and oscillator frequencies
from 0–5 Hz. The four legs start 90° apart; training resamples a shared
frequency every 2 seconds, including exact 0 Hz. Forward commands are
0.3–0.7 m/s; lateral and yaw commands are zero. This policy uses measured
foot force as an input, so the deployment adapter computes it from the
`LowState.foot_force` readings.

The included force calibration is provisional: offsets `[12, 8, 11, 12]`
counts, a shared gain of 1.5994565 N/count, and assumed 15 kg mass. Its
channel-to-foot order has not been verified on the deployment robot.

## Check a trained run

```bash
uv run --frozen python scripts/play.py --task go2osc --backend mujoco \
  --device cpu --num_envs 1 --experiment_name go2osc \
  --load_run <run> --original_cfg

uv run --frozen python scripts/export_go2_policy.py \
  --task go2osc --name go2osc_phase1 --run_name <run>
```

The export command chooses the latest checkpoint within `<run>`. Physical
testing should follow the course staff's robot setup and safety procedure.
