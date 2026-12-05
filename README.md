# Installation

Clone the repo:

```git clone https://github.com/LampLighterLab/BigRedGym.git```

Then, enter the BigRedGym folder.

Create the venv using uv:

```uv sync --frozen```

Note: you will need to use the ```--frozen``` flag every time you run a python script in this repo when the optional VSim wheel or Unitree SDK checkout is absent. example: ```uv run --frozen scripts/train.py --task=go2trot  --device=cuda:0 --headless --max_iterations=300```

## VS Code debugger

After `uv sync --frozen`, open the repository folder in VS Code with the Microsoft
Python and Python Debugger extensions installed. Select **Train Go2 (viewer)** in
Run and Debug, then press **F5**.

The shared [.vscode/launch.json](.vscode/launch.json) selects `.venv/bin/python`
on Linux, `.venv/Scripts/python.exe` on Windows, and `.venv/bin/mjpython` on macOS.
Edit the single `args` list to change the task, device, environment count, or
other CLI options. macOS users who encounter the library-loading error should
apply the workaround below first.

## macOS

The [MuJoCo passive viewer](https://mujoco.readthedocs.io/en/stable/python.html#passive-viewer)
requires `mjpython` on macOS. Start with fewer environments than the Go2 trot
default of 4096 when running on CPU:

```sh
.venv/bin/mjpython scripts/train.py --task=go2trot --device=cpu --num_envs=16
```

If `mjpython` fails with `Library not loaded: @executable_path/../lib/libpython3.11.dylib`,
it is looking for uv's Python library relative to `.venv`. For this error, link
the existing library into `.venv/lib`, then rerun the command above:

```sh
ln -s "$(.venv/bin/python -c 'import sys; print(sys.base_prefix)')/lib/libpython3.11.dylib" .venv/lib/libpython3.11.dylib
```

This workaround is local to the virtual environment; repeat it if you recreate
`.venv` and encounter the error again.

For training without a viewer, use regular Python with `--headless`:

```sh
uv run --frozen scripts/train.py --task=go2trot --device=cpu --num_envs=16 --headless
```

# Training

To train, run ```scripts/train.py```:

```
uv run --frozen scripts/train.py --task=go2trot
```

Mandatory arguments:
```
--task: the name of your environment (go2, go2trot, mini_cheetah, etc)
```

Optional arguments:
```
--device: cpu or cuda:0 (nvidia gpu)
--backend: mujoco or vsim (most likely you will only use mujoco)
--num_envs: how many environments to run in parallel in training
--max_iterations: how many training iterations to run (typically 300-500 is sufficient for the go2)
--headless: disable the viewer window during training
--save_interval: override checkpoint interval in learning iterations
--seed: random seed for rng
--batch_size: override batch size from cfg
--experiment_name: Experiment folder under logs/ (default: task config value)
--run_name: Run label appended to the timestamp in the log folder and W&B name
--resume: Resume optimizer and model state from an existing run
--load_run: Run directory under logs/<experiment_name>/ (default: latest).
--checkpoint: Checkpoint iteration to resume (default: latest).
--original_cfg: Load environment and runner configs saved with the selected run.
```

For example, `--task go2trot --run_name tracking_trial` saves to
`logs/go2trot/<timestamp>_tracking_trial/` and uses `<timestamp>_tracking_trial`
as the W&B display name. Use `--experiment_name` to change the parent folder.

# Testing

To test your policy in simulation, run ```scripts/play.py```:

```
uv run --frozen scripts/play.py --task=go2trot
```

Mandatory arguments:
```
--task: the name of your environment (go2, go2trot, mini_cheetah, etc)
```

Optional arguments:
```
--device: cpu or cuda:0 (nvidia gpu)
--backend: mujoco or vsim (most likely you will only use mujoco)
--experiment_name: Override experiment_name (log dir is logs/<experiment_name>/...)
--load_run: Run directory under logs/<experiment_name>/ (default: latest).
--checkpoint: Checkpoint iteration to resume (default: latest).
--original_cfg: Load environment and runner configs saved with the selected run.
```

Go2Trot policies observe sine/cosine gait phase and phase frequency. To resume or
play an older checkpoint trained without these inputs, add `--original_cfg` to
use the configuration saved with that run.

The automated regression suite runs with `uv run --frozen python -m pytest -q`.
See [limitations and validation scope](genAI_skills/README_MUJOCO.md#limitations-and-validation-scope)
for what the retained tests cover.

# Note on AI-generated files
Some of the code has been worked on by an AI agent, in the case where code segments have been heavily edited by AI, the AI-generated files in [genAI_skills](genAI_skills/) may be of some value in understanding the code, especially [README_MUJOCO.md](genAI_skills/README_MUJOCO.md).

## Go2 jump provisional staff review

The robot-facing task is `go2jump`. From the repository root on a CUDA-capable Linux PC with Python 3.11 and uv:

```bash
uv sync --frozen --extra gpu
source .venv/bin/activate
python start_from_scratch_train.py
```

The default B recipe starts from random weights, uses seed 17 and 2,048 worlds, and completes 1,000 continuous PPO updates, saving every 100 under `logs/go2jump/`. **Select update 400 for provisional review.** It gave more consistent standing after Select than B1000. Use `--smoke` for ten CPU updates. The generic `scripts/train.py --task go2jump` has a 500-update default and permissive scheduling.

Use the run name printed by the launcher below. The stock exporter selects the highest numbered checkpoint in its input directory, so stage only update 400:

```bash
RUN='<run directory name under logs/go2jump>'
SRC="logs/go2jump/$RUN"
python -m scripts.evaluate_go2jump --load_run "$RUN" --checkpoint 400 --original_cfg --device cpu --seed 17 --protocol manual --heights .45 .50 --output manual.json
STAGE=$(mktemp -d logs/go2jump/review-400-XXXXXXXX)
cp -r "$SRC/files" "$SRC/branch_metadata.json" "$SRC/model_400.pt" "$STAGE/"
NAME="$(basename "$STAGE")"
python -m scripts.export_go2_policy --task go2jump --run_name "$NAME" --name "$NAME"
python -m scripts.verify_go2jump_bundle --bundle "logs/policies/$NAME" --run "$SRC" --checkpoint 400
```

The 47 actor inputs are body gyro (3), projected gravity (3), elapsed trigger time (1), latched height (1), joint position offsets (12), joint velocities (12), previous applied residual (12), phase sine/cosine (2) and frequency (1). Divide gyro by 0.3 and the joint triples by [1.0472, 2.53075, 0.94247], [2, 2, 4] and [0.2, 0.3, 0.3] respectively. Other divisors are 1. The 12 FL/FR/RL/RR hip/thigh/calf outputs scale by [0.2, 0.3, 0.3] rad per leg and add to [0, 0.75, −1.5] rad before mapping to Unitree order. B uses unfiltered actions at 100 Hz, 200 Hz simulation physics and 30/2 nominal PD in both domains. Staff must set `exp_moving_avg = False` in onboard `go2_deploy/deploy_config.py`, keep `ctrl_freq = 100` and both gain multipliers at 1. The bundle omits frequency and EMA. The stock loader discovers the `go2jump` subclass in `go2_deploy/custom_implementation/go2jump.py`.

For staff-supervised testing, follow the course wireless procedure with the verified bundle. Hold L1+R1 for one second to start or L2+R2 to stop the deployment process. Press A for custom control, release the mapped buttons and center the stick. Press and release Select to arm, then Start to trigger. Ly adjusts pending height; training covered 0.45 and 0.50 m. After touchdown, Select returns actor time to −1 and rearms the next jump. Use X for the course emergency stop. Select has no emergency-stop function. B400 under-reached both heights. In 16 paired simulation trials it held standing with Select at touchdown +0.20 s. Delaying Select to +0.50 s produced another flight in all 16; missing Select caused drift, zero sustained holds and seven safety stops. These timings describe simulation trials. Request staff review before physical jumping. [Course deployment](README_DEPLOY.md) · [Development branch](https://github.com/TieneSabor/BigRedGym/tree/rlee/final/dev/jump)

The v0.4 simulation comparisons use `python start_from_scratch_train.py --experiment R1` or `--experiment R2`. Both generate their bank locally at startup, train for 1,000 updates and evaluate from ordinary standing. R1 saves under `logs/go2jump_reference_init/`, R2 under `logs/go2jump_complete_reference/`. Both train at **80/2 with 95 ms EMA**. The robot adapter expects **30/2 without EMA**. The simulations exhibit unwanted subsequent flights and sensitivity to Select timing. Keep these checkpoints in simulation pending staff review.
