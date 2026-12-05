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

## Go2 jump submission (v0.2)

The policy learns a single operator-triggered jump on flat ground. From the repository root on a CUDA-capable Linux training PC with Python 3.11 and uv, run

```bash
uv sync --frozen --extra gpu
source .venv/bin/activate
python start_from_scratch_train.py
```

The launcher trains the registered `go2jump` task for 1,000 continuous PPO updates with 2,048 worlds and seed 17. It starts from random weights, saves every 100 updates in one run directory, and prints the final checkpoint path and export command. Use `--smoke` (CPU) or `--smoke cuda:0` for ten continuous updates with four worlds. Generic `scripts/train.py --task go2jump` uses the aligned task with permissive scheduling and a 500-update default. Use the root launcher for v0.2.

The final checkpoint is `logs/go2jump/<RUN>/model_1000.pt`. Use the run directory printed by the launcher.

Interactive simulation: `python scripts/play.py --task go2jump --load_run "$RUN" --checkpoint 1000 --original_cfg --device cpu`. Focus the MuJoCo window. F8/F9 adjust the pending height; F12 arms/rearms; F10 triggers. The overlay shows physical Ready separately from software Armed. Rearming returns the actor timer to -1 without resetting the robot's physical state, like hardware Select; use it after touchdown to return to waiting behavior. It is not an emergency stop. Finished trials reset automatically and require arming again. Close the viewer to quit.

```bash
RUN='<final run directory name under logs/go2jump>'
test -f "logs/go2jump/$RUN/model_1000.pt"
python -m scripts.evaluate_go2jump --load_run "$RUN" --checkpoint 1000 --original_cfg --device cpu --seed 17 --protocol manual --heights .45 .50 .55 .60 .65 --output manual.json
python -m scripts.evaluate_go2jump --load_run "$RUN" --checkpoint 1000 --original_cfg --device cpu --seed 17 --protocol scheduled --output scheduled.json
python -m scripts.export_go2_policy --task go2jump --run_name "$RUN" --name go2jump-v02
```

Manual evaluation triggers once at 0.30 s. Scheduled evaluation uses the task's random delay, readiness gate and sampled goal. Compare first-flight scored apex, control-sampled whole-episode peak, drift, landing and recovery through first done. The stock exporter selects the highest-numbered checkpoint in the named run, update 1,000 for this recipe.

The actor reads 47 values in order: body gyro (3), projected gravity (3), elapsed trigger time (1), latched height (1), joint position offsets (12), joint velocity (12), previous EMA-filtered residual (12), phase sin/cos (2), frequency (1). Divide gyro by 0.3 and joint triples by [1.0472, 2.53075, 0.94247], [2, 2, 4] and [0.2, 0.3, 0.3] respectively. Other divisors are 1. The 12 canonical FL/FR/RL/RR hip/thigh/calf outputs scale by [0.2, 0.3, 0.3] rad per leg. The controller filters residuals at 100 Hz (95 ms EMA), adds [0, 0.75, −1.5] rad per leg and maps to Unitree order. Simulation uses 200 Hz physics and nominal PD 80/2. Deployment uses PD 30/2. Keep the onboard control frequency at 100 Hz, EMA enabled with a 0.095 s time constant, and both gain multipliers at 1.

For supervised testing, use the course wireless installation procedure with `logs/policies/go2jump-v02/`. The stock loader finds the `go2jump` subclass in `go2_deploy/custom_implementation/go2jump.py` and skips the abstract `custom_config.py`. [Course deployment](README_DEPLOY.md) · [Development branch](https://github.com/TieneSabor/BigRedGym/tree/rlee/final/dev/jump)

Hold L1+R1 for one second to start the installed policy and L2+R2 for one second to stop it. Press A for custom control, release the mapped buttons and center the height stick. Press and release Select to arm, then press Start to trigger. Ly adjusts the pending height (0.45–0.65 m). After touchdown, Select sets actor elapsed time to `-1`, returns the actor to waiting behavior and rearms the next jump. Select is not an emergency stop. The course emergency-stop button is X. In five nominal simulations at commands of 0.45–0.65 m, the first apex ranged from 0.489 to 0.495 m. Select after touchdown improved standing; all five missed-Select trials reached physical safety stops. Retraining may produce different behavior. Physical hardware operation is unverified. Please review the gain discrepancy and operator-dependent recovery before physical jumping.
