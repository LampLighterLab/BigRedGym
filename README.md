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

## Go2 jump v0.5 for staff review

`go2jump_standing_reference` trains an operator-triggered jump from ordinary standing. From the repository root on a CUDA-capable Linux machine with Python 3.11 and uv:

```bash
uv sync --frozen --extra gpu
source .venv/bin/activate
python start_from_scratch_train.py
```

MuJoCo Warp is the default. VSim training support uses the licensed course
installation, which is available to course staff.

```bash
uv run --frozen --extra vsim --env-file .env.vsim python start_from_scratch_train.py --backend vsim
uv run --frozen --extra vsim --env-file .env.vsim python start_from_scratch_train.py --backend vsim --smoke cuda:0
```

Both backends use the same training recipe. Use the root launcher to reproduce
the complete curriculum. `scripts/play.py` runs inference from a checkpoint.
Reference resets use only the shared backend interface: `reset_state` commits
poses and velocities without advancing physics. Contact forces are consumed
only after the next normal `step`, not immediately after a masked reset.
Course staff still need to validate native VSim execution.

The default run uses seed 17, 2,048 worlds and 1,000 continuous PPO updates (about 18 minutes on an RTX 5090). Checkpoints are saved every 100 updates. The launcher regenerates the takeoff and elevated-landing reference bank at 30/2 for training only. Of ordinary starts, 25% receive no trigger; the remainder get a readiness-gated attempt after 0.3–3 s. Use the root launcher for this recipe.

To continue a launcher checkpoint to a target **total** of 1,000 updates:

```bash
python start_from_scratch_train.py --resume logs/<task>/<run>/model_500.pt --iterations 1000
```

Resume creates a new run directory and restores actor, critic, both optimizers
and iteration (including the reference-curriculum position). Use the same
experiment, backend, seed and world count as the original run; its adjacent
`branch_metadata.json` is required. This is not an exact uninterrupted replay:
simulation state, random streams, task counters and rollout storage restart.
Resumed `vitals.jsonl` iterations are segment-local; add
`resume.vitals_iteration_offset` from the new metadata to compare full curves.
The original run and checkpoint are left unchanged. Without `--resume`, training
still starts from scratch. `--iterations` accepts a positive non-smoke target
for every experiment.

**Scheduled readiness gate.** Deploy-aligned jump configs default to
`jump.scheduled_training_trigger = "ready_or_terminate"`. Both `scripts/train.py`
and `start_from_scratch_train.py` read this config: an unready robot terminates
with outcome 4 at its scheduled trigger time, rather than receiving a jump
command. Set the field to `"permissive"` to explicitly select historical behavior.
The root launcher records the selected value in `branch_metadata.json`; runtime
selector changes also update the environment config. Old saved configs lacking
the field retain permissive behavior. Interactive playback and manual triggers
are unaffected. The root launcher's reference-bank recipe is still separate
from generic training.

### Find and play your freshly trained policy

Run these commands from `BigRedGym/`. Playback loads a saved checkpoint from
`logs/<task>/<run>/`, not a bundled or exported policy. Find the run directory
printed by training (the completed launcher prints `Final checkpoint: ...`), or
list the available directories, newest modified first:

```bash
TASK=go2jump_standing_reference
ls -td logs/"$TASK"/*/
```

Choose the directory belonging to your training invocation. A name containing
`v05-V05-` is a full root-launcher run; `v05-V05-smoke-` is only a ten-update
smoke test. Do not assume the newest directory is the intended run if you also
ran smoke tests or other experiments. Set `RUN` to its folder name only (not
the full path), then list its saved checkpoints in numeric order:

```bash
RUN='<run directory name>'
ls -1 "logs/$TASK/$RUN"/model_*.pt | sort -V
```

For example, `model_200.pt` means checkpoint `200`. Use a checkpoint that exists:
an ongoing run may not have `model_1000.pt` yet, and `model_0.pt` is the initial,
untrained policy. Play your selected checkpoint with its saved configuration:

```bash
CHECKPOINT=200 # Replace with the saved iteration you want to play.
python -m scripts.play --task "$TASK" --experiment_name "$TASK" --original_cfg --load_run "$RUN" --checkpoint "$CHECKPOINT" --seed 17
```

Check the startup line `Loading model from: ...` to confirm the exact run and
checkpoint. Omitting `--checkpoint` (or using `--checkpoint -1`) selects the
highest numbered saved model in the named run. Playback loads the policy once
at startup; restart it to load newer checkpoints as training progresses.

For a completed 1,000-update run, playback, export and verification are:

```bash
TASK=go2jump_standing_reference
RUN='<run directory name>'
python -m scripts.play --task "$TASK" --experiment_name "$TASK" --original_cfg --load_run "$RUN" --checkpoint 1000 --seed 17
python -m scripts.export_go2_policy --task "$TASK" --run_name "$RUN" --name v05-1000
python -m scripts.verify_go2jump_bundle --bundle logs/policies/v05-1000 --run "logs/$TASK/$RUN" --checkpoint 1000 --check-local-settings
```

The stock exporter selects the highest numbered model in the named run. The verifier checks the exported actor against checkpoint 1000. MuJoCo CPU playback uses F8/F9 for height, F12 to arm/rearm and F10 to trigger. With the licensed course VSim environment installed, prefix the playback command with `uv run --frozen --extra vsim --env-file .env.vsim` and add `--backend vsim --device cuda:0`. Use J/L for height, R to arm/rearm and I to trigger. Native VSim playback remains unverified here.

**Deployment.** Use 30/2 PD on all joints, both gain multipliers 1, 100 Hz control and enabled 0.095 s action EMA. Simulation physics is 200 Hz. The bundle stores gains, observation layout, scaling and posture; onboard frequency and EMA come from `DeployConfig`. The 47 ordered actor inputs are gyro (3), projected gravity (3), elapsed trigger time (1), latched height (1), joint offsets (12), velocities (12), previously applied filtered residuals (12), phase sine/cosine (2) and frequency (1). Divide gyro by 0.3 and the joint triples by [1.0472, 2.53075, 0.94247], [2, 2, 4] and [0.2, 0.3, 0.3], respectively. The 12 hip/thigh/calf actions scale by [0.2, 0.3, 0.3] rad per leg (FL/FR/RL/RR) around [0, 0.75, −1.5] rad. [Custom implementation](go2_deploy/custom_implementation/go2jump.py) · [Course deployment](README_DEPLOY.md)

**Wireless controls.** Hold L1+R1 for one second to start the deployment process or L2+R2 to stop it. Press A for custom control, release mapped buttons and center the stick. Press and release Select to arm, then Start to jump. Ly adjusts the pending height (0.45–0.65 m; training commands were 0.45 and 0.50 m). Select after touchdown returns the actor to waiting and rearms it. X is the course emergency stop.

**Observed limits.** In eight held-out simulations across three waits and two commands, update 1000 produced 48/48 genuine first jumps, 36/48 first apexes within 3 cm, zero subsequent flights and zero physical safety stops. All eight 20-second no-trigger trials survived. With simulated Select after landing, 0/48 finished with two continuous seconds of stable standing. Height tracking remains weak. The benchmark warmed up at Kp 80 before switching to nominal 30 for policy control; manual playback initializes at 30. Physical performance and operator recovery require supervised staff review.
