# Q2 — MuJoCo / vsim RL Training

RL training framework for legged robots. Physics backends:

- **MuJoCo CPU** — all platforms, including macOS
- **MuJoCo Warp** — NVIDIA GPU on Linux
- **vsim** — licensed NVIDIA GPU backend (`--backend vsim`)

## Quick Start

### Simulation-only intervention environment

For the intervention investigation/implementation, a separate Linux/NVIDIA uv
project lives in [`environments/simulation`](../environments/simulation/README.md).
It installs Q2 editable plus Warp, JAX/MJX, Optax, and MPPI without the missing
VSim wheel or Unitree checkout. From the product root, use
`uv sync --project environments/simulation --frozen` and the same `--project`
flag for runs. It has its own lock and `.venv`; it does not alter the root
environment. See its README for GPU validation and evidence limits.

### CORL artifact smoke example

The optional source submodule `thirdparty/CORL` contains a dependency-light IQL
example. It uses the existing Torch/NumPy environment and exports a synthetic
policy artifact that `scripts/check_corl_artifact.py` loads without importing
CORL, D4RL, or OpenAI Gym. See
[`docs/thirdparty/CORL/install.md`](../docs/thirdparty/CORL/install.md) for setup,
commands, artifact details, and unsupported paths. This validates updates and cross-project inference only;
robot-data training and robot-policy playback are not implemented by this smoke
example. Its dependencies require no changes to `pyproject.toml` or `uv.lock`.

### Fresh setup

The repository uses [uv](https://docs.astral.sh/uv/) exclusively for Python
and dependency management. `pyproject.toml` and `uv.lock` are the only package
and environment sources of truth.

Install uv on Linux or macOS:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
exec "$SHELL" -l
uv --version
```

If uv is already installed, update it first:

```bash
uv self update
```

`uv self update` works for uv's standalone installer. If uv was installed by
Homebrew or another package manager, update it through that package manager
instead.

Clone the repository and create the Python 3.11 environment:

```bash
git clone https://github.com/LampLighterLab/BigRedGym.git
cd BigRedGym
uv python install 3.11
uv venv --python 3.11
uv sync --frozen
```

The package currently requires Python 3.11, matching the optional vsim wheel
and the deployment environment.

`--frozen` is intentional for a MuJoCo-only clone. The universal lockfile also
records the optional, gitignored VSim wheel and Unitree SDK checkout; asking uv
to re-resolve or validate local sources requires those files. Use `--frozen`
with `uv sync` and `uv run` when optional sources are not installed.

Verify the installation:

```bash
uv run --frozen python -c "import mujoco, torch; print(mujoco.__version__, torch.__version__)"
uv run --frozen python -m pytest tests/unit_tests/ -q
```

Bare pytest targets the supported unit and MuJoCo CPU gate configured in
`pyproject.toml`; Warp and VSim groups are selected explicitly.

### Linux GPU setup

First verify that the NVIDIA driver is visible:

```bash
nvidia-smi
```

Then install the declared GPU extra and verify CUDA:

```bash
uv sync --frozen --extra gpu
uv run --frozen python -c "import torch, mujoco_warp; print(torch.cuda.is_available())"
```

The final command must print `True`. MuJoCo Warp cannot work around a missing
or inaccessible NVIDIA driver. GPU training is headless:

```bash
uv run --frozen scripts/train.py --task mini_cheetah --device cuda:0 \
    --num_envs 4096 --headless
```

### Go2 CPU visualization

Go2 and Go2Trot's MuJoCo CPU viewer renders collision shapes by default
(`asset.mujoco_visual_model = None`). No VSim checkout or external mesh assets
are needed.

Detailed meshes remain optional: set `asset.mujoco_visual_model` to
`"{GYM_ROOT_DIR}/thirdparty/vlearn/assets/go2/go2.xml"` in the Go2 config if
you have that XML and its sibling `assets/*.obj` files. Only meshes and
material colors are imported; physics still comes from our URDF. Collision
shapes are hidden in viewer geometry group 3 when detailed meshes are enabled.
Headless MuJoCo CPU and Warp do not load these optional visuals.

When using an older saved config with `--original_cfg`, set its
`asset.mujoco_visual_model` to `None` to render collision shapes without the
external assets.

### Optional vsim setup

vsim is a closed-source, node-locked backend. Its wheel requires Linux x86_64
and Python 3.11, plus an NVIDIA GPU, the system `libczmq4` package, and vendor
files that cannot be committed to this repository.

Place these files under `thirdparty/vlearn/` as described in
[`thirdparty/README.md`](../thirdparty/README.md):

- `vlearn-0.3.15+cu130-cp311-cp311-linux_x86_64.whl`
- `License.key`
- `TurboActivate.dat`

The selected wheel targets CUDA 13.0, matching the locked Linux PyTorch build.
Keep the vendor wheel local; its path and hash are recorded in `pyproject.toml`
and `uv.lock`.

Install the VSim extra from the repository root:

```bash
uv sync --frozen --extra vsim
```

Activate the license after the first install. Repeat this step whenever you
replace or renew `License.key`. The activation requires internet access:

```bash
# Run from the repository root.
(
  cd thirdparty/vlearn
  LD_LIBRARY_PATH=../../.venv/lib/python3.11/site-packages/vlearn/lib \
  VL_WORKING_DIRECTORY="$PWD" \
  VL_TURBO_ACTIVATE_PATH="$PWD/TurboActivate.dat" \
  VL_LICENSE_KEY_PATH="$PWD/License.key" \
  ../../.venv/bin/python -c \
    'import vlearn as v; v.create_gym(with_render=False, with_window=False); v.delete_gym(); print("vsim activation probe succeeded")'
)
```

The final line should be `vsim activation probe succeeded`. This checks engine
activation only. VSim backend code, its optional extra, and marked tests remain;
the local test launcher and support workflow are deferred. See
[limitations and validation scope](#limitations-and-validation-scope).

Run VSim commands from the repository root with `.env.vsim`:

```bash
uv run --frozen --extra vsim --env-file .env.vsim scripts/train.py --task mini_cheetah \
    --backend vsim --device cuda:0 --num_envs 4096 --headless
```

Never commit the wheel, license files, or activation data.

Go2 and Go2Trot's VSim backend uses the SDK repository's visual meshes from
`thirdparty/vlearn/assets/go2/assets/` (the `*.obj` files). Keep that directory
from the SDK checkout, along with `assets/licenses/go2-LICENSE.txt`. If your
SDK is elsewhere, set `asset.vsim_visual_mesh_dir` in the Go2 config to its
`assets/go2/assets` directory. The wheel alone does not include these meshes.
VSim substitutes these visuals before converting our URDF; joints, collisions,
and inertias still come from our robot, not the vendor's `go2_og.vsim`.

### Optional Unitree Go2 deployment setup

Training and simulation do not require the Unitree SDK. On Linux, hardware
deployment uses the `unitree_sdk` extra and a pinned editable checkout of the
official SDK. The checkout preserves native CRC libraries missing from upstream
wheels; its Python dependencies are locked normally.

Fetch the SDK, then build native Cyclone DDS 0.10.2 and export
`CYCLONEDDS_HOME` using [`README_DEPLOY.md`](../README_DEPLOY.md):

```bash
uv run --frozen python scripts/fetch_unitree_sdk.py
# Build Cyclone DDS and export CYCLONEDDS_HOME as described in README_DEPLOY.md.
uv sync --frozen --extra unitree_sdk
uv run --frozen --extra unitree_sdk python -m pytest -q -m unitree
```

The tests do not connect to a robot. Use `--extra unitree_sdk` on deployment
commands as well; a default sync removes optional packages. `--frozen` also
allows deployment-only machines to install without the local VSim wheel.

### Train

```bash
# Pendulum (fixed-base, 1 DOF) — with GUI viewer
uv run --frozen scripts/train.py --task pendulum --device cpu --num_envs 256

# Mini Cheetah (floating-base, 12 DOFs) — with GUI viewer
uv run --frozen scripts/train.py --task mini_cheetah --device cpu --num_envs 64

# Headless (no viewer window)
uv run --frozen scripts/train.py --task pendulum --device cpu --num_envs 256 --headless

# GPU training (Linux only, requires mujoco-warp)
uv run --frozen scripts/train.py --task mini_cheetah --device cuda:0 --num_envs 4096 --headless
```

Training follows the task's domain-randomization config exactly. There is no
training CLI override: physical DR changes native backend topology and should
be an explicit, reviewable part of the environment definition. Historical
campaign drivers have been retired.

The config makes each axis's sampling cadence explicit:

```python
class domain_randomization:
    class startup:
        # One fixed physical identity per parallel environment.
        contact_friction_range = [0.5, 1.0]
        link_mass_scale_range = [0.9, 1.1]

    class episode:
        # Bound task tensors, resampled whenever an environment resets.
        scale_ranges = {
            "p_gains": [0.9, 1.1],
            "d_gains": [0.9, 1.1],
        }
```

Startup axes still span the configured distribution across all parallel
environments; they simply stay fixed for the lifetime of the task. This avoids
reapplying physical model properties during the frequent asynchronous resets.
Set a startup range to `None`, or omit an episodic target from `scale_ranges`,
to disable it. The task explicitly binds the allowed episodic tensors; the DR
object then owns their nominal copies and current scales. This keeps nominal
DR state out of the environment and prevents config strings from reaching
arbitrary task attributes.

The current startup API still accepts environment indices. Its proposed
full-batch simplification is unimplemented and separate from episodic mask-based
resets; see [limitations and validation scope](#limitations-and-validation-scope).

### Resume or play with the saved configuration

Each training run stores its Python configuration sources below
`logs/<experiment>/<run>/files/`. Pass `--original_cfg` to reconstruct the
environment and runner configs from that snapshot instead of using the current
task configs:

```bash
# Continue a run with the configuration that created it.
uv run --frozen scripts/train.py --task mini_cheetah_ref --resume \
    --load_run Jul28_21-18-57_ --checkpoint 500 --original_cfg --headless

# Play a checkpoint with its saved configuration.
uv run --frozen scripts/play.py --task mini_cheetah_ref \
    --load_run Jul28_21-18-57_ --checkpoint 500 --original_cfg
```

The experiment defaults to the task's current `experiment_name`; use
`--experiment_name` when the run is under a different log root. Omitting
`--load_run` selects the latest run in that experiment. Explicit CLI settings,
such as `--num_envs`, `--seed`, or `--max_iterations`, are applied after the
saved configs are loaded.

### Intervened height-Q playback

`scripts/play_height_q.py` plays one frozen PPO actor with the original
unprivileged height-Q artifact on MuJoCo CPU. It takes eight stochastic policy
draws per control step and executes either the highest-Q draw (`--mode maxq`)
or the first draw with `Q >= c`, falling back to max-Q (`--mode rejection
--threshold c`). The policy mean is not a candidate. The checkpoint hash, task
config fingerprint, actor observation/action contract, noise, scales, and
normalization flags must match the artifact before the simulator is built.

```bash
# Default max-Q intervention, one CPU environment.
uv run --frozen python scripts/play_height_q.py \
  --task go2trot \
  --artifact /tmp/opencode/height-q-exp-20261110-final-0p05-fair-v1/100pct \
  --checkpoint logs/go2trot/Nov10_10-36-22_gpu-final-600-trot-hist-20261110/model_600.pt

# Threshold rejection with a finite threshold.
uv run --frozen python scripts/play_height_q.py \
  --task go2trot --artifact <artifact> --mode rejection --threshold -1.776

# Finite CPU headless wiring smoke.
uv run --frozen python scripts/play_height_q.py \
  --task go2trot --artifact <artifact> --mode maxq \
  --device cpu --headless --steps 5 --seed 0
```

Playback starts at zero commands. `I/K` are forward/back, `J/L` strafe,
`N/M` yaw, and `R` performs the normal task reset. Commands are held until the
next key event; task command resampling is disabled for this process only.
`R` and every enabled auto-reset zero commands before the next policy action.
`--auto_reset off` is the default and leaves a fallen or timed-out robot in the
simulator; `termination`, `timeout`, and `both` optionally use the normal task
reset path. The task timeout, push disturbances, observation noise, and camera
come from the selected task config. `--no-push_robots` is a playback-only
escape hatch. `--device cuda`, `--backend vsim`, and `--num_envs` other than one
are rejected; Warp/VSim/hardware playback is not implemented.

The headless command proves wiring and artifact identity only. It does not
establish Q accuracy, policy improvement, or manual viewer behavior. Validate
the viewer, keys, zero command hold, resets, and terminal interaction by hand.

The MuJoCo CPU viewer paces simulation to real time by default: one simulated
second takes at least one wall-clock second, including policy and rendering
work. It accounts for all physics substeps between frames and resumes without
fast catch-up after a slow frame. No playback flag is needed. Headless runs
remain unrestricted; backend callers can opt out with
`render(sync_frame_time=False)`. This changes wall-clock pacing, not the physics
timestep or control frequency. Workloads slower than real time remain slower.

Only the saved config modules and their saved config dependencies are loaded.
The current task implementation, learning stack, and selected physics backend
remain active. This makes the option suitable for recent compatible runs while
allowing old snapshots to fail clearly when their config contract is no longer
supported. Saved configs are Python code, so use `--original_cfg` only with
trusted run directories. Without `--resume`, `train.py --original_cfg` starts a
new run from the saved configuration rather than loading model state. New
training runs carry the original config snapshot forward under
`files/original_cfg/`, so another resume does not silently substitute the
then-current task config.

### Test

```bash
uv run --frozen python -m pytest -q
uv run --frozen python -m pytest gym -q
uv run --frozen python -m pytest learning -q
```

The default suite covers portable correctness contracts; it does not contain a
PPO update/checkpoint or pendulum-control smoke test. Warp, licensed VSim, and
Unitree SDK tests are outside the default gate. See the
[test catalog](../tests/TEST_CATALOG.md) for retained coverage and
[limitations and validation scope](#limitations-and-validation-scope) for
remaining gaps and optional-backend support.

### W&B logging

Use `--run_name tracking_trial` to label an individual training run. With
`--task go2trot`, the log directory is
`logs/go2trot/<timestamp>_tracking_trial/` and the W&B display name is
`<timestamp>_tracking_trial`. `--experiment_name` changes the parent experiment
folder under `logs/`; `--run_name` changes the new run's label, including when
resuming with `--original_cfg`. Omitting either option keeps its config value.

Ordinary W&B logging remains supported. Copy the template
[`user/wandb_config_default.json`](../user/wandb_config_default.json) to the local
`user/wandb_config.json` and set `entity` and `project`, or provide
`--wandb_entity` and `--wandb_project` to `scripts/train.py`. The CLI values
override the local configuration. W&B is enabled only when both names are set
and `--disable_wandb` is absent; authentication uses the normal local W&B setup.
Do not put credentials in the template. Orphaned sweep examples and historical
campaign launchers are no longer maintained workflows.

## Limitations and validation scope

`go2jump` has CPU/Warp task and real CPU GUI wiring checks, not a demonstrated
working jump controller. Its initial 100-iteration baseline obtained no height or
landing bonuses, and nominal checkpoint evaluation found no successful jump.
See [jump training and interactive playback](#jump-training-and-interactive-playback)
and the linked study report for readiness failures, event-detector boundaries,
the corrected viewer teardown, and deferred reward scope.

Prediction consumers can request an owned static model description with
`describe_prediction_model()`. Warp additionally provides
`capture_prediction_state(env_ids)` for nonsleeping Euler worlds. Snapshots
contain selected native integration inputs and realized friction/mass/inertia
parameters (including derived mass constants), on the backend device. Static
model descriptions alone do not contain per-world randomization. These native
records are distinct from canonical task observations and omit task history,
PD settings, and random-generator state. The snapshot tests establish a narrow
one-step native consumer check, not complete task prediction or bitwise replay.

The historical `evaluate_height_q_batched.py --insert_step` results do not
establish fixed-state variance/ranking precision: prefix states vary between
repetitions, candidates are reset-centered, and task restore clamps qpos and
omits history/domain state. Its prior noise-ceiling and averaged-first-reward
claims are superseded. `evaluate_height_q_variance.py` is the isolated replacement
experiment, with native integration/task/domain snapshots, paired continuation
noise, raw binary rewards and empirical repeated-batch statistics. Its native
one-step restoration/replication gates must pass before scientific execution;
neither buffer equality nor one-step agreement proves bitwise long-rollout fidelity.

The corrected 128-state × 8-candidate experiment passed native one-step gates
and completed eight independent 16-return batches. Pair-ranking repeatability
between batches was only 0.518, so 16-return estimates remain unstable even
with fixed states and paired noise. Captured native joint-limit penetration
(six positions across five states, max .210443 rad) was preserved without
clamping. See `docs/offline_height_q.md` and the archived replay/relabel plan for
raw artifacts, commands, variance definitions and the separate tail uncertainty.

`scripts/extend_height_q_variance.py` reindexes that saved 1024-world snapshot
to eight seed lanes × sixteen randomly selected original states × eight original
candidates. It gates complete inventory mapping, one-step replication/restoration
and native command/push pairing before collecting more independent 64-return
batches. This remains an experimental nonsleeping Go2Trot/Warp adapter; selected
state coverage and approximate batch-bootstrap uncertainty are distinct from
the original full-state summary. See the offline-height-Q documentation for its
benchmark/resume CLI and matched regrouping analysis.

`scripts/evaluate_height_q_persistent.py` applies both frozen critics at every
decision to choose among eight fresh samples of the same frozen policy, and is
the first positive intervention result recorded for this plan: paired H500
height-band return improved by +1.72 (original critic) and +1.11 (eval-distribution
critic) over 128 fixed k=100 states × 1024 executions, with better band occupancy
but slightly higher fall rate and slightly worse velocity/yaw tracking. Treat this
as a **policy intervention** at those states only, not policy improvement in the
theorem sense: Q was fit for the nominal policy, persistent deviations invalidate
its Bellman targets, and no `Q^pi` or transfer claim follows. Selected indices are
near-uniform, which is the exchangeability prediction and does not show that the
executed actions follow the nominal distribution; no same-bias/no-information
control was run. Execution-level intervals, state-cluster intervals, the
asymmetric survivor tail bound and the paired truncation interval are reported
separately; see the plan's persistent-intervention section and report.

Floating-base tasks use a flat ground plane. Heightfields, triangle-mesh terrain,
and projectile support are not implemented; MuJoCo fixed-base tasks disable
contacts. Startup friction and mass/inertia randomization remain fixed for each
environment's lifetime. The startup API still takes environment indices:
**full-batch startup DR remains unimplemented**. This is separate from the
implemented episodic reset-mask and atomic state-reset behavior.

Native backend, state/reset, task, and focused learning-code tests remain. Hosted
CI runs the portable and colocated suites, Ruff, and a package build; it has no
PPO update/checkpoint or pendulum-control smoke test. Passing native physics or
configuration tests does not establish policy learning quality or checkpoint
resume correctness. Independent storage/GAE, timeout handling, and normalizer
update/freeze/save/load coverage remain areas for review. Deployment utility
tests use synthetic messages and check static-posture offsets, unrestricted
position targets, and the active gait-frequency observation. The
simulation/deployment observation-parity test has been removed; these utility
checks do not establish hardware behavior or checkpoint compatibility.

VSim backend code, its optional dependency extra, and marked tests remain, but
the local test launcher and support workflow are deferred. Hosted CI does not
run VSim, MuJoCo Warp, or Unitree integration. Optional vendor installation and
activation instructions describe prerequisites; they do not establish current
backend validation. Record which optional checks actually executed.

The Go2 visual-mesh replacement has portable XML tests for preserved physical
properties and link-local visual frames, including preprocessing before conversion.
Those tests use a stand-in converter; they do not establish native VSim import
or rendering correctness.

Go2Trot has a focused performance gate in `scripts/evaluate_go2trot.py`:

```bash
uv run --frozen --extra vsim --env-file .env.vsim scripts/evaluate_go2trot.py \
  --backend vsim --device cuda:0 --load_run RUN --checkpoint 550 \
  --original_cfg --output logs/go2trot-performance.json --check
```

It evaluates deterministic actions on flat ground with no pushes or domain
randomization, using ten fixed velocity commands (m/s and rad/s), each at gait
frequencies of 1, 2, and 3 Hz. Four replicas per case run for eight seconds; the
first two seconds are excluded from steady-state metrics. Failures remain in
the survival denominator and are never reset into successful episodes. JSON
records checkpoint hash, source revision/worktree status, resolved configs,
commands, gait frequencies, bounds, and every case's result. `--check` fails
if any case misses a bound. This is an explicit local learning-quality check;
hosted CI tests its metric definitions with synthetic counterexamples and does
not train or download a checkpoint.

The gate measures planar velocity RMSE, yaw-rate RMSE, target/velocity jitter
above 10 Hz (beyond the first three gait harmonics), target clipping, swing-phase
load, total foot support relative to body weight, contact duty, and each foot's
load share over complete oscillator strides.
Consecutive target changes and joint acceleration are also reported; they
include legitimate stride motion, so they are not themselves jitter gates. Equal
whole-run averages cannot hide alternating overloaded strides. Bounds are
initial engineering acceptance criteria, not guarantees for hardware or other
backends. Old policies need their saved observation/action scaling; changing
action scales at playback changes the controller. Config snapshots predating
the current backend config schema may require migration before evaluation.

Go2Trot now uses its sinusoidal gait reference only in `reference_traj`, a
joint-position tracking reward with weight 3.0 and the same squared-exponential
plus absolute-error form as MiniCheetahRef. PD targets are policy offsets from
the static nominal posture (hip 0, thigh 0.96, calf -1.36 radians). Reference
tracking stays active at zero commands, consistent with the existing trot
contact rewards. Phase observations and frequency remain available to the
policy. This changes action and joint-observation semantics: train a fresh
policy. Loading an old config alone does not restore the previous controller's
additive gait reference. Learning quality for this formulation is unvalidated.
The deployment utilities use the same static-posture action convention, without
an additive gait reference or position-target clipping. Their frequency
observation reads the active controller frequency used by the phase clock.
Hardware validation of this formulation remains outstanding.

The earlier additive-reference tuning checkpoint is provisional: reduced
residual action scales,
revised action-rate and yaw-tracking rewards, and revised command sampling
improve some fixed-command cases, but
turning, fast tracking, and jitter still miss acceptance bounds. Observation
scaling and the phase observations remain unchanged. The action-scale increase
dates to commit `23c5465`; the later config refactors preserved those values.

VSim contact sensors now explicitly request `LOCAL` before rotating forces by
the link orientation. Applying that rotation to `ENVIRONMENT` results gave
incorrect world forces, corrupting gait rewards and load metrics. The native
standing-Go2 regression checks gravity balance at four yaw angles and fails
with the previous frame selection. Policies from the tuning trials were trained
before this fix; their corrected-force evaluations do not establish successful
learning with the repaired reward signal. Retraining remains necessary. Older
reports from before the fix are invalid evidence for contact-load quality.

General-purpose policy comparison reports, benchmark/profile tools, and
their analysis helpers are no longer included. Training, playback,
`--original_cfg`, and ordinary W&B logging remain available. The retired pendulum
calibration failed its learning threshold; its removal supplies no passing
learning-quality evidence. Historical reports were generated, ignored artifacts
and are not guaranteed to exist in a checkout.

Offline replay and fixed-policy height Q are opt-in and independent of PPO
storage. Snapshot, relabel, FQE-target, artifact, and finite-rollout-tail tests
are analytic or fixture-based. The one-iteration CPU smoke verifies the software
path, not Q accuracy or policy quality. Observation-only Q can be biased by
unobserved physical state, collecting behavior policy coverage is finite, and
the validated-domain report only establishes what was actually tested. MPPI,
repeated intervention, other reward channels, bound conditioning, and
finite-horizon Q remain unvalidated. See
[offline replay and fixed-policy height Q](../docs/offline_height_q.md).

## Notes

**NaN rewards at startup:** reward logging averages over completed episodes.
Until the first episode finishes, all reward values show `nan` — this is
expected and not an error.

## CLI Reference

```
uv run --frozen scripts/train.py [OPTIONS]

  --task TEXT          Task name (required). See "Available Tasks" below.
  --device TEXT        "cpu" or "cuda:0" (default: cpu)
  --num_envs INT      Number of parallel environments (default: from task config)
  --max_iterations INT Training iterations (default: from task config)
  --seed INT          Random seed
  --experiment_name TEXT Experiment folder under logs/ (default: task config)
  --run_name TEXT      Run label appended to the timestamp in logs and W&B
  --resume            Resume model and optimizer state
  --load_run TEXT     Run directory below the selected experiment
  --checkpoint INT    Checkpoint iteration (default: latest)
  --original_cfg      Load environment and runner configs from the selected run
  --headless          Disable GUI viewer
  --disable_wandb     Disable configured Weights & Biases logging
```

## Available Tasks

| Task | Robot | Type | DOFs |
|------|-------|------|------|
| `pendulum` | Pendulum | Fixed-base | 1 |
| `cartpole` | Cart-pole | Fixed-base | 2 |
| `mini_cheetah` | MIT Mini Cheetah | Floating-base | 12 |
| `mini_cheetah_ref` | Mini Cheetah (ref tracking) | Floating-base | 12 |
| `mini_cheetah_osc` | Mini Cheetah (oscillator) | Floating-base | 12 |
| `go2` | Unitree Go2 | Floating-base | 12 |
| `go2trot` | Unitree Go2 (trot based on clock) | Floating-base | 12 |
| `go2jump` | Unitree Go2 (triggered height-conditioned jump) | Floating-base | 12 |
| `humanoid` | MIT Humanoid | Floating-base | 30 |
| `humanoid_running` | Humanoid (running) | Floating-base | 30 |

## Jump training and interactive playback

**Current registration: deployment-aligned `deploy_v1`, not the historical
campaign below.** `go2jump` now selects `Go2JumpAlignedCfg` / runner: 100 Hz,
200 Hz physics, simulation gains **80/2** (explicit exception to deployment
30/2), 95 ms action EMA, previous-applied-residual input,
fixed 2 Hz oscillator and explicit operator rearm. A software command is
scheduled after 0.3 s plus a uniform 0–1 s wait, independently of physical
readiness; detectors remain reward/evaluation state. The registered geometry
is 2048 worlds × 32 steps, 65536 transitions; physical horizons 2.0/0.4 s derive
gamma 0.995/lambda 0.975. The aligned reward defaults are concave best-progress,
contact-and-velocity exit and valid-launch landing/recovery, launch weight 10.

**V31's fresh 1,000-update aligned PPO experiment is evaluated: takeoff is
present, but settling and qualified recovery remain unlearned.** Its budget is
exhausted; no automatic continuation is authorized. Offline interface parity
passes. The historical
**30/2** nominal script failed even standing; restored **80/2** maintains stance
and enables physical hops, but bounded scripts have not demonstrated the
0.65 m target with this EMA. User separately approved full-range policy learning
with the new settling objective despite that remaining capability uncertainty.
See [actual Exec V31](../docs/plans/supplements/jump_controller/EXEC_CONTINUED_4.md),
the [current alignment plan](../docs/plans/go2jump_deployment_contract_plan.md)
and [capability report](../docs/plans/supplements/go2jump_deployment_contract/REPORT.md).
Existing deployment code is unchanged and hardware remains blocked.
The [gain caution](../docs/notes/go2jump/deployment-contract.md) explicitly allows
different simulation/physical proportional gains for now: equal gain numbers do
not guarantee equal joint response time constants, and this exception is not
hardware validation or a full dynamics-parity claim.

`Go2JumpCfg` / `Go2JumpRunnerCfg` remain explicit `legacy_v1` regression profiles.
Saved configs missing the controller-contract field are rejected; old policies
are not certified compatible. The existing generic GUI's readiness-gated
trigger/world-reset workflow is historical, not a new manual-rearm client.
Repeated no-world-reset operator cycles are currently verified through the
task API and unchanged custom implementation, not claimed as GUI validation.

### Historical 50 Hz campaign recipes and evidence

`go2jump` targets peak **base-origin height above flat ground**, not rise from
stance or whole-body center-of-mass height. Initial targets span 0.45–0.65 m.
The actor has 47 inputs and the critic 51; the 12 residual joint-position actions
and independent trot-clock features are retained. Trot checkpoints cannot be
loaded directly. The following command records the original campaign recipe,
not permission to launch a new aligned run:

```bash
uv run --frozen scripts/train.py --task go2jump --device cuda:0 --headless \
  --num_envs 4096 --max_iterations 600 --run_name jump-initial-<unique-label>
```

This is a training recipe, not evidence that 600 iterations suffice. Training
uses supported settling, a randomized waiting period, then one automatic trigger
per episode. Before a trigger, elapsed time is -1 s; after it, elapsed time starts
at zero. The event uses confirmed flight, one first-flight apex score, sustained
four-foot landing, and a recovery interval. Deadlines prevent indefinite waiting
or failed jump attempts. Initial episode counters are not randomized for jump.

For the GUI, use MuJoCo **CPU**, one environment, and omit `--headless`:

```bash
uv run --frozen scripts/play.py --task go2jump --device cpu --num_envs 1 \
  --experiment_name go2jump --load_run <run-directory> --checkpoint <iteration>
```

The run argument is the directory name under `logs/go2jump/`, not a checkpoint
path. Interactive playback waits for an explicit trigger, unlike training.
Use **F8** to decrease pending height by 0.02 m, **F9** to increase it, and
**F10** to trigger when ready. These bindings were audited as unbound in MuJoCo
3.11.0; callbacks do not suppress built-in viewer shortcuts. The keycode-only
callback provides no release metadata, so no physical-key-press debounce
guarantee is made. Active/unready trigger attempts are rejected rather than queued
for a future trial.
Height changes select the next jump's goal; they never alter an active goal.
Completed/failed trials reset and rearm for repeated attempts. Follow the key
legend printed at startup; exact bindings and viewer compatibility are recorded
with playback verification in the [execution plan](../docs/plans/jump_controller_plan.md).

Initial rewards are peak accuracy, stable landing, tilt, horizontal drift,
post-touchdown motion, actuation regularization, and unsafe motion/contact.
After the unsuccessful initial experiment, the user approved dense launch
shaping: `jump_launch_velocity` weight 1.0 and `jump_launch_delay` weight 1.1.
The velocity score is squared, clipped upward speed divided by
`sqrt(2*9.81*max(goal_height-current_height, 0.001))`. Nonpositive remaining rise
earns zero velocity credit. The delay rate is -1 before its outer weight.
Both terms apply only after triggering while any foot supports the robot, pause
in unconfirmed airborne gaps, and permanently stop after confirmed flight or
event failure/deadline. They never restart on landing or rebound. Their combined
supported rate is always negative with these weights; tiny-hop exploitation
remains an experimental risk. They do not address pre-trigger readiness.

The next approved extension adds `jump_ready_progress` (weight 1.0) and
`jump_ready_completion` (weight 5.0). Progress pays only improvements in the
episode's best uninterrupted stable hold, normalized by 0.3 s. Completion pays
once on first readiness. Total generated readiness payment is bounded by 6.0
per episode; it is not a continuous standing reward. Both terms are discrete
payments with runner-dt compensation and stop once the event is triggered.
Current stability thresholds are unchanged, so even progress still requires
some samples satisfying all instantaneous stability conditions.

Direct lifetime counters are written under `task/metric_*` in `vitals.jsonl`
for progress units, readiness completions, stable samples, accepted triggers,
finished episodes and readiness deadlines. They survive environment resets and
are not divided by episode duration or averaged over the last 100 episodes.
They count generated events; ordinary reward masking on physical termination
can still reduce credited reward. Other tasks opt in through
`BaseTask.training_metric_names`, whose default is empty.

Impact and foot-slip rewards remain deferred. A no-takeoff event earns no achievement bonus;
the present reward design does not guarantee exploration of jumping.

Jump uses a symmetric nominal standing posture and **80/2** PD
stiffness/damping; the inherited 20/0.5 trot gains failed standing support in
the initial zero-action probe. This approved task-specific gain change does not
alter residual action units or routing. Training 50 Hz control with 200 Hz
physics improves event sampling; it does not establish contact-impact fidelity.
When resuming older saved configs, the new
`env.randomize_initial_episode_counters` field must be set explicitly (false for
jump, true for historical task behavior); training reports migration instructions
rather than silently substituting a default.

**Evidence boundary:** synthetic reward tests and short smoke training establish
wiring, not height accuracy or reliable landing. Short flight can be rejected if
flight confirmation misses ascent. CPU GUI controls require a real viewer trial;
headless tests do not establish shortcut coexistence. GPU policy quality and
CPU transfer must be measured separately. This task makes no hardware-safety,
VSim, or exact offline snapshot/replay guarantee.

The initial native X11 key probe exercised F8/F9/F10 and repeated trials with
panels shown and hidden, using zero residual support to isolate interaction.
An initial native exit crash was fixed by joining owned viewer threads before
interpreter teardown; both corrected probes exit cleanly. This establishes
keyboard/viewer wiring, not successful learned jumping. See the execution plan
for the retained failed evidence and current training measurements.

The initial approved 100-iteration Warp baseline did **not** learn the task:
neither achievement bonus was observed during training, and nominal checkpoint
evaluation produced zero scored apices/recovered landings across 48 trials per
backend. Many trials failed readiness. See the
[initial experiment report](../docs/plans/supplements/jump_controller/REPORT.md)
before extending training or treating this as a working jump policy. No deferred
reward has been added automatically in response to that failure.
The explicitly approved launch extension was subsequently trained for 100 fresh
iterations: evaluation again found zero scored apices/recovered landings, and
both launch terms were zero in every recorded training window. See the
[launch experiment report](../docs/plans/supplements/jump_controller/LAUNCH_REPORT.md)
for the suspected readiness/exposure bottleneck and evidence limits. Old saved
configs retain their selected run's reward set with `--original_cfg`; current
configs enable launch and readiness extensions. The evaluator records
their totals separately and rejects a partially configured pair. Comparing
reward totals under these two configs is not a policy-improvement measurement.

The readiness extension's approved 100-iteration trial generated partial
progress but recorded zero completed readiness holds or triggers during
stochastic training. Deterministic nominal acceptance increased to 29/48 Warp
and 34/48 CPU, still with no scored apex or recovered landing. See the
[readiness report](../docs/plans/supplements/jump_controller/READINESS_REPORT.md)
for raw counters, startup/averaging caveats and the remaining hard-predicate
bottleneck. This is not a validated jump policy.

The subsequently approved fresh 600-iteration run learned readiness without
changing rewards or relaxing the guard: the final 100 iterations generated
22,309 first-readiness completions and 18,766 triggers, versus zero in the first
100. Nominal deterministic checkpoint 600 accepted all 48/48 trials on each
backend, but produced no scored apex. One CPU recovered landing is not proof
of the requested height. See the
[600-iteration follow-up](../docs/plans/supplements/jump_controller/READINESS_600_REPORT.md).
The 100-iteration failure did not establish that readiness was unlearnable;
successful height-controlled jumping remains unvalidated.

A paired checkpoint-600 continuation compared readiness weights 1/5 versus
0.5/2.5 for 100 additional updates each, with model/optimizer state restored.
Both checkpoint-700 policies accepted all 96 nominal CPU/Warp trials but had
zero scored apices. Halving readiness reduced stochastic training triggers
without a consistent launch benefit; defaults remain 1/5. See the
[paired fine-tuning report](../docs/plans/supplements/jump_controller/FINETUNE_REPORT.md).

The follow-up linear launch-score ablation is recorded in the plan's
[Exec continuation](../docs/plans/supplements/jump_controller/EXEC_CONTINUED.md).
It keeps readiness weights 1/5 and changes only the supported launch score
from `q²` to `q`; the product default remains quadratic. Use the study launcher
with `--branch linear` and the metadata-aware study evaluator. Generic resume
from config snapshots alone does not recover this runtime-only reward choice.
Both forms are integrated as diagnostics so a larger selected linear reward
is not mistaken for more physical ascent.
The approved 100-update linear continuation increased logged launch credit
about 59-fold, but common-score/velocity comparisons were mixed and both policies
had zero scored apices across their 96 nominal CPU/Warp probes. Product defaults
remain quadratic and readiness 1/5; see Exec V9 for the setup and consequences.
The existing plan Exec entries retain the chronological training curriculum.

Exec V10 adds matched `--branch sigma_control` and `--branch sigma_reset`
continuations from checkpoint 600. The reset sets all twelve state-independent
action standard deviations to 0.05 **once after checkpoint restoration**, clears
only that Parameter's actor-optimizer state, and leaves it learnable thereafter.
There is no floor or fixed-noise phase; rewards and product defaults stay
unchanged. Metadata records per-action before/after values and state isolation.
Deterministic playback/evaluation uses mean actions, not these sampled sigmas.
Thus physical evaluation measures the learned policy, while training sigma
trajectories document actual exploration exposure.
The approved 100-update paired trial kept final mean sigma higher (.03263 versus
.02115), but reduced training triggers and produced zero scored apices in 96
final probes per arm. Final common quadratic launch scores were lower for reset
in all six backend/height cases; sampled upward maxima changed inconsistently.
This did not establish a launch benefit. Defaults remain unchanged; Exec V10
contains the complete setup, checks, trajectory and physical results.

Exec V11 tests launch coefficient 1 versus 10 with paired `--branch launch_control`
and `--branch launch_x10` checkpoint-600 continuations. Both retain quadratic
scoring and original checkpoint sigma; only the treatment reward coefficient
changes. Copied saved configs persist the coefficient for `--original_cfg`;
product defaults remain at 1. Compare raw integrated scores/physical launch
events rather than the mechanically rescaled weighted reward. The Exec entry
records the approved budget, actual artifacts, results and consequences.

V11's 100-update continuations showed 9.54x larger weighted launch credit but
4.6% lower coefficient-adjusted training credit. Final weight-10 policy had no
confirmed flight or scored apex in 96 CPU/Warp probes; both sampled supported
upward maxima and common quadratic scores were lower in all six height/backend
cases. Control had one lifecycle recovered landing, no eligible apex. This is
a single-seed null physical-benefit result, not proof all larger weights fail;
default launch coefficient remains 1. See actual setup/results in Exec V11.

Exec V12's opt-in `--branch launch_x100` reused that control and trained one
100-update checkpoint-600 treatment. Weighted launch credit rose 95.2x, but
coefficient-adjusted training credit was 4.8% lower. Final probes detected
7/96 flights versus control 1/96, yet no scored apex; sampled supported upward
velocity and raw quadratic launch score were lower in all six backend/height
cases. Lifecycle recovery is not height success. Defaults remain unchanged;
actual setup, hashes, tests and consequences are in Exec V12.

Exec V13 compares experiment-local `--branch delay_control` and `--branch delay_low`
continuations from checkpoint600: launch velocity coefficient1, delay1.1 versus.1,
quadratic score, readiness1/5 and original sigma. Copied saved configs persist the
coefficient; product defaults are unchanged. Compare unweighted physics-integrated
score and physical ascent rather than the mechanically reduced negative reward.
This ablation does not fix the observed contact-loss/landing-bonus shortcut.

The paired100-update V13 trial completed: lower delay increased accepted training
triggers10.4% and logged velocity reward4.8%, but both physical upward-velocity
maxima and unweighted quadratic scores were lower in all six backend/height cases.
Neither policy scored an apex in96 probes each. Two low-delay lifecycle recoveries
are not requested-height successes; no delay-default change is supported here.
Actual setups, artifacts and consequences are recorded in Exec V13.

Exec V14 compares `--branch exit_contact_velocity` (confirmed contact loss AND
ballistic body-upward-velocity threshold on the same physics sample) against
`--branch exit_velocity` (velocity threshold alone), reusing A-only control.
Both keep quadratic velocity coefficient1, delay1.1, readiness1/5 and checkpoint
sigma. The new runtime-only `launch_exit_mode` must be restored from study metadata;
generic saved configs alone do not encode it. Default remains legacy `contact`.
New modes continue launch shaping/delay through unsupported samples until the
selected exit latches or existing event lifecycle ends. Landing qualification is
unchanged and may still recover without threshold achievement; report
`launch_complete` independently. Actor observations still exclude base/COM
linear/vertical velocity; critic and task rewards may use privileged measurements.
Evaluator `launch_duration_s` is actual eligible integration exposure. Historical
`supported_launch_duration_s` is only an alias and includes unsupported intervals
in new modes. Do not equate differently masked score averages across exits;
use event counts and common active-trajectory physical velocity measurements.

The V14 paired100-update continuations reached neither velocity exit in any of
96probes each; reused A-only control also had no exits in its96probes. All288
accepted triggers, zero scored apices, no consistent physical velocity gain.
One A-and-B1 trial recovered landing without B1, demonstrating unchanged lifecycle
termination can precede launch achievement. Actual setup/results/consequences
are in Exec V14; default A-only selection and all coefficients remain unchanged.

V15 tests `landing_control` versus `landing_valid_launch`, both A-and-B1 launch
exit and unchanged coefficients/sigma. The treatment additionally requires
`launch_complete` before accumulating settled-landing hold, paying landing reward
or beginning successful recovery. Safety and existing deadlines remain active.
Its runtime `landing_qualification=valid_launch` must be restored from branch
metadata; legacy/default qualification remains `legacy`. Generic saved configs
alone do not carry this selector. The approved experiment uses300additional
updates per arm from checkpoint600 to900; setup/results belong to Exec V15.

Completed V15: qualification prevented unearned landing/recovery, with no such
payments in the treatment; legacy control still had one unqualified recovery.
Raw quadratic ascent scores improved in all six CPU/Warp height cases, while
sampled active upward maxima improved four of six. Neither arm achieved valid
launch or scored apex in96probes each. This is partial ascent-score progress,
not learned jumping; matched probes use one training seed. Full setup/trends,
physical metrics and consequences are in Exec V15. Defaults remain unchanged.

V16 uses `qualified_launch_control` / `qualified_launch_x10`: both require valid
launch for landing/recovery and simultaneous A-and-B1 launch exit. Only velocity
coefficient1/10 differs, with delay1.1, readiness1/5, quadratic score and original
checkpoint sigma fixed. Each independently resumes600 for300 additional updates
to900. These experiment-local weight overrides and runtime selectors persist in
branch artifacts; generic saved configs alone do not restore runtime selectors.
Compare unweighted ascent/physical metrics, not the mechanically rescaled reward.
Actual setup/results continue in
[`EXEC_CONTINUED_2.md`](../docs/plans/supplements/jump_controller/EXEC_CONTINUED_2.md).

Completed V16: both300-update ascent curves increased, but weight10 had lower
coefficient-adjusted training velocity rates in every100-update block and lower
final physical upward maxima/unweighted scores in all six backend/height cases.
Both policies accepted all96nominal probes and reached deadlines without confirmed
flight, valid launch or apex. This single-seed negative result does not establish
a physical limit or isolate why coordination failed; defaults remain unchanged.

For event-level study measurements (no automatic pass/fail thresholds):

```bash
uv run --frozen python docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run <run-directory> --checkpoint <iteration> --device cpu \
  --replicas 4 --seed 17 --output /tmp/opencode/jump-evaluation.json
```

Use `--device cuda:0` for a separate Warp measurement. The helper disables
domain randomization/pushes, matches initial task RNG seeds across heights,
counts failed-to-become-ready episodes in denominators, and retains final event
state before any reset. Without an eligible apex, height error is null, not zero.
Report final recovery success separately from an earlier landing latch.
The evaluator's physical velocity maxima are control-boundary samples, not
true physics-substep maxima; its launch score/exposure integrals use physics
substeps. Do not interpret a recovered landing without an eligible apex as
requested-height success.

## Architecture

```
SimBackend (ABC)
    ├── MuJocoWarpBackend   ← GPU (Linux + CUDA)
    ├── MuJocoCPUBackend    ← CPU (all platforms)
    └── VSimBackend         ← optional licensed GPU backend

BaseTask
    ├── FixedRobot          ← pendulum, cartpole
    └── LeggedRobot         ← mini_cheetah, humanoid
         └── ConcreteTask   ← rewards, observations
```

With `--backend mujoco` (the default), the backend is selected by `--device`:

- `cpu` → MuJocoCPUBackend (macOS always uses this)
- `cuda:0` → MuJocoWarpBackend

Use `--backend vsim --device cuda:0` to select the licensed VSim backend.

### MuJoCo configuration

Both MuJoCo backends read one `cfg.mujoco` section. Override individual fields
by inheriting the task's section:

```python
class MyGo2Cfg(Go2Cfg):
    class mujoco(Go2Cfg.mujoco):
        njmax = 300
        ccd_iterations = 75
```

The supported settings are `njmax` (Warp constraint-row capacity per world),
`ccd_iterations` (collision-detection iterations), `disableflags` (MuJoCo's
disable-bit mask), and `solref` (contact solver reference for all geometries).
Robot-specific defaults preserve each task's contact tuning. Simulation timing
still comes from `control.desired_sim_frequency`, not this section. VSim does
not consume these MuJoCo settings.

This replaces `mjspec_attributes`, `mjspec_option_attributes`, and
`mjspec_geom_attributes`. Configs must use the unified section; older saved
configs are not converted automatically.

## Canonical Robot Layout

Physics engines may compile a URDF's joints, links, motors, and sensors in
different orders. `RobotLayout` gives tasks one stable, engine-independent
order instead. Every supported backend validates its native model against the
layout during setup and builds the permutations needed at the backend
boundary. Tasks consequently always see:

- `dof_names`, DOF state tensors, reset values, and input torques in canonical
  full-DOF order;
- `body_names`, rigid-body states, and contact forces in canonical robot-body
  order, without a simulator world body; and
- actions routed through the canonical `actuated_dof_names` subset.

The layout also assigns exact names to semantic groups such as `feet`,
`front_left_leg`, or `wheel_joints`. Tasks resolve these groups to tensor
indices during initialization instead of relying on backend order, positional
slices, or naming substrings. See
[`gym/envs/base/robot_layout.py`](../gym/envs/base/robot_layout.py) for the
implementation and
[`gym/envs/mini_cheetah/mini_cheetah_config.py`](../gym/envs/mini_cheetah/mini_cheetah_config.py)
for a complete example.

### DOF and body groups

`dof_groups` and `body_groups` are dictionaries from a task-level concept to
an ordered list of exact canonical names:

- A DOF group collects joints that a task operates on together, such as one
  leg, all hip-abduction joints, an arm, or a set of wheels.
- A body group collects links used together for state, contact, reward, or
  termination logic, such as feet, hands, or other end effectors.

Groups are labels over the canonical lists, not another engine-specific
ordering. They do not need to cover every DOF or body, and groups may overlap.
The member order is preserved and is therefore significant when, for example,
matching a three-column reference trajectory to the hip, knee, and ankle of a
leg.

`RobotLayout` converts a group to indices in the canonical full-DOF or body
tensor:

```python
left_leg = layout.dof_group_indices("left_leg")  # (0, 1, 2)
feet = layout.body_group_indices("feet")  # (3, 6)

left_leg_position = dof_pos[:, left_leg]
foot_forces = contact_forces[:, feet, :]
```

Use `dof_group_indices()` for full-DOF tensors. If a task is indexing an
action or another actuator-only tensor, translate the group's names through
`actuated_dof_names` instead; the actuated subset may omit or reorder entries
from the full DOF list.

`LeggedRobot` specifically resolves `body_groups["feet"]` during
initialization and stores it as `feet_indices`. Foot contact rewards, foot
state, and evaluation metrics use those indices. Other group names have no
automatic behavior: a concrete task chooses how to consume them. Likewise,
body groups do not configure contact penalties or termination by themselves;
`asset.penalize_contacts_on` and `asset.terminate_after_contacts_on` remain
separate substring-matching settings.

### Defining a layout for a new robot

Place the robot URDF below `resources/robots/<robot>/`, using unique joint and
link names. Use `LeggedRobotCfg` for a floating base with ground contacts, or
`FixedRobotCfg` for a world-attached mechanism. Then define the policy-facing
order and semantics in the task's environment config:

```python
class MyRobotCfg(LeggedRobotCfg):
    class env(LeggedRobotCfg.env):
        num_actuators = 6

    class asset(LeggedRobotCfg.asset):
        file = "{GYM_ROOT_DIR}/resources/robots/my_robot/my_robot.urdf"
        penalize_contacts_on = ["lower_leg"]
        terminate_after_contacts_on = ["base"]

        class robot_layout:
            version = "my_robot_v1"
            dof_names = [
                "left_hip",
                "left_knee",
                "left_ankle",
                "right_hip",
                "right_knee",
                "right_ankle",
            ]
            actuated_dof_names = dof_names
            body_names = [
                "base",
                "left_upper_leg",
                "left_lower_leg",
                "left_foot",
                "right_upper_leg",
                "right_lower_leg",
                "right_foot",
            ]
            dof_groups = {
                "left_leg": dof_names[0:3],
                "right_leg": dof_names[3:6],
            }
            body_groups = {
                "feet": ["left_foot", "right_foot"],
            }
```

Follow these rules when defining it:

1. `dof_names` must contain every non-fixed URDF joint exactly once, and
   `body_names` must contain every URDF link exactly once. Their listed order
   becomes the public tensor order and may differ from the URDF or engine
   order.
2. `actuated_dof_names` is an ordered subset of `dof_names`; its length must
   equal `env.num_actuators`. Unactuated DOFs remain present in state and
   full-DOF torque tensors. When an explicit `robot_layout` exists, declare
   the actuated subset here rather than in `control.actuated_joint_names`.
3. Define task semantics as groups of exact names. Groups may overlap, but
   every member must exist in the corresponding canonical list. A
   `LeggedRobot` needs a `feet` body group; a `FixedRobot` does not.
4. Treat the canonical order as part of the policy/checkpoint interface. Keep
   it stable across asset changes and update `version` when deliberately
   changing its order or meaning.

For a simple robot without an explicit layout, Q2 falls back to URDF
declaration order, uses `control.actuated_joint_names` if supplied, and can
derive `feet` by matching `asset.foot_name`. Prefer an explicit layout once
ordering stability or named semantics matter.

No backend-specific layout code should be added for a new robot. After adding
the task class and configs, register all four declarations in
[`gym/envs/__init__.py`](../gym/envs/__init__.py): the task class, environment
config, runner config, and public task name. Add focused tests that:

- construct `RobotLayout.from_cfg()` and assert the canonical names and group
  indices;
- construct the task on MuJoCo CPU and assert the backend exposes that same
  canonical layout; and
- exercise any named actuator, reference-trajectory, end-effector, or contact
  routing used by the task.

Then run the normal gate and a short CPU smoke train before checking optional
GPU backends:

```bash
uv run --frozen python -m pytest -q
uv run --frozen scripts/train.py --task my_robot --backend mujoco \
    --device cpu --num_envs 8 --max_iterations 2 --headless --disable_wandb
```

## Platform Notes

### macOS (Apple Silicon / Intel)

Works out of the box with `--device cpu`. The CPU backend uses plain
`mujoco.mj_step` with one MjData per environment (Python loop).
Worlds are stepped serially; measure throughput for the task and environment
count you intend to use.

GPU training (`--device cuda:0`) is not available on macOS.

**GUI viewer on macOS:** MuJoCo's passive viewer requires `mjpython` (bundled
with the `mujoco` pip package) instead of the standard Python interpreter.
If `mjpython` cannot load the matching `libpython` dylib from uv's bundled
interpreter, create the venv using Homebrew's Python 3.11 instead:

```bash
brew install python@3.11   # if not already installed
uv venv --python "$(brew --prefix python@3.11)/bin/python3.11"
uv sync --frozen
.venv/bin/mjpython scripts/train.py --task mini_cheetah --device cpu --num_envs 64
```

Alternatively, use `--headless` to skip the viewer entirely (works with uv's default Python).

### Linux (CPU)

Same as macOS. Use `--device cpu`.

### Linux (GPU)

Requires the NVIDIA driver and the `gpu` extra (`uv sync --frozen --extra gpu`).
Use `--device cuda:0` for GPU-accelerated vectorized physics.
Measure throughput for the actual task and workload; performance depends on
environment count, contacts, solver configuration, and hardware.

The GUI viewer is not available with the Warp backend. Use `--headless`.

## Project Structure

```
Q2/
├── gym/
│   ├── envs/
│   │   ├── base/
│   │   │   ├── sim_backend.py           ← abstract backend interface
│   │   │   ├── robot_layout.py          ← canonical robot ordering and groups
│   │   │   ├── mujoco_backend_base.py   ← shared MuJoCo setup logic
│   │   │   ├── mujoco_cpu_backend.py    ← CPU backend (mj_step loop)
│   │   │   ├── mujoco_warp_backend.py   ← GPU backend (mujoco_warp)
│   │   │   ├── base_task.py             ← base task class
│   │   │   ├── fixed_robot.py           ← fixed-base robot task
│   │   │   └── legged_robot.py          ← floating-base robot task
│   │   ├── mini_cheetah/                ← mini cheetah tasks + configs
│   │   └── mit_humanoid/                ← humanoid tasks + configs
│   └── utils/
│       ├── task_registry.py             ← task registration + backend selection
│       └── torch_quat.py               ← pure-torch quaternion math
├── learning/                            ← RL algorithms, runners, storage
├── resources/robots/                    ← URDF files
├── scripts/
│   ├── train.py                         ← public training
│   ├── play.py                          ← interactive playback
│   └── fetch_unitree_sdk.py             ← optional hardware SDK setup
├── tests/unit_tests/                    ← automated regression gate
├── genAI_skills/                        ← developer guidance and validation scope
└── pyproject.toml
```
### Jump rollout-horizon study

The experiment-local launcher branches `rollout_control` and `rollout_long`
compare4096 worlds×16 control steps (.32s) with256 worlds×256 steps (5.12s).
Both retain65536 transitions/update, minibatch32768 and24gradient steps, qualified
landing/A∧B1/quadratic launch1/delay1.1/readiness1/5, and original checkpoint sigma.
The branches enforce300 additional updates from the pinned checkpoint600, ending
at900. Defaults and generic training are unchanged. `branch_metadata.json` records
actual collection geometry, including any small CPU prepare-only override.

Longer buffers do not reset or synchronize triggers, eliminate GAE attenuation,
or guarantee the complete event is within one buffer. Fewer worlds also change
concurrent diversity/RNG and GPU efficiency; assess equal transition budgets and
physical trajectories rather than update count or wall time alone. Actual setup,
verification and outcomes live in
[Exec V17](../docs/plans/supplements/jump_controller/EXEC_CONTINUED_2.md).

Completed V17: both arms accepted all96 nominal evaluation triggers but reached
deadlines without confirmed flight, valid launch or apex. Long-rollout sampled
upward velocity and unweighted launch score were lower in all six height/backend
cases despite more accepted training triggers. This single-seed geometry test did
not demonstrate a launch benefit; defaults remain unchanged. Reduced concurrent
diversity and unchanged gamma/lambda prevent treating it as proof that temporal
credit assignment is irrelevant.

### Jump concave launch-score study

Opt-in `concave_control` / `concave_launch` resume the same checkpoint600 with
quadratic x² / concave 2x-x² for x=clip(vz/v_required,0,1). Both use4096worlds×16
steps,300additional updates, qualified landing/A∧B1, launch1/delay1.1/readiness1/5
and original checkpoint sigma. Defaults remain quadratic. Runtime form/exit/
qualification are restored from branch metadata by the study evaluator; generic
saved config alone does not encode those selections. Common diagnostic integrals
include quadratic, linear and concave forms under the same physical gate.
Fixed intermediate checkpoint physical checks distinguish stronger ascent from
the mechanically larger small-velocity reward; final900 is prespecified. Actual
setup/results/consequences are in
[Exec V18](../docs/plans/supplements/jump_controller/EXEC_CONTINUED_2.md).

Completed V18: fixed checkpoint600/700/800/900 Warp trends show increasing sampled
upward velocity in both forms, not growing motion unique to concavity. Final
concave common quadratic score is higher in5/6height/backend cases, but sampled
peak velocity only2/6; both policies have zero valid launch/apex in96final probes
each. Training selected credit is not cross-form evidence. Single-seed/matched
nominal probes, not reliability estimates; defaults remain quadratic.

### Fresh qualified concave study

`docs/plans/supplements/jump_controller/train_fresh_concave.py` starts new
networks/optimizers at iteration zero, explicitly disables resume, and audits
initial sigma and empty optimizer state. V19 uses readiness weights1/5, concave
launch score, contact-and-velocity exit and valid-launch-qualified landing,
launch weights1/1.1, seed17/4096Warp worlds, 1000updates and checkpoint1000 as the
prespecified final evaluation. Default task selectors remain unchanged. Runtime
selectors are restored from branch metadata by the study evaluator, not from
saved configuration alone. Actual setup/results are in
[Exec V19](../docs/plans/supplements/jump_controller/EXEC_CONTINUED_2.md).

Completed V19: readiness became reliable and selected launch credit grew during
fresh training, but checkpoint1000 had zero flight/valid launch/apex/qualified
landing across96CPU/Warp probes. Mean per-world sampled upward maxima were
approximately .138–.139m/s Warp and .122–.124m/s CPU. Stronger integrated ascent
credit is not a takeoff; no matched fresh quadratic control or multi-seed
causal claim was established. Defaults remain unchanged.

V20 follows with `train_launch_followup.py`: `fresh_x10` starts new networks
with launch weight10; `continue` restores the pinned V19 checkpoint1000 with
weight1 for another1000 updates to checkpoint2000. Both retain the concave score,
qualified landing/exit and readiness settings. The launcher persists actual
reward overrides/selectors, verifies fresh or restored optimizer state, and
aligns the resumed adaptive LR scalar without resetting sigma. These are distinct
weight and duration questions, not matched continuation arms. A fixed budget is
used before assessing plateau; no automatic training extension. Actual results
belong in [Exec V20](../docs/plans/supplements/jump_controller/EXEC_CONTINUED_2.md).

Completed V20: fresh weight10 retained rising credit and larger sampled upward
maxima (.38–.46m/s among active replicas), but readiness accepted86/96 probes.
Unchanged weight1 continuation to2000 flattened/declined in logged launch credit,
with .16–.18m/s maxima and91/96 accepted. Neither had valid launch/apex/landing
in final CPU/Warp checks; all192 reached deadlines. These conditional sampled
maxima are not true physics extrema or requested-height success. One-seed,
different-history studies, no default promotion or automatic budget extension.

V21 adds `train_launch_followup.py --branch continue_x10`, pinning the V20
fresh-weight10 checkpoint1000 for1000 additional updates to2000. It restores
all four state dictionaries and saved weight10 without a sigma intervention;
runtime selectors, geometry and other weights remain unchanged. Physical
ascent/crouch coordination and100-update curves, not weighted credit alone,
decide progress. Setup/results: [Exec V21](../docs/plans/supplements/jump_controller/EXEC_CONTINUED_2.md).

V21's additional1000 updates raised sampled active upward-speed maxima from
.38–.46 to.58–.68m/s across the final height/backend probes. The final100-update
launch-credit window still grew3.8%, not a clear plateau; no valid launch or
qualified landing occurred. At.55m,200Hz first crouch dips deepened to39–44mm,
but3–8 asymmetric dips persisted and all-four thigh/calf flexion remained rare.
See actual Exec V21 for failed-readiness denominators, the one low apex in the
.65m probe, checkpoint provenance and evidence limitations. Defaults unchanged.

V22 uses `train_plateau_continuation.py` for a bounded weight10 continuation
from pinned checkpoint2000 to3000, then optionally4000. The operational plateau
rule compares the final200 logged launch-rate mean with the preceding200:
growth greater than5% permits one more1000-update stage. The launcher verifies
lineage/configs/restoration and recomputes eligibility before stage two; it cannot
start a stage at4000. This numerical reward rule is not proof of physical
convergence. Saved settings/selectors and sigma remain unchanged; actual decisions
and physical endpoint checks are in
[Exec V22](../docs/plans/supplements/jump_controller/EXEC_CONTINUED_3.md).

Completed V22: growth was5.18%at3000, permitting the approved final block;
9.15%at4000 still failed the operational plateau criterion, but the maximum
budget was exhausted and training stopped. Final sampled upward maxima rose to
.95–1.07m/s, all96nominal trials accepted, yet zero selected valid launches or
qualified landings. Force-flight/apex detections increased without requested-height
success. Setup, curves, actual decisions, physical checks and limitations are in
Exec V22; no defaults were promoted.

V23 separately authorizes at most three more1000-update blocks from pinned4000,
using `train_plateau_extension.py`. It retains the same200-window/5% rule and
unchanged training settings, revalidates prior-stage decisions and lineage before
continuation, and cannot start a stage at7000. This does not enlarge the historical
V22 budget. Actual decisions and endpoint physical checks are recorded in
[Exec V23](../docs/plans/supplements/jump_controller/EXEC_CONTINUED_3.md).

Completed V23: the first1000-update block reached5000 and met the operational
plateau criterion (last200mean1.142404 versus preceding2001.125682,+1.49%).
Training stopped; no6000/7000 blocks ran. Final sampled upward maxima increased
to1.00–1.12m/s, all96nominal probes accepted, but zero selected valid launches or
qualified landings.45first-apex detections remained below requested heights.
Physical progress does not negate the fixed reward stopping rule or prove a
physical ceiling. Actual curves, decisions and evidence limitations are in Exec
V23; no defaults promoted.

### Best-attained launch progress study

V24 compares two1000-update forks from5000, concave C(q)=2q−q² and unchanged
weight10/delay1.1/readiness1/5/A∧B1/qualified landing. Integrated control rewards
time occupancy; best-progress treatment pays only C(new historical best q) minus
C(previous best q). Equal or smaller repeated pulses cannot generate additional
credit. These are discrete progress payments, not dt-integrated rates: treatment
total generated velocity credit is at most10/event. Weight10 is not scale-
equivalent to the old rate. Delay/valid launch/deadline remain unchanged.
Runtime accounting is stored separately from form/exit/landing metadata; old
artifacts explicitly infer integrated accounting. No actor observation or product
default changes. Approved math is in
[Extra 3](../docs/plans/supplements/jump_controller/EXTRA_LAUNCH_PROGRESS.md);
actual setup/results/consequences in Exec V24, not merely selected reward curves.

Completed V24: best-progress had higher sampled upward maxima and common raw
quadratic scores in all six final CPU/Warp height cases, but neither policy
completed valid launch/qualified recovery. Treatment had two physical failures
among96 probes. A200Hz.55m replay verifies zero payment on non-record pulses,
yet every accepted trajectory still contains5–8 dips. Global upward peaks rose;
first-push/coordinated-crouch improvements were mixed and tilt increased. This
is partial ascent progress, not elimination of bobbing or reliable jumping.
Weight10 is not scale-equivalent across accounting modes; one training seed
does not isolate all optimization effects. Integrated defaults remain unchanged.

### Fresh best-progress study

V25 tests one fresh1000-update run, not a checkpoint continuation, using
`train_fresh_progress.py`. Retain launch10/delay1.1/readiness1/5 and concave/
contact_and_velocity/valid_launch/best_progress, original4096×16geometry and
fresh sigma/empty optimizers. Experiment-local copied configs and accounting
metadata must round-trip; product defaults remain unchanged. Final200 versus
prior200 selected-reward growth≤5% is the prespecified operational plateau
check, not a physical-limit claim or permission for automatic more training.
Inspect200Hz trigger-relative body/joint trajectories for repeated dips and
coordination independently of launch exit: insufficient velocity can prevent
exit without establishing wobbling. Actual setup/results are in Exec V25.

Completed fresh1000: final200 launch-reward mean grows78.6%, not plateaued.
Lowest .45m goal meets A∧B1 launch in31/32 CPU/Warp probes; higher goals do not,
and no stable landing/recovery occurs (73/96 physical failures). At .55m,200Hz
inspection shows coordinated four-leg extension and real flight, usually one
preflight dip rather than repeated prelaunch bobbing; repeated dips persist
mainly after touchdown. This is partial launch discovery, not safe jumping or
multi-seed robustness. Budget exhausted; defaults unchanged. Details and motion
limitations: [Exec V25](../docs/plans/supplements/jump_controller/EXEC_CONTINUED_3.md).

V26 resumes that fresh best-progress checkpoint1000 without tuning. Check every
1000additional updates; final200 versus preceding200 selected launch-reward
growth≤5% stops, otherwise at most3000additional updates/end4000. This is a new
bounded authorization, not reuse of earlier exhausted budgets. Preserve all
four checkpoint trees/sigma and align adaptive LR, saved weight10 and runtime
best-progress/concave/A∧B1/qualified-landing metadata. Endpoint CPU/Warp physical
checks distinguish improving launch from unsafe recovery; operational reward
plateau does not establish a physical cap. Actual setup/results: Exec V26.

V26 stopped after the first block at2000: final200 launch-reward mean3.0080
versus preceding2003.0976 (−2.89%). Fixed CPU/Warp probes achieved valid launch
32/32 at .45m and6/32 at .55m, none at .65m; sampled upward maxima≈1.64–1.71m/s.
No qualified landing/recovery in96trials (59physical failures,37deadlines).
Thus ascent improved despite the operational reward plateau; unused conditional
budget was not run. No new coordination replay or default promotion.

V27 separately authorizes continuation from2000 with checks on EVERY reward
component and total reward,1000updates/block,up to5000. For signed200-window
means P,L, flat means abs(L−P)/max(abs(P),abs(L),1e−5)≤.05; stop when all flat,
or at cap. Complete finite keys required; both improvement and deterioration
count as change. Zero landing is flat but not learned, and all-flat rewards
do not certify physical convergence. Unchanged settings/four-state restoration,
endpoint CPU/Warp evidence and actual decisions recorded in Exec V27.

V27 stopped at the5000budget cap, not an all-reward plateau. Only terminalunsafe
remained nonflat (11.97%lessnegative); launch and total were flat. Final96trials
all triggered: validlaunch32/32 at.45m,23/32 at.55m,0/32 at.65m; no qualified
landing/recovery,8physicalfailures and88deadlines. Sampled upward maxima were
1.78–1.88m/s. One seed/nominal replicas, not robust landing evidence; no defaults
promoted or automatic additional training. Full setup/results in Exec V27.

V28 is a separate authorization from checkpoint5000 for at most2000additional
updates, in1000-update blocks with exactly the same all-component/total rule.
`train_all_reward_extension.py` validates the pinned lineage and restores all
four checkpoint state trees without resetting sigma or changing rewards. It
recomputes actual parent windows before an optional second block;7000 is a hard
cap. Endpoint landing/re-jump diagnostics distinguish launch qualification from
quiet stable recovery. Actual setup/results:
[Exec V28](../docs/plans/supplements/jump_controller/EXEC_CONTINUED_4.md).

V28 stopped at7000 with every component and total within the prescribed5%
flatness threshold. All96final CPU/Warp trials accepted triggers; zero qualified
recoveries,6physical failures/90deadlines. A separate200Hz CPU.55m replay found
13/16qualified launches,11with later commanded pushes, and a longest eligible
quiet hold.025s versus required.200s. Launch credit/delay were zero after
qualification. Flat rewards therefore do not imply learned landing. Budget
exhausted; defaults unchanged. Full counts, caveats and provenance: Exec V28.

Discussion-only post-touchdown playback tests are recorded in
[Exec V29 and its report](../docs/plans/supplements/jump_controller/POST_TOUCHDOWN_INPUT_REPORT.md).
With checkpoint7000, temporarily replacing only the actor elapsed-time input
with−1 after first touchdown produced task-defined recovery in one CPU.55m
trial; the internal clock, rewards and weights were unchanged. A.65m trial
settled without later strong pushes but peaked.589m and remained launch-
unqualified. This intervention is **not implemented in product playback or
promoted as a default**; it is single-trial evidence, not a training/robustness
claim. The preceding audit found no positive postqualification payments for
later pushes, while prequalification retries remain reward-eligible.

### Post-touchdown stability progress

The aligned `go2jump` runner adds `jump_touchdown_stability` at weight 5,
retaining the full 0.45–0.65 m command range and all existing reward weights.
After an accepted event's confirmed flight and first touchdown, increments in
the best uninterrupted stable hold (capped at 0.20 s) earn at most 5 per event.
Stability uses the exact pre-trigger support/tilt/linear/angular-speed predicate.
The extra shaping does not require height-based launch qualification; the
existing landing-completion/recovery qualification remains unchanged. Rebounds
interrupt the current hold but cannot reset its historical best. Explicit rearm
starts a new event history without resetting the deployed timer automatically
at touchdown. Legacy runner profiles do not select the new term.

Reward increments are discrete payments, with one runner control-dt
compensation; the evaluator reports this optional family separately and still
accepts legacy reward sets. Hard instantaneous stability thresholds can leave
the signal sparse. Unit/backend checks verify accounting, not learned landing.
V31 completed one fresh 1,000-update aligned run. New settling credit became
rare rather than improving; fixed final CPU/Warp tests at five heights recorded
no stable-hold progress or qualified recovery. Valid-launch latches occurred at
0.45–0.55 m, not 0.60–0.65 m, while first scored apices stayed near 0.50 m.
All 160 nominal replicas reached deadlines without physical failure; that is
not successful settling. One seed and correlated nominal replicas are not
robustness evidence or a matched ablation of the new term. No automatic
extension or hardware authorization.

Read-only 200 Hz CPU joint traces at 0.45/0.55 m show the initial upward push
already underway before the fixed 0.30 s command, and distinct supported target
and actual calf extension after touchdown. Eventual 0.55 m launch qualification
occurs during later motion, not the first push. Tilt stays outside the stability
threshold in those traces, so settling credit is exactly zero despite a correctly
implemented bounded-progress reader. This is not a command-conditioned safe
jump or proof that further training alone resolves the missing behavior.
Design and execution:
[Extra 4](../docs/plans/supplements/jump_controller/EXTRA_TOUCHDOWN_STABILITY.md)
and [Exec V30–V31](../docs/plans/supplements/jump_controller/EXEC_CONTINUED_4.md).

### Aligned all-reward continuation

V32 separately authorizes up to three 1,000-update continuations from the fresh
V31 checkpoint1000, with unchanged aligned settings and no hardware use. The
study-local `train_settling_plateau.py` pins that parent, audits four restored
state trees, preserves sigma and aligns the adaptive LR scalar, carries immutable
configs/runtime selectors, and recomputes child eligibility from actual vitals.
One invocation adds 1,000 updates. After each block every configured ordinary,
termination and total reward must have at most 5% symmetric mean change between
the final200 and preceding200 updates to stop, using a 1e−5 denominator floor.
Improvement and deterioration both count as change. Zero landing is flat but
unlearned; invalid windows fail, not permission to continue. Checkpoint4000 is
the hard cap even if terms still change. Fixed endpoint CPU/Warp tests retain
all failure denominators and independently measure physical settling.
Actual setup and results: [Exec V32](../docs/plans/supplements/jump_controller/EXEC_CONTINUED_4.md).

At checkpoint3000, the fixed nominal CPU/Warp probes recover at0.45–0.50m,
but0.55m regresses from recovery at2000 to an unqualified launch and later
physical failure;0.60–0.65m also fail. Not every reward term is flat. The user
requested an MP4 review gate, so training is paused at3000 regardless of metric
eligibility; no next block starts without subsequent permission. These are
one-seed nominal simulation results, not hardware or robustness validation.

### Standing-height stability gate

The current aligned profile additionally requires body-origin standing height
within a strict0.04m of0.319m for the shared readiness, post-touchdown stability
progress and qualified landing hold. The0.319m reference is measured loaded
zero-residual standing on CPU/Warp, not the0.3337m reset height or COM height.
Explicit legacy profiles retain their historical height-independent predicate.
No separate standing-height reward, launch/flight height gate, actor input,
automatic timer reset or weight change is introduced.

Aligned configs now require `jump.standing_height` and
`jump.stable_height_tolerance`; historical aligned snapshots missing either
fail before backend setup with an `AttributeError` naming the field. Do not
silently reinterpret older checkpoints as trained with this new objective.
Their historical source/config snapshots and previous results remain intact.
This implementation/test authorization does **not** authorize fresh PPO or
hardware operation. A hard height gate can increase reward sparsity; matching
height does not constrain all joint postures, and existing post-latch recovery
semantics are unchanged. See [Extra4](../docs/plans/supplements/jump_controller/EXTRA_TOUCHDOWN_STABILITY.md)
and [actual Exec V33](../docs/plans/supplements/jump_controller/EXEC_CONTINUED_4.md).

V34 separately authorizes **one fresh1000-update run** with this verified
height gate, full0.45–0.65m goals and otherwise unchanged aligned settings.
Use the existing `train_fresh_settling.py` fresh-state/snapshot audits; do not
resume old checkpoints or infer unlimited continuation from reward trends.
Registered configs and saved runtime metadata record both height fields.
Fixedcheckpoint1000 CPU/Warp height-stratified probes and motion checks are
specified in [actual Exec V34](../docs/plans/supplements/jump_controller/EXEC_CONTINUED_5.md).
Completed V34 probes recover nominally at0.45/0.50m but not higher goals.
All briefly meet the height band, then finish below it: existing recovery
latches do not require maintained height. Motion replay also shows precommand
movement, so successful command-initiated jumping is not established.
V35 separately authorizes unchanged continuation in1000-update blocks until
all reward components and total are flat, capped at10000total iterations,
with a fixed0.55m MP4 at each checkpoint. V35 stopped at the10000total cap,
not all-term plateau. Final CPU/Warp nominal probes still recover only at
0.45/0.50m;0.55–0.65m hit deadlines without qualified landing. All finish
inside the height band at10000, but support-loss episodes remain and temporary
settling payment does not establish maintained standing. No first-flight apex
is detected in those probes: the video recorder's `first_scored_apex_m` field
is only the retained task peak here, distinct from the later global peak.
See actual Exec V35 in the same continuation for evidence and limits.
This is not proof of safe landing or hardware compatibility;
simulation80/2 versus deployment30/2 caution remains. No hardware operation
or commit is authorized.

Saved video traces distinguish event segmentation from missing motion: V34's
fresh1k video detects the larger hop's apex at.65s after reset; V35's10k video
confirms the descending tail of a pre-trigger hop at.31s and latches touchdown
at.32s, excluding the later.71s height maximum. Both commands were at.30s while
not ready. Two visible hops do not imply identical detected event sequences.

The V36 fresh1000 experiment and bounded continuation to4000 opt into
`scheduled_training_trigger=ready_or_terminate`: an independently scheduled
training command checks **current** readiness before rearm and terminates
unready worlds distinctly (outcome4), without timeout bootstrap, queueing or a
new penalty coefficient. The trigger window remains uniform.30–1.30s.
Historical runs/defaults are permissive; explicit/manual/deployment software
triggers remain readiness-independent. Fixed manual evaluation intentionally
does not enforce the training rule, so off-ready behavior is not certified by
training failures. See [actual Exec V36](../docs/plans/supplements/jump_controller/EXEC_CONTINUED_6.md)
for the verification and bounded-run status; no extra training or hardware
operation is implied.

V36 stopped at its4000-total cap, **not** all-term plateau. Final drift,
terminal-unsafe, tilt and unsafe rates remained nonflat; total and bounded
touchdown stability were flat. Fixed manual CPU/Warp probes recovered at
goals.45/.50/.55; .60/.65 still reached event deadlines with repeated
post-touchdown support loss. All160 nominal final heights were inside the
standing band and all earned full Extra4, neither implying maintained standing
nor full-range goal tracking. Recovery videos stop physics at first task-done
(goal.55 at1.65s after reset); the labeled terminal still is not further
simulated standing. These off-ready manual probes bypass the randomized
training gate; declining training readiness-failure counts are not matched
survival rates or a causal/robustness/hardware-safety proof. Deployment remains
unchanged; no4001+ continuation, completion/archive or commit was authorized.
