# Simulation-only intervention environment

This independent uv project has its own `pyproject.toml`, `uv.lock`, and `.venv`.
It installs the local Q2 checkout editable with its `gpu` extra, plus released
MPPI, JAX/MJX, and Optax packages. It does not select VSim or Unitree SDK extras,
and does not need their local files. Q2 source changes are immediately visible;
this is not a second source checkout. Q2's base dependencies remain defined in
the root project, not copied into this one.

**Target:** Linux x86_64, Python 3.11, NVIDIA GPU with a CUDA-13-compatible driver.
This is not a portable CPU/macOS environment or a hardware deployment setup.
The root project, lock, and `.venv` remain independent and unchanged.

## Commands

Run from the **BigRedGym repository root**, not this directory:

```bash
uv sync --project environments/simulation --frozen
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation --frozen \
  python environments/simulation/check_gpu.py

XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation --frozen \
  python -m pytest learning/intervention -q -m 'not vsim'
uv run --project environments/simulation --frozen python -m pytest -q
uv run --project environments/simulation --frozen python -m pytest gym -q
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation --frozen \
  python -m pytest learning -q
uv run --project environments/simulation --frozen python -m pytest -q -m warp
```

Use the same `--project environments/simulation --frozen` flags for other Q2
scripts. Plain root `uv run --frozen` still selects the root environment; it
does **not** include the intervention packages. No activation is necessary.
Disable JAX preallocation before imports to leave GPU memory for Torch/Warp;
run GPU tests sequentially.

The GPU check exercises same-process imports, Torch/JAX DLPack handoff, and a
compiled Optax update. It explicitly rejects CPU fallback. It does not prove
robot prediction accuracy, end-to-end controller functionality, a 50 ms decision
budget, or absence of host/device transfers.

## Dependency maintenance

The simulation lock initially preserves versions of packages shared with the
root lock. The local constraints also pin core simulation, Torch, and CUDA
versions to the investigated stack. This avoids unrelated upgrades while adding
JAX/MJX/MPPI. Never install upstream MPPI's `test` extra: its OpenAI Gym package
conflicts with Q2's `gym` import namespace.

Intentional dependency changes require updating **this** manifest and lock,
reviewing shared-version differences against the root lock, and repeating the
GPU smoke and relevant tests. `uv lock --project environments/simulation` is a
maintenance command, not needed for ordinary frozen runs. Changes to Q2's base
dependency metadata can require relocking this environment too. Do not delete
root optional-source settings merely to generate a simulation lock.

This project uses an editable *path dependency*, not a uv workspace membership.
Adding it to a shared uv workspace would undo the separate-lock boundary.
