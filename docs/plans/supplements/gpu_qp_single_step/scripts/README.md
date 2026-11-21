# Reproduction: single-QP continuous-time CBF from a small-step MJX predictor

Everything here is disposable experiment code; no product module imports it. The
files are sanitized copies of what ran on 2026-11-18 and are Ruff-clean under the
product configuration. Two isolated environments were used (never the product
`.venv`): a JAX-only one and a Torch + MuJoCo Warp + JAX "coexist" one.

## Layout expected by the scripts

Run from a directory that contains:

```text
artifacts/
  model_env0_diag_nocylbox.mjb   diagnostic MJX model  (sha256 f55cf10b…9b30b)
  model_env0.mjb                 baseline model        (sha256 52eaf8c9…b7a8)
  weights.npz                    actor + Q weights     (sha256 b59d985b…6188)
  torch_ref.npz                  Q2/Torch reference rollout (100 steps)
  torch_ref_meta.json            scales, gains, limits, dof order
  model_600.pt                   policy checkpoint     (sha256 f88b1f9b…e3adf6)
  q/manifest.json, q/q.pt        height-Q artifact     (q.pt sha256 e59d738a…d2236)
BigRedGym/                       checkout copy (only for closed_loop.py / env_smoke.py)
results/                         written by the scripts
scripts/                         these files
```

`weights.npz`, `torch_ref.npz` and `torch_ref_meta.json` are produced by
`gpu_qp/scripts/torch_reference.py` + `gpu_qp/scripts/export_weights.py` against
the policy checkpoint and the Q artifact (see that supplement). The two `.mjb`
models are produced by `mjx-go2trot-20261115-a` (baseline) and its diagnostic
variant (self-collisions removed). The Q artifact and the checkpoint are
temporary and live outside the repository.

## Environments

```bash
# JAX-only (model, derivatives, QP, probes, offline checks)
env/bin/python -c "import jax, qpax, mujoco.mjx"
# jax 0.9.2 (+ jax-cuda13-plugin), mujoco 3.11.0, mujoco-mjx 3.11.0, qpax 0.1.4

# Torch + Warp + JAX (real environment, Torch/JAX exchange, latency)
env_coexist/bin/python -c "import torch, warp, mujoco_warp, jax, qpax"
# torch 2.13.0+cu130, mujoco-warp 3.11.0, warp-lang 1.16.0, jax 0.9.2, qpax 0.1.4
```

Always set `XLA_PYTHON_CLIENT_PREALLOCATE=false`; JAX otherwise reserves most of
the card. All numerics are float64 (`jax_enable_x64` is set in `q2cbf.py`).

## Commands

`PYTHONPATH=scripts` for every command (`single_qp`, `states`, `q2cbf` are
siblings of the drivers).

```bash
# 1. artifact/model parity gates (writes results/parity.json)
env/bin/python scripts/parity.py

# 2. free-joint frame and action/target alignment diagnostics
env/bin/python scripts/frames.py

# 3. analytic validation of local coordinates, column/row signs and the QP
env/bin/python scripts/synthetic.py

# 4. delta sweep: FD Jacobian checks, local-affine errors, rate sensitivity
env/bin/python scripts/derivatives.py results/derivatives.json

# 5. affine breakpoints (torque clip / contact-set changes) per joint
env/bin/python scripts/breakpoints.py

# 6. state probes: 103 states, one linearisation + one QP each
env/bin/python scripts/probes.py --delta 0.02  --kappa 10 --out results/probes_d0.02_box2.json
env/bin/python scripts/probes.py --delta 0.02  --kappa 10 --lo -5 --hi 5 \
    --out results/probes_d0.02_box5.json
env/bin/python scripts/probes.py --delta 0.004 --kappa 10 --out results/probes_d0.004.json
env/bin/python scripts/probes.py --delta 0.002 --kappa-set 2,10,35 \
    --out results/probes_d0.002_kappa.json
env/bin/python scripts/probes.py --delta 0.02  --kappa 10 --trust 0.25 \
    --out results/probes_d0.02_trust0.25.json

# 7. warmed latency in the real Torch/Warp/JAX boundary
env_coexist/bin/python scripts/latency.py --delta 0.002 --repeats 10 --n-states 24 \
    --out results/latency_d0.002.json
env_coexist/bin/python scripts/latency.py --delta 0.02  --repeats 10 --n-states 24 \
    --out results/latency_d0.02.json

# 8. same, under Nsight Systems (40 profiled decisions)
nsys profile -o traces/ctl-d0.002 --trace=cuda -c cudaProfilerApi \
    --capture-range-end=stop env_coexist/bin/python scripts/latency.py \
    --delta 0.002 --repeats 2 --n-states 6 --profile --profile-iters 40 \
    --out results/latency_profile.json
nsys stats -r cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_size_sum traces/ctl-d0.002.nsys-rep

# 9. closed-loop episodes in the real Q2 environment (one env, matched snapshots)
PYTHONDONTWRITEBYTECODE=1 env_coexist/bin/python scripts/closed_loop.py \
    --delta 0.02 --kappa 10 --steps 100 --seeds 0,1,2 --out results/closed_loop_d0.02.json
PYTHONDONTWRITEBYTECODE=1 env_coexist/bin/python scripts/closed_loop.py \
    --delta 0.02 --kappa 10 --lo -5 --hi 5 --steps 100 --seeds 0,1,2 \
    --out results/closed_loop_d0.02_box5.json
PYTHONDONTWRITEBYTECODE=1 env_coexist/bin/python scripts/closed_loop.py \
    --delta 0.002 --kappa 10 --steps 100 --seeds 0,1,2 --out results/closed_loop_d0.002.json

# 10. markdown tables quoted by ../REPORT.md
env/bin/python scripts/analyse.py > results/tables.md
```

Seeds: reference rollout 0 (Q2 CPU), closed-loop episodes 0/1/2 (the same
snapshot is restored for the nominal and filtered run of each seed), probe
perturbation directions `numpy.random.default_rng(7)`, synthetic QP cases
`default_rng(0..5)`.

## File map

| file | role |
|---|---|
| `q2cbf.py` | artifacts, 48-D observation, policy/Q, local coordinates, PD+MJX step |
| `single_qp.py` | prediction model, barrier, CBF row, QP settings, acceptance, controller |
| `states.py` | probe-state construction from the recorded rollout |
| `parity.py` | model/policy/Q/one-step/end-to-end parity gates |
| `frames.py` | action→target alignment, free-joint velocity frame |
| `synthetic.py` | analytic coordinates/row/QP references and acceptance predicate |
| `derivatives.py` | delta sweep, FD Jacobians, local-affine prediction errors |
| `breakpoints.py` | first action breakpoint per joint (torque clip / contact set) |
| `probes.py` | 103-state probe experiment and summaries |
| `latency.py` | warmed decision latency, stage attribution, Nsight range |
| `closed_loop.py` | real MuJoCo Warp episodes with matched nominal controls |
| `analyse.py` | JSON → markdown tables |
| `time_parts.py` | compile/run time per pipeline stage (Hz sanity) |
| `env_smoke.py` | minimal wiring check for the real environment |

`derivatives.py` compiles a fresh MJX executable per `delta`; expect ~1-2 min per
`delta` value. `probes.py` compiles once per controller configuration (~20 s)
and then evaluates 103 states in seconds. `latency.py` needs the coexist
environment only for the Torch tensors and the Warp-free step; it does not
advance an environment.
