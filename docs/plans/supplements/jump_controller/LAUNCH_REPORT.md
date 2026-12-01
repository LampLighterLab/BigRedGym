# Jump controller — launch shaping experiment

Date: 2026-11-29. [Execution plan](../../jump_controller_plan.md).
[Original baseline](REPORT.md).

## Outcome

Adding the approved dense launch velocity and supported delay terms did not
produce a scored apex or recovered landing within the fresh 100-iteration
budget. The pre-evaluation prediction of some qualifying apices is unsupported
at this budget. Do not present the policy as a working jump controller.

Both launch reward rates were exactly zero in all 100 recorded training vitals
windows, as were apex and landing rates. These are completed-episode rolling
windows, not exhaustive event counters: they cannot prove no training world
ever triggered. Deterministic evaluation does accept some triggers and produces
nonzero launch scores, so the reward wiring is not simply disabled.

No reward, readiness, optimizer, or deadline change was made after this result.
The approved training budget is exhausted. Further investigation needs a user
decision; no commit or task completion is implied.

## Artifact and controls

- Run: `logs/go2jump/Nov29_11-37-29_jump-gpu100-launch-20261129-a/`.
- Checkpoint: `model_100.pt`, SHA-256
  `bd8bdf47caaeb181df51190bbb42a3e053b54fe7d67681612d29507954299661`.
- Fresh initialization, seed 17, 4096 Warp worlds, 100 iterations, 50 Hz control,
  200 Hz physics. Rollout 65536, minibatch 32768, maximum 24 gradient steps.
- Velocity weight 1.0; delay weight 1.1; positive-rise guard 0.001 m. Other reward
  coefficients, control gains, readiness, and episode deadlines unchanged.
- Initial actor and critic tensors match the original baseline bit-for-bit.
  Final tensors differ. A single seeded comparison is not a causal reliability
  study; the historical baseline also predates the final peak-bookkeeping fix.
- Training and this evaluation used matching task source hash:
  `e3e93116ad2314f1e76bdc99e00ba747a7a408401369f39513c3f8695cc6adf0`.
- No NaNs or capacity warnings; only the expected disabled-W&B warning.
- Final completed-episode duration about 2.02 s; actor exploration standard
  deviation about 0.587. These facts motivate, but do not establish, the
  hypothesis that stochastic actions prevent sustained readiness.

## Nominal evaluation

Saved configurations, checkpoint 100 selected in advance, deterministic clean
inference, seed 17, 16 replicas per height/backend, no domain randomization or
pushes. Failed-to-become-ready trials remain in the denominator. Every trial
ended on a deadline, with no physical failures or unfinished horizons. Height
errors are null because no apex is eligible.

| Backend | Goal (m) | Accepted triggers / 16 | Confirmed flight / 16 | Scored apex / 16 | Recovered landing / 16 |
|---|---:|---:|---:|---:|---:|
| Warp | 0.45 | 6 | 0 | 0 | 0 |
| Warp | 0.55 | 6 | 0 | 0 | 0 |
| Warp | 0.65 | 6 | 0 | 0 | 0 |
| CPU | 0.45 | 9 | 2 | 0 | 0 |
| CPU | 0.55 | 9 | 2 | 0 | 0 |
| CPU | 0.65 | 9 | 1 | 0 | 0 |

Launch velocity/delay totals across all 16 replicas, respectively:

| Backend | 0.45 m | 0.55 m | 0.65 m |
|---|---|---|---|
| Warp | +0.02096 / -19.7450 | +0.01024 / -19.7670 | +0.00717 / -19.7505 |
| CPU | +0.02543 / -29.3590 | +0.01160 / -29.1830 | +0.00858 / -29.1390 |

These are dt-integrated weighted returns, unlike training's normalized reward
rates. Conditional reward totals alone would hide 30/48 Warp and 21/48 CPU
readiness failures. Compared with the original baseline, neither policy obtains
any qualifying apex or landing; small trigger/contact-count differences do not
establish improvement or strict backend parity.

## Next hypothesis to test, not an implemented fix

The launch terms start only after a trigger. Training requires supported,
low-velocity stability for 0.3 s before triggering while stochastic policy
actions already control the robot. If exploration repeatedly breaks that hold,
launch shaping cannot supply useful learning signal. A post-trigger negative
rate also does not remove the incentive to avoid entering that phase.

The discriminating next diagnostic is a matched zero-action versus deterministic
mean-action versus stochastic-action readiness trace, recording support loads,
stable-hold duration, velocities, trigger acceptance and launch-term exposure.
Do this before assuming a larger velocity weight or longer training will help.
Neither that diagnostic nor a lifecycle/reward change is launched automatically
by this report.

## Reproduction and local evidence

```bash
uv run --frozen scripts/train.py --task go2jump --backend mujoco --device cuda:0 \
  --num_envs 4096 --max_iterations 100 --save_interval 100 --headless \
  --disable_wandb --seed 17 --run_name <new-unique-run-name>

uv run --frozen python docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run Nov29_11-37-29_jump-gpu100-launch-20261129-a --checkpoint 100 \
  --original_cfg --device cpu --seed 17 --replicas 16 \
  --output /tmp/opencode/launch-eval-cpu.json
```

Repeat evaluation with `--device cuda:0` and another output path. Evidence lives
under `/tmp/opencode/jump-exec-20261128/`: `launch-gpu100-training.log`,
`launch100-eval-{warp,cpu}.{json,log}`, `launch100-summary.log`, and
`launch100-{parameter,initialization}-comparison.log`. Run vitals and checkpoint
weights remain in ignored `logs/`; no large artifact is committed.
