# Jump controller — readiness shaping trial

Date: 2026-11-29. [Plan](../../jump_controller_plan.md).
[Launch-only comparison](LAUNCH_REPORT.md).

## Outcome

The new readiness-progress reward is active, but the trial did **not** achieve
full readiness under stochastic training: direct counters recorded **zero
readiness completions and zero accepted triggers** over 100 iterations.
Consequently no launch, apex or landing achievement was learned in that run.

There is a limited positive result under deterministic evaluation: accepted
triggers increased from 18/48 to 29/48 on Warp and from 27/48 to 34/48 on CPU
relative to the launch-only policy. This single-seed nominal comparison is not
proof of robust improvement, and neither policy achieved a scored apex or
recovered landing. Separate mean-policy behavior from exploration behavior.

No thresholds were relaxed to obtain these results. No further training or
reward/lifecycle change is authorized by this report.

## Setup and artifact

- Run: `logs/go2jump/Nov29_12-10-26_jump-gpu100-readiness-20261129-a/`.
- Checkpoint: `model_100.pt`, SHA-256
  `cd3c92187dff7fbee7216649e94a56547bf6241e26eec66a50f8782cf1cc9004`.
- Fresh policy, seed 17, 4096 MuJoCo Warp environments, 100 iterations;
  rollout 65536, minibatch 32768, maximum 24 gradient steps, 50 Hz control,
  200 Hz physics. Other rewards/gains/deadlines/readiness thresholds unchanged.
- Best-hold progress weight 1.0 and first-readiness bonus 5.0. Payments are
  discrete, capped at 6.0 generated units per reset; repeated partial holds
  cannot farm reward.
- Task source hash in training and both evaluations:
  `216283bd056f46b9b9ec3506cee7b7caad52c31d760a63e386900b70df864481`.
- No NaNs or capacity warnings; only expected disabled-W&B warning.
- All nine initial actor tensors and six initial critic tensors match the
  launch-only run bit-for-bit. This controls initialization, not statistical
  uncertainty or differences between stochastic and deterministic execution.

## Training: direct event counters

These are lifetime generated-event counters, not rolling episode averages and
not payments after terminal masking. They exclude constructor reward generation
and persist across masked environment resets.

| Counter | At iteration 100 |
|---|---:|
| Generated best-hold progress units | 18.0167 |
| First readiness completions | 0 |
| Stable pre-trigger world/physics samples | 867 |
| Accepted triggers | 0 |
| Finished episodes | 63,363 |
| Readiness-deadline outcomes | 60,645 |

There were 26,214,400 world/physics steps in the collected rollout budget;
867 stable samples are approximately **0.00331% of all such steps**. This is not
the percentage of only eligible pre-trigger samples: that narrower denominator
was not separately recorded. Partial progress can include hold time carried
from constructor warm-up before the first policy step, so progress units should
not be reconstructed by dividing this sample count by 60.

The recorded readiness-progress **rate** was nonzero, peaking at 0.005379 and
ending at 0.00008251. Its first-ten/last-ten iteration means were
0.0009974/0.0001568. Those windows differ in startup state and episode duration;
the comparison does not prove causal deterioration, but does not support a
claim of substantial reward growth either. Cumulative progress increasing is
not by itself evidence of learning. Terminal stdout prints two decimal places,
so a nonzero small rate can appear as `0.00`; use `vitals.jsonl`.

Completion, launch, apex and landing rates were exactly zero in all recorded
windows. Unlike earlier studies, direct counters now establish zero full
readiness and zero accepted triggers throughout the measured training rollout,
not merely their absence from a recent-episode reward window. Final exploration
standard deviation was 0.5836 in normalized action units.

## Deterministic nominal evaluation

Saved configs, checkpoint 100 selected in advance, seed 17, 16 fresh replicas per
height/backend; domain randomization and pushes disabled. All cases ended on
deadlines, with no physical failures or unfinished horizons. All replicas remain
in the denominator; matched height cases are not independent statistical trials.

| Backend | Goal (m) | Ready once / 16 | Accepted trigger / 16 | Confirmed flight / 16 | Scored apex / recovered landing |
|---|---:|---:|---:|---:|---|
| Warp | 0.45 | 10 | 10 | 2 | 0 / 0 |
| Warp | 0.55 | 10 | 10 | 4 | 0 / 0 |
| Warp | 0.65 | 9 | 9 | 1 | 0 / 0 |
| CPU | 0.45 | 10 | 10 | 2 | 0 / 0 |
| CPU | 0.55 | 12 | 12 | 3 | 0 / 0 |
| CPU | 0.65 | 12 | 12 | 5 | 0 / 0 |

Readiness completion returns are 5 per qualifying replica. In the zero-action-
like two-update checkpoint smoke, all four worlds completed readiness at each
height, producing completion return 20 per case, verifying the real payment
wiring. Progress return in that evaluator is 3.7333 rather than 4 because its
reset warm-up is excluded from the return window but can consume some best-hold
progress; final best fractions still equal one. That boundary limitation is
recorded rather than treating evaluator returns as exactly six per episode.

Height errors remain null because no apex qualifies. Brief contact loss is not
evidence of successful commanded jumping.

## Interpretation

The implementation supplies nonzero partial progress, but still gates progress
on the full instantaneous stability predicate. Stochastic training almost never
passes that predicate, and never sustains it for 0.3 seconds. The requested
non-trivial improvement in full readiness under exploration is **not met at
this budget**. Better deterministic trigger acceptance is useful but insufficient.

Potential next choices, not implemented: a smooth pre-trigger score based on
individual support/tilt/velocity errors rather than their conjunction, or a
separate preparation controller. A completion bonus can remain tied to actual
readiness. Direct condition/action traces would distinguish the causes before
altering noise, thresholds, or the guard. Do not simply claim a larger budget
will fix the bottleneck.

## Verification and reproduction

444 portable unit tests, 52 colocated tests, one actual Warp test, touched-file
Ruff and wheel build passed. Earlier baseline global Ruff violations remain
untouched. Tests prove reward accounting/gating, not trained task success.

```bash
uv run --frozen scripts/train.py --task go2jump --backend mujoco --device cuda:0 \
  --num_envs 4096 --max_iterations 100 --save_interval 100 --headless \
  --disable_wandb --seed 17 --run_name <new-unique-run-name>

uv run --frozen python docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run Nov29_12-10-26_jump-gpu100-readiness-20261129-a --checkpoint 100 \
  --original_cfg --device cpu --seed 17 --replicas 16 \
  --output /tmp/opencode/readiness-eval-cpu.json
```

Repeat evaluation on `cuda:0` with a separate output path. Local evidence under
`/tmp/opencode/jump-exec-20261128/`: `readiness-gpu100-training.log`,
`readiness100-training-summary.log`, `readiness100-eval-{warp,cpu}.{json,log}`,
`readiness100-evaluation-summary.log`, `readiness-eval-smoke.{json,log}`, plus
`readiness100-initialization-comparison.log` and
`readiness-{unit,colocated,warp,ruff-rerun,build}.log`. Raw checkpoints and vitals
remain in ignored `logs/`; no large artifact is committed.
