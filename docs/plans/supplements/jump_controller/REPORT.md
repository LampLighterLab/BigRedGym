# Jump controller — initial experiment

Date: 2026-11-28. [Execution plan](../../jump_controller_plan.md).

## Outcome

The initial 100-iteration policy **does not satisfy the jump-controller goal**.
Neither height nor landing bonuses were observed during training. Deterministic
nominal evaluations found no eligible scored apex and no recovered landing.
Infrastructure correctness and learned behavior must not be conflated.

At the conclusion of this baseline experiment, no deferred takeoff, impact, or
slip reward had been added. Further training or reward/lifecycle changes require
user approval.

Subsequent update: the user explicitly approved implementing dense takeoff
velocity (weight 1.0) and supported launch-delay cost (weight 1.1), with a 0.001 m
height guard. That later extension was trained in a separate approved
100-iteration experiment; see [launch results](LAUNCH_REPORT.md). This report's
baseline measurements remain evidence about the original reward set only.
Impact/slip shaping and further training beyond those two experiments remain unapproved.

## Configuration and artifact

- Run: `logs/go2jump/Nov28_19-59-45_jump-gpu100-baseline-20261128-a/`.
- Checkpoint: `model_100.pt`, SHA-256
  `50346250061fb1eae8fd391ce7af6851d24e4b2c5f45a5b3b9a3fbfede49043a`.
- 4096 MuJoCo Warp environments, seed 17, 100 PPO iterations; 50 Hz control,
  200 Hz physics; rollout 65536, minibatch 32768, maximum 24 gradient steps.
- Consecutive rollout horizon: 16 control steps/environment (0.32 s). This is
  inherited trot geometry, not a demonstrated optimum for delayed jump rewards.
- Seven approved reward families, 0.45–0.65 m peak base-origin targets, flat
  ground, no pushes, symmetric nominal stance, approved jump-specific PD 80/2.
- Training retains inherited mass/gain domain randomization; evaluation disables
  it and uses clean deterministic actor inference. Evaluation is a nominal probe,
  not a robustness or strict cross-backend parity test.

Training logged 100 finite metric records; reward rates improved from about
-21.33 to -0.0132, while height/landing rates remained exactly zero. Average
completed-episode duration rose from 0.249 s to about 2.02 s, close to the
readiness deadline. These reward logs are episode-normalized **rates**, not raw
episode returns. Improving them does not demonstrate jumping.

## Checkpoint evaluation

Sixteen fresh replicas per height and backend, with matched initial task RNG
seeds across heights; all replicas remain in the denominator. CPU and CUDA RNG
streams are not asserted identical. Every case ended in deadlines; there were
no physical failures or unfinished horizons.

Final saved-config reruns reproduced these counts after timing/peak bookkeeping
corrections. The 100-iteration training run predates the final peak-state fix;
its zero achievement rewards do not become evidence of learning on that fix.

| Backend | Goal (m) | Accepted triggers / 16 | Confirmed flight / 16 | Scored apex / 16 | Recovered landing / 16 |
|---|---:|---:|---:|---:|---:|
| Warp | 0.45 | 5 | 2 | 0 | 0 |
| Warp | 0.55 | 5 | 0 | 0 | 0 |
| Warp | 0.65 | 6 | 5 | 0 | 0 |
| CPU | 0.45 | 10 | 2 | 0 | 0 |
| CPU | 0.55 | 9 | 2 | 0 | 0 |
| CPU | 0.65 | 9 | 2 | 0 | 0 |

Peak-height errors are **null**, not zero, because no apex passed the specified
flight/ascent detector. Brief confirmed flight by itself is not evidence of a
commanded jump. Readiness failures are substantial, so diagnosing only takeoff
rewards would skip an earlier failure boundary.

## Interpretation and next decision

Observed: the policy reduces penalties without obtaining either achievement
bonus. Many nominal episodes cannot sustain the specified readiness condition;
some accepted trials briefly lose contact without a qualifying apex.

Hypotheses, not established causes: sparse exploration, restrictive sustained
four-foot readiness, unpenalized readiness deadlines, and short temporal rollout
geometry may contribute. Separate these with readiness-condition traces and
event trajectories before changing rewards or simply extending training.

The zero-action 80/2 reference can support the nominal robot and become ready,
so failure of the learned policy to do so is not proof the task cannot stand.
The inherited 20/0.5 reference failed and was replaced only after user approval.

Endpoint diagnostics: among 32 Warp readiness failures, 13 lacked four-foot
support and 11 exceeded the angular-speed threshold; among 20 CPU failures,
these counts were 12 and 5. Conditions overlap. No case exceeded the tilt limit.
Seventeen Warp and eight CPU readiness failures were instantaneously stable at
the final sample, but had not achieved the required sustained hold. Endpoint
samples alone cannot identify the causal readiness trajectory.

## Reproduction and evidence

From the product root:

```bash
uv run --frozen scripts/train.py --task go2jump --backend mujoco --device cuda:0 \
  --num_envs 4096 --max_iterations 100 --save_interval 100 --headless \
  --disable_wandb --seed 17 --run_name <new-unique-run-name>

uv run --frozen python docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
  --load_run Nov28_19-59-45_jump-gpu100-baseline-20261128-a --checkpoint 100 \
  --original_cfg --device cpu --seed 17 --replicas 16 \
  --output /tmp/opencode/jump-eval-cpu.json
```

Repeat evaluation with `--device cuda:0` and a separate output file. JSON includes
checkpoint hash, configuration, per-replica event outcomes, and weighted reward
totals. Failed/ineligible trials are retained explicitly. The execution plan
records source corrections and final reruns; raw local evidence lives under
`/tmp/opencode/jump-exec-20261128/`, with training checkpoints/vitals in ignored
`logs/`. Raw large artifacts and model weights are not committed.

Native GUI probes verified F8/F9 height changes, F10 triggering, active-goal
latching, deadline/reset/rearm, and clean exit with panels shown and hidden.
Those probes used zero residual support after loading a smoke checkpoint to
isolate controls; they do not demonstrate this learned policy jumping in a GUI.
