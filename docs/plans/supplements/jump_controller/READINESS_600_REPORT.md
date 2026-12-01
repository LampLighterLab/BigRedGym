# Jump readiness — fresh 600-iteration experiment

Date: 2026-11-29. Phase: edit. Parent:
[jump controller plan](../../jump_controller_plan.md), V7.
Preceding trial: [readiness at 100 iterations](READINESS_REPORT.md).

## Finding

**Readiness learned substantially with the longer budget; target-height jumping
is not established.** The fresh run's first 100 iterations generated no complete
readiness hold or accepted trigger. Its last 100 generated 22,309 first-readiness
completions and 18,766 accepted triggers. First completion: iteration 199; first
accepted trigger: iteration 209. Thus the earlier 100-iteration result did not
establish that the unchanged guard/reward design could not learn readiness.

Checkpoint 600's deterministic nominal policy completed readiness and accepted
the trigger in all 48 Warp and 48 CPU trials. None produced a scored apex. One
CPU trial reached a recovered landing without a qualifying apex; that is **not**
evidence of reaching its requested height. Readiness no longer blocks these
nominal trials, but takeoff/height achievement remains unresolved.

## Controlled setup and provenance

- Fresh initialization, not resumption; seed 17; 4096 MuJoCo Warp worlds on the
  RTX 5090; 600 iterations, saves every 100, W&B disabled.
- Unchanged task, reward weights, thresholds, action scales, controller and PPO
  configuration. Readiness progress weight 1, completion bonus 5; launch
  velocity/delay weights 1/1.1. No explicit exploration/noise schedule change.
- Control/physics 50/200 Hz, four physics substeps per control step. Rollout
  65,536 = 16 control steps per world; optimizer batch 32,768, up to 24 gradient
  steps. Total 39,321,600 world/control transitions, 157,286,400 physics samples.
- Product HEAD `41e70bff5d0bb6a9917f4a3deef527c6f5e0f45f`; existing session
  changes are uncommitted. CORL unchanged. Raw logs/checkpoints remain ignored.
- Run: `logs/go2jump/Nov29_12-57-20_jump-gpu600-readiness-20261129-a/`.
- Checkpoint: `model_600.pt`, SHA256
  `ce98c3b59d23255441f10abc6088b083b1f7f0dd9dc47bf8537df68d06d40739`.
- Training/evaluation/live task source SHA256:
  `216283bd056f46b9b9ec3506cee7b7caad52c31d760a63e386900b70df864481`.
  Config source SHA256:
  `db54006a44e55300fe054223bc6fbf87898ec48e61864d1c80c2b9e619758a64`.
- Initial actor's nine and critic's six tensors match the preceding readiness
  100-iteration trial bit-for-bit. This controls initialization, not exact Warp
  trajectory reproducibility or multi-seed uncertainty. The two first-100
  trajectories differ slightly; both have zero completions/triggers.

## Training evidence

Exactly 600 finite vitals records. No capacity warning, NaN or traceback; only
the expected disabled-W&B warning. The predeclared equal-budget windows below
each contain 6,553,600 world/control transitions. Values are **counter deltas**,
not repeated cumulative snapshots and not episode-cohort success fractions.

| Iterations | Generated progress units | First readiness completions | Accepted triggers | Stable pretrigger physics samples |
|---|---:|---:|---:|---:|
| 1–100 | 16.383 | 0 | 0 | 770 |
| 101–200 | 3,433.866 | 1 | 0 | 1,641,344 |
| 201–300 | 28,053.047 | 17,423 | 12,994 | 16,348,311 |
| 301–400 | 26,709.414 | 17,957 | 11,807 | 15,918,832 |
| 401–500 | 25,412.365 | 19,934 | 14,010 | 13,920,004 |
| 501–600 | 25,374.149 | 22,309 | 18,766 | 12,542,826 |

Final cumulative counters: progress 108,999.22434, completions 77,624, stable
samples 60,372,087, accepted triggers 57,577, finished episodes 247,977,
readiness deadlines 171,050. Completion does not guarantee an accepted trigger:
automatic triggering also requires the wait and current readiness conditions.
Counters report generated events; terminal masks and episode logging can make
credited/logged rewards differ. Constructor warm-up accounting from V6 still
applies to the earliest progress samples.

Mean logged reward **rates** over iterations 1–100 versus 501–600:

| Term | First 100 | Last 100 |
|---|---:|---:|
| Readiness progress | 0.00019464 | 0.22351061 |
| Readiness completion | 0 | 0.82781705 |
| Launch velocity | 0 | 0.00001400 |
| Launch delay | 0 | -0.37004857 |
| Apex | 0 | 0 |
| Landing | 0 | 0.13521102 |

These logged rates use completed-episode averaging/normalization; they are not
raw returns or direct counts. In particular the first completion at 199 does
not immediately require a nonzero episode-averaged completion entry at 199.
Landing payment is independent of detecting an eligible apex and cannot stand
in for height achievement. Learned action standard deviation decreased from
0.58047 at iteration 100 to 0.02655 at 600; this is an observation, not an
isolated causal test of exploration versus preparation learning.

## Prespecified checkpoint 600 evaluation

Deterministic mean actions, saved configs, seed 17, nominal resets with domain
randomization/pushes disabled, 16 replicas for each requested peak body height.
All replicas remain in the denominators, including failures. Initial task seeds
are matched across height cases, so these are correlated probes, not 96
independent random trials or a broad reliability certification.

| Backend | Goal (m) | Ready/accepted | Confirmed flight | Scored apex | Recovered landing | Deadline |
|---|---:|---:|---:|---:|---:|---:|
| Warp | 0.45 | 16/16 | 0 | 0 | 0 | 16 |
| Warp | 0.55 | 16/16 | 0 | 0 | 0 | 16 |
| Warp | 0.65 | 16/16 | 0 | 0 | 0 | 16 |
| CPU | 0.45 | 16/16 | 0 | 0 | 0 | 16 |
| CPU | 0.55 | 16/16 | 0 | 0 | 0 | 16 |
| CPU | 0.65 | 16/16 | 1 | 0 | 1 | 15 |

No readiness failure, physical failure or unfinished horizon occurred. Every
replica's readiness latch is true. Each case generates readiness completion
return 80 = 16 × 5; measured progress return is 14.933333 rather than 16 because
reset warm-up consumes initial progress before the evaluator's return window.
Eligible-apex count is zero and height error remains **null**, not zero.

The helper's `final_success_after_recovery` means recovered landing under the
current lifecycle, not target-height-qualified success. The single CPU outcome
must not be labeled a successful requested-height jump. The nominal Warp mean
policy did not enter confirmed flight after activation; near-zero launch-velocity returns
and negative launch-delay returns agree with the event counts.

Compared with the preceding readiness 100-iteration checkpoint, deterministic
acceptance improves 29→48/48 Warp and 34→48/48 CPU. That earlier policy had
7/48 and 10/48 confirmed flights, respectively; the later mean policy has 0/48
and 1/48. Therefore better readiness does **not** imply better takeoff behavior.
No intermediate checkpoint was chosen after inspecting these outcomes.

## Interpretation and scope

The primary requested test is positive: both complete readiness events during
stochastic training and deterministic activation improve nontrivially without
relaxing the guard. There is no basis from this experiment to remove the guard
merely to solve readiness. The next distinct issue is learning an actual
upward launch after activation. Readiness bonuses can produce positive return
without a jump; this is an incentive concern to review, not proof of global
optimality or an automatic authorization to change rewards. No further tuning,
training, task completion/archive or commit is authorized by this experiment.

## Reproduction and evidence

Commands from the product root:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen scripts/train.py \
  --task go2jump --backend mujoco --device cuda:0 --num_envs 4096 \
  --max_iterations 600 --save_interval 100 --headless --disable_wandb \
  --seed 17 --run_name jump-gpu600-readiness-20261129-a

for device in cuda:0 cpu; do
  label=warp; [ "$device" = cpu ] && label=cpu
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python \
    docs/plans/supplements/jump_controller/evaluate_checkpoint.py \
    --load_run Nov29_12-57-20_jump-gpu600-readiness-20261129-a \
    --checkpoint 600 --original_cfg --device "$device" --seed 17 --replicas 16 \
    --output "/tmp/opencode/jump-exec-20261128/readiness600-eval-$label.json"
done
```

Local evidence under `/tmp/opencode/jump-exec-20261128/`:
`readiness-gpu600-training.log`, `readiness600-training-summary.json`,
`readiness600-provenance.log`, `readiness600-eval-{warp,cpu}.{json,log}`.
The local `summarize_readiness_training.py` validates record counts, finite
values, monotonic counters, checkpoint/source hashes and equal-budget deltas;
it was checked against the completed V6 artifact before processing this run.
No training source changed and no build ran concurrently with training.
