# Post-touchdown incentives and actor-time intervention

Date: 2026-12-02. Discussion/playback diagnostics following V28, **no training**.
See [actual Exec V29](EXEC_CONTINUED_4.md#exec--2026-12-02--phase-discussion-v29--touchdown-input-playback).

## Fixed policy and scope

Checkpoint: `logs/go2jump/Dec02_15-20-49_jump-v28-extension7000-20261202-a/model_7000.pt`.
SHA256: `394a01c7df2bd4a9184f30e3cb54fa9be5d612f2c6a9e56c2b1d11bc60e27b22`.
Saved task SHA256: `2655169575d10c4238356bf33a55e2d85e8e9d55828c6f770288f1244d3904df`.
Deterministic MuJoCo CPU mean inference, seed17, saved original configs and
runtime selectors: concave / contact_and_velocity / valid_launch / best_progress.
Weights launch10, delay1.1, readiness progress1/completion5, apex5, landing5;
all other weights unchanged. Policy-only readiness, no standing fallback.
No policy/optimizer update, new trigger after touchdown, internal clock reset,
controller change, or product-code modification was made for these diagnostics.

Raw traces, scripts, videos and full reports remain machine-local under
`/tmp/opencode/jump-exec-20261128/`; they are **not committed**. This report
preserves consequential methods/results, not a portable raw-data distribution.
Old videos and traces were not overwritten. Single-seed/single-trial playback
evidence is not robust task success, hardware validation or a training result.

## Incentive audit before intervention

The exact delivered baseline video at0.55m was reproduced: readiness0.660s,
launch qualification0.270s, first-flight apex0.465s, first touchdown0.655s,
deadline3.000s. Peak base-origin height0.593997717m. Later strong supported
commanded/actual calf extension accompanies upward episodes at1.095s and2.040s.

After first touchdown, **all credited payments were nonpositive**, total−1.777145:

|Term|Credited reward after touchdown, exact baseline|
|---|---:|
|Postmotion|−1.057308|
|Horizontal drift|−.663072|
|Tilt|−.050965|
|Action change|−.004083|
|Torque|−.001715|
|Unsafe joints|approximately0 negative|
|Readiness / launch progress / apex / landing|0 each|

Both strong later pushes earn no positive bonus. Postmotion uses the historical
touchdown latch and persists through rebounds; leaving support does not turn
that cost off. Landing is a once-only+5 after valid launch and the full stable
conjunction holds continuously0.200s. There is no partial landing-hold credit.
The exact baseline has no eligible stable samples after touchdown. Across its
2.350s post-touchdown duration, failed predicates overlap: incomplete four-foot
support2.005s, tilt.650s, full3D speed2.190s, angular speed2.260s.

A separate CPU16 cohort at0.55m has13qualified launches: five before first
touchdown, eight on later retries, three never qualified. This is not16copies
of the exact video state: evaluator and recorder have different pending-goal
conventions before the accepted trigger. Across the cohort, post-touchdown
**prequalification** progress pays+13.506394 while delay costs−18.161000.
After qualification both selected launch progress and delay are exactly zero.
Thus retry incentives before qualification exist, but do not explain qualified
later pushes as direct repeated launch-payment farming. Eleven of13qualified
trials have strong later commanded extensions; best eligible stable hold.025s.

Accounting checked the actual runner convention: physics costs include dt=.005;
event/best-progress increments do not. Reward readers divide by control dt=.02,
runner multiplies weight×.02 once. Ordinary rewards are masked for an entire
control on physical termination; terminal unsafe replaces them and can charge−5.
Timeouts retain ordinary payments. Increment allocations agree with control
reader totals within4.77e−7, credited totals within2e−6. No repeated integration
of event pulses. First-done records retained; batch-evaluator finished worlds
may continue physically stepping, but subsequent observations/rewards excluded.

Source contracts reviewed: `gym/envs/go2/go2jump.py` readiness/history,
first-flight apex, launch completion, stable-landing timer, `_accumulate_launch_rewards`,
postmotion and reward readers; `learning/runners/{BaseRunner,on_policy_runner}.py`
reward weights/masks; `learning/utils/dict_utils.py` GAE; `go2jump_config.py`
actor observations. Source line anchors/full tables are in the temporary audit.
Actor has elapsed time and oscillator phase but **no explicit contact,
touchdown, launch_complete, landing-hold state, body height or linear velocity**.
The feed-forward policy must infer lifecycle from proprioception/time.

Gamma.99/lambda.95 and16-control-step (.320s) training buffers put delayed sparse
landing credit largely through critic estimates. Environment episodes continue
across buffer boundaries. Timeout targets bootstrap from the stored current
value in the existing implementation; that warrants a separate semantics review,
not a demonstrated cause or a change made here. Episode-normalized logging rates
are not a division in PPO's stored reward objective.

**No matched settling counterfactual was performed.** Task capture/restore is
explicitly unsupported; native joint/root restoration alone would omit task and
controller history. Negative observed-window return does not prove PPO's causal
preference or identify an attainable alternative action sequence. No new
reward-hacking bug was established. Phase observability and sparse settling
credit were hypotheses, not silently implemented fixes.

## Approved actor-only intervention

User specified **first touchdown**, not already-settled landing; test playback
only, no training. At the first task touchdown latch after confirmed flight,
all subsequent actor inference calls receive **physical elapsed time−1s**.
The internal event clock, critic observations, contact/launch/touchdown/outcome
latches, deadlines, rewards, goal, weights and policy parameters remain unchanged.

The actual47D actor layout places elapsed time at zero-based column6, width1,
division scale1. Saved `normalize_obs=False`, no checkpoint RMS state. Every
call builds normal observations, clones them, overrides just that column;
assertions and a network pre-hook verify every other column is bitwise unchanged,
critic/state tensors unchanged by inference, and the NN receives the expected
input. Latency is next50Hz control boundary, not an intra-control action rewrite.
This temporarily makes the observation resemble pretrigger waiting while the
task remains active; it is **not** a trained landing controller or production API.

## Playback outcomes

|Measurement|0.55m baseline|0.55m intervention|0.65m intervention|
|---|---:|---:|---:|
|First touchdown|.655s|.655s|.625s|
|First changed actor action|none|.660s|.640s|
|Latency after touchdown|—|5ms|15ms|
|Launch qualified|yes|yes|no|
|Global peak base-origin height|.593998m|.593998m|.589451m|
|Strong late commanded pushes|2|0|0|
|Task landing-hold counter maximum|0|.700s|0 (ineligible)|
|Physical stable hold maximum|0|.705s sampled|1.180s|
|Qualified landing latch|none|1.495s|none|
|Recovery completed|none|1.995s|none|
|First done control|3.000s deadline|2.000s recovery|3.000s deadline|
|Physical failure|no|no|no|

At0.55m, launch and first flight are unchanged: root trajectories are bitwise
identical through.660s, before the first changed action.67of133actor calls are
intervened. A small rebound remains (upward episode starts.770s, peak.479m/s
at.805s; renewed support loss.905s), but it fails the strong commanded-extension
diagnostic. Task-defined success is existing qualification, touchdown, quiet
hold and recovery—not merely visual appearance. The hold counter freezes at
.700s after recovery completion; .705s physical-stability sampling includes the
terminal substep. Raw event time advances normally then legitimately freezes
at recovery completion, last value approximately1.995s.

At0.65m, eligible first-flight apex equals the global peak.589451m at.460s,
signed error−.060549m (6.05cm below command). No selected A∧B1 qualification;
its1.180s physically stable hold therefore cannot earn qualified landing or
recovery. No later strong push/support-loss episode observed. Actor-only change
after touchdown cannot increase that already-completed first-flight impulse.
No separate0.65m baseline rerun was performed, so do not infer a matched height-
tracking treatment effect from the two different commands.

The scripted coordinated diagnostic previously exceeded0.65m with unchanged
simulated actuation (peak.764m), but unsafe landing; it is not a global actuator
limit or proof of PPO learnability/hardware capability. These playback results
separate insufficient takeoff at0.65m from landing-phase behavior.

## Verification, retained failures and evidence

All videos H.264/960×720/50fps/250frames/5.000s after accepted trigger.
Stop physics at first done, never reset/post-done step.0.55m intervention holds
the labeled terminal image for3s;0.65m for2s. Source/config/checkpoint/actor and
critic weights unchanged; internal clock/critic/other actor columns/state
assertions passed. Baseline video peak, trigger height and terminal height
reproduced within1e−7; CPU16 root traces match the earlier observer exactly.

Initial0.55m recording exited1 **after recording**, in an overly strict post-run
diagnostic that incorrectly rejected the legitimate terminal clock freeze.
Corrected analysis of saved traces accepted the actual task contract; no second
physics rollout or cherry-picked re-recording. Initial in-memory protection
snapshot was not serialized after that exception; preservation was instead
checked against independent prior audit/baseline hashes and git status. The
0.65m clone explicitly permits legitimate terminal freeze and passed validation.

Temporary evidence root: `/tmp/opencode/jump-exec-20261128/`:

- `post-touchdown-v28/REPORT.md`, `audit.py`, `analyze.py`, `write_report.py`,
  exact/cohort control+physics NPZs, JSON phase/payment tables, manifests.
- `jump-v28-checkpoint7000-trigger-5s.mp4` / `.json` (baseline).
- `jump-v28-touchdown-time-minus1-5s.mp4`, corresponding JSON/physics/actor-input
  validation artifacts; `jump-v28-touchdown-time-minus1-REPORT.md`.
- `jump-v28-touchdown-time-minus1-height065-5s.mp4`, corresponding JSON/NPZ/facts;
  `jump-v28-touchdown-time-minus1-height065-REPORT.md`.
- Temporary scripts `record_v28_touchdown_minus1.py`,
  `touchdown_minus1_observer.py`, `finalize_touchdown_minus1.py` and height065
  clones; commands/provenance are embedded in metadata/reports.

Reproduction of the incentive audit from product root:
```bash
uv run --frozen python /tmp/opencode/jump-exec-20261128/post-touchdown-v28/audit.py
uv run --frozen python /tmp/opencode/jump-exec-20261128/post-touchdown-v28/analyze.py
uv run --frozen python /tmp/opencode/jump-exec-20261128/post-touchdown-v28/write_report.py
```
These commands require the machine-local scripts/checkpoint and are not a new
supported repository CLI. No additional training or broad seed/backend/height
validation was authorized. Product default accounting/observations/playback
remain unchanged. The positive0.55m demonstration motivates a properly approved
phase-observation design/ablation, not automatic promotion based on one trial.
