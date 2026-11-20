---
name: q2-offline-reward-development
description: Run the Q2 offline-reward pipeline from defining r' and recording/relabeling data through training fixed-policy Q_r', versioned artifact metadata, observation/model integration, and matched batched intervention evaluation. Use for existing or new rewards, Q training or artifact validation, deterministic/stochastic/MaxQ/CBF comparisons, and realized-return studies; not an arbitrary reward plug-in or policy-training algorithm.
---

# Q2 Offline Reward, Q Training, and Batch Evaluation

Read `BigRedGym/genAI_skills/AGENTS.md`, `README_MUJOCO.md`, the durable
[offline height-Q documentation](../../../../docs/offline_height_q.md), the
[offline angular-velocity-Q documentation](../../../../docs/offline_angular_velocity_q.md),
the [offline contact-force-Q documentation](../../../../docs/offline_contact_q.md),
and the
[replay/relabel supplement index](../../../../docs/plans/supplements/replay_relabel_q/README.md).
Inspect the implementation and tests before editing. Three concrete offline
reward paths exist; the tree still has no generic reward framework.

Also read [intervention testing](../../../../docs/intervention_testing.md) for the
runtime API and [simulation environment](../../../../environments/simulation/README.md)
for the independent frozen environment. Paths in code examples below are relative
to the **product repo root**, not this skill directory. This skill owns the
end-to-end checklist; reward-specific docs own detailed training recipes and the
intervention guide owns runtime options. Do not create another conflicting guide.

## Start here: choose the work, then freeze its meaning

Distinguish these requests before editing or spending GPU time:

- **New fit of an existing reward:** reuse its spec, relabeler, trainer and
  artifact format. A new checkpoint/dataset is not a new reward implementation.
- **New reward or observation feature:** implement the contracts, recording,
  relabeling, loader and validation described below before training. A different
  filename or reward label does not make an old artifact compatible.
- **Evaluate supplied Q:** load and validate it without retraining or changing
  its normalization/reward thresholds. Training and evaluation are independent.

Record a short approved experiment specification:

1. Reward formula, units, sign (larger return is preferred), inclusive/exclusive
   boundaries, control interval, gamma, terminal reward and continuation.
2. Frozen target policy/checkpoint hash, action sampling/std multiplier,
   observation noise, history and scaling. Distinguish replay behavior policies
   from the fixed continuation policy that FQE evaluates.
3. Raw reward features and separately the actor/Q observation schemas. Mark
   privileged inputs and any deployment limitation explicitly.
4. Dataset IDs, episode-grouped training/validation splits, fit budget/seeds and
   acceptance tests. Freeze reward-calibration data separately from evaluation.
5. Evaluation controllers, thresholds/calibration rule, prediction model,
   optimizer settings, initial states/domain distribution, batch geometry,
   duration/reset rules, seeds, metrics and wall-time/memory limits.

Do not silently change a requested horizon, seed, baseline, sampling distribution
or reset policy for convenience. Ask before changing the approved experiment.
Missing artifacts/features or incompatible metadata are blockers, not permission
to guess, pad observations, retrain, or substitute a policy/backend.

## Pipeline gates and handoffs

### 1. Define r' and make it recordable

Use an existing named reward contract or implement an explicit versioned one.
Write analytic sign/scale/boundary and terminal/timeout tests first. Identify
the exact post-action, pre-reset measurements required by the label. Extend
recorder buffers, append path, replay metadata and schema tests together if
those measurements are absent. Do not reconstruct missing contact histories by
replaying actions into a fresh simulator. Keep reward-only privileged features
separate from deployment observations.

### 2. Collect, split and relabel

Use the collection recipe in the relevant reward doc, checking current parser
`--help`. Save immutable replay snapshots and behavior/target policy identities.
Check live-versus-relabel reward parity, pre-reset successor observations,
episode identity and label distribution. Split whole episodes/runs before
normalization or calibration; fit statistics/physical reward thresholds on the
designated training/calibration pool only. Report label imbalance and coverage.

### 3. Train Q_r' with FQE

Use the reward-specific trainer below, not an imagined universal trainer. Freeze
the target actor and its sampling/noise contract. Record dataset sizes, updates,
effective passes, network, normalization, seed/device and full resolved config.
Validate on disjoint episodes; retain residuals by label class where useful.
Low training loss alone is not Q calibration, ranking quality or intervention
benefit. Choose variants on held-out evidence, not final comparison outcomes.

### 4. Export and validate the artifact plus metadata

Export weights and a versioned manifest together, without overwriting prior
artifacts. Check a save/load round trip, normalization applied exactly once,
finite predictions, action/observation semantics and rejection of incompatible
schemas/policies. The minimum semantic handoff is:

| Contract | Required information / consumer |
|---|---|
| Reward/return | Reward identity/version/formula parameters, units/timing, gamma, failure and timeout conventions; reward spec and Q loader |
| Policy/action | Checkpoint hash, actor config, deterministic/stochastic convention, std multiplier/noise, ordered actions/scales, control dt/history; PolicySpec and artifact wrappers |
| Q observations | Ordered named fields, dimensions, units/frames/timing, preprocessing and normalization; ObservationSpec, LegacyBinding and registered builders |
| Network/artifact | Format/schema, architecture/activation, dimensions, weights/manifest hashes, normalization statistics; loader and optional Torch-to-JAX converter |
| Training evidence | Dataset/run IDs, disjoint split IDs, calibration provenance, updates/seeds/config/revision, held-out reports and supported domain |
| Prediction model | State/action/output specs, per-world parameters, dt/substeps, framework/device/batching/derivatives, asset/config hashes and approximations; DynamicsSpec/ModelIdentity |

Not every legacy manifest contains these richer specs. Current supported formats
use explicit versioned bindings in `learning/intervention/helpers/artifacts.py`;
do not claim metadata has been saved when it exists only in a runtime adapter.
For a new field/format, evolve writers, readers, compatibility checks and tests
together. Never infer field meaning from vector width or a reward name.

Policy and Q may use **different observations**. Resolve their builders
independently for live and predicted states. A schema describes what is needed;
it does not implement a new feature. A new field may require extending native
state export, task-history capture or the predictor. Reject unsupported required
fields rather than inserting zeros. CBF additionally needs a supported JAX Q/
policy architecture and the complete forward derivative path through predicted
observations. Test Torch/JAX outputs and gradients; DLPack is array exchange,
not automatic model conversion. Model specs describe runtime physics resources,
not a mandatory dependency embedded in every Q artifact.

### 5. Evaluate with a frozen protocol

First run a small functional/identity check, then the approved batch. Use
`scripts/test_intervention.py` for the general API; study helpers under
`docs/plans/supplements/intervention_testing/` demonstrate matched simultaneous
comparisons but are **not generic trainers or reward plugins**. Inspect their
fixed reward, task, policy, horizon and precision assumptions before reuse.
Consult the batch protocol below; record actual raw rewards before claiming
realized-return comparisons.

### 6. Verify and hand off

Independently reconstruct returns from per-transition records; verify initial
pairing, counts, timing, failure masks and artifact identities. Report paired
episode/world-level effects and uncertainty, not frame-level pseudo-replicates.
Separate Q calibration, action ranking, controller outcomes and runtime speed.
Save sanitized reports/scripts with the plan, raw data/artifacts outside git;
include exact commands and hashes. Maintain the relevant reward docs, runtime
guide and test catalog without duplicating historical tables in this skill.

## Three concrete reward paths

All paths share `TransitionDataset`, `FQE`, `QNetwork`, `FrozenTrotPolicy`,
`PolicySpec`, `TrainingSpec`, candidate sampling, and `WarpInsertionSnapshot`.
They differ in the reward shape, the terminal convention, and the artifact
identity, so their artifacts are deliberately not interchangeable.

### Height (binary band)

- `learning/offline/contracts.py`: `HeightRewardSpec` has `reference_height_m`,
  `bound_m`, `inside_reward=0.0`, `outside_reward=-1.0`,
  `timing=post_action_pre_reset`, and `terminal_continuation=absorbing_failure`.
  It requires `bound_m >= 0` and `outside_reward < inside_reward`; other timing
  or continuation values fail.
- `learning/offline/rewards.py`: `relabel_height()` reads only
  `successor_height_m` and writes `reward` plus `reward_spec`; the bound is
  inclusive.
- `learning/offline/q_artifact.py`: `HeightQ` requires format `brg-height-q-v1`,
  schema `1`, and return convention
  `discounted_continuing_absorbing_failure`; `save_height_q()` writes the
  height manifest.
- `scripts/train_height_q.py` requires `--height_reference`, `--height_bound`,
  `--gamma`, and `--subset_group`, and defaults the output label to `height_q`.
  It is FQE, not IQL/CQL, and does not optimize a policy.
- `learning/offline/evaluation.py` and `scripts/play_height_q.py` construct
  height rewards and validate height-Q playback; the playback Q input allow-list
  rejects `base_height`, `base_lin_vel`, `contact_forces`, `contacts`,
  `rigid_body_states`, and `root_states`.

### Yaw angular velocity (squared exponential)

- `AngularVelocityRewardSpec` carries `tracking_sigma`, `error_scale`,
  `timing=post_action_pre_reset`, and
  `terminal_continuation=zero_after_terminal`; `failure_value(gamma) == 0.0` for
  any valid gamma. `error_scale` is the task's hard-coded yaw-error divisor, not
  a config field: `Go2Trot._reward_tracking_ang_vel` computes
  `exp(-((cmd - ang_vel) / error_scale)**2 / tracking_sigma)`. Relabeling with
  only `tracking_sigma` silently labels a sharper, different reward.
- `relabel_angular_velocity()` and `angular_velocity_reward()` live in
  `learning/offline/rewards.py`; the label uses `commands[:, 2]` and
  `base_ang_vel[:, 2]` from `next_actor_obs`, located by manifest
  `obs_names`/`obs_dims` through `observation_field_slice()`, never by index.
- `AngularVelocityQ`/`save_angular_velocity_q()` require format
  `brg-angular-vel-q-v1`, return convention
  `discounted_episodic_zero_after_terminal`, and `failure_value == 0.0`.
- `scripts/train_angular_velocity_q.py` requires `--snapshot`, `--checkpoint`,
  `--output`, `--sigma`, `--gamma`, and `--subset_group`; it refuses a `--sigma`
  that differs from the snapshot's recorded
  `env_cfg.reward_settings.tracking_sigma`. `--validation_fraction` adds an
  episode-grouped held-out split and writes a per-fraction report with the loss
  curve, train-sample Bellman residual, and held-out Bellman-residual curve.
- `scripts/evaluate_angular_velocity_q_persistent.py`,
  `scripts/summarize_angular_velocity_q_persistent.py`, and
  `scripts/plot_angular_velocity_tracking.py` are the evaluation, summary, and
  time-domain entry points. `scripts/diagnose_angular_velocity_candidate_ranking.py`
  scores stored candidate actions against realized finite returns (Spearman,
  argmax hit, regret, advantage correlation). The reward is positive, so
  rejection thresholds must be chosen on that scale; height thresholds are
  meaningless here.

### Foot contact force (per-foot peak-load cap)

- `ContactForceRewardSpec` (`learning/offline/contracts.py`) carries
  `foot_names`, `thresholds_bw`, `percentile`, `timing=post_action_pre_reset`,
  and `terminal_continuation=zero_after_terminal`. It fails closed on mismatched
  lengths, non-positive thresholds, a percentile outside `(0, 100)`, and any
  other timing or continuation value.
- The label is `-1` when any foot's post-action vertical load exceeds its own
  threshold, otherwise `0`; exactly zero on true termination
  (`failure_value == 0.0`, no absorbing tail).
- Inputs are `next_contact_forces` (`[N, bodies*3]`), `bodyweight` (`[N, 1]`,
  from the randomised link masses) and `field_metadata.body_names`. All three
  must be recorded (`--replay_fields=contacts`) or the labeller fails; a
  core-only snapshot cannot be relabelled, and replaying recorded actions cannot
  rebuild the state.
- `derive_contact_thresholds()` takes each foot's percentile of the
  per-touchdown peak distribution (>= 5 control steps above 5 % bodyweight,
  peak >= 30 % bodyweight, inside one episode, terminated rows excluded) and is
  applied to the training pool only. Thresholds are **behaviour-relative**: they
  move 5-8 % between deterministic playback and the stochastic training policy,
  so freeze them from the recording in the artifact.
- `ContactQ`/`save_contact_q()` require format `brg-contact-q-v1`, return
  convention `discounted_episodic_zero_after_terminal`, `failure_value == 0.0`,
  and a parseable contact reward spec. `bodyweight` and `contact_forces` are
  privileged and are rejected as Q inputs.
- `scripts/train_contact_q.py` derives (or accepts) the thresholds, prints the
  label rate, fits with `--validation_fraction` for an episode-grouped held-out
  residual curve, and writes `<fraction>_report.json`.
- Label rates are imbalanced (~2.8 % of steps at the 90th-percentile
  thresholds), so report Bellman residuals and value error by label class, and
  note that the label is a landing-impact label: most flagged steps are in the
  first quarter of a stance, so the Q has to anticipate touchdown.

## Generalize with an explicit schema evolution

A new reward needs a new, named contract, not a changed height-artifact label.
Use a reward-specific spec/format or a versioned generalization, and fail closed:

1. Add a reward spec with units, bounds, timing, terminal convention, source
   fields, and reward name. Validate required values in `__post_init__`; do not
   silently default a new required field.
2. Bump or add the replay/Q format identifiers and `SCHEMA_VERSION` (or keep a
   distinct new format) and update every reader. `load_snapshot()` checks exact
   field-set equality, so a new field invalidates old snapshots; migrate
   explicitly or reject them with a clear error.
3. Give the artifact its own format/loader or a versioned generalized loader.
   `HeightQ`/`save_height_q()` must not accept the new reward by overwriting
   `reward_spec`; never relabel a height-trained Q as a new reward.
4. Record provenance: config fingerprint, actor checkpoint and sha256, dataset
   IDs, split and seed, normalization statistics, gamma, failure value, source
   revision, and `validated_domain`. Keep `validation_report_reference` null
   until a real report exists.
5. Update tests, CLI help, and documentation together. A new flag exists only
   after its parser contains it; use current `--help`, not a copied list.

## Reward timing, labels, and deployment inputs

- The label is measured after the action and before reset. For ended rows,
  `next_actor_obs` is the clean pre-reset successor plus recording-only noise;
  it is never the post-reset observation. Preserve that distinction.
- A label may use privileged simulator measurements (clean height, contacts,
  tracking errors) if recorded. The three existing training paths use their
  declared actor-observation contract; future Q observations need not equal
  policy observations, but must have explicit implemented schemas/builders and
  be available in the claimed deployment setting. A privileged Q input limits
  deployability; report it instead of presenting simulation access as hardware
  availability.
- A new reward must be a scalar per transition and use one explicit control
  interval. To match the original PPO reward, reuse
  `learning/offline/training_reward.py`: `TrainingRewardModel.step_terms()`
  masks ordinary terms with `~terminated`, termination terms with `terminated`,
  and multiplies by `env.dt` in the runner's `mask * ((weight * dt) * f())`
  order; `total()` uses the recorded order. Do not reconstruct it from actor
  observations or compare it to a differently scaled label.
- Derive a label from recorded observation fields only when the exact training
  term is reconstructable from those fields. The angular-velocity path is such a
  case: both `commands` and `base_ang_vel` are recorded actor observations, so
  the yaw term is recovered with `observation_field_slice()` and the task's
  `error_scale`/`tracking_sigma`. Do not infer a reward from an observation that
  the task computed with different scaling, smoothing, or masking.
- The task resamples commands inside `_post_decimation_step` and the runner
  computes rewards after `env.step()`, so a recorded transition's label uses the
  **post-resample** command. Read `next_actor_obs` for the label and
  `env.commands` after `env.step()` for live evaluation; a pre-step command
  clone describes the interval that just ended, not the recorded label.
- `successor_height_m` is one recorded scalar. Do not overload it. If the source
  quantity, contact history, controller history, or domain state was not
  recorded, recollect it; a reward cannot be reconstructed from missing data.
- For FQE targets, query the successor observation produced after the action.
  Do not query the reset observation/state. For insertion experiments, query Q
  at the insertion state and use the fresh post-action observation, not a
  reset-centered state.

## Terminal values, bounds, and tails

- `terminated` and `timed_out` are independent. True termination takes
  precedence and uses the explicit terminal convention; timeout alone
  bootstraps from the recorded pre-reset successor. Keep flags separate.
- The height failure value is `outside_reward / (1 - gamma)` because that reward
  is bounded, and the terminal return absorbs `-1` forever. Do not copy the
  `-100.0` value from a test fixture or hard-code a sentinel for a new reward.
  Compute failure/tail values from the new reward's actual bounds and units, and
  reject invalid `gamma`.
- A bounded positive reward usually wants the zero-after-terminal convention
  instead: the label is exactly `0` on a terminal step, `failure_value == 0.0`,
  and `accumulate_return_zero_after_terminal()` adds `gamma**step * reward` while
  alive without a tail. Do not reuse the height accumulator for such a reward.
  Live label computation must mask with `~terminated` before accumulating.
- A finite rollout omits a tail. Compute its lower/upper bound from the actual
  min/max reward; if the reward is continuous and unbounded, there is no valid
  finite tail bound. State truncation or an explicit terminal value instead of
  inventing a bound. Report the omitted tail alongside any surviving return.
  For a `[0, 1]` reward the surviving tail is bounded above by
  `gamma**H / (1 - gamma)` and below by zero.

## Replay collection and leakage
Recording is opt-in and must not change PPO storage or consume training RNG.
The recorder owns a separate generator; keep it separate. Observation
normalization burn-in resets environments, and the first post-burn-in PPO
transition is excluded from replay (`_skip_next_replay`); preserve that order.

`TRANSITION_FIELDS` currently contains `actor_obs`, `action`,
`next_actor_obs`, `successor_height_m`, `terminated`, `timed_out`, `episode_id`,
`step_id`, `env_id`, and `behavior_iteration`. `TransitionRecorder.append()`
records one policy step per control step and rejects `n_policy_steps != 1`.
Adding raw features requires a
recorder buffer, append arguments, manifest fields, dataset validation, and a
format/schema change. Snapshots are immutable, chronological, bounded by
capacity, and never deleted automatically; a wrapped last-N ring loses early
data, so use `--replay_snapshot_interval` when early/late comparisons matter.

Use collection/snapshot seeds explicitly. `nested_subsets(..., group_by="episode")`
groups by the `(env_id, episode_id)` pair, not `episode_id` alone. For held-out
or train/validation splits, split complete groups and assert disjoint
`(run_id, env_id, episode_id)` sets. `concat_datasets()` deduplicates by
`(run_id, env_id, episode_id, step_id)`. Never create leakage with a random
row split of adjacent transitions, and do not choose a threshold on the same
returns used to report it.

## Fit and compare Q fairly

`FQE.compute_target()` is
`r + gamma * (1 - terminated) * mean_a' Q_target(o', a')`, with the explicit
failure value on termination. Freeze the target policy explicitly: checkpoint,
sha256, actor config, observation noise/scales, action convention, control dt,
`n_policy_steps`, and stochastic action sampling. These belong in `PolicySpec`;
changing any changes what Q means.

- Use `--subset_group episode` for nested fractions when temporal groups matter;
  fractions are strictly increasing and end at `1.0`.
- `updates` is the number of optimizer updates, not an epoch count. Report both
  updates and effective passes over each dataset, since equal fractions do not
  imply equal sample counts. Do not compare runs with different rollout or data
  geometry as if only the algorithm changed.
- Observation normalization is fitted on each training subset and stored in the
  artifact. Freeze it during training, evaluation, and inference; do not
  recompute it from evaluation data. Reward scale/units are not silently
  normalized: their scale changes the target and the meaning of thresholds.
- Use `uv run --frozen` and record CPU/GPU device. A training loss is a fit
  diagnostic, not evidence of Q quality; validate on held-out groups or fresh
  simulators separately.
- FQE from a zero-initialized network with a large discount starts far from its
  fixed point: the target scale grows as `1/(1-gamma)` and the reported minibatch
  loss can fall while the held-out residual stays large. Always add an
  episode-disjoint validation split (`episode_split()`,
  `--validation_fraction`) and report the held-out one-step Bellman residual
  (`_bellman_metrics()`, written to the per-fraction training report), not just
  the training loss mean. Select a variant by held-out error, not by the smaller
  displayed loss.
- A candidate-ranking diagnostic is the decisive usefulness test for an offline
  critic: score stored candidate actions with Q, realize their finite returns
  from the same states, and report Spearman, argmax hit rate, top-1 regret, and
  the Q-advantage-versus-realized-advantage correlation. Also report the realized
  within-state spread and its across-seed stability. Low repeated-estimate rank
  reliability can make the diagnostic inconclusive; it is not proof that no
  ranker can help, a formal performance ceiling, or proof of a training bug.

## Artifact, evaluation, and playback

- For the separate headless intervention API, use `learning/intervention/` and
  `scripts/test_intervention.py`; see `docs/intervention_testing.md`. It loads
  height, angular-velocity and contact Q artifacts without training them. Bind
  policy and Q observations separately, validate ordered fields/scales against
  runtime task data, and normalize only in the artifact wrapper. New features
  require a registered observation implementation, not just matching widths.
  CBF additionally requires supported differentiable JAX conversion and model
  outputs. Its two soft penalties are experimental, not certified constraints.
  Keep beta separate from the artifact discount and record any policy mismatch.
- Export atomically (temporary directory then rename), refuse an existing
  destination, and write an exact manifest. Validate shape, positive
  observation standard deviations, finite predictions, format, and schema on
  load. Do not use silent defaults for a missing new field.
- For fixed-action Q calibration/ranking, use fixed states, the same
  candidate actions, repeated stochastic continuations, and preserved trial/
  repetition IDs. Do not sort or re-pair seeds after collection. A candidate
  first action is followed by the frozen policy; predictions must refer to the
  state actually queried.
- Threshold reports need false acceptance, false rejection, ambiguous cases,
  and candidate ranking. Do not reduce a threshold decision to average binary
  success or select it by aggregate error. Keep paired candidate differences,
  covariance across candidates, and effect size (mean difference, variance/SD);
  use a p-value as secondary evidence, not a substitute for the paired estimate.
  Do not claim a noise ceiling from a finite batch.
- A persistent policy intervention is not `Q^pi` validation: choosing actions
  with Q every decision changes the continuation policy. The nominal FQE
  artifact still describes its original target policy, not the intervened one.
  Compare the original PPO return against the height/new-reward return
  with `training_reward.py` / `reward_tradeoff.py`; report the tradeoff and
  missing-feature limitations explicitly.
- `maxq` selects the highest Q among eight stochastic draws. `rejection`
  selects the first draw with `Q >= threshold`, otherwise falls back to max-Q.
  The policy mean is not a candidate in either mode; fallback is a behavior, not
  a safety guarantee. Do not confuse rejection's eight stochastic draws with
  `rollout_threshold`'s mean-plus-eight controller.
- `WarpInsertionSnapshot` and the k-th-prefix protocol are restricted
  Go2Trot/Warp experimental adapters, not a generic restore API. Restoring a
  snapshot does not prove deterministic long-horizon replay; a repeated prefix
  can diverge. Keep the insertion-state device, task flags, history, and domain
  state checks, and compare each `insert_step` only against its own measured
  return. Headless playback is a wiring smoke, not viewer or Q-quality evidence;
  manual CPU viewer validation remains separate.

## Matched batch evaluation protocol

### Specify controllers and geometry explicitly

- `plain` in the general tester is **deterministic mean**, not a sampled action.
  Name stochastic plain separately and record its std/noise distribution.
  Include deterministic plain when evaluating CBF: comparing only to stochastic
  plain cannot isolate improvement over CBF's own mean-action nominal policy.
- MaxQ chooses the highest-Q stochastic candidate; record K, std multiplier,
  whether the mean is included, tie order and invalid-candidate handling. Legacy
  studies used8draws without the mean; nearest-feasible uses mean-plus-draws.
  Pair Gaussian perturbations across stochastic/MaxQ branches when requested.
  Reducing std changes the behavior distribution even with the same policy hash.
- CBF currently uses unconstrained soft penalties and fixed-budget Adam, not a
  hard QP. State all settings. Current defaults: prediction physicsfloat32,
  inherited solver tolerance (1e-8 in the measured Go2 model), float64 Q/policy
  proxy/Adam,2updates,lr0.03,beta0.9,tau0.1,m_b=m_c=10. Confirm current parser and
  source; historical helpers may explicitly pinfloat64. Prediction settings
  must not silently change evaluator physics. These are experimental defaults,
  not task-independent optimal values or a safety guarantee.
- Ordinary inference/selection/CBF support batched inputs. MPPI currently rejects
  multiple independent evaluator worlds (B>1); its K candidate worlds are not
  B independent experiments. Never silently serialize an unsupported request.
- Within a batch, worlds may have varied randomized domains. Across methods,
  pair the **same domain and starting state by world ID**: masses, friction,
  gains, native state/warmstart, commands, gait phase and task/action history.
  A common seed alone does not prove equality. Save and verify snapshots; use
  explicit numerical tolerances where approved, retain differences and do not
  claim bitwise long-horizon Warp replay.
- If the user asks for no sequential runs, methods must advance together in
  the evaluator batch. Capacity-check the combined geometry; don't silently
  substitute separately completed runs. Per-world dynamic solver parameters
  can support a single vmapped sweep; prove equivalence to fixed settings first.
  Never change objective scaling by averaging losses across worlds.

### Freeze duration, thresholds and comparisons

- State steps **and seconds**:1000steps at0.02s is20seconds. Configure the episode
  limit accordingly for continuous runs. Four5-second episodes are not one
  continuous20-second trial; neither is a250-step first-episode subset. Obtain
  approval before shortening, resetting or changing which episodes count.
- Specify fresh-reset versus mid-gait insertion starts, prefix duration,
  observation noise, held/resampled commands and pushes. Begin intervention and
  reward accumulation at the agreed step; compilation/warmup must not advance
  the evaluator or consume measured RNG/plan state.
- Freeze physical reward thresholds separately from the **Q threshold theta**.
  Calibrate theta on independent designated data under the stated nominal policy;
  do not reuse arbitrary values across reward scales. A median-Q set is a return
  superlevel set, not a physical safety label. Reuse fixed calibration when
  comparing new seeds/configurations unless recalibration is explicitly planned.
- Check policy identity beyond hash: noise, std, normalization, observation
  timing/history and deterministic versus stochastic continuation matter. A
  mismatch override is an explicitly recorded experiment, not a compatibility
  fix or evidence that Q estimates the changed nominal return.
- Preserve retained-baseline provenance. Comparisons to previous runs must have
  matching contracts/initial states and disclose batch-layout/numerical drift.
  Never rerun a baseline the user explicitly asked to retain, or present a
  cross-run comparison as a simultaneous paired experiment.

### Record enough to answer the actual questions

At every transition, retain method/config, seed/world/episode/step, active mask,
actual action, **raw r'**, reward source features (e.g. height or per-foot load
and bodyweight), pre-reset failure/timeout flags and task tracking metrics.
Record initial states/model parameters and exact artifact/config hashes.
For CBF, also record numerical status, both final margins, predicted successor
margin, actual pre-reset successor nominal Q, and action change. Capture the
last successor explicitly; shifting next-row logs loses the final transition.

- Realized return is `sum_t gamma**t * r'_t` with the declared failure convention
  and horizon. Score the first post-action reward with weight1. Distinguish
  finite horizon, analytic absorbing continuation and bootstrapped estimates;
  a Q estimate must not be substituted for a missing measured reward.
- Contact exceedance totals alone cannot reconstruct discounted contact return:
  timestamps are required. Physical exceedance on a terminal frame can be
  reported separately even when the contact reward is masked tozero.
- Report physical contact exceedance, return, tracking, height, failures/exposure,
  action-change frequency/magnitude and runtime. Keep physical threshold
  violations separate from learned-Q set occupancy. Do not drop failed worlds
  or reset them into a survivor-only comparison without disclosing the protocol.
- Use paired world/episode units for bootstrap intervals, stratify by seed when
  appropriate, report per-seed effects and distinguish pointwise from adjusted
  intervals. Frames are correlated, not independent replicates. No detected
  difference is not equivalence, and a favorable single seed is not robustness.
- Time warmed controller calls with GPU synchronization and state what capture,
  exchange, physics, logging, startup and compilation are included. Do not compare
  an isolated solve against a prior full-step time as a precise speedup. The50ms
  single-robot target is not a batch simulation deadline. Record throughput,
  memory and total elapsed time; honor agreed wall-time guards and mark timeout
  outputs incomplete rather than shortening the horizon silently.

### Check predicted feasibility against actual successors

For the current action-referenced convention, define
`b = Q(s,a)-theta` and
`c = Q(F(s,a),pi(F(s,a)))-theta-(1-beta)*b`, with0<beta<=1.
Closed-set predicted feasibility requires **both b>=0 and c>=0**, not merely a
finite optimizer result. It implies predicted successor margin
`c+(1-beta)*b>=0`, not guaranteed membership in the actual evaluator.

Count actual `Q(s',pi(s'))<theta` among live transitions with both predicted
margins satisfied; report numerator, denominator, terminal handling, near-zero
precision/tolerance choices and missing observations. Report direct predicted
successor-membership checks separately when b/c feasibility was not required.
Keep raw terminal-state neural Q separate from artifact terminal continuation.
Existing m1/30/100 logs without successor Q cannot answer this retrospectively;
never reconstruct nominal successor Q from the next chosen-action Q margin.

## Environment and validation handoff

For the current Linux NVIDIA simulation stack, use the independent project from
the product root; it avoids requiring optional VSim/Unitree installations:

```bash
uv sync --project environments/simulation --frozen
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation --frozen \
  python environments/simulation/check_gpu.py
uv run --project environments/simulation --frozen python scripts/train_contact_q.py --help
uv run --project environments/simulation --frozen python scripts/test_intervention.py --help
```

The three reward-specific docs above own full training invocations; inspect the
selected trainer's current parser before filling paths/budgets. For an existing
compatible Q, the generic evaluator pattern is (supply real paths and a calibrated
theta; this example is not itself a matched multi-method20-second study):

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --project environments/simulation --frozen \
  python scripts/test_intervention.py --method cbf --policy <checkpoint.pt> \
  --q-artifact <artifact-directory> --threshold <calibrated-theta> \
  --batch-size <B> --steps <steps> --seed <seed> --output <new-output-directory>
```

The generic runner's task episode limit/reset behavior still applies; `--steps`
alone does not change it. Read the matched-study helper/source when continuous
episodes or simultaneous methods are required; extend approved code rather than
invent CLI flags. The tester does not automatically implement every new reward's
raw-return logger, stochastic baseline or metadata schema.

Minimum gates: analytic reward/terminal tests; episode split/schema/round-trip
tests; loader/action/observation compatibility; Torch/JAX parity and forward
derivatives when CBF is used; real model/history/domain/partial-reset checks;
small functional evaluation; independent recorded-return reconstruction. Consult
`tests/TEST_CATALOG.md` and the testing skill for exact markers/oracles. Default
pytest does not include all colocated or GPU tests. A locked environment install,
skipped GPU test, low Bellman loss or finite action is not end-to-end evidence.

## Current reference commands
All three reward paths have implemented entry points; do not invent flags. For a new
reward, add its own parser first.

```bash
uv run --frozen python scripts/train.py --help
uv run --frozen python scripts/train_height_q.py --help
uv run --frozen python scripts/evaluate_height_q.py --help
uv run --frozen python scripts/play_height_q.py --help
uv run --frozen python scripts/train_angular_velocity_q.py --help
uv run --frozen python scripts/evaluate_angular_velocity_q_persistent.py --help
uv run --frozen python scripts/summarize_angular_velocity_q_persistent.py --help
uv run --frozen python scripts/plot_angular_velocity_tracking.py --help
uv run --frozen python scripts/train_contact_q.py --help
uv run --frozen python -m pytest tests/unit_tests/test_offline_replay.py \
  tests/unit_tests/test_height_fqe.py tests/unit_tests/test_height_q_playback.py \
  tests/unit_tests/test_angular_velocity_q.py tests/unit_tests/test_contact_q.py -q
uv run --frozen python -m pytest -q
```

Add focused tests for zero/sign/scale, inclusive boundaries,
terminal-versus-timeout target, schema rejection, split disjointness, artifact
round-trip, cross-reward artifact rejection, and the no-tail accumulator. Do not
commit logs, artifacts, or any file over 100 KiB.

Simulator evidence for a new reward needs the same identity gates as height:
checkpoint hash, artifact spec, environment `config_fingerprint`, lane fidelity,
a one-step CPU/GPU Q check, a live reward-parity check against the task method,
and an identical-controller negative control. Warp restore is not bitwise: a
continuous reward exposes roundoff that a binary reward hides, so pin discrete
fields exactly and give the continuous return an explicit small bound (and
report the H500 duplicate-rollout difference as a replay noise floor).
