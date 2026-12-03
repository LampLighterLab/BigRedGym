---
name: q2-rl-development
description: Design, implement, or review Q2 reinforcement-learning behavior, including observations, actions, rewards, PPO2, SAC, actors and critics, storage, normalization, runner data flow, and tuning methodology. Use for changes under learning/, reward or observation code in task classes, algorithm hyperparameters, network architecture, rollout geometry, inference, checkpoint state, or training-quality claims.
---

# Q2 RL Development

Read `genAI_skills/AGENTS.md`, the selected task and runner config, the active runner and
algorithm, and their focused tests. Confirm which configured class names are
actually instantiated; the tree includes legacy and experimental paths.

## Trace data before editing

For the main on-policy path, trace one update end to end:

1. Actor/critic observation names are resolved from environment attributes.
2. `TaskSkeleton.get_state()` divides named states by configured scales.
3. The actor emits actions; runner assignment multiplies action states by
   their scales.
4. The environment steps the backend for its configured decimation.
5. `DictStorage` records transitions for the collected temporal horizon.
6. `PPO2` performs repeated optimizer minibatches. Check that normalizers do
   not recount those samples as fresh rollout data.
7. The logger records total and per-term episode metrics and checkpoints model,
   optimizer, iteration, and normalization state.

Do not infer behavior from a config field alone; find its consumer.

## Observations and actions

- Keep actor and critic observation lists explicit. Every listed attribute must
  exist with stable shape; every scaled attribute needs a scaling entry.
- Keep canonical joint/body order at the task boundary. Express semantic
  subsets with cached `RobotLayout` group indices, not slices.
- Keep inference deterministic: switch modules/normalizers to evaluation mode
  and use clean observations. Noise belongs only in rollout collection.
- Update observation statistics once per fresh rollout population. Freeze them
  during repeated optimizer epochs, and save/load them with the policy.
- Trace tensor provenance before adding validation. Validate external config
  and public interface inputs, but trust tensors that the immediately preceding
  internal code constructed to a known shape, dtype, and device. Do not recast
  and then verify them before assignment; direct tensor operations already fail
  when an internal invariant is wrong.

## Rewards

The on-policy runner multiplies reward values by control dt and masks ordinary
rewards on physical termination. Event bonuses therefore need explicit dt
compensation and separate terminal adapters where appropriate; do not double
integrate continuous costs. Keep reward readers pure and preserve physics-substep
events until the control-step read. For `go2jump`, velocity commands become two
event inputs, changing observation width and preventing direct trot checkpoint
reuse. See the jump section in `genAI_skills/README_MUJOCO.md`.
For default jump launch shaping, log velocity and delay rates separately, gate
them only on post-trigger supported samples, and permanently stop on confirmed
flight. Opt-in launch-exit ablations may instead keep shaping/delay through
unsupported samples until a body-velocity criterion is achieved. Persist and
restore the runtime exit selector; never infer it from reward coefficients.
For contact-and-velocity exit, require both on the same physics sample, not
independently latched achievements. Keep launch completion separate from
unchanged landing recovery: lifecycle termination can still precede achievement.
An opt-in qualified-landing contract must gate both the settled-landing payment
and successful recovery outcome on valid launch achievement; masking only the
reward leaves the cost-escaping lifecycle shortcut intact. Preserve safety
penalties and deadlines for unqualified attempts. Persist the qualification
selector independently of launch exit and coefficients; legacy artifacts must
restore explicit legacy semantics. Removing a shortcut can increase sparsity,
so evaluate physical discovery separately from indicator correctness.
Report integration exposure accurately when comparing supported-only legacy
scores with all-launch treatment scores. These are different masks, not directly
interchangeable physical metrics. Actor observations must not gain privileged
body/COM linear velocity merely because rewards/events use it.
Retain the finite height guard even on masked samples; no credit is due for a
target already reached while supported. Never infer readiness improvement from
a reward that starts only after an accepted trigger.
For readiness shaping, keep best-hold progress and first-completion pulses
separate from continuous reward rates. Do not reset their history on contact
flicker or rejected triggers. Use direct opt-in task counters in addition to
rolling reward averages to distinguish generated readiness events, credited
payments and actual trigger exposure. A strict instantaneous predicate can
still make a progress reward sparse.

For post-touchdown settling progress, keep a separate uninterrupted stable-hold
timer and per-event historical best; reuse the readiness stability predicate,
not its pre-trigger eligibility mask. Require an accepted event, confirmed
flight and touchdown, but not ballistic launch qualification for this shaping.
Rebounds break the current hold without erasing best progress; operator rearm
resets the event history but must preserve already-earned control-step pulses.
Keep successful landing/recovery qualification and safety termination separate.
Discrete best-hold increments use the same single control-dt compensation as
other progress payments. A bounded, correct implementation is not evidence of
learned settling, and zero progress can still reflect the hard predicate's
sparsity. Report launch, settling and failure outcomes by commanded height.

If quiet crouching satisfies stability but normal standing is required, put an
explicit measured standing-height band in the shared predicate rather than
silently treating stillness as posture recovery. Measure the nominal loaded
standing equilibrium, not only configured reset height; body origin and COM
are different references. Keep pre-trigger readiness, post-touchdown progress
and qualified landing consistent, without applying the standing preference to
launch/flight or leaking privileged height into actor observations. New height
config requirements and old-artifact compatibility must be explicit. A hard
band can increase sparsity and does not by itself constrain every joint pose.

For launch-score ablations, keep the product's quadratic default unless the
experiment explicitly selects another form. Compare policies using physical
velocity/events and the same physics-integrated diagnostic score: changing
`q²` to `q` increases reward even for unchanged motion. The jump study launcher
persists runtime-only form selection in branch metadata, and its evaluator
restores that selection; a config-source snapshot alone does not capture it.
Generic training resume does not restore this study-only selector automatically.

For concave `2q-q²` launch shaping, retain clipped q∈[0,1], the finite remaining-
height guard and no target-already-reached credit. Stronger small-ascent reward
does not guarantee growing oscillation amplitude: sustained moderate pulses can
also accumulate credit. Evaluate fixed intermediate checkpoints using physical
upward maxima, valid takeoffs and common diagnostic score math; select the final
checkpoint in advance rather than cherry-picking a transient oscillation.

For best-attained launch shaping, separate accounting from score form and exit
criteria. Pay increments of the selected score of historical best clipped ratio,
not repeated time occupancy; persist/reset history only per world/event reset.
Discrete progress increments must not receive physics dt and must compensate
the runner's control-dt multiplier exactly once. Preserve raw integrated common
diagnostics, delay and qualification. A bounded payment and an integrated rate
are not weight-scale equivalent; anti-farming correctness alone is not evidence
of better learned motion. Persist accounting in runtime metadata.

For exploration-reset ablations, restore and audit the checkpoint before changing
the actor's state-independent `std` Parameter in place under `torch.no_grad()`.
Keep Parameter identity and learnability; clearing its optimizer entry is a
separate explicit treatment choice, not a generic resume requirement. Verify
all other actor/critic and optimizer state is unchanged. A one-time reset is
not a freeze or floor: log per-action initial/final sigma and its training
trajectory, readiness disruption and physical launch evidence. Deterministic
mean-policy evaluation does not directly sample the exploration sigma.

For reward-coefficient ablations, compare unweighted component values and
physics-integrated normalized diagnostics, not the mechanically rescaled logged
reward. Keep other coefficients, checkpoint/optimizer state, sigma and rollout
geometry fixed; persist experiment-local overrides in saved configs and verify
their round-trip before training. Do not silently promote treatment defaults.

- A nonzero runner-config weight selects `_reward_<name>`; zero weights should
  remove unused computation. Each reward returns shape `[num_envs]`.
- `_sqrdexp(error)` is maximized when `error == 0`. Write down the intended
  optimum before coding; do not pass a raw target quantity whose optimum is
  elsewhere.
- Use means for comparable per-joint penalties so magnitude transfers across
  robots. Use sums only when physical total magnitude is intended and tested.
- Keep termination handling separate from ordinary weighted rewards.
- When changing reward math, add a small test for its zero point, sign, scale,
  shape, and boundary behavior before training.

## Deployment-aligned action and command timing

- Keep actor raw commands separate from persistent applied residual targets.
  Apply anisotropic action scaling once, then the deployed EMA exactly once per
  policy tick before PD and action-change accounting. Observation history must
  expose the previous applied residual, not a newly rebound raw target.
- A world reset may clear filter/history/phase; an operator event rearm must
  preserve them if deployment does. Test nonzero history and multiple event
  cycles without resetting the physical world. Constructor/public-reset warmup
  steps and partial resets need separate first-observable-phase tests.
- Separate software trigger permission and the actor clock from reward-only
  readiness/contact/landing detectors. If deployment time runs until explicit
  operator reset, do not freeze it at a simulation deadline or reset at touchdown.
  Schedule commands at a policy-observation boundary, not halfway through a
  physics-decimated step; one command per training episode does not enforce one
  physical hop.
- Version controller contracts explicitly and fail on unversioned artifacts.
  Use explicit legacy snapshots in historical regression fixtures rather than
  silently copying new task defaults into a fake old run. Numerical 47-input
  parity does not certify actuator limits, hardware timing or safe recovery.
- A nominal scripted capability failure is not permission to tune gains,
  preload filter state, inject velocity or ignore forbidden contacts. Retain all
  failed trials and obtain direction before changing the controller or training.

## Rollout and optimizer geometry

Treat these as separate controls:

- `algorithm.rollout_size`: total new transition samples collected per update;
  together with `num_envs`, it determines consecutive steps per environment.
- `batch_size`: optimizer minibatch size.
- `max_gradient_steps`: number of actor/critic optimization steps.

When comparing backends or configurations, hold temporal horizon and collected
sample count constant unless that variable is the experiment. Equal minibatch
size alone does not make two PPO experiments equivalent.

For temporal-horizon ablations, report consecutive steps and simulated seconds
per world, not just total rollout samples. Holding samples/update fixed while
reducing worlds increases direct GAE coverage but also changes concurrent diversity,
RNG population and GPU utilization. Environments continue across rollout boundaries;
GAE bootstraps the last next-state value rather than directly propagating rewards
across cleared buffers. Unaligned triggers can still fall near a long buffer's end.
Keep gamma/lambda unchanged in an isolated horizon test and acknowledge their
remaining temporal attenuation. Persist actual geometry and additional-update
budget in experiment artifacts, not merely intended command-line settings.

Discount and GAE values may be derived from physical horizons and control dt.
Re-run frequency conversion rather than editing derived values.

## Offline fixed-policy value estimation

- Distinguish fixed-policy evaluation from policy improvement. FQE estimates
  `Q^{pi}` for a frozen policy; IQL/CQL-style updates target a new policy.
- Fix the continuation policy explicitly: checkpoint, stochastic action
  sampling, observation-noise convention, action units, discount, and terminal
  semantics. A pooled behavior dataset does not define a continuation policy.
- Relabel only from recorded measurements that actually exist. Height, pitch/roll,
  and joint-velocity rewards can be derived from clean task state; recording only
  actor observations is not enough for arbitrary future rewards.
- Keep privileged measurements out of runtime Q inputs unless they exist at
  deployment. A label may use simulator ground truth while the critic uses only
  actor-observable fields; report the resulting partial-observability limitation.
- Handle true termination and timeout separately. A continuing-return Q needs an
  explicit absorbing-failure convention, and a finite rollout omits a discounted
  tail that must be reported.
- Treat decreasing Q error with dataset size as a hypothesis. Evaluate nested
  subsets, multiple seeds, independent initial states, candidate actions, and
  threshold false acceptance; aggregate error alone does not establish filter
  suitability.

## Evidence workflow

1. State the proposed mechanism and a result that would falsify it.
2. Predict direction and useful numeric bounds before running.
3. Add a unit test for deterministic math, storage, normalization, inference,
   or checkpoint behavior.
4. Run same-seed, same-task, same rollout-geometry before/after experiments.
5. Compare per-term rewards, episode duration/survival, action statistics,
   losses/KL, throughput, and domain-relevant physical metrics. Do not select
   only on aggregate reward or a viewer impression.
6. Record consequential failed or invalid evidence in
   [limitations and validation scope](../../../genAI_skills/README_MUJOCO.md#limitations-and-validation-scope). Keep tuning changes numerically explicit
   and separate from algorithm/refactor changes.

Validate with focused learning tests and then:

```bash
uv run --frozen python -m pytest -q
```

The current portable suite does not exercise real PPO updates or checkpoint
save/load/resume. Treat those checks as separate validation work when
required by a change; see the [limitations and validation scope](../../../genAI_skills/README_MUJOCO.md#limitations-and-validation-scope).
