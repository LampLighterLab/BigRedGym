# Feasibility Assessment: Learning Rhythm-Synchronized Motion for Unitree Go2

**Course:** MAE 5110 final project (candidate direction) · **Team:** Huaijin Hu (hh833), Zoey Mo (zm73)
**Date:** 2026-11-19 · **Status:** assessment only. Nothing was implemented, trained, committed, or deployed.
**Audience:** the team, for the go/no-go decision. §12 is written so it can be sent to Prof. Heim.
**Related:** course-level context in [`../README.md`](../README.md).

> **Recommendation: CONDITIONAL GO, for a narrowed project.**
>
> - **Task:** tempo-conditioned rhythmic **squatting** (body-height oscillation in four-foot stance), synchronized to an external beat.
> - **Framing:** a study of *what limits synchronization*, anticipation or physical response.
> - **Baseline:** deliberately strong and non-learning: the existing policy plus a constant time advance.
>
> The demonstration is low-risk: simulation evidence below shows the existing Go2Height policy can already be synchronized at 0.5–1.5 Hz. The research claim is the risky part. "Phase conditioning improves synchronization" does **not** survive the strong baseline at ordinary tempos. The conditions and dates are in §13.

## Evidence labels

| Label | Meaning |
|---|---|
| **V-local** | Read from files in `~/MAE5110` on 2026-11-19 (code, configs, logs, checkpoints). |
| **V-GitHub** | Read through the GitHub API on 2026-11-19: upstream branches, pull requests, the pinned Unitree SDK source. |
| **V-web** | Literature details confirmed by web search or reading during this assessment. |
| **V-probe** | Measured during this assessment with a CPU-only simulation probe of the existing, frozen Go2Height checkpoint (Appendix A). Simulation only, nominal ground, no hardware. |
| **Estimate** | Back-of-envelope calculation; the formula is shown. |
| **Reported** | Stated by the team, not found in any accessible source. |
| **Unverified** | Must be checked (course staff, Canvas, Ed, hardware). |

---

## 1. Executive Summary

### Key findings

1. **The existing Go2Height policy already produces rhythmic squats in simulation, but late.**
   - Commanded with sinusoidal base heights at 0.25–1.5 Hz and 3–6 cm amplitude, it reaches 0.89–0.99 of the commanded amplitude.
   - It lags by an almost constant **105–150 ms**, i.e. the phase lag grows from 10° at 0.25 Hz to 80° at 1.5 Hz.
   - At 2 Hz the gain falls to 0.5, and at 3 Hz to 0.27. (V-probe)
2. **A constant 135 ms command advance removes the lag without any learning.**
   - The frozen policy, fed its command 135 ms early, has a residual lag of −24 to +14 ms at 0.5–1.5 Hz with gain 0.90–1.00 (mean over gait phases). This includes 0.75 and 1.25 Hz, which were not used to choose the advance. (V-probe)
   - These values sit well inside the ±70 ms tolerance used to score beat trackers and the +45 ms audio-lead detectability threshold for audio-video sync (V-web).
   - **Implication:** a simulated beat-synchronized squat needs no new learning, and "phase conditioning reduces lag" is not a defensible contribution by itself.
3. **Physics, not information, limits faster or larger squats.**
   - With the advance at 2 Hz and 6 cm, the normalized peak vertical acceleration A(2πf)²/g ≈ 0.97, and the total foot normal force drops to **0 % of body weight** (feet unload).
   - Calf joint speed briefly exceeds its URDF limit by up to 1.66× at 6 cm amplitude, with the existing trotting policy. (V-probe)
4. **Beat-synchronized stepping is already done.**
   - Hou et al. (ICRA 2025, arXiv 2503.04063) align Go1 footfalls with music beats using RL and oscillators at 89.6, 120 and 181.8 BPM.
   - In our own class, PR #20 has the Go2 box-stepping to a 70 BPM beat clock.
   - Hou et al. report no held-out tempos, no abrupt tempo changes, no body-motion rhythm, no comparison against delay-compensated tracking, and only qualitative hardware results. (V-web, V-GitHub)
5. **Hardest obstacle: the training and deployment control configurations do not match.** On the existing policy in simulation:
   - The deployment default action filter (EMA, τ = 95 ms) alone makes a *standing* robot oscillate, with 30–39° tilt.
   - The default deployment damping (Kd = 2.0) diverges numerically at the 20 ms training physics step.
   - All deployment defaults together flip one robot and drive the calf 0.35 rad past its limit. (V-probe)

   This must be decided before any final training (gate G0, §9).
6. **Time is tight but workable.**
   - Training is cheap: 18–20 min per 500 iterations on the local GPU (V-local).
   - About 6–8 working days remain before the Nov 30–Dec 6 sim-to-real week, which comes from the syllabus (Reported). Thanksgiving falls on Nov 26.

### Recommended project

- **Question.** What limits a learned quadruped's synchronization to an external beat, anticipation or physical response? Does explicit beat-phase and tempo conditioning extend the *synchronized amplitude–tempo envelope* beyond delay-compensated reactive tracking?
- **Primary hypothesis (H1).** At 4 cm squat amplitude, a phase/tempo-conditioned PPO policy (C) stays synchronized up to a higher squat frequency than a reactive PPO tracker trained on the same references and run with its best constant time advance (B′+adv). Success is defined numerically in §3.3.
- **Secondary hypothesis (H2).** For every controller, the envelope boundary follows constant normalized vertical acceleration κ = A(2πf)²/g rather than constant frequency.
- **Minimum credible result**, whichever way H1 comes out: across ≥ 3 seeds per condition in deploy-matched simulation, sync metrics for C, B′+adv and B0+adv at training and held-out tempos, with confidence intervals, plus one supervised hardware squat run at about 1 Hz with measured asynchrony.

---

## 2. Scientific Motivation and Literature

### 2.1 Why rhythm is a meaningful robot-learning problem

Synchronizing a contact-constrained, underactuated body to an external clock makes three things measurable:

1. the controller's response delay and bandwidth;
2. physical feasibility limits (contact unloading, joint speed, torque);
3. how a controller copes with tempo changes.

Human sensorimotor-synchronization research supplies ready-made concepts and metrics: asynchrony, anticipation, phase correction. Music information retrieval supplies beat-tracking tools and tolerance conventions. These make rhythmic motion unusually easy to *score* objectively, which suits a course that values "insight over novelty".

### 2.2 Representative literature

Venues were confirmed this session (V-web) unless a claim is marked otherwise.

| Area | What is established | Representative work | Relevance to us |
|---|---|---|---|
| Clock / phase-conditioned RL | Policies conditioned on a cyclic phase learn periodic behaviors and transfer to hardware. | **Siekmann et al., ICRA 2021**: periodic reward composition with a cycle-time clock; all common bipedal gaits on Cassie. **Shao et al., RA-L 2022**: per-foot phases as the interface between a gait generator and an RL policy; gait transitions on hardware. **Margolis & Agrawal, CoRL 2022 ("Walk These Ways")**: one Go1 policy conditioned on gait frequency, phase and posture parameters; the paper lists "rhythmic dance" among behaviors scripted through those parameters. **Peng et al., SIGGRAPH/TOG 2018 (DeepMimic)**: phase-aware imitation policies. | The mechanism is already in our code: Go2Trot/Go2Height observe a gait clock (sin/cos phase plus a 1–3 Hz frequency). |
| CPGs and oscillators combined with RL | Oscillators provide the rhythm; learning modulates them. | **Ijspeert, Neural Networks 2008**: CPG review. **Iscen et al., CoRL 2018 (PMTG)**: policies modulating trajectory generators. **Bellegarda & Ijspeert, RA-L 2022 (CPG-RL)**: the policy sets oscillator amplitude and frequency; Unitree A1 hardware. **Righetti, Buchli & Ijspeert, Physica D 2006**: adaptive-frequency oscillators that entrain to a periodic input without signal processing. | Basis for Approach D (§5): phase estimation and entrainment. |
| Music-synchronized legged robots | Beat-locked stepping and beat-triggered dance exist on real robots. | **Yoshii et al., IROS 2007**: a biped steps in time with beats tracked in real time; it needed about 25 s to re-synchronize after a tempo change. **Bi, Fankhauser, Bellicoso & Hutter, IROS 2018**: ANYmal picks moves from a library at each beat via a Markov chain; delays are estimated online and compensated with feedforward plus feedback (not RL). **Hou et al., ICRA 2025 (arXiv 2503.04063)**: see the paragraph below this table. **LampLighterLab/BigRedGym PR #20** (classmates, V-GitHub): Go2 waltz box step at 70 BPM using a beat clock, a CPG-style reference and residual RL; that team reports simulated touchdowns within 0.02 s of the beat. | Directly overlaps any *stepping* project. Squat-based rhythm and the anticipation-versus-physics question are not covered. |
| Motion tracking / expressive RL | Imitation of reference motions, including dance. | DeepMimic (above). **Cheng et al., RSS 2024 (ExBody)**: humanoid upper-body imitation, including dancing with a person. | Tempo is implicit in the reference clip; these policies are not tempo-conditioned. |
| Music-to-motion generation | Generative models map music to dance kinematics. | **Tseng et al., CVPR 2023 (EDGE)**: diffusion-based dance generation. **arXiv 2405.19743** ("May the Dance be with You"): RL with a music–motion rhythm reward for non-humanoid agents. **arXiv 2512.23650** (RoboPerform): audio-conditioned humanoid locomotion. | Out of scope: choreography, not synchronization control. |
| Human sensorimotor synchronization | People anticipate the beat (taps come tens of ms early) and correct phase and period errors. | **Repp, Psychonomic Bull. Rev. 2005**; **Repp & Su, Psychonomic Bull. Rev. 2013**. | Defines asynchrony metrics and the concept of anticipation. |
| Beat tracking, evaluation, audio-video perception | Mature offline and online beat trackers; ±70 ms scoring tolerance; perceptual sync thresholds. | **Ellis, JNMR 2007**: dynamic-programming beat tracker, the basis of `librosa.beat.beat_track`. **Böck et al., ACM MM 2016 (madmom)**: `DBNBeatTracker` gained a live mode in v0.15. **Raffel et al., ISMIR 2014 (mir_eval)**: 0.07 s F-measure window. **ITU-R BT.1359-1**: audio-video detectability about +45 ms (audio early) to −125 ms (audio late). | The music pipeline (§8) and the success thresholds (§7). |

**Hou et al., ICRA 2025 (arXiv 2503.04063)**, read in full by a fetch subagent:

- **Setup:** Unitree Go1 in Isaac Gym.
- **Method:** a low-level RL "phase tracker", plus force-feedback oscillators, plus a learned high-level phase modulator. The modulator observes music tempo and phase.
- **Training data:** offline AIST++ music.
- **Deployment:** a real-time microphone, with median filtering of the tempo estimate.
- **Synchronized event:** one foot's footfall timing.
- **Evaluation:** simulation tests at 89.6, 120 and 181.8 BPM, reporting the time difference between kinematic and musical beats (units not stated in the table; 0.01–0.06).
- **Not reported:** held-out tempos, abrupt tempo changes. Hardware results are qualitative.

### 2.3 Established versus open

**Established (do not claim as novel):**

- clock- or phase-conditioned RL for periodic motion;
- gait-frequency-conditioned quadruped policies;
- beat-locked stepping on a quadruped, with RL and hardware (Hou et al. 2025);
- oscillator entrainment;
- delay compensation for dancing robots (Bi et al. 2018);
- offline and online beat tracking.

**Open, or at least not reported in the works we read** (the search, about 25 queries, was not exhaustive):

1. A controlled comparison of phase/tempo-conditioned RL against *delay-compensated* reactive tracking for rhythmic body motion.
2. The *synchronized amplitude–tempo envelope* of a quadruped, and whether learning moves it relative to the contact-unloading bound.
3. Tempo generalization (held-out tempos) and abrupt-tempo-change behavior of learned rhythmic controllers.
4. Quantitative hardware synchronization error for learned quadruped rhythm.

---

## 3. Research Gap and Recommended Hypothesis

### 3.1 Critique of the candidate questions

| Candidate question | What this assessment found | Verdict |
|---|---|---|
| (a) Does beat-phase conditioning improve synchronization accuracy and training efficiency? | The reactive policy's lag is a near-constant 105–150 ms, and a 135 ms feedforward advance removes it at 0.5–1.5 Hz (V-probe). A phase input mostly supplies *anticipation*, which the advance already provides. | **Weak as stated**: likely a null result at ordinary tempos. **Strong if restated** as "does phase/tempo conditioning add anything beyond anticipation?", with B′+adv as the baseline. Training efficiency becomes a secondary outcome. |
| (b) Can one policy generalize to unseen tempos? | A reactive tracker is tempo-agnostic: the advance worked at held-out 0.75 and 1.25 Hz (V-probe). An explicitly tempo-conditioned policy might extrapolate *worse*. | Not a contribution on its own. Measure it as a trade-off between C and B′+adv. |
| (c) What is the amplitude / synchronization / stability trade-off? | Foot unloading tracks A(2πf)²/g: total foot force reaches 0 at κ ≈ 0.97 (V-probe). The calf exceeds its speed limit at 6 cm (V-probe). The trade-off is physically interpretable. | **Strong** for insight and for safety limits. Combine it with (a). |
| (d) How fast does the robot re-synchronize after abrupt tempo changes? | With a known beat schedule, any controller with an advance re-locks within its own delay. With live music, beat-tracker latency dominates (Yoshii et al. needed about 25 s). | Mostly a perception and pipeline problem. Measure it; don't make it the hypothesis. |
| (e) Does phase-conditioned RL beat a well-tuned conventional tracking controller? | PD-only IK postures sag 5–17 cm at Kp = 20 (`pd_posture_probe.json`, V-local), so a conventional controller needs gravity or sag compensation. The gains it can use are constrained by the 20 ms step (V-probe). | Include Approach A as a baseline, but not as the primary question. |

### 3.2 Recommended research question

> **What limits a learned quadruped's synchronization to an external beat, anticipation or physical response? Does explicit beat-phase and tempo conditioning extend the synchronized amplitude–tempo envelope beyond delay-compensated reactive tracking?**

This goes beyond tracking a sinusoid. The interesting result is *where* and *why* synchronized motion breaks down, and whether learning with rhythm information moves that boundary. Each outcome changes what one would do on hardware:

- If anticipation is the limit, calibrate latency.
- If physics is the limit, reduce amplitude or change the gains.
- If learning helps, use the tempo-conditioned policy.

### 3.3 Hypotheses

**Definitions** (formulas in §7.2):

- A trial is **synchronized** if: it survives; amplitude gain G ∈ [0.8, 1.2]; mean asynchrony |ā| ≤ 50 ms; asynchrony SD s_a ≤ 30 ms; phase-locking R ≥ 0.9; and every safety gate in §9 passes.
- **f\*(A)** is the highest tested squat frequency at which at least 95 % of 60 randomized trials (domain randomization on) are synchronized.

**H1 (primary).** With identical task, reward, training budget and deployment configuration, the phase/tempo-conditioned policy C reaches a higher f\*(4 cm) than the reactive tracker B′ run with its best constant time advance (B′+adv).

- **Prediction:** Δf\* = f\*_C − f\*_B′+adv ≥ 0.25 Hz. At f ≤ 1.25 Hz both conditions meet the criteria, and their |ā| differ by ≤ 20 ms.
- **Supported** if Δf\* > 0 for all 3 seed pairs and the seed-bootstrap 95 % CI of Δf\* excludes 0.
- **Rejected** if Δf\* ≤ 0. That would mean C's benefit is anticipation only, which a calibrated advance supplies. For a course project this is still an informative, reportable insight: "tempo conditioning is unnecessary for steady rhythms; delay compensation suffices."

**H2 (secondary).** For every controller (A, B′+adv, C), the envelope boundary lies near a constant normalized vertical acceleration κ\* = A(2πf\*)²/g, with κ\* ∈ [0.4, 0.8]. Equivalently, f\* ∝ A^−1/2 across A ∈ {2, 4, 6} cm.

- **Supported** if the log–log slope of f\* against A is −0.5 ± 0.15.
- **Rejected** if the slope is near 0. The limit would then be bandwidth or actuation (PD gains, joint speed), not contact. Hardware tuning would shift toward gains and latency rather than amplitude.

**Measured, but not hypothesized:**

- tempo generalization (interpolation and extrapolation);
- behavior across scheduled and unannounced tempo changes;
- learning curves (training efficiency);
- energy and thermal proxies.

### 3.4 Fit with MAE 5110 requirements and the instructor's warning

| Requirement | Narrowed project | Note |
|---|---|---|
| Clear research gap | Acceptable if framed as in §3.2 | Must cite Hou et al. 2025 and PR #20, and state precisely what they do not measure. |
| Testable hypothesis | Yes: H1 and H2 with numeric criteria | A null H1 is still informative. |
| Meaningful RL training | Yes: B′, P and C trained from scratch, ≥ 3 seeds | The training pipeline already works (V-local). |
| Quantitative insight | Yes: envelope, anticipation versus physics | Plots are directly interpretable (§7.8). |
| Reproducible methodology | Yes | Fixed protocols, seeds, provenance (hash, revision), as the existing evaluators already record (V-local). |
| Realistic sim-to-real readiness plan | **Conditional on G0** (§9.4) | The largest risk. |
| Prof. Heim's "moving at a specific rhythm (dancing)" = "Very Ambitious / Risky" (Reported; not found in any repository) | The narrowing removes choreography, live audio perception and multi-skill composition. A synchronized squat at ≤ 1.5 Hz is shown feasible in simulation (V-probe). | Residual risks: deployment configuration, hardware time, overlap with PR #20. |

A5's warning still applies: early graduate students tend to aim for "a lofty and vague contribution" (`assignments/assignment_5.md`, V-local). Stretch goals (§11) must not creep into the core.

---

## 4. Verified Codebase Capabilities

### 4.1 Component inventory

Links are relative to this file.

| Component | Location | Facts | Label |
|---|---|---|---|
| Go2Height task | [`go2height.py`](../projects/BigRedGym/gym/envs/go2/go2height.py) | Per-env `base_height_command` buffer (L19). Two-link IK posture for any height (L59–83), checked against joint limits at startup (L45–57). Height uniformly resampled at each command resample (L85–91). Tracking reward exp(−(e/0.1)²/0.25) − 0.2·\|e/0.1\| (L93–97). Gait reference re-centered on the IK posture (L99–109). | V-local |
| Go2Height config | [`go2height_config.py`](../projects/BigRedGym/gym/envs/go2/go2height_config.py) | Range [0.15, 0.38] m (L20). Tracking scale 0.1 m (L31). Thigh = calf = 0.213 m, foot radius 0.022 m (L34–36). Command scale 0.3 (L40). Command observed by actor (L47) and critic (L50). Weight 4.0 (L54). `min_base_height` = 0 (L57). | V-local |
| Gait clock (template for a beat clock) | [`go2trot.py`](../projects/BigRedGym/gym/envs/go2/go2trot.py) | `phase`, `phase_obs` (sin/cos), `phase_frequency` (L19–27, L54–56). Phase and frequency resampled at reset (L73–88). Phase advanced each physics substep (L136–141). | V-local |
| Timing, PD, action scale | [`go2trot_config.py`](../projects/BigRedGym/gym/envs/go2/go2trot_config.py) | Kp 20 / Kd 0.5, policy 50 Hz, physics 50 Hz (L38–41). Gait 1–3 Hz (L42). Episodes 5 s (L6). Action scale 4 × (0.2, 0.3, 0.3) rad (L105). 500 iterations (L204). | V-local |
| Decimation → MuJoCo step | [`task_registry.py`](../projects/BigRedGym/gym/utils/task_registry.py) L108–113; [`mujoco_backend_base.py`](../projects/BigRedGym/gym/envs/base/mujoco_backend_base.py) L232 | sim_dt = 1/50 s = **20 ms**; torque computed once per physics step ([`legged_robot.py`](../projects/BigRedGym/gym/envs/base/legged_robot.py) L49–62, L258–270). | V-local |
| Observation assembly by name | [`task_skeleton.py`](../projects/BigRedGym/gym/envs/base/task_skeleton.py) L19–26 | Any task tensor becomes an observation through its name and `cfg.scaling`. The MLP input size follows the observation list, so no PPO change is needed for new inputs. | V-local |
| PPO | [`ppo2.py`](../projects/BigRedGym/learning/algorithms/ppo2.py); [`on_policy_runner.py`](../projects/BigRedGym/learning/runners/on_policy_runner.py) L17, L101, L242 | Separate actor and critic Adam optimizers, clipped value loss, KL-adaptive learning rate. `get_inference_actions` gives deterministic means. Observation noise is always on: the `add_noise` flag is unused ([`BaseRunner.py`](../projects/BigRedGym/learning/runners/BaseRunner.py) L58–77). | V-local |
| Actions | `BaseRunner.set_actions` (L83) | Raw policy outputs become position-target offsets with **no clipping**. Only torque is clipped, to URDF effort limits (`legged_robot.py` L267). | V-local |
| Limit penalties (present, unweighted for Go2) | `legged_robot.py` L612–646 | `dof_pos_limits`, `dof_vel_limits` and `torque_limits` rewards exist; their weights are 0 in the Go2 configs. | V-local |
| Height evaluation | [`evaluate_go2height.py`](../projects/BigRedGym/scripts/evaluate_go2height.py) | `run_schedule` (L45–105) steps a per-step command array, never resets, and records height, tilt, contacts and actions. Only one command series is shared by all replicas (L93, L99). DR and pushes are off (L374–376). Writes CSV, JSON and PDF with provenance (L212, L228). | V-local |
| Course gait gate | [`evaluate_go2trot.py`](../projects/BigRedGym/scripts/evaluate_go2trot.py) | Jitter above 10 Hz (`high_frequency_rms`, L35), contact-duty and load metrics. Reusable for action smoothness. | V-local |
| Logging | [`Logger.py`](../projects/BigRedGym/learning/utils/logger/Logger.py) L91 | Per-iteration `vitals.jsonl`; W&B optional. | V-local |
| Checkpoints | `logs/go2height/Oct16_18-01-11_height_v1/model_{0..500}.pt` | Actor MLP 49→256→256→128→12. SHA-256 of `model_500.pt` is `3135943d…d99c9`, unchanged after this assessment. | V-local |
| Robot limits | `resources/robots/go2/urdf/go2.urdf` | Hip ±1.047 rad, 23.7 N·m, 30.1 rad/s. Thigh −1.571…3.491 rad, 23.7 N·m, 30.1 rad/s. **Calf −2.723…−0.838 rad, 45.43 N·m, 15.70 rad/s.** Total mass 16.09 kg. Unitree lists a peak of about 45 N·m for the largest joint motor and gives no continuous rating (V-web). | V-local |
| Deployment (local) | [`deploy_config.py`](../projects/BigRedGym/go2_deploy/deploy_config.py) L8, L10–11, L16–17; [`main_controller.py`](../projects/BigRedGym/go2_deploy/main_controller.py) L113–116, L149–160 | 100 Hz, Kp 30, Kd 2.0, EMA. Phase = 2π·f·t from the monotonic clock (L160). Subscribes to and logs `rt/sportmodestate`. | V-local |
| Deployment (upstream branch) | `go2-wireless-deployment`: `custom_implementation/go2trot_base.py`, `policy_bundle.py`, `deploy_config.py` | Student-defined custom buffers and observation pieces. Bundles fix observation layout, scales and gains. Control rate and EMA (τ = 95 ms) stay deploy-only settings. | V-GitHub |
| Hardware signals | Unitree SDK at the pinned rev (`_LowState_`, `_MotorState_`, `_SportModeState_`) | `foot_force[4]`, `foot_force_est[4]`, per-motor `temperature` and `tau_est`, `power_v` / `power_a`. The sport-state message includes `body_height`, `foot_position_body`; whether it is valid in low-level mode is Unverified. `SportClient` offers `Euler`, `Dance1/2`, … but no `BodyHeight` call at this rev. | V-GitHub |

### 4.2 Answers to the nine questions

| # | Question | Answer | Evidence |
|---|---|---|---|
| 1 | Can Go2Height already track time-varying height commands? | **Yes, within 0.25–1.5 Hz**: gain 0.89–0.99, survival 26/26, tilt ≤ 10.3°. It was trained only on piecewise-constant commands (uniform resampling every 3 s, `go2_config.py` L91; `go2height.py` L85–91). | V-probe, V-local |
| 2 | Maximum practical command frequency? | **About 1.5 Hz** for 3–6 cm amplitude. At 2 Hz the gain is 0.5 (0.77–0.82 with the advance, and it depends on the gait-clock phase); at 3 Hz it is 0.27. The 2 Hz gait clock injects a 6–7 mm, 2 Hz height component even with no squat command, so 2 Hz squats interfere with stepping. | V-probe |
| 3 | Does the policy get enough information for rapidly changing references? | **No anticipation**: it sees only the current command (`go2height_config.py` L47), so it reacts with a ~105–150 ms delay. Because the delay is nearly constant, feeding the command early compensates it whenever the beat schedule is known in advance. | V-local, V-probe |
| 4 | Would an explicit beat-phase observation improve training? | **Unknown; it is H1's subject.** Literature uses clock inputs for periodic behavior (Siekmann 2021; Shao 2022; Hou 2025), and Prof. Heim recommended an oscillator phase in [0, 2π) on PR #20. But at ≤ 1.5 Hz, an external advance already matches what a phase input could add. | V-web, V-GitHub, V-probe |
| 5 | Retrain from scratch? | **Yes, for the controlled study.** The stance-squat task, new observations and deploy-matched control settings all change the MDP, and all conditions should start from scratch with identical budgets. Runs are cheap (18–20 min / 500 iterations). The existing checkpoint remains baseline B0. | V-local |
| 6 | Tempo conditioning in the existing PPO? | **Yes, with no PPO change.** Add tensors plus `cfg.scaling` entries and list them in the actor observations (`task_skeleton.py` L19–26). The network size follows automatically. | V-local |
| 7 | Difficulty of periodic reference generation? | **Low.** Copy the gait-clock pattern (`go2trot.py` L19–27, L136–146): advance φ by 2πf·Δt each step, write h_ref = h₀ − A·cos φ into `base_height_command`, and the existing tracking reward and IK reference apply unchanged. Roughly 100–150 lines plus tests. | V-local, Estimate |
| 8 | Can the simulator log height trajectories and sync errors? | **Heights: yes** (`run_schedule` records base height per step; CSV writer). **Sync errors: not built in**, but computable offline. Appendix A implements gain/phase fitting and per-cycle asynchrony in about 60 lines. | V-local, V-probe |
| 9 | Safety limitations of repeated squatting? | Calf extension limit (exceeded by 0.12 rad at 0.38 m); calf over-speed with stepping; foot unloading as κ → 1; torque saturation and oscillation under the deployment EMA; motor heating, which is unmodeled. Details and gates in §9. | V-local, V-probe |

### 4.3 Diagnostic probe of the existing checkpoint (Appendix A)

**Setup.** Frozen `height_v1/model_500.pt` with `--original_cfg` settings, run on MuJoCo CPU with deterministic actions, zero velocity command, DR off, no pushes and the gait clock at 2 Hz. Two initial gait phases per condition. The command is h(t) = 0.27 + A·sin(2πft) m. Metrics come from the steady window after max(2 s, 2 cycles). The whole probe took about 25 s. The BigRedGym working tree stayed clean.

**Table P1. Existing policy (B0), no compensation.** Values are means over two gait phases; NRMSE is computed from G and ψ (§7.2).

| f [Hz] | A [cm] | κ = Aω²/g | Gain G | Lag [ms] | Lag [°] | Event asynchrony mean / SD [ms] | NRMSE | Calf min margin [rad] | Calf peak speed / limit | Min ΣFz / weight |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 3 | 0.01 | 0.94 | 106 | 9.5 | 100 / 0 | 0.17 | +0.44 | 0.70 | 0.38 |
| 0.25 | 6 | 0.02 | 0.99 | 129 | 11.6 | 130 / 0 | 0.20 | +0.16 | 0.80 | 0.36 |
| 0.5 | 3 | 0.03 | 0.99 | 119 | 21.5 | 120 / 0 | 0.37 | +0.38 | 0.71 | 0.35 |
| 0.5 | 6 | 0.06 | 0.97 | 136 | 24.4 | 140 / 0 | 0.42 | +0.15 | 0.81 | 0.34 |
| 1.0 | 3 | 0.12 | 0.95 | 137 | 49.2 | 136 / 9 | 0.81 | +0.39 | 0.81 | 0.29 |
| 1.0 | 6 | 0.24 | 0.90 | 135 | 48.5 | 132 / 5 | 0.78 | +0.22 | 1.13 | 0.26 |
| 1.5 | 3 | 0.27 | 0.91 | 147 | 79.4 | 148 / 21 | **1.22** | +0.30 | 0.97 | 0.24 |
| 1.5 | 6 | 0.54 | 0.89 | 146 | 78.8 | 147 / 13 | **1.20** | +0.12 | 1.57 | 0.13 |
| 2.0 | 3 | 0.48 | 0.52 | 177 | 127.8 | 179 / 10 | 1.38 | +0.52 | 0.76 | 0.33 |
| 2.0 | 6 | 0.97 | 0.51 | 177 | 127.2 | 175 / 0 | 1.37 | +0.43 | 1.02 | 0.22 |
| 3.0 | 3 | 1.09 | 0.27 | 136 | 147.1 | unreliable (SD 139) | 1.24 | +0.54 | 0.86 | 0.36 |
| 3.0 | 6 | 2.17 | 0.28 | 140 | 151.4 | unreliable (SD 142) | 1.25 | +0.47 | 0.84 | 0.08 |
| control (A = 0) | — | — | — | — | — | — | — | +0.57 | 0.57 | 0.39 |

Notes on Table P1:

- Event asynchrony is quantized to the 20 ms control step; "SD 0" means every cycle had the same quantized value.
- The control robot's height SD is 4.6–5.2 mm, from trotting in place.
- **NRMSE > 1 means worse than standing still.** At 1.5 Hz the policy moves with nearly full amplitude and yet scores worse on time-domain RMSE than not moving at all, because it lags by 80°. This is why §7 uses phase metrics.

**Table P2. Existing policy plus a constant 135 ms command advance (B0+adv).** Metrics are relative to the un-advanced target. Rows marked \* were not used to choose 135 ms. Survival was 26/26 and maximum tilt 10.4°.

| f [Hz] | A [cm] | κ | Gain | Residual lag [ms] | Event asynchrony mean / SD [ms] | NRMSE | Calf peak speed / limit (fraction of steps over the limit) | Min ΣFz / W |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 3 | 0.03 | 0.98 | −24 | −20 / 0 | 0.08 | 0.73 (0) | 0.36 |
| 0.5 | 6 | 0.06 | 0.96 | −4 | 0 / 0 | 0.04 | 1.05 (0.008) | 0.33 |
| 0.75\* | 3 | 0.07 | 1.00 | −9 | −10 / 15 | 0.04 | 0.84 (0) | 0.32 |
| 0.75\* | 6 | 0.14 | 0.92 | +1 | +4 / 8 | 0.08 | 1.12 (0.006) | 0.27 |
| 1.0 | 3 | 0.12 | 0.95 | +2 | +6 / 9 | 0.06 | 1.03 (0.001) | 0.30 |
| 1.0 | 6 | 0.24 | 0.90 | −1 | 0 / 7 | 0.10 | 1.16 (0.020) | 0.25 |
| 1.25\* | 3 | 0.19 | 0.93 | +2 | +1 / 10 | 0.08 | 1.10 (0.004) | 0.27 |
| 1.25\* | 6 | 0.38 | 0.91 | +3 | +1 / 7 | 0.10 | 1.47 (0.023) | 0.20 |
| 1.5 | 3 | 0.27 | 0.91 | +10 | +9 / 20 | 0.13 | 0.91 (0) | 0.24 |
| 1.5 | 6 | 0.54 | 0.90 | +14 | +13 / 11 | 0.16 | 1.66 (0.020) | 0.14 |
| 2.0 | 3 | 0.48 | 0.82 (0.69 / 0.96 by gait phase) | +25 | +25 / 0 | 0.34 | 0.75 (0) | 0.23 |
| 2.0 | 6 | 0.97 | 0.77 | +23 | +25 / 0 | 0.34 | 1.29 (0.046) | **0.00** |

**Interpretation:**

- Within 0.5–1.5 Hz the frozen policy behaves almost like a pure delay, which a constant feedforward advance cancels.
- At 2 Hz, interference with the 2 Hz trot clock is visible: the gain depends on the gait phase.
- At 2 Hz and 6 cm, the feet fully unload exactly where κ ≈ 1 predicts.
- The calf over-speed (up to 1.66× the URDF limit) occurs at 6 cm amplitude with the stepping policy. A stance squat needs only about 2 rad/s at the knee (Estimate, §9).

### 4.4 What Go2Height contributes

**Reusable:**

- the IK posture function and its joint-limit check;
- the height-tracking reward and the IK-centered reference posture;
- the `base_height_command` buffer, its scaling and the Up/Down teleop for manual tests;
- the gait-clock code as a template for the beat clock;
- `evaluate_go2height.py` as a template for `evaluate_go2rhythm.py`;
- the PD posture probe and height map, as calibration data for Approach A;
- the `height_v1` checkpoint as baseline B0, and as a hardware fallback if deployment settings can match its training settings;
- the training, DR and logging pipeline.

**Not reusable as-is:**

- the trot rewards, for a stance squat;
- the velocity-command interface;
- the current deployment defaults (§9).

---

## 5. Evaluation of Technical Approaches

| | **A. Rule-based periodic tracking** | **B. Reactive PPO height tracking** | **C. Phase/tempo-conditioned PPO** | **D. Adaptive phase correction (PLL) on B′ or C** |
|---|---|---|---|---|
| What | Analytic h_ref(t) → IK posture (`_leg_posture`) → PD, plus sag/gravity compensation and a time advance | **B0** existing checkpoint; **B0+adv** the same with constant advance; **B′** retrained on the same periodic references with only the current reference observed (± advance) | Same task and reward as B′; observes sin φ, cos φ, tempo, amplitude and center height | An online estimator of the robot's motion phase (from encoder-FK height) adjusts the advance so the measured asynchrony → 0 |
| Implementation | Medium. IK exists; sag of 5–17 cm at Kp 20 needs a calibration map or feedforward torque (`tau_ff` exists in sim, `legged_robot.py` L265; deployment sends τ = 0). About 1 person-day. | B0/B0+adv: trivial (Appendix A). B′ shares the new task with C. | Medium. New buffers, observations and reward settings. About 1.5–2.5 person-days including reward iteration. | Low to medium. About 100 lines in the deployment custom implementation, plus a sim test. |
| Expected synchronization | Good at low f once compensated. No feedback adaptation to disturbance or DR. | **Measured (B0+adv):** \|lag\| ≤ 24 ms, G 0.90–1.00 at 0.5–1.5 Hz; G 0.77–0.82 at 2 Hz. B′ should behave similarly, without trot interference. | Unknown. H1 predicts an advantage only at high demand (κ ≳ 0.3, f ≳ 1.5 Hz). | Removes an unknown *constant* latency (audio, network, actuation). Adds no bandwidth. |
| Stability | Quasi-static PD only; no learned balance. | B0 survived every nominal case but is destabilized by the deployment EMA (V-probe). B′ is trained with DR. | Trained with DR, like B′. | Neutral if the correction gain is bounded. |
| Training cost | None | B0: none. B′: 3 seeds × 20–40 min | 3 seeds × 20–40 min (more at a finer physics step, §6) | None |
| Research value | The conventional baseline: what learning adds | **The strong baseline**; it already demonstrates the delay mechanism | Core of H1 | Practical for the hardware demo; modest research value (phase-correction dynamics, as in human synchronization) |
| Code changes | Stream IK targets as a "policy"; calibration script | New task (shared with C); advance applied at test time | New task, observations, configs, evaluator | Deployment custom implementation |
| Hardware risk | Low to medium (slow squats only) | B0 **high** with deployment defaults; B′ depends on G0 | Depends on G0 | Low |

**Does C really offer anything over A and B?** Not at ordinary tempos in nominal simulation, which is the honest answer from the probe. B0+adv already reaches |lag| ≤ 24 ms and NRMSE ≤ 0.16 at 0.5–1.5 Hz.

Where C could still help:

- at high demand (1.5–2.5 Hz, ≥ 4 cm), by timing force before the bottom of the squat;
- without a calibration step;
- possibly with better robustness to DR and pushes.

Where C could do worse:

- extrapolating beyond its training tempos, whereas a reactive tracker is tempo-agnostic.

This is why the project is framed around the envelope (H1) rather than "C versus no phase". Approach D is recommended only for the hardware music demo, because hardware latency is unknown and must be calibrated or corrected online.

---

## 6. Proposed RL Architecture and Task Design (design only; not implemented)

### 6.1 Task `go2rhythm`

A proposal: subclass Go2Height to reuse the IK posture and tracking reward.

- **Mode (MVP): stance squat.** Set `trot_support` and `swing_contact` weights to 0 and the gait amplitudes to 0, so `reference_traj` tracks the IK posture at h_ref(t).
  - Add a four-foot contact reward and a stance-foot slip penalty.
  - Turn on the existing `dof_pos_limits`, `dof_vel_limits` and `torque_limits` penalties (`legged_robot.py` L612–646).
  - Rationale: it removes the 2 Hz trot interference, keeps the physics clean for H2, and is safer on hardware.
- **Rhythm state** (one oscillator, per Prof. Heim's PR #20 comment: "you need to know where you are in the beat … have it as an oscillator, clamped between 0 and 2pi"):
  - phase φ ∈ [0, 2π), squat frequency f_s, amplitude A, center h₀;
  - h_ref = h₀ − A·cos φ, so the squat bottom (φ = 0) is the beat event;
  - ḣ_ref = A·ω·sin φ.
  - φ is advanced every control step as in `Go2Trot._advance_phase`, and h_ref is written into `base_height_command`.
- **Observations.** Shared proprioception: `base_ang_vel`, `projected_gravity`, `dof_pos_obs`, `dof_vel`, `dof_pos_target` (42 dims).
  - **B′:** + `base_height_command` (= h_ref) → 43 dims.
  - **P (ablation):** + ḣ_ref → 44 dims.
  - **C:** + sin φ, cos φ, f_s, A, h₀ → 47 dims.
  - Velocity commands and the gait clock are dropped in stance mode.
- **Actions.** Unchanged: 12 joint offsets, scale 4 × (0.2, 0.3, 0.3) rad, so the deployment interface is unaffected.
- **Command distribution.**
  - Training tempos f_s ∈ {0.5, 0.75, 1.0, 1.5, 2.0} Hz (discrete, so held-out tempos stay held out).
  - A ~ U[0.02, 0.06] m; h₀ ~ U[0.25, 0.29] m; combinations with h₀ ± A outside [0.21, 0.33] m are rejected.
  - 10 % zero-amplitude episodes.
  - With probability 0.3 per episode, a phase-continuous tempo switch between training tempos.
  - Whether to cap κ ≤ 1 during training is a design decision to test early: infeasible commands may degrade feasible performance.
- **Episodes:** 10 s, i.e. ≥ 5 cycles at 0.5 Hz.
- **Domain randomization:** keep Go2Trot's (friction 0.5–1.0, mass × 0.9–1.2, Kp × 0.9–1.1, Kd × 0.8–1.2); pushes off at first. Action-latency randomization of 0–30 ms is nice-to-have and needs new code.
- **Deployment configuration first (G0).** Choose one option and use it in training, simulation evaluation and deployment:
  - (i) policy 50 or 100 Hz, Kp 30 / Kd 2.0, EMA off, with a physics step ≤ 5 ms so that Kd = 2 is numerically stable; or
  - (ii) deployment with the training gains Kp 20 / Kd 0.5 and EMA off.

  The probe shows running the policy at 100 Hz is benign, EMA is not, and Kd = 2 is unstable at a 20 ms step.
- **Training budget.** PPO2 unchanged, same network sizes, about 1000 iterations per run:
  - about 40 min at a 20 ms step;
  - about 2–4× longer at ≤ 5 ms (Estimate).

  So 3 seeds × {B′, C} plus 2 × P ≈ 6–20 GPU-hours, depending on the physics step.

### 6.2 Deployment side

This uses the upstream `go2-wireless-deployment` interface (V-GitHub).

- **Custom implementation** `go2_deploy/custom_implementation/go2rhythm.py`:
  - buffers: beat schedule (list of beat times), start timestamp, k (beats per squat), A, h₀;
  - `update_custom_buffers` computes φ from the schedule and the shared clock, plus the advance;
  - observation pieces: sin φ, cos φ, f_s, A, h₀ for C, or h_ref for B′.
- **Watchdog:** a 2 s amplitude ramp in and out; on tilt > 15°, joint margin < 0.05 rad or an over-temperature motor, set amplitude to 0 and hold h₀.
- **Logging:** `lowstate.csv` already logs `foot_force` and power (`csv_logger.py` L114–144). Add the beat index and φ to `control.csv`.

### 6.3 Code to write later (estimated size)

| File | Size | Notes |
|---|---|---|
| `gym/envs/go2/go2rhythm.py` | ~150 lines | |
| `go2rhythm_config.py` | ~120 lines | |
| `gym/envs/__init__.py` | +4 lines | Registration |
| Unit tests | ~150 lines | Reference generation, phase continuity, observation scaling, rewards |
| `scripts/evaluate_go2rhythm.py` | ~300 lines | Reuses `evaluate_go2height.py` and Appendix A |
| Deployment custom implementation | ~100 lines | |
| `scripts/extract_beats.py` | ~80 lines | |

---

## 7. Experimental Protocol and Metrics

### 7.1 Signals

- **Target:** beat times b_n. The target squat bottoms are t*_n = every k-th beat (the downbeat), with target trajectory h*(t).
- **Robot height h(t):**
  - in simulation: base z, the ground truth;
  - on hardware: a forward-kinematics estimate ĥ(t) from joint encoders (flat ground, feet in stance), cross-checked by video (≥ 60 fps, with a marker on the robot) and by `SportModeState_.body_height` if it is valid in low-level mode (Unverified).

### 7.2 Metric definitions

**Fundamental gain and phase** (a describing function) over a steady window: fit h(t) ≈ c + a·sin ωt + b·cos ωt for the target h*(t) = h₀ + A·sin ωt. Then

$$G=\frac{\sqrt{a^2+b^2}}{A},\qquad \psi=\operatorname{atan2}(-b,a),\qquad \tau_{lag}=\psi/\omega .$$

**Event asynchrony.** Let h̃ be h band-passed with zero phase around f (0.5f–1.5f). Then

$$e_n=\arg\min_{|t-t^*_n|\le T/2}\tilde h(t),\qquad a_n=e_n-t^*_n,$$

- with mean ā (bias; positive = the robot is late) and standard deviation s_a (jitter);
- and phase-locking value

$$R=\Bigl|\tfrac1N\sum_n e^{\,i2\pi a_n/T_n}\Bigr| .$$

**Continuous phase error**, for transients:

$$\Delta\phi(t)=\operatorname{wrap}\bigl(\arg\mathcal H[\tilde h](t)-\phi^*(t)\bigr),$$

where $\mathcal H$ is the Hilbert transform.

**Time-domain error** NRMSE = RMSE(h − h*)/(A/√2). For a response at the fundamental only,

$$\mathrm{NRMSE}^2 = 1+G^2-2G\cos\psi .$$

It equals 1 both for no motion and for perfect amplitude lagging by 60°. Example from the probe: the existing policy at 1.5 Hz scores 1.22, *worse than standing still*, despite 0.9 gain. With the advance it scores 0.13. RMSE alone therefore cannot measure synchronization.

**Guard against "do nothing".**

- Phase metrics are computed only if the fundamental amplitude is ≥ max(0.5A, 3 × the control robot's amplitude at f). The trotting control robot shows 0.0–0.3 mm at most frequencies and 6–7 mm at 2 Hz.
- Success also requires G ∈ [0.8, 1.2].
- A policy that barely moves therefore fails both the phase-validity gate and the gain gate, and has NRMSE ≈ 1.

**Trial success:** survived, and

- G ∈ [0.8, 1.2];
- |ā| ≤ 50 ms;
- s_a ≤ 30 ms;
- R ≥ 0.9;
- simulation safety gates: tilt ≤ 12°, joint margin ≥ 0.05 rad, peak joint speed ≤ 0.8 × limit, peak torque ≤ 0.8 × limit, min total foot normal force / weight ≥ 0.3.

The 50 ms threshold is tighter than mir_eval's 70 ms beat tolerance and close to ITU-R BT.1359-1's +45 ms audio-lead detectability.

**Envelope:** f*(A) as in §3.3, with normalized acceleration κ = A·ω²/g.

**Tempo-change recovery.** For a phase-continuous switch at t_s, T_rec is the time until |Δφ| ≤ 18° (0.05 cycle) holds for 2 consecutive cycles. Also report the peak |Δφ|. Evaluate it in two modes:

- *scheduled*: the future beat schedule is known, as with offline music;
- *unannounced*: the future is predicted from the current tempo, as with live music.

**Secondary metrics:**

- falls and base contacts;
- peak roll and pitch;
- joint-limit violations (count and duration);
- fraction of steps over the speed limit;
- action smoothness: jitter above 10 Hz, as in the course gate (`evaluate_go2trot.py` L35);
- energy per cycle Σ|τ q̇|Δt and thermal proxy Σ τ²Δt;
- achieved peak-to-peak amplitude.

### 7.3 Conditions

| Factor | Levels |
|---|---|
| Training tempos | {0.5, 0.75, 1.0, 1.5, 2.0} Hz |
| Held-out tempos, interpolation | {0.625, 0.875, 1.25, 1.75} Hz |
| Held-out tempos, extrapolation | {0.4, 2.25, 2.5} Hz |
| Amplitudes | {2, 4, 6} cm (and 7 cm as extrapolation); center 0.27 m |
| Tempo changes | 0.75 ↔ 1.25 Hz and 1.0 ↔ 1.5 Hz, both directions; ±10 % drift; scheduled and unannounced |
| Dynamics | Nominal; held-out DR (friction 0.4–1.0, mass ±15 %, Kp/Kd ±15 %, observation noise ×2, latency 0–30 ms if implemented) |
| Seeds | C: 3 (5 if time); B′: 3; P: 2 |
| Trials | 60 per (seed, test cell), with randomized initial phase and DR draw. With zero failures, 59/59 is needed for a one-sided 95 % Clopper–Pearson lower bound ≥ 0.95. |

Evaluation is CPU- or Warp-cheap. The probe ran 26 robots × 18 s in 4 s on CPU.

### 7.4 Baselines and ablations

**Baselines:**

- **A:** IK plus PD with sag compensation and the best advance.
- **B0** and **B0+adv:** the existing policy, zero training.
- **B′** and **B′+adv:** retrained reactive tracker. The advance is calibrated on *training* tempos only.

**Ablations of C:**

- **P:** derivative-based anticipation without the phase representation;
- **C−tempo:** phase only;
- **C−amplitude;**
- **C-narrow:** trained only at 1.0 Hz, for generalization;
- **C without tempo-change episodes.**

### 7.5 Distinguishing learning from replaying a predefined periodic motion

1. **Push-phase test:** a lateral or vertical push at a random phase. Measure survival and phase re-locking. An open-loop trajectory (A) cannot re-time.
2. **DR robustness:** under mass or gain changes, A's sag and timing drift, while learned policies should compensate.
3. **The envelope (H1, H2):** whether learning sustains synchronized amplitude where fixed kinematic trajectories lose contact.
4. **Held-out tempos and tempo changes.**

### 7.6 Statistics

- Success rates with Clopper–Pearson intervals.
- f* per seed. Δf* paired by seed, with a bootstrap CI over seeds.
- Asynchrony as distributions (histograms and circular plots), not just means.
- Learning curves (seconds and iterations to reach the success criteria) for training efficiency.

### 7.7 Figures planned

1. Bode-style gain and lag against frequency (B0, B0+adv, B′+adv, C).
2. f*(A) against κ iso-lines.
3. Asynchrony histograms at training and held-out tempos.
4. Δφ(t) across tempo changes.
5. Safety margins against κ.

---

## 8. Music Integration Feasibility

### 8.1 Staged pipeline

| Stage | Content | Tools | Feasibility | Main risks |
|---|---|---|---|---|
| 1 | BPM and beat phase given (metronome schedule) | Built into the task and evaluator | **High**; required for training anyway | None |
| 2 | Offline beat extraction from an audio file | `librosa.beat.beat_track` (Ellis 2007), or madmom's `DBNBeatTracker`; manual check with a click track | **High** (~0.5 day) | Octave errors (half or double tempo), tempo drift, swing rhythms. Mitigation: pick a steady 100–128 BPM track and verify by ear and spectrogram. |
| 3 | Synchronize motion with playback | A "conductor" script starts the audio and the robot's beat clock from one time base. A constant advance absorbs the measured latency; Approach D can correct residual error online. | **Medium** | Audio-output latency, start alignment between PC and robot, network jitter |
| 4 | Real-time beat tracking (optional) | madmom live mode (≥ v0.15) or similar | **Low within this timeline** | Detection latency, false or missed beats, slow adaptation to tempo changes (Yoshii et al.: ~25 s), robot noise picked up by the microphone |

### 8.2 Musical tempo versus robot motion frequency

Beat frequency is f_b = BPM/60. Squat frequency is f_s = f_b / k, with k beats per squat and the squat bottom on every k-th beat. Choose k so f_s stays inside the safe band.

| Music | f_b [Hz] | k = 1 | k = 2 | k = 4 |
|---|---|---|---|---|
| 60 BPM | 1.00 | **1.00** | 0.50 | — |
| 90 BPM | 1.50 | 1.50 | **0.75** | — |
| 100 BPM | 1.67 | 1.67 | **0.83** | — |
| 120 BPM | 2.00 | 2.00 | **1.00** | 0.50 |
| 128 BPM | 2.13 | 2.13 | **1.07** | 0.53 |
| 174 BPM | 2.90 | — | 1.45 | **0.73** |

Most popular music (about 90–130 BPM) maps to **k = 2 → 0.75–1.1 Hz**, the band where B0+adv already synchronizes in simulation. One squat per beat at 120 BPM (2 Hz) is outside the reliable range (Table P1).

### 8.3 Timing budget

All of these must be calibrated end to end; none has been measured on our hardware.

| Source | Expected size | Status |
|---|---|---|
| Policy response delay | ~105–150 ms in simulation for B0 | V-probe. Hardware Unverified. |
| Deployment EMA, if enabled | First-order lag: φ = atan(2πf·0.095 s) → ~86 ms at 1 Hz, ~70 ms at 2 Hz, amplitude ×0.86 / ×0.64 | Estimate. It also destabilizes B0 (V-probe). |
| Control-loop quantization | 10 ms at 100 Hz, 20 ms at 50 Hz | V-local |
| Audio output | Tens of ms on a wired output; Bluetooth typically much more | Unverified; avoid Bluetooth |
| PC → robot command path | Tethered Ethernet or onboard Jetson; Wi-Fi adds jitter | Unverified |
| Start alignment | Depends on how the audio and robot clocks are started | Design choice |

**Calibration.** Record a phone video with audio of a rehearsal squat, in a single take. Extract beats from the recorded audio and squat bottoms from the video or encoder-FK. Set the advance to the mean asynchrony, then repeat once.

### 8.4 Easiest reliable demonstration

1. Use one steady-tempo track (100–128 BPM) with offline beats (stage 2).
2. Squat bottoms on every 2nd beat (0.8–1.1 Hz), A = 3 cm, stance squat.
3. Pre-load the beat schedule. The conductor starts the audio and the robot clock together, with the calibrated constant advance.
4. Make a ≥ 30 s take; a visible marker on the robot; phone video (audio plus video) for post-hoc asynchrony.
5. Also show a **no-advance** take. The visible lag makes the research point audible and visible.

Live beat tracking stays a stretch goal.

---

## 9. Sim-to-Real Safety Assessment

### 9.1 Deployment-factor probe

Existing policy, simulation only; one factor changed at a time (Appendix A). 8 robots per variant except nominal (26).

| Variant | Change from training | Survived | Standing height SD [mm] | Max tilt [°] | 1 Hz / 3 cm squat: gain, lag [ms] | Worst indicators |
|---|---|---|---|---|---|---|
| nominal | — | 26/26 | 4.6–5.2 | 10.3 | 0.95, 137 | — |
| ema | Action EMA τ = 95 ms | 8/8 | **17.8–19.7** | **30–39** | 0.37–0.56, 180–189 | Thigh torque 0.94–1.00 of limit; calf margin down to +0.03 rad |
| dt10 | Physics 100 Hz (policy 50 Hz) | 8/8 | 3.3–3.5 | ≤ 8.1 | 0.93–1.09, 121–161 | None |
| rate100 | Policy and physics 100 Hz | 8/8 | 2.4 | ≤ 8.1 | 0.93–1.08, 133–150 | None |
| gains30 | Kp 30, Kd 2.0 at 20 ms physics | **0/8** | diverged | — | — | Numerical divergence |
| deploy | 100 Hz + Kp 30 / Kd 2 + EMA | 7/8 (one flip) | 19.3–19.4 | 12–180 | 0.36–0.47, 156–226 | Calf 0.35 rad past limit; calf over speed limit in ~90 % of steps; feet fully unloaded |

**Reading:**

- **EMA alone destabilizes this policy.** This result is clean: gains and step are unchanged.
- The policy is not over-fitted to the 20 ms step (dt10 and rate100 are benign).
- **Kd = 2 is not simulable at a 20 ms step.** For explicit PD with zero-order hold, stability roughly needs Kd·Δt / I_eff < 2 (Estimate). With joint inertias of order 10⁻² kg·m², Kd = 2 violates this at 20 ms and is marginal at 10 ms.
- So part of the calf chatter in the "deploy" row is probably a numerical artifact. A faithful emulation of the deployment gains needs Δt ≤ 5 ms.
- None of this is hardware evidence: the robot's motor drivers run PD far faster than any of these steps. It does show that **today's training settings and deployment defaults are incompatible**, and the fix must be designed in (G0).

### 9.2 Hazard assessment

| Hazard | Evidence | Assessment and mitigation |
|---|---|---|
| Joint position limits | The calf passes its URDF extension limit (−0.838 rad) by ≈ 0.12 rad at the 0.38 m command (diagnostics, V-local). In the 0.21–0.33 m band the calf margin stays +0.12 to +0.44 rad (V-probe). | Clamp commands to [0.21, 0.33] m. Add joint-target clipping in the deployment custom implementation; currently there is none (`README_DEPLOY.md`). Gate: margin ≥ 0.05 rad in every simulated trial. |
| Joint velocity | The calf briefly reaches 1.1–1.66 × its 15.7 rad/s limit at 6 cm amplitude with the stepping policy (≤ 4.6 % of steps; V-probe). A stance squat needs a peak knee rate ≈ A·ω / (l·sin α) ≈ 2.2 rad/s at 4 cm, 1.5 Hz, with l = 0.213 m and α ≈ 54° at 0.27 m (Estimate). | Use the stance-squat task and penalize speeds near the limit. Gate: peak ≤ 0.8 × limit. |
| Torque and thermal | Peak torque fraction 0.44–0.58 (hip) in the nominal probe. Static knee torque ≈ (m g / 4)·l·sin α ≈ 6.8 N·m, rising to ≈ 10 N·m at κ = 0.5 (Estimate). Thermal behavior is unmodeled; `MotorState_.temperature` and `tau_est` exist on hardware (V-GitHub). No continuous torque rating was found (V-web). | Bouts ≤ 60 s with rests. Log motor temperature and abort at a threshold set with staff (Unverified). |
| Ground contact and unloading | Total foot force reaches 0.00 × weight at 2 Hz / 6 cm with the advance (κ ≈ 0.97), and 0.13–0.14 at 1.5 Hz / 6 cm (V-probe). Theory: zero contact force at Aω² = g. | **Initial hardware envelope κ ≤ 0.4:** A = 2 cm → f ≤ 2.2 Hz; 3 cm → 1.8 Hz; 4 cm → 1.6 Hz; 6 cm → 1.3 Hz. In addition, cap f_s at 1.5 Hz. Gate: min ΣFz/W ≥ 0.3. |
| Foot slip | Not measured by the probe. Training friction is 0.5–1.0; lab floor friction is unknown. | Add a stance-foot slip metric and penalty; evaluate at friction 0.4. |
| Orientation | Tilt ≤ 10.4° nominal; 30–39° with EMA (V-probe). | Gate: ≤ 12° in simulation. Abort above 15° on hardware. |
| Excessive frequency | B0 gain is 0.5 at 2 Hz and 0.27 at 3 Hz (V-probe). | Map music to robot frequency through k (§8.2). Never mirror the BPM one-to-one at fast tempos. |
| Control-configuration mismatch | §9.1 | **Highest risk → gate G0.** |
| E-stop and fallback | The RC `X` damping e-stop lives inside the deploy process, and a dead process leaves it unreachable (documented upstream, V-GitHub). | Suspended test first; amplitude ramps; software watchdog → static stand at h₀; staff on the e-stop. |

### 9.3 Readiness gates (simulation first)

- **G0. Deployment configuration fixed and identical** in training, simulation evaluation and deployment:
  - control rate; Kp / Kd; a physics step adequate for that Kd; EMA off (or inside the training loop); command and target clipping.
  - Evidence: re-run the §9.1 factor check on the new policy.
- **G1. Nominal simulation:** for each hardware test cell (f ∈ {0.75, 1.0, 1.25} Hz × A ∈ {2, 3} cm), 60/60 trials meet the §7.2 success criteria and safety limits.
- **G2. Robust simulation:** ≥ 59/60 under held-out DR (friction 0.4–1.0, mass ±15 %, Kp/Kd ±15 %, observation noise ×2, latency 0–30 ms if implemented).
- **G3. Transients:** 2 s amplitude ramps, start and stop from standing, ±20 % tempo changes, and a push at a random phase. No safety violation; re-lock within ≤ 2 cycles.
- **G4. Deployment-path parity:** the exported bundle and custom implementation produce the same observations and actions as simulation on replayed states (synthetic low-state replay, in the style of the existing deployment utility tests).

### 9.4 Supervised hardware stages (only with instructor approval; nothing deployed by this assessment)

| Stage | Conditions | Bout |
|---|---|---|
| **H0** | Robot suspended (feet off the ground); A = 1–2 cm, 0.75 Hz | 10 s |
| **H1** | On the ground; `INTERMEDIATE` → `CUSTOM_CTRL`; A = 2 cm, 0.75 Hz | ≤ 20 s |
| **H2** | A = 3 cm, 1.0 Hz | |
| **H3** | 1.25 Hz, and one scheduled tempo change | |
| **H4** | Music demo (§8.4) | ≤ 60 s |

**Abort** (staff on the e-stop) on any of:

- tilt > 15°;
- a joint within 0.05 rad of its limit;
- motor temperature above the agreed threshold;
- visible foot slip, or an abnormal sound;
- loss of communication.

---

## 10. Timeline and Risk Analysis

### 10.1 Calendar

Today is Thursday Nov 19, 2026. Thanksgiving is Thursday Nov 26; Cornell's break is probably Nov 25–29 (Unverified). The Nov 30–Dec 6 sim-to-real push comes from the syllabus (Reported). The final deadline is unknown (Unverified).

| Dates | Huaijin | Zoey | Checkpoint |
|---|---|---|---|
| Thu 11/19 – Fri 11/20 | Send §12 questions; settle G0 with staff; scaffold `go2rhythm` (buffers, reference, observations) and tests | Metrics and evaluator (generalize Appendix A); B0 / B0+adv sweeps; draft A | — |
| Sat 11/21 – Sun 11/22 | First C and B′ runs (1 seed, 500–1000 iterations); reward iteration | Offline beat extraction for 1–2 tracks; beat-schedule utilities | — |
| Mon 11/23 | Fix rewards; start P | Evaluate first policies | **Checkpoint 1**: C squats phase-locked in simulation at ≥ 3 training tempos, 100 % survival, G ≥ 0.8 |
| Tue 11/24 | Launch the final multi-seed batch overnight (3 × C, 3 × B′, 2 × P) | Deployment custom implementation: beat-clock buffer, watchdog, logging | Instructor reply needed |
| Wed 11/25 – Sun 11/29 (break, reduced availability) | G0–G3 evaluation in deploy-matched simulation; G4 parity test | Envelope and held-out sweeps, plots; hardware checklist; update Ed and the Draft PR | **Checkpoint 2 (Sun 11/29)**: G0–G3 pass for the hardware cells |
| Mon 11/30 – Sun 12/6 | Hardware H0–H4 with staff; latency calibration | Video and log analysis; music demo | Hardware evidence collected |
| After 12/6 | Analysis, final report | | Deadline Unverified |

### 10.2 Effort

Estimates are in person-days (pd).

| Work package | Effort | Compute | Depends on |
|---|---|---|---|
| WP0 Questions to staff; G0 decision | 0.25 pd | — | — |
| WP1 Codebase adaptation (`go2rhythm`, configs, tests) | 1.5 pd | — | WP0 |
| WP2 Reward and task iteration | 1.5–2.5 pd | 4–6 GPU-h | WP1 |
| WP3 Final multi-seed training | 0.5 pd attention | 6–20 GPU-h | WP2 |
| WP4 Metrics and evaluation pipeline | 1.5 pd | CPU | — (starts now) |
| WP5 Baselines (A, B0 ± adv, B′ + adv calibration) | 1 pd | CPU | WP4 |
| WP6 Ablations (P, C−tempo, C-narrow) | 0.5–1 pd | 2–4 GPU-h | WP2 |
| WP7 Music pipeline (beats, conductor, latency calibration) | 1–1.5 pd | — | WP8 |
| WP8 Deployment custom implementation, watchdog, parity, gates | 2 pd | CPU | WP0, WP3 |
| WP9 Hardware sessions | 2–4 supervised sessions | — | Staff |
| WP10 Reporting (Ed, Draft PR, final report) | 1.5 pd | — | All |
| **Total** | **≈ 11–14 pd** | | |

Two people over about 7 working days before Nov 30 gives roughly 12–14 pd. That is tight, but the MVP subset (WP0–WP5, WP8) is about 8–9 pd.

### 10.3 Critical path

**WP0 (G0 decision) → WP1 → WP2 (a reward that trains under deploy-matched settings) → WP3 → WP8 (gates + parity) → WP9 (hardware slot).**

WP4, WP5 and WP7 run in parallel. The two single points of failure are the G0 decision and the hardware slot.

### 10.4 Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Deployment configuration mismatch makes policies unstable on hardware | High if ignored (V-probe) | High | Decide G0 first; train with it; run the factor check before any hardware request |
| C fails to train, or learns to stand still at h₀ | Medium | High | The tracking reward already penalizes standing still (NRMSE ≈ 1); monitor G during training; fall back at Checkpoint 1 |
| H1 null (C ≈ B′ + adv) | Medium to high (§5) | Low | Frame it as insight; the result is still reportable |
| Overlap with PR #20 or Hou et al. judged redundant | Medium | High | Clear framing (§3.2); ask Prof. Heim early; offer to share beat-clock utilities with the #20 team |
| Hardware time scarce or unavailable | Medium | High | Sim gates done by 11/29; minimal hardware MVP (1–2 tempos, 2–3 cm); otherwise sim-only with readiness evaluation |
| No direct height sensing on hardware | Certain | Medium | Encoder-FK estimate, plus video, plus sport-state `body_height` if valid |
| Audio latency or beat errors | Medium | Medium | Offline beats, wired audio, video calibration, Approach D |
| Motor heating under repetition | Unknown | Medium | Short bouts; temperature logging and abort |
| Thanksgiving availability; single GPU | High | Medium | Overnight queued runs; CPU evaluation in parallel; split ownership |
| A finer physics step (if Kd = 2) slows training 2–4× | Medium | Medium | Choose G0 option (ii), or fewer iterations; decide by 11/21 |

---

## 11. Minimum Viable Project Definition

### Must-have

1. `go2rhythm` stance-squat task, with **C** trained under the G0 configuration (≥ 3 seeds) and **B′** (≥ 2–3 seeds).
2. Baselines **B0**, **B0+adv** and **B′+adv**.
3. A simulation evaluation that includes:
   - ≥ 3 training tempos (0.75, 1.0, 1.5 Hz) and ≥ 2 held-out tempos (0.875, 1.25 Hz);
   - A = 2–4 cm, 60 randomized trials per cell including DR;
   - the full §7.2 metric set.
4. **An H1 test at A = 4 cm** (f\* for C against B′+adv, with seed CIs). Either outcome counts.
5. Readiness gates G0–G3 evaluated and posted on Ed, as A6 requires.
6. A hardware attempt, if approved: H0–H2 (≈ 1 Hz, ≤ 3 cm, ≥ 20 s), with asynchrony measured from encoder-FK and video.

**Minimum credible experimental result.** In deploy-matched simulation and across ≥ 3 seeds:

- C keeps |ā| ≤ 50 ms with G ≥ 0.8 at training and held-out tempos (0.75–1.5 Hz, including held-out 0.875 and 1.25 Hz).
- C's envelope boundary is reported against B′+adv with confidence intervals.
- One supervised hardware run at about 1 Hz is reported with measured asynchrony.

### Nice-to-have

- P ablation;
- the amplitude sweep for H2;
- tempo-change transients (scheduled and unannounced);
- the music demo with offline beats;
- Approach A baseline;
- push-phase test;
- Approach D on hardware.

### Stretch

- alternating steps locked to the beat (gait clock at f_b/2) — overlaps PR #20 and Hou et al.;
- body sway (a roll reference conflicts with the orientation reward);
- beat accents;
- real-time beat tracking;
- live music.

---

## 12. Questions for Professor Heim

1. **Scope.** You categorized "moving at a specific rhythm (dancing)" as very ambitious or risky. Is tempo-conditioned rhythmic *squatting* (body height only, four-foot stance), scored with synchronization metrics, an acceptable narrowing? Which part do you see as the main remaining risk?
2. **Contribution.** We plan to compare a phase/tempo-conditioned PPO policy against a reactive height tracker with an optimal constant time advance, and to measure the synchronized amplitude–tempo envelope (H1, H2). Is that a sufficient "insight" contribution? Is the delay-compensated reactive tracker the baseline you would consider fair?
3. **Overlap.** PR #20 (box step to a beat) and Hou et al. (ICRA 2025, beat-synced stepping on Go1) are close. Is our squat-and-envelope focus distinct enough? Should we coordinate with the #20 team, for example by sharing beat-clock code?
4. **Deployment settings.** Should we train for the `DeployConfig` defaults (100 Hz, Kp 30, Kd 2, EMA τ = 95 ms), or deploy with our training settings (Kp 20, Kd 0.5, EMA off)? In our simulation the EMA destabilizes our existing policy, and Kd = 2 is unstable at our 20 ms physics step. Is disabling EMA acceptable on the lab robot?
5. **Hardware limits.** What squat amplitude, frequency and bout duration are allowed? Is there a motor-temperature threshold? Is a suspended (feet-off-ground) test possible? How many sessions are available during Nov 30–Dec 6, and when?
6. **Music logistics.** May we play music in the lab through a wired speaker, use a pre-computed beat schedule instead of live beat tracking, and record video for timing analysis?
7. **Hardware measurement.** Is estimating body height from joint encoders plus video acceptable as our hardware synchronization measurement? Does `SportModeState.body_height` remain valid while low-level custom control is active?
8. **Deliverables.** What are the final-project deliverables and deadline, and what is the minimum hardware evidence expected if sim-to-real is only partially successful?
9. **Draft PR.** Should we update Draft PR #23 to the new direction, or open a new Draft PR?
10. **Phase representation.** Following your PR #20 comment about an oscillator phase, would you recommend sin/cos phase plus tempo as inputs, or a different encoding, for multi-tempo training?

---

## 13. Final GO / CONDITIONAL GO / NO-GO Recommendation

### Recommendation: CONDITIONAL GO

**Start immediately** on the work that is useful whatever the outcome:

- WP0: the questions above and the G0 decision;
- WP1: task scaffolding;
- WP4: metrics and evaluator;
- WP5: B0 and B0+adv baselines.

**GO (full target project)** if all of these hold:

- (a) Prof. Heim accepts the scope and the differentiation from PR #20 by about Nov 23;
- (b) the deployment configuration (G0) is agreed by Nov 21 to 22;
- (c) at Checkpoint 1 (Nov 23), one seed of C in deploy-matched simulation achieves 100 % survival and the §7.2 success criteria at ≥ 3 training tempos (0.75–1.5 Hz);
- (d) a hardware window during Nov 30–Dec 6 is confirmed.

**Switch to the reduced scope (NO-GO for the full project)** if any of these occurs:

- the instructor rejects the direction or the overlap;
- C cannot produce stable phase-locked squats by Nov 24;
- deploy-matched simulation cannot pass G1 by Nov 28.

### Reduced-scope alternative (keeps the rhythm concept)

**Working title: "Delay-compensated rhythmic squatting with a learned height controller."**

1. Characterize, in simulation, the frequency response and amplitude–tempo envelope of B0 and of **one** retrained deploy-matched policy (C, or B′ if C fails). This extends Appendix A with DR, held-out tempos and three seeds.
2. Validate delay compensation (constant advance plus optional online correction) at held-out tempos and across tempo changes.
3. On hardware, demonstrate squats to one music track at k = 2 (≈ 1 Hz, ≤ 3 cm), with and without compensation.

This version still contains RL training, a falsifiable claim and quantitative insight: "the learned controller behaves as a delay over 0.25–1.5 Hz; anticipation by feedforward suffices; the unloading bound appears at κ ≈ 1". It needs much less new learning to succeed.

### Is the idea worth pursuing?

Yes, provided the team accepts that the *demonstration* is the easy part and the *claim* must be about limits and baselines. The probe already shows the robot can follow a beat in simulation. The interesting and defensible science is in what breaks first, and whether rhythm-aware learning moves that boundary.

---

## Appendix A. Diagnostic probe (reproduction)

**Run** (about 25 s on CPU; read-only with respect to the repository):

```bash
PYTHONDONTWRITEBYTECODE=1 ~.venv/bin/python rhythm_probe.py out.json
```

Run it from any directory outside the repository. It writes only `out.json`. On 2026-11-19 the checkpoint hash was confirmed and `git status` stayed clean.

**Limitations:**

- nominal simulation only: no DR, no pushes, no latency or noise model;
- zero velocity command, gait clock fixed at 2 Hz, 2 initial phases per cell;
- a single checkpoint and seed;
- 20 ms resolution on event asynchrony;
- runs of 16 s, so only 1 cycle at 0.25 Hz;
- base height is simulator ground truth, not available on hardware;
- the deployment emulation approximates motor-driver PD with simulator PD.

The 135 ms advance was calibrated on the same sweep at 0.5, 1.0 and 1.5 Hz; 0.75 and 1.25 Hz were held out.

<details>
<summary><code>rhythm_probe.py</code> (full source)</summary>

```python
"""Feasibility probe: frequency response of the existing Go2Height policy.

Not part of BigRedGym and not training. Loads the frozen checkpoint
Oct16_18-01-11_height_v1/model_500.pt with its original config and drives it on
MuJoCo CPU with sinusoidal base-height commands h(t) = H0 + A sin(2 pi f t),
zero velocity commands, deterministic actions, no pushes, DR off, never reset
(same conditions as scripts/evaluate_go2height.py). One factor at a time:
  nominal  training settings: 50 Hz policy, 50 Hz physics, Kp 20, Kd 0.5
  ema      + deploy-style action EMA (tau 0.095 s) on the policy output
  dt10     physics at 100 Hz (decimation 2), policy still 50 Hz
  rate100  policy and physics at 100 Hz
  gains30  Kp 30, Kd 2.0 (DeployConfig defaults)
  deploy   all of the above together (rough DeployConfig emulation)
  advance  nominal settings, command fed ADVANCE_S early (delay compensation)
Controls with A = 0 measure gait-induced height content at each frequency.
Usage: PYTHONDONTWRITEBYTECODE=1 <BigRedGym>/.venv/bin/python rhythm_probe.py OUT.json
"""

import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path("~/MAE5110/projects/BigRedGym")
sys.path.insert(0, str(REPO))

import gym.envs  # noqa: E402,F401
from gym.envs.base.domain_randomization import (  # noqa: E402
    apply_domain_randomization_override,
)
from gym.utils.helpers import get_load_path, set_seed  # noqa: E402
from gym.utils.task_registry import task_registry  # noqa: E402

RUN, CKPT = "Oct16_18-01-11_height_v1", 500
H0, GAIT_HZ, TAU_EMA = 0.27, 2.0, 0.095
SETTLE_S, SINE_S = 2.0, 16.0
PHASES = (0.0, math.pi)  # initial gait-clock phases
SEED = 123
JOINTS = ("hip", "thigh", "calf")  # canonical order within each leg
VARIANTS = {
    "nominal": dict(ctrl=50, sim=50, gains=None, ema=False, full=True),
    "ema": dict(ctrl=50, sim=50, gains=None, ema=True, full=False),
    "dt10": dict(ctrl=50, sim=100, gains=None, ema=False, full=False),
    "rate100": dict(ctrl=100, sim=100, gains=None, ema=False, full=False),
    "gains30": dict(ctrl=50, sim=50, gains=(30.0, 2.0), ema=False, full=False),
    "deploy": dict(ctrl=100, sim=100, gains=(30.0, 2.0), ema=True, full=False),
    # nominal settings, command fed ADVANCE_S early; metrics stay relative to the
    # un-advanced target. 0.135 s ~ mean lag at 0.5-1.5 Hz in the nominal sweep;
    # 0.75 and 1.25 Hz were not used for that calibration.
    "advance": dict(ctrl=50, sim=50, gains=None, ema=False, full="advance"),
}
ADVANCE_S = 0.135


def conditions(variant):
    if VARIANTS[variant]["full"] == "advance":
        sweep = [(f, a) for f in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0) for a in (0.03, 0.06)]
    elif VARIANTS[variant]["full"]:
        sweep = [(f, a) for f in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0) for a in (0.03, 0.06)]
    else:
        sweep = [(f, 0.03) for f in (0.5, 1.0, 2.0)]
    return sweep + [(None, 0.0)]  # control: constant command H0


def build(variant):
    spec = VARIANTS[variant]
    env_cfg, train_cfg = copy.deepcopy(
        task_registry.get_cfgs(
            "go2height", original_cfg=True, experiment_name="go2height", load_run=RUN
        )
    )
    env_cfg.control.ctrl_frequency = spec["ctrl"]
    env_cfg.control.desired_sim_frequency = spec["sim"]
    if spec["gains"]:
        kp, kd = spec["gains"]
        env_cfg.control.stiffness = {j: kp for j in JOINTS}
        env_cfg.control.damping = {j: kd for j in JOINTS}
    env_cfg.env.num_envs = len(conditions(variant)) * len(PHASES)
    env_cfg.env.episode_length_s = SETTLE_S + SINE_S + 5
    env_cfg.commands.resampling_time = SETTLE_S + SINE_S + 5
    env_cfg.push_robots.toggle = False
    env_cfg.init_state.reset_mode = "reset_to_basic"
    apply_domain_randomization_override(env_cfg, "off")
    env_cfg.seed = SEED
    train_cfg.runner.device = "cpu"
    train_cfg.runner.resume = False
    train_cfg.logging.enable_local_saving = False
    train_cfg.log_dir = None
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    set_seed(SEED)
    env = task_registry.make_env("go2height", env_cfg, "cpu", True, "mujoco")
    runner = task_registry.make_alg_runner(env, train_cfg)
    path = Path(get_load_path(name="go2height", load_run=RUN, checkpoint=CKPT))
    runner.load(path, load_optimizer=False)
    runner.switch_to_eval()
    return env, runner, path


def by_joint(x):
    """[N, 12] canonical (FL, FR, RL, RR) x (hip, thigh, calf) -> [N, 3]."""
    return x.view(x.shape[0], 4, 3)


@torch.no_grad()
def rollout(variant):
    env, runner, path = build(variant)
    conds = conditions(variant)
    dt = env.dt
    steps = round((SETTLE_S + SINE_S) / dt)
    n = env.num_envs
    freqs = np.array([c[0] or 0.0 for c in conds for _ in PHASES])
    amps = np.array([c[1] for c in conds for _ in PHASES])
    phases = np.array([p for _ in conds for p in PHASES])
    use_ema = VARIANTS[variant]["ema"]
    lead = ADVANCE_S if VARIANTS[variant]["full"] == "advance" else 0.0
    alpha = 1.0 - math.exp(-dt / TAU_EMA)
    act = env.actuated_dof_indices
    limits = env.dof_pos_limits.index_select(0, act)
    vel_lim = env.dof_vel_limits.index_select(0, act)
    tau_lim = env.actuated_torque_limits
    weight = (9.81 * env._backend.link_mass.sum(dim=1)).numpy()
    env.phase_frequency[:] = GAIT_HZ
    env.phase[:, 0] = torch.as_tensor(phases, dtype=torch.float)
    env._update_phase_observation()
    env._update_gait_reference()
    smoothed = torch.zeros(n, env.num_actuators)
    keys = ("h", "tilt", "term", "margin3", "tau3", "vel3", "fz", "nc")
    rec = {k: [] for k in keys}
    t0 = time.time()
    for k in range(steps):
        tau_s = k * dt - SETTLE_S
        cmd = H0 + (
            amps * np.sin(2 * np.pi * freqs * (tau_s + lead)) if tau_s >= 0 else 0.0
        )
        env.commands[:] = 0.0
        env.base_height_command[:, 0] = torch.as_tensor(cmd, dtype=torch.float)
        actions = runner.get_inference_actions()
        if use_ema:
            smoothed = alpha * actions + (1.0 - alpha) * smoothed
            actions = smoothed
        runner.set_actions(runner.actor_cfg["actions"], actions)
        env.step()
        q = env.dof_pos.index_select(1, act)
        margin = torch.minimum(q - limits[:, 0], limits[:, 1] - q)
        speed = env.dof_vel.index_select(1, act).abs() / vel_lim
        effort = env.torques.abs() / tau_lim
        fz = env.contact_forces[:, env.feet_indices, 2]
        rec["h"].append(env.base_height[:, 0].numpy().copy())
        rec["tilt"].append(
            torch.rad2deg(
                torch.acos(torch.clamp(-env.projected_gravity[:, 2], -1.0, 1.0))
            ).numpy()
        )
        rec["term"].append(env.terminated.numpy().copy())
        rec["margin3"].append(by_joint(margin).amin(dim=1).numpy())
        rec["tau3"].append(by_joint(effort).amax(dim=1).numpy())
        rec["vel3"].append(by_joint(speed).amax(dim=1).numpy())
        rec["fz"].append(fz.sum(dim=1).numpy() / weight)
        rec["nc"].append((fz > 5.0).sum(dim=1).numpy())
    wall = time.time() - t0
    env._backend.close()
    trace = {key: np.stack(v) for key, v in rec.items()}
    meta = {"dt": dt, "steps": steps, "wall_s": round(wall, 1), "ema_alpha": alpha}
    return trace, freqs, amps, phases, meta, path


def fit(y, t, f):
    """Least-squares c + a sin(wt) + b cos(wt); returns amplitude, phase (rad)."""
    w = 2 * np.pi * f
    x = np.column_stack([np.ones_like(t), np.sin(w * t), np.cos(w * t)])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    return math.hypot(coef[1], coef[2]), math.atan2(coef[2], coef[1]), resid


def bandpass_minima_async(y, t, f, dt):
    """Zero-phase FFT band-pass around f, then per-cycle minimum times vs command."""
    spec = np.fft.rfft(y - y.mean())
    fr = np.fft.rfftfreq(len(y), dt)
    spec[(fr < 0.5 * f) | (fr > 1.5 * f)] = 0.0
    yf = np.fft.irfft(spec, n=len(y))
    period = 1.0 / f
    out = []
    k = 0
    while True:
        t_cmd_min = (k + 0.75) * period  # command minimum: sin = -1
        if t_cmd_min + 0.5 * period > t[-1]:
            break
        if t_cmd_min - 0.5 * period >= t[0]:
            sel = (t >= t_cmd_min - 0.5 * period) & (t <= t_cmd_min + 0.5 * period)
            out.append(t[sel][np.argmin(yf[sel])] - t_cmd_min)
        k += 1
    return np.array(out)


def analyse(variant):
    trace, freqs, amps, phases, meta, path = rollout(variant)
    dt = meta["dt"]
    t_resp = (np.arange(meta["steps"]) + 1) * dt - SETTLE_S  # state after step k
    ctrl = amps == 0.0
    rows = []
    for i in range(len(freqs)):
        f, a = freqs[i], amps[i]
        transient = max(2.0, 2.0 / f) if f > 0 else 2.0
        win = t_resp >= transient
        vel3 = trace["vel3"][win, i]
        row = {
            "variant": variant,
            "freq_hz": float(f) if f > 0 else None,
            "amp_m": float(a),
            "gait_phase0_rad": float(phases[i]),
            "survived": bool(not trace["term"][:, i].any()),
            "max_tilt_deg": float(trace["tilt"][win, i].max()),
            "min_joint_margin_rad": dict(
                zip(JOINTS, trace["margin3"][win, i].min(axis=0).round(3).tolist())
            ),
            "peak_torque_frac": dict(
                zip(JOINTS, trace["tau3"][win, i].max(axis=0).round(2).tolist())
            ),
            "peak_joint_speed_frac": dict(
                zip(JOINTS, vel3.max(axis=0).round(2).tolist())
            ),
            "frac_steps_speed_over_limit": dict(
                zip(JOINTS, (vel3 > 1.0).mean(axis=0).round(3).tolist())
            ),
            "min_total_foot_fz_over_weight": float(trace["fz"][win, i].min()),
            "frac_steps_lt3_feet": float((trace["nc"][win, i] < 3).mean()),
        }
        if f > 0:
            amp, ph, resid = fit(trace["h"][win, i], t_resp[win], f)
            lag = -ph  # command is A sin(w t) with zero phase
            lag = (lag + np.pi) % (2 * np.pi) - np.pi
            # gait-induced content at f, from the matching-phase control robot
            j = int(np.flatnonzero(ctrl & (phases == phases[i]))[0])
            floor, _, _ = fit(trace["h"][win, j], t_resp[win], f)
            asyn = bandpass_minima_async(trace["h"][win, i], t_resp[win], f, dt)
            row |= {
                "gain": amp / a,
                "lag_deg": math.degrees(lag),
                "lag_ms": 1000 * lag / (2 * np.pi * f),
                "resid_rms_m": float(np.sqrt(np.mean(resid**2))),
                "control_amp_at_f_m": floor,
                "event_async_mean_ms": float(1000 * asyn.mean()) if len(asyn) else None,
                "event_async_sd_ms": float(1000 * asyn.std()) if len(asyn) else None,
                "n_cycles": int(len(asyn)),
            }
        else:
            row |= {"height_sd_m": float(trace["h"][win, i].std())}
        rows.append(row)
    return rows, meta, path


def main():
    out = Path(sys.argv[1])
    result = {
        "settings": {
            "H0_m": H0, "gait_hz": GAIT_HZ, "tau_ema_s": TAU_EMA,
            "settle_s": SETTLE_S, "sine_s": SINE_S, "gait_phases": PHASES,
            "seed": SEED, "variants": VARIANTS,
        },
        "variants": {},
    }
    for variant in VARIANTS:
        rows, meta, path = analyse(variant)
        result["variants"][variant] = {"meta": meta, "rows": rows}
        result["checkpoint"] = str(path)
        result["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{variant}: {len(rows)} robots, wall {meta['wall_s']} s", flush=True)
    out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
```

</details>

## Appendix B. References

Venues and key claims were checked by web search on 2026-11-19. "Content checked" means more than the abstract was read.

**Phase / clock-conditioned RL and locomotion**

1. J. Siekmann, Y. Godse, A. Fern, J. Hurst. "Sim-to-Real Learning of All Common Bipedal Gaits via Periodic Reward Composition." ICRA 2021. https://arxiv.org/abs/2011.01387
2. Y. Shao, Y. Jin, X. Liu, W. He, H. Wang, W. Yang. "Learning Free Gait Transition for Quadruped Robots via Phase-Guided Controller." IEEE RA-L 7(2), 2022. https://arxiv.org/abs/2201.00206
3. G. B. Margolis, P. Agrawal. "Walk These Ways: Tuning Robot Control for Generalization with Multiplicity of Behavior." CoRL 2022 (PMLR 205). https://arxiv.org/abs/2212.03238
4. X. B. Peng, P. Abbeel, S. Levine, M. van de Panne. "DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based Character Skills." ACM TOG 37(4), SIGGRAPH 2018. https://arxiv.org/abs/1804.02717

**CPGs and oscillators**

5. A. J. Ijspeert. "Central pattern generators for locomotion control in animals and robots: A review." Neural Networks 21(4):642–653, 2008.
6. A. Iscen, K. Caluwaerts, J. Tan, T. Zhang, E. Coumans, V. Sindhwani, V. Vanhoucke. "Policies Modulating Trajectory Generators." CoRL 2018 (PMLR 87). https://arxiv.org/abs/1910.02812
7. G. Bellegarda, A. Ijspeert. "CPG-RL: Learning Central Pattern Generators for Quadruped Locomotion." IEEE RA-L 7(4), 2022. https://arxiv.org/abs/2211.00458
8. L. Righetti, J. Buchli, A. J. Ijspeert. "Dynamic Hebbian learning in adaptive frequency oscillators." Physica D 216(2):269–281, 2006.

**Music-synchronized robots**

9. K. Yoshii et al. "A Biped Robot that Keeps Steps in Time with Musical Beats while Listening to Music with Its Own Ears." IROS 2007, pp. 1743–1750.
10. T. Bi, P. Fankhauser, D. Bellicoso, M. Hutter. "Real-Time Dance Generation to Music for a Legged Robot." IROS 2018, pp. 1038–1044.
11. T. Hou, Y. Zhang, X. Wei, Z. Dong, J. Yi, P. Zhai, L. Zhang. "Music-Driven Legged Robots: Synchronized Walking to Rhythmic Beats." arXiv 2503.04063 (arXiv comment: "ICRA2025 accepted"). Content checked. https://arxiv.org/abs/2503.04063
12. LampLighterLab/BigRedGym PR #20. "MAE 5110 A6: Waltz box step on Go2 to a beat (sim-to-real WIP)", including Prof. Heim's review comment of 2026-11-17. https://github.com/LampLighterLab/BigRedGym/pull/20

**Motion tracking and music-to-motion**

13. X. Cheng, Y. Ji, J. Chen, R. Yang, G. Yang, X. Wang. "Expressive Whole-Body Control for Humanoid Robots." RSS 2024. https://arxiv.org/abs/2402.16796
14. J. Tseng, R. Castellon, C. K. Liu. "EDGE: Editable Dance Generation From Music." CVPR 2023, pp. 448–458. https://arxiv.org/abs/2211.10658
15. "May the Dance be with You: Dance Generation Framework for Non-Humanoids." arXiv 2405.19743, 2024 (title and abstract only).
16. "Do You Have Freestyle? Expressive Humanoid Locomotion via Audio Control" (RoboPerform). arXiv 2512.23650, 2025 (title and abstract only).

**Synchronization, beat tracking, perception**

17. B. H. Repp. "Sensorimotor synchronization: A review of the tapping literature." Psychonomic Bulletin & Review 12(6):969–992, 2005.
18. B. H. Repp, Y.-H. Su. "Sensorimotor synchronization: A review of recent research (2006–2012)." Psychonomic Bulletin & Review 20, 2013.
19. D. P. W. Ellis. "Beat Tracking by Dynamic Programming." Journal of New Music Research 36(1):51–60, 2007.
20. S. Böck, F. Korzeniowski, J. Schlüter, F. Krebs, G. Widmer. "madmom: a New Python Audio and Music Signal Processing Library." ACM Multimedia 2016, pp. 1174–1178. https://arxiv.org/abs/1605.07008
21. C. Raffel et al. "mir_eval: A Transparent Implementation of Common MIR Metrics." ISMIR 2014 (beat F-measure default window ±0.07 s).
22. ITU-R Recommendation BT.1359-1. "Relative timing of sound and vision for broadcasting," 1998 (detectability about +45 ms / −125 ms; acceptability about +90 ms / −185 ms).

**Hardware and course sources**

23. Unitree Go2 product page: peak joint torque about 45 N·m for the largest joint motor. https://www.unitree.com/go2
24. `unitree_sdk2_python` at rev `65691c8a8bc53b98d3976dba4dbf9d5d20b2e7f5`: `_LowState_`, `_MotorState_`, `_SportModeState_`, `SportClient`.
25. MAE 5110 course materials: Assignments 5–6 and the outline template (`MAE5110CodeAssignments/assignments/`); the course-level README (`../README.md`).
