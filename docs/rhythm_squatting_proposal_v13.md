# Learning Rhythm-Synchronized Squatting on Unitree Go2

Huaijin Hu (hh833), Zoey Mo (zm73)

## Context

Hou et al. [1] synchronized quadruped footsteps to music using RL-based phase modulation. Bi et al. [2] synchronized quadruped dance motions using feedforward and feedback delay compensation. Both address beat synchronization, but it remains unclear whether beat-phase-conditioned RL improves synchronization beyond calibrated time-advance compensation under matched conditions, particularly as motion frequency and amplitude increase.

## Contribution

We study beat-synchronized squatting on Go2 with all four feet planted, comparing synchronization across squat frequencies and amplitudes. We compare two PPO height trackers: B′ +adv uses calibrated time-advanced height commands; C receives beat phase and tempo.

**Hypothesis 1:** At a 4 cm squat amplitude, C achieves a maximum synchronized frequency f* at least 0.25 Hz higher than B′ +adv. At frequencies ≤ 1.25 Hz, we expect both to pass and their mean beat-timing errors to differ by ≤ 20 ms. If C does not increase f*, calibrated advance is sufficient over the tested range.

**Hypothesis 2:** As amplitude A increases (2, 4, 6 cm), f* decreases approximately as A^(-1/2) (log–log slope −0.5 ± 0.15), corresponding to normalized acceleration κ* = A(2πf*)²/g ≈ 0.4–0.8. A near-zero slope would reject this scaling; contact and actuator data will help identify the limit.

## Experiment

**Preliminary simulation.** The gait-enabled Go2Height policy lagged 0.5–1.5 Hz height commands by 115–148 ms; 135 ms advance reduced lag to −25 to +15 ms, including held-out 0.75 and 1.25 Hz.

**Policies and training.** Starting from standing, adapt Go2Height’s IK, height reward, and PPO pipeline for squats, removing trot references and stepping rewards. Train B′ (current height target) and C (sin ϕ, cos ϕ, tempo, amplitude, center height) from scratch with matched rewards, budgets, randomization, and deployment settings (three seeds each). Evaluate frozen B0/B0+adv, calibrating advance on training tempos only. Ablations: derivative-based anticipation P (two seeds); C without tempo/amplitude; narrow/broad-tempo training; tempo changes; IK/PD control; online phase correction.

**Simulation assessment.** Train at 0.5, 0.75, 1.0, 1.5, 2.0 Hz; test held-out interpolation (0.625, 0.875, 1.25, 1.75 Hz) and extrapolation (0.4, 2.25, 2.5 Hz) at A = 2, 4, 6 cm. For Hypothesis 2, extend the 2 cm simulation sweep to 3.25 Hz with 0.05 Hz steps near the boundary; 7 cm exploratory tests require wider simulated height-command bounds. Run 60 randomized trials per seed/condition. Compute f*(A) from steady-tempo dynamics-randomized tests: the highest passing frequency for which all lower tested frequencies pass; report training and held-out frequencies separately. Evaluate announced/unannounced tempo changes and pushes separately. Measure height gain, squat-bottom timing error (mean/SD), phase lock R, lag, survival, tilt, foot loads/slip, joint position/speed/torque, and action smoothness. Pass criteria: gain 0.8–1.2, |ā| ≤ 50 ms, s_a ≤ 30 ms, R ≥ 0.9, and safety limits; f* requires ≥ 95% success with uncertainty intervals.

**Sim-to-real readiness.** G0: Match control rate, PD gains, physics step, action filtering, and limits in simulation/deployment. G1: 60/60 safe trials in each proposed hardware cell (0.75, 1.0, 1.25 Hz; 2, 3 cm). G2: ≥ 59/60 held-out dynamics-randomized trials. G3: Safe ramps, start/stop, ±20% tempo changes, and random-phase pushes, re-locking within two cycles. G4: Exported observation/action parity. Abort for tilt > 15°, joint margin < 0.05 rad, overheating, slip/abnormal noise, or communication loss; screen torque/speed and foot loads. Staff approval is required for hardware testing.

**Hardware assessment.** Supervised stages: H0: suspended (0.75 Hz, 1–2 cm, 10 s); H1: grounded (0.75 Hz, 2 cm, ≤ 20 s); H2: 1.0 Hz, 3 cm; H3: 1.25 Hz with a scheduled tempo change; H4: precomputed-beat music demo (≤ 60 s). Measure encoder/video beat timing, height gain, tilt, motor temperature, contact forces, and interventions; live beat detection is optional.

## References

[1] T. Hou et al., “Music-Driven Legged Robots: Synchronized Walking to Rhythmic Beats,” ICRA, pp. 5357–5363, 2025; arXiv:2503.04063.

[2] T. Bi, P. Fankhauser, D. Bellicoso, and M. Hutter, “Real-Time Dance Generation to Music for a Legged Robot,” IROS, pp. 1038–1044, 2018.
