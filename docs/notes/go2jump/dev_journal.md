# Go2 jump development journal

Experiment and implementation index through 2026-12-03. Each row records one
attempt and its observed result; linked execution sections hold the evidence.
V1–V3 share the initial execution block and are verification steps, not three
independent training experiments. Deployment verification numbers belong to a
separate namespace and are labeled explicitly below.

Reported recoveries are task-defined, not proof of maintained standing or
hardware safety. Nominal CPU/Warp probes use correlated replicas; reward gains
alone do not establish physical improvement or causality. Videos stop physics
at first done and may hold a labeled terminal still afterward.

| Date | V / scope | What we tried | What we see | Reference |
|---|---|---|---|---|
| 2026-11-28 | V1–V3 | Built the jump task, trained the initial baseline, and verified playback. | Infrastructure worked, but the policy produced no scored apex or recovered landing. | [Initial Exec][v1] |
| 2026-11-28 | V4 | Added launch-velocity and launch-delay shaping. | Reward contracts passed verification, without training yet. | [Exec V4][v4] |
| 2026-11-29 | V5 | Trained a fresh 100-update launch-shaped policy. | Launch and landing rewards remained zero, with no scored apex. | [Exec V5][v5] |
| 2026-11-29 | V6 | Added readiness progress and completion rewards. | Readiness progress appeared, but training recorded no completed readiness or accepted trigger. | [Exec V6][v6] |
| 2026-11-29 | V7 | Extended fresh readiness training to 600 updates. | Readiness and command acceptance improved, but scored apexes remained absent. | [Exec V7][v7] |
| 2026-11-29 | V8 | Compared original and halved readiness weights from the same checkpoint. | Lower weights reduced trigger exposure without a consistent launch benefit. | [Exec V8][v8] |
| 2026-11-29 | V9 | Compared linear and quadratic launch scoring. | Selected reward increased mechanically, but physical improvement was mixed and no apex was scored. | [Exec V9][v9] |
| 2026-11-29 | V10 | Tested a one-time exploration-sigma reset. | Increased exploration reduced readiness exposure and did not produce scored apexes. | [Exec V10][v10] |
| 2026-11-29 | V11 | Compared launch weights 1 and 10. | Larger weighted reward did not translate into stronger physical ascent. | [Exec V11][v11] |
| 2026-11-29 | V12 | Increased launch weight to 100. | Weighted credit increased, but physical diagnostics weakened and scored apexes remained absent. | [Exec V12][v12] |
| 2026-11-29 | V13 | Compared launch-delay weights 1.1 and 0.1. | Lower delay cost increased triggers without producing scored apexes or better ascent. | [Exec V13][v13] |
| 2026-11-29 | V14 | Compared contact-and-velocity and velocity-only launch exits. | Neither produced valid launches, and an unqualified landing shortcut remained. | [Exec V14][v14] |
| 2026-11-29 | V15 | Required valid launch before qualified landing and recovery. | Ascent scores improved, but valid launch and scored apex remained absent. | [Exec V15][v15] |
| 2026-11-29 | V16 | Repeated the launch-weight comparison with qualified landing. | Weight 10 still produced weaker ascent and no valid launches. | [Exec V16][v16] |
| 2026-11-29 | V17 | Compared short and long temporal rollout coverage. | Longer rollouts reduced physical ascent and throughput without achieving valid launch. | [Exec V17][v17] |
| 2026-11-29–30 | V18 | Compared quadratic and concave launch scoring. | Both arms improved over training, but concave advantages were mixed and no valid launch occurred. | [Exec V18][v18] |
| 2026-12-01 | V19 | Trained a fresh 1,000-update concave policy. | Readiness became reliable, but ascent remained insufficient for valid launch. | [Exec V19][v19] |
| 2026-12-01 | V20 | Tested fresh weight-10 training and longer weight-1 training. | Physical ascent increased, but neither policy achieved valid launch. | [Exec V20][v20] |
| 2026-12-01 | V21 | Continued weight-10 training to 2,000 updates. | Ascent increased and crouches deepened, but pushing remained asymmetric without qualified landing. | [Exec V21][v21] |
| 2026-12-01 | V22 | Continued in bounded blocks with plateau checks. | Ascent improved, but neither the stopping criterion nor valid launch was reached before the budget ended. | [Exec V22][v22] |
| 2026-12-01 | V23 | Continued to 5,000 updates using the original plateau rule. | The reward criterion became flat, but valid launch and qualified landing remained absent. | [Exec V23][v23] |
| 2026-12-01 | V24 | Paid only improvements in best-attained launch progress. | Non-record payments disappeared and ascent improved, but bobbing persisted without valid launch. | [Exec V24][v24] |
| 2026-12-01 | V25 | Trained best-progress accounting from fresh initialization. | Real pushing and flight appeared, but landing oscillations and failures remained. | [Exec V25][v25] |
| 2026-12-02 | V26 | Continued the fresh progress policy until its plateau criterion. | Some 0.55m valid launches appeared, but no qualified recovery occurred. | [Exec V26][v26] |
| 2026-12-02 | V27 | Required every reward component and total to plateau. | Training reached the 5,000-update cap with changing terminal cost and no qualified recovery. | [Exec V27][v27] |
| 2026-12-02 | V28 | Extended the all-component plateau study to 7,000 updates. | All terms became flat, but renewed pushes still interrupted landing and prevented recovery. | [Exec V28][v28] |
| 2026-12-02 | V29 | Tested resetting only the actor's time input after touchdown. | One 0.55m recovery appeared, suggesting a time-input interaction without establishing a deployable fix. | [Exec V29][v29] |
| 2026-12-02 | Deployment — integration | Integrated the main-branch deployment updates. | Jump regressions passed while incoming deployment code remained unchanged. | [Integration Exec][integration] |
| 2026-12-02 | Deployment — custom contract (V1–V3) | Added the guarded jump implementation and operator controls. | Offline contracts passed, without hardware validation. | [Stage 1 Exec][deploy]; [joystick revision][joystick] |
| 2026-12-02 | Deployment — training alignment (V4–V9) | Matched timing, EMA, observations and operator lifecycle in simulation. | Parity passed, but the initial weaker-gain scripted motion failed before extension. | [Stage 2 Exec][alignment] |
| 2026-12-02 | Deployment — capability (V10–V13) | Restored simulation gains and tested stronger scripted excursions. | Peak height reached 0.519m, below 0.65m, with simulation gains still differing from deployment. | [Gain exception][gains]; [larger movement][capability] |
| 2026-12-02 | V30 | Added bounded uninterrupted touchdown-stability progress. | Implementation and backend checks passed, without training yet. | [Exec V30][v30] |
| 2026-12-02 | V31 | Trained a fresh deployment-aligned settling policy for 1,000 updates. | Pre-command and post-touchdown pushes persisted, without final qualified recovery. | [Exec V31][v31] |
| 2026-12-02 | V32 | Continued aligned training with all-component plateau checks. | Lower-goal recovery appeared, but 0.55m recovery regressed and the study paused at 3,000 for video review. | [Exec V32][v32] |
| 2026-12-03 | V33 | Added a shared nominal-standing-height condition to stability checks. | Readiness and landing regressions passed, without retraining yet. | [Exec V33][v33] |
| 2026-12-03 | V34 | Trained a fresh 1,000-update height-gated policy. | Temporary settling appeared, but low final posture and a preliminary pre-command hop remained. | [Exec V34][v34] |
| 2026-12-03 | V35 | Continued unchanged height-gated training with checks and videos through 10,000 updates. | The cap arrived before all-term plateau, and the final policy missed higher-goal recovery while early touchdown closed first-flight tracking. | [Exec V35][v35]; [corrected trace interpretation][traces] |
| 2026-12-03 | V36 | Made scheduled unready commands terminal during training and trained through a bounded 4,000 updates. | Readiness failures declined and fixed manual recovery reached 0.55m, but drift worsened, higher goals timed out, and the cap preceded plateau. | [Exec V36][v36]; [final checkpoint][final] |

V35 trace correction: the 1,000-update video **did** detect an apex; the
10,000-update video did not, because an early touchdown closed tracking before
the later larger hop. V36 fixed-manual evaluations intentionally bypass the
training readiness gate and are not measurements of gated training success.

[v1]: ../../plans/jump_controller_plan.md#exec--2026-11-28--phase-edit-v1-v2-v3
[v4]: ../../plans/jump_controller_plan.md#exec--2026-11-28--phase-edit-v4--launch-reward-contracts
[v5]: ../../plans/jump_controller_plan.md#exec--2026-11-29--phase-edit-v5--launch-shaping-experiment
[v6]: ../../plans/jump_controller_plan.md#exec--2026-11-29--phase-edit-v6--readiness-reward-and-100-iteration-trial
[v7]: ../../plans/jump_controller_plan.md#exec--2026-11-29--phase-edit-v7--fresh-600-iteration-readiness-test
[v8]: ../../plans/jump_controller_plan.md#exec--2026-11-29--phase-edit-v8--paired-checkpoint-600-fine-tuning
[v9]: ../../plans/supplements/jump_controller/EXEC_CONTINUED.md#exec--2026-11-29--phase-edit-v9--linear-launch-score
[v10]: ../../plans/supplements/jump_controller/EXEC_CONTINUED.md#exec--2026-11-29--phase-edit-v10--one-time-sigma-reset
[v11]: ../../plans/supplements/jump_controller/EXEC_CONTINUED.md#exec--2026-11-29--phase-edit-v11--launch-velocity-weight-1-versus-10
[v12]: ../../plans/supplements/jump_controller/EXEC_CONTINUED.md#exec--2026-11-29--phase-edit-v12--launch-coefficient-100
[v13]: ../../plans/supplements/jump_controller/EXEC_CONTINUED.md#exec--2026-11-29--phase-edit-v13--launch-delay-11-versus-01
[v14]: ../../plans/supplements/jump_controller/EXEC_CONTINUED.md#exec--2026-11-29--phase-edit-v14--contact-and-velocity-versus-velocity-exit
[v15]: ../../plans/supplements/jump_controller/EXEC_CONTINUED.md#exec--2026-11-29--phase-edit-v15--qualified-landing
[v16]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_2.md#exec--2026-11-29--phase-edit-v16--qualified-launch-coefficient
[v17]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_2.md#exec--2026-11-29--phase-edit-v17--temporal-rollout-coverage
[v18]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_2.md#exec--2026-11-29--phase-edit-v18--concave-launch-score
[v19]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_2.md#exec--2026-12-01--phase-edit-v19--fresh-concave-training
[v20]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_2.md#exec--2026-12-01--phase-edit-v20--weight-and-duration-follow-up
[v21]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_2.md#exec--2026-12-01--phase-edit-v21--continue-weight10
[v22]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_3.md#exec--2026-12-01--phase-edit-v22--bounded-plateau-continuation
[v23]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_3.md#exec--2026-12-01--phase-edit-v23--further-bounded-plateau-checks
[v24]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_3.md#exec--2026-12-01--phase-edit-v24--best-attained-launch-progress
[v25]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_3.md#exec--2026-12-01--phase-edit-v25--fresh-best-progress-training
[v26]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_3.md#exec--2026-12-02--phase-edit-v26--progress-continuation-until-plateau
[v27]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_3.md#exec--2026-12-02--phase-edit-v27--all-reward-plateau-continuation
[v28]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_4.md#exec--2026-12-02--phase-edit-v28--bounded-all-reward-extension
[v29]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_4.md#exec--2026-12-02--phase-discussion-v29--touchdown-input-playback
[v30]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_4.md#exec--2026-12-02--phase-edit-v30--touchdown-stability-progress
[v31]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_4.md#exec--2026-12-02--phase-edit-v31--fresh-aligned-settling-study
[v32]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_4.md#exec--2026-12-02--phase-edit-v32--aligned-all-term-plateau-continuation
[v33]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_4.md#exec--2026-12-03--phase-edit-v33--standing-height-stability
[v34]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_5.md#exec--2026-12-03--phase-edit-v34--fresh-height-gated-stability
[v35]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_5.md#exec--2026-12-03--phase-edit-v35--height-gated-all-term-continuation
[v36]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_6.md#exec--2026-12-03--phase-edit-v36-v1v6
[traces]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_6.md#preserved-v35-outcome-and-corrected-video-trace-interpretation
[final]: ../../plans/supplements/jump_controller/EXEC_CONTINUED_6.md#verification-result--checkpoint4000--hard-cap-stop--2026-12-03
[integration]: ../../plans/jump_main_integration_plan.md#exec--2026-12-02--phase-edit-v1-v2
[deploy]: ../../plans/go2jump_deployment_contract_plan.md#exec--2026-12-02--phase-edit-v1v3
[joystick]: ../../plans/go2jump_deployment_contract_plan.md#exec--2026-12-02--phase-edit-v1v3-joystick-mapping-revision
[alignment]: ../../plans/go2jump_deployment_contract_plan.md#exec--2026-12-02--phase-edit-v4v9-stage-2-implementation
[gains]: ../../plans/go2jump_deployment_contract_plan.md#exec--2026-12-02--phase-edit-v10--simulation-gain-exception
[capability]: ../../plans/go2jump_deployment_contract_plan.md#exec--2026-12-02--phase-edit-v13--larger-scripted-movement
